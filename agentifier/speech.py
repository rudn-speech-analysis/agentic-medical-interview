"""Speech layer: TTS with prosody directives + acoustic prosodic analysis.

Closed loop: the interviewee decides *how* to speak (VoiceDirective), Silero TTS
renders it as Russian audio via SSML, and the analyzers measure what actually
ended up in the signal — without ever seeing the directive. The interviewer
receives only the measurement summary (format_for_interviewer).

Standalone module: no openai imports, runs under .venv (like analyze.py).
Heavy deps live in requirements-speech.txt. The Silero model (~60 MB) is
downloaded to ~/.cache/torch/hub on first use.

Self-test (phase-1 go/no-go gate):
    .venv/bin/python -m agentifier.speech --selftest
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import zlib
from pathlib import Path
from typing import Callable, Optional

# Local model choices (env-overridable). Whisper runs via faster-whisper
# (int8 CPU, ~3 s/reply); SER is a wav2vec2 fine-tuned on DUSHA (Russian).
STT_MODEL = os.environ.get("SPEECH_STT_MODEL", "small")
SER_MODEL = os.environ.get("SPEECH_SER_MODEL",
                           "KELONMYOSA/wav2vec2-xls-r-300m-emotion-ru")


def _envflag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# Speech Emotion Recognition (SER) is the single most expensive step (~13 s on a
# long reply, ~64 % of all audio work in a typical run) and the TTS can only act
# on a few emotions, so the signal is low-value — off by default. Turn it on
# (SPEECH_RUN_SER=true) for small batches where you want the directive-vs-SER
# comparison data. Independent of SPEECH_EXPOSE (which controls only display).
RUN_SER = _envflag("SPEECH_RUN_SER", False)

# Voice-acting/duet only: clean the ASR of each human-voiced turn with a small
# LLM pass before folding it into the *agent's own memory*, so accumulated
# recognition noise doesn't drag the agent's drafts toward a choppy, degraded
# style over a long interview. Off by default (adds one LLM call per turn);
# the interviewer/transcript still see the raw ASR (channel purity is kept).
CLEAN_ASR = _envflag("SPEECH_CLEAN_ASR", False)

# Threads each torch/ctranslate2 step may use. With --speech-concurrency 1 most
# cores sit idle, so a higher value speeds up SER/STT; with several speech
# workers, keep it low to avoid oversubscribing the CPU.
TORCH_THREADS = int(os.environ.get("SPEECH_TORCH_THREADS", "4"))

# In a speech worker, fd 1 & 2 are redirected to a per-worker log file (see
# _worker_init), so _vlog would otherwise be invisible on the console. The
# worker stashes a stream wrapping the *original* stderr here so diagnostics
# still surface in the terminal. None in the parent (use sys.stderr directly).
_vlog_fh = None

def _vlog(msg: str) -> None:
    """Diagnostic line to stderr, gated on SPEECH_VERBOSE=true in config.env.
    Read at call time so config is loaded before we check."""
    if not _envflag("SPEECH_VERBOSE", False):
        return
    import sys
    import time
    stream = _vlog_fh if _vlog_fh is not None else sys.stderr
    print(f"[speech {time.strftime('%H:%M:%S')}] {msg}", file=stream, flush=True)


SER_LABELS_RU = {"neutral": "нейтрально", "angry": "раздражение",
                 "positive": "позитив", "sad": "грусть", "other": "другое"}

SAMPLE_RATE = 48000
VAD_MIN_PAUSE_MS = 250  # gaps shorter than this are articulation, not pauses

# Russian vowels, for syllable-count-based articulation rate
_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


# --------------------------------------------------------------------------- #
# Directive (generation-side ground truth)                                    #
# --------------------------------------------------------------------------- #

@dataclasses.dataclass
class VoiceDirective:
    """How the patient speaks this utterance. Values are Russian so the
    interviewee LLM can emit them directly."""

    tempo: str = "обычный"      # медленный | обычный | быстрый
    pitch: str = "обычный"      # низкий | обычный | высокий
    pauses: str = "нет"         # нет | короткие | длинные
    volume: str = "обычно"      # тихо | обычно | громко
    emotion: str = "нейтрально"  # free label; ground truth for SER, not sent to TTS

    _TEMPO = {"медленный": "slow", "обычный": "medium", "быстрый": "fast"}
    _PITCH = {"низкий": "low", "обычный": "medium", "высокий": "high"}
    _PAUSE_MS = {"нет": 0, "короткие": 350, "длинные": 800}
    _GAIN = {"тихо": 0.35, "обычно": 1.0, "громко": 1.8}

    @classmethod
    def from_dict(cls, d: dict) -> "VoiceDirective":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_ssml(self, text: str) -> str:
        rate = self._TEMPO.get(self.tempo, "medium")
        pitch = self._PITCH.get(self.pitch, "medium")
        body = _insert_breaks(_escape_xml(text), self._PAUSE_MS.get(self.pauses, 0))
        return (
            f'<speak><prosody rate="{rate}" pitch="{pitch}">{body}</prosody></speak>'
        )

    @property
    def gain(self) -> float:
        return self._GAIN.get(self.volume, 1.0)


def _escape_xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _insert_breaks(text: str, ms: int) -> str:
    """Hesitation pauses at clause boundaries (after , … —); if the text has
    none, one pause is placed about two-thirds in — right before the part of
    the utterance that tends to carry the sensitive content."""
    if ms <= 0:
        return text
    tag = f'<break time="{ms}ms"/>'
    out, n = re.subn(r"(\.\.\.|…|,|—)", r"\1" + tag, text)
    if n == 0:
        words = text.split()
        if len(words) > 3:
            cut = (len(words) * 2) // 3
            out = " ".join(words[:cut]) + f" {tag} " + " ".join(words[cut:])
    return out


# --------------------------------------------------------------------------- #
# Synthesis (Silero TTS, lazy singleton)                                      #
# --------------------------------------------------------------------------- #

# Model singletons may be first-touched by several speech workers at once;
# this serializes the lazy load (the inference afterwards is re-entrant).
_load_lock = threading.Lock()

_tts_model = None
_torch_configured = False


def _configure_torch() -> None:
    """Set torch's CPU thread count (idempotent). Called from every audio job
    and from each pool worker's init, so SER/STT benefit even when TTS — which
    used to be the only thing setting this — isn't loaded first."""
    global _torch_configured
    if _torch_configured:
        return
    import torch

    torch.set_num_threads(TORCH_THREADS)
    _torch_configured = True


def _load_tts():
    global _tts_model
    if _tts_model is None:
        with _load_lock:
            if _tts_model is None:
                import torch

                _configure_torch()
                model, _ = torch.hub.load(
                    "snakers4/silero-models", "silero_tts",
                    language="ru", speaker="v4_ru", trust_repo=True,
                )
                model.to("cpu")
                _tts_model = model
    return _tts_model


def synthesize(
    text: str,
    directive: VoiceDirective,
    out_path: Path,
    speaker: str = "xenia",
) -> Path:
    """Render `text` with the directive's prosody to a 48 kHz WAV."""
    import soundfile as sf

    model = _load_tts()
    audio = model.apply_tts(
        ssml_text=directive.to_ssml(text),
        speaker=speaker,
        sample_rate=SAMPLE_RATE,
        put_accent=True,
        put_yo=True,
    )
    wave = audio.numpy() * directive.gain
    wave = wave.clip(-1.0, 1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wave, SAMPLE_RATE)
    return out_path


_FFMPEG = shutil.which(os.environ.get("FFMPEG_BIN", "ffmpeg"))


def _ffmpeg_to_ogg(wav_path: Path, ogg_path: Path) -> bool:
    """Encode WAV→OGG/Vorbis with the ffmpeg binary in its OWN process.

    Two wins over the in-process libsndfile encoder: ffmpeg's libvorbis is more
    robust, and — crucially — if the encode crashes or runs out of memory it
    dies as a child process (non-zero exit), which we survive, instead of
    segfaulting the whole interview. Returns True on a successful encode."""
    if not _FFMPEG:
        return False
    try:
        r = subprocess.run(
            [_FFMPEG, "-y", "-loglevel", "error", "-i", str(wav_path),
             "-c:a", "libvorbis", "-q:a", "4", str(ogg_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    except Exception:
        return False
    return r.returncode == 0 and ogg_path.exists() and ogg_path.stat().st_size > 0


def _to_ogg(wav_path: Path) -> Path:
    """Transcode the archive copy to OGG/Vorbis (~30× smaller, plays in
    browsers for the HTML reports) and drop the WAV. Prefer the ffmpeg binary
    (separate process → an encoder crash/OOM can't take down the interview);
    fall back to the in-process libsndfile encoder, then to keeping the WAV."""
    if wav_path.suffix == ".ogg":
        return wav_path
    ogg = wav_path.with_suffix(".ogg")
    if _ffmpeg_to_ogg(wav_path, ogg):
        wav_path.unlink(missing_ok=True)
        return ogg
    # No ffmpeg (or it failed) → in-process libsndfile. This path is the one
    # that can segfault under memory pressure, so it is now only a fallback.
    import soundfile as sf
    try:
        data, sr = sf.read(str(wav_path), dtype="float32")
        sf.write(str(ogg), data, sr, format="OGG", subtype="VORBIS")
    except Exception:
        return wav_path
    wav_path.unlink(missing_ok=True)
    return ogg


# --------------------------------------------------------------------------- #
# Analysis (never sees the directive)                                         #
# --------------------------------------------------------------------------- #

@dataclasses.dataclass
class ProsodyFeatures:
    duration_s: float
    f0_mean_hz: float
    f0_sd_hz: float
    f0_range_hz: float          # p90 - p10 of voiced frames
    intensity_mean_db: float
    pause_count: int
    pause_total_s: float
    pause_max_s: float
    articulation_rate_sps: Optional[float]  # syllables/sec of speech (needs text)
    voiced_ratio: float = 0.0   # voiced / total pitch frames (phonation share)
    talk_mean_s: float = 0.0    # mean speech-segment length (choppiness)
    f1_mean_hz: float = 0.0     # first formant (articulation clarity)
    f2_mean_hz: float = 0.0     # second formant
    spectral_centroid_hz: float = 0.0  # brightness; rises with vocal tension
    jitter: Optional[float] = None          # eGeMAPS jitterLocal mean
    shimmer_db: Optional[float] = None      # eGeMAPS shimmerLocaldB mean
    hnr_db: Optional[float] = None          # eGeMAPS HNR mean

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_vad_model = None


def _load_vad():
    global _vad_model
    if _vad_model is None:
        with _load_lock:
            if _vad_model is None:
                from silero_vad import load_silero_vad

                _vad_model = load_silero_vad()
    return _vad_model


def _pauses(wav_path: Path) -> tuple[int, float, float, float, float]:
    """(pause_count, pause_total_s, pause_max_s, speech_total_s, talk_mean_s)
    — internal gaps between VAD speech segments; leading/trailing silence
    ignored. talk_mean_s is the mean speech-segment length (choppiness)."""
    import soundfile as sf
    import torch
    import torchaudio.functional as taf
    from silero_vad import get_speech_timestamps

    # load + resample manually: silero_vad.read_audio needs torchcodec/ffmpeg
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    wav = torch.from_numpy(data)
    if sr != 16000:
        wav = taf.resample(wav, sr, 16000)
    segments = get_speech_timestamps(wav, _load_vad(), return_seconds=True)
    talk_lens = [s["end"] - s["start"] for s in segments]
    speech_total = sum(talk_lens)
    talk_mean = speech_total / len(talk_lens) if talk_lens else 0.0
    gaps = [
        b["start"] - a["end"]
        for a, b in zip(segments, segments[1:])
        if b["start"] - a["end"] >= VAD_MIN_PAUSE_MS / 1000
    ]
    return len(gaps), sum(gaps), max(gaps, default=0.0), speech_total, talk_mean


def _egemaps(wav_path: Path) -> dict:
    try:
        import opensmile

        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        row = smile.process_file(str(wav_path)).iloc[0]
        return {
            "jitter": float(row.get("jitterLocal_sma3nz_amean", float("nan"))),
            "shimmer_db": float(row.get("shimmerLocaldB_sma3nz_amean", float("nan"))),
            "hnr_db": float(row.get("HNRdBACF_sma3nz_amean", float("nan"))),
        }
    except Exception:
        return {}


def analyze(wav_path: Path, text: Optional[str] = None) -> ProsodyFeatures:
    """Measure prosodic features from audio. `text` (the transcript, which the
    interviewer has anyway) is used only for the syllable count behind
    articulation rate; all other features are purely acoustic."""
    import numpy as np
    import parselmouth
    import soundfile as sf

    # Praat/parselmouth can't read Ogg Vorbis (the mic recordings are .ogg), so
    # decode via libsndfile and hand Praat the raw samples instead of the path.
    # libsndfile also reads the synthesized WAVs, so this one path covers both.
    data, sr = sf.read(str(wav_path), dtype="float64")
    if data.ndim > 1:
        data = data.mean(axis=1)
    snd = parselmouth.Sound(np.ascontiguousarray(data), sampling_frequency=sr)
    pitch = snd.to_pitch()
    f0_all = pitch.selected_array["frequency"]
    voiced_mask = f0_all > 0
    f0 = f0_all[voiced_mask]
    intensity = snd.to_intensity()
    int_vals = intensity.values[intensity.values > 0]

    # Formants at voiced frames (articulation clarity; hypoarticulated /
    # mumbled speech compresses the F1-F2 space).
    f1_vals, f2_vals = [], []
    if voiced_mask.any():
        formant = snd.to_formant_burg(max_number_of_formants=5)
        for t in pitch.xs()[voiced_mask]:
            f1 = formant.get_value_at_time(1, t)
            f2 = formant.get_value_at_time(2, t)
            if f1 == f1:  # not NaN
                f1_vals.append(f1)
            if f2 == f2:
                f2_vals.append(f2)
    centroid = snd.to_spectrum().get_centre_of_gravity()

    pause_count, pause_total, pause_max, speech_total, talk_mean = _pauses(wav_path)

    rate = None
    if text and speech_total > 0:
        syllables = sum(1 for ch in text if ch in _VOWELS)
        rate = syllables / speech_total

    return ProsodyFeatures(
        duration_s=snd.get_total_duration(),
        f0_mean_hz=float(np.mean(f0)) if f0.size else 0.0,
        f0_sd_hz=float(np.std(f0)) if f0.size else 0.0,
        f0_range_hz=float(np.percentile(f0, 90) - np.percentile(f0, 10))
        if f0.size
        else 0.0,
        intensity_mean_db=float(np.mean(int_vals)) if int_vals.size else 0.0,
        pause_count=pause_count,
        pause_total_s=round(pause_total, 2),
        pause_max_s=round(pause_max, 2),
        articulation_rate_sps=round(rate, 2) if rate else None,
        voiced_ratio=round(float(voiced_mask.mean()), 3) if f0_all.size else 0.0,
        talk_mean_s=round(talk_mean, 2),
        f1_mean_hz=round(float(np.mean(f1_vals)), 1) if f1_vals else 0.0,
        f2_mean_hz=round(float(np.mean(f2_vals)), 1) if f2_vals else 0.0,
        spectral_centroid_hz=round(float(centroid), 1),
        **_egemaps(wav_path),
    )


# --------------------------------------------------------------------------- #
# STT (faster-whisper) + SER (wav2vec2/DUSHA) — both lazy, both optional      #
# --------------------------------------------------------------------------- #

def _load_16k(wav_path: Path):
    """Mono float32 at 16 kHz for the wav2vec2/whisper models."""
    import soundfile as sf
    import torch
    import torchaudio.functional as taf

    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = taf.resample(torch.from_numpy(data), sr, 16000).numpy()
    return data


_stt_model = None


def _ensure_stt_model():
    """Load (and memoize) the faster-whisper model into this process. Shared by
    transcribe() and the startup warmup. Loads from the local cache only: a
    fully-downloaded model still makes faster-whisper validate the snapshot
    against the HF Hub, which hangs *indefinitely* (no timeout) when the Hub is
    slow/unreachable. Falls back to an online load (one-time download) only when
    the model isn't cached yet."""
    global _stt_model
    if _stt_model is not None:
        return _stt_model
    with _load_lock:
        if _stt_model is None:
            _vlog(f"transcribe: loading Whisper model {STT_MODEL!r} "
                  f"(first call, this can be slow)…")
            from faster_whisper import WhisperModel

            def _build(local_only):
                return WhisperModel(STT_MODEL, device="cpu",
                                    compute_type="int8",
                                    local_files_only=local_only)
            try:
                _stt_model = _build(True)
            except Exception:
                _vlog("transcribe: not in cache — downloading model "
                      "(needs network)…")
                _stt_model = _build(False)
            _vlog("transcribe: Whisper model loaded")
    return _stt_model


def transcribe(wav_path: Path) -> Optional[str]:
    """What a listener would actually hear: Whisper ASR of the synthesized
    audio (including its mishearings — that's the point)."""
    try:
        model = _ensure_stt_model()
        _vlog(f"transcribe: loading audio {wav_path}")
        audio = _load_16k(wav_path)
        _vlog(f"transcribe: audio loaded ({len(audio)} samples); running decode")
        segments, _ = model.transcribe(audio, language="ru",
                                       beam_size=1, vad_filter=False)
        text = " ".join(s.text.strip() for s in segments).strip() or None
        _vlog(f"transcribe: decode complete → {text!r}")
        return text
    except Exception as e:
        _vlog(f"transcribe: FAILED ({type(e).__name__}: {e})")
        return None


def _build_ser_model(cfg):
    """The DUSHA checkpoint uses a mean-pool + 2-layer classification head
    (classifier.dense → classifier.out_proj) rather than the stock
    Wav2Vec2ForSequenceClassification head (projector + classifier). Loading
    it with the stock class silently discards the trained head and leaves a
    random one (constant predictions), so we mirror the exact architecture
    and load the checkpoint weights by hand (avoids the from_pretrained
    finalize machinery, which trips on a custom subclass under transformers 5.x)."""
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2Model

    class _Head(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.dense = nn.Linear(c.hidden_size, c.hidden_size)
            self.out_proj = nn.Linear(c.hidden_size, c.num_labels)

        def forward(self, x):
            return self.out_proj(torch.tanh(self.dense(x)))

    class _Model(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.wav2vec2 = Wav2Vec2Model(c)
            self.classifier = _Head(c)

        def forward(self, input_values, attention_mask=None):
            hidden = self.wav2vec2(input_values, attention_mask=attention_mask)[0]
            return self.classifier(hidden.mean(dim=1))  # mean-pool over time

    model = _Model(cfg)
    sd = torch.load(hf_hub_download(SER_MODEL, "pytorch_model.bin"),
                    map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    head_loaded = all(not k.startswith("classifier") for k in missing)
    if not head_loaded:  # the trained head didn't map → predictions would be noise
        raise RuntimeError(f"SER head failed to load (missing: {missing})")
    return model


_ser = None  # (model, feature_extractor, id2label) | False after failed load


def _ensure_ser_model():
    """Load (and memoize) the SER model. Returns the (model, fe, id2label) tuple,
    or False if the load failed (cached so we don't retry every reply). Shared by
    classify_emotion() and the startup warmup."""
    global _ser
    if _ser is not None:
        return _ser
    with _load_lock:
        if _ser is None:
            try:
                from transformers import AutoConfig, AutoFeatureExtractor

                cfg = AutoConfig.from_pretrained(SER_MODEL)
                model = _build_ser_model(cfg)
                model.eval()
                fe = AutoFeatureExtractor.from_pretrained(SER_MODEL)
                _ser = (model, fe, cfg.id2label)
            except Exception:
                _ser = False
    return _ser


def classify_emotion(wav_path: Path) -> Optional[dict]:
    """SER label for the audio — the analysis side's black-box guess at the
    emotion, comparable against the directive's ground-truth label."""
    if _ensure_ser_model() is False:
        return None
    try:
        import torch

        model, fe, id2label = _ser
        inputs = fe(_load_16k(wav_path), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs)  # custom forward returns a [1, n_labels] tensor
        probs = torch.softmax(logits[0], dim=-1)
        idx = int(probs.argmax())
        label = id2label[idx]
        return {"label": SER_LABELS_RU.get(label, label),
                "label_raw": label, "score": round(float(probs[idx]), 3)}
    except Exception:
        _ser = False  # don't retry a broken/missing model every reply
        return None


def word_error_rate(ref: str, hyp: str) -> float:
    """Word-level Levenshtein distance / reference length (punctuation and
    case stripped, ё=е): how much of the said text survived the channel."""
    def words(s):
        return re.findall(r"[а-яa-z0-9]+", s.lower().replace("ё", "е"))
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return round(prev[-1] / len(r), 3)


# --------------------------------------------------------------------------- #
# Microphone capture + playback (manual voice mode)                           #
# --------------------------------------------------------------------------- #

MIC_SAMPLE_RATE = 48000


def play_audio(wav_path: Path) -> None:
    """Play a file aloud (blocking). No-op if no audio device/backend."""
    try:
        import sounddevice as sd
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32")
        sd.play(data, sr)
        sd.wait()
    except Exception:
        pass


def record_push_to_talk(
    out_path: Path,
    prompt: str = "🎤 Нажмите Enter и говорите, затем Enter чтобы остановить",
) -> Optional[Path]:
    """Push-to-talk capture: Enter to start, Enter to stop. Records directly
    to OGG/Vorbis via ffmpeg (PulseAudio). Returns the .ogg path, or None if
    nothing was captured or ffmpeg is unavailable."""
    import shutil
    import signal
    import subprocess

    if not shutil.which("ffmpeg"):
        print("  (запись недоступна: ffmpeg не найден)")
        return None

    try:
        input(prompt + " …")
    except (EOFError, KeyboardInterrupt):
        return None

    out_path = out_path.with_suffix(".ogg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "pulse", "-i", "default",
        "-ac", "1", "-ar", str(MIC_SAMPLE_RATE),
        "-c:a", "libvorbis", "-q:a", "4",
        str(out_path),
    ]
    _vlog(f"record_push_to_talk: launching ffmpeg → {out_path}")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"  (ошибка запуска записи: {e})")
        return None

    print("  ● запись… (Enter — стоп)")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        _vlog("record_push_to_talk: sending SIGINT to ffmpeg")
        proc.send_signal(signal.SIGINT)  # ffmpeg flushes/finalises on SIGINT
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _vlog("record_push_to_talk: ffmpeg did not exit in 5 s — killing")
            proc.kill()
            proc.wait()

    size = out_path.stat().st_size if out_path.exists() else 0
    _vlog(f"record_push_to_talk: ffmpeg exited rc={proc.returncode}, "
          f"file={'exists' if out_path.exists() else 'MISSING'}, size={size} B")
    if proc.returncode not in (0, 255) or not out_path.exists() or size == 0:
        print("  (запись не удалась или пустая)")
        return None
    return out_path


# --------------------------------------------------------------------------- #
# Per-interview pipeline                                                      #
# --------------------------------------------------------------------------- #

# Speech is CPU-bound; the audio work is throttled by a semaphore (separate
# from interview/LLM concurrency, which is I/O-bound and can fan out wide).
#
# The native models (Silero/torch, faster-whisper/ctranslate2, wav2vec2) are
# NOT safe to call concurrently within one process — doing so corrupts the heap
# ("double free or corruption"). So the audio work runs in a pool of worker
# *processes*, each single-threaded: true parallelism, zero shared native state.

_exec_workers = 2          # pool size; set by set_speech_concurrency (batch only)
_executor = None
_exec_sem = None           # bounds in-flight jobs to the pool size (drives status)
_exec_lock = threading.Lock()
_inproc_lock = threading.Lock()  # serializes the in-process path (pool=False)
_atexit_done = False
# Optionally recycle each worker after this many jobs, so any torch/ctranslate2
# memory growth over a long run is reclaimed (0 = never; set e.g. SPEECH_MAX_TASKS=64
# if you observe creeping memory). The self-healing pool already survives a
# worker dying, so this is just proactive insurance. Each worker holds ~2.5 GB
# of models — the binding constraint is RAM, not CPU; keep concurrency modest.
_max_tasks = int(os.environ.get("SPEECH_MAX_TASKS", "0"))


def set_speech_concurrency(n: int) -> None:
    """How many interviews do audio work at once. The work runs in that many
    separate processes (the native models corrupt memory if called concurrently
    in one process). Each worker loads its own ~2.5 GB of models, so this is a
    RAM knob first and a CPU knob second — distinct from interview (-c)
    concurrency, which is I/O-bound on the LLM. Call before workers start."""
    global _exec_workers, _exec_sem
    _exec_workers = max(1, n)
    _exec_sem = threading.Semaphore(_exec_workers)  # stable across pool rebuilds
    _rebuild_executor()  # rebuilt at the new size on next use


def _sem() -> threading.Semaphore:
    global _exec_sem
    if _exec_sem is None:
        with _exec_lock:
            if _exec_sem is None:
                _exec_sem = threading.Semaphore(_exec_workers)
    return _exec_sem


def _get_executor():
    """The process pool, (re)built lazily. Kept separate from `_sem` so a
    rebuild after a worker crash doesn't disturb the concurrency accounting."""
    global _executor, _atexit_done
    if _executor is None:
        with _exec_lock:
            if _executor is None:
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                # spawn (not fork): fresh interpreters, no fork+torch hazards
                ctx = multiprocessing.get_context("spawn")
                kwargs = {"max_tasks_per_child": _max_tasks} if _max_tasks > 0 else {}
                _executor = ProcessPoolExecutor(
                    max_workers=_exec_workers, mp_context=ctx,
                    initializer=_worker_init, **kwargs)
                if not _atexit_done:
                    import atexit
                    atexit.register(_rebuild_executor)
                    _atexit_done = True
    return _executor


def _rebuild_executor() -> None:
    """Discard the current pool (e.g. after a worker segfaults, which marks the
    whole ProcessPoolExecutor broken). The next _get_executor() builds a fresh
    one — so a single crash costs one job + a model reload, not the whole run."""
    global _executor
    with _exec_lock:
        old, _executor = _executor, None
    if old is not None:
        old.shutdown(wait=False, cancel_futures=True)


def _worker_init() -> None:
    """Each speech worker process: redirect stdout/stderr (fd 1 & 2) to a log
    file. torch.hub / Silero / HuggingFace print model-load chatter straight to
    those fds, which would otherwise scribble over the parent's curses TUI."""
    import os
    import tempfile

    global _vlog_fh
    path = os.path.join(tempfile.gettempdir(), f"speech_worker_{os.getpid()}.log")
    # Preserve the real console (parent's stderr) before redirecting, so that
    # _vlog diagnostics still reach the terminal even though the model-load
    # chatter on fd 1 & 2 goes to the per-worker log file. Only consumed by
    # _vlog, which is itself gated on SPEECH_VERBOSE — silent by default.
    _vlog_fh = os.fdopen(os.dup(2), "w", buffering=1)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    _configure_torch()


def _timed(fn):
    import time
    t0 = time.time()
    result = fn()
    return result, round(time.time() - t0, 1)


# --- audio jobs (run in a worker process OR in-process; plain top-level
#     functions so ProcessPoolExecutor can pickle them by reference) --------- #

def _job_reply(text, directive_dict, speaker, wav_path, do_stt, do_ser) -> dict:
    """AI patient: TTS → analyze → (STT) → (SER) for one reply. Writes the OGG
    archive next to wav_path; returns metadata only (audio stays on disk)."""
    _configure_torch()
    directive = VoiceDirective.from_dict(directive_dict)
    wav = Path(wav_path)
    t = {}
    _, t["tts"] = _timed(lambda: synthesize(text, directive, wav, speaker=speaker))
    feats, t["analyze"] = _timed(lambda: analyze(wav, text))
    stt_text, t["stt"] = _timed(lambda: transcribe(wav)) if do_stt else (None, 0)
    ser, t["ser"] = _timed(lambda: classify_emotion(wav)) if do_ser else (None, 0)
    ogg = _to_ogg(wav)
    return {"ogg": ogg.name, "features": feats.to_dict(),
            "stt_text": stt_text, "ser": ser, "timings": t}


def _job_recording(wav_path, do_ser) -> dict:
    """Human patient (manual voice mode): STT → analyze → (SER) for a mic WAV."""
    _configure_torch()
    wav = Path(wav_path)
    _vlog(f"_job_recording: start, file={wav}, exists={wav.exists()}, "
          f"size={wav.stat().st_size if wav.exists() else 'N/A'}")
    t = {}
    _vlog("_job_recording: starting STT (transcribe)")
    stt_text, t["stt"] = _timed(lambda: transcribe(wav))
    _vlog(f"_job_recording: STT done in {t['stt']:.1f}s → {stt_text!r}")
    _vlog("_job_recording: starting prosody analysis (analyze)")
    feats, t["analyze"] = _timed(lambda: analyze(wav, stt_text or ""))
    _vlog(f"_job_recording: analyze done in {t['analyze']:.1f}s")
    if do_ser:
        _vlog("_job_recording: starting SER (classify_emotion)")
        ser, t["ser"] = _timed(lambda: classify_emotion(wav))
        _vlog(f"_job_recording: SER done in {t['ser']:.1f}s → {ser}")
    else:
        ser, t["ser"] = None, 0
    _vlog("_job_recording: converting to OGG (_to_ogg)")
    ogg = _to_ogg(wav)
    _vlog(f"_job_recording: done, ogg={ogg}")
    return {"ogg": ogg.name, "features": feats.to_dict(),
            "stt_text": stt_text, "ser": ser, "timings": t}


def _job_warmup(do_tts, do_stt, do_ser) -> dict:
    """Force the (cached) native models to load in the worker *now*, so the first
    real turn isn't blocked behind a multi-second/-minute model load — and any
    load failure (e.g. an unreachable HF Hub) surfaces at startup, before the
    human has recorded anything, rather than mid-interview."""
    _configure_torch()
    loaded = []
    if do_tts:
        _vlog("warmup: loading TTS (Silero)…")
        _load_tts()
        loaded.append("tts")
    if do_stt:
        _vlog("warmup: loading STT (Whisper)…")
        _ensure_stt_model()
        loaded.append("stt")
    if do_ser:
        _vlog("warmup: loading SER…")
        loaded.append("ser" if _ensure_ser_model() is not False else "ser(failed)")
    _vlog(f"warmup: done ({', '.join(loaded) or 'nothing'})")
    return {"loaded": loaded}


def _job_interviewer(text, speaker, wav_path) -> dict:
    """One interviewer line synthesized to audio (fixed neutral voice)."""
    _configure_torch()
    wav = Path(wav_path)
    _, dt = _timed(lambda: synthesize(text, VoiceDirective(), wav, speaker=speaker))
    ogg = _to_ogg(wav)
    return {"ogg": ogg.name, "timings": {"tts": dt}}


def _fmt_timings(t: dict) -> str:
    order = [("tts", "озв"), ("analyze", "анлз"), ("stt", "STT"), ("ser", "SER")]
    return " ".join(f"{lbl} {t[k]:.0f}с" for k, lbl in order if t.get(k))


# Coarse per-interview status, reported via SpeechPipeline.on_status so a
# scoreboard can show where each interview is spending its time.
STATUS_AI = "ai"                  # streaming / waiting on the LLM
STATUS_SPEECH_WAIT = "speech_wait"  # blocked on a speech slot
STATUS_SPEECH = "speech"          # actively synthesizing / analyzing audio

_FEMALE_SPEAKERS = ("baya", "kseniya", "xenia")
_MALE_SPEAKERS = ("aidar", "eugene")
# Fixed neutral voice the interviewer is rendered in (so the full interview,
# both sides, exists as audio). Env-overridable.
INTERVIEWER_SPEAKER = os.environ.get("SPEECH_INTERVIEWER_VOICE", "eugene")


def pick_speaker(persona_id: str, short_name: str,
                 override: Optional[str] = None) -> str:
    """Stable per-persona Silero voice: card override, else gender from the
    Russian first name (female names end in -а/-я), hashed into the pool."""
    if override:
        return override
    pool = _FEMALE_SPEAKERS if short_name.strip()[-1:].lower() in "ая" else _MALE_SPEAKERS
    return pool[zlib.crc32(persona_id.encode()) % len(pool)]


class SpeechPipeline:
    """One interview's speech loop: each patient reply is synthesized with the
    patient's current voice directive, the audio is measured, and the
    measurement (depending on `expose`) is appended to what the interviewer
    sees. Audio + records are persisted by output_writer.write_all(speech=...).

    expose: features | emotion | both | none — what the interviewer sees
    (acoustic measurements, the black-box SER label, both, or nothing).
    The analyzers never see the directive — it is stored in records purely
    as ground truth for evaluation. SER runs regardless of expose (the
    records need it for evaluation); it just isn't shown unless asked.

    stt=True: the interviewer receives the Whisper transcription of the
    audio instead of the patient's original text — it only ever knows what
    survived the acoustic channel, mishearings included.
    """

    def __init__(self, speaker: str = "xenia", expose: str = "features",
                 stt: bool = False, pool: bool = False,
                 ser: Optional[bool] = None,
                 on_progress: Optional[Callable[[str], None]] = None,
                 on_status: Optional[Callable[[str], None]] = None,
                 crash_handler: Optional[Callable[[int], bool]] = None,
                 work_dir: Optional[Path] = None):
        self.speaker = speaker
        self.expose = expose
        self.stt = stt
        # Called after the audio worker dies (native segfault / OOM) and the pool
        # is rebuilt: crash_handler(attempt) -> retry this job?  Interactive mode
        # prompts the human; batch sleeps with exponential backoff + jitter.
        # Default (None): retry exactly once, matching the prior self-healing.
        self.crash_handler = crash_handler
        # Whether to run the (expensive, low-value) SER step. Defaults to the
        # SPEECH_RUN_SER config flag; pass ser=True/False to override per run.
        self.run_ser = RUN_SER if ser is None else ser
        # pool=True runs audio in worker processes (batch: many interviews share
        # one process and the native models aren't thread-safe). pool=False runs
        # in-process (interactive: a single interview, single thread).
        self.pool = pool
        self.on_progress = on_progress         # fine step labels ("озв 2с anlz 1с …")
        self.on_status = on_status             # coarse STATUS_* transitions
        self.records: list[dict] = []          # patient replies (→ JSON "replies")
        self.interviewer_records: list[dict] = []  # interviewer lines (→ "interviewer_lines")
        self.duet = False                      # both sides human-voiced (hide AI scaffolding)
        # A caller doing checkpoint/resume passes a stable work_dir so the per-turn
        # audio clips survive a crash (a temp dir would be lost); otherwise a
        # throwaway temp dir is fine. Clips are kept as separate files either way.
        if work_dir is not None:
            self.work_dir = Path(work_dir)
            self.work_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.work_dir = Path(tempfile.mkdtemp(prefix="interview_speech_"))

    def restore_records(self, records: list, interviewer_records: list) -> None:
        """Re-seed the per-turn audio records from a checkpoint, so a resumed
        interview keeps the clips already recorded (their files live in the
        stable work_dir) and new turns number on from there."""
        self.records = records or []
        self.interviewer_records = interviewer_records or []

    def warmup(self, tts: bool, stt: bool, ser: Optional[bool] = None) -> list:
        """Preload the native models this interview will need *before* the first
        turn, so the human isn't left waiting after recording a reply (and a load
        failure — e.g. an unreachable HF Hub — surfaces up front). Loads in the
        worker (pool) or in-process, same as a real job. Returns the list of
        models loaded (empty on failure)."""
        do_ser = self.run_ser if ser is None else ser
        if not (tts or stt or do_ser):
            return []
        res = self._dispatch(_job_warmup, (tts, stt, do_ser))
        return res["loaded"] if res else []

    def _run_job(self, fn, *args) -> Optional[dict]:
        """Execute one audio job (synthesis/analysis), returning its result dict
        (None on failure). Bounds in-flight work and drives the wait→active→AI
        status. pool=True dispatches to the process pool (crash-isolated, true
        parallelism); pool=False runs in-process under a lock."""
        if self.on_status:
            self.on_status(STATUS_SPEECH_WAIT)
        lock = _sem() if self.pool else _inproc_lock
        _vlog(f"_run_job: waiting for lock (pool={self.pool}, fn={fn.__name__})")
        lock.acquire()
        if self.on_status:
            self.on_status(STATUS_SPEECH)
        if self.on_progress:
            self.on_progress("обработка речи…")
        _vlog(f"_run_job: dispatching {fn.__name__} args={[str(a)[:60] for a in args]}")
        try:
            result = self._dispatch(fn, args)
        finally:
            lock.release()
            if self.on_status:
                self.on_status(STATUS_AI)
        _vlog(f"_run_job: {fn.__name__} returned {'result' if result else 'None'}")
        if self.on_progress:
            self.on_progress(_fmt_timings(result["timings"]) if result
                             else "⚠ ошибка речи")
        return result

    def _dispatch(self, fn, args) -> Optional[dict]:
        if not self.pool:
            try:
                return fn(*args)
            except Exception:
                return None
        # A worker can still die natively (a libsndfile/torch segfault, or the
        # OOM killer under memory pressure), which breaks the whole pool. Rebuild
        # once and (per crash_handler) retry so one crash doesn't silently turn
        # the rest of the batch into text-only interviews.
        from concurrent.futures.process import BrokenProcessPool
        attempt = 0
        while True:
            attempt += 1
            try:
                return _get_executor().submit(fn, *args).result()
            except BrokenProcessPool:
                _rebuild_executor()  # next _get_executor() builds a fresh pool
                if self.on_progress:
                    self.on_progress("⚠ сбой процесса речи")
                # crash_handler decides whether to retry (interactive: ask the
                # human; batch: backoff + jitter). Default: retry once.
                retry = (self.crash_handler(attempt) if self.crash_handler
                         else attempt < 2)
                if not retry:
                    return None
            except Exception:
                return None

    # -- patient side ------------------------------------------------------- #

    def process(self, text: str, directive_dict: Optional[dict],
                log: Optional[Callable[[str, str], None]] = None) -> str:
        """AI patient: synthesize the reply with its voice directive, measure
        it, and return the content the interviewer receives (raw text on
        failure)."""
        if not text.strip():
            return text
        n = len(self.records) + 1
        directive = VoiceDirective.from_dict(directive_dict or {})
        wav = self.work_dir / f"reply_{n:02d}.wav"
        res = self._run_job(_job_reply, text, dataclasses.asdict(directive),
                            self.speaker, str(wav), self.stt, self.run_ser)
        if res is None:
            if log:
                log("🎙 Просодия", "(ошибка синтеза/анализа)")
            return text
        feats = ProsodyFeatures(**res["features"])
        stt_text, ser = res["stt_text"], res["ser"]
        wer = word_error_rate(text, stt_text) if stt_text else None
        return self._record_patient(n, res["ogg"], text, stt_text, wer, ser, feats,
                                    dataclasses.asdict(directive), log, res["timings"])

    def process_recording(self, wav_path: Path,
                          log: Optional[Callable[[str, str], None]] = None) -> str:
        """Human patient (manual voice mode): the reply is an actual mic
        recording. There is no synthesis and no ground-truth text — the
        patient's words come from STT — so `directive` is None and WER is
        undefined. Returns the content (transcript + exposed prosody) the
        interviewer receives."""
        n = len(self.records) + 1
        res = self._run_job(_job_recording, str(wav_path), self.run_ser)
        if res is None:
            if log:
                log("🎙 Просодия", "(ошибка анализа записи)")
            return "(не удалось распознать запись)"
        feats = ProsodyFeatures(**res["features"])
        stt_text, ser = res["stt_text"], res["ser"]
        text = stt_text or "(неразборчиво)"
        return self._record_patient(n, res["ogg"], text, stt_text, None, ser, feats,
                                    None, log, res["timings"])

    def process_acted(self, wav_path: Path, agent_directive: Optional[dict],
                      agent_text: str,
                      log: Optional[Callable[[str, str], None]] = None) -> str:
        """Voice-acting mode: a human voices the AI patient's drafted reply (and
        may improvise). The mic recording is the measured signal; the agent's
        voice directive is the ground-truth *intent*; the drafted text is
        compared against the ASR to quantify how far the human diverged from the
        script. Returns the interviewer-facing content (ASR + exposed prosody)."""
        n = len(self.records) + 1
        res = self._run_job(_job_recording, str(wav_path), self.run_ser)
        if res is None:
            if log:
                log("🎙 Просодия", "(ошибка анализа записи)")
            return "(не удалось распознать запись)"
        feats = ProsodyFeatures(**res["features"])
        stt_text, ser = res["stt_text"], res["ser"]
        spoken = stt_text or "(неразборчиво)"
        divergence = (word_error_rate(agent_text, stt_text)
                      if agent_text and stt_text else None)
        # directive kept as ground-truth intent; wer is N/A (the human IS the
        # source of truth, so there is nothing to "mis-hear" against).
        content = self._record_patient(n, res["ogg"], spoken, stt_text, None, ser,
                                       feats, agent_directive or None, log,
                                       res["timings"])
        rec = self.records[-1]
        rec["agent_text"] = agent_text
        rec["divergence"] = divergence
        rec["acted"] = True
        return content

    def _record_patient(self, n, wav_name, text, stt_text, wer, ser, feats,
                        directive, log, timings=None) -> str:
        """Store one patient-reply record and build the interviewer-facing
        content. Shared by the synthesized (process) and recorded
        (process_recording) paths."""
        ser_str = f"эмоция голоса (SER): {ser['label']} ({ser['score']:.2f})" if ser else ""
        inner = []
        if self.expose in ("features", "both"):
            inner.append(_feature_summary(feats))
        if self.expose in ("emotion", "both") and ser_str:
            inner.append(ser_str)
        exposed = f"[ПРОСОДИЯ: {'; '.join(inner)}]" if inner else ""

        self.records.append({
            "turn": n, "wav": wav_name, "text": text, "stt_text": stt_text,
            "wer": wer, "ser": ser, "directive": directive,
            "features": feats.to_dict(), "exposed": exposed or None,
            "timings": timings or {},
        })
        if log:
            log("🎙 Просодия", format_for_interviewer(feats)
                + (f" · {ser_str}" if ser_str else ""))
            if stt_text is not None and wer is not None:
                log("👂 Услышано (STT)", f"{stt_text} · WER {wer:.0%}")
            elif stt_text is not None and directive is None:
                log("👂 Распознано (STT)", stt_text)

        # recorded replies have text == stt_text, so this yields the STT either way
        content = stt_text if (self.stt and stt_text) or directive is None else text
        return (content or text) + (f"\n\n{exposed}" if exposed else "")

    # -- interviewer side --------------------------------------------------- #

    def voice_interviewer(self, text: str,
                          log: Optional[Callable[[str, str], None]] = None,
                          play: bool = False) -> None:
        """Render an interviewer line to audio (fixed neutral voice) so the
        full interview exists as a recording. In manual voice mode `play=True`
        speaks it aloud for the human patient."""
        if not text.strip():
            return
        n = len(self.interviewer_records) + 1
        wav = self.work_dir / f"interviewer_{n:02d}.wav"
        res = self._run_job(_job_interviewer, text, INTERVIEWER_SPEAKER, str(wav))
        if res is None:
            if log:
                log("🎙 Голос интервьюера", "(ошибка синтеза)")
            return
        if play:  # in the main process, after the worker wrote the file
            play_audio(self.work_dir / res["ogg"])
        self.interviewer_records.append({"turn": n, "wav": res["ogg"], "text": text})

    def process_interviewer_recording(self, wav_path: Path, draft: str,
                                      log: Optional[Callable[[str, str], None]] = None) -> str:
        """Duet mode: a human voices the interviewer's drafted question. Analyse
        + transcribe the recording (no SER for the interviewer) and archive it.
        Returns the ASR text (the draft on failure)."""
        n = len(self.interviewer_records) + 1
        res = self._run_job(_job_recording, str(wav_path), False)
        if res is None:
            if log:
                log("🎙 Интервьюер", "(ошибка анализа записи)")
            return draft
        feats = ProsodyFeatures(**res["features"])
        stt_text = res["stt_text"] or draft
        self.interviewer_records.append({
            "turn": n, "wav": res["ogg"], "text": stt_text,
            "stt_text": res["stt_text"], "features": feats.to_dict(),
            "draft": draft, "acted": True, "timings": res["timings"],
        })
        if log:
            log("🎙 Интервьюер (просодия)", format_for_interviewer(feats))
        return stt_text


# --------------------------------------------------------------------------- #
# Prompt blocks for the two agents (speech mode only)                         #
# --------------------------------------------------------------------------- #

INTERVIEWER_SPEECH_PROMPT = """\
## Просодия (акустические измерения голоса пациента)
К репликам пациента прилагается блок «[ПРОСОДИЯ: …]». Это НЕ слова пациента,
а объективные измерения его голоса: темп речи, паузы, высота (F0), громкость.
Используй их как клинические сигналы:
- Замедление темпа, длинные паузы, тихий и низкий голос — признаки
  неуверенности, тревоги или утаивания. Задай мягкий уточняющий зонд.
- Особенно важно РАСХОЖДЕНИЕ слов и голоса: «всё нормально», сказанное тихо,
  медленно и с паузами, — повод уточнить, всё ли действительно нормально.
- Заметные просодические сдвиги фиксируй через add_observation
  (например: «при вопросе о лекарствах — длинная пауза, голос стал тише»).
Не сообщай пациенту, что его голос анализируется."""

INTERVIEWER_STT_PROMPT = """\
## Распознавание речи
Текст реплик пациента получен автоматическим распознаванием речи (ASR) из
аудио и может содержать ошибки: пропущенные или искажённые слова, неверные
числа и названия. Если ключевая информация выглядит искажённой или
противоречивой — переспроси пациента, прежде чем кодировать переменную."""

INTERVIEWER_DUET_PROMPT = """\
## Озвучивание живым человеком
Твои вопросы (talk_to_user) вслух произносит живой интервьюер-человек. Он может
перефразировать или сократить формулировку. В истории сохраняется то, что он
РЕАЛЬНО произнёс (распознавание речи). Считай это своими словами и продолжай
вести интервью по протоколу, не переспрашивая себя и не извиняясь за
формулировку. Кодирование рубрики веди как обычно — по содержанию ответов.
История может выглядеть отрывочной из-за распознавания речи — НЕ подражай этому
стилю: формулируй свои вопросы полно и чётко."""


PATIENT_VOICE_PROMPT = """\
## Голос
Твои реплики будут озвучены синтезом речи. Управляй голосом через инструмент
set_voice: темп, высота, паузы, громкость и эмоция. Настройка действует на все
последующие реплики, пока не изменишь её.
Голос должен отражать состояние персонажа В МОМЕНТЕ:
- разговор приближается к тому, что персонаж скрывает или чего стесняется, —
  речь замедляется, появляются паузы, голос тише и ниже;
- тема безопасная или персонаж освоился — голос возвращается к обычному;
- раздражение или защита — быстрее и громче.
Меняй голос по ходу интервью; не держи одну настройку всё время. Слова при
этом могут оставаться сдержанными — пусть голос выдаёт то, чего персонаж
не говорит прямо."""


PATIENT_ACTING_PROMPT = """\
## Озвучивание живым человеком (важно)
Твои реплики вслух произносит живой человек — актёр озвучки. Он может
перефразировать, сократить, оговориться или сказать что-то своё, отличное от
твоего черновика. В историю диалога попадает РАСПОЗНАННЫЙ (ASR) его голос — и
именно это считается тем, что персонаж реально сказал, даже если распознавание
не идеально.
Правила:
- Считай уже прозвучавшие слова СВОИМИ собственными и продолжай естественно от
  них, а не от своего исходного черновика.
- НЕ поправляй себя и не противоречь сказанному: если в реплике оказалось другое
  имя, число или формулировка — прими это как факт о персонаже и продолжай в
  образе. Не говори «я оговорился», «на самом деле меня зовут иначе» и т.п.
- Мелкие искажения распознавания просто игнорируй и веди разговор дальше.
- ВАЖНО про стиль: история диалога может выглядеть отрывочной, с обрывами слов и
  ошибками распознавания. НЕ подражай этому рваному стилю. Свои реплики всегда
  формулируй ПОЛНО, связно и естественно — как живой пациент в разговоре. Не
  сокращай и не оставляй реплику пустой; если сказать нечего по сути — всё равно
  ответь в образе хотя бы одной живой фразой."""


# --------------------------------------------------------------------------- #
# Interviewer-facing summary                                                  #
# --------------------------------------------------------------------------- #

def _feature_summary(f: ProsodyFeatures) -> str:
    parts = []
    if f.articulation_rate_sps is not None:
        parts.append(f"темп {f.articulation_rate_sps} слог/с")
    if f.pause_count:
        parts.append(f"пауз: {f.pause_count} (макс {f.pause_max_s} с)")
    else:
        parts.append("без пауз")
    parts.append(f"F0 {f.f0_mean_hz:.0f}±{f.f0_sd_hz:.0f} Гц")
    parts.append(f"громкость {f.intensity_mean_db:.0f} дБ")
    return "; ".join(parts)


def format_for_interviewer(f: ProsodyFeatures) -> str:
    """Compact Russian one-liner appended to the patient's utterance."""
    return "[ПРОСОДИЯ: " + _feature_summary(f) + "]"


# --------------------------------------------------------------------------- #
# Self-test: does the directive survive synthesis and come back out?          #
# --------------------------------------------------------------------------- #

SELFTEST_TEXT = (
    "Ну, в целом всё нормально, давление я, честно говоря, не измерял уже давно."
)

SELFTEST_CASES = {
    "confident": VoiceDirective(
        tempo="быстрый", pitch="обычный", pauses="нет",
        volume="обычно", emotion="спокойствие",
    ),
    "hesitant": VoiceDirective(
        tempo="медленный", pitch="низкий", pauses="длинные",
        volume="тихо", emotion="тревога",
    ),
}


def selftest(out_dir: Path) -> bool:
    print(f"Synthesizing {len(SELFTEST_CASES)} variants of: «{SELFTEST_TEXT}»\n")
    feats: dict[str, ProsodyFeatures] = {}
    for name, directive in SELFTEST_CASES.items():
        wav = out_dir / f"selftest_{name}.wav"
        synthesize(SELFTEST_TEXT, directive, wav)
        feats[name] = analyze(wav, SELFTEST_TEXT)
        print(f"  {name:>10}: {wav}")
        print(f"             {format_for_interviewer(feats[name])}")

    c, h = feats["confident"], feats["hesitant"]
    checks = {
        "hesitant is slower (longer duration)": h.duration_s > c.duration_s * 1.15,
        "hesitant has more pause time": h.pause_total_s > c.pause_total_s,
        "hesitant has a long pause (>0.5s)": h.pause_max_s > 0.5,
        "hesitant is lower-pitched": h.f0_mean_hz < c.f0_mean_hz,
        "hesitant is quieter": h.intensity_mean_db < c.intensity_mean_db - 3,
        "hesitant articulates slower": (
            h.articulation_rate_sps is not None
            and c.articulation_rate_sps is not None
            and h.articulation_rate_sps < c.articulation_rate_sps
        ),
    }
    print("\nSignal-recovery checks:")
    for desc, ok in checks.items():
        print(f"  {'✅' if ok else '❌'} {desc}")

    (out_dir / "selftest_features.json").write_text(
        json.dumps({k: v.to_dict() for k, v in feats.items()},
                   ensure_ascii=False, indent=2)
    )
    passed = sum(checks.values())
    print(f"\n{passed}/{len(checks)} checks passed; "
          f"features → {out_dir / 'selftest_features.json'}")
    return passed == len(checks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="synthesize confident vs hesitant and verify the "
                         "analyzers can tell them apart")
    ap.add_argument("--out", default="/tmp/speech_selftest",
                    help="output dir for selftest audio")
    args = ap.parse_args()
    if args.selftest:
        ok = selftest(Path(args.out))
        raise SystemExit(0 if ok else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
