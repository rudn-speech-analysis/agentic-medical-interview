"""Interactive CLI: watch the AI interviewer and AI patient talk to each other.

Usage:
    python -m agentifier.main                 # random persona, AI patient
    python -m agentifier.main --persona 1     # pick persona by index/id/name
    python -m agentifier.main --list          # list personas and exit
    python -m agentifier.main --manual        # human plays the patient
    python -m agentifier.main --debug         # show tool calls + rubric encoding
    python -m agentifier.main --no-commentary # hide agents' out-of-character remarks

Audio work (TTS/analysis/STT) runs in a separate worker process even here (see
SpeechPipeline pool=True): a native crash/OOM in those libraries is then
contained to the worker and we can prompt to retry, instead of taking down the
whole interview. This is why the module guards execution behind
`if __name__ == "__main__"` — spawned workers must not re-run the interview.
"""

import argparse
import os
import sys
import textwrap

import openai

from agentifier import checkpoint, output_writer, rubric, speech
from agentifier.persona_loader import list_personas, load_persona, random_variation
from agentifier.interviewee import Interviewee
from agentifier.session import run_interview
from agentifier.display import (
    DIM, RESET, BOLD, CYAN, GREEN, YELLOW, label, type_out, stream_printer, aside,
)

parser = argparse.ArgumentParser(description="AI ↔ AI медицинское интервью")
parser.add_argument("--persona", "-p", default=None, help="индекс/id/имя персонажа (по умолчанию случайный)")
parser.add_argument("--list", "-l", action="store_true", help="показать персонажей и выйти")
parser.add_argument("--manual", "-m", action="store_true", help="пациента играет человек")
parser.add_argument("--author", default=None,
                    help="имя того, кто провёл/записал интервью (для атрибуции "
                         "записей); сохраняется в метаданных и просодии")
parser.add_argument("--debug", "-d", action="store_true", help="показывать инструменты и кодирование")
parser.add_argument("--no-commentary", dest="commentary", action="store_false",
                    help="скрыть закадровые ремарки агентов («что я делаю и почему»)")
parser.add_argument("--vary", action="store_true",
                    help="добавить случайную вариацию настроения пациента")
parser.add_argument("--speech", action="store_true",
                    help="озвучивать реплики пациента (Silero TTS) и передавать "
                         "интервьюеру просодические измерения; требует .venv "
                         "с requirements-speech.txt")
parser.add_argument("--stt", action="store_true",
                    help="интервьюер получает Whisper-распознавание аудио вместо "
                         "исходного текста пациента (чистота эксперимента; "
                         "только вместе с --speech)")
parser.add_argument("--voice-acting", "--act", dest="voice_acting", action="store_true",
                    help="режим озвучки: персонаж-агент сочиняет реплику и режиссуру "
                         "голоса, а человек читает её вслух в микрофон (актёр озвучки); "
                         "распознанный голос становится тем, что сказал пациент")
parser.add_argument("--duet", action="store_true",
                    help="дуэт: ОБЕ стороны озвучивают люди (разговор двух человек). "
                         "Агенты по-прежнему сочиняют реплики и кодируют рубрику, но "
                         "оба голоса — живые; в HTML остаются только записанные и "
                         "распознанные реплики (без черновиков/режиссуры/ремарок ИИ)")
parser.add_argument("--resume", default=None, metavar="ФАЙЛ",
                    help="продолжить прерванное интервью из файла-чекпойнта "
                         "(output/checkpoints/…). Персонаж и режим берутся из чекпойнта; "
                         "укажите те же флаги режима (--speech/--act/--duet/--manual)")
parser.add_argument("--no-checkpoint", dest="checkpoint", action="store_false",
                    help="не сохранять чекпойнты для возобновления")

# Run-time state shared between the display hooks / patient sources below and
# main(); assigned in main() (declared global there) so that worker processes
# re-importing this module never execute the interview.
DEBUG = False
COMMENTARY = True
HUMAN_PRESENT = False
persona = None
speech_pipeline = None
ai_patient = None


def _diag(text: object) -> None:
    if DEBUG:
        for line in str(text).split("\n"):
            print(f"{DIM}  {line}{RESET}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Display hooks
# ---------------------------------------------------------------------------

def on_say(text: str) -> None:
    print(f"\n{label(CYAN, 'Интервьюер')}", end="", flush=True)
    type_out(text)
    # In speech mode, voice the interviewer too (full interview as audio);
    # when a human is present (manual/acting) play it aloud so they hear the question.
    if speech_pipeline is not None and speech._envflag("SPEECH_INTERVIEWER_SYNTH", True):
        speech_pipeline.voice_interviewer(text, play=HUMAN_PRESENT)


def on_commentary(who: str, text: str) -> None:
    if COMMENTARY:
        aside(who, text)
    else:
        _diag(f"💭 {text[:300]}")


def supervisor_input(question: str) -> str:
    print(f"\n{YELLOW}🙋 Пациент спрашивает супервизора:{RESET} {question}")
    try:
        ans = input(f"{YELLOW}супервизор > {RESET}")
    except (EOFError, KeyboardInterrupt):
        return ""
    print(f"{DIM}  (уточнение сохранено в карточке персонажа){RESET}")
    return ans


def _speech_crash_handler(attempt: int) -> bool:
    """Interactive crash policy: when the audio worker dies (native segfault /
    OOM), pause and ask the human whether to retry this turn's processing. The
    worker pool has already been rebuilt by the caller, so 'yes' reloads the
    models and retries; 'no' continues the interview without this turn's audio."""
    print(f"\n{YELLOW}⚠ Обработка речи аварийно завершилась (попытка {attempt}). "
          f"Вероятная причина — нехватка памяти (закройте лишние программы).{RESET}")
    try:
        ans = input(f"{YELLOW}Повторить обработку этой реплики? "
                    f"[Enter = да / n = пропустить] {RESET}").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans not in ("n", "no", "н", "нет")


# ---------------------------------------------------------------------------
# Patient source: AI persona agent, or the human in --manual mode
# ---------------------------------------------------------------------------

def _human_patient(_message, _log):
    try:
        return input(f"\n{label(GREEN, 'Пациент')}")
    except (EOFError, KeyboardInterrupt):
        raise KeyboardInterrupt


# In voice mode, _voice_patient records + analyses the answer and stashes the
# interviewer-facing content here so _annotate_voice can hand it over without
# re-processing the audio.
_pending_voice: dict[str, str] = {}


def _voice_patient(_message, log):
    """Record the human patient's spoken answer, analyse + transcribe it."""
    n = len(speech_pipeline.records) + 1
    wav = speech.record_push_to_talk(speech_pipeline.work_dir / f"reply_{n:02d}.ogg")
    if wav is None:  # no mic / nothing captured → fall back to typed input
        try:
            text = input(f"{label(GREEN, 'Пациент (текст)')}")
        except (EOFError, KeyboardInterrupt):
            raise KeyboardInterrupt
        _pending_voice["content"] = text
        return text
    content = speech_pipeline.process_recording(wav, log)
    _pending_voice["content"] = content
    if len(speech_pipeline.records) < n:  # analysis failed → no record appended
        print(f"{YELLOW}  (запись не распознана/не проанализирована){RESET}")
        return content
    rec = speech_pipeline.records[-1]
    reply = rec.get("stt_text") or "(неразборчиво)"
    print(f"\n{label(GREEN, 'Пациент')}{reply}")
    if rec.get("exposed"):
        print(f"{DIM}  🎙 {rec['exposed']}{RESET}")
    return reply


def _annotate_voice(reply, _log):
    return _pending_voice.pop("content", reply)


def _make_ai_patient():
    interviewee = Interviewee(
        persona, supervisor_input, on_aside=None,
        variation=random_variation() if args.vary else None,
        speech=speech_pipeline is not None,
    )

    def patient(message, log):
        def on_aside(note: str) -> None:
            if COMMENTARY:
                aside("Пациент", note)
            log("💭 Пациент", note)  # always record, even when hidden from view
        interviewee.on_aside = on_aside

        emit = stream_printer()
        started = False

        def on_chunk(chunk: str) -> None:
            nonlocal started
            if not started:
                print(f"\n{label(GREEN, 'Пациент')}", end="", flush=True)
                started = True
            emit(chunk)

        reply = interviewee.respond(message, on_chunk=on_chunk)
        if started:
            print()
        return reply

    return patient, interviewee


_VOICE_FIELDS = (("tempo", "темп"), ("pitch", "высота"), ("pauses", "паузы"),
                 ("volume", "громкость"), ("emotion", "эмоция"))


def _print_stage_directions(text: str, voice: dict) -> None:
    """Show the human voice actor the line to read and how to read it."""
    print(f"\n{BOLD}{CYAN}┌─ ПРОЧИТАЙТЕ ВСЛУХ ───────────────────────────{RESET}")
    for line in textwrap.wrap(text, 62) or [""]:
        print(f"{CYAN}│{RESET} {line}")
    bits = [f"{ru}: {voice[k]}" for k, ru in _VOICE_FIELDS if voice.get(k)]
    if bits:
        print(f"{CYAN}│{RESET} {DIM}🎭 {' · '.join(bits)}{RESET}")
    print(f"{CYAN}└──────────────────────────────────────────────{RESET}")
    print(f"{DIM}  Enter → говорите → Enter. Можно сказать своё — агент продолжит "
          f"от того, что услышит.{RESET}")


def _make_voice_acting_patient():
    """The persona agent drafts a reply + voice directive; a human reads it
    aloud (and may diverge). The recognised voice becomes the patient's reply,
    and the agent's history is rewritten to it so it continues from what was
    actually said."""
    interviewee = Interviewee(
        persona, supervisor_input, on_aside=None,
        variation=random_variation() if args.vary else None,
        speech=True, voice_acting=True,
    )
    # Read at runtime (config.env is loaded by now): clean the ASR before folding
    # it into the agent's memory so recognition noise doesn't degrade its drafts.
    clean_enabled = speech._envflag("SPEECH_CLEAN_ASR", False)

    def patient(message, log):
        def on_aside(note: str) -> None:
            if COMMENTARY:
                aside("Пациент", note)
            log("💭 Пациент", note)
        interviewee.on_aside = on_aside

        # 1. the agent drafts the line + sets its voice directive
        emit = stream_printer()
        started = False

        def on_chunk(chunk: str) -> None:
            nonlocal started
            if not started:
                print(f"\n{label(DIM, 'Агент-подсказка')}", end="", flush=True)
                started = True
            emit(chunk)

        draft = interviewee.respond(message, on_chunk=on_chunk)
        if started:
            print()

        def _commit_memory(spoken: str) -> None:
            """Fold what the human actually said into the agent's memory so it
            continues from there. With SPEECH_CLEAN_ASR on, normalize the ASR
            first (fix recognition noise, keep meaning) so a faithful reading
            doesn't drag the agent's later drafts toward a degraded style."""
            mem = spoken
            if clean_enabled and spoken:
                print(f"{DIM}  ✎ чищу расшифровку для памяти агента…{RESET}")
                mem = interviewee.cleaned_asr(spoken)
            if mem and mem != draft:
                interviewee.override_last_reply(mem)

        # 2. show the actor what to read and how (or note an empty draft)
        if draft.strip():
            _print_stage_directions(draft, interviewee.voice)
        else:
            print(f"\n{YELLOW}(агент не дал реплику — говорите своими словами; "
                  f"агент продолжит от того, что услышит){RESET}")

        # 3. record the human reading (push-to-talk), or type a fallback
        n = len(speech_pipeline.records) + 1
        wav = speech.record_push_to_talk(speech_pipeline.work_dir / f"reply_{n:02d}.ogg")
        if wav is None:  # no mic → type what was actually said
            try:
                typed = input(f"{label(GREEN, 'Что сказал пациент (текст)')}").strip()
            except (EOFError, KeyboardInterrupt):
                raise KeyboardInterrupt
            spoken = typed or draft
            _commit_memory(spoken)
            _pending_voice["content"] = spoken
            return spoken

        content = speech_pipeline.process_acted(wav, interviewee.voice, draft, log)
        if len(speech_pipeline.records) < n:  # analysis failed → no record appended
            print(f"{YELLOW}  (запись не распознана/не проанализирована; "
                  f"продолжаю по черновику агента){RESET}")
            _commit_memory(draft)
            _pending_voice["content"] = content
            return draft
        rec = speech_pipeline.records[-1]
        spoken = rec.get("stt_text") or draft
        # 4. rewrite the agent's memory to what was really said, so it picks up
        #    from there instead of its discarded draft
        _commit_memory(spoken)
        _pending_voice["content"] = content  # interviewer gets ASR + prosody
        print(f"\n{label(GREEN, 'Пациент (вы)')}{spoken}")
        if rec.get("divergence"):
            print(f"{DIM}  ↔ расхождение со сценарием агента: {rec['divergence']:.0%}{RESET}")
        if rec.get("exposed"):
            print(f"{DIM}  🎙 {rec['exposed']}{RESET}")
        return spoken

    return patient, interviewee


def _voice_act_interviewer(draft: str, log) -> str:
    """Duet: a human reads the interviewer's drafted question aloud; the
    recognised voice becomes the interviewer's turn (and is rewritten into the
    interviewer agent's history by the session loop)."""
    print(f"\n{BOLD}{CYAN}┌─ ИНТЕРВЬЮЕР: ПРОЧИТАЙТЕ ВОПРОС ──────────────{RESET}")
    for line in textwrap.wrap(draft, 62) or [""]:
        print(f"{CYAN}│{RESET} {line}")
    print(f"{CYAN}└──────────────────────────────────────────────{RESET}")
    print(f"{DIM}  Enter → говорите → Enter. Можно перефразировать.{RESET}")
    n = len(speech_pipeline.interviewer_records) + 1
    wav = speech.record_push_to_talk(speech_pipeline.work_dir / f"interviewer_{n:02d}.ogg")
    if wav is None:  # no mic → type what was said (no audio archived for this turn)
        try:
            typed = input(f"{label(CYAN, 'Интервьюер сказал (текст)')}").strip()
        except (EOFError, KeyboardInterrupt):
            raise KeyboardInterrupt
        spoken = typed or draft
        speech_pipeline.interviewer_records.append(
            {"turn": n, "wav": None, "text": spoken, "acted": True})
        return spoken
    spoken = speech_pipeline.process_interviewer_recording(wav, draft, log)
    print(f"{label(CYAN, 'Интервьюер (вы)')}{spoken}")
    return spoken


def _annotate_reply(reply: str, log) -> str:
    """Speech mode: voice the reply, measure it (+ STT/SER), show the result
    and return what the interviewer will receive."""
    content = speech_pipeline.process(reply, ai_patient.voice, log)
    rec = speech_pipeline.records[-1] if speech_pipeline.records else {}
    if rec.get("stt_text"):
        print(f"{DIM}  👂 услышано (WER {rec['wer']:.0%}): {rec['stt_text']}{RESET}")
    if rec.get("exposed"):
        print(f"{DIM}  🎙 {rec['exposed']}{RESET}")
    return content


# ---------------------------------------------------------------------------
# Orchestration (guarded so spawned speech workers never re-run the interview)
# ---------------------------------------------------------------------------

def _resume_hint(args) -> str:
    """Reconstruct the mode flags so a printed --resume command line matches the
    mode the checkpoint was saved with (resume refuses a mode mismatch)."""
    flags = []
    if args.manual:
        flags.append("--manual")
    if args.speech:
        flags.append("--speech")
    if args.stt:
        flags.append("--stt")
    if args.voice_acting:
        flags.append("--act")
    if args.duet:
        flags.append("--duet")
    if args.author:
        flags.append(f'--author "{args.author}"')
    return " ".join(flags)


def main() -> None:
    global args, DEBUG, COMMENTARY, HUMAN_PRESENT, persona, speech_pipeline, ai_patient

    args = parser.parse_args()
    if args.stt and not args.speech:
        parser.error("--stt работает только вместе с --speech")
    if (args.voice_acting or args.duet) and args.manual:
        parser.error("--voice-acting/--duet несовместимы с --manual (пациента ведёт агент-персонаж)")
    DEBUG = args.debug
    COMMENTARY = args.commentary

    if args.list:
        print(f"{BOLD}Доступные персонажи:{RESET}")
        for i, p in enumerate(list_personas(), 1):
            print(f"  {i}. {p.short_name} ({p.id}) — согласие: {p.consent_behavior}")
        return

    # Resume a prior interview from its checkpoint. Persona + mode come from the
    # file; the user must pass the same mode flags so the prompts and speech
    # pipeline match what was saved.
    _mode_now = {"manual": args.manual, "speech": args.speech, "stt": args.stt,
                 "voice_acting": args.voice_acting, "duet": args.duet}
    ckpt_data = None
    if args.resume:
        try:
            ckpt_data = checkpoint.load(args.resume)
        except (OSError, ValueError) as e:  # ValueError covers bad JSON / version
            parser.error(f"не удалось загрузить чекпойнт {args.resume}: {e}")
        if ckpt_data["mode"] != _mode_now:
            parser.error(
                f"режим не совпадает с чекпойнтом.\n  в чекпойнте: {ckpt_data['mode']}"
                f"\n  сейчас:      {_mode_now}\nЗапустите с теми же флагами режима.")
        persona = load_persona(ckpt_data["persona_id"])
        if args.author is None:
            args.author = ckpt_data.get("author")
        print(f"{DIM}  ↩ Возобновляю интервью из {args.resume} "
              f"(сохранено {ckpt_data.get('saved_at', '?')}){RESET}")
    else:
        persona = load_persona(args.persona)

    # Where the resumable checkpoint lives (on by default; --no-checkpoint opts
    # out). Resuming keeps writing to the same file.
    if args.resume:
        ckpt_path = checkpoint.Path(args.resume)
    elif args.checkpoint:
        ckpt_path = checkpoint.default_path(persona.id)
    else:
        ckpt_path = None

    # Speech mode: the patient's replies are synthesized (Silero TTS) with the
    # voice the patient agent picked, measured, and the measurements are appended
    # to what the interviewer sees. Heavy deps → fail early with a clear hint.
    # --manual --speech = voice mode: the human patient answers by microphone.
    # Voice-acting: the persona AGENT drafts each reply + a voice directive, a
    # human reads it aloud, and the recognised voice becomes what the patient said.
    # --duet voice-acts BOTH sides (two humans); it implies the patient is acted too.
    DUET = args.duet
    VOICE_ACTING = args.voice_acting or DUET
    VOICE_MANUAL = args.manual and args.speech
    # Play the interviewer aloud whenever a human voices the patient (so they hear
    # the question). In a duet the interviewer is human-voiced via the hook, so
    # on_say isn't called and this flag is moot there.
    HUMAN_PRESENT = VOICE_MANUAL or VOICE_ACTING
    NEED_SPEECH = args.speech or VOICE_ACTING
    speech_pipeline = None
    if NEED_SPEECH:
        try:
            import parselmouth  # noqa: F401  (probe: heavy deps present?)
            import torch  # noqa: F401
        except ImportError as e:
            print(f"Для голоса нужны зависимости из requirements-speech.txt ({e}). "
            f"Запускайте через ./interview.sh (использует .venv).")
            return
        # One warm worker process: the native audio models live there (not in
        # this process), so a crash/OOM is isolated and memory is bounded; a
        # single interview never needs more than one job at a time.
        speech.set_speech_concurrency(1)
        # With checkpointing, hold the per-turn clips in a stable dir beside the
        # checkpoint (a temp dir would be lost on a crash), and reuse the saved
        # one on resume so every clip recorded so far is kept.
        _speech_work_dir = None
        if ckpt_data and ckpt_data.get("speech"):
            _speech_work_dir = checkpoint.Path(ckpt_data["speech"]["work_dir"])
        elif ckpt_path is not None:
            _speech_work_dir = ckpt_path.with_name(ckpt_path.stem + "_audio")
        speech_pipeline = speech.SpeechPipeline(
            speaker=speech.pick_speaker(persona.id, persona.short_name,
                                        persona.data.get("tts_speaker")),
            expose=os.environ.get("SPEECH_EXPOSE", "features"),
            stt=args.stt,
            pool=True,  # audio runs in a worker process (crash-isolated)
            crash_handler=_speech_crash_handler,
            # only the timed completion lines (skip the "…" starts) to stay readable
            on_progress=lambda m: print(f"{DIM}  ⏱ {m}{RESET}") if m.endswith("с") else None,
            work_dir=_speech_work_dir,
        )
        speech_pipeline.duet = DUET  # → prosody.json flag; report hides AI scaffolding

    if VOICE_ACTING:
        patient_fn, ai_patient = _make_voice_acting_patient()
    elif VOICE_MANUAL:
        patient_fn, ai_patient = _voice_patient, None
    elif args.manual:
        patient_fn, ai_patient = _human_patient, None
    else:
        patient_fn, ai_patient = _make_ai_patient()

    # Restore the agents' memory and the recorded clips from the checkpoint, so
    # the resumed run continues exactly where it left off (and the final output
    # contains the whole recording, clips kept separate).
    resume_state = None
    if ckpt_data is not None:
        resume_state = {"messages": ckpt_data["interviewer_messages"],
                        "state": ckpt_data["state"]}
        if ai_patient is not None and ckpt_data.get("patient_messages"):
            ai_patient.messages = ckpt_data["patient_messages"]
        if speech_pipeline is not None and ckpt_data.get("speech"):
            speech_pipeline.restore_records(
                ckpt_data["speech"].get("records"),
                ckpt_data["speech"].get("interviewer_records"))

    # ----- banner -----
    print(f"{BOLD}{'═' * 60}{RESET}")
    _left = "человек" if DUET else "AI"
    _right = "человек" if (args.manual or VOICE_ACTING) else "AI"
    print(f"{BOLD}  Медицинское интервью — {_left} ↔ {_right}{RESET}")
    if DUET:
        mode = f"дуэт двух людей (персонаж {persona.short_name}); агенты сочиняют и кодируют"
    elif VOICE_ACTING:
        mode = f"озвучка: агент-персонаж {persona.short_name} сочиняет, вы читаете вслух"
    elif args.manual:
        mode = "вы играете пациента"
    else:
        mode = f"пациент: {persona.short_name} (скрыт от интервьюера)"
    print(f"  {mode}")
    print(f"  Сценарий согласия: {persona.consent_behavior}")
    if DUET:
        print(f"  🎭 Дуэт: обе стороны читают вслух (интервьюер и пациент — живые голоса). "
              f"Агенты сочиняют реплики и кодируют рубрику; озвучивают люди.")
        print(f"  интервьюеру видно: {speech_pipeline.expose} · оба голоса распознаются (Whisper); "
              f"в HTML — только записанные и распознанные реплики")
    elif VOICE_ACTING:
        print(f"  🎭 Режим озвучки: интервьюер озвучивается («{speech.INTERVIEWER_SPEAKER}»), "
              f"агент подсказывает реплику и режиссуру голоса, вы читаете в микрофон")
        print(f"  интервьюеру видно: {speech_pipeline.expose} · ваш голос распознаётся (Whisper) "
              f"и становится репликой пациента")
    elif VOICE_MANUAL:
        print(f"  🎙 Голосовой режим: интервьюер озвучивается («{speech.INTERVIEWER_SPEAKER}»), "
              f"вы отвечаете в микрофон (push-to-talk)")
        print(f"  интервьюеру видно: {speech_pipeline.expose} · речь распознаётся через Whisper")
    elif speech_pipeline is not None:
        print(f"  🎙 Озвучка: Silero «{speech_pipeline.speaker}», "
              f"интервьюеру видно: {speech_pipeline.expose}"
              + (" · 👂 STT: whisper" if args.stt else ""))
    if DEBUG:
        print(f"  {DIM}[режим отладки — видны инструменты и кодирование]{RESET}")
    print(f"  Прервать: Ctrl+C")
    if ckpt_path is not None:
        print(f"  {DIM}💾 Чекпойнт: {ckpt_path}{RESET}")
        print(f"  {DIM}   возобновить после сбоя: --resume {ckpt_path} "
              f"(с теми же флагами режима){RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}")

    _extra_system = None
    if speech_pipeline is not None:
        _extra_system = speech.INTERVIEWER_SPEECH_PROMPT
        if args.stt or VOICE_MANUAL or VOICE_ACTING:  # interviewer reads ASR text
            _extra_system += "\n\n" + speech.INTERVIEWER_STT_PROMPT
        if DUET:  # the interviewer's own questions are voiced by a human too
            _extra_system += "\n\n" + speech.INTERVIEWER_DUET_PROMPT

    # Preload the native models up front so the first turn isn't blocked behind a
    # multi-second/-minute model load — and a load failure (e.g. an unreachable
    # HF Hub) shows now, not after you've already recorded a reply.
    if speech_pipeline is not None:
        _need_tts = not DUET  # interviewer/patient lines are synthesized (duet: both human)
        _need_stt = bool(args.stt or VOICE_MANUAL or VOICE_ACTING or DUET)
        print(f"{DIM}  ⏳ Загружаю модели речи (TTS"
              f"{', STT' if _need_stt else ''}"
              f"{', SER' if speech_pipeline.run_ser else ''})…{RESET}")
        loaded = speech_pipeline.warmup(tts=_need_tts, stt=_need_stt)
        if loaded:
            print(f"{DIM}  ✓ модели речи готовы: {', '.join(loaded)}{RESET}")
        else:
            print(f"{YELLOW}  ⚠ не удалось загрузить модели речи "
                  f"(проверьте сеть/HuggingFace); продолжаю — "
                  f"озвучка может не работать{RESET}")

    _annotate = None
    if VOICE_MANUAL or VOICE_ACTING:
        _annotate = _annotate_voice          # recording done inside the patient_fn
    elif speech_pipeline is not None:
        _annotate = _annotate_reply          # synthesize the AI patient's reply

    def _save_checkpoint(messages, state) -> None:
        """Persist the interview after each turn for --resume (both agents'
        memory, the coded state, and the speech records pointing at the kept
        clips)."""
        if ckpt_path is None:
            return
        sp = None
        if speech_pipeline is not None:
            sp = {"work_dir": str(speech_pipeline.work_dir),
                  "records": speech_pipeline.records,
                  "interviewer_records": speech_pipeline.interviewer_records}
        try:
            checkpoint.save(
                ckpt_path, persona_id=persona.id, mode=_mode_now,
                author=args.author, consent_behavior=persona.consent_behavior,
                interviewer_messages=messages,
                patient_messages=(ai_patient.messages if ai_patient else None),
                state=state, speech=sp)
        except Exception as e:  # never let a checkpoint failure kill the interview
            print(f"{YELLOW}  ⚠ не удалось сохранить чекпойнт: {e}{RESET}")

    try:
        state = run_interview(
            patient_fn, on_say=on_say, on_commentary=on_commentary, on_diag=_diag,
            extra_system=_extra_system,
            annotate_reply=_annotate,
            voice_act_interviewer=_voice_act_interviewer if DUET else None,
            clean_interviewer_asr=DUET and speech._envflag("SPEECH_CLEAN_ASR", False),
            on_checkpoint=_save_checkpoint,
            resume=resume_state,
        )
    except openai.APIError as e:
        # The retries (llm.with_retries) were exhausted by a longer outage. The
        # checkpoint holds the last clean turn + every clip recorded so far.
        print(f"\n{YELLOW}⚠ Связь с LLM не восстановилась: {type(e).__name__}. "
              f"Интервью не завершено.{RESET}")
        if ckpt_path is not None:
            print(f"{BOLD}Прогресс и записи сохранены.{RESET} Возобновите позже:")
            print(f"  ./interview.sh {_resume_hint(args)} --resume {ckpt_path}")
        sys.exit(1)

    # Ctrl+C is a pause, not a conclusion: keep the checkpoint and the recorded
    # clips so the run can be resumed (finalizing here would move the audio out
    # of the work dir and delete the checkpoint, breaking resume).
    if state.interrupted and ckpt_path is not None:
        print(f"\n{YELLOW}⏸ Интервью приостановлено (Ctrl+C). Прогресс и записи "
              f"сохранены — ничего не потеряно.{RESET}")
        print(f"{BOLD}Продолжить:{RESET}")
        print(f"  ./interview.sh {_resume_hint(args)} --resume {ckpt_path}")
        return

    paths = output_writer.write_all(state, persona, speech=speech_pipeline,
                                    label="manual" if args.manual else None,
                                    author=args.author)
    # The interview is written out (audio moved to its final folder) — the
    # checkpoint has served its purpose, so drop it to avoid a stale resume.
    if ckpt_path is not None:
        checkpoint.Path(ckpt_path).unlink(missing_ok=True)
    idx = rubric.compute_indices(state.rubric)
    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{BOLD}  Интервью завершено. Сохранено:{RESET}")
    print(f"  📄 транскрипт:  {paths['transcript']}")
    print(f"  🧮 рубрика JSON: {paths['json']}")
    print(f"  📊 рубрика CSV:  {paths['csv']}")
    if "audio" in paths:
        print(f"  🎙 аудио:        {paths['audio']}")
        print(f"  📈 просодия:     {paths['prosody']}")
    print(f"  Закодировано {len(state.rubric)}/{len(rubric.VARIABLES)} переменных · "
          f"CHS={idx['CHS']} ({rubric.chs_band(idx['CHS'])})")
    print(f"{BOLD}{'═' * 60}{RESET}")


if __name__ == "__main__":
    main()
