"""Mass-generate interviews headlessly (for building a dataset).

    python -m agentifier.batch -n 100                # 100 interviews, personas balanced
    python -m agentifier.batch -n 50 -p 1            # all with persona 1
    python -m agentifier.batch -n 200 -c 16          # 16 concurrent workers
    python -m agentifier.batch -n 100 --personas 1,2,3   # cycle these personas
    python -m agentifier.batch -n 100 --random      # i.i.d. random instead of balanced
    python -m agentifier.batch -n 200 --tui         # live scoreboard while running

Persona assignment is decided up front and every slot is submitted before any
finish, so completion speed never biases the mix.  The default is a balanced
round-robin (each persona used equally, ±1), shuffled for ordering.

Each interview runs silently and writes the usual per-interview files.  Patient
agents run with persistence off (cards aren't mutated) and a random "today's
state" variation (disable with --no-vary).  Afterwards: aggregate / analyze / report.
"""

from __future__ import annotations

import argparse
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from agentifier import output_writer, rubric
from agentifier.interviewee import Interviewee
from agentifier.persona_loader import list_personas, load_persona, random_variation
from agentifier.session import run_interview

# A non-interactive supervisor: the patient agent improvises within character
# instead of blocking on human input.
_BATCH_SUPERVISOR_REPLY = (
    "Импровизируй правдоподобную деталь в рамках своего образа и продолжай."
)

_print_lock = threading.Lock()


def build_selectors(count: int, persona: str | None, personas: str | None,
                    use_random: bool) -> list[str]:
    """Assign a persona to each of `count` slots, balanced by default."""
    if persona:
        return [persona] * count
    if personas:
        base = [s.strip() for s in personas.split(",") if s.strip()]
    else:
        base = [p.id for p in list_personas()]
    if use_random:
        return [random.choice(base) for _ in range(count)]
    selectors = [base[i % len(base)] for i in range(count)]  # round-robin → even counts
    random.shuffle(selectors)
    return selectors


def _speech_crash_backoff(attempt: int, *, max_attempts: int = 5,
                          base: float = 1.5, cap: float = 45.0) -> bool:
    """Batch crash policy for the audio worker pool: after a worker dies
    (native segfault / OOM under swap), wait with exponential backoff + jitter
    before retrying, so a crash-storm self-throttles instead of hammering the
    just-rebuilt pool. Give up (text-only for this reply) after max_attempts."""
    if attempt >= max_attempts:
        return False
    import random
    import time
    d = min(cap, base * (2 ** (attempt - 1)))
    time.sleep(d / 2 + random.uniform(0, d / 2))  # equal jitter
    return True


def execute_interview(selector: str | None, vary: bool = True, task=None,
                      dest=None, with_speech: bool = False,
                      with_stt: bool = False, author: str | None = None) -> dict:
    """Run one interview.  Writes artifacts into `dest` (a per-batch folder).
    If `task` (a tui.TaskState) is given, stream live dialogue into it.
    `with_speech` voices the patient and feeds prosody to the interviewer
    (TTS/analysis is serialized across workers — use a low concurrency);
    `with_stt` additionally replaces the patient's text with Whisper ASR."""
    persona = load_persona(selector)
    if task is not None:
        task.persona = persona.short_name

    pipeline = None
    if with_speech:
        from agentifier import speech

        # In the TUI, status + current step drive the scoreboard; in headless
        # text mode they're left off (the per-interview summary is enough).
        on_progress = (lambda m: task.set_activity(m)) if task is not None else None
        on_status = (lambda s: task.set_status(s)) if task is not None else None
        pipeline = speech.SpeechPipeline(
            speaker=speech.pick_speaker(persona.id, persona.short_name,
                                        persona.data.get("tts_speaker")),
            expose=os.environ.get("SPEECH_EXPOSE", "features"),
            stt=with_stt,
            pool=True,  # batch: audio runs in worker processes (crash-isolated)
            on_progress=on_progress,
            on_status=on_status,
            crash_handler=_speech_crash_backoff,
        )

    patient = Interviewee(
        persona,
        supervisor_input=lambda _q: _BATCH_SUPERVISOR_REPLY,
        on_aside=None,
        persist_supplements=False,
        variation=random_variation() if vary else None,
        speech=with_speech,
    )

    def patient_fn(msg: str, log) -> str:
        def on_aside(note: str) -> None:
            if task is not None:
                task.add_line("💭 Пациент", note)
            log("💭 Пациент", note)  # record into the transcript
        patient.on_aside = on_aside

        if task is not None:
            return patient.respond(msg, on_chunk=task.stream_chunk)
        return patient.respond(msg)

    _show = (lambda t: task.add_line("Интервьюер", t)) if task is not None else (lambda _t: None)
    on_comm = (lambda who, t: task.add_line("💭 " + who, t)) if task is not None else (lambda _w, _t: None)

    annotate = None
    extra_system = None
    if pipeline is not None:
        from agentifier.speech import INTERVIEWER_SPEECH_PROMPT, INTERVIEWER_STT_PROMPT
        extra_system = INTERVIEWER_SPEECH_PROMPT
        if with_stt:
            extra_system += "\n\n" + INTERVIEWER_STT_PROMPT
        annotate = lambda reply, log: pipeline.process(reply, patient.voice, log)

        def on_say(t):  # voice the interviewer too (full interview as audio)
            _show(t)
            pipeline.voice_interviewer(t)
    else:
        on_say = _show

    state = run_interview(patient_fn, on_say=on_say, on_commentary=on_comm,
                          extra_system=extra_system, annotate_reply=annotate)
    paths = output_writer.write_all(state, persona, dest=dest, speech=pipeline,
                                    author=author)
    idx = rubric.compute_indices(state.rubric)
    result = {
        "persona": persona.short_name,
        "consent": state.consent_given,
        "encoded": len(state.rubric),
        "chs": idx["CHS"],
        "json": paths["json"].name,
    }
    if task is not None:
        task.finish(state.consent_given, idx["CHS"], len(state.rubric))
    return result


def make_batch_dir() -> "object":
    from agentifier.output_writer import OUTPUT_DIR, _timestamp
    dest = OUTPUT_DIR / f"batch_{_timestamp()}"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def _run_text(selectors: list[str], vary: bool, concurrency: int, dest,
              with_speech: bool = False, with_stt: bool = False,
              author: str | None = None) -> None:
    n = len(selectors)
    print(f"Запускаю {n} интервью, воркеров: {concurrency}…"
          + (" 🎙 с озвучкой" if with_speech else "")
          + (" 👂 +STT" if with_stt else ""))
    print(f"Папка батча: {dest}")
    t0 = time.time()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(execute_interview, sel, vary, None, dest,
                               with_speech, with_stt, author)
                   for sel in selectors]
        for fut in as_completed(futures):
            try:
                r = fut.result()
                done += 1
                with _print_lock:
                    print(f"  [{done}/{n}] {r['persona']:9} "
                          f"согласие={r['consent']!s:5} закодировано={r['encoded']:2} "
                          f"CHS={r['chs']:.2f}  {r['json']}")
            except Exception as e:
                failed += 1
                with _print_lock:
                    print(f"  [ошибка] {type(e).__name__}: {e}")
    dt = time.time() - t0
    print(f"\nГотово: {done} успешно, {failed} с ошибкой, за {dt:.0f}с "
          f"({dt / max(done, 1):.1f}с/интервью).")
    print("Дальше: ./interview.sh aggregate  →  analyze  →  report")


def _warn_speech_ram(workers: int, per_worker_gb: float = 2.5) -> None:
    """Each speech worker holds ~2.5 GB of models; warn if the pool is likely to
    exceed available RAM (the segfault failure mode is OOM under swap)."""
    try:
        with open("/proc/meminfo") as f:
            avail_gb = next(int(line.split()[1]) for line in f
                            if line.startswith("MemAvailable")) / 1024 / 1024
    except Exception:
        return
    need = workers * per_worker_gb
    if need > avail_gb:
        print(f"⚠ {workers} реч. воркер(ов) ≈ {need:.0f} ГБ ОЗУ, доступно ~{avail_gb:.1f} ГБ. "
              f"Риск свопа и сбоя воркера — снизьте --speech-concurrency "
              f"(пул восстановится, но интервью без аудио пропадут впустую).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Пакетная генерация интервью")
    parser.add_argument("-n", "--count", type=int, default=10, help="сколько интервью провести")
    parser.add_argument("-p", "--persona", default=None, help="один персонаж для всех (индекс/id/имя)")
    parser.add_argument("--personas", default=None, help="список персонажей через запятую (по кругу)")
    parser.add_argument("-c", "--concurrency", type=int, default=8, help="число параллельных воркеров")
    parser.add_argument("--random", dest="use_random", action="store_true",
                        help="случайное назначение персонажей вместо равномерного")
    parser.add_argument("--no-vary", dest="vary", action="store_false",
                        help="не добавлять случайную вариацию настроения пациента")
    parser.add_argument("--author", default=None,
                        help="имя того, кто запустил батч (атрибуция; в метаданных)")
    parser.add_argument("--tui", action="store_true", help="живое табло интервью (curses)")
    parser.add_argument("--speech", action="store_true",
                        help="озвучивать пациента и передавать интервьюеру просодию "
                             "(медленнее; запускать через ./interview.sh batch --speech)")
    parser.add_argument("--stt", action="store_true",
                        help="интервьюер получает Whisper-распознавание аудио вместо "
                             "исходного текста (только вместе с --speech)")
    parser.add_argument("--speech-concurrency", type=int, default=2,
                        help="сколько интервью одновременно делают аудио (TTS/STT/SER) — "
                             "в отдельных процессах, ~2.5 ГБ ОЗУ каждый; ограничено "
                             "ПАМЯТЬЮ, а не CPU. В отличие от -c (сетевые LLM-запросы)")
    a = parser.parse_args()

    if a.stt and not a.speech:
        parser.error("--stt работает только вместе с --speech")

    if a.speech:
        # Throttle the CPU/RAM-bound audio work independently of interview (-c)
        # concurrency, which is I/O-bound on the LLM and can run much wider.
        from agentifier import speech
        speech.set_speech_concurrency(a.speech_concurrency)
        _warn_speech_ram(a.speech_concurrency)

    selectors = build_selectors(a.count, a.persona, a.personas, a.use_random)
    dest = make_batch_dir()

    if a.tui:
        from agentifier import tui
        tui.run_batch(selectors, a.vary, a.concurrency, dest, a.speech, a.stt, a.author)
    else:
        _run_text(selectors, a.vary, a.concurrency, dest, a.speech, a.stt, a.author)


if __name__ == "__main__":
    main()
