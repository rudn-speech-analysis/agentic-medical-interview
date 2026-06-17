"""Live scoreboard (curses) for a batch run.

A grid of colored squares — one per interview — shows status at a glance:
  grey = pending · yellow = AI/LLM · magenta = waiting for a speech slot ·
  cyan = working with speech · green = done · red = failed.
Arrow keys move the cursor; the detail pane below streams the selected
interview's live dialogue (interviewer / patient / commentary) and, in speech
mode, the current audio step.  'q' quits.

Worker threads are daemons, so quitting exits promptly even mid-run (already
completed interviews are written; in-flight ones are simply dropped).
"""

from __future__ import annotations

import curses
import queue
import threading
import time

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"        # in-flight, non-speech (generic)
STATUS_AI = "ai"                  # streaming / waiting on the LLM
STATUS_SPEECH_WAIT = "speech_wait"  # blocked on the speech-concurrency limit
STATUS_SPEECH = "speech"          # actively synthesizing / analyzing audio
STATUS_DONE = "done"
STATUS_FAILED = "failed"

# every status that means "this interview is still going"
_INFLIGHT = (STATUS_RUNNING, STATUS_AI, STATUS_SPEECH_WAIT, STATUS_SPEECH)
_ALL_STATUSES = (STATUS_PENDING, *_INFLIGHT, STATUS_DONE, STATUS_FAILED)

# short Russian labels for the detail header / legend
_LABEL = {
    STATUS_PENDING: "ожидает", STATUS_RUNNING: "идёт", STATUS_AI: "AI-ответ",
    STATUS_SPEECH_WAIT: "ждёт озвучку", STATUS_SPEECH: "озвучка/анализ",
    STATUS_DONE: "готово", STATUS_FAILED: "ошибка",
}


class TaskState:
    """Thread-safe live state for one interview."""

    def __init__(self, idx: int, selector: str):
        self.idx = idx
        self.selector = selector
        self.persona = "?"
        self.status = STATUS_PENDING
        self.activity = ""                 # current speech step ("STT 5с")
        self.consent = None
        self.chs = None
        self.encoded = 0
        self.error = ""
        self.lines: list[list[str]] = []   # [speaker, text]
        self._open_patient = False         # is the last line an open patient stream?
        self._lock = threading.Lock()

    def set_status(self, status: str) -> None:
        self.status = status

    def set_activity(self, activity: str) -> None:
        self.activity = activity

    # --- writes (from worker thread) ---
    def add_line(self, speaker: str, text: str) -> None:
        with self._lock:
            self.lines.append([speaker, text])
            self._open_patient = False  # next streamed chunk starts a fresh line

    def stream_chunk(self, chunk: str) -> None:
        # Lazily open a 'Пациент' line on the first chunk, so any aside emitted
        # earlier in the same turn doesn't capture the streamed reply.
        with self._lock:
            if not self._open_patient:
                self.lines.append(["Пациент", chunk])
                self._open_patient = True
            else:
                self.lines[-1][1] += chunk

    def finish(self, consent, chs, encoded) -> None:
        self.consent, self.chs, self.encoded = consent, chs, encoded
        self.activity = ""
        self.status = STATUS_DONE

    def fail(self, err: str) -> None:
        self.error = err
        self.status = STATUS_FAILED

    # --- reads (from UI thread) ---
    def snapshot_lines(self) -> list[tuple[str, str]]:
        with self._lock:
            return [(s, t) for s, t in self.lines]


class Monitor:
    def __init__(self, selectors: list[str]):
        self.tasks = [TaskState(i, sel) for i, sel in enumerate(selectors)]
        self.t0 = time.time()

    def counts(self) -> dict[str, int]:
        c = {s: 0 for s in _ALL_STATUSES}
        for t in self.tasks:
            c[t.status] = c.get(t.status, 0) + 1
        return c

    def all_done(self) -> bool:
        return all(t.status not in (STATUS_PENDING, *_INFLIGHT) for t in self.tasks)


# ---------------------------------------------------------------------------
# Worker pool (daemon threads, queue-fed)
# ---------------------------------------------------------------------------

def _start_workers(monitor: Monitor, vary: bool, concurrency: int, dest,
                   with_speech: bool = False, with_stt: bool = False,
                   author: str | None = None) -> None:
    from agentifier.batch import execute_interview

    q: queue.Queue[int] = queue.Queue()
    for i in range(len(monitor.tasks)):
        q.put(i)

    # In speech mode the interview starts on the LLM (AI); the speech pipeline
    # flips it to speech_wait/speech and back as it does audio work.
    start_status = STATUS_AI if with_speech else STATUS_RUNNING

    def worker() -> None:
        while True:
            try:
                i = q.get_nowait()
            except queue.Empty:
                return
            task = monitor.tasks[i]
            task.status = start_status
            try:
                execute_interview(task.selector, vary, task, dest,
                                  with_speech, with_stt, author)
            except Exception as e:  # noqa: BLE001 — keep the batch alive
                task.fail(f"{type(e).__name__}: {e}")
            finally:
                q.task_done()

    for _ in range(max(1, concurrency)):
        threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_PAIR = {
    STATUS_PENDING: 1, STATUS_RUNNING: 2, STATUS_AI: 2,
    STATUS_SPEECH_WAIT: 6, STATUS_SPEECH: 5, STATUS_DONE: 3, STATUS_FAILED: 4,
}


def _init_colors() -> None:
    if not curses.has_colors():
        return
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_WHITE, -1)
    curses.init_pair(2, curses.COLOR_YELLOW, -1)
    curses.init_pair(3, curses.COLOR_GREEN, -1)
    curses.init_pair(4, curses.COLOR_RED, -1)
    curses.init_pair(5, curses.COLOR_CYAN, -1)
    curses.init_pair(6, curses.COLOR_MAGENTA, -1)


def _attr(status: str) -> int:
    if curses.has_colors():
        a = curses.color_pair(_PAIR.get(status, 1))
        return a | (curses.A_DIM if status == STATUS_PENDING else curses.A_BOLD)
    return curses.A_DIM if status == STATUS_PENDING else curses.A_NORMAL


def _line_attr(speaker: str) -> int:
    """Color a dialogue row by who is speaking."""
    if speaker.startswith("💭"):
        return curses.A_DIM
    if not curses.has_colors():
        return curses.A_BOLD if speaker.startswith("Интервью") else curses.A_NORMAL
    if speaker.startswith("Интервью"):
        return curses.color_pair(5)            # cyan
    if speaker.startswith("Пациент"):
        return curses.color_pair(3)            # green
    return curses.A_NORMAL


def _put(scr, y: int, x: int, s: str, attr: int = 0) -> None:
    h, w = scr.getmaxyx()
    if 0 <= y < h and 0 <= x < w:
        try:
            scr.addnstr(y, x, s, max(0, w - x - 1), attr)
        except curses.error:
            pass


def _render(scr, monitor: Monitor, sel: int, cols: int, grid_top: int) -> None:
    scr.erase()
    h, w = scr.getmaxyx()
    tasks = monitor.tasks
    n = len(tasks)

    _put(scr, 0, 1, "Табло интервью", curses.A_BOLD | (curses.color_pair(5) if curses.has_colors() else 0))
    c = monitor.counts()
    dt = time.time() - monitor.t0
    rate = c[STATUS_DONE] / dt * 60 if dt > 0 else 0
    inflight = sum(c[s] for s in _INFLIGHT)
    parts = [f"ожидают:{c[STATUS_PENDING]}", f"идут:{inflight}"]
    if c[STATUS_AI] or c[STATUS_SPEECH_WAIT] or c[STATUS_SPEECH]:  # speech run
        parts.append(f"(AI:{c[STATUS_AI]} ждут-озв:{c[STATUS_SPEECH_WAIT]} "
                     f"озвучка:{c[STATUS_SPEECH]})")
    parts += [f"готово:{c[STATUS_DONE]}", f"ошибки:{c[STATUS_FAILED]}",
              f"{dt:5.0f}с", f"{rate:.1f}/мин"]
    _put(scr, 1, 1, "  ".join(parts))

    # grid of cells
    rows = (n + cols - 1) // cols
    for i, task in enumerate(tasks):
        r, cc = divmod(i, cols)
        y, x = grid_top + r, 1 + cc * 3
        attr = _attr(task.status)
        if i == sel:
            attr |= curses.A_REVERSE
        _put(scr, y, x, "██", attr)

    # detail pane
    detail_top = grid_top + rows + 1
    t = tasks[sel]
    head = f"#{sel+1}/{n}  {t.persona}  [{_LABEL.get(t.status, t.status)}]"
    if t.status in (STATUS_SPEECH, STATUS_SPEECH_WAIT) and t.activity:
        head += f"  · {t.activity}"
    if t.status == STATUS_DONE:
        head += f"  согласие={t.consent} CHS={t.chs} закодировано={t.encoded}"
    if t.status == STATUS_FAILED:
        head += f"  {t.error}"
    _put(scr, detail_top, 1, head, curses.A_BOLD | _attr(t.status))
    _put(scr, detail_top + 1, 1, "─" * (w - 2))

    # wrap the dialogue and show the tail that fits.  Each wrapped row is a
    # single styled string (no column math), so wide chars can't misalign it.
    avail = h - (detail_top + 2) - 1
    width = max(10, w - 3)
    rows: list[tuple[int, str]] = []  # (attr, text)
    for speaker, text in t.snapshot_lines():
        attr = _line_attr(speaker)
        # Collapse newlines/tabs/runs of spaces: curses interprets control
        # chars as cursor moves, which would scatter the layout.
        full = " ".join(f"{speaker}: {text}".split())
        first = True
        while full:
            rows.append((attr, full[:width] if first else "  " + full[:width - 2]))
            full = full[width:] if first else full[width - 2:]
            first = False
    for j, (attr, line) in enumerate(rows[-avail:] if avail > 0 else []):
        _put(scr, detail_top + 2 + j, 1, line, attr)

    _put(scr, h - 1, 1, "← ↑ ↓ → выбрать · q выход", curses.A_DIM)
    scr.refresh()


def _ui(scr, monitor: Monitor) -> None:
    curses.curs_set(0)
    scr.timeout(150)
    _init_colors()
    sel = 0
    grid_top = 3
    while True:
        h, w = scr.getmaxyx()
        cols = max(1, (w - 2) // 3)
        _render(scr, monitor, sel, cols, grid_top)
        ch = scr.getch()
        n = len(monitor.tasks)
        if ch in (ord("q"), ord("Q")):
            break
        elif ch == curses.KEY_RIGHT:
            sel = min(n - 1, sel + 1)
        elif ch == curses.KEY_LEFT:
            sel = max(0, sel - 1)
        elif ch == curses.KEY_DOWN:
            sel = min(n - 1, sel + cols)
        elif ch == curses.KEY_UP:
            sel = max(0, sel - cols)
        elif ch == ord("g"):
            sel = 0
        elif ch == ord("G"):
            sel = n - 1


def run_batch(selectors: list[str], vary: bool, concurrency: int, dest,
              with_speech: bool = False, with_stt: bool = False,
              author: str | None = None) -> None:
    """Launch the worker pool and the curses scoreboard."""
    import sys

    if not sys.stdout.isatty():
        print("Табло требует терминал (TTY). Запустите без --tui для текстового режима.")
        return

    monitor = Monitor(selectors)
    _start_workers(monitor, vary, concurrency, dest, with_speech, with_stt, author)
    try:
        curses.wrapper(_ui, monitor)
    finally:
        c = monitor.counts()
        print(f"Готово: {c[STATUS_DONE]} успешно, {c[STATUS_FAILED]} с ошибкой, "
              f"{c[STATUS_PENDING] + c[STATUS_RUNNING]} не завершено.")
        print("Дальше: ./interview.sh aggregate  →  analyze  →  report")
    # Daemon workers are abandoned on exit; completed interviews are saved.
