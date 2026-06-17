"""Interview checkpoint/resume.

An interview is just two agents' conversation memories plus a `GlobalState`. We
snapshot all three to a JSON file after every turn, so a crash, a Ctrl-C, or a
network outage that outlasts the retries (see `llm.with_retries`) can be picked
up later with `--resume` instead of starting over.

What is saved:
  - the interviewer agent's `messages` (its full LLM context),
  - the AI patient's `messages` (None in --manual, where the patient is human),
  - the `GlobalState` (protocol cursor, consent, answers, coded rubric, transcript),
  - enough metadata (persona, mode flags) to refuse an incompatible resume.

What is NOT saved: per-turn audio (the speech temp dir is disposable). Resuming a
speech interview keeps the coded data + transcript; earlier audio clips are lost.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from agentifier.global_state import GlobalState

SCHEMA_VERSION = 1
CHECKPOINT_DIR = Path(__file__).parent.parent / "output" / "checkpoints"


def default_path(persona_id: str) -> Path:
    """A fresh, time-stamped checkpoint path for a new interview."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return CHECKPOINT_DIR / f"{stamp}_{persona_id}.json"


def save(path, *, persona_id: str, mode: dict, author: Optional[str],
         consent_behavior: str, interviewer_messages: list,
         patient_messages: Optional[list], state: GlobalState,
         speech: Optional[dict] = None) -> None:
    """Atomically write the checkpoint (temp file + rename, so a crash mid-write
    never corrupts an existing checkpoint).

    `speech` (when voiced) carries the per-turn audio records and the stable
    work_dir holding the clips, so a resumed run keeps every recording made so
    far and the final output contains the whole session.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": SCHEMA_VERSION,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "persona_id": persona_id,
        "mode": mode,
        "author": author,
        "consent_behavior": consent_behavior,
        "interviewer_messages": interviewer_messages,
        "patient_messages": patient_messages,
        "speech": speech,
        "state": asdict(state),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load(path) -> dict:
    """Load a checkpoint; rehydrate `state` into a GlobalState. Raises on an
    unknown schema version (an old/foreign file we can't safely resume)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Несовместимая версия чекпойнта ({version}, ожидается {SCHEMA_VERSION})."
        )
    data["state"] = GlobalState(**data["state"])
    return data
