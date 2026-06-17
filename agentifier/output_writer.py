"""Write the two final artifacts of an interview:

1. A transcript / protocol  (Markdown) — the human-readable dialogue.
2. A rubricated data file   (JSON + CSV) — the coded variables plus the
   computed composite indices, i.e. one analysable row for the dataset.
"""

from __future__ import annotations

import csv
import json
import secrets
import shutil
from datetime import datetime
from pathlib import Path

from agentifier import rubric
from agentifier.global_state import GlobalState
from agentifier.persona_loader import Persona
from agentifier.protocol import SECTIONS, block_of_section, block_title

OUTPUT_DIR = Path(__file__).parent.parent / "output"

_SECTION_TITLES = {s.id: s.title for s in SECTIONS}


def _timestamp() -> str:
    # Millisecond precision so batched runs that finish in the same second
    # don't collide on filenames / respondent ids.
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def write_all(state: GlobalState, persona: Persona,
              dest: Path | None = None, speech=None,
              label: str | None = None,
              author: str | None = None) -> dict[str, Path]:
    """Write the three artifacts into `dest` (default: the top-level output/).

    Filenames carry a millisecond timestamp PLUS a short random token, so they
    are globally unique — you can copy any batch folder's files into another
    and they combine without collisions.

    `label` overrides the persona id used in filenames and respondent_id — pass
    "manual" for human-played interviews so they aren't mislabelled with the
    (unused) persona card's name.

    `author` names the person who conducted/recorded the interview (for human
    recordings whose contribution must be attributable); it is stored in the
    metadata, transcript header and prosody file.

    `speech` (a speech.SpeechPipeline, when the run was voiced) adds
    `<base>_audio/` with the per-reply WAVs and `<base>_prosody.json` with the
    per-reply directive/measurement records.
    """
    dest = dest or OUTPUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    name = label or persona.id
    run_id = f"{_timestamp()}_{secrets.token_hex(3)}"  # ts + 6 hex → unique
    base = f"{run_id}_{name}"

    transcript_path = dest / f"{base}_transcript.md"
    json_path = dest / f"{base}_rubric.json"
    csv_path = dest / f"{base}_rubric.csv"

    indices = rubric.compute_indices(state.rubric)
    respondent_id = f"ID_{name}_{run_id}"

    _write_transcript(transcript_path, state, persona, indices, respondent_id, label, author)
    _write_json(json_path, state, persona, indices, respondent_id, label, author)
    _write_csv(csv_path, state, indices, respondent_id)

    paths = {"transcript": transcript_path, "json": json_path, "csv": csv_path}
    if speech is not None and (speech.records or speech.interviewer_records):
        paths.update(_write_speech(dest, base, respondent_id, speech, state, author))
    return paths


def _patient_reply_blocks(state: GlobalState) -> list[tuple[str, int | None]]:
    """The (section_id, block_num) active for each patient reply, in order.

    The Nth voiced reply (speech record turn=N) corresponds 1:1 to the Nth
    real «Пациент» transcript entry (asides are logged as «💭 Пациент» and are
    excluded), so this list aligns positionally with `speech.records`. This is
    what links a measured prosodic value to its structured-interview domain.
    """
    out: list[tuple[str, int | None]] = []
    for turn in state.transcript:
        if turn.get("speaker") == "Пациент":
            sec = turn.get("section") or ""
            out.append((sec, block_of_section(sec)))
    return out


def _write_speech(dest: Path, base: str, respondent_id: str, speech,
                  state: GlobalState | None = None,
                  author: str | None = None) -> dict[str, Path]:
    """Move per-reply WAVs/OGGs out of the pipeline's temp dir and write the
    prosody records (directive = ground truth, features = what was measured,
    exposed = what the interviewer actually saw). Both sides of the
    conversation are voiced, so interviewer lines are archived too."""
    audio_dir = dest / f"{base}_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for rec in speech.records + speech.interviewer_records:
        if not rec.get("wav"):  # no-mic fallback turn → nothing to move
            continue
        src = speech.work_dir / rec["wav"]
        if src.exists():
            shutil.move(str(src), str(audio_dir / rec["wav"]))
    shutil.rmtree(speech.work_dir, ignore_errors=True)

    # Tag each voiced reply with the structured-interview domain it fell in, so
    # measured prosody can later be related to the scoring by domain.
    if state is not None:
        blocks = _patient_reply_blocks(state)
        for rec in speech.records:
            i = rec.get("turn", 0) - 1
            if 0 <= i < len(blocks):
                sec, bnum = blocks[i]
                rec["question_id"] = sec
                rec["block"] = bnum
                rec["block_title"] = block_title(bnum)

    prosody_path = dest / f"{base}_prosody.json"
    prosody_path.write_text(json.dumps({
        "respondent_id": respondent_id,
        "author": author,
        "speaker": speech.speaker,
        "expose": speech.expose,
        "duet": getattr(speech, "duet", False),
        "replies": speech.records,
        "interviewer_lines": speech.interviewer_records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"audio": audio_dir, "prosody": prosody_path}


def _write_transcript(path, state, persona, indices, respondent_id, label=None,
                      author=None) -> None:
    # Manual (human-played) interviews don't follow the persona card, so don't
    # attribute them to it — just mark the patient as a live human.
    patient_line = (
        "- Пациент: **живой человек** (ручной режим)" if label == "manual"
        else f"- Персонаж (скрыт от интервьюера): **{persona.display_name}**, "
             f"{persona.data.get('age', '—')} лет")
    lines = [
        f"# Транскрипт интервью — {respondent_id}",
        "",
        *( [f"- Провёл/записал: **{author}**"] if author else [] ),
        patient_line,
        f"- Сценарий согласия: `{persona.consent_behavior}`",
        f"- Согласие получено: **{'да' if state.consent_given else 'нет'}**",
        f"- Зондов задано: {len(state.probes_used)} · отказов: {len(state.refusals)}",
        f"- Закодировано переменных: {len(state.rubric)}/{len(rubric.VARIABLES)}",
        f"- CHS = {indices['CHS']} ({rubric.chs_band(indices['CHS'])})",
        "",
        "## Диалог",
        "",
    ]
    current_section = None
    for turn in state.transcript:
        sec = turn.get("section") or ""
        if sec != current_section:
            current_section = sec
            title = _SECTION_TITLES.get(sec, sec or "—")
            lines.append(f"\n### [{title}]\n")
        speaker = turn["speaker"]
        if speaker.startswith("💭"):  # out-of-character aside — italic, distinct
            lines.append(f"*{speaker}: {turn['text']}*\n")
        else:
            lines.append(f"**{speaker}:** {turn['text']}\n")

    if state.observations:
        lines.append("\n## Наблюдения интервьюера\n")
        for o in state.observations:
            lines.append(f"- {o}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json(path, state, persona, indices, respondent_id, label=None,
                author=None) -> None:
    payload = {
        "respondent_id": respondent_id,
        "persona_id": label or persona.id,
        "author": author,
        "consent_given": state.consent_given,
        "metadata": {
            "author": author,
            "n_probes_used": len(state.probes_used),
            "n_refusals": len(state.refusals),
            "n_observations": len(state.observations),
            "encoded_count": len(state.rubric),
            "rubric_total": len(rubric.VARIABLES),
        },
        "coded_variables": state.rubric,
        "indices": indices,
        "chs_band": rubric.chs_band(indices["CHS"]),
        "answers": state.answers,
        "probes_used": state.probes_used,
        "refusals": state.refusals,
        "observations": state.observations,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path, state, indices, respondent_id) -> None:
    """One wide row: respondent_id + every rubric variable + indices."""
    fieldnames = ["respondent_id"] + [v.name for v in rubric.VARIABLES] + list(indices.keys())
    row: dict[str, object] = {"respondent_id": respondent_id}
    for v in rubric.VARIABLES:
        val = state.rubric.get(v.name, "")
        if isinstance(val, list):
            val = "|".join(str(x) for x in val)
        row[v.name] = val
    row.update(indices)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
