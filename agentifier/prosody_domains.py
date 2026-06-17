"""Link measured prosody to the structured-interview domain it was produced in.

New voiced runs already record `question_id` / `block` / `block_title` on every
reply in `*_prosody.json` (see output_writer._write_speech). This module
back-fills the SAME fields onto interviews that were collected *before* that
linkage existed, by reconstructing the per-reply domain from the sibling
`*_transcript.md` — the Nth «Пациент» line in the transcript is the Nth voiced
reply, and the `### [title]` header above it names the active section.

    python -m agentifier.prosody_domains            # back-fill all of output/
    python -m agentifier.prosody_domains --force    # re-tag even if already set
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from agentifier.protocol import SECTIONS, block_title

OUTPUT_DIR = Path(__file__).parent.parent / "output"

# section title (as written into the transcript header) → id / block_num
_TITLE_TO_ID = {s.title: s.id for s in SECTIONS}
_TITLE_TO_BLOCK = {s.title: s.block_num for s in SECTIONS}

_HEADER_RE = re.compile(r"^###\s*\[(.+?)\]\s*$")
_PATIENT_RE = re.compile(r"^\*\*Пациент:\*\*")  # real reply, not the «💭 Пациент» aside


def patient_reply_domains(transcript_md: str) -> list[tuple[str, int | None]]:
    """(section_id, block_num) for each patient reply, in transcript order."""
    out: list[tuple[str, int | None]] = []
    current_title = ""
    for line in transcript_md.splitlines():
        m = _HEADER_RE.match(line.strip())
        if m:
            current_title = m.group(1)
            continue
        if _PATIENT_RE.match(line):
            out.append((
                _TITLE_TO_ID.get(current_title, ""),
                _TITLE_TO_BLOCK.get(current_title),
            ))
    return out


def backfill_file(prosody_path: Path, force: bool = False) -> int:
    """Tag each reply in one prosody.json with its domain. Returns the number of
    replies updated (0 if nothing to do / no transcript found)."""
    data = json.loads(prosody_path.read_text(encoding="utf-8"))
    replies = data.get("replies", [])
    if not replies:
        return 0
    if not force and all("block" in r for r in replies):
        return 0  # already linked (a new-style run)

    transcript_path = Path(str(prosody_path).replace("_prosody.json", "_transcript.md"))
    if not transcript_path.exists():
        return 0
    domains = patient_reply_domains(transcript_path.read_text(encoding="utf-8"))

    updated = 0
    for rec in replies:
        i = rec.get("turn", 0) - 1
        if 0 <= i < len(domains):
            sec, bnum = domains[i]
            rec["question_id"] = sec
            rec["block"] = bnum
            rec["block_title"] = block_title(bnum)
            updated += 1
    if updated:
        prosody_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return updated


def main() -> None:
    ap = argparse.ArgumentParser(description="Привязать просодию к доменам интервью")
    ap.add_argument("--force", action="store_true",
                    help="перетегировать даже уже размеченные файлы")
    a = ap.parse_args()

    files = sorted(OUTPUT_DIR.rglob("*_prosody.json"))
    if not files:
        print("Файлы *_prosody.json не найдены.")
        return
    total_files = total_replies = 0
    for pj in files:
        n = backfill_file(pj, force=a.force)
        if n:
            total_files += 1
            total_replies += n
            print(f"  +{n:2} реплик(и) ← {pj.name}")
    print(f"\nРазмечено: {total_replies} реплик в {total_files} файл(ах) "
          f"из {len(files)} (остальные уже размечены).")


if __name__ == "__main__":
    main()
