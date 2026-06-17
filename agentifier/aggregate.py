"""Merge every per-interview rubric CSV into one dataset + print a summary.

    python -m agentifier.aggregate            # writes output/dataset.csv, prints stats
    python -m agentifier.aggregate --out X.csv

Each interview writes `output/<stamp>_<persona>_rubric.csv` (one row).  This
collects them into a single wide table — the starting point for the Part-III
analysis (correlations, clustering, wordclouds).  Stdlib only, no pandas.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from agentifier import rubric

OUTPUT_DIR = Path(__file__).parent.parent / "output"
INDEX_COLS = ["PBI", "PSRI", "BRI", "TEI", "CHS"]


def collect_rows() -> tuple[list[str], list[dict[str, str]]]:
    """Read every *_rubric.csv (recursively), union columns → (fieldnames, rows)."""
    files = sorted(OUTPUT_DIR.rglob("*_rubric.csv"))  # recurse into per-batch dirs
    rows: list[dict[str, str]] = []
    fieldnames: list[str] = ["respondent_id"] + [v.name for v in rubric.VARIABLES] + INDEX_COLS
    seen = set(fieldnames)
    seen_ids: set[str] = set()  # dedupe: a file copied into two scanned dirs counts once
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rid = row.get("respondent_id", "")
                if rid and rid in seen_ids:
                    continue
                seen_ids.add(rid)
                rows.append(row)
                for k in row:
                    if k not in seen:
                        seen.add(k)
                        fieldnames.append(k)
    return fieldnames, rows


def write_dataset(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _floats(rows: list[dict[str, str]], col: str) -> list[float]:
    out = []
    for r in rows:
        v = r.get(col, "")
        if v not in ("", None):
            try:
                out.append(float(v))
            except ValueError:
                pass
    return out


def print_summary(rows: list[dict[str, str]]) -> None:
    n = len(rows)
    print(f"\nИнтервью в выборке: {n}")
    if not n:
        return

    print("\nСоставные индексы (M ± SD, min–max):")
    for col in INDEX_COLS:
        vals = _floats(rows, col)
        if not vals:
            continue
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        print(f"  {col:5} {statistics.mean(vals):.3f} ± {sd:.3f}   "
              f"[{min(vals):.3f}–{max(vals):.3f}]")

    print("\nЗаполненность переменных (доля интервью с ненулевым значением):")
    fill = []
    for v in rubric.VARIABLES:
        filled = sum(1 for r in rows if r.get(v.name, "") not in ("", None))
        fill.append((filled / n, v.name))
    fill.sort()
    worst = fill[:8]
    print("  Реже всего заполняются:")
    for frac, name in worst:
        print(f"    {name:32} {frac*100:5.0f}%")
    overall = statistics.mean(f for f, _ in fill)
    print(f"  Средняя заполненность рубрики: {overall*100:.0f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка датасета из рубрик")
    parser.add_argument("--out", "-o", default=str(OUTPUT_DIR / "dataset.csv"))
    a = parser.parse_args()

    if not OUTPUT_DIR.exists():
        print("Папка output/ пуста — сначала проведите хотя бы одно интервью.")
        return
    fieldnames, rows = collect_rows()
    if not rows:
        print("Не найдено ни одного *_rubric.csv в output/.")
        return
    out_path = Path(a.out)
    write_dataset(out_path, fieldnames, rows)
    print(f"Датасет записан: {out_path}  ({len(rows)} строк, {len(fieldnames)} столбцов)")
    print_summary(rows)


if __name__ == "__main__":
    main()
