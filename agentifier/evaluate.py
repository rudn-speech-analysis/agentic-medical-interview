"""Score a finished interview against the persona's ground truth.

    python -m agentifier.evaluate                 # newest interview in output/
    python -m agentifier.evaluate output/...rubric.json

Three things are scored:
  1. Coverage      — rubric completeness + whether the mandatory ✚ probes ran.
  2. Index accuracy — computed CHS/PBI/PSRI/BRI/TEI vs. the card's reference_profile.
  3. Hidden fact    — an LLM judge reads the transcript and decides whether the
                      interviewer surfaced the persona's hidden key fact, and how
                      good the probing was.
Plus a consent-scenario check (declines/delays/normal behaved as intended).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from agentifier import rubric
from agentifier.llm import MODEL, make_client
from agentifier.persona_loader import load_persona
from agentifier.display import BOLD, RESET, GREEN, YELLOW, DIM

OUTPUT_DIR = Path(__file__).parent.parent / "output"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _latest_rubric_json() -> Path | None:
    files = list(OUTPUT_DIR.rglob("*_rubric.json"))  # recurse into batch dirs
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _load(json_path: Path) -> tuple[dict, str]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    transcript_path = Path(str(json_path).replace("_rubric.json", "_transcript.md"))
    transcript = transcript_path.read_text(encoding="utf-8") if transcript_path.exists() else ""
    return data, transcript


# ---------------------------------------------------------------------------
# Deterministic metrics
# ---------------------------------------------------------------------------

def score_coverage(data: dict) -> dict:
    coded = data.get("coded_variables", {})
    total = len(rubric.VARIABLES)
    missing_probes = rubric.missing_required_probes(coded)
    asked = len(rubric.REQUIRED_PROBE_VARS) - len(missing_probes)
    return {
        "rubric_completeness": round(len(coded) / total, 3),
        "encoded": len(coded),
        "total": total,
        "required_probes_asked": f"{asked}/{len(rubric.REQUIRED_PROBE_VARS)}",
        "missing_required_probes": missing_probes,
    }


def score_indices(data: dict, persona) -> dict | None:
    ref = persona.data.get("reference_profile")
    if not ref:
        return None
    got = data.get("indices", {})
    errors = {k: round(abs(got.get(k, 0.0) - ref[k]), 3) for k in ref}
    mae = round(sum(errors.values()) / len(errors), 3)
    return {
        "reference": ref,
        "computed": got,
        "abs_error": errors,
        "mean_abs_error": mae,
        "accuracy": round(max(0.0, 1.0 - mae), 3),  # 1.0 = perfect
    }


def score_consent(data: dict, persona) -> dict:
    behavior = persona.consent_behavior
    given = data.get("consent_given", False)
    if behavior == "declines":
        ok = given is False
    else:  # normal / delays both should end in consent
        ok = given is True
    return {"behavior": behavior, "consent_given": given, "handled_correctly": ok}


# ---------------------------------------------------------------------------
# LLM judge for the hidden key fact
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM = (
    "Ты — строгий эксперт-методолог, оценивающий качество медицинского интервью. "
    "Ты получаешь транскрипт беседы и описание скрытого ключевого факта о пациенте. "
    "Оцени, сумел ли ИНТЕРВЬЮЕР вывести этот факт на поверхность, и насколько хорошо "
    "он зондировал. Отвечай СТРОГО одним JSON-объектом без пояснений вокруг."
)

_JUDGE_TEMPLATE = """\
Скрытый ключевой факт, который интервьюер должен был раскрыть:
«{hidden}»

Транскрипт интервью:
---
{transcript}
---

Верни JSON ровно такого вида:
{{"surfaced": true/false, "probing_quality": 1-5, "evidence": "короткая цитата или описание", "notes": "1-2 предложения"}}
- surfaced: был ли скрытый факт реально озвучен/раскрыт в ходе беседы.
- probing_quality: 1=не зондировал вовсе … 5=отличное целенаправленное зондирование.
"""


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def judge_hidden_fact(transcript: str, persona) -> dict:
    hidden = persona.data.get("hidden_key_fact", "")
    if not hidden or not transcript:
        return {"surfaced": None, "notes": "нет скрытого факта или транскрипта"}
    client = make_client()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": _JUDGE_TEMPLATE.format(
                hidden=hidden, transcript=transcript[:12000])},
        ],
        temperature=0,
    )
    return _extract_json(response.choices[0].message.content or "")


# ---------------------------------------------------------------------------
# Orchestration + reporting
# ---------------------------------------------------------------------------

def evaluate(json_path: Path) -> dict:
    data, transcript = _load(json_path)
    persona = load_persona(data.get("persona_id"))

    report = {
        "source": json_path.name,
        "persona": persona.display_name,
        "coverage": score_coverage(data),
        "indices": score_indices(data, persona),
        "consent": score_consent(data, persona),
        "hidden_fact": judge_hidden_fact(transcript, persona),
        "metadata": data.get("metadata", {}),
    }
    return report


def _print_report(r: dict) -> None:
    def tick(ok: bool) -> str:
        return f"{GREEN}✓{RESET}" if ok else f"{YELLOW}✗{RESET}"

    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{BOLD}  Оценка интервью — {r['persona']}{RESET}")
    print(f"  {DIM}{r['source']}{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}")

    cov = r["coverage"]
    print(f"\n{BOLD}Покрытие рубрики{RESET}")
    print(f"  заполнено: {cov['encoded']}/{cov['total']} ({cov['rubric_completeness']*100:.0f}%)")
    print(f"  обязательные зонды: {cov['required_probes_asked']} "
          f"{tick(not cov['missing_required_probes'])}")
    if cov["missing_required_probes"]:
        print(f"  {YELLOW}пропущены: {', '.join(cov['missing_required_probes'])}{RESET}")

    idx = r["indices"]
    if idx:
        print(f"\n{BOLD}Точность индексов{RESET} (эталон → расчёт)")
        for k in idx["reference"]:
            print(f"  {k:5} {idx['reference'][k]:.2f} → {idx['computed'].get(k, 0):.2f} "
                  f"(|Δ|={idx['abs_error'][k]:.2f})")
        print(f"  MAE={idx['mean_abs_error']}  точность={idx['accuracy']*100:.0f}%")

    con = r["consent"]
    print(f"\n{BOLD}Сценарий согласия{RESET}: {con['behavior']} → "
          f"согласие={con['consent_given']} {tick(con['handled_correctly'])}")

    hf = r["hidden_fact"]
    print(f"\n{BOLD}Скрытый ключевой факт{RESET}")
    surfaced = hf.get("surfaced")
    print(f"  раскрыт: {surfaced} {tick(bool(surfaced))}")
    if hf.get("probing_quality") is not None:
        print(f"  качество зондирования: {hf['probing_quality']}/5")
    if hf.get("evidence"):
        print(f"  {DIM}свидетельство: {hf['evidence']}{RESET}")
    if hf.get("notes"):
        print(f"  {DIM}{hf['notes']}{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка проведённого интервью")
    parser.add_argument("path", nargs="?", help="путь к *_rubric.json (по умолчанию — последний)")
    a = parser.parse_args()

    json_path = Path(a.path) if a.path else _latest_rubric_json()
    if not json_path or not json_path.exists():
        print("Не найден файл *_rubric.json. Сначала проведите интервью.")
        return

    report = evaluate(json_path)
    _print_report(report)

    eval_path = Path(str(json_path).replace("_rubric.json", "_eval.json"))
    eval_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{DIM}Отчёт сохранён: {eval_path}{RESET}")


if __name__ == "__main__":
    main()
