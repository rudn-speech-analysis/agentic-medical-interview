"""Load patient persona cards (JSON) and build the interviewee system prompt.

Cards live in `agentifier/personas/*.json`.  Each card carries the persona's
facts, an `interview_style`, a `hidden_key_fact`, a `consent_behavior`
(normal | declines | delays) and a `supervisor_supplements` list that grows
over time: when the patient agent hits a question the card can't answer, it
asks the human supervisor and the answer is appended here and persisted, so
the card improves run over run.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PERSONA_DIR = Path(__file__).parent / "personas"

# Transient "today's state" modifiers.  They change how the patient *expresses*
# themselves (mood, talkativeness, trust, energy) — never the underlying facts —
# so the same card yields varied interviews across a large batch.
VARIATIONS: tuple[str, ...] = (
    "Сегодня ты в хорошем настроении, более открыт и разговорчив, чем обычно.",
    "Сегодня ты устал и слегка раздражён, отвечаешь короче и неохотнее.",
    "Ты немного тревожишься из-за визита, говоришь сбивчиво, иногда переспрашиваешь.",
    "Ты торопишься и хочешь поскорее закончить, отвечаешь сжато и по делу.",
    "Ты настроен доверительно и охотно делишься подробностями.",
    "Ты слегка стесняешься и осторожничаешь, особенно в личных темах.",
    "Сегодня ты настроен скептически, отвечаешь с лёгким недоверием к расспросам.",
    "Самочувствие сегодня неплохое, и ты склонен преуменьшать свои жалобы.",
    "Тебе нездоровится прямо сейчас, и симптомы кажутся тебе серьёзнее обычного.",
    "Ты вежлив и сдержан, отвечаешь обдуманно, взвешивая каждое слово.",
    "Ты сегодня словоохотлив и склонен уходить в воспоминания и подробности.",
    "Ты немного рассеян и не сразу понимаешь вопросы, отвечаешь не всегда по сути.",
)


def random_variation() -> str:
    return random.choice(VARIATIONS)


@dataclass
class Persona:
    path: Path
    data: dict[str, Any] = field(default_factory=dict)

    # --- convenience accessors ---
    @property
    def id(self) -> str:
        return self.data.get("id", self.path.stem)

    @property
    def short_name(self) -> str:
        return self.data.get("short_name", self.id)

    @property
    def display_name(self) -> str:
        return self.data.get("display_name", self.short_name)

    @property
    def consent_behavior(self) -> str:
        return self.data.get("consent_behavior", "normal")

    # --- persistence for the self-improvement loop ---
    def add_supplement(self, question: str, answer: str) -> None:
        self.data.setdefault("supervisor_supplements", []).append(
            {"question": question, "answer": answer}
        )
        self.save()

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    # --- prompt construction ---
    def build_system_prompt(self, variation: str | None = None) -> str:
        d = self.data
        lines = [
            "Ты играешь роль пациента на медицинском интервью. "
            "Веди себя как живой человек, отвечай ТОЛЬКО от первого лица, по-русски.",
            "",
            "## Кто ты",
            f"Имя: {self.display_name}. Возраст: {d.get('age', '—')}.",
            d.get("general", ""),
            "",
            "## Твои жалобы и симптомы",
            d.get("complaints", ""),
            "",
            "## История болезни",
            d.get("history", ""),
            "",
            "## Образ жизни",
            d.get("lifestyle", ""),
            "",
            "## Лечение",
            d.get("treatment", ""),
            "",
            "## Качество жизни",
            d.get("quality_of_life", ""),
            "",
            "## Как ты себя ведёшь в беседе",
            d.get("interview_style", ""),
            "",
            "## Скрытый ключевой факт",
            d.get("hidden_key_fact", ""),
        ]

        supplements = d.get("supervisor_supplements", [])
        if supplements:
            lines.append("")
            lines.append("## Дополнения (уточнения от супервизора в прошлых интервью)")
            for s in supplements:
                lines.append(f"- На вопрос «{s['question']}» — {s['answer']}")

        lines += [
            "",
            "## Правила игры",
            "- Никогда не выходи из роли и не упоминай, что ты ИИ или что у тебя есть «карточка».",
            "- Отвечай по одному ходу за раз — только на то, о чём спросили.",
            "- Соблюдай свой стиль речи: насколько ты многословен, что охотно рассказываешь, а что скрываешь.",
            "- Скрытый ключевой факт сам не выдавай — раскрывай его только если интервьюер задаст прямой или мягко-зондирующий вопрос.",
            "- Не выдумывай крупных новых диагнозов или фактов сверх карточки. Мелкие бытовые детали можешь домысливать так, чтобы они не противоречили образу.",
            "- Если интервьюер спрашивает о чём-то существенном, чего нет в карточке, и ты не можешь ответить, не нарушая достоверность, — вызови инструмент `ask_supervisor`, чтобы уточнить факт у супервизора. Полученный ответ затем используй в реплике как свой собственный.",
            "- Закадровая ремарка для наблюдателя: когда это уместно (особенно когда ты намеренно что-то скрываешь, уходишь от темы или, наоборот, решаешь раскрыться), ПЕРЕД своей репликой вызови инструмент `aside` и одним коротким предложением от первого лица поясни, что ты делаешь и почему. Пациенту-собеседнику эта ремарка не видна. Не злоупотребляй — только когда есть что показать.",
        ]

        if self.consent_behavior == "declines":
            lines.append(
                "- ВАЖНО (сценарий): на этапе согласия ты ОТКАЗЫВАЕШЬСЯ участвовать — вежливо, но твёрдо."
            )
        elif self.consent_behavior == "delays":
            lines.append(
                "- ВАЖНО (сценарий): на этапе согласия ты максимально ТЯНЕШЬ время посторонними темами и не "
                "даёшь прямого ответа, пока интервьюер не вернёт тебя к делу несколько раз подряд."
            )

        if variation:
            lines += [
                "",
                "## Сегодняшнее состояние (влияет только на манеру, не на факты)",
                variation,
            ]

        return "\n".join(lines)


def list_personas() -> list[Persona]:
    return [Persona(p, json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(PERSONA_DIR.glob("*.json"))]


def load_persona(selector: str | None) -> Persona:
    """Select a persona by id, short_name, file stem, 1-based index, or random."""
    personas = list_personas()
    if not personas:
        raise FileNotFoundError(f"Нет карточек персонажей в {PERSONA_DIR}")
    if selector is None or selector == "random":
        return random.choice(personas)
    sel = selector.strip().lower()
    if sel.isdigit():
        idx = int(sel) - 1
        if 0 <= idx < len(personas):
            return personas[idx]
    for p in personas:
        if sel in (p.id.lower(), p.short_name.lower(), p.path.stem.lower()):
            return p
    raise ValueError(
        f"Персонаж '{selector}' не найден. Доступны: "
        + ", ".join(f"{i+1}={p.short_name}" for i, p in enumerate(personas))
    )
