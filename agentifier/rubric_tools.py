"""Tools the interviewer uses to encode the rubric (numerical/categorical data).

The interviewer is expected to translate the patient's free-text answers into
the coded variables defined in `rubric.py`.  These tools let it see what is
still missing and fill values in with validation, so the final artifact is a
clean, analysable data row rather than a transcript alone.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from agentifier.base_tool import BaseTool
from agentifier.global_state import GlobalState
from agentifier import rubric


class ListRubricVariables(BaseTool):
    """Show which rubric variables are still pending (optionally per block)."""

    @property
    def name(self) -> str:
        return "list_rubric_variables"

    @property
    def description(self) -> str:
        return (
            "Показать переменные рубрики, которые нужно закодировать: их тип, "
            "допустимые значения и какие уже заполнены, а какие ещё нет. "
            "Передайте block (1–6 для блоков вопросов, 7 для завершения), чтобы "
            "увидеть только переменные текущего блока — вызывайте это сразу после "
            "того, как закончили блок, и закодируйте всё, что можно извлечь из ответов."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "block": {
                    "type": "integer",
                    "description": "Номер блока 1–7. Если не указан — показываются все блоки.",
                }
            },
            "required": [],
        }

    def execute(self, global_state: GlobalState, block: int | None = None, **_: Any) -> str:
        variables = (
            rubric.variables_for_block(block) if block is not None else list(rubric.VARIABLES)
        )
        if not variables:
            return f"Нет переменных для блока {block}."
        lines = []
        for v in variables:
            if v.name in global_state.rubric:
                status = f"✅ = {global_state.rubric[v.name]}"
            else:
                status = "⬜ НЕ ЗАПОЛНЕНО"
            req = " ✚ОБЯЗАТЕЛЬНЫЙ ЗОНД" if v.name in rubric.REQUIRED_PROBE_VARS else ""
            lines.append(f"[{v.name}]{req} ({v.spec()}) — {v.description} → {status}")
        pending = [v.name for v in variables if v.name not in global_state.rubric]
        header = (
            f"Блок {block}: " if block is not None else "Все блоки: "
        ) + f"{len(variables) - len(pending)}/{len(variables)} заполнено."
        if pending:
            header += f" Осталось: {', '.join(pending)}"
        return header + "\n" + "\n".join(lines)


class EncodeVariable(BaseTool):
    """Set one rubric variable's coded value (validated against its schema)."""

    @property
    def name(self) -> str:
        return "encode_variable"

    @property
    def description(self) -> str:
        return (
            "Закодировать ОДНУ переменную рубрики числовым или категориальным "
            "значением, извлечённым из ответов пациента. Значение проверяется по "
            "схеме переменной. Кодируйте только то, что реально следует из ответов; "
            "не выдумывайте. Используйте list_rubric_variables, чтобы узнать имена и "
            "допустимые значения."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Имя переменной, например symptom_intensity или smoking.",
                },
                "value": {
                    "description": (
                        "Значение: число для числовых/порядковых, 0/1 для бинарных, "
                        "строка-категория для категориальных, список строк для "
                        "категориальных-мульти (medication_class)."
                    ),
                },
            },
            "required": ["name", "value"],
        }

    def execute(self, global_state: GlobalState, name: str = "", value: Any = None, **_: Any) -> str:
        var = rubric.BY_NAME.get(name)
        if not var:
            return (
                f"⚠️ Неизвестная переменная '{name}'. "
                "Вызовите list_rubric_variables, чтобы увидеть допустимые имена."
            )
        ok, msg, coerced = var.validate(value)
        if not ok:
            return f"⚠️ Значение для {name} отклонено: {msg}."
        global_state.rubric[name] = coerced
        done = len(global_state.rubric)
        total = len(rubric.VARIABLES)
        return f"✅ {name} = {coerced}. Закодировано {done}/{total} переменных."


class GetRubricProgress(BaseTool):
    """Summarise coding progress and the live composite indices."""

    @property
    def name(self) -> str:
        return "get_rubric_progress"

    @property
    def description(self) -> str:
        return (
            "Сводка прогресса кодирования: сколько переменных заполнено по каждому "
            "блоку, какие остаются пустыми, и текущие значения составных индексов "
            "(CHS, PBI, PSRI, BRI, TEI), рассчитанные по уже введённым данным."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, global_state: GlobalState, **_: Any) -> str:
        per_block: dict[int, dict[str, Any]] = {}
        for v in rubric.VARIABLES:
            b = per_block.setdefault(v.block, {"done": 0, "total": 0, "pending": []})
            b["total"] += 1
            if v.name in global_state.rubric:
                b["done"] += 1
            else:
                b["pending"].append(v.name)
        indices = rubric.compute_indices(global_state.rubric)
        summary = {
            "encoded_total": f"{len(global_state.rubric)}/{len(rubric.VARIABLES)}",
            "by_block": {
                str(b): f"{d['done']}/{d['total']}" for b, d in sorted(per_block.items())
            },
            "pending_by_block": {
                str(b): d["pending"] for b, d in sorted(per_block.items()) if d["pending"]
            },
            "indices_so_far": indices,
            "chs_band": rubric.chs_band(indices["CHS"]),
            "missing_required_probes": {
                name: rubric.REQUIRED_PROBE_VARS[name]
                for name in rubric.missing_required_probes(global_state.rubric)
            },
        }
        return json.dumps(summary, ensure_ascii=False, indent=2)
