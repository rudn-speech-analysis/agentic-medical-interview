"""Interview-domain tools for the AI interviewer.

The key design choice: the AI does NOT see the full protocol upfront.
Instead it calls `advance_section` to reveal the next section's text,
probes, and instructions — one section at a time.  This keeps the model
focused and prevents it from racing ahead.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from agentifier.base_tool import BaseTool
from agentifier.global_state import GlobalState
from agentifier.protocol import SECTIONS, build_advance_message


# ---------------------------------------------------------------------------
# 0. Talk to user — the ONLY way the AI may communicate with the user
# ---------------------------------------------------------------------------

class TalkToUser(BaseTool):
    """Send a message to the user and wait for their typed response.

    This is the **only** channel for communicating with the user.  The AI
    must call this tool every time it wants to speak — whether to ask a
    question, read a protocol text, probe for details, or say goodbye.
    The user's typed response is returned as the tool result.

    The main loop intercepts this tool by name: it prints the message,
    blocks on input(), and feeds the user's text back as the tool result
    so the AI sees it as the return value of talk_to_user.
    """

    @property
    def name(self) -> str:
        return "talk_to_user"

    @property
    def description(self) -> str:
        return (
            "Отправить сообщение пользователю и дождаться его ответа. "
            "Это **единственный** способ общения с пользователем — вызывайте "
            "этот инструмент каждый раз, когда хотите что-либо сказать: "
            "задать вопрос, зачитать текст протокола, уточнить деталь, "
            "попрощаться. Ответ пользователя будет возвращён как результат "
            "инструмента."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": (
                        "Текст, который будет показан пользователю. "
                        "Это может быть вопрос, утверждение, текст протокола — "
                        "всё, что вы хотите сказать пациенту."
                    ),
                }
            },
            "required": ["message"],
        }

    def execute(self, global_state: GlobalState, message: str) -> str:
        # The main loop intercepts talk_to_user by name and handles I/O.
        # If this fallback path is ever hit (e.g. direct registry.dispatch),
        # just return the message so the caller can deal with it.
        return message


# ---------------------------------------------------------------------------
# 1. Advance section — the core tool
# ---------------------------------------------------------------------------

class AdvanceSection(BaseTool):
    """Move to the next protocol section and return its full text.

    On first call returns the intro/consent section.
    On subsequent calls returns V1, V2, …, V10, then closing.
    When the interview is complete returns a done message.
    """

    @property
    def name(self) -> str:
        return "advance_section"

    @property
    def description(self) -> str:
        return (
            "Перейти к следующему разделу протокола интервью. "
            "Возвращает полный текст раздела: инструкцию, основной вопрос "
            "(для зачитывания дословно) и список уточняющих зондов. "
            "Вызывайте этот инструмент КАЖДЫЙ раз, когда завершили работу "
            "с текущим разделом и готовы перейти к следующему. "
            "Самый первый вызов вернёт раздел введения и согласия. "
            "Когда интервью полностью завершено, инструмент сообщит об этом."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, global_state: GlobalState, **kwargs: Any) -> str:
        idx = global_state.section_index

        if idx >= len(SECTIONS):
            return (
                "✅ Интервью полностью завершено. Все разделы пройдены.\n"
                "Поблагодарите пациента. Данные сохранены в состоянии."
            )

        section = SECTIONS[idx]
        global_state.section_index = idx + 1
        global_state.current_question_id = section.id

        return build_advance_message(idx, section)


# ---------------------------------------------------------------------------
# 2. Record consent
# ---------------------------------------------------------------------------

class RecordConsent(BaseTool):
    """Record whether the patient gave informed consent."""

    @property
    def name(self) -> str:
        return "record_consent"

    @property
    def description(self) -> str:
        return (
            "Зафиксировать устное информированное согласие пациента. "
            "Вызывайте после того, как зачитали вводный текст и пациент "
            "ответил. Если согласие НЕ дано — интервью должно быть завершено."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "given": {
                    "type": "boolean",
                    "description": "True если пациент согласился, False если отказался.",
                }
            },
            "required": ["given"],
        }

    def execute(self, global_state: GlobalState, given: bool) -> str:
        global_state.consent_given = given
        global_state.consent_recorded = True
        if given:
            global_state.interview_started = True
            return "✅ Согласие получено. Можно переходить к первому блоку вопросов (вызовите advance_section)."
        global_state.finished = True
        return (
            "❌ Пациент отказался от участия. Вежливо попрощайтесь через talk_to_user "
            "и вызовите end_interview — интервью на этом завершается."
        )


# ---------------------------------------------------------------------------
# 3. Record answer
# ---------------------------------------------------------------------------

class RecordAnswer(BaseTool):
    """Record the patient's verbatim response to the current question."""

    @property
    def name(self) -> str:
        return "record_answer"

    @property
    def description(self) -> str:
        return (
            "Записать дословный ответ пациента на текущий вопрос. "
            "Вызывайте после КАЖДОГО содержательного ответа пациента — "
            "как на основной вопрос, так и на уточняющие зонды. "
            "Ответ сохраняется в привязке к текущему разделу протокола."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "Дословный ответ пациента.",
                }
            },
            "required": ["answer"],
        }

    def execute(self, global_state: GlobalState, answer: str) -> str:
        qid = global_state.current_question_id
        if not qid:
            return "⚠️ Ошибка: текущий раздел не установлен. Сначала вызовите advance_section."
        global_state.answers.setdefault(qid, []).append(answer)
        n = len(global_state.answers[qid])
        return f"✅ Ответ на {qid} записан (сегментов в этом разделе: {n})."


# ---------------------------------------------------------------------------
# 4. Log probe
# ---------------------------------------------------------------------------

class LogProbe(BaseTool):
    """Record that a probing question was used."""

    @property
    def name(self) -> str:
        return "log_probe"

    @property
    def description(self) -> str:
        return (
            "Зафиксировать использование уточняющего вопроса (зонда). "
            "Вызывайте КАЖДЫЙ раз, когда задаёте зонд пациенту — это "
            "необходимо для метрики n_probes_used в протоколе кодирования."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "probe_text": {
                    "type": "string",
                    "description": "Точный текст заданного зонда.",
                }
            },
            "required": ["probe_text"],
        }

    def execute(self, global_state: GlobalState, probe_text: str) -> str:
        qid = global_state.current_question_id
        if not qid:
            return "⚠️ Ошибка: текущий раздел не установлен."
        global_state.probes_used.append(
            {"question_id": qid, "probe_text": probe_text}
        )
        return f"✅ Зонд к {qid} записан. Всего зондов: {len(global_state.probes_used)}."


# ---------------------------------------------------------------------------
# 5. Record refusal
# ---------------------------------------------------------------------------

class RecordRefusal(BaseTool):
    """Record that the patient refused to answer."""

    @property
    def name(self) -> str:
        return "record_refusal"

    @property
    def description(self) -> str:
        return (
            "Зафиксировать отказ пациента отвечать на текущий вопрос. "
            "Вызывайте, когда пациент явно отказывается отвечать."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, global_state: GlobalState, **kwargs: Any) -> str:
        qid = global_state.current_question_id
        if not qid:
            return "⚠️ Ошибка: текущий раздел не установлен."
        global_state.refusals.append(qid)
        return f"⚠️ Отказ на {qid} записан. Всего отказов: {len(global_state.refusals)}."


# ---------------------------------------------------------------------------
# 6. Add observation
# ---------------------------------------------------------------------------

class AddObservation(BaseTool):
    """Record a free-form interviewer observation."""

    @property
    def name(self) -> str:
        return "add_observation"

    @property
    def description(self) -> str:
        return (
            "Записать свободное наблюдение интервьюера: невербальные сигналы, "
            "эмоциональные сдвиги, противоречия, избегаемые темы — всё, что "
            "не попадает в дословные ответы, но важно для анализа."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "observation": {
                    "type": "string",
                    "description": "Текст наблюдения.",
                }
            },
            "required": ["observation"],
        }

    def execute(self, global_state: GlobalState, observation: str) -> str:
        global_state.observations.append(observation)
        return f"✅ Наблюдение записано. Всего: {len(global_state.observations)}."


# ---------------------------------------------------------------------------
# 7. Get interview state
# ---------------------------------------------------------------------------

class GetInterviewState(BaseTool):
    """Return a JSON summary of the current interview progress."""

    @property
    def name(self) -> str:
        return "get_interview_state"

    @property
    def description(self) -> str:
        return (
            "Получить JSON-сводку текущего прогресса интервью: "
            "какие разделы пройдены, сколько ответов записано, "
            "сколько зондов использовано, количество отказов."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, global_state: GlobalState, **kwargs: Any) -> str:
        answered = {
            qid: len(segs) for qid, segs in global_state.answers.items()
        }
        section_ids = [s.id for s in SECTIONS]
        summary = {
            "patient_name": global_state.patient_name,
            "consent_given": global_state.consent_given,
            "current_section": global_state.current_question_id,
            "section_index": global_state.section_index,
            "total_sections": len(SECTIONS),
            "sections_answered": answered,
            "sections_remaining": [
                sid for sid in section_ids[global_state.section_index:]
            ],
            "total_answer_segments": sum(answered.values()),
            "n_probes_used": len(global_state.probes_used),
            "n_refusals": len(global_state.refusals),
            "n_observations": len(global_state.observations),
        }
        return json.dumps(summary, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 8. Set patient name
# ---------------------------------------------------------------------------

class SetPatientName(BaseTool):
    """Record the patient's name once it is known (for deidentified output)."""

    @property
    def name(self) -> str:
        return "set_patient_name"

    @property
    def description(self) -> str:
        return (
            "Зафиксировать имя пациента, как только оно станет известно "
            "(например, представился во вступлении). Используется для метаданных."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Имя пациента."}
            },
            "required": ["name"],
        }

    def execute(self, global_state: GlobalState, name: str = "", **_: Any) -> str:
        global_state.patient_name = name
        return f"✅ Имя пациента сохранено: {name}."


# ---------------------------------------------------------------------------
# 9. End interview — the clean termination signal
# ---------------------------------------------------------------------------

class EndInterview(BaseTool):
    """Signal that the interview is over so the orchestrator can stop."""

    @property
    def name(self) -> str:
        return "end_interview"

    @property
    def description(self) -> str:
        return (
            "Завершить интервью. Вызывайте ОДИН раз, когда: (а) пройдены все "
            "разделы и зачитан текст закрытия, либо (б) пациент отказался от "
            "согласия и вы попрощались. После этого вопросов больше не задаётся, "
            "а система сохраняет транскрипт и закодированные данные."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Краткая причина завершения (completed / consent_declined / aborted).",
                }
            },
            "required": [],
        }

    def execute(self, global_state: GlobalState, reason: str = "completed", **_: Any) -> str:
        global_state.finished = True
        return f"🏁 Интервью завершено ({reason}). Данные будут сохранены."
