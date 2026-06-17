"""The interview engine: one reusable `run_interview` loop.

Both the interactive CLI (`main.py`) and the batch generator (`batch.py`) call
this.  Display is fully delegated to callbacks, so the same loop powers a live,
streamed, colorized session or a silent headless run.

The interviewer is persona-agnostic (it never sees the card), so this function
takes only a `patient_fn(message) -> reply` and a few display hooks.
"""

from __future__ import annotations

import json
from typing import Callable, Optional, cast

from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionToolMessageParam,
)

from agentifier.llm import MODEL, make_client, clean_asr, with_retries
from agentifier.global_state import GlobalState
from agentifier.registry import ToolRegistry
from agentifier.interview_tools import (
    TalkToUser, AdvanceSection, RecordConsent, RecordAnswer, LogProbe,
    RecordRefusal, AddObservation, GetInterviewState, SetPatientName, EndInterview,
)
from agentifier.rubric_tools import ListRubricVariables, EncodeVariable, GetRubricProgress

RULE_DIM = "┄" * 60
MAX_IDLE_TURNS = 6  # safety: consecutive no-tool turns before we bail


SYSTEM_PROMPT = """\
Ты — интервьюер, проводящий структурированное медицинское интервью.

## Твой профиль
Ты следуешь строгому протоколу. Основные вопросы зачитываешь ДОСЛОВНО, не
импровизируя. Ты внимателен к ответам пациента и применяешь уточняющие
вопросы (зонды), когда ответ неясен, краток или противоречив.

## Общие правила
- Основной вопрос зачитывай ДОСЛОВНО, как указано в разделе.
- В тексте встречается «[имя]» — подставь любое реалистичное имя и отчество и
  при первом представлении зафиксируй имя пациента через set_patient_name,
  как только он назовётся.
- После вопроса держи паузу, не перебивай, не давай советов, не оценивай.
- Если пациент уходит в сторону — мягко возвращай: «Спасибо, и всё же вернёмся к…».
- Если пациент отвечает кратко или закрыто — обязательно задай зонд, прежде чем идти дальше.
- ОБЯЗАТЕЛЬНЫЕ ЗОНДЫ (✚): в разделах В1, В8, В9 и в завершении есть зонды,
  помеченные «✚ ОБЯЗАТЕЛЬНЫЕ ЗОНДЫ». Их нужно задать ДОСЛОВНО ВСЕГДА, даже если
  ответ кажется полным — без них не закодировать symptom_character,
  coping_strategy_mentioned, medication_class и help_seeking_pathway.
  Если `get_rubric_progress` показывает непустой `missing_required_probes` —
  ты пропустил обязательный зонд, вернись и задай его.

## КРИТИЧЕСКИ ВАЖНО: как общаться с пациентом
Для ЛЮБОГО общения с пациентом используй инструмент `talk_to_user`. Это
единственный способ обратиться к пациенту.

## Закадровые ремарки (видны наблюдателю, НЕ пациенту)
Обычный текст (вне `talk_to_user`) пациент не видит — его видит наблюдатель за
ходом интервью. Используй его как краткую закадровую ремарку: одним коротким
предложением поясняй, что ты сейчас делаешь и почему — что заметил в ответе,
зачем задаёшь зонд, что собираешься закодировать, почему переходишь дальше.
Пиши такую ремарку В ТОМ ЖЕ ходе, что и вызовы инструментов (не трать
отдельный ход только на ремарку). Например: «Ответ закрытый, давит безразличие —
задаю обязательный зонд про характер боли» и тут же вызываешь talk_to_user.

## Ход интервью
1. Вызови `advance_section` — получишь вводный текст и инструкцию.
2. Зачитай вступление через `talk_to_user`, спроси согласие.
3. Когда пациент ответит — `record_consent(given=...)`. Если отказ — попрощайся
   через `talk_to_user` и вызови `end_interview`. Если пациент уходит от ответа
   о согласии — мягко, но настойчиво возвращай его к вопросу, пока не получишь
   явного «да» или «нет».
4. Снова `advance_section` — получишь первый вопрос. Зачитай его.
5. После содержательного ответа — `record_answer`. Нужен зонд — задай его через
   `talk_to_user`, потом `log_probe`, потом снова `record_answer` для уточнения.
6. Когда раздел исчерпан — ЗАКОДИРУЙ его данные (см. ниже), затем `advance_section`.
7. Повторяй, пока `advance_section` не сообщит о завершении. Тогда зачитай текст
   закрытия и вызови `end_interview`.

## Кодирование рубрики (ВАЖНАЯ ЗАДАЧА)
Главная цель интервью — не только разговор, но и структурированные данные.
После каждого блока:
- Вызови `list_rubric_variables(block=N)`, чтобы увидеть, какие переменные этого
  блока нужно заполнить, их типы и допустимые значения.
- Для каждой переменной, которую можно извлечь из ответов, вызови
  `encode_variable(name, value)`. Кодируй только то, что реально следует из слов
  пациента; не выдумывай. Что не прозвучало — оставь незаполненным.
- Иногда сверяйся через `get_rubric_progress`.
Номера блоков: 1=В1–В2, 2=В3–В4, 3=В5–В6, 4=В7–В8, 5=В9, 6=В10, 7=завершение.

## Прочее
- Каждый содержательный ответ — `record_answer`. Каждый зонд — `log_probe`.
- Отказ отвечать на конкретный вопрос — `record_refusal`.
- Невербальные наблюдения, противоречия, эмоциональные сдвиги — `add_observation`.

Можно вызывать несколько инструментов за один ход.

Начинай: вызови `advance_section`.
"""


def build_registry() -> tuple[ToolRegistry, list]:
    registry = ToolRegistry()
    for tool in (
        TalkToUser(), AdvanceSection(), RecordConsent(), RecordAnswer(),
        LogProbe(), RecordRefusal(), AddObservation(), GetInterviewState(),
        SetPatientName(), EndInterview(),
        ListRubricVariables(), EncodeVariable(), GetRubricProgress(),
    ):
        registry.register(tool)
    return registry, registry.get_api_definitions()


def _noop(*_a, **_k) -> None:
    return None


def _rewrite_talk_arg(assistant_msg: dict, call_id: str, new_message: str) -> None:
    """Rewrite a talk_to_user tool-call's `message` arg in the assistant message
    already appended to history. Used when a human voice-actor reads (and may
    diverge from) the interviewer's drafted question: the agent's own memory is
    set to what was actually said, so it continues from there."""
    for tc in assistant_msg.get("tool_calls", []):
        if tc.get("id") == call_id:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except (json.JSONDecodeError, KeyError):
                args = {}
            args["message"] = new_message
            tc["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
            return


def run_interview(
    patient_fn: Callable[[str, Callable[[str, str], None]], str],
    *,
    on_say: Callable[[str], None] = _noop,
    on_commentary: Callable[[str, str], None] = _noop,
    on_diag: Callable[[str], None] = _noop,
    extra_system: Optional[str] = None,
    annotate_reply: Optional[Callable[[str, Callable[[str, str], None]], str]] = None,
    voice_act_interviewer: Optional[Callable[[str, Callable[[str, str], None]], str]] = None,
    clean_interviewer_asr: bool = False,
    on_checkpoint: Optional[Callable[[list, GlobalState], None]] = None,
    resume: Optional[dict] = None,
) -> GlobalState:
    """Drive one interview to completion and return its GlobalState.

    `patient_fn(interviewer_message, log)` returns the patient's reply (and may do
    its own streamed display); `log(speaker, text)` records a transcript entry, so
    the patient can log its asides in order. patient_fn may raise KeyboardInterrupt.
    `on_say` shows an interviewer line; `on_commentary(who, text)` shows an
    out-of-character remark; `on_diag` shows debug traces.
    `extra_system` is appended to the interviewer's system prompt.
    `annotate_reply(reply, log)` may decorate the patient's reply before the
    interviewer sees it (speech mode appends prosody measurements); the
    transcript always logs the undecorated reply.
    `voice_act_interviewer(drafted_text, log)` (duet mode) lets a human voice the
    interviewer's drafted question; it returns what was actually said (ASR),
    which replaces the draft everywhere — logged, sent to the patient, and
    rewritten into the interviewer agent's own history. When set, `on_say` is
    not called (the hook handles display + recording itself).
    `clean_interviewer_asr` (duet + SPEECH_CLEAN_ASR): clean the recognised
    interviewer turn before it enters the interviewer agent's memory, so ASR
    noise doesn't degrade its later questions; the transcript and the patient
    still receive the raw ASR.
    `on_checkpoint(messages, state)` (optional) is called after every turn (and
    on interrupt/failure) so the caller can persist the interview for `--resume`.
    `resume` (optional) is `{"messages": [...], "state": GlobalState}` from a
    prior checkpoint: the interviewer's memory and state are restored from it
    instead of started fresh (the patient agent is restored by the caller).
    """
    client = make_client()
    registry, tools_defs = build_registry()

    if resume:
        # Saved interviewer memory already includes its system message (built
        # with the same extra_system, validated by the caller's mode check).
        messages: list[ChatCompletionMessageParam] = resume["messages"]
        state = resume["state"]
    else:
        state = GlobalState()
        system_prompt = SYSTEM_PROMPT + ("\n" + extra_system if extra_system else "")
        sys_msg: ChatCompletionSystemMessageParam = {"role": "system", "content": system_prompt}
        messages = [sys_msg]
    idle_turns = 0

    try:
        while not state.finished:
            on_diag(RULE_DIM)
            response = with_retries(
                lambda: client.chat.completions.create(
                    model=MODEL, messages=messages, tools=tools_defs,
                    tool_choice="auto",
                ),
                on_retry=on_diag,
            )
            msg = response.choices[0].message
            assistant_msg = cast(
                ChatCompletionAssistantMessageParam, msg.model_dump(exclude_none=True))
            messages.append(assistant_msg)

            if msg.content and msg.content.strip():
                on_commentary("Интервьюер", msg.content)
                state.log("💭 Интервьюер", msg.content.strip())  # record for the log

            if not msg.tool_calls:
                idle_turns += 1
                if idle_turns >= MAX_IDLE_TURNS:
                    on_diag("Слишком много ходов без действий — завершаю.")
                    break
                messages.append({
                    "role": "user",
                    "content": "Продолжай через инструменты (talk_to_user / advance_section / encode_variable …).",
                })
                continue
            idle_turns = 0

            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments or "{}")

                if tool_name == "talk_to_user":
                    interviewer_text = tool_args.get("message", "")
                    if voice_act_interviewer is not None:
                        # A human voices the drafted question; ASR is canonical.
                        spoken = voice_act_interviewer(interviewer_text, state.log)
                        if spoken and spoken != interviewer_text:
                            # Memory gets the cleaned text (no degradation); the
                            # transcript + patient still get the raw ASR below.
                            mem = clean_asr(spoken, client) if clean_interviewer_asr else spoken
                            _rewrite_talk_arg(assistant_msg, tool_call.id, mem)
                        interviewer_text = spoken
                    else:
                        on_say(interviewer_text)
                    state.log("Интервьюер", interviewer_text)

                    # patient_fn receives state.log so any aside it emits during
                    # the turn is recorded in order, just before the spoken reply.
                    reply = patient_fn(interviewer_text, state.log)
                    state.log("Пациент", reply)
                    content = annotate_reply(reply, state.log) if annotate_reply else reply
                    messages.append(ChatCompletionToolMessageParam(
                        role="tool", tool_call_id=tool_call.id, content=content,
                    ))
                else:
                    result = registry.dispatch(tool_name, state, tool_args)
                    preview = json.dumps(tool_args, ensure_ascii=False)
                    if len(preview) > 120:
                        preview = preview[:117] + "..."
                    on_diag(f"⚙ {tool_name}({preview}) → {result}")
                    messages.append(ChatCompletionToolMessageParam(
                        role="tool", tool_call_id=tool_call.id, content=result,
                    ))

            # Persist only at the end of a complete turn, when `messages` is in a
            # consistent state (every tool_call has its tool result). Saving
            # mid-turn would leave a dangling tool_call that a resumed run can't
            # send back to the API. A crash/outage/Ctrl-C mid-turn therefore
            # resumes from the last clean turn (re-asking at most one question),
            # and the audio clips already recorded are preserved on disk.
            if on_checkpoint:
                on_checkpoint(messages, state)
    except KeyboardInterrupt:
        # A pause, not a natural conclusion: mark it so the caller keeps the
        # checkpoint (and the recorded clips) for --resume instead of finalizing.
        state.finished = True
        state.interrupted = True

    return state
