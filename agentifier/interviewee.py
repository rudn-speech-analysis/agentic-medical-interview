"""The patient agent (interviewee).

Driven by a persona card.  It is a plain chat agent that speaks as the
patient.  Tools: `ask_supervisor` (a question the card cannot answer goes to
the human supervisor and the reply is folded into the card), `aside`
(out-of-character remark for the observer), and — in speech mode — `set_voice`
(how the next replies should *sound*; consumed by the TTS pipeline).
"""

from __future__ import annotations

import json
from typing import Callable, Optional, cast

from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
)

from agentifier.llm import MODEL, make_client, clean_asr, with_retries
from agentifier.persona_loader import Persona
from agentifier.speech import (
    PATIENT_VOICE_PROMPT, PATIENT_ACTING_PROMPT, VoiceDirective,
)


_ASK_SUPERVISOR_TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "ask_supervisor",
        "description": (
            "Спросить у супервизора (человека) факт о персонаже, которого нет в "
            "карточке, но который нужен для достоверного ответа. Используй ТОЛЬКО "
            "когда без этого факта нельзя ответить, не противореча образу. "
            "Полученный ответ затем используй как свой собственный."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Чёткий вопрос супервизору о факте, которого нет в карточке.",
                }
            },
            "required": ["question"],
        },
    },
}

_ASIDE_TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "aside",
        "description": (
            "Закадровая ремарка для наблюдателя (не для интервьюера): коротко "
            "поясни, что ты как персонаж сейчас делаешь и почему — например, "
            "почему скрываешь или, наоборот, раскрываешь информацию, что чувствуешь. "
            "Вызови ЭТОТ инструмент ПЕРЕД своей репликой, когда есть что прокомментировать. "
            "Одно короткое предложение."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "note": {"type": "string", "description": "Короткая ремарка от первого лица."}
            },
            "required": ["note"],
        },
    },
}

_VOICE_TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "set_voice",
        "description": (
            "Задай, КАК будут звучать твои следующие реплики (озвучка синтезом "
            "речи). Вызывай ПЕРЕД репликой, когда внутреннее состояние персонажа "
            "меняется; настройка сохраняется до следующего вызова. Можно менять "
            "только часть параметров."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tempo": {"type": "string", "enum": list(VoiceDirective._TEMPO)},
                "pitch": {"type": "string", "enum": list(VoiceDirective._PITCH)},
                "pauses": {"type": "string", "enum": list(VoiceDirective._PAUSE_MS)},
                "volume": {"type": "string", "enum": list(VoiceDirective._GAIN)},
                "emotion": {
                    "type": "string",
                    "description": "Эмоция одним словом: тревога, спокойствие, "
                                   "раздражение, грусть, смущение…",
                },
            },
        },
    },
}


class Interviewee:
    def __init__(
        self,
        persona: Persona,
        supervisor_input: Callable[[str], str],
        on_aside: Optional[Callable[[str], None]] = None,
        persist_supplements: bool = True,
        variation: Optional[str] = None,
        speech: bool = False,
        voice_acting: bool = False,
    ):
        """`supervisor_input(question) -> answer` prompts the human supervisor.
        `on_aside(note)` (optional) displays the patient's out-of-character remarks.
        `persist_supplements=False` keeps supervisor answers out of the card file
        (used in batch runs so mass generation doesn't mutate the personas).
        `variation` is a transient "today's state" modifier for diversity.
        `speech=True` adds the set_voice tool; the current directive is then
        readable via `self.voice` after each respond()."""
        self.persona = persona
        self.supervisor_input = supervisor_input
        self.on_aside = on_aside
        self.persist_supplements = persist_supplements
        self.voice: dict = {}  # current set_voice state (speech mode)
        self.tools = [_ASK_SUPERVISOR_TOOL, _ASIDE_TOOL] + ([_VOICE_TOOL] if speech else [])
        self.client = make_client()
        system = persona.build_system_prompt(variation)
        if speech:
            system += "\n\n" + PATIENT_VOICE_PROMPT
        if voice_acting:
            system += "\n\n" + PATIENT_ACTING_PROMPT
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system}
        ]

    def respond(
        self,
        interviewer_message: str,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Take what the interviewer said, return the patient's spoken reply.

        Streams the model output.  `on_chunk` (if given) is called with each
        piece of *spoken* text as it arrives — tool-call turns produce no
        chunks.  The full reply is also returned.
        """
        self.messages.append({"role": "user", "content": interviewer_message})

        # Tool loop: keep streaming until the model produces plain spoken text.
        while True:
            content_parts: list[str] = []
            # index -> partial {"id", "name", "arguments"}
            tool_acc: dict[int, dict[str, str]] = {}

            # Retry the connection setup (where a transient connect/timeout
            # would fire) before any chunk streams, so a brief blip doesn't
            # crash the interview and we don't double-print streamed text.
            stream = with_retries(lambda: self.client.chat.completions.create(
                model=MODEL,
                messages=self.messages,
                tools=self.tools,
                tool_choice="auto",
                stream=True,
            ))
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
                    if on_chunk:
                        on_chunk(delta.content)
                for tc in delta.tool_calls or []:
                    acc = tool_acc.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        acc["id"] = tc.id
                    if tc.function and tc.function.name:
                        acc["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        acc["arguments"] += tc.function.arguments

            if tool_acc:
                # Reconstruct the assistant tool-call turn for history.
                calls = [
                    {
                        "id": a["id"],
                        "type": "function",
                        "function": {"name": a["name"], "arguments": a["arguments"]},
                    }
                    for a in tool_acc.values()
                ]
                self.messages.append(cast(
                    ChatCompletionAssistantMessageParam,
                    {"role": "assistant", "content": None, "tool_calls": calls},
                ))
                for a in tool_acc.values():
                    try:
                        args = json.loads(a["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    self.messages.append(ChatCompletionToolMessageParam(
                        role="tool",
                        tool_call_id=a["id"],
                        content=self._dispatch_tool(a["name"], args),
                    ))
                continue  # let the model now produce its spoken reply

            text = "".join(content_parts).strip()
            self.messages.append({"role": "assistant", "content": text})
            return text

    def override_last_reply(self, text: str) -> None:
        """Replace the patient's last spoken turn with `text`.

        Used by voice-acting mode: the agent drafts a reply, but a human voice
        actor may say something different. Rewriting the agent's own history to
        what was actually said (from ASR) lets the agent pick up from where the
        human left off, rather than from its discarded draft.
        """
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant" and msg.get("content") is not None:
                msg["content"] = text
                return
        self.messages.append({"role": "assistant", "content": text})

    def cleaned_asr(self, text: str) -> str:
        """Normalize this turn's ASR (fix recognition noise, keep meaning) before
        it is folded into the agent's memory — see llm.clean_asr. Reuses the
        patient's own client."""
        return clean_asr(text, self.client)

    def _dispatch_tool(self, name: str, args: dict) -> str:
        if name == "aside":
            note = args.get("note", "")
            if self.on_aside:
                self.on_aside(note)
            return "(ремарка показана наблюдателю)"
        if name == "set_voice":
            self.voice.update({k: v for k, v in args.items() if v})
            return f"(голос обновлён: {json.dumps(self.voice, ensure_ascii=False)})"
        if name == "ask_supervisor":
            question = args.get("question", "")
            answer = self.supervisor_input(question)
            if self.persist_supplements:
                self.persona.add_supplement(question, answer)  # enrich card for future runs
            return answer or "(супервизор не дал уточнения)"
        return f"(неизвестный инструмент: {name})"
