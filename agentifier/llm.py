"""Shared LLM client configuration.

Settings are read from `config.env` at the project root (simple KEY=VALUE
lines) with environment variables taking precedence.  Keeping the key in
config.env keeps it out of the source files.
"""

import os
import random
import time
from pathlib import Path
from typing import Callable, Optional, TypeVar

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

_CONFIG_PATH = Path(__file__).parent.parent / "config.env"


def _load_config() -> None:
    """Populate os.environ from config.env without overriding real env vars."""
    if not _CONFIG_PATH.exists():
        return
    for raw in _CONFIG_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_config()

BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

# Network resilience. The original crash was the SDK's short default *connect*
# timeout (5 s) firing on a transient blip, with too few retries. A single float
# timeout covers connect/read/write/pool alike; max_retries is the SDK's own
# exponential-backoff layer (429/5xx/timeouts), and with_retries() wraps another
# layer on top so even a minute-long outage rides out instead of crashing.
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "60"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "5"))
LLM_RETRY_ATTEMPTS = int(os.environ.get("LLM_RETRY_ATTEMPTS", "4"))

# Errors worth retrying: transient transport/timeout/overload, not 4xx (a bad
# request won't fix itself).
_TRANSIENT_ERRORS = (
    APITimeoutError, APIConnectionError, RateLimitError, InternalServerError,
)

T = TypeVar("T")


def make_client() -> OpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY не задан. Укажите его в config.env или в переменной окружения."
        )
    return OpenAI(api_key=api_key, base_url=BASE_URL,
                  timeout=LLM_TIMEOUT, max_retries=LLM_MAX_RETRIES)


def with_retries(fn: Callable[[], T], *, attempts: Optional[int] = None,
                 base_delay: float = 3.0,
                 on_retry: Optional[Callable[[str], None]] = None) -> T:
    """Run `fn()` and retry on transient LLM/transport failures with exponential
    backoff + jitter. This is an extra layer above the SDK's own `max_retries`,
    so a brief network/API outage mid-interview is ridden out rather than
    crashing the run. `on_retry(message)` (if given) is called before each wait,
    e.g. to surface the retry in the diagnostic stream. Re-raises the last error
    once attempts are exhausted (the caller can then checkpoint + report)."""
    attempts = attempts or LLM_RETRY_ATTEMPTS
    last: Optional[BaseException] = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except _TRANSIENT_ERRORS as e:
            last = e
            if i >= attempts:
                break
            delay = min(base_delay * (2 ** (i - 1)), 30.0) + random.uniform(0, 1.5)
            if on_retry:
                on_retry(f"⚠ сбой связи с LLM ({type(e).__name__}); "
                         f"повтор через {delay:.0f} с (попытка {i}/{attempts - 1})…")
            time.sleep(delay)
    assert last is not None
    raise last


# ---------------------------------------------------------------------------
# ASR cleanup (voice-acting / duet)
# ---------------------------------------------------------------------------

_ASR_CLEAN_SYSTEM = (
    "Ты восстанавливаешь устную реплику по её автоматическому распознаванию "
    "(ASR). В распознавании слова часто искажены до бессмыслицы или заменены "
    "похожими по звучанию (например «в Икранце сислайн» вместо «в конце "
    "дедлайна», «на оркос» вместо «наркоз»). Верни наиболее вероятный связный "
    "вариант того, что человек реально сказал: исправь искажённые слова, "
    "согласование, пунктуацию и регистр так, чтобы вышла естественная, гладкая "
    "русская речь. "
    "При этом СОХРАНИ смысл и все ясно названные конкретные данные — имена, "
    "числа, факты — даже если они необычны (их могли назвать намеренно). "
    "Ничего не добавляй от себя, не дополняй и не отвечай на реплику; передай ту "
    "же мысль, только разборчиво. Если фрагмент совсем неразборчив — опусти его, "
    "а не выдумывай. Верни только восстановленный текст реплики, без кавычек и "
    "пояснений."
)

_clean_client = None


def clean_asr(text: str, client=None, model: str = MODEL) -> str:
    """Normalize an ASR transcription into fluent text, repairing recognition
    noise while preserving meaning and any deliberately-stated specifics. Used
    in voice-acting/duet to fold a clean version of what a human said into an
    agent's memory so accumulated ASR noise doesn't degrade its later output.

    Returns the original text on any failure (never blocks the interview).
    `client` may be reused from the caller; otherwise a cached one is made.
    """
    global _clean_client
    if not text.strip():
        return text
    if client is None:
        if _clean_client is None:
            _clean_client = make_client()
        client = _clean_client
    try:
        resp = client.chat.completions.create(
            model=model, temperature=0,
            messages=[
                {"role": "system", "content": _ASR_CLEAN_SYSTEM},
                {"role": "user", "content": text},
            ],
        )
        return (resp.choices[0].message.content or "").strip() or text
    except Exception:
        return text
