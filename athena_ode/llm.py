"""Provider-agnostic LLM calls that return plain text, parsed JSON or a code block.

All agents go through `call_text` / `call_json` / `call_code`. Calls are stateless: every
piece of context an agent needs is passed explicitly in the prompt.
Every call is logged on the "athena_ode.llm" logger (prompts and responses at
DEBUG level), so a run transcript is just a file handler on that logger.
"""
import base64
import json
import logging
import re
import time
from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from .config import ModelConfig

logger = logging.getLogger("athena_ode.llm")

REQUEST_TIMEOUT = 180   # seconds per API request
API_RETRIES = 2         # client-side retries for transient API errors (rate limits, 5xx)


class LLMError(RuntimeError):
    """The model could not produce a usable answer after all retries."""


# Model construction

@lru_cache(maxsize=None)
def make_chat_model(cfg: ModelConfig) -> BaseChatModel:
    """Return a LangChain chat model for `cfg` (cached, one client per ModelConfig)."""
    if cfg.provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=cfg.model, temperature=cfg.temperature,
                        max_retries=API_RETRIES, request_timeout=REQUEST_TIMEOUT)
    if cfg.provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=cfg.model, temperature=cfg.temperature,
                                      max_retries=API_RETRIES, timeout=REQUEST_TIMEOUT)
    if cfg.provider == "nvidia":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        # ChatNVIDIA has no client-side retry option; an unknown max_retries would
        # be forwarded to the API, which rejects it with HTTP 400.
        return ChatNVIDIA(model=cfg.model, temperature=cfg.temperature,
                          timeout=REQUEST_TIMEOUT)
    
    # ModelConfig already validates the provider; this guards against a provider
    # being added to PROVIDER_ENV_KEYS without a branch here.
    raise ValueError(f"No chat model implemented for provider {cfg.provider!r}.")


# Response parsing

_FENCE_RE = re.compile(r"```[ \t]*([\w+-]*)[ \t]*\n(.*?)```", re.DOTALL)
# A backslash not starting a valid JSON escape (e.g. LaTeX "\in", "\frac").
_BAD_ESCAPE_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')
# LaTeX like "\frac" or "\beta" is *valid* JSON (form feed / backspace + text).
# Those control characters never occur intentionally, so map them back.
_LATEX_CONTROL_CHARS = str.maketrans({"\f": "\\f", "\b": "\\b"})


def _restore_latex(obj):
    if isinstance(obj, str):
        return obj.translate(_LATEX_CONTROL_CHARS)
    if isinstance(obj, list):
        return [_restore_latex(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _restore_latex(v) for k, v in obj.items()}
    return obj


#returns first valid json object from answer string as python dict
def extract_json(text: str) -> dict:
    """Parse the first JSON object in `text`.

    Handles ```json fences, prose around the object, and backslashes from
    LaTeX (invalid escapes like "\\in", and "\\frac"/"\\beta", which JSON would
    read as form feed/backspace). Raises ValueError if no object can be parsed.
    """
    candidates = [body for lang, body in _FENCE_RE.findall(text) if lang in ("", "json")]
    candidates.append(text)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        for source in (candidate, _BAD_ESCAPE_RE.sub(r"\\\\", candidate)):
            start = source.find("{")
            while start != -1:
                try:
                    obj, _ = decoder.raw_decode(source, start)
                    if isinstance(obj, dict):
                        return _restore_latex(obj)
                except json.JSONDecodeError:
                    pass
                start = source.find("{", start + 1)
    raise ValueError("No valid JSON object found in the response.")


def extract_code(text: str, language: str = "python") -> str:
    """Return the longest fenced code block in `text` (preferring `language`).

    Raises ValueError if the response contains no fenced code block.
    """
    blocks = _FENCE_RE.findall(text)
    preferred = [body for lang, body in blocks if lang.lower() in (language, "py")]
    pool = preferred or [body for _, body in blocks]
    if not pool:
        raise ValueError(f"No fenced ```{language} code block found in the response.")
    return max(pool, key=len).strip() + "\n"


# Calls


def _invoke(cfg: ModelConfig, messages: list[BaseMessage], role: str, attempt: int) -> str:
    print("creating chat model...")
    model = make_chat_model(cfg)
    print("chat model created!")
    logger.debug("[%s] attempt %d prompt:\n%s", role, attempt, _text_of(messages[-1]))
    start = time.perf_counter()
    try:
        response = model.invoke(messages)
    except Exception as e:
        raise LLMError(f"[{role}] {cfg.provider}:{cfg.model} request failed: {e}") from e
    elapsed = time.perf_counter() - start

    text = response.text
    usage = getattr(response, "usage_metadata", None) or {}
    print("printing logger info now...\n")
    logger.info("[%s] %s:%s attempt %d  %.1fs  tokens in/out %s/%s",
                role, cfg.provider, cfg.model, attempt, elapsed,
                usage.get("input_tokens", "?"), usage.get("output_tokens", "?"))
    logger.debug("[%s] attempt %d response:\n%s", role, attempt, text)
    return text


def _text_of(message: BaseMessage) -> str:
    """The text of a message, with images replaced by a placeholder (for logging)."""
    if isinstance(message.content, str):
        return message.content
    parts = [b["text"] if b.get("type") == "text" else "[image]" for b in message.content]
    return "\n".join(parts)


def _user_message(user: str, images: list[bytes]) -> HumanMessage:
    """The user prompt, followed by PNG images if there are any (multimodal models only)."""
    if not images:
        return HumanMessage(user)
    blocks = [{"type": "text", "text": user}]
    for png in images:
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    return HumanMessage(content=blocks)


def _call_with_retries(cfg, system, user, parse, retries, role, images=()):
    """Invoke the model, parse its answer, and on a parse failure send the
    error back as a follow-up message and try again."""
    messages: list[BaseMessage] = [SystemMessage(system), _user_message(user, list(images))]
    for attempt in range(1, retries + 2):
        text = _invoke(cfg, messages, role, attempt)
        try:
            return parse(text)
        except ValueError as e:
            logger.warning("[%s] attempt %d unusable response: %s", role, attempt, e)
            messages += [AIMessage(text), HumanMessage(
                f"Your previous response could not be used: {e}\n"
                "Answer again, following the required output format exactly.")]
    raise LLMError(f"[{role}] no usable response after {retries + 1} attempts.")


def call_parsed(cfg: ModelConfig, system: str, user: str, parse, *, images=(),
                retries: int = 2, role: str = "llm"):
    """Ask the model and return parse(answer). `parse` raises ValueError for an
    unusable answer, which is sent back to the model for another try. `images`
    are PNG bytes appended to the prompt (needs a multimodal model)."""
    return _call_with_retries(cfg, system, user, parse, retries, role, images)


def call_text(cfg: ModelConfig, system: str, user: str, *, retries: int = 2,
              role: str = "llm") -> str:
    """Ask the model for a free-text answer (e.g. a plan) and return it stripped.
    An empty answer counts as unusable and is re-prompted like a parse failure."""
    def parse(text: str) -> str:
        if not text.strip():
            raise ValueError("The response was empty.")
        return text.strip() + "\n"

    return _call_with_retries(cfg, system, user, parse, retries, role)


def call_json(cfg: ModelConfig, system: str, user: str, *,
              required_keys: tuple[str, ...] = (), retries: int = 2,
              role: str = "llm") -> dict:
    """Ask the model for a JSON object and return it parsed.

    The response must contain a JSON object with every key in `required_keys`;
    otherwise the model is re-prompted with the error up to `retries` times.
    Raises LLMError when it still fails.
    """
    def parse(text: str) -> dict:
        obj = extract_json(text)
        missing = [k for k in required_keys if k not in obj]
        if missing:
            raise ValueError(f"JSON object is missing required key(s): {missing}")
        return obj

    return _call_with_retries(cfg, system, user, parse, retries, role)


def call_code(cfg: ModelConfig, system: str, user: str, *,
              language: str = "python", retries: int = 2,
              role: str = "coder") -> str:
    """Ask the model for code and return the contents of its fenced code block.

    Code is requested as a plain ```python block rather than inside JSON:
    escaping a whole script into a JSON string is a common source of
    malformed output.
    """
    return _call_with_retries(cfg, system, user,
                              lambda text: extract_code(text, language), retries, role)

