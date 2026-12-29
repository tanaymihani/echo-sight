"""Streaming chat client for any OpenAI-compatible endpoint (Groq, Ollama, Gemini, ...)."""

import json
import os
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace

import httpx
from openai import APIConnectionError, APIError, BadRequestError, InternalServerError, OpenAI, RateLimitError

from echosight.config import PROVIDERS, LLMConfig


MAX_RATE_LIMIT_WAIT = 30 * 3600     # give up after 30 hours of waiting on one call
RATE_LIMIT_POLL = 15                # try again at least this often: Groq always names the full refill time
                                    # (14m24s), even when most of it has passed, and rejected tries are free
LOCAL_REFRESH_EVERY = 6             # model calls between reloads of a local model (see free_prompt_cache)
_WAIT_HINT = re.compile(r"try again in ((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)")
_UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}


def retry_delay(error) -> float:
    """Seconds to wait, from the provider's "try again in 14m24s" message or its retry-after header."""
    hint = _WAIT_HINT.search(str(error))
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", hint.group(1)) if hint else []
    seconds = sum(float(amount) * _UNIT_SECONDS[unit] for amount, unit in parts)
    header = getattr(getattr(error, "response", None), "headers", {}) or {}
    try:
        seconds = max(seconds, float(header.get("retry-after", 0)))
    except (TypeError, ValueError):
        pass
    return min(max(seconds, 5.0), 2 * 3600) + 2.0


class ConfigError(ValueError):
    """The LLM settings are incomplete, with a message that tells the user what to add."""


@dataclass
class Completion:
    text: str
    ttft_s: float | None          # time to first content token
    total_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLM:
    def __init__(self, cfg: LLMConfig | None = None, retries: int = 6, timeout: float = 120):
        """`timeout`: seconds without a sign of life from a model before the call counts as failed and is tried again."""
        self.cfg = cfg or LLMConfig.from_env()
        if not self.cfg.base_url or not self.cfg.model:
            raise ConfigError(f"Unknown LLM provider {self.cfg.provider!r}: set ECHO_LLM_BASE_URL and ECHO_LLM_MODEL")
        if self.cfg.provider in ("groq", "gemini") and not self.cfg.api_key:
            raise ConfigError(f"No API key for {self.cfg.provider}: add it to .env (see README)")
        self.client = OpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key or "unused", timeout=timeout,
                             max_retries=1 if self.cfg.local else retries)                    # no network to wait for
        self._unsupported: set[str] = set()     # optional parameters this endpoint rejected
        self.waited_s = 0.0                      # time spent waiting out rate limits (kept out of latency)
        self.calls = 0                           # model calls since the last free_prompt_cache

    @property
    def name(self) -> str:
        return f"{self.cfg.provider}/{self.cfg.model}"

    def small(self) -> "LLM":
        """The provider's faster model for a short side job, or this one where there is none.

        It gives up quickly, because the answer can do without the side job."""
        preset = PROVIDERS.get(self.cfg.provider, {})
        model = preset.get("small_model")
        if not model or model == self.cfg.model or self.cfg.base_url != preset["base_url"]:
            return self
        other = LLM(replace(self.cfg, model=model))
        other.client = other.client.with_options(max_retries=0, timeout=10)
        return other

    def _reasoning_params(self) -> dict:
        """Keep thinking models fast: low effort for gpt-oss, thinking off for local models."""
        model = self.cfg.model.lower()
        if "gpt-oss" in model:
            params = {"reasoning_effort": "low"}
            if self.cfg.provider == "groq":
                params["include_reasoning"] = False
            return params
        if self.cfg.provider == "ollama" or "qwen3" in model:
            return {"reasoning_effort": "none"}
        return {}

    def free_prompt_cache(self) -> None:
        """Reload a local Ollama model to free the prompts it has kept. Does nothing for hosted models.

        Ollama 0.40 on Apple silicon keeps every prompt it has seen in memory, about 0.15 GB per call here,
        so a 4 GB model outgrows an 8 GB laptop after about 25 calls. There is no setting for it."""
        self.calls = 0
        if self.cfg.provider != "ollama":
            return
        url = self.cfg.base_url.removesuffix("/v1") + "/api/generate"
        for options in ({"keep_alive": 0}, {}):         # unload, then load again
            body = json.dumps({"model": self.cfg.model, **options}).encode()
            request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=300) as reply:
                    reply.read()
            except OSError:                             # a server that is down is reported by the next question
                return

    def _create(self, **request):
        """Send the request, dropping optional parameters that the endpoint rejects by name.

        With ECHO_RATE_LIMIT_WAIT=1 (evaluation runs), a rate-limit error waits until the provider accepts
        the request, so a question that needs several calls is never half-spent."""
        waited = 0.0
        self.calls += 1
        while True:
            extra = {k: v for k, v in self._reasoning_params().items() if k not in self._unsupported}
            if "response_format" in self._unsupported:
                request.pop("response_format", None)
            try:
                return self.client.chat.completions.create(extra_body=extra, **request)
            except RateLimitError as error:
                delay = min(retry_delay(error), RATE_LIMIT_POLL)
                if not os.getenv("ECHO_RATE_LIMIT_WAIT") or waited + delay > MAX_RATE_LIMIT_WAIT:
                    raise
                time.sleep(delay)
                waited += delay
                self.waited_s += delay
            except (BadRequestError, InternalServerError) as error:
                rejected = {k for k in [*extra, "response_format"] if k in str(error)}
                if "structured output" in str(error):    # Ollama's MLX engine: "structured output is unavailable"
                    rejected.add("response_format")
                rejected -= self._unsupported
                if not rejected:
                    raise
                self._unsupported |= rejected

    def complete(self, messages: list[dict], tools: list[dict] | None = None, tool_choice: str | None = None,
                 max_tokens: int | None = None, temperature: float | None = None):
        """One non-streaming call that may return tool calls. Returns (message, total tokens)."""
        kwargs = {"tools": tools, "tool_choice": tool_choice or "auto"} if tools else {}
        reply = self._create(model=self.cfg.model, messages=messages,
                             temperature=self.cfg.temperature if temperature is None else temperature,
                             max_tokens=max_tokens or self.cfg.max_tokens, **kwargs)
        usage = reply.usage
        self.last_usage = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        return reply.choices[0].message, (usage.prompt_tokens + usage.completion_tokens) if usage else 0

    def chat(self, messages: list[dict], on_text: Callable[[str], None] | None = None,
             max_tokens: int | None = None, temperature: float | None = None,
             json_mode: bool = False) -> Completion:
        """One streamed reply. In JSON mode, a reply the provider rejects as invalid JSON (for example cut off
        at max_tokens) comes back as an empty text, so callers handle it like any other unusable reply."""
        start = time.perf_counter()
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        request = dict(model=self.cfg.model, messages=messages,
                       temperature=self.cfg.temperature if temperature is None else temperature,
                       max_tokens=max_tokens or self.cfg.max_tokens,
                       stream=True, stream_options={"include_usage": True}, **kwargs)
        parts, ttft, usage = [], None, None
        try:
            for event in self._create(**request):
                if event.usage:
                    usage = event.usage
                if not event.choices:
                    continue
                delta = event.choices[0].delta.content
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    parts.append(delta)
                    if on_text:
                        on_text(delta)
        except APIError as error:
            if getattr(error, "code", None) != "json_validate_failed":
                raise
            parts = []
        except httpx.TransportError as error:       # the connection broke after the reply had started
            raise APIConnectionError(request=httpx.Request("POST", self.cfg.base_url)) from error
        return Completion(
            text="".join(parts).strip(),
            ttft_s=ttft,
            total_s=time.perf_counter() - start,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
