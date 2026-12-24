import httpx
import pytest
from openai import BadRequestError

from echosight.config import LLMConfig
from echosight.llm import LLM


def bad_request(message):
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.example.com"))
    return BadRequestError(message, response=response, body=None)


class FakeCompletions:
    def __init__(self, reject):
        self.reject, self.requests = list(reject), []

    def create(self, **request):
        self.requests.append(request)
        if self.reject:
            raise bad_request(self.reject.pop(0))
        return []


def llm_with(completions, model="openai/gpt-oss-120b"):
    llm = LLM(LLMConfig(provider="groq", model=model, base_url="https://api.example.com", api_key="k"))
    llm.client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})})()
    return llm


def test_reasoning_settings_per_model():
    assert llm_with(FakeCompletions([]))._reasoning_params() == {"reasoning_effort": "low",
                                                                  "include_reasoning": False}
    assert llm_with(FakeCompletions([]), "qwen/qwen3.8-27b")._reasoning_params() == {"reasoning_effort": "none"}


def test_rejected_optional_parameter_is_dropped_and_remembered():
    completions = FakeCompletions(["property 'include_reasoning' is unsupported"])
    llm = llm_with(completions)
    llm.chat([{"role": "user", "content": "hi"}])
    assert completions.requests[0]["extra_body"] == {"reasoning_effort": "low", "include_reasoning": False}
    assert completions.requests[1]["extra_body"] == {"reasoning_effort": "low"}
    llm.chat([{"role": "user", "content": "again"}])
    assert completions.requests[2]["extra_body"] == {"reasoning_effort": "low"}


def test_other_bad_requests_still_raise():
    llm = llm_with(FakeCompletions(["messages: field required"]))
    with pytest.raises(BadRequestError):
        llm.chat([])


def rate_limited(message):
    from openai import RateLimitError
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.example.com"))
    return RateLimitError(message, response=response, body=None)


def test_rate_limit_wait_is_read_from_the_provider_message():
    from echosight.llm import retry_delay
    assert retry_delay(rate_limited("Please try again in 14m24s.")) == 14 * 60 + 24 + 2
    assert retry_delay(rate_limited("Please try again in 1h2m3s.")) == 3600 + 120 + 3 + 2


def test_evaluation_runs_wait_out_rate_limits_instead_of_failing(monkeypatch):
    import echosight.llm as llm_module

    class Flaky:
        def __init__(self):
            self.attempts = 0

        def create(self, **request):
            self.attempts += 1
            if self.attempts == 1:
                raise rate_limited("Please try again in 3s.")
            return []

    slept = []
    monkeypatch.setattr(llm_module.time, "sleep", slept.append)
    flaky = Flaky()
    llm = llm_with(flaky)
    monkeypatch.delenv("ECHO_RATE_LIMIT_WAIT", raising=False)
    with pytest.raises(Exception):
        llm.chat([{"role": "user", "content": "hi"}])         # the interactive app fails fast
    monkeypatch.setenv("ECHO_RATE_LIMIT_WAIT", "1")
    flaky.attempts = 0
    llm.chat([{"role": "user", "content": "hi"}])             # an evaluation run waits and retries
    assert slept == [5.0 + 2.0] and flaky.attempts == 2


def test_only_local_models_are_reloaded_to_free_memory(monkeypatch):
    import io
    import json

    import echosight.llm as llm_module
    sent = []

    def fake_urlopen(request, timeout):
        sent.append((request.full_url, json.loads(request.data)))
        return io.BytesIO(b"{}")

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    llm_with(FakeCompletions([])).free_prompt_cache()                      # Groq: nothing to do
    assert sent == []
    LLM(LLMConfig(provider="ollama", model="qwen3.5:4b", base_url="http://localhost:11434/v1")).free_prompt_cache()
    assert sent == [("http://localhost:11434/api/generate", {"model": "qwen3.5:4b", "keep_alive": 0}),
                    ("http://localhost:11434/api/generate", {"model": "qwen3.5:4b"})]
