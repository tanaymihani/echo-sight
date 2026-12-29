import httpx
import pytest
from openai import APIError, BadRequestError

from echosight.config import PROVIDERS, LLMConfig, ollama_url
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


@pytest.mark.parametrize("host, url", [
    ("", "http://localhost:11434/v1"), ("0.0.0.0", "http://0.0.0.0:11434/v1"), ("127.0.0.1:9000", "http://127.0.0.1:9000/v1"),
    ("http://localhost:11434", "http://localhost:11434/v1"), ("https://box.example/", "https://box.example/v1")])
def test_ollamas_own_setting_works_without_http_or_a_port(monkeypatch, host, url):
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert ollama_url() == url


def test_settings_for_the_usual_provider_are_not_used_for_another(monkeypatch):
    for name, value in (("PROVIDER", "groq"), ("MODEL", "their-model"), ("BASE_URL", "https://their.example"), ("API_KEY", "their-key")):
        monkeypatch.setenv(f"ECHO_LLM_{name}", value)
    assert LLMConfig.from_env() == LLMConfig.from_env("groq") == LLMConfig("groq", "their-model", "https://their.example", "their-key")
    offline = LLMConfig.from_env("ollama")
    assert (offline.model, offline.base_url, offline.api_key) == (PROVIDERS["ollama"]["model"], PROVIDERS["ollama"]["base_url"], None)
    assert LLMConfig.from_env("ollama", "my-model").model == "my-model"


def test_the_app_gives_up_sooner_than_an_evaluation():
    config = LLMConfig(provider="groq", model="m", base_url="https://api.example.com", api_key="k")
    assert LLM(config, retries=2).client.max_retries == 2 < LLM(config).client.max_retries


def test_rejected_optional_parameter_is_dropped_and_remembered():
    completions = FakeCompletions(["property 'include_reasoning' is unsupported"])
    llm = llm_with(completions)
    llm.chat([{"role": "user", "content": "hi"}])
    assert completions.requests[0]["extra_body"] == {"reasoning_effort": "low", "include_reasoning": False}
    assert completions.requests[1]["extra_body"] == {"reasoning_effort": "low"}
    llm.chat([{"role": "user", "content": "again"}])
    assert completions.requests[2]["extra_body"] == {"reasoning_effort": "low"}


def test_json_mode_is_dropped_when_the_local_engine_has_none():
    from openai import InternalServerError

    class NoJsonMode(FakeCompletions):
        def create(self, **request):
            self.requests.append(request)
            if "response_format" in request:
                response = httpx.Response(501, request=httpx.Request("POST", "http://localhost:11434"))
                raise InternalServerError("Error code: 501 - structured output is unavailable", response=response, body=None)
            return []

    completions = NoJsonMode([])
    llm = llm_with(completions, "qwen3.5:4b")
    llm.chat([{"role": "user", "content": "plan"}], json_mode=True)
    llm.chat([{"role": "user", "content": "plan again"}], json_mode=True)
    assert ["response_format" in r for r in completions.requests] == [True, False, False]     # remembered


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
    assert retry_delay(rate_limited("Please try again in 7.66s.")) == pytest.approx(7.66 + 2)
    assert retry_delay(rate_limited("Please try again in 450ms.")) == 5 + 2          # not 450 minutes
    assert retry_delay(rate_limited("Please try again in 1m450ms.")) == pytest.approx(60.45 + 2)
    assert retry_delay(rate_limited("Rate limit reached.")) == 5 + 2


def test_a_reply_rejected_as_invalid_json_comes_back_empty():
    class CutOff:
        def __init__(self, code):
            self.code = code

        def create(self, **request):
            yield type("Event", (), {"usage": None, "choices": [type("Choice", (), {
                "delta": type("Delta", (), {"content": '{"supported": tr'})()})()]})()
            raise APIError("Failed to generate JSON.", httpx.Request("POST", "https://api.example.com"),
                           body={"code": self.code})

    messages = [{"role": "user", "content": "hi"}]
    assert llm_with(CutOff("json_validate_failed")).chat(messages, json_mode=True).text == ""
    with pytest.raises(APIError):
        llm_with(CutOff("server_error")).chat(messages, json_mode=True)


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


def test_long_waits_are_checked_often(monkeypatch):
    import echosight.llm as llm_module

    class RefillsAfterThreeTries:
        attempts = 0

        def create(self, **request):
            self.attempts += 1
            if self.attempts <= 3:
                raise rate_limited("Please try again in 14m24s.")      # Groq says this however little time is left
            return []

    slept = []
    monkeypatch.setattr(llm_module.time, "sleep", slept.append)
    monkeypatch.setenv("ECHO_RATE_LIMIT_WAIT", "1")
    llm = llm_with(RefillsAfterThreeTries())
    llm.chat([{"role": "user", "content": "hi"}])
    poll = llm_module.RATE_LIMIT_POLL
    assert poll <= 60 and slept == [poll] * 3 and llm.waited_s == 3 * poll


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


@pytest.mark.parametrize("broken", [httpx.RemoteProtocolError("peer closed connection"), httpx.ReadTimeout("timed out")])
def test_a_connection_that_breaks_during_a_reply_is_reported_like_any_other(broken):
    from openai import APIConnectionError

    class Dropped(FakeCompletions):
        def create(self, **request):
            raise_later = broken
            def events():
                yield type("Event", (), {"usage": None, "choices": []})()
                raise raise_later
            return events()

    with pytest.raises(APIConnectionError):                 # the app explains this one instead of ending with a traceback
        llm_with(Dropped([])).chat([{"role": "user", "content": "hi"}])


def test_side_jobs_go_to_the_providers_small_model_which_gives_up_quickly():
    groq = LLM(LLMConfig(provider="groq", model="openai/gpt-oss-120b", base_url=PROVIDERS["groq"]["base_url"], api_key="k"))
    small = groq.small()
    assert small.cfg.model == "openai/gpt-oss-20b" and small.client.max_retries == 0
    offline = LLM(LLMConfig(provider="ollama", model="qwen3.5:4b", base_url="http://localhost:11434/v1"))
    assert offline.small() is offline          # one model in memory, and its calls count towards the same reload
    elsewhere = llm_with(FakeCompletions([]))   # another server may not have the small model
    assert elsewhere.small() is elsewhere
