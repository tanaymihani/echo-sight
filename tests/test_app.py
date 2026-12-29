"""The command line: voice mode, spoken commands, conflicting flags, plain-language errors, and quitting without a traceback."""

import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, NotFoundError, RateLimitError

import app
from echosight.chunking import Chunk
from echosight.llm import ConfigError
from echosight.rag import Answer
from echosight.retrieval import Hit
from echosight.voice import MicrophoneError

REQUEST = httpx.Request("POST", "https://api.example.com")


def status_error(kind, status):
    return kind("provider detail", response=httpx.Response(status, request=REQUEST), body=None)


class FakeSpeaker:
    def __init__(self, rate=190, enabled=True):
        self.said, self.stopped, self.rate = [], 0, rate
        FakeSpeaker.last = self

    def say(self, text):
        self.said.append(text)

    def wait(self):
        pass

    def stop(self):
        self.stopped += 1


class FakeAssistant:
    """Replays a script: a string is an answer, an exception is raised."""

    def __init__(self, script, provider="groq", calls_per_question=1):
        self.script, self.histories, self.calls_per_question = list(script), [], calls_per_question
        cfg = SimpleNamespace(provider=provider, model="some-model", base_url="https://api.example.com/v1")
        self.llm = SimpleNamespace(cfg=cfg, calls=0, free_prompt_cache=lambda: None)
        self.retriever, self.asked = SimpleNamespace(search=lambda query: []), []

    def ask(self, question, on_text=None, history=None):
        self.asked.append(question)
        self.histories.append(list(history or []))
        self.llm.calls += self.calls_per_question
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        on_text(step)
        return Answer(question, step, hits=[])


class AtOnce(threading.Thread):
    """A background thread that does its work before start() returns."""

    def start(self):
        self.run()


def replay(script):
    """A stand-in for input() or the microphone: each call returns the next line, or raises it if it is an exception."""
    lines = iter(script)

    def next_line(_prompt=""):
        line = next(lines)
        if isinstance(line, BaseException):
            raise line
        return line

    return next_line


def run_app(monkeypatch, assistant, typed=(), argv=(), heard=()):
    """Run the app with typed lines, or with --voice and what the speech recognition heard."""
    monkeypatch.setattr(app, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app, "Listener", lambda: SimpleNamespace(listen=replay(heard)))
    monkeypatch.setattr(app, "build_assistant", lambda args: assistant)
    monkeypatch.setattr("builtins.input", replay(typed))
    app.main(["--voice", *argv] if heard else list(argv))
    return FakeSpeaker.last


@pytest.mark.parametrize("argv", [["--agent", "--graph"], ["--stair", "--agent"], ["--stair", "--graph"]])
def test_modes_that_do_not_combine_are_rejected(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        app.parse_args(argv)
    assert stop.value.code == 2 and "usage:" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--agent"], ["--stair"]])
def test_only_the_scope_gate_loads_a_reranker(argv, monkeypatch):
    monkeypatch.setattr(app, "Retriever", lambda cfg: SimpleNamespace(cfg=cfg))
    cfg = app.build_assistant(app.parse_args(["--provider", "ollama", *argv])).retriever.cfg
    assert bool(cfg.reranker) == bool(cfg.toc_router) == ("--stair" in argv)


def test_a_failed_call_is_explained_and_the_app_carries_on(monkeypatch):
    assistant = FakeAssistant([status_error(RateLimitError, 429), "You can appeal."])
    speaker = run_app(monkeypatch, assistant, ["Can I appeal?", "Can I appeal?", ""])
    assert any("free limit" in s for s in speaker.said) and "You can appeal." in speaker.said
    assert speaker.said[-1] == "Goodbye."
    assert assistant.histories[1] == []                     # the failed question is not part of the conversation


def test_errors_name_the_fix_for_the_provider_in_use():
    local, hosted = FakeAssistant([], "ollama").llm, FakeAssistant([], "groq").llm
    offline = APIConnectionError(request=REQUEST)
    assert "Ollama is running" in app.explain_error(offline, local)
    assert "internet connection" in app.explain_error(offline, hosted)
    assert "ollama pull some-model" in app.explain_error(status_error(NotFoundError, 404), local)


def test_one_question_mode_exits_with_an_error_code_when_the_call_fails(monkeypatch, capsys):
    with pytest.raises(SystemExit) as stop:
        run_app(monkeypatch, FakeAssistant([APIConnectionError(request=REQUEST)]), argv=["-q", "Can I appeal?"])
    assert stop.value.code == 1 and "internet connection" in capsys.readouterr().err


def test_a_missing_api_key_is_a_sentence_not_a_traceback(monkeypatch, capsys):
    def no_key(_args):
        raise ConfigError("No API key for groq: add it to .env (see README)")

    monkeypatch.setattr(app, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app, "build_assistant", no_key)
    with pytest.raises(SystemExit) as stop:
        app.main([])
    assert stop.value.code == 1 and "No API key for groq" in capsys.readouterr().err


@pytest.mark.parametrize("ending", [EOFError(), KeyboardInterrupt()])
def test_ctrl_d_and_ctrl_c_at_the_prompt_quit(monkeypatch, ending):
    assert run_app(monkeypatch, FakeAssistant([]), [ending]).said[-1] == "Goodbye."


def test_ctrl_c_during_an_answer_stops_speech_and_returns_to_the_prompt(monkeypatch):
    speaker = run_app(monkeypatch, FakeAssistant([KeyboardInterrupt(), "You can appeal."]), ["one", "two", ""])
    assert speaker.stopped == 1 and "You can appeal." in speaker.said


def test_a_long_wait_is_announced_and_a_short_one_is_not(monkeypatch):
    class Slow(FakeAssistant):
        def ask(self, question, on_text=None, history=None):
            time.sleep(0.2 if question == "slow" else 0)
            return super().ask(question, on_text, history)

    monkeypatch.setattr(app, "WAIT_CUE_S", 0.05)
    said = run_app(monkeypatch, Slow(["You can appeal."]), ["slow", ""]).said
    assert said.index("One moment, I'm looking that up.") < said.index("You can appeal.")
    assert "One moment, I'm looking that up." not in run_app(monkeypatch, Slow(["You can appeal."]), ["quick", ""]).said


@pytest.mark.parametrize("questions, calls, reloads", [(2, 2, 0), (3, 2, 1), (6, 4, 3)])     # 2 calls: rewrite and answer; 4: graph mode
def test_long_offline_sessions_free_the_local_models_memory(monkeypatch, questions, calls, reloads):
    assistant, freed = FakeAssistant(["Yes."] * questions, "ollama", calls), []

    def free():
        freed.append(True)
        assistant.llm.calls = 0

    assistant.llm.free_prompt_cache = free
    monkeypatch.setattr(app.threading, "Thread", AtOnce)
    run_app(monkeypatch, assistant, ["A question?"] * questions + [""])
    assert len(freed) == reloads


@pytest.mark.parametrize("provider, times", [("ollama", 1), ("groq", 0)])
def test_the_local_model_reads_ahead_until_a_question_comes(monkeypatch, provider, times):
    assistant, seen = FakeAssistant(["Yes."], provider), []

    def read_ahead(question_came):
        assert not question_came()
        seen.append(question_came)
        raise APIConnectionError(request=REQUEST)          # a server that is down must not end the app

    assistant.read_ahead = read_ahead
    monkeypatch.setattr(app.threading, "Thread", AtOnce)
    speaker = run_app(monkeypatch, assistant, ["A question?", ""])
    assert "Yes." in speaker.said and len(seen) == times and all(question_came() for question_came in seen)


def hit(section, text, page=8):
    return Hit(Chunk(id=section, section=section, path=(section,), page=page, text=text), 0.9)


def test_read_me_that_section_reads_the_cited_passages_word_for_word(monkeypatch):
    guest, noise = hit("UNIVERSITY GUEST POLICY", "Failure to control guests (https://example.edu/a)."), hit("NOISE", "Loud sound.")
    assistant = FakeAssistant([])
    assistant.ask = lambda question, on_text=None, history=None: Answer(question, "Yes [1].", hits=[guest, noise], cited=[guest])
    speaker = run_app(monkeypatch, assistant, ["Am I responsible for my guest?", "Read me that section.", ""])
    assert "From University Guest Policy, page 8. Failure to control guests." in speaker.said
    assert not any("Loud sound" in s for s in speaker.said)          # found but not cited


def test_read_me_that_section_after_a_refusal_says_there_is_none(monkeypatch):
    assistant = FakeAssistant([])
    assistant.ask = lambda question, on_text=None, history=None: Answer(question, "I couldn't find that.", [hit("NOISE", "Loud sound.")],
                                                                        refused=True)
    speaker = run_app(monkeypatch, assistant, ["How is the food?", "read the source", ""])
    assert any("nothing to read" in s for s in speaker.said) and not any("Loud sound" in s for s in speaker.said)


def test_read_me_that_section_after_an_answer_without_citation_reads_the_best_passage_and_says_so(monkeypatch):
    vaping, noise = hit("SMOKING", "Vaping is prohibited."), hit("NOISE", "Loud sound.")
    assistant = FakeAssistant([])
    assistant.ask = lambda question, on_text=None, history=None: Answer(question, "No, you can't.", hits=[vaping, noise])
    speaker = run_app(monkeypatch, assistant, ["Can I vape inside?", "read the source", ""])
    assert any("did not name its section" in s for s in speaker.said)
    assert "From Smoking, page 8. Vaping is prohibited." in speaker.said and not any("Loud sound" in s for s in speaker.said)


@pytest.mark.parametrize("name, texts", {
    "source": ["Read me that section", "read the source, please.", "Can you read me the rule?", "could you please read that passage out loud"],
    "repeat": ["repeat", "Say that again.", "Can you repeat that?", "Sorry, what was that?", "Say it again, please."],
    "slower": ["Slower, please.", "Can you speak more slowly?"],
    "faster": ["Faster."],
    "help": ["Help.", "What can I say?"],
    "thanks": ["Thank you."],
    "quit": ["Goodbye.", "Good-bye", "stop", "That\u2019s all."],
    None: ["Read me the section on guests", "What does the rule say?", "read", "What can I do?", "What if I say it again in class?",
           "What was that rule about guests?", "Do I have to repeat the course?", "How do I exit the housing contract?"]}.items())
def test_plain_requests_are_commands_and_everything_else_is_a_question(name, texts):
    assert {text: app.command(text) for text in texts} == dict.fromkeys(texts, name)


def test_voice_mode_survives_silence_and_says_what_it_heard(monkeypatch):
    assistant = FakeAssistant(["You can appeal."])
    said = run_app(monkeypatch, assistant, heard=["", "", "Can I appeal?", "", "Goodbye."]).said
    assert assistant.asked == ["Can I appeal?"] and said[-1] == "Goodbye."
    assert said.index("You asked: Can I appeal?") < said.index("You can appeal.")
    assert sum("I didn't catch that" in s for s in said) == 2           # after the first silence, and again after the question
    assert sum("check that the microphone is on" in s for s in said) == 1       # twice in a row


def test_spoken_commands_are_not_sent_to_the_model(monkeypatch):
    assistant = FakeAssistant(["You can appeal."])
    speaker = run_app(monkeypatch, assistant, heard=["Repeat that.", "Can I appeal?", "Can you repeat that?", "Slower, please.", "Help.", "Thanks.", "Stop."])
    assert assistant.asked == ["Can I appeal?"] and speaker.rate == 152
    assert "There is no answer yet. Ask a question first." in speaker.said and app.HELP in speaker.said
    assert speaker.said.count("You can appeal.") == 3                    # the answer, repeated, and again more slowly


def test_without_a_microphone_the_app_goes_on_with_typed_questions(monkeypatch, capsys):
    assistant = FakeAssistant(["You can appeal."])
    said = run_app(monkeypatch, assistant, typed=["Can I appeal?", ""], heard=[MicrophoneError("Error querying device -1")]).said
    assert any("can't use a microphone" in s for s in said) and "You can appeal." in said
    assert not any("querying device" in s for s in said) and "querying device" in capsys.readouterr().err


def test_everything_the_app_says_is_also_printed(monkeypatch, capsys):
    said = run_app(monkeypatch, FakeAssistant(["You can appeal."]), ["Can I appeal?", "repeat", "help", ""]).said
    printed = capsys.readouterr().out
    assert [s for s in said if s not in printed] == []


def test_somebody_in_danger_hears_whom_to_call_before_the_answer(monkeypatch):
    questions = ["Can he be moved? He threatened to hurt me", "Will this hurt my chances?", ""]
    said = run_app(monkeypatch, FakeAssistant(["Yes, he can.", "It may."]), questions).said
    assert said.count(app.IN_DANGER) == 1 and said.index(app.IN_DANGER) < said.index("Yes, he can.")
    assert app.DANGER.search("My friend is dangerously drunk") and app.DANGER.search("she won\u2019t wake up")
    assert not app.DANGER.search("Is a candle dangerous?")


def test_a_slow_start_is_announced(monkeypatch):
    def slow(_args):
        time.sleep(0.2)
        return FakeAssistant([])

    monkeypatch.setattr(app, "LOADING_CUE_S", 0.05)
    monkeypatch.setattr(app, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app, "build_assistant", slow)
    monkeypatch.setattr("builtins.input", replay([""]))
    app.main([])
    assert "Still loading" in FakeSpeaker.last.said[0]
