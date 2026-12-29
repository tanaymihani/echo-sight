"""The command line: voice mode, spoken commands, waiting, conflicting flags, plain-language errors, and quitting only on purpose."""

import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, NotFoundError, RateLimitError

import app
from echosight.chunking import Chunk
from echosight.config import LLMConfig
from echosight.llm import ConfigError
from echosight.rag import Answer
from echosight.retrieval import Hit
from echosight.voice import MicrophoneError

REQUEST = httpx.Request("POST", "https://api.example.com")


def status_error(kind, status):
    return kind("provider detail", response=httpx.Response(status, request=REQUEST), body=None)


class FakeSpeaker:
    """Notes what is said. With `lasting`, the voice goes on until somebody stops it."""
    lasting = False

    def __init__(self, rate=190, enabled=True):
        self.said, self.stopped, self.busy, self.rate, self.enabled = [], 0, False, rate, enabled
        FakeSpeaker.last = self

    def say(self, text):
        self.said.append(text)
        self.busy = self.lasting

    def wait(self):
        pass

    def stop(self):
        self.stopped += self.busy
        self.busy = False


@pytest.fixture
def lasting_voice(monkeypatch):
    monkeypatch.setattr(FakeSpeaker, "lasting", True)


def hit(section, text, page=8):
    return Hit(Chunk(id=section, section=section, path=(section,), page=page, text=text), 0.9)


RULE = hit("APPEALS", "A student may appeal.")


class FakeAssistant:
    """Replays a script: a string is an answer that names its section, an exception is raised."""

    def __init__(self, script, provider="groq", calls_per_question=1, understood=()):
        self.script, self.histories, self.calls_per_question = list(script), [], calls_per_question
        self.understood = dict(understood)
        cfg = LLMConfig(provider, "some-model", "https://api.example.com/v1")
        self.llm = SimpleNamespace(cfg=cfg, calls=0, free_prompt_cache=lambda: None)
        self.retriever, self.asked = SimpleNamespace(search=lambda query: []), []

    def ask(self, question, on_text=None, history=None, on_question=None):
        self.asked.append(question)
        self.histories.append(list(history or []))
        self.llm.calls += self.calls_per_question
        on_question(self.understood.get(question, question))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, Answer):
            return step
        on_text(step)
        return Answer(question, step, hits=[RULE], cited=[RULE])


class AtOnce(threading.Thread):
    """The work for the local model is done before start() returns."""

    def __init__(self, target, **options):
        super().__init__(target=target, **options)
        if target.__name__ == "work":
            self.start = self.run


def replay(script):
    """A stand-in for input() or the microphone: each call returns the next line, or raises it if it is an exception. Then Ctrl-D."""
    lines = iter([*script, EOFError()])

    def next_line(_prompt=""):
        line = next(lines)
        if isinstance(line, BaseException):
            raise line
        return line

    return next_line


def run_app(monkeypatch, assistant, typed=(), argv=(), heard=()):
    """Run the app with typed lines, or with --voice, Enter, and what the speech recognition heard."""
    monkeypatch.setattr(app, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app, "Listener", lambda: SimpleNamespace(listen=replay(heard)))
    monkeypatch.setattr(app, "build_assistant", lambda args: assistant)
    monkeypatch.setattr("builtins.input", replay(typed or [""] * len(heard)))
    app.main(["--voice", *argv] if heard else list(argv))
    return FakeSpeaker.last


@pytest.mark.parametrize("argv", [["--agent", "--graph"], ["--stair", "--agent"], ["--stair", "--graph"]])
def test_modes_that_do_not_combine_are_rejected(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        app.parse_args(argv)
    assert stop.value.code == 2 and "usage:" in capsys.readouterr().err


@pytest.fixture
def no_search(monkeypatch):
    monkeypatch.setattr(app, "Retriever", lambda cfg: SimpleNamespace(cfg=cfg))
    monkeypatch.setenv("GROQ_API_KEY", "k")


@pytest.mark.parametrize("argv", [[], ["--agent"], ["--stair"]])
def test_only_the_scope_gate_loads_a_reranker(argv, no_search):
    cfg = app.build_assistant(app.parse_args(["--provider", "groq", *argv])).retriever.cfg
    assert bool(cfg.reranker) == bool(cfg.toc_router) == ("--stair" in argv)


def test_questions_that_stay_on_the_computer_are_not_sent_to_the_scope_gates_router(no_search):
    with pytest.raises(ConfigError, match="sends every question to Groq"):
        app.build_assistant(app.parse_args(["--provider", "ollama", "--stair"]))


@pytest.mark.parametrize("provider, address, seconds", [("groq", "", 20), ("ollama", "", 120), ("mine", "http://localhost:8080/v1", 120),
                                                       ("mine", "https://models.example.com/v1", 20)])
def test_a_stuck_answer_service_is_given_up_sooner_than_a_slow_local_model(no_search, monkeypatch, provider, address, seconds):
    for name, value in (("PROVIDER", provider), ("BASE_URL", address), ("MODEL", "some-model")):
        monkeypatch.setenv(f"ECHO_LLM_{name}", value)
    assert app.build_assistant(app.parse_args([])).llm.client.timeout == seconds


def test_a_failed_call_is_explained_and_the_app_carries_on(monkeypatch):
    assistant = FakeAssistant([status_error(RateLimitError, 429), "You can appeal."])
    speaker = run_app(monkeypatch, assistant, ["Can I appeal?", "Can I appeal?"])
    assert any("free limit" in s for s in speaker.said) and "You can appeal." in speaker.said
    assert speaker.said[-1] == "Goodbye."
    assert assistant.histories[1] == []                     # the failed question is not part of the conversation


def test_errors_name_the_fix_for_the_provider_in_use():
    local, hosted = FakeAssistant([], "ollama").llm, FakeAssistant([], "groq").llm
    own = SimpleNamespace(cfg=LLMConfig("mine", "some-model", "http://127.0.0.1:8080/v1"))
    offline = APIConnectionError(request=REQUEST)
    assert "Ollama is running" in app.explain_error(offline, local) and "its server is running" in app.explain_error(offline, own)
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


@pytest.mark.parametrize("step", ["loading", "first search"])
@pytest.mark.parametrize("problem, code, says", [(ConnectionError("no route"), 1, "check the internet connection"), (KeyboardInterrupt(), 130, "")])
def test_a_start_that_fails_or_is_stopped_ends_without_a_traceback(monkeypatch, capsys, problem, code, says, step):
    def fail(_):
        raise problem

    assistant = FakeAssistant([])
    assistant.retriever.search = fail
    monkeypatch.setattr(app, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app, "build_assistant", fail if step == "loading" else lambda args: assistant)
    with pytest.raises(SystemExit) as stop:
        app.main([])
    said = " ".join(FakeSpeaker.last.said)
    assert stop.value.code == code and says in said and "no route" not in said
    assert ("no route" in capsys.readouterr().err) == (code == 1)          # for whoever helps to repair it


def test_ctrl_c_quits_only_when_it_is_pressed_twice(monkeypatch):
    stop, once_more = KeyboardInterrupt(), "Press Control C once more to quit."
    assistant = FakeAssistant(["You can appeal."])
    said = run_app(monkeypatch, assistant, [stop, "Can I appeal?", stop, stop, "never asked"]).said
    assert assistant.asked == ["Can I appeal?"] and said.count(once_more) == 2 and said[-2:] == [once_more, "Goodbye."]


def test_ctrl_c_drops_an_answer_or_silences_the_voice(monkeypatch, lasting_voice):
    stop = KeyboardInterrupt()
    speaker = run_app(monkeypatch, FakeAssistant([stop, "You can appeal."]), ["one", stop, "two", stop])
    assert "Stopped." in speaker.said and "You can appeal." in speaker.said
    assert "Press Control C once more to quit." not in speaker.said          # there was a voice to silence each time


def test_enter_interrupts_the_voice_and_never_quits(monkeypatch, lasting_voice):
    speaker = run_app(monkeypatch, FakeAssistant(["You can appeal."]), ["", "", "Can I appeal?", "", "repeat"])
    welcome, *said = speaker.said
    assert said == ["Type a question, or type goodbye to quit.",         # the second Enter: there was nothing left to interrupt
                    "You can appeal.", "Source: Appeals, page 8.", "You can appeal. Source: Appeals, page 8.", "Goodbye."]
    assert speaker.stopped == 4                                          # the welcome, the hint, the answer, the repeated answer


def at_a_terminal(monkeypatch, early):
    """What was typed before each prompt."""
    monkeypatch.setattr(app.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(app, "typed_early", replay([*early, *[""] * 20]))


def test_a_question_typed_while_the_last_answer_was_on_its_way_comes_next(monkeypatch, capsys):
    at_a_terminal(monkeypatch, ["", "how long do i have?"])
    assistant = FakeAssistant(["You can appeal.", "Five days."])
    run_app(monkeypatch, assistant, ["Can I appeal?"])
    assert assistant.asked == ["Can I appeal?", "how long do i have?"] and "Question: how long do i have?" in capsys.readouterr().out


def test_ctrl_c_right_before_the_prompt_or_while_listening_is_no_crash_and_does_not_quit(monkeypatch):
    stop, assistant = KeyboardInterrupt(), FakeAssistant(["You can appeal."])
    at_a_terminal(monkeypatch, [stop])
    said = run_app(monkeypatch, assistant, heard=[stop, stop, "Can I appeal?"]).said
    assert assistant.asked == ["Can I appeal?"] and said.count("Press Control C once more to quit.") == 3


def test_a_long_wait_is_not_announced_while_the_app_is_still_speaking(monkeypatch, lasting_voice):
    class Slow(FakeAssistant):
        def ask(self, *args, **kwargs):
            time.sleep(0.1)
            return super().ask(*args, **kwargs)

    monkeypatch.setattr(app, "WAIT_CUE_S", 0.02)
    said = run_app(monkeypatch, Slow(["Yes, he can."]), ["he threatened me, can he be moved"]).said
    assert app.IN_DANGER in said and not any("One moment" in s for s in said)


def test_a_long_wait_is_announced_again_and_again_and_a_short_one_is_not(monkeypatch):
    class Slow(FakeAssistant):
        def ask(self, question, *args, **kwargs):
            time.sleep(0.3 if question == "slow" else 0)
            return super().ask(question, *args, **kwargs)

    monkeypatch.setattr(app, "WAIT_CUE_S", 0.05)
    monkeypatch.setattr(app, "CUE_AGAIN_S", 0.05)
    said = run_app(monkeypatch, Slow(["You can appeal."]), ["slow"]).said
    before = said[:said.index("You can appeal.")]
    assert before.count("One moment, I'm looking that up.") == 1 and before.count("Still waiting for the answer.") >= 2
    assert not any("One moment" in s for s in run_app(monkeypatch, Slow(["You can appeal."]), ["quick"]).said)


@pytest.mark.parametrize("questions, calls, reloads", [(2, 2, 0), (3, 2, 1), (6, 4, 3)])     # 2 calls: rewrite and answer; 4: graph mode
def test_long_offline_sessions_free_the_local_models_memory(monkeypatch, questions, calls, reloads):
    assistant, freed = FakeAssistant(["Yes."] * questions, "ollama", calls), []

    def free():
        freed.append(True)
        assistant.llm.calls = 0

    assistant.llm.free_prompt_cache = free
    monkeypatch.setattr(app.threading, "Thread", AtOnce)
    run_app(monkeypatch, assistant, ["A question?"] * questions)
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
    speaker = run_app(monkeypatch, assistant, ["A question?"])
    assert "Yes." in speaker.said and len(seen) == times and all(question_came() for question_came in seen)


def test_read_me_that_section_reads_the_cited_passages_word_for_word(monkeypatch):
    guest, noise = hit("UNIVERSITY GUEST POLICY", "Failure to control guests (https://example.edu/a)."), hit("NOISE", "Loud sound.")
    answer = Answer("", "Yes [1].", hits=[guest, noise], cited=[guest])
    speaker = run_app(monkeypatch, FakeAssistant([answer]), ["Am I responsible for my guest?", "Read me that section."])
    assert "From University Guest Policy, page 8. Failure to control guests." in speaker.said
    assert not any("Loud sound" in s for s in speaker.said)          # found but not cited


def test_read_me_that_section_after_a_refusal_says_there_is_none(monkeypatch):
    declined = Answer("", "I couldn't find that.", [hit("NOISE", "Loud sound.")], refused=True)
    speaker = run_app(monkeypatch, FakeAssistant([declined]), ["How is the food?", "read the source"])
    assert any("nothing to read" in s for s in speaker.said) and not any("Loud sound" in s for s in speaker.said)
    assert not any("names no section" in s for s in speaker.said)


def test_an_answer_without_a_section_says_so_and_the_best_passage_can_be_read(monkeypatch):
    vaping, noise = hit("SMOKING", "Vaping is prohibited."), hit("NOISE", "Loud sound.")
    speaker = run_app(monkeypatch, FakeAssistant([Answer("", "No, you can't.", hits=[vaping, noise])]), ["Can I vape inside?", "read the source"])
    assert any("names no section" in s for s in speaker.said) and any("did not name its section" in s for s in speaker.said)
    assert "From Smoking, page 8. Vaping is prohibited." in speaker.said and not any("Loud sound" in s for s in speaker.said)


@pytest.mark.parametrize("name, texts", {
    "source": ["Read me that section", "read the source, please.", "Can you read me the rule?", "could you please read that passage out loud",
               "Can I hear that section?", "Read me that part.", "What's the source?", "Read me those sections.", "Tell me more.", "What else?",
               "Okay, go on.", "That's it?"],
    "repeat": ["repeat", "Say that again.", "Can you repeat that?", "Sorry, what was that?", "Say it again, please.", "Say again?",
               "Repeat that answer.", "Tell me again.", "Let me hear that again."],
    "slower": ["Slower, please.", "Can you speak more slowly?", "Slower please, thank you."],
    "faster": ["Faster."],
    "help": ["Help.", "What can I say?"],
    "thanks": ["Thank you.", "Okay, thanks.", "Okay."],
    "stop": ["Stop.", "Never mind.", "Stop talking, please.", "No more."],
    "quit": ["Goodbye.", "Good-bye", "That\u2019s all.", "That's all, thanks.", "Thank you, goodbye.", "No, that's all for now.", "Okay thanks, bye."],
    None: ["Read me the section on guests", "What does the rule say?", "read", "What can I do?", "What if I say it again in class?",
           "What was that rule about guests?", "Do I have to repeat the course?", "How do I exit the housing contract?", "Can I quit?",
           "What is the source of the noise rule?", "What if they tell me to stop?", "Tell me more about appeals", "What else can happen to me?", "What now?"]}.items())
def test_plain_requests_are_commands_and_everything_else_is_a_question(name, texts):
    assert {text: app.command(text) for text in texts} == dict.fromkeys(texts, name)


def test_voice_mode_survives_silence_and_says_what_it_heard(monkeypatch):
    assistant = FakeAssistant(["You can appeal."])
    said = run_app(monkeypatch, assistant, heard=["", "", "Can I appeal?", "", "Goodbye.", "never heard"]).said
    assert assistant.asked == ["Can I appeal?"] and said[-1] == "Goodbye."
    assert said.index("I understood: Can I appeal?") < said.index("You can appeal.")
    assert sum("I didn't catch that" in s for s in said) == 2           # after the first silence, and again after the question
    assert sum("check that the microphone is on" in s for s in said) == 1       # twice in a row


def test_spoken_commands_are_not_sent_to_the_model(monkeypatch):
    assistant = FakeAssistant(["You can appeal."])
    speaker = run_app(monkeypatch, assistant, heard=["Repeat that.", "Can I appeal?", "Can you repeat that?", "Slower, please.", "Help.", "Thanks.", "Stop."])
    assert assistant.asked == ["Can I appeal?"] and speaker.rate == 152
    assert "There is no answer to go back to. Ask a question first." in speaker.said and app.HELP in speaker.said
    assert speaker.said.count("You can appeal. Source: Appeals, page 8.") == 2                    # repeated, and again more slowly


def test_a_question_can_be_typed_in_voice_mode(monkeypatch):
    assistant = FakeAssistant(["You can appeal."])
    said = run_app(monkeypatch, assistant, typed=["Can I appeal?", "goodbye"], heard=["not needed"]).said
    assert assistant.asked == ["Can I appeal?"] and not any("I understood" in s for s in said)


def test_the_question_that_a_follow_up_was_taken_for_is_said_before_the_answer(monkeypatch):
    assistant = FakeAssistant(["You can appeal.", "In five days."], understood={"how long do i have": "How long do I have to appeal?"})
    said = run_app(monkeypatch, assistant, ["Can I appeal?", "how long do i have"]).said
    assert [s for s in said if s.startswith("I understood")] == ["I understood: How long do I have to appeal?"]
    assert said.index("I understood: How long do I have to appeal?") < said.index("In five days.")


def test_a_declined_question_is_part_of_the_conversation_and_a_stopped_one_leaves_nothing_to_repeat(monkeypatch):
    declined = Answer("", "I couldn't find that.", [], refused=True)
    assistant = FakeAssistant(["You can appeal.", declined, KeyboardInterrupt(), "In five days."])
    said = run_app(monkeypatch, assistant, ["Can I appeal?", "How much is parking?", "and for visitors?", "repeat that", "how long do i have"]).said
    assert assistant.histories[-1] == [("Can I appeal?", "You can appeal."), ("How much is parking?", "I couldn't find that.")]
    assert "There is no answer to go back to. Ask a question first." in said


def test_without_a_microphone_the_app_goes_on_with_typed_questions(monkeypatch, capsys):
    assistant = FakeAssistant(["You can appeal."])
    said = run_app(monkeypatch, assistant, typed=["", "Can I appeal?"], heard=[MicrophoneError("Error querying device -1")]).said
    assert any("can't use a microphone" in s for s in said) and "You can appeal." in said
    assert not any("querying device" in s for s in said) and "querying device" in capsys.readouterr().err


def test_everything_the_app_says_is_also_printed(monkeypatch, capsys):
    said = run_app(monkeypatch, FakeAssistant(["You can appeal."]), ["Can I appeal?", "repeat", "help"]).said
    printed = capsys.readouterr().out
    assert [s for s in said if s not in printed and not s.startswith("Source: ")] == [] and "Sources: [1] Appeals, page 8" in printed


def test_somebody_in_danger_hears_whom_to_call_before_the_answer(monkeypatch):
    questions = ["Can he be moved? He threatened to hurt me", "Will this hurt my chances?"]
    said = run_app(monkeypatch, FakeAssistant(["Yes, he can.", "It may."]), questions).said
    assert said.count(app.IN_DANGER) == 1 and said.index(app.IN_DANGER) < said.index("Yes, he can.")


@pytest.mark.parametrize("answer, again", [("Yes, he can.", " Yes, he can. Source: Appeals, page 8."), (APIConnectionError(request=REQUEST), "")])
def test_whom_to_call_is_said_again_also_when_the_answer_failed(monkeypatch, answer, again):
    said = run_app(monkeypatch, FakeAssistant([answer]), ["he threatened me", "repeat that", "slower"]).said
    assert said.count(app.IN_DANGER + again) == (3 if not again else 2)         # without an answer the first time sounds the same


def test_a_repeated_answer_without_a_section_warns_again(monkeypatch):
    said = run_app(monkeypatch, FakeAssistant([Answer("", "No.", [RULE])]), ["Can I vape inside?", "repeat"]).said
    assert said[-2] == f"No. {app.NO_SECTION}"


@pytest.mark.parametrize("danger, texts", [(True, """
    someone has a gun in my dorm | there's a guy with a knife outside my room | there is an active shooter | he punched me last night
    my roommate slapped me | he grabbed me and won't let me leave | he shoved my roommate | he forced himself on me | someone drugged my drink
    my friend isn't breathing | he stopped breathing | i can't breathe | my friend wont wake up | she won\u2019t wake up | she took too many pills
    my friend is dangerously drunk | i want to die | i'm thinking about ending my life | i keep cutting myself | i don't want to live anymore
    he's got a gun | he said he'd shoot me | my friend is choking | she's not responding | he won't stop bleeding | she took a bottle of pills
    there's a fire in my dorm | he won't let me leave the room | i need an ambulance | call the police | it's an emergency"""), (False, """
    can i keep a pocket knife in my room | is a gun allowed on campus | can i carry a weapon with a permit | is a candle dangerous?
    my professor is pushing the deadline | can they kick me out of the dorm | can they kick us both out | they kicked him off the team
    can i skip the hearing | i didn't wake up in time for my hearing | my friend hit my car | i don't want to live with him anymore
    osccr isn't responding to my email | he's not moving out | can they call the police on me | when is the next fire drill | can i end it early
    is a student moving in here allowed to bring guests""")])
def test_plain_emergencies_are_noticed_and_plain_questions_are_not(danger, texts):
    texts = [text.strip() for line in texts.strip().split("\n") for text in line.split("|")]
    assert [text for text in texts if bool(app.DANGER.search(text)) != danger] == []


def test_a_slow_start_is_announced(monkeypatch):
    def slow(_args):
        time.sleep(0.2)
        return FakeAssistant([])

    monkeypatch.setattr(app, "LOADING_CUE_S", 0.05)
    monkeypatch.setattr(app, "Speaker", FakeSpeaker)
    monkeypatch.setattr(app, "build_assistant", slow)
    monkeypatch.setattr("builtins.input", replay([]))
    app.main([])
    assert "Still loading" in FakeSpeaker.last.said[0]
