import contextlib
import os
import select
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from echosight import voice
from echosight.voice import Listener, MicrophoneError, SentenceStream, Speaker, spoken_passage, typed_early


def stream(deltas):
    out = []
    s = SentenceStream(out.append)
    for delta in deltas:
        s.feed(delta)
    s.flush()
    return out


def test_sentences_are_emitted_as_tokens_arrive():
    out = []
    s = SentenceStream(out.append)
    for delta in ["Yes, you ", "can appeal [1]."]:
        s.feed(delta)
    assert out == []                                # the period could still be inside a number
    s.feed(" ")
    assert out == ["Yes, you can appeal."]          # without waiting for the next word
    s.feed("You have five")
    s.feed(" business days [2].")
    s.flush()
    assert out == ["Yes, you can appeal.", "You have five business days."]


def test_citation_after_the_period_is_dropped():
    assert stream(["Appeals are written. ", "[", "3", "] They are reviewed."]) == [
        "Appeals are written.", "They are reviewed."]


def test_abbreviations_do_not_split_sentences():
    assert stream(["Use alternate means (e.g., mediation) if all agree."]) == [
        "Use alternate means (e.g., mediation) if all agree."]


def test_only_the_site_of_a_web_address_is_read_out():
    assert stream(["Report it at https://osccr.sites.northeastern.edu/", "report-an-incident/. ", "Then wait [1]."]) == [
        "Report it at osccr.sites.northeastern.edu.", "Then wait."]
    assert stream(["Ask the office (https://ouec.northeastern.edu/) or see www.northeastern.edu/a/b.html, page 2."]) == [
        "Ask the office (ouec.northeastern.edu) or see northeastern.edu, page 2."]
    assert stream(["Write to osccr@northeastern.edu and/or call."]) == ["Write to osccr@northeastern.edu and/or call."]


def test_stop_ends_the_voice_and_drops_the_queue_also_while_a_voice_is_starting(monkeypatch):
    starting, go_on, ended = threading.Event(), threading.Event(), []

    class Voice:
        def __init__(self, command, **_):
            self.text, self.done = command[-1], threading.Event()
            starting.set()
            go_on.wait(5)

        def wait(self):
            self.done.wait(5)

        def terminate(self):
            ended.append(self.text)
            self.done.set()

    monkeypatch.setattr("echosight.voice.shutil.which", lambda _name: "/usr/bin/say")
    monkeypatch.setattr("echosight.voice.subprocess.Popen", Voice)
    speaker = Speaker()
    speaker.say("One.")
    speaker.say("Two.")
    starting.wait(5)
    threading.Timer(0.05, go_on.set).start()
    speaker.stop()                        # comes while the first voice is being started
    speaker.wait()
    assert ended == ["One."] and not speaker.busy
    speaker.say("Three.")                 # what comes after a stop is spoken
    while speaker._process.text != "Three.":
        time.sleep(0.01)
    speaker.stop()
    speaker.wait()
    assert ended[-1] == "Three."


@pytest.mark.parametrize("program, parts", [("/usr/bin/say", ["One. Two!"]), (None, ["One.", "Two!"])])
def test_only_a_voice_that_can_be_stopped_gets_several_sentences_at_once(monkeypatch, program, parts):
    monkeypatch.setattr("echosight.voice.shutil.which", lambda _name: program)
    monkeypatch.setattr(Speaker, "_run", lambda self: None)            # nobody takes them out of the queue
    speaker = Speaker()
    assert not speaker.busy
    speaker.say("One. Two!")
    assert [part for _, part in speaker.queue.queue] == parts and speaker.busy


def test_a_text_that_starts_with_a_dash_is_not_an_option(monkeypatch):
    started = []
    monkeypatch.setattr("echosight.voice.shutil.which", lambda _name: "/usr/bin/say")
    monkeypatch.setattr("echosight.voice.subprocess.Popen", lambda command, **_: started.append(command) or SimpleNamespace(wait=lambda: 0))
    Speaker(enabled=False)._speak("- Pay a fine.", stops=0)
    assert started == [["/usr/bin/say", "-r", "190", "--", "- Pay a fine."]]


def test_a_passage_is_read_without_links_and_with_pauses_between_list_items():
    text = "First violation:\n• Disciplinary probation\n• Fine of $100\nSee the policy (https://example.edu/policy7/) for\nmore."
    assert spoken_passage(text) == "First violation: Disciplinary probation. Fine of $100. See the policy for more."


def test_a_computer_without_a_voice_goes_on_in_writing(monkeypatch, capsys):
    def no_voice():
        raise RuntimeError("eSpeak is not installed")

    monkeypatch.setattr("echosight.voice.shutil.which", lambda _name: None)
    monkeypatch.setitem(sys.modules, "pyttsx3", SimpleNamespace(init=no_voice))
    speaker = Speaker()
    speaker.say("One.")
    speaker.say("Two.")
    waiting = threading.Thread(target=speaker.wait, daemon=True)
    waiting.start()
    waiting.join(5)
    assert not waiting.is_alive()                          # it used to wait for ever
    assert capsys.readouterr().err.count("eSpeak is not installed") == 1


class PortAudioError(Exception):
    pass


@pytest.mark.parametrize("loudspeaker", [True, False])
def test_tones_say_when_the_microphone_is_on_and_are_not_part_of_the_question(monkeypatch, loudspeaker):
    events = []

    class Microphone:
        def __init__(self, callback, **_):
            self.hear = callback

        def __enter__(self):
            events.append("on")
            Microphone.open = self

        def __exit__(self, *_):
            events.append("off")

    def play(tone, rate, blocking):
        if not loudspeaker:
            raise PortAudioError("no output device")
        events.append(round(np.argmax(np.abs(np.fft.rfft(tone, rate)))))           # its pitch
        if "off" not in events:
            Microphone.open.hear(np.full((4, 1), 0.9))

    def enter(_prompt):
        Microphone.open.hear(np.full((4, 1), 0.1))
        return ""

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(PortAudioError=PortAudioError, InputStream=Microphone, play=play))
    monkeypatch.setattr("builtins.input", enter)
    listener = Listener.__new__(Listener)                  # without loading the speech model
    listener.transcribe = lambda audio: audio.tolist()
    assert listener.listen() == [0.1] * 4
    assert events == (["on", 880, "off", 440] if loudspeaker else ["on", "off"])


@pytest.mark.parametrize("early, typed", [("", "goodbye"), ("goodbye", "never asked for")])
def test_what_is_typed_while_the_microphone_is_on_counts_instead_of_the_recording(monkeypatch, early, typed):
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(PortAudioError=PortAudioError, play=lambda *_, **__: None,
                                                                    InputStream=lambda **_: contextlib.nullcontext()))
    monkeypatch.setattr(voice, "typed_early", lambda: early)
    monkeypatch.setattr("builtins.input", lambda _prompt: typed)
    assert Listener.__new__(Listener).listen() == "goodbye"


def test_a_line_typed_too_early_counts_unless_it_is_empty_and_an_unfinished_one_stays_whole(monkeypatch):
    keyboard, terminal = pytest.importorskip("pty").openpty()
    with os.fdopen(terminal) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        assert typed_early() == ""                          # and it does not wait for one
        for keys, line in ((b"\r\r", ""), (b"Can I appeal?\r\rhow long ", "Can I appeal?")):
            os.write(keyboard, keys)
            select.select([stdin], [], [], 5)
            assert typed_early() == line
        os.write(keyboard, b"does it take?\r")
        assert stdin.readline() == "how long does it take?\n"
    os.close(keyboard)


def test_a_missing_microphone_is_an_error_the_app_can_explain(monkeypatch):
    def no_device(**_):
        raise PortAudioError("Error querying device -1")

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(PortAudioError=PortAudioError, InputStream=no_device))
    monkeypatch.setattr("builtins.input", lambda _prompt="": "")
    with pytest.raises(MicrophoneError):
        Listener.__new__(Listener).listen()                # without loading the speech model
