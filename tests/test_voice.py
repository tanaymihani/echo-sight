import sys
import threading
from types import SimpleNamespace

import pytest

from echosight.voice import Listener, MicrophoneError, SentenceStream, Speaker, spoken_passage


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


def test_stop_drops_everything_still_queued():
    speaker = Speaker(enabled=False)      # no speech thread, so the queue only changes here
    for sentence in ("One.", "Two."):
        speaker.queue.put(sentence)
    speaker.stop()
    assert speaker.queue.empty()
    speaker.queue.join()                  # returns at once: nothing is left unfinished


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


def test_a_missing_microphone_is_an_error_the_app_can_explain(monkeypatch):
    class PortAudioError(Exception):
        pass

    def no_device(**_):
        raise PortAudioError("Error querying device -1")

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(PortAudioError=PortAudioError, InputStream=no_device))
    monkeypatch.setattr("builtins.input", lambda _prompt="": "")
    with pytest.raises(MicrophoneError):
        Listener.__new__(Listener).listen()                # without loading the speech model
