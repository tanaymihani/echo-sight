from echosight.voice import SentenceStream, Speaker, spoken_passage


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
    for delta in ["Yes, you ", "can appeal [1]. ", "You have five"]:
        s.feed(delta)
    assert out == ["Yes, you can appeal."]
    s.feed(" business days [2].")
    s.flush()
    assert out == ["Yes, you can appeal.", "You have five business days."]


def test_citation_after_the_period_is_dropped():
    assert stream(["Appeals are written. ", "[", "3", "] They are reviewed."]) == [
        "Appeals are written.", "They are reviewed."]


def test_abbreviations_do_not_split_sentences():
    assert stream(["Use alternate means (e.g., mediation) if all agree."]) == [
        "Use alternate means (e.g., mediation) if all agree."]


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
