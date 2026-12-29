"""The close reading of answers that count as right: every flag quotes real words, and the saved result fits the saved answers."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import close_reading  # noqa: E402


def test_a_reader_has_to_quote_words_of_the_answer():
    answer = "Yes, you may not prop a dorm door open."
    assert close_reading.quote_is_real({"why": '"Yes, you may not prop": the answer is no.', "answer": answer})
    assert not close_reading.quote_is_real({"why": '"Yes, you may prop": the answer is no.', "answer": answer})
    assert not close_reading.quote_is_real({"why": "It opens with the wrong word.", "answer": answer})


@pytest.mark.parametrize("mode", ["offline", "default"])
def test_the_saved_reading_fits_the_saved_answers(mode):
    items = close_reading.right_answers(mode)
    saved = json.loads((close_reading.NEW_RESULTS / f"close_reading_{mode}.json").read_text())
    for version, counts in saved["versions"].items():
        own = Counter(f["label"] for f in saved["flagged"] if f["version"] == version)
        assert counts["right"] == sum(item["version"] == version for item in items.values())
        assert (counts["misleading"], counts["wrong"]) == (own["misleading"], own["wrong"]) and counts["sound"] == counts["right"] - own.total()
    for flag in saved["flagged"]:
        item = items[flag["item"]]
        assert (item["id"], item["version"]) == (flag["id"], flag["version"]) and close_reading.quote_is_real({**item, **flag})
