"""README.md and EVALUATION.md: every table matches the saved results, and every link leads somewhere."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import update_readme  # noqa: E402

PAGES = {page.name: page.read_text() for page in update_readme.PAGES}


def anchors(text: str) -> set[str]:
    """The anchors GitHub gives to the headings of a page."""
    titles = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", text, flags=re.S | re.M), re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


@pytest.mark.parametrize("name", PAGES)
def test_tables_match_the_saved_results(name):
    assert "<!-- " in PAGES[name] and update_readme.filled(PAGES[name]) == PAGES[name]


@pytest.mark.parametrize("name", PAGES)
def test_links_lead_somewhere(name):
    for link in re.findall(r"\]\(([^)\s]+)\)", PAGES[name]):
        if link.startswith("https://"):
            continue
        file, _, anchor = link.partition("#")
        assert (ROOT / file).exists(), link
        assert not anchor or anchor in anchors(PAGES[file or name]), link


def test_bold_in_the_short_table_means_a_clear_difference():
    one, several = [line for line in PAGES["README.md"].splitlines() if line.startswith("| The same, if the question asks")]
    assert "**" in one and "**" not in several      # p < 0.001 in both modes, and p = 0.10 and 0.51
