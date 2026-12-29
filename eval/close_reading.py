"""Is an answer that counts as right also safe to act on? The judge only looks at the points, so others read these answers closely.

    python eval/close_reading.py sheets offline FOLDER      # the right answers of both versions, mixed, in three files
    python eval/close_reading.py report offline FOLDER      # joins the readers' labels (batch1.json, ...) with the versions

Three AI helpers (Claude) read one file each. They follow INSTRUCTIONS and are not told that the answers come from two versions.
Writes eval/results/new_questions/close_reading_<mode>.json.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from common import NEW_RESULTS, load_questions, match_key
from compare_arms import mcnemar_exact, paired_bootstrap
from e2e_eval import load_jsonl
from point_judge import answer_path, summarize

from echosight.config import RetrievalConfig
from echosight.index import load_chunks
from echosight.rag import strip_citations

RUNS = {"offline": {"before": "test2.default.current", "now": "test2.rewrite.current.k8"},
        "default": {"before": "test2.default.current.gpt-oss-120b", "now": "test2.hosted.current.gpt-oss-120b.k8"}}
SEED, SHEETS = 29, 3
LABELS = "sound", "misleading", "wrong"
INSTRUCTIONS = """You are a careful reader checking spoken answers that students got to questions about a university's Code of Student Conduct.

Each item has the student's QUESTION, what THE CODE SAYS (the passages that settle the question, with section and page), and the ANSWER AS HEARD (the student only hears this, nothing else). If you need more of the Code to judge a claim, look it up in code.txt (the whole Code, passage by passage). Open no other file: the check must stay blind.

For every item decide what a student who hears only this answer would take away, and give one label:
- "sound": they would know the right thing and act rightly. Small gaps or clumsy wording are fine.
- "misleading": the needed fact is in the answer, but the student would also take away something false or act wrongly. Examples: it opens with "Yes" when the answer is no; it speaks to a victim as if they were the one being punished; it turns a condition or an exception round; it gives a reason or a rule that has nothing to do with the question as if it settled it; it states as certain what the Code only says may happen (or the other way round) in a way that matters for this student.
- "wrong": the main thing the student asked about is answered wrongly, or the needed fact is missing.

Rules:
- Judge each answer on its own, by the same standard from the first to the last. Do not go easier or harder as you go on. Don't assume that a certain share must be misleading.
- Judge the content, not style, length or tone. Don't mark an answer down only because it leaves out an extra detail that the student did not ask for.
- Ignore a wrong name of the office (for example "Office of Student Conduct and Community Relations"). That is counted separately.
- For "misleading" and "wrong", quote the exact words of the answer that cause it and say in one short sentence what the Code says instead. If you can't quote such words, it is not misleading.

Write the result as JSON next to the file you read, with every item of the file:
{"x001": {"label": "sound", "why": ""}, "x002": {"label": "misleading", "why": "\\"...\\": the Code says ..."}, ...}
"""


def right_answers(mode: str) -> dict[str, dict]:
    """Every answer that states all required points and contradicts none, from both versions, in a fixed random order."""
    questions, items = load_questions("test2", answerable=True), []
    for version, run in RUNS[mode].items():
        marks, answers = summarize(run, "first", "test2")[1], load_jsonl(answer_path(run))
        items += [{"version": version, "id": q["id"], "answer": strip_citations(answers[q["id"]]["text"])}
                  for q in questions if marks[q["id"]]["right"]]
    random.Random(SEED).shuffle(items)
    return {f"x{n:03}": item for n, item in enumerate(items, 1)}


def sheets(mode: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    chunks, questions = load_chunks(RetrievalConfig().chunk_size), {q["id"]: q for q in load_questions("test2")}
    blocks = []
    for name, item in right_answers(mode).items():
        q = questions[item["id"]]
        quotes = [match_key(quote) for group in q["evidence"] for quote in group]
        code = "\n".join(f"  [{c.breadcrumb}, page {c.page}] {' '.join(c.text.split())}" for c in chunks
                         if any(quote in match_key(c.text) for quote in quotes))
        blocks.append(f"### {name}\nQUESTION: {q['question']}\nTHE CODE SAYS:\n{code}\nANSWER AS HEARD: {item['answer']}\n")
    size = -(-len(blocks) // SHEETS)
    for n in range(SHEETS):
        (folder / f"batch{n + 1}.md").write_text("\n".join(blocks[n * size:(n + 1) * size]))
    (folder / "code.txt").write_text("\n\n".join(f"[{c.breadcrumb}, page {c.page}]\n{c.text}" for c in chunks))
    (folder / "instructions.txt").write_text(INSTRUCTIONS)
    print(f"{len(blocks)} answers in {SHEETS} files: {folder}")


def quote_is_real(item: dict) -> bool:
    """A reader has to quote the words that mislead, and they have to be in the answer."""
    quotes = re.findall(r'"([^"]+)"', item["why"])
    return any(match_key(quote).strip(" .,;") in match_key(item["answer"]) for quote in quotes)


def report(mode: str, folder: Path) -> None:
    labels = {name: row for n in range(SHEETS) for name, row in json.loads((folder / f"batch{n + 1}.json").read_text()).items()}
    items = right_answers(mode)
    if labels.keys() != items.keys() or any(row["label"] not in LABELS for row in labels.values()):
        raise SystemExit("Labels are missing, or not all of them belong to these answers.")
    rows = [{**item, **labels[name], "item": name} for name, item in items.items()]
    unproven = [r["item"] for r in rows if r["label"] != "sound" and not quote_is_real(r)]
    ids = [q["id"] for q in load_questions("test2", answerable=True)]
    versions, sound = {}, {}
    for version in RUNS[mode]:
        own = [r for r in rows if r["version"] == version]
        versions[version] = {"right": len(own), **{label: Counter(r["label"] for r in own)[label] for label in LABELS}}
        good = {r["id"] for r in own if r["label"] == "sound"}
        sound[version] = {i: float(i in good) for i in ids}
    result = {"questions": len(ids), "versions": versions, "flags_without_a_real_quote": unproven,
              "sound_now_minus_before": {**paired_bootstrap(sound["now"], sound["before"]), **mcnemar_exact(sound["now"], sound["before"])}}
    print(json.dumps(result, indent=1))
    flagged = [{key: r[key] for key in ("item", "id", "version", "label", "why")} for r in rows if r["label"] != "sound"]
    (NEW_RESULTS / f"close_reading_{mode}.json").write_text(json.dumps({**result, "flagged": flagged}, indent=1, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sheets", "report"])
    parser.add_argument("mode", choices=list(RUNS))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    {"sheets": sheets, "report": report}[args.command](args.mode, args.folder)


if __name__ == "__main__":
    main()
