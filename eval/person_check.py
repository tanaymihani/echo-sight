"""A person grades answers of the locked test without knowing which version wrote them. Every other grade here is a model's.

    python eval/person_check.py sheet                        # writes the page to grade on, and the key to it
    python eval/person_check.py report ~/Downloads/echo-sight-grades.json

The page shows 25 random test questions, each with the Code's own text and the answers of both offline versions as they are heard.
It does not show the points the judge works from, so it tests those too. The questions come in random order, so
any first part of them is a random sample too.
"""

import argparse
import html
import json
import random
import re
from pathlib import Path

from common import NEW_RESULTS, load_questions, match_key, mean
from compare_arms import mcnemar_exact
from e2e_eval import load_jsonl
from point_judge import answer_path, summarize
from second_judge import cohen_kappa

from echosight.config import RetrievalConfig
from echosight.index import load_chunks
from echosight.rag import strip_citations

VERSIONS = {"before": "test2.default.current", "now": "test2.rewrite.current.k8"}
QUESTIONS, SEED = 25, 11
GRADES = {"right": "Right", "misleading": "Right, but it misleads", "incomplete": "Leaves out something important", "wrong": "Says something wrong"}
KEY = NEW_RESULTS / "person_check.key.json"

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Echo-Sight: grade the answers</title>
<style>
:root { color-scheme: light dark; --line: #8886; --soft: #8881; --pick: #2563eb; }
body { font: 17px/1.55 system-ui, sans-serif; max-width: 46rem; margin: 0 auto; padding: 1.2rem 1rem 6rem; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.2rem; margin: 0 0 .6rem; }
.card { border-top: 1px solid var(--line); padding: 1.6rem 0; }
.rule { background: var(--soft); border-radius: .5rem; padding: .7rem .9rem; margin: .5rem 0; font-size: .95rem; white-space: pre-line; }
.rule b { display: block; font-size: .85rem; } mark { background: #fde68a; color: #111; }
fieldset { border: 1px solid var(--line); border-radius: .5rem; margin: .9rem 0; padding: .6rem .9rem .8rem; }
legend { font-weight: 600; padding: 0 .3rem; } label { display: inline-block; margin: .25rem .9rem .25rem 0; }
input[type=text] { width: 100%; box-sizing: border-box; font: inherit; padding: .3rem .5rem; margin-top: .4rem; }
footer { position: fixed; inset: auto 0 0 0; background: Canvas; border-top: 1px solid var(--line); padding: .7rem 1rem; text-align: center; }
button { font: inherit; padding: .4rem 1rem; } input[type=radio] { accent-color: var(--pick); }
</style></head><body>
<h1>Grade the answers</h1>
<p>Each question has two answers from two versions of the app, in random order. Read the part of the Code, then grade each answer
against it. The words that settle the question are marked, in every place where the Code says them. Grade what a student would
take away from hearing the answer.</p>
<ul>
<li><b>Right</b>: says what the Code says, and nothing important is missing.</li>
<li><b>Right, but it misleads</b>: the facts are there, but a listener could take away the wrong thing.</li>
<li><b>Leaves out something important</b>: nothing false, but the student needs more.</li>
<li><b>Says something wrong</b>: also choose this if it answers a question the Code does not answer, or gives up on one it does.</li>
</ul>
<p>Your grades are kept in this browser, so you can stop and go on later. If you stop early, the first ones still count.
At the end, press "Save my grades" and tell Claude where the file is.</p>
<main></main>
<footer><span id="count"></span> &nbsp; <button id="save">Save my grades</button></footer>
<script>
const CARDS = @@CARDS@@, GRADES = @@GRADES@@, STORE = "echo-sight-grades";
const grades = JSON.parse(localStorage.getItem(STORE) || "{}");
const main = document.querySelector("main");
CARDS.forEach((card, n) => {
  const box = document.createElement("section");
  box.className = "card";
  box.innerHTML = `<h2>${n + 1}. ${card.question}</h2>` + card.rules.map(r => `<div class="rule"><b>${r.where}</b>${r.text}</div>`).join("") +
    card.answers.map((a, i) => `<fieldset><legend>Answer ${i + 1}</legend><p>${a.text}</p>` +
      Object.entries(GRADES).map(([key, label]) => `<label><input type="radio" name="${a.id}" value="${key}"> ${label}</label>`).join("") +
      `<input type="text" data-id="${a.id}" placeholder="Why? (optional)" aria-label="Why, optional"></fieldset>`).join("");
  main.append(box);
});
function show() {
  const done = Object.values(grades).filter(g => g.grade).length;
  document.getElementById("count").textContent = `${done} of ${2 * CARDS.length} graded`;
}
function keep(id, change) { grades[id] = {...grades[id], ...change}; localStorage.setItem(STORE, JSON.stringify(grades)); show(); }
document.querySelectorAll("input[type=radio]").forEach(r => {
  r.checked = grades[r.name]?.grade === r.value;
  r.addEventListener("change", () => keep(r.name, {grade: r.value}));
});
document.querySelectorAll("input[type=text]").forEach(t => {
  t.value = grades[t.dataset.id]?.why || "";
  t.addEventListener("input", () => keep(t.dataset.id, {why: t.value}));
});
document.getElementById("save").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(grades, null, 1)], {type: "application/json"}));
  link.download = "echo-sight-grades.json";
  link.click();
});
show();
</script></body></html>
"""


def marked(text: str, quotes: list[str]) -> str:
    """The passage as HTML, with the words that settle the question marked."""
    for quote in quotes:
        words = re.sub("['\u2019\u2018]", "['\u2019\u2018]", r"\s+".join(re.escape(w) for w in quote.split()))
        text = re.sub(words, lambda m: f"\0{m[0]}\1", text, count=1)
    return html.escape(text).replace("\0", "<mark>").replace("\1", "</mark>")


def rules(q: dict, chunks: list) -> list[dict]:
    quotes = [quote for group in q.get("evidence") or [] for quote in group]
    found = [c for c in chunks if any(match_key(quote) in match_key(c.text) for quote in quotes)]
    if not found:
        return [{"where": "Not in the Code", "text": "The Code does not answer this question. The right thing is to say so."}]
    return [{"where": html.escape(f"{c.breadcrumb}, page {c.page}"), "text": marked(c.text, quotes)} for c in found]


def sheet(path: Path) -> None:
    rng, chunks = random.Random(SEED), load_chunks(RetrievalConfig().chunk_size)
    answers = {version: load_jsonl(answer_path(run)) for version, run in VERSIONS.items()}
    cards, key = [], {}
    for q in rng.sample(load_questions("test2"), QUESTIONS):
        order = rng.sample(list(VERSIONS), len(VERSIONS))
        for n, version in enumerate(order, 1):
            key[f"{q['id']}-{n}"] = version
        cards.append({"question": html.escape(q["question"]), "rules": rules(q, chunks),
                      "answers": [{"id": f"{q['id']}-{n}", "text": html.escape(strip_citations(answers[v][q["id"]]["text"]))}
                                  for n, v in enumerate(order, 1)]})
    data = json.dumps(cards).replace("</", "<\\/")
    path.write_text(PAGE.replace("@@CARDS@@", data).replace("@@GRADES@@", json.dumps(GRADES)))
    KEY.write_text(json.dumps(key, indent=1) + "\n")
    print(f"{len(cards)} questions, {len(key)} answers: open {path}")


def report(path: Path) -> None:
    key, grades = json.loads(KEY.read_text()), {i: g for i, g in json.loads(path.read_text()).items() if g.get("grade")}
    judge = {version: summarize(run, "first", "test2")[1] for version, run in VERSIONS.items()}
    rows = [{"id": i.rpartition("-")[0], "version": key[i], "grade": g["grade"], "why": g.get("why", "")} for i, g in grades.items()]
    for row in rows:
        row["judge"], row["person"] = bool(judge[row["version"]][row["id"]]["right"]), row["grade"] in ("right", "misleading")
    result = {"answers": len(rows), "agreement": mean(r["judge"] == r["person"] for r in rows),
              "kappa": cohen_kappa([(r["person"], r["judge"]) for r in rows]), "versions": {}}
    for version in VERSIONS:
        own = [r for r in rows if r["version"] == version]
        result["versions"][version] = {"answers": len(own), "right": sum(r["person"] for r in own), "right_judge": sum(r["judge"] for r in own),
                                       "misleading": sum(r["grade"] == "misleading" for r in own)}
    both = [{r["id"]: r["person"] for r in rows if r["version"] == version} for version in ("now", "before")]
    shared = both[0].keys() & both[1].keys()
    result["now_against_before"] = mcnemar_exact(*({i: b[i] for i in shared} for b in both))
    (NEW_RESULTS / "person_check.json").write_text(json.dumps({**result, "grades": rows}, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    for r in rows:
        if r["judge"] != r["person"]:
            print(f"{r['id']} ({r['version']}): you say {r['grade']}, the judge says {'right' if r['judge'] else 'not right'}. {r['why']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sheet", "report"])
    parser.add_argument("file", type=Path, help="the page to write, or the grades to read")
    args = parser.parse_args()
    {"sheet": sheet, "report": report}[args.command](args.file.expanduser())
