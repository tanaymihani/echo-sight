"""Grades answers against a checklist of points written from the Code, several answers per request.

    python eval/point_judge.py grade new-v2-ollama new-best-ollama      # cached; rerun to continue
    python eval/point_judge.py report new-v2-ollama new-best-ollama     # last one minus the first one

One grade per answer ("is it correct?") hides why an answer lost marks and depends on how strict the judge feels.
Here each question of eval/data/questions_2.jsonl has points, marked must-have or nice-to-have before any answer
was written. The judge only says which points an answer states, whether it contradicts them, and whether it
declined. The code decides the rest: fully correct = every must-have point, nothing wrong, not declined.

Answers of all the named runs are mixed in one fixed random order and the judge never sees which run wrote which. An answer
that two runs share word for word is graded once.

The judge only looks at the points, so the report adds what code can check in the text itself: where the citations lead, and
whether the answer invents the name of the office or talks about "the passages", which the listener never sees.
"""

import argparse
import json
import random
import re

import numpy as np
from answer_variants import passages_path
from common import NEW_RESULTS, is_relevant, load_questions, markdown_table, mean
from compare_arms import RESAMPLES, mcnemar_exact, paired_bootstrap
from e2e_eval import Throttle, append_jsonl, load_jsonl, parse_json
from openai import RateLimitError
from second_judge import cohen_kappa

from echosight.config import LLMConfig
from echosight.llm import LLM
from echosight.rag import cited_numbers, is_refusal

MODELS = {"first": "qwen/qwen3.8-27b", "second": "openai/gpt-oss-20b"}
KINDS = {"single": "asks one thing", "multi": "asks several things"}
# What two runs are compared on: name, the mark it looks at (see score), and what it says about an answer.
COMPARED = {"overall": ("right", "overall right"), "answerable": ("right", "fully correct"), "covered": ("covered", "points stated"),
            "wrong": ("wrong", "says something wrong"), "declined": ("declined", "declined an answerable question"),
            "out_of_scope": ("right", "declined an out-of-scope question"),
            **{kind: ("right", f"fully correct when a question {asks}") for kind, asks in KINDS.items()}}
WRONG_OFFICE = re.compile(r"Office of (?:the )?Student Conduct (?:and|&) (?!Conflict Resolution)", re.I)
SEED = 0
PROMPT = """You are checking answers from an assistant that answers students' questions about a university's Code of \
Student Conduct. Each item has a question, numbered points written from the Code, and the assistant's answer.

For each item, decide:
- "stated": the numbers of the points that the answer states, in any words. Count a point only if someone who hears \
just this answer would learn it. Leave out points that are missing, only hinted at, or stated wrongly.
- "wrong": true if the answer says something that contradicts a point, or gives the opposite of the right answer. \
Extra details that the points do not mention are not wrong.
- "declined": true if the answer says it could not find or could not answer the question, false if it answers it.

Judge every item on its own. Reply with JSON only:
{{"items": [{{"item": 1, "stated": [1, 3], "wrong": false, "declined": false}}]}}

{items}"""
NO_POINTS = "(none: the Code does not answer this question)"


def answer_path(run: str):
    return NEW_RESULTS / f"{run}.jsonl"


def verdict_path(run: str, judge: str):
    return NEW_RESULTS / f"{run}.{judge}.points.jsonl"


def build_prompt(batch: list[tuple[dict, str]]) -> str:
    """batch: (question, answer text) pairs, numbered from 1."""
    items = []
    for n, (q, text) in enumerate(batch, 1):
        points = "\n".join(f"  {i}. {p['text']}" for i, p in enumerate(q.get("points", []), 1)) or f"  {NO_POINTS}"
        items.append(f"### Item {n}\nQuestion: {q['question']}\nPoints:\n{points}\nAnswer: {text}")
    return PROMPT.format(items="\n\n".join(items))


def read_verdicts(text: str, batch: list[tuple[dict, str]]) -> dict[int, dict]:
    """Verdicts by position in the batch. An item that is missing or malformed is left out, to be asked again."""
    try:
        rows = parse_json(text).get("items", [])
    except json.JSONDecodeError:
        return {}
    verdicts = {}
    for row in rows if isinstance(rows, list) else []:
        n = row.get("item") if isinstance(row, dict) else None
        if not isinstance(n, int) or not 1 <= n <= len(batch):
            continue
        stated, count = row.get("stated"), len(batch[n - 1][0].get("points", []))
        if isinstance(stated, list) and isinstance(row.get("wrong"), bool) and isinstance(row.get("declined"), bool):
            verdicts[n - 1] = {"stated": sorted({p for p in stated if isinstance(p, int) and 1 <= p <= count}),
                               "wrong": row["wrong"], "declined": row["declined"]}
    return verdicts


def grade(runs: list[str], judge: str, split: str, batch_size: int, tpm: int) -> None:
    llm, throttle = LLM(LLMConfig.from_env("groq", MODELS[judge])), Throttle(tpm)
    questions = {q["id"]: q for q in load_questions(split)}
    known, waiting = {}, {}                       # by question and answer text: its verdict, or the runs that need one
    for run in runs:
        answers, done = load_jsonl(answer_path(run)), load_jsonl(verdict_path(run, judge))
        known.update({(i, answers[i]["text"]): row for i, row in done.items() if i in answers})
        for i in answers.keys() & questions.keys() - done.keys():
            waiting.setdefault((i, answers[i]["text"]), []).append(run)

    def save(names: list[str], row: dict) -> None:
        for run in names:
            append_jsonl(verdict_path(run, judge), row)

    for key in waiting.keys() & known.keys():
        save(waiting.pop(key), known[key])
    todo = sorted(((names, questions[i], text) for (i, text), names in waiting.items()), key=lambda t: (t[1]["id"], t[0]))
    random.Random(SEED).shuffle(todo)
    print(f"{llm.name}: {len(todo)} answers to grade, {batch_size} per request", flush=True)
    for attempt in range(3):
        left = []
        for start in range(0, len(todo), batch_size):
            batch = todo[start: start + batch_size]
            prompt = build_prompt([(q, text) for _, q, text in batch])
            throttle.wait(expected=len(prompt) // 4 + 60 * len(batch))
            reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=150 + 80 * len(batch) + 600 * (judge == "second"),
                             temperature=0 if attempt == 0 else 0.5, json_mode=True)
            throttle.record(reply.prompt_tokens + reply.completion_tokens)
            verdicts = read_verdicts(reply.text, [(q, text) for _, q, text in batch])
            for i, (names, q, _) in enumerate(batch):
                if i in verdicts:
                    save(names, {"id": q["id"], "judge": llm.name, **verdicts[i]})
                else:
                    left.append(batch[i])
            print(f"  {min(start + batch_size, len(todo))}/{len(todo)} graded, {len(left)} to ask again", flush=True)
        todo = left
        if not todo:
            return
    raise SystemExit(f"{len(todo)} answers got no valid verdict: run the command again")


def score(q: dict, verdict: dict) -> dict:
    """Turns one verdict into marks. On an out-of-scope question the only right answer is to decline."""
    if q["type"] == "out_of_scope":
        return {"right": int(verdict["declined"]), "declined": int(verdict["declined"]), "wrong": 0, "covered": None}
    must = {i for i, p in enumerate(q["points"], 1) if p["must"]}
    stated = set() if verdict["declined"] else set(verdict["stated"])
    return {"right": int(must <= stated and not verdict["wrong"] and not verdict["declined"]),
            "declined": int(verdict["declined"]), "wrong": int(verdict["wrong"] and not verdict["declined"]),
            "covered": len(stated) / len(q["points"])}


def check_text(run: str, questions: dict[str, dict]) -> dict:
    """Marks that need no judge. "cited": of the answers that cite something, how many cite a passage with the needed evidence."""
    texts = {i: a["text"] for i, a in load_jsonl(answer_path(run)).items() if i in questions}
    row = {"wrong_office": sum(bool(WRONG_OFFICE.search(t)) for t in texts.values()),
           "mentions_passages": sum(bool(re.search(r"\bpassages?\b", t, re.I)) for t in texts.values())}
    parts = run.split(".")
    if passages_path(*parts[:2]).exists():
        given, k = json.loads(passages_path(*parts[:2]).read_text()), int(parts[-1][1:]) if parts[-1][0] == "k" else 4
        cited = {i: [given[i][n - 1]["text"] for n in cited_numbers(t) if 0 < n <= k] for i, t in texts.items() if questions[i].get("evidence")}
        row["cited"] = mean(any(is_relevant(t, questions[i]) for t in passages) for i, passages in cited.items() if passages)
    return row


def summarize(run: str, judge: str, split: str) -> tuple[dict, dict[str, dict]]:
    """The run's row for the table, and its marks by question."""
    questions = {q["id"]: q for q in load_questions(split)}
    marks = {i: score(questions[i], v) for i, v in load_jsonl(verdict_path(run, judge)).items() if i in questions}
    answerable = [i for i in marks if questions[i]["type"] != "out_of_scope"]
    outside = [i for i in marks if questions[i]["type"] == "out_of_scope"]
    return {"run": run, "n": len(marks), "overall": mean(m["right"] for m in marks.values()),
            "right": mean(marks[i]["right"] for i in answerable), "covered": mean(marks[i]["covered"] for i in answerable),
            "wrong": mean(marks[i]["wrong"] for i in answerable),
            "false_refusal": mean(marks[i]["declined"] for i in answerable),
            "oos_refusal": mean(marks[i]["right"] for i in outside),
            **{kind: mean(marks[i]["right"] for i in answerable if questions[i]["type"] == kind) for kind in KINDS},
            **check_text(run, questions)}, marks


def topic_interval(new: dict, old: dict, topics: dict[str, str]) -> list[float]:
    """95% interval of the mean difference when whole topics are resampled: questions on one topic are related."""
    names = sorted({topics[i] for i in new})
    diffs = [[new[i] - old[i] for i in new if topics[i] == name] for name in names]
    total, count = np.array([sum(d) for d in diffs], dtype=float), np.array([len(d) for d in diffs])
    drawn = np.random.default_rng(SEED).integers(0, len(names), size=(RESAMPLES, len(names)))
    return [float(x) for x in np.percentile(total[drawn].sum(axis=1) / count[drawn].sum(axis=1), [2.5, 97.5])]


def compare(old: dict[str, dict], new: dict[str, dict], questions: dict[str, dict]) -> dict:
    """New minus old on the questions both answered, for each of COMPARED."""
    both, topics = sorted(old.keys() & new.keys()), {i: q["topic"] for i, q in questions.items()}
    answerable, outside = ([i for i in both if (questions[i]["type"] == "out_of_scope") == out] for out in (False, True))
    result = {"questions": len(both), "topics": len({topics[i] for i in both})}
    ids_of = {"overall": both, "out_of_scope": outside, **{kind: [i for i in answerable if questions[i]["type"] == kind] for kind in KINDS}}
    for name, (key, _) in COMPARED.items():
        ids = ids_of.get(name, answerable)
        if not ids:
            continue
        a, b = ({i: marks[i][key] for i in ids} for marks in (new, old))
        result[name] = {"n": len(ids), **paired_bootstrap(a, b), "ci95_topics": topic_interval(a, b, topics),
                        **(mcnemar_exact(a, b) if key != "covered" else {})}
    return result


def agreement(runs: list[str], split: str, second: list[dict[str, dict]]) -> dict:
    """The second judge's marks next to the first judge's, and how many plain refusals each of them took for an answer."""
    pairs, missed = [], dict.fromkeys(MODELS, 0)
    for run, marks in zip(runs, second):
        first = summarize(run, "first", split)[1]
        both = first.keys() & marks.keys()
        pairs += [(first[i]["right"], marks[i]["right"]) for i in both]
        refusals = [i for i, a in load_jsonl(answer_path(run)).items() if i in both and is_refusal(a["text"])]
        for judge, by_id in (("first", first), ("second", marks)):
            missed[judge] += sum(not by_id[i]["declined"] for i in refusals)
    return {"answers": len(pairs), "agree": mean(a == b for a, b in pairs), "kappa": cohen_kappa(pairs), "refusals_missed": missed}


def report(runs: list[str], judge: str, split: str, save: str | None) -> None:
    rows, marks = zip(*(summarize(run, judge, split) for run in runs))
    questions = {q["id"]: q for q in load_questions(split)}
    text = markdown_table(rows, [("run", "Run"), ("n", "Questions"), ("overall", "Overall right"), ("right", "Fully correct"),
                                 ("covered", "Points stated"), ("wrong", "Says something wrong"),
                                 ("false_refusal", "Declined an answerable question"),
                                 ("oos_refusal", "Declined an out-of-scope question"), ("cited", "Citation leads to the evidence")])
    text += "\n" + "".join(f"\n{r['run']}: {r['wrong_office']} answers give the office a wrong name, {r['mentions_passages']} mention "
                           "\"the passages\"" for r in rows)
    result = {"judge": MODELS[judge], "split": split, "runs": rows, "comparisons": {}}
    for run, m in zip(runs[1:], marks[1:]):
        c = result["comparisons"][f"{run} - {runs[0]}"] = compare(marks[0], m, questions)
        for name, (_, label) in COMPARED.items():
            if name not in c:
                continue
            d = c[name]
            low, high = d["ci95_topics"]
            text += (f"\n\n{run} minus {runs[0]}, {label}: {d['difference']:+.1%} [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}], "
                     f"by topic [{low:+.1%}, {high:+.1%}]"
                     + (f", only new {d['only_a']}, only old {d['only_b']}, p {d['p']:.3f}" if "p" in d else ""))
    if judge == "second" and all(verdict_path(run, "first").exists() for run in runs):
        result["agreement"] = a = agreement(runs, split, marks)
        text += (f"\n\nThe two judges agree on {a['agree']:.1%} of {a['answers']} answers, Cohen's kappa {a['kappa']:.2f}. Plain refusals "
                 f"taken for an answer: {a['refusals_missed']['first']} by the first judge, {a['refusals_missed']['second']} by the second")
    if save:
        (NEW_RESULTS / f"{save}.json").write_text(json.dumps(result, indent=2))
        (NEW_RESULTS / f"{save}.md").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["grade", "report"])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--judge", choices=list(MODELS), default="first")
    parser.add_argument("--split", default="test2")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tpm", type=int, default=7000)
    parser.add_argument("--save", help="also write the report to this name in eval/results/new_questions")
    args = parser.parse_args()
    try:
        if args.command == "grade":
            grade(args.runs, args.judge, args.split, args.batch, args.tpm)
        else:
            report(args.runs, args.judge, args.split, args.save)
    except RateLimitError as error:
        raise SystemExit(f"Rate limit reached ({error.message}). Verdicts are saved: run the same command later "
                         "to continue, or set ECHO_RATE_LIMIT_WAIT=1 to wait it out.") from None


if __name__ == "__main__":
    main()
