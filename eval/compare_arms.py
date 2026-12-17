"""Compare the four answer modes on the test split: one-step, v2, the tool-calling agent and the LangGraph graph.

    python eval/compare_arms.py
    python eval/compare_arms.py --interim     # while runs are going: only questions every arm with data has done

All arms are answered by the same model (Groq gpt-oss-120b) and graded by the same judge (qwen3.8-27b).
Accuracy counts fully correct answers to answerable questions plus correct refusals of out-of-scope ones.
Differences come with paired bootstrap 95% confidence intervals over 10,000 resamples of the questions.
Writes eval/results/comparison_test.json and .md. Arms that are still running show as pending.
"""

import json

import numpy as np
from common import RESULTS, is_relevant, load_questions, mean, percentile

from echosight.rag import build_messages, cited_numbers, is_refusal

E2E = RESULTS / "e2e"
ARMS = [("onestep-groq", "One-step"), ("v2-groq", "v2 pipeline"), ("agent-groq", "Tool-calling agent"),
        ("graph-groq", "LangGraph graph")]
# Groq list prices for openai/gpt-oss-120b (console.groq.com/docs/models, read 2026-12-17), USD per token.
PRICE = {"prompt": 0.33 / 1e6, "completion": 0.71 / 1e6}
RESAMPLES, SEED = 10_000, 0


def load(path):
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def estimated_split(row, question):
    """Runs from before token splits were recorded: estimate the prompt with the o200k tokenizer."""
    import tiktoken
    from echosight.chunking import Chunk
    from echosight.retrieval import Hit
    enc = tiktoken.get_encoding("o200k_base")
    hits = [Hit(Chunk("x", text, "", (section,), 0), 0) for text, section in zip(row["passages"], row["sections"])]
    prompt = sum(len(enc.encode(m["content"])) + 4 for m in build_messages(question, hits))
    return prompt, max(row["tokens"] - prompt, 0)


def outcome(verdict, item):
    """1 if the answer counts as correct: fully correct on an answerable question, a refusal otherwise."""
    if item["type"] == "out_of_scope":
        return int(bool(verdict.get("declined")))
    return int(not verdict.get("declined") and int(verdict.get("correct", 0)) == 2)


def summarize(run, items):
    answers, verdicts = load(E2E / f"{run}.jsonl"), load(E2E / f"{run}.judge.jsonl")
    answered = [q for q in items if q["id"] in answers]
    judged = [q for q in answered if q["id"] in verdicts]
    row = {"run": run, "answered": len(answered), "judged": len(judged), "n": len(items)}
    if not answered:
        return row
    rows = [answers[q["id"]] for q in answered]
    row["model"] = rows[0]["model"]
    row["latency_mean_s"] = mean(r["timings"]["total_s"] for r in rows)
    row["latency_p50_s"] = percentile([r["timings"]["total_s"] for r in rows], 50)
    row["tokens_mean"] = mean(r["tokens"] for r in rows)
    costs, estimated = [], False
    for q, r in zip(answered, rows):
        if r.get("prompt_tokens") is None and r["tokens"]:
            prompt, completion = estimated_split(r, q["question"])
            estimated = True
        else:
            prompt, completion = r.get("prompt_tokens") or 0, r.get("completion_tokens") or 0
        costs.append(prompt * PRICE["prompt"] + completion * PRICE["completion"])
    row["cost_mean_usd"], row["cost_estimated"] = mean(costs), estimated

    answerable = [q for q in answered if q["type"] != "out_of_scope"]
    cited_total = cited_relevant = 0
    for q in answerable:
        r = answers[q["id"]]
        if is_refusal(r["text"]):
            continue
        for n in set(cited_numbers(r["text"])):
            if 0 < n <= len(r["passages"]):
                cited_total += 1
                cited_relevant += is_relevant(r["passages"][n - 1], q)
    row["citation_precision"] = cited_relevant / cited_total if cited_total else None

    if "graph" in rows[0]:
        retried = [q for q in answered if answers[q["id"]]["graph"]["iterations"] >= 1]
        row["retry_rate"] = len(retried) / len(answered)
        row["caps_fired"] = {}
        for r in rows:
            if r["graph"]["cap"]:
                row["caps_fired"][r["graph"]["cap"]] = row["caps_fired"].get(r["graph"]["cap"], 0) + 1
        row["abstained"] = mean(bool(r["graph"]["abstained"]) for r in rows)
        firsts = load(E2E / f"{run}.firstdraft.judge.jsonl")
        compared = [q for q in retried if q["id"] in firsts and q["id"] in verdicts]
        row["retries"] = len(retried)
        row["retries_compared"] = len(compared)
        if compared:
            changes = [outcome(verdicts[q["id"]], q) - outcome(firsts[q["id"]], q) for q in compared]
            row["retry_changed_outcome"] = mean(c != 0 for c in changes)
            row["retry_fixed"], row["retry_broke"] = sum(c > 0 for c in changes), sum(c < 0 for c in changes)
        row["retry_flipped_refusal"] = mean(is_refusal(answers[q["id"]]["graph"]["first_draft"])
                                            != is_refusal(answers[q["id"]]["text"]) for q in retried) if retried else None

    if len(judged) == len(items):
        judged_answerable = [q for q in judged if q["type"] != "out_of_scope"]
        row["outcomes"] = {q["id"]: outcome(verdicts[q["id"]], q) for q in judged}
        row["accuracy"] = mean(row["outcomes"].values())
        declined = [bool(verdicts[q["id"]].get("declined")) for q in judged_answerable]
        correct = [int(verdicts[q["id"]].get("correct", 0)) for q in judged_answerable]
        row["wrongly_declined"] = mean(declined)
        row["wrong_answers"] = mean((not d) and c == 0 for d, c in zip(declined, correct))
        row["partly_correct"] = mean((not d) and c == 1 for d, c in zip(declined, correct))
        row["judge"] = verdicts[judged[0]["id"]].get("judge")
    return row


def paired_bootstrap(a: dict, b: dict) -> dict:
    ids = sorted(a)
    diff = np.array([a[i] - b[i] for i in ids], dtype=float)
    rng = np.random.default_rng(SEED)
    samples = diff[rng.integers(0, len(diff), size=(RESAMPLES, len(diff)))].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"difference": float(diff.mean()), "ci95": [float(low), float(high)],
            "significant": bool(low > 0 or high < 0)}


def fmt(value, kind="pct"):
    if value is None:
        return "pending"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "s":
        return f"{value:.2f} s"
    if kind == "usd":
        return f"${value:.5f}"
    return f"{value:,.0f}"


def main():
    import sys
    items = load_questions("test")
    interim = "--interim" in sys.argv
    if interim:   # restrict to the questions answered and judged by every arm that has any judged answers
        judged = [set(load(E2E / f"{run}.judge.jsonl")) for run, _ in ARMS]
        common = set.intersection(*[j for j in judged if j]) if any(judged) else set()
        items = [q for q in items if q["id"] in common]
    rows = {run: summarize(run, items) for run, _ in ARMS}
    comparisons = {}
    graph = rows["graph-groq"]
    for other in ("onestep-groq", "agent-groq", "v2-groq"):
        if "outcomes" in graph and "outcomes" in rows[other]:
            comparisons[f"graph vs {other}"] = paired_bootstrap(graph["outcomes"], rows[other]["outcomes"])

    lines = ["| Metric | " + " | ".join(label for _, label in ARMS) + " |", "|---|" + "---|" * len(ARMS)]

    def line(label, key, kind="pct", extra=None):
        cells = []
        for run, _ in ARMS:
            r = rows[run]
            value = r.get(key)
            if value is None and r["answered"] < r["n"]:
                cells.append(f"pending ({r['answered']}/{r['n']} answered)" if key in ("latency_mean_s", "tokens_mean")
                             else "pending")
            else:
                cell = fmt(value, kind) if value is not None else "n/a"
                cell += extra(r) if extra and value is not None else ""
                if value is not None and r["answered"] < r["n"]:
                    cell += f" ({r['answered']}/{r['n']} so far)"
                cells.append(cell)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    line("Accuracy (correct answers + correct abstentions)", "accuracy")
    line("Answerable questions wrongly declined", "wrongly_declined")
    line("Wrong answers on answerable questions", "wrong_answers")
    line("Partly correct answers on answerable questions", "partly_correct")
    line("Citation precision (code check)", "citation_precision")
    line("Mean latency per question", "latency_mean_s", "s")
    line("Mean tokens per question", "tokens_mean", "int")
    line("Mean cost per question (list price)", "cost_mean_usd", "usd", lambda r: " (est.)" if r["cost_estimated"] else "")
    text = "\n".join(lines)
    notes = [f"Answering model: {graph.get('model') or rows['v2-groq'].get('model')}. "
             f"Judge: {next((r['judge'] for r in rows.values() if r.get('judge')), 'pending')}. "
             f"Runs: {', '.join(run for run, _ in ARMS)}. Test split: {len(items)} questions "
             f"({sum(q['type'] != 'out_of_scope' for q in items)} answerable, "
             f"{sum(q['type'] == 'out_of_scope' for q in items)} out of scope)."]
    if graph["answered"]:
        notes.append(f"Graph: verifier retry on {fmt(graph.get('retry_rate'))} of questions ({graph.get('retries', 0)}); "
                     f"caps fired: {graph.get('caps_fired') or 'none'}; abstained {fmt(graph.get('abstained'))}.")
        if graph.get("retries_compared"):
            notes.append(f"Retries that changed the judged outcome: {fmt(graph.get('retry_changed_outcome'))} of "
                         f"{graph['retries_compared']} ({graph['retry_fixed']} fixed, {graph['retry_broke']} broke).")
    for name, c in comparisons.items():
        notes.append(f"{name}: accuracy difference {c['difference']:+.1%}, 95% CI [{c['ci95'][0]:+.1%}, "
                     f"{c['ci95'][1]:+.1%}], {'significant' if c['significant'] else 'not significant'} "
                     f"(paired bootstrap, {RESAMPLES:,} resamples).")
    if interim:
        notes.insert(0, f"INTERIM: only the {len(items)} test questions that every arm with judged answers has "
                        "completed; final numbers need all 92.")
    out = text + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    for r in rows.values():
        r.pop("outcomes", None)
    name = "comparison_test_interim" if interim else "comparison_test"
    RESULTS.joinpath(f"{name}.json").write_text(json.dumps({"arms": rows, "comparisons": comparisons}, indent=2))
    RESULTS.joinpath(f"{name}.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
