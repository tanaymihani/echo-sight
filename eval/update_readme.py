"""Regenerate every results table in README.md and EVALUATION.md from eval/results/*.json.

    python eval/update_readme.py
"""

import json
import re

from common import RESULTS, ROOT
from compare_arms import mcnemar_exact

PAGES = ROOT / "README.md", ROOT / "EVALUATION.md"      # each table is a block in one of them
SYSTEMS = [("v1-ollama", "v1 pipeline<br>(local qwen3.5:4b)"),
           ("v2-ollama", "Echo-Sight offline<br>(local qwen3.5:4b)"),
           ("v2-groq", "Echo-Sight default<br>(Groq gpt-oss-120b)"),
           ("agent-groq", "Echo-Sight agent, tool use<br>(Groq gpt-oss-120b)")]
MODES = {"Default mode": {"result": "final_default", "evidence": "final_search_hosted", "speed": "latency_groq"},       # the locked test
         "Offline": {"result": "final_offline", "evidence": "final_search", "speed": "latency_ollama"}}
KINDS = {"single": "one thing", "multi": "several things"}
BOLD = "**Bold**: clearly better than the other version (p < 0.05, each row on its own). Where nothing is bold, the difference can be chance."
PENDING = "pending"
JUDGED = ("overall", "correct", "lenient", "correct_refusal", "false_refusal")      # known once a run is graded


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(value):
    return f"{value:.1%}" if isinstance(value, float) and value == value else "—"


def secs(value):
    return f"{value:.1f} s" if isinstance(value, float) and value == value else "—"


def with_side_by_side_latency(e2e, latency):
    """Replace the agent's latency with the side-by-side timing (see eval/latency_eval.py for why)."""
    timed = (latency or {}).get("modes", {}).get("agent-groq")
    for row in e2e or []:
        if row["run"] == "agent-groq":
            row.update(first_sentence_p50_s=timed["first_sentence_p50_s"] if timed else None,
                       p50_s=timed["total_p50_s"] if timed else None, p95_s=None)
    return e2e


def retrieval_section(rows) -> list[str]:
    v1, final = rows[0], next(r for r in rows if r["config"].endswith("(final)"))
    lines = [f"**Retrieval**: {final['n']} answerable test questions, no LLM involved.", "",
             "| Metric | v1 | Echo-Sight |", "|---|---|---|"]
    for key, label in (("hit@1", "Top-ranked passage contains the answer (Hit@1)"),
                       ("hit@5", "Answer in the top 5 passages (Hit@5)"),
                       ("recall@4", "Required evidence among the 4 passages the LLM sees")):
        lines.append(f"| {label} | {v1[key]:.1%} | **{final[key]:.1%}** |")
    lines.append(f"| Mean reciprocal rank (MRR@10) | {v1['mrr']:.3f} | **{final['mrr']:.3f}** |")
    return lines


def answers_section(rows, latency=None) -> list[str]:
    by_run = {r["run"]: r for r in rows or []}
    present = [(run, label) for run, label in SYSTEMS if run in by_run]
    if not present:
        return ["**Answers**: run `bash eval/run_all.sh` to generate the end-to-end results."]
    sample = by_run[present[0][0]]
    judges = sorted({r["judge"] for r in by_run.values() if r.get("judge")})
    lines = [f"**Answers**: {sample['n']} test questions ({sample['n_answerable']} answerable, "
             f"{sample['n_out_of_scope']} out of scope).", "",
             "| Metric | " + " | ".join(label for _, label in present) + " |",
             "|---|" + "---|" * len(present)]

    def row(label, key, fmt, bold_best=True):
        values = [by_run[run].get(key) for run, _ in present]
        cells = [fmt(v) if v is not None else (PENDING if key in JUDGED else "—") for v in values]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    row("Overall accuracy (correct answer or correct refusal)", "overall", pct)
    row("Answer accuracy (fully correct, LLM-judged)", "correct", pct)
    row("Partly or fully correct", "lenient", pct)
    row("Faithful to the retrieved passages (LLM-judged)", "faithful", pct)
    row("Citations point to the evidence", "citation_hit", pct)
    row("Out-of-scope questions declined", "correct_refusal", pct)
    row("Answerable questions wrongly declined", "false_refusal", pct)
    row("Required evidence in the LLM's context", "evidence_in_context", pct)
    row("Tokens per question (prompt + answer)", "tokens", lambda v: f"{v:,.0f}")
    row("First spoken sentence, median", "first_sentence_p50_s", secs)
    row("Full answer, median", "p50_s", secs)
    row("Full answer, 95th percentile", "p95_s", secs)
    note = "Judge: " + ", ".join(judges) + "." if judges else "Judging pending: needs a Groq key."
    note += " Citation accuracy is computed without a judge. The v1 pipeline does not cite."
    if latency and "agent-groq" in by_run:
        modes = latency["modes"]
        note += (f" The agent's speed comes from the side-by-side timing under [Four answer modes compared]"
                 f"(#four-answer-modes-compared), where the default mode took {modes['v2-groq']['total_p50_s']:.1f} s.")
    return lines + ["", note]


def listening_section(listening, e2e) -> list[str]:
    if not listening:
        return []
    lin, head, level = (listening[k] for k in ("Linear listening_180", "Heading navigation_360", "Heading navigation by level_360"))
    lines = ["| Way to the answer | Median | 90th percentile |", "|---|---|---|",
             f"| Listen from the top of the PDF at 180 words/min | {lin['median_s'] / 60:.0f} min | {lin['p90_s'] / 60:.0f} min |",
             f"| Expert at 360 words/min, from heading to heading | {head['median_s']:.0f} s | {head['p90_s']:.0f} s |",
             f"| Expert at 360 words/min, level by level | {level['median_s']:.0f} s | {level['p90_s']:.0f} s |"]
    for run, label in SYSTEMS[1:]:
        row = next((r for r in e2e or [] if r["run"] == run), None)
        if row and row.get("first_sentence_p50_s"):
            lines.append(f"| Ask ({listening['asking_s']:.1f} s) and hear the first sentence: {label.replace('<br>', ' ')} | "
                         f"{listening['asking_s'] + row['first_sentence_p50_s']:.1f} s | — |")
    return lines


def ablation_table(rows) -> list[str]:
    lines = ["| Configuration | Hit@1 | Hit@5 | MRR@10 | Evidence recall@4 | Latency p50 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        name = r["config"].replace("v1 baseline (regex sections, 500/80 chunks, MiniLM)",
                                   "**v1 baseline** (regex sections, 500/80 chunks, MiniLM, dense)")
        cells = [f"{r[k]:.1%}" for k in ("hit@1", "hit@5")] + [f"{r['mrr']:.3f}", f"{r['recall@4']:.1%}"]
        if r["config"].endswith("(final)"):
            name, cells = f"**{name}**", [f"**{c}**" for c in cells]
        latency = f"{r['p50_ms']:.0f} ms" if r["p50_ms"] >= 1 else "<1 ms"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {latency} |")
    return lines


def stair_table(stair) -> list[str]:
    names = {"dense (bge-base)": "Dense (bge-base)", "v2 final (hybrid + reranker)": "v2 (hybrid + reranker)"}
    lines = ["| Method | Recall@1 | Recall@3 |", "|---|---|---|"]
    best = max(r["R@1"] for r in stair["sections"])
    for r in stair["sections"]:
        name = "STAIR ToC router, zero-shot gpt-oss-20b" if r["method"].startswith("STAIR") else names.get(
            r["method"], r["method"].replace("hybrid (RRF)", "Hybrid (RRF)"))
        cells = [f"{r['R@1']:.1%}", f"{r['R@3']:.1%}"]
        if r["R@1"] == best:
            cells = [f"**{c}**" for c in cells]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def arms_section(comparison) -> list[str]:
    """The four-arm table and the pairwise accuracy differences, from eval/compare_arms.py."""
    arms = list(comparison["arms"].values())
    if any("accuracy" not in arm or arm["latency_p50_s"] is None for arm in arms):
        return []                                  # keep the table as it is until every arm is graded and timed
    names = {"onestep-groq": "One-step", "v2-groq": "v2 pipeline", "agent-groq": "Tool-calling agent",
             "graph-groq": "LangGraph graph"}
    lines = ["| Metric | " + " | ".join(names[arm["run"]] for arm in arms) + " |", "|---|" + "---|" * len(arms)]

    def row(label, key, fmt, best):
        cells = [fmt(arm) for arm in arms]
        top = cells[[arm[key] for arm in arms].index(best(arm[key] for arm in arms))]
        lines.append(f"| {label} | " + " | ".join(f"**{c}**" if c == top else c for c in cells) + " |")

    row("Accuracy (correct answers + correct refusals)", "accuracy", lambda a: f"{a['accuracy']:.1%}", max)
    row("Answerable questions wrongly declined", "wrongly_declined", lambda a: f"{a['wrongly_declined']:.1%}", min)
    row("Wrong answers on answerable questions", "wrong_answers", lambda a: f"{a['wrong_answers']:.1%}", min)
    row("Partly correct answers on answerable questions", "partly_correct", lambda a: f"{a['partly_correct']:.1%}", min)
    row("Out-of-scope questions declined", "oos_declined", lambda a: f"{a['oos_declined']} / {a['oos_total']}", max)
    row("Citation precision (code check)", "citation_precision", lambda a: f"{a['citation_precision']:.1%}", max)
    row("Median latency per question, timed side by side", "latency_p50_s", lambda a: f"{a['latency_p50_s']:.2f} s", min)
    row("Mean tokens per question", "tokens_mean", lambda a: f"{a['tokens_mean']:,.0f}", min)
    row("Cost per question at list price", "cost_mean_usd",
        lambda a: f"${a['cost_mean_usd']:.4f}" + (" (est.)" if a["cost_estimated"] else ""), min)

    pairs = comparison["comparisons"]
    lines += ["", f"| Accuracy difference | Points | 95% confidence interval | p-value | p-value, corrected for {len(pairs)} "
              "comparisons | Clear difference? |", "|---|---|---|---|---|---|"]
    for c in pairs:
        low, high = c["ci95"]
        lines.append(f"| {c['label']} | {100 * c['difference']:+.1f} | {100 * low:+.1f} to {100 * high:+.1f} | "
                     f"{c['p']:.3f} | {c['p_holm']:.2f} | {'Yes' if c['clear'] else 'No'} |")
    return lines


def second_judge_section(result) -> list[str]:
    """The offline runs as graded by each judge, and how far the judges agree, from eval/second_judge.py."""
    lines = ["| Judge | v1 fully correct | v2 fully correct | Difference | 95% confidence interval | p-value |",
             "|---|---|---|---|---|---|"]
    for judge, r in result["judges"].items():
        low, high = r["ci95"]
        lines.append(f"| {judge.split('/')[-1]} | {r['v1-ollama']:.1%} | {r['v2-ollama']:.1%} | "
                     f"{100 * r['difference']:+.1f} points | {100 * low:+.1f} to {100 * high:+.1f} | {r['p']:.3f} |")
    return lines + ["", f"The two judges agree on {result['agreement']:.1%} of the {result['answers']} answers "
                        f"({result['questions']} questions, two pipelines). Cohen's kappa is {result['kappa']:.2f}."]


def difference(d: dict) -> str:
    low, high = d["ci95"]
    return f"{100 * d['difference']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def is_clear(change: dict) -> bool:
    """Unlikely to be chance: by the exact test for right or wrong, by the interval for the share of the evidence."""
    return change["p"] < 0.05 if "p" in change else change["ci95"][0] > 0 or change["ci95"][1] < 0


def wait_change(speed: dict) -> dict:
    """Did more questions get slower than faster? The exact test for right or wrong answers also fits seconds."""
    waits = {v: {r["id"]: r["first_sentence_s"] for r in speed["rows"] if r["version"] == v} for v in ("before", "now")}
    return mcnemar_exact(waits["now"], waits["before"])


def new_questions_section(modes: list[dict]) -> list[str]:
    """The locked test on everyday questions in full: until December 2026 against now, mode by mode."""
    if not modes:
        return []
    lines = ["| Metric | Until December 2026 | Now | Change in points (95% interval) |", "|---|---|---|---|"]

    def row(label, old, new, fmt=pct, change=None, best=max, clear=False):
        cells = [f"**{fmt(v)}**" if (is_clear(change) if change else clear) and v == best(old, new) else fmt(v) for v in (old, new)]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {difference(change) if change else ''} |")

    for m in modes:
        label, (before, given, four), changes = m["label"], m["evidence"]["rows"][:3], m["evidence"]["comparisons"]
        (old, new), c = m["result"]["runs"], next(iter(m["result"]["comparisons"].values()))
        row(f"{label}: needed evidence in the four best passages", before["evidence"], four["evidence"],
            change=changes[f"{four['run']} - {before['run']}"])
        row(f"{label}: needed evidence in all the passages the model gets ({before['passages']} then, {given['passages']} now)",
            before["evidence"], given["evidence"], change=changes[f"{given['run']} - {before['run']}"])
        row(f"{label}: right answer or right refusal", old["overall"], new["overall"], change=c["overall"])
        row(f"{label}: answerable questions fully correct", old["right"], new["right"], change=c["answerable"])
        for kind, asks in KINDS.items():
            row(f"{label}: the same, if the question asks {asks} ({c[kind]['n']})", old[kind], new[kind], change=c[kind])
        row(f"{label}: answers that contradict the Code", old["wrong"], new["wrong"], change=c["wrong"], best=min)
        row(f"{label}: citations that lead to the needed evidence, in the answers that cite", old["cited"], new["cited"])
        row(f"{label}: answerable questions wrongly declined", old["false_refusal"], new["false_refusal"], change=c["declined"], best=min)
        row(f"{label}: out-of-scope questions declined", old["oos_refusal"], new["oos_refusal"], change=c["out_of_scope"])
        if m["speed"]:
            old, new = m["speed"]["medians"]["before"], m["speed"]["medians"]["now"]
            row(f"{label}: first spoken sentence (median, {m['speed']['questions']} practice questions in conversations)",
                old["first_sentence_s"], new["first_sentence_s"], secs, best=min, clear=is_clear(wait_change(m["speed"])))
    return lines + ["", f"{BOLD} The citations were not tested."]


def summary_section(modes: list[dict]) -> list[str]:
    """The same test in short, for the README: both modes side by side, bold only where the difference is clear."""
    if not modes:
        return []
    total, answerable = modes[0]["result"]["runs"][0]["n"], modes[0]["evidence"]["questions"]
    tests = [next(iter(m["result"]["comparisons"].values())) for m in modes]
    lines = [f"**Everyday questions**: {total} test questions ({answerable} answerable, {total - answerable} out of scope).", "",
             "| Metric | " + " | ".join(f"{m['label']}, {when}" for m in modes for when in ("before", "now")) + " |",
             "|---|" + "---|---|" * len(modes)]

    def row(label, pairs, clear, fmt=pct, best=max):
        cells = [f"**{fmt(v)}**" if sure and v == best(pair) else fmt(v) for pair, sure in zip(pairs, clear) for v in pair]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    def answers(label, key, test, best=max):
        row(label, [[run[key] for run in m["result"]["runs"]] for m in modes], [is_clear(t[test]) for t in tests], best=best)

    answers("Right answer or right refusal", "overall", "overall")
    answers("Answerable questions fully correct", "right", "answerable")
    for kind, asks in KINDS.items():
        answers(f"The same, if the question asks {asks} ({tests[0][kind]['n']})", kind, kind)
    answers("Answers that contradict the Code", "wrong", "wrong", min)
    answers("Answerable questions wrongly declined", "false_refusal", "declined", min)
    answers("Out-of-scope questions declined", "oos_refusal", "out_of_scope")
    row("Needed text among the passages the model gets", [[r["evidence"] for r in m["evidence"]["rows"][:2]] for m in modes],
        [is_clear(next(iter(m["evidence"]["comparisons"].values()))) for m in modes])
    if all(m["speed"] for m in modes):
        row("First spoken sentence (median)", [[m["speed"]["medians"][v]["first_sentence_s"] for v in ("before", "now")] for m in modes],
            [is_clear(wait_change(m["speed"])) for m in modes], secs, min)
    return lines + ["", BOLD]


STEPS = {"default": "Until December 2026: words and vectors, the re-ranker decides",
         "votes": "The re-ranker gets one vote instead of deciding",
         "words+vectors": "Saved everyday questions added, the re-ranker decides",
         "words+vectors+votes": "Saved questions, the re-ranker gets one vote",
         "rewrite+words+vectors+votes": "Saved questions and the question as a rule, the re-ranker gets one vote (in the locked test)",
         "rewrite+words+vectors+plain": "Saved questions and the question as a rule, no re-ranker (now)"}


def search_steps_table(practice) -> list[str]:
    """What each change to the search did on the practice questions, from eval/search_experiments.py."""
    rows = {r["config"]: r for r in practice["rows"]}
    lines = ["| Search | Needed evidence in the top 4 | In the top 8 | Change in the top 4, in points (95% interval) |",
             "|---|---|---|---|"]
    for name, label in STEPS.items():
        r = rows[name]
        cells = [label, pct(r["recall@4"]), pct(r["recall@8"])]
        if label.endswith("(now)"):
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + f" | {difference(r['vs_default']) if 'vs_default' in r else ''} |")
    return lines


def conversation_table(report) -> list[str]:
    """Practice questions inside a conversation, from eval/conversation_eval.py."""
    kinds = {"About something new": "new questions", "Follow-up": "follow-ups"}
    lines = ["| Offline, practice questions | Needed evidence in the 8 passages | Fully correct | Contradicts the Code |", "|---|---|---|---|"]
    return lines + [f"| {r['n']} {kinds[r['kind']]}: {r['handling'][0].lower()}{r['handling'][1:]} | {pct(r['found'])} | {pct(r['right'])} | "
                    f"{pct(r['wrong'])} |" for r in report["handlings"]]


def reading_table(modes: list[tuple[str, dict]]) -> list[str]:
    """What readers found in the answers that count as right, from eval/close_reading.py."""
    lines = [f"| Answerable test questions ({modes[0][1]['questions']}) | Until December 2026 | Now |", "|---|---|---|"] if modes else []
    for mode, saved in modes:
        before, now = saved["versions"]["before"], saved["versions"]["now"]
        for key, label in (("right", "right by the judge's points"), ("sound", "of these, nothing misleading found"),
                           ("misleading", "of these, right but misleading"), ("wrong", "of these, wrong after all")):
            cells = [f"{v[key]} ({v[key] / saved['questions']:.1%})" if key in ("right", "sound") else str(v[key]) for v in (before, now)]
            lines.append(f"| {mode}: {label} | {cells[0]} | {cells[1]} |")
    return lines


def two_judges_table(second) -> list[str]:
    """The offline test on everyday questions as each of the two judges sees it, from eval/point_judge.py."""
    lines = ["| Judge | Right until December 2026 | Right now | Change in points (95% interval) | p-value |", "|---|---|---|---|---|"]
    for result in (load("new_questions/final_offline.json"), second):
        (old, new), d = result["runs"], next(iter(result["comparisons"].values()))["overall"]
        p = "< 0.001" if d["p"] < 0.001 else f"{d['p']:.3f}"
        lines.append(f"| {result['judge'].split('/')[-1]} | {pct(old['overall'])} | {pct(new['overall'])} | {difference(d)} | {p} |")
    a = second["agreement"]
    return lines + ["", f"The two judges agree on {a['agree']:.1%} of the {a['answers']} answers. Cohen's kappa is {a['kappa']:.2f}."]


def replace_block(text: str, tag: str, lines: list[str]) -> str:
    start, end = f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"
    if start not in text or not lines:
        return text
    block = start + "\n" + "\n".join(lines) + "\n" + end
    return re.sub(re.escape(start) + ".*?" + re.escape(end), lambda _: block, text, flags=re.S)


def tables() -> dict[str, list[str]]:
    latency, listening = load("latency_dev.json"), load("listening_test.json")
    e2e = with_side_by_side_latency(load("e2e_test.json"), latency)
    modes = [{"label": label, **{key: load(f"new_questions/{name}.json") for key, name in files.items()}} for label, files in MODES.items()]
    modes = [m for m in modes if m["result"]]
    first_set = [*retrieval_section(load("retrieval_test.json")), "", *answers_section(e2e, latency)]
    blocks = {"SUMMARY": summary_section(modes), "NEW": new_questions_section(modes),
              "RESULTS": first_set, "LISTENING": listening_section(listening, e2e)}
    readings = [(label, load(f"new_questions/close_reading_{name}.json")) for label, name in (("Default mode", "default"), ("Offline", "offline"))]
    blocks["READING"] = reading_table([r for r in readings if r[1]])
    for tag, table, name in (("ABLATION", ablation_table, "retrieval_test"), ("ARMS", arms_section, "comparison_test"),
                             ("JUDGES", second_judge_section, "second_judge"), ("STEPS", search_steps_table, "new_questions/search_practice"),
                             ("CONVERSATION", conversation_table, "new_questions/conversation"),
                             ("JUDGES2", two_judges_table, "new_questions/final_offline_second_judge"), ("STAIR", stair_table, "stair_test_gpt-oss-20b")):
        saved = load(f"{name}.json")
        blocks[tag] = table(saved) if saved else []
    return blocks


def filled(text: str) -> str:
    for tag, lines in tables().items():
        text = replace_block(text, tag, lines)
    return text


if __name__ == "__main__":
    for page in PAGES:
        page.write_text(filled(page.read_text()))
