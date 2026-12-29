"""Does the result depend on the judge? A second judge, from another model family, grades the offline runs again.

    python eval/second_judge.py grade       # cached; rerun to continue after a daily limit
    python eval/second_judge.py report

The offline runs (v1 and v2) are answered by a small Qwen model and graded by a larger Qwen model, which could
favour its own family. gpt-oss-20b grades the same answers to the answerable questions with the same prompt.
Questions go in one fixed random order, both runs at each step, so wherever a daily limit stops the grading, the
two runs have been graded on the same random sample. Writes eval/results/second_judge.json and .md.
"""

import argparse
import json
import random

from common import RESULTS, load_questions, markdown_table, mean
from compare_arms import mcnemar_exact, outcome, paired_bootstrap
from e2e_eval import E2E, Throttle, append_jsonl, ask_judge, judge_prompt, load_jsonl
from openai import RateLimitError

from echosight.config import LLMConfig
from echosight.llm import LLM

RUNS = ("v1-ollama", "v2-ollama")
MODEL = "openai/gpt-oss-20b"
SEED = 0


def grading_order(items: list[dict]) -> list[tuple[str, dict]]:
    """(run, question) for every answer to grade: questions shuffled once, both runs at each question."""
    items = sorted((q for q in items if q["type"] != "out_of_scope"), key=lambda q: q["id"])
    random.Random(SEED).shuffle(items)
    return [(run, q) for q in items for run in RUNS]


def verdict_path(run: str):
    return E2E / f"{run}.second.judge.jsonl"


def grade(limit: int | None, tpm: int) -> None:
    llm = LLM(LLMConfig.from_env("groq", MODEL))
    answers = {run: load_jsonl(E2E / f"{run}.jsonl") for run in RUNS}
    done = {run: load_jsonl(verdict_path(run)) for run in RUNS}
    todo = [(run, q) for run, q in grading_order(load_questions("test")) if q["id"] not in done[run]][:limit]
    throttle, skipped = Throttle(tpm), 0
    print(f"{llm.name}: {len(todo)} answers to grade ({sum(map(len, done.values()))} cached)", flush=True)
    for i, (run, q) in enumerate(todo, 1):
        prompt = judge_prompt(q, answers[run][q["id"]])
        throttle.wait(expected=len(prompt) // 3)
        verdict, tokens = ask_judge(llm, prompt)
        throttle.record(tokens)
        if not verdict:                 # not saved, so the next run asks again
            skipped += 1
            print(f"  [{i}/{len(todo)}] {run} {q['id']} no valid verdict", flush=True)
            continue
        append_jsonl(verdict_path(run), {"id": q["id"], "judge": llm.name, **verdict})
        print(f"  [{i}/{len(todo)}] {run} {q['id']} declined={verdict['declined']} correct={verdict['correct']}",
              flush=True)
    if skipped:
        raise SystemExit(f"{skipped} answers got no valid verdict: run the command again")


def cohen_kappa(pairs: list[tuple[int, int]]) -> float:
    """Agreement of two judges on yes/no grades beyond what chance would give (1 = full, 0 = chance level)."""
    observed = mean(a == b for a, b in pairs)
    yes_a, yes_b = mean(a for a, _ in pairs), mean(b for _, b in pairs)
    chance = yes_a * yes_b + (1 - yes_a) * (1 - yes_b)
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)


def compare(items: list[dict], verdicts: dict[str, dict[str, dict]]) -> dict:
    """verdicts[judge][run] holds that judge's verdicts. Uses the questions both judges graded in both runs."""
    items = [q for q in items if q["type"] != "out_of_scope"
             and all(q["id"] in by_run[run] for by_run in verdicts.values() for run in RUNS)]
    graded = {judge: {run: {q["id"]: outcome(by_run[run][q["id"]], q) for q in items} for run in RUNS}
              for judge, by_run in verdicts.items()}
    first, second = graded.values()
    pairs = [(first[run][q["id"]], second[run][q["id"]]) for run in RUNS for q in items]
    old, new = RUNS
    return {"questions": len(items), "answers": len(pairs),
            "agreement": mean(a == b for a, b in pairs), "kappa": cohen_kappa(pairs),
            "only_first_says_correct": sum(a > b for a, b in pairs),
            "only_second_says_correct": sum(b > a for a, b in pairs),
            "judges": {judge: {**{run: mean(by_run[run].values()) for run in RUNS},
                               **paired_bootstrap(by_run[new], by_run[old]), **mcnemar_exact(by_run[new], by_run[old])}
                       for judge, by_run in graded.items()}}


def report() -> None:
    by_file = [{run: load_jsonl(E2E / f"{run}.judge.jsonl") for run in RUNS},
               {run: load_jsonl(verdict_path(run)) for run in RUNS}]
    missing = sum(q["id"] not in by_file[0][run] for run, q in grading_order(load_questions("test")))
    if missing:     # the first judge goes in file order, so its first questions are not a random sample
        raise SystemExit(f"The first judge still has {missing} answers to grade (eval/e2e_eval.py judge)")
    verdicts = {next(iter(v[RUNS[0]].values()))["judge"]: v for v in by_file}
    result = compare(load_questions("test"), verdicts)
    rows = [{"judge": judge, "v1": r["v1-ollama"], "v2": r["v2-ollama"],
             "gap": f"{r['difference']:+.1%} [{r['ci95'][0]:+.1%}, {r['ci95'][1]:+.1%}]", "p": f"{r['p']:.3f}"}
            for judge, r in result["judges"].items()]
    text = markdown_table(rows, [("judge", "Judge"), ("v1", "v1 fully correct"), ("v2", "v2 fully correct"),
                                 ("gap", "Difference, 95% CI"), ("p", "McNemar p")])
    text += (f"\n\nThe judges agree on {result['agreement']:.1%} of {result['answers']} answers "
             f"({result['questions']} questions, two runs), Cohen's kappa {result['kappa']:.2f}. "
             f"Only the first judge calls {result['only_first_says_correct']} answers fully correct, only the second "
             f"{result['only_second_says_correct']}.\n")
    (RESULTS / "second_judge.json").write_text(json.dumps(result, indent=2))
    (RESULTS / "second_judge.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["grade", "report"])
    parser.add_argument("--limit", type=int, help="grade at most this many answers")
    parser.add_argument("--tpm", type=int, default=7000)
    args = parser.parse_args()
    try:
        grade(args.limit, args.tpm) if args.command == "grade" else report()
    except RateLimitError as error:
        raise SystemExit(f"Rate limit reached ({error.message}). Verdicts are saved: run the same command later "
                         "to continue, or set ECHO_RATE_LIMIT_WAIT=1 to wait it out.") from None


if __name__ == "__main__":
    main()
