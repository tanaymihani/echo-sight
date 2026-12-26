"""End-to-end evaluation: answer correctness, refusals, citations and latency.

    python eval/e2e_eval.py generate --system v2 --provider groq      # answers are cached
    python eval/e2e_eval.py generate --system v1 --provider ollama
    python eval/e2e_eval.py judge --run v2-groq --faithfulness        # LLM-as-judge, cached
    python eval/e2e_eval.py report                                     # summary table

Runs are stored in eval/results/e2e/<run>.jsonl, judgements next to them.
"""

import argparse
from dataclasses import replace
import hashlib
import json
import re
import time
from collections import deque

from common import RESULTS, covers, is_relevant, load_questions, markdown_table, mean, percentile
from openai import RateLimitError

from echosight.agent import Agent
from echosight.config import FIRST_SEARCH, LLMConfig
from echosight.graph_agent import GraphAgent, trace_line
from echosight.llm import LLM, LOCAL_REFRESH_EVERY
from echosight.prompts import SYSTEM_PROMPT
from echosight.rag import EchoSight, cited_numbers, is_refusal, is_standard_refusal
from echosight.retrieval import Retriever
from echosight.voice import SentenceStream
from eval import v1_baseline

E2E = RESULTS / "e2e"
# A different model family from the answering model (gpt-oss), to avoid self-preference.
JUDGE_MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"]

JUDGE_PROMPT = """You are grading an assistant that answers questions about Northeastern University's \
Code of Student Conduct.

Question: {question}
Reference answer, written from the Code: {reference}
{passages}Assistant's answer: {answer}

Reply with a JSON object with these keys:
"declined": true if the assistant said it could not find or could not answer the question, false if it gave an answer.
"correct": 2 if the answer agrees with the reference and covers its main point, 1 if it is partly right or misses an \
important detail, 0 if it is wrong, contradicts the reference, or declined. Extra correct detail is fine.
{faithful_key}"reason": one short sentence explaining the grade."""

FAITHFUL_KEY = ('"faithful": true if every claim in the answer is supported by the passages above, '
                'false if it states anything the passages do not support.\n')
NO_ANSWER = "None. The Code of Student Conduct does not answer this question, so the right response is to say so."


class Throttle:
    """Stays under a tokens-per-minute budget using the actual token counts of recent calls."""

    def __init__(self, tpm: int | None):
        self.tpm, self.calls = tpm, deque()

    def wait(self, expected: int) -> None:
        while self.tpm:
            now = time.time()
            while self.calls and now - self.calls[0][0] > 60:
                self.calls.popleft()
            if sum(t for _, t in self.calls) + expected <= self.tpm:
                return
            time.sleep(1)

    def record(self, tokens: int) -> None:
        self.calls.append((time.time(), tokens))


def run_name(system: str, provider: str, model: str | None) -> str:
    name = f"{system}-{provider}"
    return name if not model else f"{name}-{model.split('/')[-1]}"


def load_jsonl(path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["id"]: row for row in rows}


def append_jsonl(path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_sentence_timer(start: float):
    state = {"first": None}

    def emit(_sentence):
        if state["first"] is None:
            state["first"] = time.perf_counter() - start

    return SentenceStream(emit), state


def refresh_local_model(llm: LLM) -> None:
    """Free Ollama's memory and warm the model up again, between questions so it never counts as latency."""
    llm.free_prompt_cache()
    llm.chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Ready?"}], max_tokens=1)
    llm.calls = 0


def generate(args) -> None:
    llm = LLM(LLMConfig.from_env(args.provider, args.model))
    name = run_name(args.system, args.provider, args.model)
    path = E2E / f"{name}.jsonl"
    done = load_jsonl(path)
    items = [q for q in load_questions(args.split) if q["id"] not in done][: args.limit]
    throttle = Throttle(args.tpm if args.provider != "ollama" else None)
    expected = {"agent": 4500, "graph": 4500}.get(args.system, 1500)
    trace_path = E2E / f"{name}.trace.jsonl"
    print(f"{name}: {llm.name}, {len(items)} questions to answer ({len(done)} cached)")

    if args.system == "v2":
        assistant = EchoSight(Retriever(FIRST_SEARCH), llm)
    elif args.system == "onestep":   # one LLM call over the top-k hybrid (BM25 + dense, RRF) passages, no reranker
        assistant = EchoSight(Retriever(replace(FIRST_SEARCH, reranker=None)), llm)
    elif args.system == "agent":
        assistant = Agent(Retriever(FIRST_SEARCH), llm)
    elif args.system == "graph":
        assistant = GraphAgent(Retriever(FIRST_SEARCH), llm)
    else:
        v1 = v1_baseline.V1Retriever()
    for i, item in enumerate(items, 1):
        if args.provider == "ollama" and (i == 1 or llm.calls >= LOCAL_REFRESH_EVERY):
            refresh_local_model(llm)
        throttle.wait(expected=expected)
        waited_before = getattr(llm, "waited_s", 0.0)
        start = time.perf_counter()
        stream, first = first_sentence_timer(start)
        if args.system in ("v2", "onestep", "agent", "graph"):
            answer = assistant.ask(item["question"], on_text=stream.feed)
            row = {"text": answer.text, "refused": answer.refused, "gated": answer.gated,
                   "passages": [h.chunk.text for h in answer.hits],
                   "sections": [h.chunk.breadcrumb for h in answer.hits],
                   "top_score": max((h.score for h in answer.hits), default=None),
                   "cited": [answer.hits.index(h) for h in answer.cited],
                   "timings": answer.timings, "tokens": answer.tokens,
                   "prompt_tokens": answer.prompt_tokens, "completion_tokens": answer.completion_tokens,
                   "tool_calls": getattr(answer, "tool_calls", None)}
            graph = getattr(answer, "graph", None)
            if graph:
                row["graph"] = {k: graph[k] for k in ("iterations", "cap", "abstained", "first_draft", "verdicts")}
                append_jsonl(trace_path, trace_line(item["id"], item["question"], answer))
        else:
            docs = v1.search(item["question"], 8)
            retrieval_s = time.perf_counter() - start
            completion = llm.chat(v1_baseline.messages(item["question"], docs), on_text=stream.feed)
            row = {"text": completion.text, "refused": None, "gated": False,
                   "passages": [d["text"] for d in docs], "sections": [d["section"] for d in docs],
                   "timings": {"retrieval_s": retrieval_s, "ttft_s": completion.ttft_s,
                               "llm_s": completion.total_s, "total_s": time.perf_counter() - start},
                   "tokens": completion.prompt_tokens + completion.completion_tokens,
                   "prompt_tokens": completion.prompt_tokens, "completion_tokens": completion.completion_tokens}
        stream.flush()
        row["timings"]["first_sentence_s"] = first["first"]
        waited = getattr(llm, "waited_s", 0.0) - waited_before
        if waited:   # time spent waiting for free-tier quota is not latency
            for key in ("total_s", "first_sentence_s", "ttft_s", "llm_s"):
                if row["timings"].get(key) is not None:
                    row["timings"][key] = max(row["timings"][key] - waited, 0.0)
            row["rate_limit_wait_s"] = waited
        throttle.record(row["tokens"])
        append_jsonl(path, {"id": item["id"], "model": llm.name, **row})
        print(f"  [{i}/{len(items)}] {item['id']} {row['timings']['total_s']:.1f}s "
              f"{'REFUSED ' if row['refused'] else ''}{row['text'][:90]!r}", flush=True)


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0)) if match else {}


def judge_prompt(item: dict, row: dict, faithfulness: bool = False) -> str:
    passages = ""
    if faithfulness:
        passages = "Passages the assistant was given:\n" + "\n\n".join(
            f"[{n}] {p}" for n, p in enumerate(row["passages"], 1)) + "\n\n"
    return JUDGE_PROMPT.format(
        question=item["question"], reference=item.get("answer") or NO_ANSWER, passages=passages,
        answer=row["text"], faithful_key=FAITHFUL_KEY if faithfulness else "")


def ask_judge(llm: LLM, prompt: str) -> tuple[dict, int]:
    """The verdict and the tokens it took. Malformed verdicts are asked for again, with some randomness;
    after three of them the verdict is empty."""
    tokens = 0
    for attempt in range(3):
        completion = llm.chat([{"role": "user", "content": prompt}], max_tokens=600,
                              temperature=0 if attempt == 0 else 0.5, json_mode=True)
        tokens += completion.prompt_tokens + completion.completion_tokens
        try:
            verdict = parse_json(completion.text)
        except json.JSONDecodeError:
            verdict = {}
        if "declined" in verdict and "correct" in verdict:
            return verdict, tokens
    return {}, tokens


def pick_judge(provider: str) -> str:
    """First preferred judge model the provider currently serves (preview models come and go)."""
    try:
        llm = LLM(LLMConfig.from_env(provider, JUDGE_MODELS[0]))
        available = {m.id for m in llm.client.models.list()}
    except Exception:
        return JUDGE_MODELS[0]
    return next((m for m in JUDGE_MODELS if m in available), JUDGE_MODELS[0])


def judge(args) -> None:
    provider = args.judge_provider
    llm = LLM(LLMConfig.from_env(provider, args.judge_model or pick_judge(provider)))
    answers = load_jsonl(E2E / f"{args.run}.jsonl")
    path = E2E / f"{args.run}.judge.jsonl"
    if args.first_drafts:   # graph only: grade the first draft of every question the verifier sent back
        answers = {i: {**a, "text": a["graph"]["first_draft"]} for i, a in answers.items()
                   if a.get("graph", {}).get("iterations", 0) >= 1}
        path = E2E / f"{args.run}.firstdraft.judge.jsonl"
    done = load_jsonl(path)
    questions = {q["id"]: q for q in load_questions()}
    throttle = Throttle(args.tpm)
    todo = [a for a in answers.values() if a["id"] not in done]
    todo.sort(key=lambda a: is_standard_refusal(a["text"]))     # last, so a run cut short lacks the clearest ones
    print(f"Judging {len(todo)} answers from {args.run} with {llm.name}", flush=True)
    malformed = 0
    for i, row in enumerate(todo, 1):
        prompt = judge_prompt(questions[row["id"]], row, args.faithfulness)
        throttle.wait(expected=len(prompt) // 3)
        verdict, tokens = ask_judge(llm, prompt)
        throttle.record(tokens)
        if not verdict:      # not saved, because a missing grade would count as a wrong answer: a rerun asks again
            malformed += 1
            print(f"  [{i}/{len(todo)}] {row['id']} no valid verdict", flush=True)
            continue
        key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
        append_jsonl(path, {"id": row["id"], "judge": llm.name, "prompt_hash": key, **verdict})
        print(f"  [{i}/{len(todo)}] {row['id']} declined={verdict.get('declined')} "
              f"correct={verdict.get('correct')} faithful={verdict.get('faithful')}", flush=True)
    if malformed:
        raise SystemExit(f"{malformed} answers got no valid verdict: run the same command again")


def saved_runs() -> list[str]:
    """Names of the runs with saved answers. Verdict and trace files sit next to them and are not runs."""
    return sorted(p.stem for p in E2E.glob("*.jsonl") if not p.stem.endswith((".judge", ".trace")))


def summarize(run: str, split: str) -> dict | None:
    answers = load_jsonl(E2E / f"{run}.jsonl")
    verdicts = load_jsonl(E2E / f"{run}.judge.jsonl")
    items = [q for q in load_questions(split) if q["id"] in answers]
    if not items:
        return None
    answerable = [q for q in items if q["type"] != "out_of_scope"]
    unanswerable = [q for q in items if q["type"] == "out_of_scope"]
    judged = all(q["id"] in verdicts for q in items)

    def declined(q):
        verdict = verdicts[q["id"]]
        return bool(verdict["declined"]) if "declined" in verdict else is_refusal(answers[q["id"]]["text"])

    row = {"run": run, "model": answers[items[0]["id"]]["model"], "n": len(items),
           "n_answerable": len(answerable), "n_out_of_scope": len(unanswerable)}
    if judged:
        row["judge"] = verdicts[items[0]["id"]].get("judge")
        scores = [int(verdicts[q["id"]].get("correct", 0)) for q in answerable]
        row["correct"] = mean(s == 2 for s in scores)
        row["lenient"] = mean(s >= 1 for s in scores)
        row["overall"] = (sum(s == 2 for s in scores) + sum(declined(q) for q in unanswerable)) / len(items)
        faithful = [verdicts[q["id"]]["faithful"] for q in answerable
                    if "faithful" in verdicts[q["id"]] and not declined(q)]
        if faithful:
            row["faithful"] = mean(bool(f) for f in faithful)
        # Models also decline in their own words, so only the judge can count refusals.
        row["false_refusal"] = mean(declined(q) for q in answerable)
        row["correct_refusal"] = mean(declined(q) for q in unanswerable)
    gated = [answers[q["id"]]["gated"] for q in unanswerable]
    row["gated_oos"] = mean(gated)
    def cited(a):   # re-derived from the text so every run is parsed the same way
        return [n - 1 for n in cited_numbers(a["text"]) if 0 < n <= len(a["passages"])]

    cited_rows = [(q, answers[q["id"]]) for q in answerable if answers[q["id"]]["refused"] is not None
                  and cited(answers[q["id"]])]
    if cited_rows:
        row["citation_hit"] = mean(any(is_relevant(a["passages"][c], q) for c in cited(a))
                                   for q, a in cited_rows)
        row["cited_share"] = len(cited_rows) / len(answerable)
    llm_calls = [answers[q["id"]] for q in items if not answers[q["id"]]["gated"]]
    total = [answers[q["id"]]["timings"]["total_s"] for q in items]
    first = [answers[q["id"]]["timings"]["first_sentence_s"] for q in items
             if answers[q["id"]]["timings"].get("first_sentence_s")]
    # A run that kept waiting for daily limits has inflated times (see latency_eval.py), so it reports none.
    if mean((answers[q["id"]].get("rate_limit_wait_s") or 0) > 60 for q in items) < 0.1:
        row["p50_s"], row["p95_s"] = percentile(total, 50), percentile(total, 95)
        row["first_sentence_p50_s"] = percentile(first, 50)
        row["ttft_p50_s"] = percentile([a["timings"]["ttft_s"] for a in llm_calls if a["timings"].get("ttft_s")], 50)
        row["retrieval_p50_s"] = percentile([answers[q["id"]]["timings"]["retrieval_s"] for q in items
                                             if answers[q["id"]]["timings"].get("retrieval_s") is not None], 50)
    row["tokens"] = mean(a["tokens"] for a in llm_calls)
    row["by_type"] = {}
    if judged:
        for kind in sorted({q["type"] for q in answerable}):
            group = [q for q in answerable if q["type"] == kind]
            row["by_type"][kind] = mean(int(verdicts[q["id"]].get("correct", 0)) == 2 for q in group)
    # Per-question share of required evidence in the context, averaged (same as retrieval recall@k).
    row["evidence_in_context"] = mean(
        mean(any(covers(p, g) for p in answers[q["id"]]["passages"]) for g in q["evidence"])
        for q in answerable)
    return row


def report(args) -> None:
    rows = [r for r in (summarize(run, args.split) for run in saved_runs()) if r]
    (RESULTS / f"e2e_{args.split}.json").write_text(json.dumps(rows, indent=2))
    table = markdown_table(rows, [
        ("run", "System"), ("model", "LLM"), ("overall", "Overall accuracy"), ("correct", "Answer accuracy"),
        ("faithful", "Faithfulness"), ("citation_hit", "Citation accuracy"),
        ("correct_refusal", "OOS refusal rate"), ("false_refusal", "False refusals"),
        ("first_sentence_p50_s", "First sentence p50 (s)"), ("p50_s", "Total p50 (s)"),
        ("p95_s", "Total p95 (s)")])
    (RESULTS / f"e2e_{args.split}.md").write_text(
        table + "\n\nNo accuracy: the run is not fully graded yet. No times: the run waited on daily limits, which "
        "inflates them; latency_dev.json has the side-by-side timing.\n")
    print(table)
    for r in rows:
        print(r["run"], {k: round(v, 3) for k, v in r["by_type"].items()},
              f"evidence in context {r['evidence_in_context']:.1%}", f"tokens/q {r['tokens']:.0f}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--system", choices=["v1", "v2", "onestep", "agent", "graph"], default="v2")
    g.add_argument("--provider", default="groq")
    g.add_argument("--model")
    g.add_argument("--split", default="test")
    g.add_argument("--tpm", type=int, default=7000, help="tokens-per-minute budget for hosted APIs")
    g.add_argument("--limit", type=int, help="answer at most this many new questions")
    j = sub.add_parser("judge")
    j.add_argument("--run", required=True)
    j.add_argument("--judge-provider", default="groq")
    j.add_argument("--judge-model", help=f"default: first available of {JUDGE_MODELS}")
    j.add_argument("--faithfulness", action="store_true", help="also check every claim against the passages")
    j.add_argument("--first-drafts", action="store_true",
                   help="graph runs: judge the first draft of each retried question (did the retry change the outcome?)")
    j.add_argument("--tpm", type=int, default=7000)
    r = sub.add_parser("report")
    r.add_argument("--split", default="test")
    args = parser.parse_args()
    E2E.mkdir(parents=True, exist_ok=True)
    try:
        {"generate": generate, "judge": judge, "report": report}[args.command](args)
    except RateLimitError as error:
        raise SystemExit(f"Rate limit reached ({error.message}). Progress is cached: rerun the same "
                         "command later to continue.") from None


if __name__ == "__main__":
    main()
