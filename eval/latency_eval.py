"""Time the four answer modes side by side: same questions, same session, search models warm.

    python eval/latency_eval.py          # about 60 Groq requests and 10 minutes; resumes if stopped

The accuracy runs can't be compared on speed. On the free tier they waited up to 14 minutes between questions,
long enough for a laptop to move the local search models out of memory, so the next search took over a second
instead of a fraction of one. Here every mode answers the same 8 dev questions one after another. The order of
the modes rotates, so no mode always goes first, and waits for rate limits are left out.
Writes eval/results/latency_dev.json, which compare_arms.py and update_readme.py use.
"""

import json
import os
import random
import time
from dataclasses import replace

from common import RESULTS, load_questions, percentile
from e2e_eval import Throttle, first_sentence_timer

from echosight.agent import Agent
from echosight.config import FIRST_SEARCH, LLMConfig
from echosight.graph_agent import GraphAgent
from echosight.llm import LLM
from echosight.rag import EchoSight
from echosight.retrieval import Retriever

PATH = RESULTS / "latency_dev.json"
MIX = {"direct": 1, "detail": 2, "scenario": 3, "multi": 1, "out_of_scope": 1}     # close to the test split's mix
EXPECTED_TOKENS = {"onestep-groq": 1500, "v2-groq": 1500, "agent-groq": 4500, "graph-groq": 4500}
TPM = 7000


def pick_questions() -> list[dict]:
    rng, dev = random.Random(0), load_questions("dev")
    chosen = [q for kind, n in MIX.items() for q in rng.sample([d for d in dev if d["type"] == kind], n)]
    rng.shuffle(chosen)
    return chosen


def summarize(rows: list[dict]) -> dict:
    modes = {}
    for mode in EXPECTED_TOKENS:
        timed = [r for r in rows if r["mode"] == mode]
        if timed:
            modes[mode] = {"questions": len(timed),
                           **{f"{key}_p50_s": percentile([r[f"{key}_s"] for r in timed], 50)
                              for key in ("total", "first_sentence")}}
    return modes


def main():
    os.environ["ECHO_RATE_LIMIT_WAIT"] = "1"
    llm = LLM(LLMConfig.from_env("groq"))
    llm.client = llm.client.with_options(max_retries=0)      # so every rate-limit wait is counted and left out
    retriever = Retriever(FIRST_SEARCH)
    assistants = {
        "onestep-groq": EchoSight(Retriever(replace(FIRST_SEARCH, reranker=None)), llm),
        "v2-groq": EchoSight(retriever, llm),
        "agent-groq": Agent(retriever, llm),
        "graph-groq": GraphAgent(retriever, llm),
    }
    rows = json.loads(PATH.read_text())["rows"] if PATH.exists() else []
    done = {(r["mode"], r["id"]) for r in rows}
    throttle, modes = Throttle(TPM), list(assistants)
    for i, item in enumerate(pick_questions()):
        for mode in modes[i % 4:] + modes[: i % 4]:
            if (mode, item["id"]) in done:
                continue
            throttle.wait(EXPECTED_TOKENS[mode])
            assistants[mode].retriever.search("warm up the search models")
            waited, start = llm.waited_s, time.perf_counter()
            stream, first = first_sentence_timer(start)
            answer = assistants[mode].ask(item["question"], on_text=stream.feed)
            total = time.perf_counter() - start
            stream.flush()
            waited = llm.waited_s - waited
            throttle.record(answer.tokens)
            rows.append({"mode": mode, "id": item["id"], "type": item["type"], "total_s": total - waited,
                         "first_sentence_s": max((first["first"] or total) - waited, 0.0),
                         "search_s": answer.timings.get("retrieval_s"), "tokens": answer.tokens,
                         "rate_limit_wait_s": waited})
            PATH.write_text(json.dumps({"model": llm.name, "modes": summarize(rows), "rows": rows}, indent=2))
            print(f"{len(rows):2} {item['id']} {mode:13} {total - waited:5.2f} s (waited {waited:.0f} s)", flush=True)
    for mode, result in summarize(rows).items():
        print(f"{mode:13} median {result['total_p50_s']:.2f} s over {result['questions']} questions, "
              f"first sentence {result['first_sentence_p50_s']:.2f} s")


if __name__ == "__main__":
    main()
