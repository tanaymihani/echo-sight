"""How long the listener waits, before and after December 2026: the whole app, both versions on the same questions.

    python eval/latency_versions.py --provider ollama        # about 4 minutes on a laptop that is otherwise idle

Eight practice questions, one after another, the version that goes first alternating, search models warm, and the
local model reloaded between questions so its memory never fills up. Writes
eval/results/new_questions/latency_<provider>.json.
"""

import argparse
import json
import time

from common import NEW_RESULTS, load_questions, percentile
from e2e_eval import first_sentence_timer, refresh_local_model

from echosight.config import FIRST_SEARCH, LLMConfig
from echosight.llm import LLM
from echosight.rag import EchoSight
from echosight.retrieval import Retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args()
    llm = LLM(LLMConfig.from_env(args.provider))
    versions = {"before": EchoSight(Retriever(FIRST_SEARCH), llm), "now": EchoSight(Retriever(), llm)}
    questions, rows = load_questions("dev2", answerable=True)[: args.n], []
    for app in versions.values():
        app.retriever.search("warm up the search models")
    for i, q in enumerate(questions):
        if args.provider == "ollama" and i % 2 == 0:
            refresh_local_model(llm)
        for name in sorted(versions, reverse=i % 2 == 1):
            waited, start = llm.waited_s, time.perf_counter()
            stream, first = first_sentence_timer(start)
            answer = versions[name].ask(q["question"], on_text=stream.feed)
            total = time.perf_counter() - start
            stream.flush()
            waited = llm.waited_s - waited
            t = answer.timings
            rows.append({"version": name, "id": q["id"], "first_sentence_s": (first["first"] or total) - waited, "total_s": total - waited,
                         "rewrite_s": t.get("rewrite_s", 0.0), "search_s": t["retrieval_s"], "tokens": answer.tokens})
            print(f"  {q['id']} {name:6s} first sentence {rows[-1]['first_sentence_s']:5.1f} s, all {rows[-1]['total_s']:5.1f} s", flush=True)
    summary = {name: {key: percentile([r[key] for r in rows if r["version"] == name], 50)
                      for key in ("first_sentence_s", "total_s", "rewrite_s", "search_s", "tokens")} for name in versions}
    (NEW_RESULTS / f"latency_{args.provider}.json").write_text(
        json.dumps({"model": llm.name, "questions": len(questions), "medians": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
