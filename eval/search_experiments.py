"""Can search find more of the evidence? One change at a time, chosen on practice questions only.

    python eval/search_experiments.py rewrite --splits dev dev2        # rewritten questions, one model call each, cached
    python eval/search_experiments.py run --splits dev dev2            # every configuration
    python eval/answer_variants.py evidence --split test2 --runs default rewrite.k8 rewrite      # once, at the end

Ideas tried on top of the default search (bge-base + BM25, fused, 20 candidates, MiniLM re-ranker):
- everyday questions saved for each passage (eval/passage_questions.py), in the word index, as vectors, or shown
  to the re-ranker;
- the student's question rewritten as the rule that would settle it, searched next to the original;
- each part of a question that asks several things, searched on its own next to the whole;
- more candidates, and a newer re-ranker.
Writes eval/results/new_questions/search_<splits>.json and .md.
"""

import argparse
import json
import re
import time

import numpy as np
from common import NEW_RESULTS, covers, load_questions, markdown_table, mean, ranking_metrics
from compare_arms import paired_bootstrap

from echosight.config import LLMConfig, RetrievalConfig
from echosight.index import QUERY_PREFIX, embedder, load_chunks, load_sections
from echosight.llm import LLM, LOCAL_REFRESH_EVERY
from echosight.rag import as_rule
from echosight.retrieval import BM25Index, PASSAGE_QUESTIONS, cross_encoder, rrf, text_key, tokenize

MINILM = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GTE = "Alibaba-NLP/gte-reranker-modernbert-base"
QUESTION_WORD = r"(?:who|what|how|when|where|why|which|can|could|do|does|did|is|are|am|will|would|should|may)\b"
NEXT_QUESTION = re.compile(rf"\?\s+(?={QUESTION_WORD})|[?.!,]*\s+(?:and|also)\s+(?:(?:also|then|uh|um)\s+)*(?={QUESTION_WORD})", re.I)


def parts_of(question: str) -> list[str]:
    """The questions inside a question, as in "can I appeal and how long do I have". Empty if it asks only one."""
    parts = [part.strip() for part in NEXT_QUESTION.split(question) if part.strip()]
    return parts if len(parts) > 1 else []


def rewrites_path(provider: str):
    return NEW_RESULTS / f"rewrites_{provider}.json"


def load_rewrites(provider: str = "ollama") -> dict[str, str]:
    path = rewrites_path(provider)
    return {q: r["rule"] for q, r in json.loads(path.read_text()).items()} if path.exists() else {}


def rewrite(splits: list[str], provider: str = "ollama", limit: int | None = None) -> None:
    """Rewrite every question exactly as the app does: one at a time, by the model the app would use."""
    path, llm = rewrites_path(provider), LLM(LLMConfig.from_env(provider)).small()
    saved = json.loads(path.read_text()) if path.exists() else {}
    todo = [q["question"] for split in splits for q in load_questions(split) if q["question"] not in saved][:limit]
    print(f"{llm.name}: {len(todo)} questions to rewrite", flush=True)
    llm.calls = LOCAL_REFRESH_EVERY                       # start from a fresh model
    for i, question in enumerate(todo, 1):
        if llm.calls >= LOCAL_REFRESH_EVERY:
            llm.free_prompt_cache()
        waited, start = llm.waited_s, time.perf_counter()
        rule = as_rule(llm, question)
        seconds = time.perf_counter() - start - (llm.waited_s - waited)
        if rule:
            saved[question] = {"rule": rule, "seconds": round(seconds, 2)}
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
        print(f"  [{i}/{len(todo)}] {seconds:.1f}s {'' if rule else 'no rewrite'}", flush=True)


class Lab:
    """Every ranking an experiment needs, computed once per question."""

    def __init__(self, questions: list[str], rewrites: dict[str, str], embed: str | None = None):
        cfg = RetrievalConfig(embed_model=embed) if embed else RetrievalConfig()
        self.chunks = load_chunks(cfg.chunk_size)
        self.texts = [c.indexed_text() for c in self.chunks]
        saved = json.loads(PASSAGE_QUESTIONS.read_text())["passages"]
        self.saved = [saved[text_key(c)]["questions"] for c in self.chunks]
        words = [saved[text_key(c)]["words"] for c in self.chunks]
        self.owner = np.array([i for i, qs in enumerate(self.saved) for _ in qs])
        self.flat = [q for qs in self.saved for q in qs]
        model, prefix = embedder(cfg.embed_model), QUERY_PREFIX.get(cfg.embed_model, "")
        self.rewrites = rewrites
        asked = list(dict.fromkeys(questions + [rewrites[q] for q in questions if q in rewrites]
                                   + [part for q in questions for part in parts_of(q)]))
        encode = lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=32)
        passages, stored = encode(self.texts), encode(self.flat)
        with_prefix, plain = encode([prefix + q for q in asked]), encode(asked)
        self.sim = dict(zip(asked, with_prefix @ passages.T))
        self.near = dict(zip(asked, plain @ stored.T))          # question to saved question, both without the prefix
        self.words = BM25Index(self.chunks)
        self.words_plus = BM25Index(self.chunks)
        from rank_bm25 import BM25Okapi
        self.words_plus.bm25 = BM25Okapi([tokenize(" ".join([t, *qs, *ws])) for t, qs, ws in zip(self.texts, self.saved, words)])
        self.cache: dict = {}

    def dense(self, q, n=20):
        return list(np.argsort(-self.sim[q], kind="stable")[:n])

    def bm25(self, q, n=20, plus=False):
        return [i for i, _ in (self.words_plus if plus else self.words).search(q, n)]

    def by_question(self, q, n=20):
        best = np.full(len(self.chunks), -1.0)
        np.maximum.at(best, self.owner, self.near[q])
        return list(np.argsort(-best, kind="stable")[:n])

    def closest(self, q, i, k):
        mine = np.where(self.owner == i)[0]
        return [self.flat[j] for j in mine[np.argsort(-self.near[q][mine], kind="stable")[:k]]]

    def rerank(self, q, pool, model=MINILM, show=0, ask=None):
        """Pool ordered by the re-ranker, best first. show = how many of its closest saved questions a passage carries."""
        import torch
        texts = [self.texts[i] + ("\n" + "\n".join(self.closest(q, i, show)) if show else "") for i in pool]
        keys = [(model, ask or q, t) for t in texts]
        missing = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if missing:
            scores = cross_encoder(model).predict([(a, t) for _, a, t in missing], activation_fn=torch.nn.Sigmoid())
            self.cache.update(zip(missing, map(float, scores)))
        return {i: self.cache[k] for i, k in zip(pool, keys)}


def order(scores: dict[int, float]) -> list[int]:
    return [i for i, _ in sorted(scores.items(), key=lambda p: -p[1])]


def search(lab: Lab, name: str, q: str) -> tuple[list[int], float]:
    """The passages a configuration returns, best first, and the top re-ranker score (0 without one).

    The name lists its parts: words, vectors (saved questions in the word index, as vectors), rewrite, split (each part of
    a question on its own), shown (saved questions shown to the re-ranker), 40 (candidates), gte (newer re-ranker), and how
    the final order is made: by the re-ranker alone (the default), "votes" (re-ranker and searches fused as equals) or
    "plain" (no re-ranker)."""
    parts = set(name.split("+"))
    asked = [q] + ([lab.rewrites[q]] if "rewrite" in parts and q in lab.rewrites else [])
    asked += parts_of(q) if "split" in parts else []
    rankings = []
    for text in asked:
        rankings += [lab.dense(text), lab.bm25(text, plus="words" in parts)]
        rankings += [lab.by_question(text)] if "vectors" in parts else []
    pool = [i for i, _ in rrf(rankings)[:40 if "40" in parts else 20]]
    if "plain" in parts:
        return pool, 0.0
    model, show = GTE if "gte" in parts else MINILM, 2 if "shown" in parts else 0
    scores = lab.rerank(q, pool, model, show=show)
    if "votes" not in parts:
        return order(scores), max(scores.values())
    votes = [order(scores)] + [order(lab.rerank(q, pool, model, show=show, ask=text)) for text in asked[1:]]
    return [i for i, _ in rrf(rankings + votes) if i in scores], max(scores.values())


CONFIGS = {
    "default": "Default search",
    "40": "40 candidates instead of 20",
    "words+vectors": "Saved questions in both searches, re-ranker decides",
    "words+vectors+shown": "... and shown to the re-ranker",
    "votes": "Default searches, re-ranker as one vote",
    "words+vectors+plain": "Saved questions, no re-ranker",
    "words+vectors+votes": "Saved questions, re-ranker as one vote",
    "words+vectors+shown+votes": "... and shown to the re-ranker",
    "rewrite": "Question rewritten in the Code's words, re-ranker decides",
    "rewrite+votes": "Rewritten question, re-ranker as one vote",
    "rewrite+words+vectors+plain": "Rewritten question and saved questions, no re-ranker",
    "rewrite+words+vectors+votes": "Rewritten question and saved questions, re-ranker as one vote",
    "rewrite+words+vectors+shown+votes": "... and shown to the re-ranker",
    "rewrite+words+vectors+split+votes": "... or with each part of a question searched on its own",
}
GTE_CONFIGS = {"gte": "Newer re-ranker (gte-modernbert)"}


def run(splits: list[str], only: list[str] | None, gte: bool, save: str | None, embed: str | None, provider: str) -> None:
    items = [q for split in splits for q in load_questions(split)]
    answerable = [q for q in items if q["type"] != "out_of_scope"]
    names = only or list(GTE_CONFIGS if gte else CONFIGS)
    if "default" not in names:
        names = ["default", *names]
    rewrites = load_rewrites(provider)
    start = time.time()
    lab = Lab([q["question"] for q in items], rewrites, embed)
    print(f"{len(answerable)} answerable and {len(items) - len(answerable)} out-of-scope questions; "
          f"vectors ready in {time.time() - start:.0f}s", flush=True)
    rows, found = [], {}
    for name in names:
        begin, per = time.time(), {}
        for q in answerable:
            ranked, top = search(lab, name, q["question"])
            texts = [lab.chunks[i].text for i in ranked[:10]]
            whole = {k: float(all(any(covers(t, g) for t in texts[:k]) for g in q["evidence"])) for k in (4, 8)}
            per[q["id"]] = {**ranking_metrics(texts, q), "all@4": whole[4], "all@8": whole[8], "top": top}
        row = {"config": name, "label": {**CONFIGS, **GTE_CONFIGS}[name], "n": len(per)}
        for key in ("hit@1", "mrr", "recall@4", "all@4", "recall@8", "all@8"):
            row[key] = mean(p[key] for p in per.values())
        found[name] = per
        if name != "default":
            new, old = ({i: p["recall@4"] for i, p in found[c].items()} for c in (name, "default"))
            row["vs_default"] = {**paired_bootstrap(new, old), "better": sum(new[i] > old[i] for i in new),
                                 "worse": sum(new[i] < old[i] for i in new)}
        rows.append(row)
        v = row.get("vs_default")
        print(f"  {name:34s} hit@1 {row['hit@1']:.1%}  mrr {row['mrr']:.3f}  recall@4 {row['recall@4']:.1%}  "
              f"all@4 {row['all@4']:.1%}  recall@8 {row['recall@8']:.1%}" +
              (f"  better/worse {v['better']}/{v['worse']}  {v['difference']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]" if v else "")
              + f"  ({time.time() - begin:.0f}s)", flush=True)
    if save:
        NEW_RESULTS.mkdir(parents=True, exist_ok=True)
        (NEW_RESULTS / f"{save}.json").write_text(json.dumps({"splits": splits, "rows": rows, "per_question": found}, indent=1))
        table = [{**r, "gain": "" if r["config"] == "default" else
                  f"{r['vs_default']['difference']:+.1%} [{r['vs_default']['ci95'][0]:+.1%}, {r['vs_default']['ci95'][1]:+.1%}]"} for r in rows]
        (NEW_RESULTS / f"{save}.md").write_text(markdown_table(table, [
            ("label", "Search"), ("hit@1", "Hit@1"), ("mrr", "MRR@10"), ("recall@4", "Evidence recall@4"),
            ("gain", "Change in recall@4, 95% CI"), ("all@4", "All evidence in the top 4"), ("recall@8", "Evidence recall@8")])
            + f"\n\n{len(answerable)} answerable questions ({', '.join(splits)}).\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rewrite", "run"])
    parser.add_argument("--splits", nargs="+", default=["dev", "dev2"])
    parser.add_argument("--only", nargs="+", help="names of configurations")
    parser.add_argument("--gte", action="store_true", help="the newer re-ranker (slow on a laptop)")
    parser.add_argument("--embed", help="another embedding model")
    parser.add_argument("--provider", default="ollama", help="whose rewrites: ollama (offline model) or groq (gpt-oss-20b)")
    parser.add_argument("--limit", type=int, help="rewrite at most this many questions")
    parser.add_argument("--save", help="file name in eval/results/new_questions")
    args = parser.parse_args()
    NEW_RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "rewrite":
        rewrite(args.splits, args.provider, args.limit)
    else:
        run(args.splits, args.only, args.gte, args.save, args.embed, args.provider)


if __name__ == "__main__":
    main()
