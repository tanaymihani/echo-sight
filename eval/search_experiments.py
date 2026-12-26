"""Can search find more of the evidence? One change at a time, chosen on practice questions only.

    python eval/search_experiments.py rewrite --splits dev dev2        # rewritten questions, cached (1 request per 10)
    python eval/search_experiments.py run --splits dev dev2            # every configuration
    python eval/search_experiments.py run --splits test2 --only default chosen     # once, at the end

Ideas tried on top of the default search (bge-base + BM25, fused, 20 candidates, MiniLM re-ranker):
- everyday questions saved for each passage (eval/passage_questions.py), in the word index, as vectors, or shown
  to the re-ranker;
- the student's question rewritten in the Code's own words, searched next to the original;
- more candidates, and a newer re-ranker.
Writes eval/results/new_questions/search_<splits>.json and .md.
"""

import argparse
import json
import time

import numpy as np
from common import NEW_RESULTS, covers, load_questions, markdown_table, mean, ranking_metrics
from compare_arms import paired_bootstrap
from e2e_eval import Throttle, parse_json

from echosight.config import LLMConfig, RetrievalConfig
from echosight.index import QUERY_PREFIX, embedder, load_chunks, load_sections
from echosight.llm import LLM
from echosight.retrieval import BM25Index, PASSAGE_QUESTIONS, cross_encoder, rrf, text_key, tokenize

MINILM = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GTE = "Alibaba-NLP/gte-reranker-modernbert-base"
REWRITES = NEW_RESULTS / "rewrites.json"      # one per question; delete it to try another prompt
REWRITE_PROMPT = """Below are questions students ask about their university's Code of Student Conduct. For each one, write the \
statement in the Code that would settle it: one declarative sentence in formal policy wording, about the situation the \
student describes.

Example question: my buddy forgot his card, can he use mine to get in
Example rule: "Lending an official identification card to another person, or using another person's identification, is a \
violation."

If a question has two parts, cover both in the sentence. Do not repeat the question, and never end with a question mark.

Section titles of the Code, to show its vocabulary:
{toc}

Questions:
{questions}

Reply with JSON only: {{"rules": [{{"n": 1, "rule": "..."}}]}}"""


def rewrite(splits: list[str], limit: int | None = None) -> None:
    llm, throttle = LLM(LLMConfig.from_env("groq", "openai/gpt-oss-20b")), Throttle(7000)
    saved = json.loads(REWRITES.read_text()) if REWRITES.exists() else {}
    toc = "\n".join(dict.fromkeys(s.path[-1] for s in load_sections()))
    todo = [q["question"] for split in splits for q in load_questions(split) if q["question"] not in saved][:limit]
    for start in range(0, len(todo), 10):
        batch = todo[start: start + 10]
        prompt = REWRITE_PROMPT.format(toc=toc, questions="\n".join(f"{n}. {q}" for n, q in enumerate(batch, 1)))
        throttle.wait(expected=len(prompt) // 4 + 900)
        reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=2500, temperature=0, json_mode=True)
        throttle.record(reply.prompt_tokens + reply.completion_tokens)
        for row in parse_json(reply.text or "{}").get("rules", []):
            if (isinstance(row, dict) and isinstance(row.get("n"), int) and 1 <= row["n"] <= len(batch) and row.get("rule")
                    and not str(row["rule"]).strip().endswith("?")):          # a copied question is no rewrite
                saved[batch[row["n"] - 1]] = str(row["rule"]).strip()
        REWRITES.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
        print(f"  {min(start + 10, len(todo))}/{len(todo)} sent, {len(saved)} saved", flush=True)


class Lab:
    """Every ranking an experiment needs, computed once per question."""

    def __init__(self, questions: list[str], rewrites: dict[str, str]):
        cfg = RetrievalConfig()
        self.chunks = load_chunks(cfg.chunk_size)
        self.texts = [c.indexed_text() for c in self.chunks]
        saved = json.loads(PASSAGE_QUESTIONS.read_text())["passages"]
        self.saved = [saved[text_key(c)]["questions"] for c in self.chunks]
        words = [saved[text_key(c)]["words"] for c in self.chunks]
        self.owner = np.array([i for i, qs in enumerate(self.saved) for _ in qs])
        self.flat = [q for qs in self.saved for q in qs]
        model, prefix = embedder(cfg.embed_model), QUERY_PREFIX[cfg.embed_model]
        self.rewrites = rewrites
        asked = list(dict.fromkeys(questions + [rewrites[q] for q in questions if q in rewrites]))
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
    """The passages a configuration returns, best first, and the top re-ranker score."""
    parts = set(name.split("+"))
    plus, vectors, two = "words" in parts, "vectors" in parts, "rewrite" in parts and q in lab.rewrites
    n = 40 if "40" in parts else 20
    rankings = [lab.dense(q), lab.bm25(q, plus=plus)] + ([lab.by_question(q)] if vectors else [])
    if two:
        r = lab.rewrites[q]
        rankings += [lab.dense(r), lab.bm25(r, plus=plus)] + ([lab.by_question(r)] if vectors else [])
    pool = [i for i, _ in rrf(rankings)[:n]]
    model = GTE if "gte" in parts else MINILM
    scores = lab.rerank(q, pool, model, show=2 if "shown" in parts else 0)
    if two and "max" in parts:
        other = lab.rerank(q, pool, model, show=2 if "shown" in parts else 0, ask=lab.rewrites[q])
        scores = {i: max(scores[i], other[i]) for i in pool}
    ranked = order(scores)
    if "fused" in parts:
        ranked = [i for i, _ in rrf([ranked, lab.by_question(q)]) if i in scores]
    return ranked, max(scores.values())


CONFIGS = {
    "default": "Default search",
    "40": "40 candidates instead of 20",
    "words": "Saved questions in the word index",
    "vectors": "Saved questions as vectors",
    "words+vectors": "Saved questions in both",
    "words+vectors+shown": "... and the two closest shown to the re-ranker",
    "words+vectors+fused": "... and their ranking fused with the re-ranker's",
    "words+vectors+shown+40": "... shown, with 40 candidates",
    "rewrite": "Question rewritten in the Code's words, searched too",
    "rewrite+max": "... and re-ranked by the better of the two",
    "rewrite+max+words+vectors+shown": "Rewritten question and saved questions together",
}
GTE_CONFIGS = {"gte": "Newer re-ranker (gte-modernbert)", "gte+words+vectors": "Newer re-ranker, saved questions in both",
               "gte+words+vectors+shown": "Newer re-ranker, saved questions shown to it"}


def run(splits: list[str], only: list[str] | None, gte: bool, save: str | None) -> None:
    items = [q for split in splits for q in load_questions(split)]
    answerable = [q for q in items if q["type"] != "out_of_scope"]
    names = only or list(GTE_CONFIGS if gte else CONFIGS)
    if "default" not in names:
        names = ["default", *names]
    rewrites = json.loads(REWRITES.read_text()) if REWRITES.exists() else {}
    start = time.time()
    lab = Lab([q["question"] for q in items], rewrites)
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
    parser.add_argument("--limit", type=int, help="rewrite at most this many questions")
    parser.add_argument("--save", help="file name in eval/results/new_questions")
    args = parser.parse_args()
    NEW_RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "rewrite":
        rewrite(args.splits, args.limit)
    else:
        run(args.splits, args.only, args.gte, args.save)


if __name__ == "__main__":
    main()
