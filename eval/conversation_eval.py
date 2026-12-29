"""Questions inside a conversation: does the app find and say what it does when the question is asked alone? Practice only.

    python eval/conversation_eval.py ask       # 78 questions with the offline model, the old and the new way, about an hour
    python eval/point_judge.py grade dev2.rewrite.current.k8 conversation.reworded conversation.now --split dev2
    python eval/point_judge.py grade conversation.reworded conversation.now --split follow_ups
    python eval/conversation_eval.py report

- New questions: each answerable practice question after two others on different topics, with the app's answers to those.
- Follow-ups (eval/data/follow_ups.jsonl): questions that only make sense after the one before, "what if i just don't go".
- conversation.reworded.other_run: the old way a second time, to see how much one run of a small model can be trusted.
- conversation.now: when the rule was repaired on 29 December, two more questions (n042, n166) came to be reworded. Their answers
  were taken over from conversation.reworded, where the model had been asked exactly the same.

The language model and the search models take turns, because both together leave an 8 GB laptop no room for anything else.
Each turn runs the app's own code as far as it can and saves every text and search, so a stopped run picks up where it left off.
"""

import argparse
import json
import pickle
import random
import subprocess
import sys
from unittest.mock import patch

from common import NEW_RESULTS, covers, load_questions, markdown_table, mean
from compare_arms import mcnemar_exact
from e2e_eval import load_jsonl
from point_judge import summarize, verdict_path

from echosight import rag
from echosight.config import TESTED_SEARCH, LLMConfig
from echosight.llm import LLM, LOCAL_REFRESH_EVERY
from echosight.rag import EchoSight
from echosight.retrieval import Retriever

SEED = 7
ALONE = "dev2.rewrite.current.k8"                   # the same practice questions asked alone, by the offline model
STEPS = NEW_RESULTS / "conversation.steps.pkl"      # what the turns wrote and found, deleted when every question is answered


def always_reworded(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    return rag.reword(llm, question, history) or question


HANDLINGS = {"reworded": ("Always reworded (until December 2026)", always_reworded),
             "now": ("Reworded only if that adds something from the conversation", rag.condense)}


class NotLoaded(Exception):
    """The next step needs the model whose turn it is not."""


class Model(LLM):
    """The offline model. It writes each text once and keeps it for the later turns."""

    def __init__(self, saved: dict, loaded: bool):
        super().__init__(LLMConfig.from_env("ollama"))
        self.saved, self.loaded, self.calls = saved, loaded, LOCAL_REFRESH_EVERY

    def chat(self, messages, on_text=None, max_tokens=None, **options):
        key = json.dumps(messages)
        if key not in self.saved["texts"]:
            if not self.loaded:
                raise NotLoaded
            if self.calls >= LOCAL_REFRESH_EVERY:
                self.free_prompt_cache()
            self.saved["texts"][key] = super().chat(messages, None, max_tokens, **options)
            STEPS.write_bytes(pickle.dumps(self.saved))
        return self.saved["texts"][key]


class Search:
    """The app's search as it was in the locked test, or what it found in an earlier turn."""
    cfg, reranker, last_timing = TESTED_SEARCH, None, {"retrieval_s": 0.0}

    def __init__(self, saved: dict, loaded: bool):
        self.saved, self.real = saved, Retriever(TESTED_SEARCH) if loaded else None

    def search(self, query, also=None):
        if (query, also) not in self.saved["hits"]:
            if not self.real:
                raise NotLoaded
            self.saved["hits"][query, also] = self.real.search(query, also=also)
        return self.saved["hits"][query, also]


def conversations(app: EchoSight) -> list[tuple[dict, str, list[tuple[str, str]] | None]]:
    """(labelled question, what the student says, the conversation before it, None if its answer is still missing)."""
    practice, rng, items = load_questions("dev2", answerable=True), random.Random(SEED), []
    alone = load_jsonl(NEW_RESULTS / f"{ALONE}.jsonl")
    for q in practice:
        others = rng.sample([o for o in practice if o["topic"] != q["topic"]], 2)
        items.append((q, q["question"], [(o["question"], alone[o["id"]]["text"]) for o in others]))
    for q in load_questions("follow_ups"):
        try:
            first = app.ask(q["first"])
            items.append((q, q["asked"], [] if first.refused else [(q["first"], first.text)]))       # the app forgets refusals too
        except NotLoaded:
            items.append((q, q["asked"], None))
    return items


def turn(loaded: str) -> None:
    """Every question as far as the loaded model gets it. The turn that answers the last one saves the answers."""
    saved = pickle.loads(STEPS.read_bytes()) if STEPS.exists() else {"texts": {}, "hits": {}}
    model, search = Model(saved, loaded == "language"), Search(saved, loaded == "search")
    rows, missing, app = {name: [] for name in HANDLINGS}, 0, EchoSight(search, model)
    for q, asked, history in conversations(app):
        for name, (_, condense) in HANDLINGS.items():
            try:
                if history is None:
                    raise NotLoaded
                with patch.object(rag, "condense", condense):
                    reply = app.ask(asked, history=history)
                looked_up = condense(model, asked, history) if history else asked       # written by now, not a second call
                found = mean(any(covers(h.chunk.text, group) for h in reply.hits) for group in q["evidence"])
                rows[name].append({"id": q["id"], "model": model.name, "before": history, "asked": asked, "question": looked_up,
                                   "rule": reply.rule, "found": found, "refused": reply.refused, "text": reply.text})
            except NotLoaded:
                missing += 1
    STEPS.write_bytes(pickle.dumps(saved))
    print(f"{loaded} turn over, {missing} answers missing", flush=True)
    if not missing:
        for name, answers in rows.items():
            (NEW_RESULTS / f"conversation.{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers))
        STEPS.unlink()


def ask() -> None:
    while True:
        for loaded in ("language", "search"):
            subprocess.run([sys.executable, __file__, "turn", loaded], check=True)
            subprocess.run(["ollama", "stop", LLMConfig.from_env("ollama").model], check=True)
            if not STEPS.exists():
                return


def report() -> None:
    saved, rows, pairs, twice = json.loads((NEW_RESULTS / "dev2.rewrite.passages.json").read_text()), [], [], []
    for split, label in (("dev2", "About something new"), ("follow_ups", "Follow-up")):
        questions, right = {q["id"]: q for q in load_questions(split, answerable=True)}, {}
        alone = {i: mean(any(covers(p["text"], g) for p in saved[i][:8]) for g in q["evidence"]) for i, q in questions.items()} if split == "dev2" else {}
        for run, name in ((ALONE, "Asked alone, for comparison"), *((f"conversation.{h}", n) for h, (n, _) in HANDLINGS.items())):
            found = alone if run == ALONE else {i: r["found"] for i, r in load_jsonl(NEW_RESULTS / f"{run}.jsonl").items() if i in questions}
            if found:
                row = {"kind": label, "handling": name, "n": len(found), "found": mean(found.values())}
                if verdict_path(run, "first").exists():
                    marks = {i: m for i, m in summarize(run, "first", split)[1].items() if i in questions}
                    row.update(graded=len(marks), right=mean(m["right"] for m in marks.values()), wrong=mean(m["wrong"] for m in marks.values()))
                    right[name] = {i: m["right"] for i, m in marks.items()}
                rows.append(row)
        old_way, again = (summarize(f"conversation.reworded{run}", "first", split)[1] for run in ("", ".other_run"))
        twice += [(old_way[i]["right"], again[i]["right"]) for i in questions]
        names = list(right)
        pairs += [{"kind": label, "a": a, "b": b, **mcnemar_exact(right[a], right[b])} for n, b in enumerate(names) for a in names[n + 1:]]
    noise = {"n": len(twice), "right": [sum(run) for run in zip(*twice)], "changed": sum(a != b for a, b in twice)}
    (NEW_RESULTS / "conversation.json").write_text(json.dumps({"handlings": rows, "right_answers": pairs, "old_way_twice": noise}, indent=1))
    print(markdown_table(rows, [("kind", "Practice question"), ("handling", "Handling"), ("n", "Questions"), ("found", "Needed evidence in the top 8"),
                                ("right", "Fully correct"), ("wrong", "Contradicts the Code")]))
    for p in pairs:
        print(f"{p['kind']}: only \"{p['a']}\" right {p['only_a']}, only \"{p['b']}\" right {p['only_b']}, p {p['p']:.3f}")
    print(f"The old way twice: {noise['right']} of {noise['n']} right, {noise['changed']} answers changed between right and wrong")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ask", "turn", "report"])
    parser.add_argument("loaded", nargs="?", choices=["language", "search"], help="for one turn only: the model to load")
    args = parser.parse_args()
    turn(args.loaded) if args.command == "turn" else {"ask": ask, "report": report}[args.command]()


if __name__ == "__main__":
    main()
