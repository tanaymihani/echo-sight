"""Everyday questions for every passage, written once, so that search can match a student's own words.

    python eval/passage_questions.py            # resumes where it stopped; about 20 requests

Students say "graffiti", the Code says "defacement of property". A model reads each passage and writes the
questions a student might ask that the passage answers, plus everyday words for its subject (the idea behind
doc2query, QuOTE and HyPE). It sees only the Code, never the evaluation questions. The result is saved in
echosight/passage_questions.json with a hash of each passage, so the app needs no model call to use it.
"""

import argparse
import json

import common  # noqa: F401  (puts the project root on sys.path)
from e2e_eval import Throttle, parse_json

from echosight.config import LLMConfig
from echosight.index import load_chunks
from echosight.llm import LLM
from echosight.retrieval import PASSAGE_QUESTIONS, text_key

PROMPT = """Below are passages from a university's rules on student conduct. For each passage, imagine students who have \
NOT read the rules and need what it says. They don't know the official words.

For each passage write:
- "questions": 6 different questions that this passage answers, the way students would say them out loud. Use everyday \
words and concrete situations ("my roommate ...", "can I ...", "what happens if ..."), not the passage's official terms. \
Cover different facts of the passage, including its numbers, conditions and exceptions.
- "words": up to 10 everyday words or short phrases people use for its subject that do not appear in the passage.

Reply with JSON only: {{"passages": [{{"id": "...", "questions": ["..."], "words": ["..."]}}]}}

{passages}"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="groq")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tpm", type=int, default=7000)
    args = parser.parse_args()

    llm, throttle = LLM(LLMConfig.from_env(args.provider, args.model)), Throttle(args.tpm)
    saved = json.loads(PASSAGE_QUESTIONS.read_text())["passages"] if PASSAGE_QUESTIONS.exists() else {}
    todo = [c for c in load_chunks(800) if text_key(c) not in saved]
    print(f"{llm.name}: {len(todo)} passages to do, {len(saved)} saved", flush=True)
    for start in range(0, len(todo), args.batch):
        batch = todo[start: start + args.batch]
        prompt = PROMPT.format(passages="\n\n".join(f"[{c.id}] {c.breadcrumb}\n{c.text}" for c in batch))
        throttle.wait(expected=len(prompt) // 4 + 2200)
        reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=5000, temperature=0.7, json_mode=True)
        throttle.record(reply.prompt_tokens + reply.completion_tokens)
        rows = {str(r.get("id", "")).strip("[]"): r for r in parse_json(reply.text or "{}").get("passages", [])
                if isinstance(r, dict)}
        for c in batch:
            questions = [q.strip() for q in rows.get(c.id, {}).get("questions", []) if isinstance(q, str) and q.strip()]
            if len(questions) >= 3:
                words = [w.strip() for w in rows[c.id].get("words", []) if isinstance(w, str) and w.strip()]
                saved[text_key(c)] = {"section": c.section, "questions": questions[:6], "words": words[:10]}
        PASSAGE_QUESTIONS.write_text(json.dumps({"model": llm.name, "passages": saved}, ensure_ascii=False, indent=1))
        print(f"  {min(start + args.batch, len(todo))}/{len(todo)} read, {len(saved)} saved, "
              f"{reply.completion_tokens} tokens written", flush=True)
    missing = [c.id for c in load_chunks(800) if text_key(c) not in saved]
    if missing:
        raise SystemExit(f"{len(missing)} passages got no usable questions: run the command again")


if __name__ == "__main__":
    main()
