"""Echo-Sight: ask the Code of Student Conduct questions and hear grounded, cited answers.

    python app.py                        type questions, hear answers (Groq by default)
    python app.py --voice                push-to-talk: speak your questions
    python app.py --provider ollama      fully offline with a local model
    python app.py -q "Can I appeal?"     answer one question and exit
    python app.py --stair                add the STAIR table-of-contents scope gate
    python app.py --agent                tool use: the model searches and opens sections itself
    python app.py --graph                LangGraph planner / tools / answerer / verifier with retries

Say or type "repeat" to hear the last answer again, and "read me that section" to hear the rule it came from, word
for word. Press Ctrl-C to stop whatever is being read out, and Enter on an empty line (or Ctrl-C at the question
prompt) to quit.
"""

import argparse
import re
import sys
import threading

from openai import (APIConnectionError, AuthenticationError, NotFoundError, OpenAIError, PermissionDeniedError,
                    RateLimitError)

from echosight.config import LLMConfig, RetrievalConfig
from echosight.agent import Agent
from echosight.graph_agent import GraphAgent
from echosight.llm import LLM, LOCAL_REFRESH_EVERY, ConfigError
from echosight.rag import Answer, EchoSight
from echosight.retrieval import Retriever
from echosight.voice import Listener, SentenceStream, Speaker, spoken_passage

WAIT_CUE_S = 4.0       # no word of the answer after this long: say so, because silence leaves a listener guessing
REPEAT = ("repeat", "say that again")
READ_SOURCE = re.compile(r"(?:please )?(?:(?:can|could) you (?:please )?)?read (?:me |us )?(?:out )?(?:that|the|this|its|your) "
                         r"(?:exact |whole |original )?(?:section|sources?|passages?|rule|text)(?: (?:again|aloud|out|loud|to me|please))*")


def explain_error(error: OpenAIError, llm: LLM) -> str:
    """One plain sentence for each way a model call can fail: a traceback is no help read out loud."""
    local = llm.cfg.provider == "ollama"
    if isinstance(error, RateLimitError):
        return "The answer service has reached its free limit for now. Please try again in a few minutes."
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        return "The answer service did not accept the API key. Please check the key in the .env file."
    if isinstance(error, NotFoundError):
        hint = f" Download it with: ollama pull {llm.cfg.model}" if local else ""
        return f"The model {llm.cfg.model} is not available.{hint}"
    if isinstance(error, APIConnectionError):      # includes timeouts
        return ("I can't reach the local model. Please check that Ollama is running." if local
                else "I can't reach the answer service. Please check the internet connection.")
    return "The answer service had a problem. Please ask again."


def wait_for_speech(speaker: Speaker) -> None:
    """Let queued speech finish. Ctrl-C cuts it short without ending the app."""
    try:
        speaker.wait()
    except KeyboardInterrupt:
        speaker.stop()


def report_problem(speaker: Speaker, message: str) -> None:
    print(f"\n{message}", file=sys.stderr)
    speaker.say(message)


def wants_source(text: str) -> bool:
    """"Read me that section" asks for the last answer's source. "Read me the section on guests" is a new question."""
    return bool(READ_SOURCE.fullmatch(text.lower().replace(",", "").strip(" .!?")))


def read_source(speaker: Speaker, answer: Answer) -> None:
    """Read out the passages an answer is based on, word for word, so nobody has to take the answer on trust."""
    passages = answer.cited
    if not passages:                        # a refusal, or the model left out the citation
        passages = [] if answer.refused else answer.hits[:1]
        note = ("The last answer did not name its section. This is the one that fits your question best." if passages else
                "The last answer did not come from a section of the Code, so there is nothing to read.")
        print(f"\n{note}")
        speaker.say(note)
    for hit in passages:
        print(f"\nFrom {hit.citation}:\n{hit.chunk.text}")
        speaker.say(f"From {hit.citation}. {spoken_passage(hit.chunk.text)}")


def answer_aloud(assistant: EchoSight, speaker: Speaker, question: str, history, verbose: bool):
    stream = SentenceStream(speaker.say)
    cue = threading.Timer(WAIT_CUE_S, speaker.say, ["One moment, I'm looking that up."])
    cue.daemon = True

    def on_text(delta: str):
        cue.cancel()
        print(delta, end="", flush=True)
        stream.feed(delta)

    print()
    cue.start()
    try:
        answer = assistant.ask(question, on_text=on_text, history=history)
    finally:
        cue.cancel()
    stream.flush()
    print()
    if answer.cited:
        print("Sources: " + "; ".join(f"[{answer.hits.index(h) + 1}] {h.citation}" for h in answer.cited))
        speaker.say(answer.source_line)
    if verbose:
        t, parts = answer.timings, []
        if answer.rule:
            print(f"Also searched for: {answer.rule}")
        for key, label in (("rewrite_s", "rewriting"), ("retrieval_s", "retrieval"), ("ttft_s", "first token"), ("total_s", "total")):
            if t.get(key) is not None:
                parts.append(f"{label} {t[key]:.2f}s")
        if answer.gated:
            parts.append("gated")
        graph = getattr(answer, "graph", None)
        if graph:
            parts.append(f"graph: {' > '.join(graph['nodes'])}, {graph['iterations']} retries, "
                         f"{graph['tokens']} tokens" + (f", cap {graph['cap']}" if graph["cap"] else ""))
        print(f"({', '.join(parts)})")
    return answer


class Background:
    """Offline: work for the local model that is done while the app speaks, so that nobody waits for it."""

    def __init__(self, assistant):
        self.llm, self.read_ahead = assistant.llm, getattr(assistant, "read_ahead", None)      # the agents have no fixed prompt
        self.question_came = threading.Event()

    def start(self, free_memory: bool) -> None:
        if self.llm.cfg.provider == "ollama":
            self.question_came.clear()
            threading.Thread(target=self.work, args=(free_memory,), daemon=True).start()

    def work(self, free_memory: bool) -> None:
        if free_memory:
            self.llm.free_prompt_cache()
        if self.read_ahead:
            try:
                self.read_ahead(self.question_came.is_set)
            except OpenAIError:          # the next question reports a server that is down
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-q", "--question", help="answer a single question and exit")
    parser.add_argument("--provider", help="groq (default), ollama or gemini")
    parser.add_argument("--model", help="override the provider's default model")
    parser.add_argument("--voice", action="store_true", help="speak questions instead of typing them")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent", action="store_true",
                      help="tool use: let the model call search_code / read_section before answering")
    mode.add_argument("--graph", action="store_true",
                      help="LangGraph multi-agent mode: planner, tools, answerer and verifier with retries")
    parser.add_argument("--stair", action="store_true",
                        help="STAIR table-of-contents scope gate (routes with Groq gpt-oss-20b; needs GROQ_API_KEY)")
    parser.add_argument("--mute", action="store_true", help="print answers without speaking them")
    parser.add_argument("--rate", type=int, default=190, help="speech rate in words per minute")
    parser.add_argument("-v", "--verbose", action="store_true", help="show timings")
    args = parser.parse_args(argv)
    if args.stair and (args.agent or args.graph):
        parser.error("--stair only works with the standard mode: --agent and --graph look things up themselves, "
                     "so the scope gate would never run")
    return args


def build_assistant(args: argparse.Namespace):
    retrieval = RetrievalConfig(toc_router="groq:openai/gpt-oss-20b") if args.stair else RetrievalConfig()
    llm = LLM(LLMConfig.from_env(args.provider, args.model))
    mode = GraphAgent if args.graph else Agent if args.agent else EchoSight
    return mode(Retriever(retrieval), llm)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    speaker = Speaker(rate=args.rate, enabled=not args.mute)
    print("Loading Echo-Sight...")
    try:
        assistant = build_assistant(args)
    except ConfigError as error:                   # no API key, or an unknown provider
        report_problem(speaker, str(error))
        wait_for_speech(speaker)
        raise SystemExit(1) from None

    if args.question:
        try:
            answer_aloud(assistant, speaker, args.question, None, args.verbose)
        except KeyboardInterrupt:
            speaker.stop()
            raise SystemExit(130) from None
        except OpenAIError as error:
            report_problem(speaker, explain_error(error, assistant.llm))
            wait_for_speech(speaker)
            raise SystemExit(1) from None
        wait_for_speech(speaker)
        return

    if not args.stair:      # the first search takes about a second longer; --stair would spend a Groq call on it
        assistant.retriever.search("warm up the search models")
    listener = Listener() if args.voice else None
    background = Background(assistant)
    background.start(free_memory=False)
    speaker.say("Echo-Sight is ready. Ask a question about the Code of Student Conduct. "
                "After an answer, say read me that section to hear the rule itself.")
    history, last = [], None
    while True:
        wait_for_speech(speaker)
        try:
            question = listener.listen() if listener else input("\nQuestion (Enter to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if listener:
            print(f"You asked: {question}")
        if not question:
            break
        if question.lower().strip(" .!?") in REPEAT and last:
            speaker.say(last.spoken)
            continue
        if wants_source(question) and last:
            read_source(speaker, last)
            continue
        background.question_came.set()
        try:
            last = answer_aloud(assistant, speaker, question, history, args.verbose)
        except KeyboardInterrupt:                  # drop this answer and go back to the prompt
            speaker.stop()
            continue
        except OpenAIError as error:
            report_problem(speaker, explain_error(error, assistant.llm))
            continue
        if not last.refused:
            history.append((question, last.text))
        if assistant.llm.calls >= LOCAL_REFRESH_EVERY:
            background.start(free_memory=True)
    speaker.say("Goodbye.")
    wait_for_speech(speaker)


if __name__ == "__main__":
    main()
