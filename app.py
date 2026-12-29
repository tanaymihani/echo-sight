"""Echo-Sight: ask the Code of Student Conduct questions and hear grounded, cited answers.

    python app.py                        type questions, hear answers (Groq by default)
    python app.py --voice                push-to-talk: speak your questions
    python app.py --provider ollama      fully offline with a local model
    python app.py -q "Can I appeal?"     answer one question and exit
    python app.py --stair                add the STAIR table-of-contents scope gate
    python app.py --agent                tool use: the model searches and opens sections itself
    python app.py --graph                LangGraph planner / tools / answerer / verifier with retries

Say or type "repeat that" to hear the last answer again, "slower" or "faster" to change the voice, "read me that
section" to hear the rule itself, word for word, "help" to hear all this, and "goodbye" to quit. Press Ctrl-C to stop
whatever is being read out. With a screen reader, use --mute: everything that is spoken is also printed.
"""

import argparse
import re
import sys
import threading
from urllib.parse import urlsplit

from openai import (APIConnectionError, AuthenticationError, NotFoundError, OpenAIError, PermissionDeniedError,
                    RateLimitError)

from echosight.config import RERANKER, LLMConfig, RetrievalConfig
from echosight.agent import Agent
from echosight.graph_agent import GraphAgent
from echosight.llm import LLM, LOCAL_REFRESH_EVERY, ConfigError
from echosight.rag import Answer, EchoSight
from echosight.retrieval import Retriever
from echosight.voice import Listener, MicrophoneError, SentenceStream, Speaker, spoken_passage

WAIT_CUE_S = 4.0       # no word of the answer after this long: say so, because silence leaves a listener guessing
LOADING_CUE_S = 20.0   # the same while the app starts
RETRIES = 2            # when the answer service is busy: somebody is waiting, so give up sooner than an evaluation does

WELCOME = ("Echo-Sight is ready. {how} Answers can be wrong, so before you act on one, say read me that section to hear the "
           "rule itself. Say help to hear what else you can say.")
TYPED = "Ask a question about the Code of Student Conduct."
SPOKEN = "Press Enter, ask a question about the Code of Student Conduct, and press Enter again when you are done."
HELP = ("Ask any question about the Code of Student Conduct. After an answer you can say: repeat that, slower, faster, or read "
        "me that section. Say goodbye to quit. Press Control C to stop me while I'm speaking.")

# What can be said instead of a question, in the ways people say it. Everything else goes to the model.
_BEFORE = r"(?:(?:please|sorry|okay|ok|now|(?:can|could|would) you) )*"
_AFTER = r"(?: (?:again|aloud|out|loud|to me|for me|please|now|once more|one more time))*"
COMMANDS = {name: re.compile(_BEFORE + f"(?:{words})" + _AFTER) for name, words in {
    "repeat": r"repeat(?: (?:that|it|this|yourself|(?:the|your) (?:last )?answer))?|(?:say|read) (?:that|it)|what(?: was that| did you say)?|"
              r"(?:once|one) more(?: time)?|again|pardon(?: me)?|sorry",
    "source": r"read (?:me |us )?(?:out )?(?:that|the|this|its|your) (?:exact |whole |original )?(?:section|sources?|passages?|rule|text)",
    "slower": r"(?:(?:speak|talk|read|go) )?(?:a (?:bit|little) |much )?(?:slower|more slowly)|slow down",
    "faster": r"(?:(?:speak|talk|read|go) )?(?:a (?:bit|little) |much )?(?:faster|more quickly)|speed up",
    "help": r"help(?: me)?|what (?:else )?can i (?:say|ask)|what can you do",
    "thanks": r"thank you(?: (?:so|very) much)?|thanks(?: a lot)?",
    "quit": r"quit|exit|stop|(?:good ?)?bye(?: bye)?|(?:that's|that is) all|i'm done",
}.items()}

# The Code has no number to call, and its rules alone don't help somebody who is in danger. The police number was checked
# on https://nupd.northeastern.edu/ on 29 December 2026.
IN_DANGER = ("If anyone is in danger now, call 911 or your local emergency number. "
             "Northeastern University Police in Boston: 617-373-3333.")
DANGER = re.compile(
    r"\b(?:threat\w*|attack\w*|assault\w*|raped?|stalk\w*|suicid\w*|self[- ]harm\w*|overdos\w*|alcohol poisoning|passed out|unconscious|"
    r"not breathing|(?:(?:won|can|isn|doesn)['\u2019]t|cannot|not) wak(?:e|ing)|dangerously|in danger|unsafe|(?:not|feel) safe|"
    r"(?:scared|afraid) of (?:him|her|them)|"
    r"(?:hurt\w*|hit\w*|beat\w*|kill\w*|chok\w*|following) (?:me|us|him|her|them|some(?:one|body)|\w+sel(?:f|ves)))\b", re.I)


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


def tell(speaker: Speaker, message: str) -> None:
    """Print and say it: a screen-reader user may have turned the app's own voice off."""
    print(f"\n{message}")
    speaker.say(message)


def command(text: str) -> str | None:
    """Which of COMMANDS this is. "Read me that section" is one, "Read me the section on guests" is a new question."""
    said = " ".join(re.sub(r"[^a-z' ]", " ", text.lower().replace("\u2019", "'")).split())
    return next((name for name, words in COMMANDS.items() if words.fullmatch(said)), None)


def obey(name: str, speaker: Speaker, last: Answer | None) -> None:
    """Carry out one of COMMANDS, except "quit"."""
    if name == "help":
        tell(speaker, HELP)
    elif name == "thanks":
        tell(speaker, "You're welcome.")
    elif name in ("slower", "faster"):
        speaker.rate = round(speaker.rate * (0.8 if name == "slower" else 1.25))
        tell(speaker, last.spoken if last else f"I'm speaking {name} now.")
    elif not last:
        tell(speaker, "There is no answer yet. Ask a question first.")
    elif name == "repeat":
        tell(speaker, last.spoken)
    else:
        read_source(speaker, last)


def read_source(speaker: Speaker, answer: Answer) -> None:
    """Read out the passages an answer is based on, word for word, so nobody has to take the answer on trust."""
    passages = answer.cited
    if not passages:                        # a refusal, or the model left out the citation
        passages = [] if answer.refused else answer.hits[:1]
        tell(speaker, "The last answer did not name its section. This is the one that fits your question best." if passages else
                      "The last answer did not come from a section of the Code, so there is nothing to read.")
    for hit in passages:
        print(f"\nFrom {hit.citation}:\n{hit.chunk.text}")
        speaker.say(f"From {hit.citation}. {spoken_passage(hit.chunk.text)}")


def answer_aloud(assistant: EchoSight, speaker: Speaker, question: str, history, verbose: bool):
    stream = SentenceStream(speaker.say)
    cue = threading.Timer(WAIT_CUE_S, tell, [speaker, "One moment, I'm looking that up."])
    cue.daemon = True

    def on_text(delta: str):
        cue.cancel()
        print(delta, end="", flush=True)
        stream.feed(delta)

    if DANGER.search(question):
        tell(speaker, IN_DANGER)            # first, and while the answer is on its way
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
    parser.add_argument("--mute", action="store_true",
                        help="print answers without speaking them, for example when a screen reader reads them")
    parser.add_argument("--rate", type=int, default=190, help="speech rate in words per minute")
    parser.add_argument("-v", "--verbose", action="store_true", help="show timings")
    args = parser.parse_args(argv)
    if args.stair and (args.agent or args.graph):
        parser.error("--stair only works with the standard mode: --agent and --graph look things up themselves, "
                     "so the scope gate would never run")
    return args


def build_assistant(args: argparse.Namespace):
    # The STAIR gate asks its router only when the reranker's best score is low.
    retrieval = RetrievalConfig(toc_router="groq:openai/gpt-oss-20b", reranker=RERANKER) if args.stair else RetrievalConfig()
    llm = LLM(LLMConfig.from_env(args.provider, args.model), retries=RETRIES)
    mode = GraphAgent if args.graph else Agent if args.agent else EchoSight
    return mode(Retriever(retrieval), llm)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    speaker = Speaker(rate=args.rate, enabled=not args.mute)
    print("Loading Echo-Sight...")
    cue = threading.Timer(LOADING_CUE_S, tell, [speaker, "Still loading. The first start downloads about 450 megabytes, "
                                                         "which can take a few minutes."])
    cue.daemon = True
    cue.start()
    try:
        assistant = build_assistant(args)
        listener = Listener() if args.voice else None
    except ConfigError as error:                   # no API key, or an unknown provider
        report_problem(speaker, str(error))
        wait_for_speech(speaker)
        raise SystemExit(1) from None
    finally:
        cue.cancel()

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
    background = Background(assistant)
    background.start(free_memory=False)
    cfg = assistant.llm.cfg
    if cfg.provider != "ollama":
        print(f"Your questions are sent to {urlsplit(cfg.base_url).netloc} to be answered. With --provider ollama they stay on this computer.")
    tell(speaker, WELCOME.format(how=SPOKEN if listener else TYPED))
    history, last, not_heard = [], None, 0
    while True:
        wait_for_speech(speaker)
        try:
            question = listener.listen() if listener else input("\nQuestion (Enter to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        except MicrophoneError as error:
            print(f"\n({error})", file=sys.stderr)
            report_problem(speaker, "I can't use a microphone on this computer. Please type your questions instead.")
            listener = None
            continue
        if not question and not listener:
            break
        if not question:                           # nothing said, or Enter pressed twice: never a reason to quit
            not_heard += 1
            tell(speaker, "I didn't catch that. Press Enter and try again." if not_heard == 1 else
                          "I still can't hear you. Please check that the microphone is on, and that this program may use it. "
                          "Then press Enter and try again, or press Control C to quit.")
            continue
        not_heard = 0
        said = command(question)
        if said == "quit":
            break
        if said:
            obey(said, speaker, last)
            continue
        if listener:
            tell(speaker, f"You asked: {question}")      # a misheard question gets a confident answer to something else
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
    tell(speaker, "Goodbye.")
    wait_for_speech(speaker)


if __name__ == "__main__":
    main()
