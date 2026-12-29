"""Echo-Sight: ask the Code of Student Conduct questions and hear grounded, cited answers.

    python app.py                        type questions, hear answers (Groq by default)
    python app.py --voice                push-to-talk: speak your questions
    python app.py --provider ollama      fully offline with a local model
    python app.py -q "Can I appeal?"     answer one question and exit
    python app.py --stair                add the STAIR table-of-contents scope gate
    python app.py --agent                tool use: the model searches and opens sections itself
    python app.py --graph                LangGraph planner / tools / answerer / verifier with retries

Say or type "repeat that" to hear the last answer again, "slower" or "faster" to change the voice, "read me that section" or
"tell me more" to hear the rule itself, word for word, "help" to hear all this, and "goodbye" to quit. Press Enter to interrupt
the voice, and Ctrl-C to drop a question that takes too long. With a screen reader, use --mute: everything that is spoken is
also printed.
"""

import argparse
import sys
import threading
from contextlib import contextmanager
from typing import NoReturn
from urllib.parse import urlsplit

from openai import (APIConnectionError, AuthenticationError, NotFoundError, OpenAIError, PermissionDeniedError,
                    RateLimitError)

from echosight.config import RERANKER, LLMConfig, RetrievalConfig
from echosight.agent import Agent
from echosight.graph_agent import GraphAgent
from echosight.llm import LLM, LOCAL_REFRESH_EVERY, ConfigError
from echosight.phrases import DANGER, IN_DANGER, command
from echosight.rag import Answer, EchoSight
from echosight.retrieval import Retriever
from echosight.voice import Listener, MicrophoneError, SentenceStream, Speaker, spoken_passage, typed_early

# Seconds until the app says that an answer, or its own start, takes longer, and until it says so again.
WAIT_CUE_S, LOADING_CUE_S, CUE_AGAIN_S = 4.0, 20.0, 15.0
# Somebody is waiting for the answer service, so give up sooner than an evaluation does.
RETRIES, HOSTED_TIMEOUT_S = 2, 20

WELCOME = ("Echo-Sight is ready. {how} {where}Answers can be wrong, so before you act on one, say read me that section to hear "
           "the rule itself. Say help to hear what else you can say.")
TYPED = "Ask a question about the Code of Student Conduct."
SPOKEN = ("Press Enter and, after the tone, ask a question about the Code of Student Conduct. Press Enter again when you are "
          "done.")
HELP = ("Ask any question about the Code of Student Conduct. After an answer you can say: repeat that, slower, faster, or read "
        "me that section. Say goodbye to quit. Press Enter to interrupt me and ask your next question. In an emergency, call 911.")
NO_SECTION = "This answer names no section of the Code, so don't rely on it alone."


def explain_error(error: OpenAIError, llm: LLM) -> str:
    """One plain sentence for each way a model call can fail: a traceback is no help read out loud."""
    ollama = llm.cfg.provider == "ollama"
    if isinstance(error, RateLimitError):
        return "The answer service has reached its free limit for now. Please try again in a few minutes."
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        return "The answer service did not accept the API key. Please check the key in the .env file."
    if isinstance(error, NotFoundError):
        hint = f" Download it with: ollama pull {llm.cfg.model}" if ollama else ""
        return f"The model {llm.cfg.model} is not available.{hint}"
    if isinstance(error, APIConnectionError):      # includes timeouts
        return (f"I can't reach the local model. Please check that {'Ollama' if ollama else 'its server'} is running." if llm.cfg.local
                else "I can't reach the answer service. Please check the internet connection.")
    return "The answer service had a problem. Please ask again."


def wait_for_speech(speaker: Speaker) -> None:
    """Let queued speech finish. Ctrl-C cuts it short without ending the app."""
    try:
        speaker.wait()
    except KeyboardInterrupt:
        speaker.stop()


def report_problem(speaker: Speaker, message: str) -> None:
    sys.stdout.flush()                      # the start of an answer that broke off comes before the reason
    print(f"\n{message}", file=sys.stderr)
    speaker.say(message)


def give_up(speaker: Speaker, message: str) -> NoReturn:
    report_problem(speaker, message)
    wait_for_speech(speaker)
    raise SystemExit(1)


def tell(speaker: Speaker, message: str) -> None:
    """Print and say it: a screen-reader user may have turned the app's own voice off."""
    print(f"\n{message}")
    speaker.say(message)


@contextmanager
def company(speaker: Speaker, seconds: float, first: str, again: str):
    """Say that something takes long, again and again until it is done: silence leaves a listener guessing.

    Gives the event to set when it is done before the block ends."""
    done = threading.Event()

    def speak():
        text, pause = first, seconds
        while not done.wait(pause):
            pause = 1.0
            if not speaker.busy:            # while the app is still saying something else, there is no silence to fill
                tell(speaker, text)
                text, pause = again, CUE_AGAIN_S

    threading.Thread(target=speak, daemon=True).start()
    try:
        yield done
    finally:
        done.set()


def in_full(question: str, answer: Answer | None) -> str:
    """All that was said about a question, to say it again: the emergency numbers must not be heard only once."""
    parts = [IN_DANGER] if DANGER.search(question) else []
    if answer:
        parts += [answer.spoken] if answer.cited or answer.refused else [answer.spoken, NO_SECTION]
    return " ".join(parts)


def obey(name: str, speaker: Speaker, asked: str, last: Answer | None) -> None:
    """Carry out one of COMMANDS, except "quit". `asked` is the last question, `last` its answer if it got one."""
    if name == "help":
        tell(speaker, HELP)
    elif name == "thanks":
        tell(speaker, "You're welcome.")
    elif name == "stop":                    # any line interrupts the voice, so it is silent already
        tell(speaker, "Okay. Ask another question, or say goodbye to quit.")
    elif name in ("slower", "faster"):
        speaker.rate = round(speaker.rate * (0.8 if name == "slower" else 1.25))
        tell(speaker, in_full(asked, last) or f"I'm speaking {name} now.")
    elif name == "repeat" and in_full(asked, last):
        tell(speaker, in_full(asked, last))
    elif not last:
        tell(speaker, "There is no answer to go back to. Ask a question first.")
    else:
        read_source(speaker, last)


def read_source(speaker: Speaker, answer: Answer) -> None:
    """Read out the passages an answer is based on, word for word, so nobody has to take the answer on trust.

    Also the reply to "tell me more": what the offline model itself added to 8 practice answers was mostly about other rules."""
    passages = answer.cited
    if not passages:                        # a refusal, or the model left out the citation
        passages = [] if answer.refused else answer.hits[:1]
        tell(speaker, "The last answer did not name its section. This is the one that fits your question best." if passages else
                      "The last answer did not come from a section of the Code, so there is nothing to read.")
    for hit in passages:
        print(f"\nFrom {hit.citation}:\n{hit.chunk.text}")
        speaker.say(f"From {hit.citation}. {spoken_passage(hit.chunk.text)}")


def answer_aloud(assistant: EchoSight, speaker: Speaker, question: str, history, verbose: bool, heard: bool = False) -> Answer:
    """Ask, and print and speak the answer while it is written. `heard`: the question came from the microphone."""
    stream = SentenceStream(speaker.say)

    def on_question(understood: str):       # a misheard or misread question gets a confident answer to something else
        if heard or understood != question:
            tell(speaker, f"I understood: {understood}")

    def on_text(delta: str):
        arrived.set()                       # a screen reader reads whole sentences better than single words
        print(delta, end="", flush=speaker.enabled or delta.rstrip().endswith((".", "!", "?")))
        stream.feed(delta)

    if DANGER.search(question):
        tell(speaker, IN_DANGER)            # first, and while the answer is on its way
    print()
    with company(speaker, WAIT_CUE_S, "One moment, I'm looking that up.", "Still waiting for the answer.") as arrived:
        answer = assistant.ask(question, on_text=on_text, history=history, on_question=on_question)
    stream.flush()
    print()
    if answer.cited:
        print("Sources: " + "; ".join(f"[{answer.hits.index(h) + 1}] {h.citation}" for h in answer.cited))
        speaker.say(answer.source_line)
    elif not answer.refused:
        tell(speaker, NO_SECTION)
    if verbose:
        t, parts = answer.timings, []
        if answer.rule:
            print(f"Also searched for: {answer.rule}")
        for key, label in (("rewrite_s", "rewriting"), ("retrieval_s", "retrieval"), ("ttft_s", "first token"), ("total_s", "total")):
            if t.get(key) is not None:
                parts.append(f"{label} {t[key]:.2f}s")
        if answer.gated:
            parts.append("gated")
        if graph := answer.graph:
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
    cfg = LLMConfig.from_env(args.provider, args.model)
    if args.stair and cfg.local:
        raise ConfigError("--stair sends every question to Groq, so it does not go together with a model on this computer.")
    # The scope gate asks its router about every question, but only waits for it when the reranker's best score is low.
    retrieval = RetrievalConfig(toc_router="groq:openai/gpt-oss-20b", reranker=RERANKER) if args.stair else RetrievalConfig()
    llm = LLM(cfg, retries=RETRIES) if cfg.local else LLM(cfg, retries=RETRIES, timeout=HOSTED_TIMEOUT_S)
    mode = GraphAgent if args.graph else Agent if args.agent else EchoSight
    return mode(Retriever(retrieval), llm)


def load(args: argparse.Namespace, speaker: Speaker):
    """The assistant, and with --voice the listener. If that fails, one sentence says why."""
    print("Loading Echo-Sight...")
    try:
        with company(speaker, LOADING_CUE_S, "Still loading. The first start downloads about 450 megabytes, which can take a few "
                                             "minutes.", "Still loading."):
            assistant, listener = build_assistant(args), Listener() if args.voice else None
            if not args.question and not args.stair:      # the first search takes about a second longer; --stair would spend a Groq call on it
                assistant.retriever.search("warm up the search models")
            return assistant, listener
    except KeyboardInterrupt:
        speaker.stop()
        raise SystemExit(130) from None
    except ConfigError as error:                   # no API key, an unknown provider, or settings that do not go together
        give_up(speaker, str(error))
    except Exception as error:                     # most often the first start without internet
        if args.verbose:
            raise
        print(f"\n({type(error).__name__}: {error})", file=sys.stderr)
        give_up(speaker, "Echo-Sight could not start. If this is its first start, check the internet connection: it has to "
                         "download its search models.")


def answer_once(assistant, speaker: Speaker, question: str, verbose: bool) -> None:
    try:
        answer_aloud(assistant, speaker, question, None, verbose)
    except KeyboardInterrupt:
        speaker.stop()
        raise SystemExit(130) from None
    except OpenAIError as error:
        give_up(speaker, explain_error(error, assistant.llm))
    wait_for_speech(speaker)


def next_line(speaker: Speaker, prompt: str) -> str:
    """What is typed at the prompt, or was already typed while the last answer was on its way."""
    if not sys.stdin.isatty():                     # lines from a file: nobody is there to interrupt an answer
        wait_for_speech(speaker)
    elif early := typed_early():
        print(prompt + early)
        return early
    return input(prompt).strip()


def converse(assistant, speaker: Speaker, listener: Listener | None, verbose: bool) -> None:
    """Answer questions until somebody says goodbye. Any line and any Enter interrupts the voice."""
    history, asked, last, not_heard, leaving = [], "", None, 0, False
    background = Background(assistant)
    background.start(free_memory=False)
    while True:
        try:
            question = next_line(speaker, "\nPress Enter, then speak. " if listener else "\nQuestion: ")
            leaving = False
            interrupted, heard = speaker.busy, bool(listener and not question)      # a question can be typed in voice mode, too
            speaker.stop()
            if heard:
                speaker.wait()                     # the microphone must not hear the app
                question = listener.listen()
        except EOFError:
            break
        except KeyboardInterrupt:
            if leaving:
                break
            if speaker.busy:
                speaker.stop()
            else:                                  # perhaps meant for a voice that has just stopped by itself
                leaving = True
                tell(speaker, "Press Control C once more to quit.")
            continue
        except MicrophoneError as error:
            print(f"\n({error})", file=sys.stderr)
            report_problem(speaker, "I can't use a microphone on this computer. Please type your questions instead.")
            listener = None
            continue
        if not question and not heard:
            if not interrupted:
                tell(speaker, "Type a question, or type goodbye to quit.")
            continue
        if not question:                           # nothing said, or Enter pressed twice: never a reason to quit
            not_heard += 1
            tell(speaker, "I didn't catch that. Press Enter and try again." if not_heard == 1 else
                          "I still can't hear you. Please check that the microphone is on, and that this program may use it. "
                          "Then press Enter and try again, or type goodbye to quit.")
            continue
        not_heard = 0
        said = command(question)
        if said == "quit":
            break
        if said:
            obey(said, speaker, asked, last)
            continue
        background.question_came.set()
        asked, last = question, None               # if this one is stopped or fails, "repeat that" must not go back to the one before
        try:
            last = answer_aloud(assistant, speaker, question, history, verbose, heard)
        except KeyboardInterrupt:
            speaker.stop()
            tell(speaker, "Stopped.")
            continue
        except OpenAIError as error:
            report_problem(speaker, explain_error(error, assistant.llm))
            continue
        history.append((question, last.text))      # also if it was declined: "and for visitors?" may be about that
        if assistant.llm.calls >= LOCAL_REFRESH_EVERY:
            background.start(free_memory=True)
    speaker.stop()
    tell(speaker, "Goodbye.")
    wait_for_speech(speaker)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    speaker = Speaker(rate=args.rate, enabled=not args.mute)
    assistant, listener = load(args, speaker)
    if args.question:
        answer_once(assistant, speaker, args.question, args.verbose)
        return
    cfg, where = assistant.llm.cfg, ""
    if not cfg.local:
        where = f"Your questions are sent to {urlsplit(cfg.base_url).netloc} to be answered. "
        print("(With --provider ollama, your questions stay on this computer.)")
    tell(speaker, WELCOME.format(how=SPOKEN if listener else TYPED, where=where))
    converse(assistant, speaker, listener, args.verbose)


if __name__ == "__main__":
    main()
