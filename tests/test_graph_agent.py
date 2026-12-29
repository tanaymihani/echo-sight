import json

from echosight.chunking import Chunk
import pytest

from echosight.graph_agent import GraphAgent, GraphCaps, route_after_verifier, trace_line
from echosight.llm import Completion
from echosight.prompts import REFUSAL
from echosight.rag import cited_numbers
from echosight.retrieval import Hit

PATH = ("Standards of Conduct", "VANDALISM")
CHUNKS = [Chunk(f"c{i}", f"Vandalism text {i}.", "VANDALISM", PATH, 12) for i in range(3)]


class FakeRetriever:
    chunks = CHUNKS

    def search(self, query, k=None):
        return [Hit(CHUNKS[0], 0.9), Hit(CHUNKS[1], 0.5)]


class FakeLLM:
    """Replays scripted replies in call order: planner, answerer, verifier, ... Each call reports 100 tokens."""
    name = "fake/model"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, on_text=None, max_tokens=None, temperature=None, json_mode=False):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        return Completion(json.dumps(reply) if isinstance(reply, dict) else reply, 0.1, 0.2, 80, 20)


PLAN = {"searches": ["graffiti vandalism"]}
OK = {"supported": True, "problems": []}
BAD = {"supported": False, "problems": ["the second sentence is not in the passages"]}


def run(replies, caps=GraphCaps()):
    agent = GraphAgent(FakeRetriever(), FakeLLM(replies), caps)
    return agent, agent.ask("Is graffiti a violation?")


def test_routing_rules():
    caps = GraphCaps(max_iterations=2)
    assert route_after_verifier({"verdict": "pass", "iteration": 0}, caps) == "end"
    assert route_after_verifier({"verdict": "fail", "iteration": 0}, caps) == "retry"
    assert route_after_verifier({"verdict": "fail", "iteration": 1}, caps) == "retry"
    assert route_after_verifier({"verdict": "fail", "iteration": 2}, caps) == "abstain"
    assert route_after_verifier({"verdict": "fail", "iteration": 0, "cap": "max_tokens"}, caps) == "abstain"
    assert route_after_verifier({"verdict": "pass", "iteration": 0, "cap": "max_tokens"}, caps) == "end"


def test_pass_goes_to_end():
    _, answer = run([PLAN, "Graffiti is vandalism [1].", OK])
    assert answer.text == "Graffiti is vandalism [1]."
    assert answer.graph["nodes"] == ["planner", "tools", "answerer", "verifier", "finish"]
    assert answer.graph["iterations"] == 0 and not answer.graph["abstained"]
    assert [h.chunk.id for h in answer.cited] == ["c0"]
    assert answer.tokens == 300 and answer.graph["cost_usd"] > 0


def test_fail_goes_back_to_the_planner_with_notes():
    agent, answer = run([PLAN, "Graffiti is vandalism [1]. It costs $500 [2].", BAD,
                         {"searches": ["defacement of property"]}, "Graffiti is vandalism [1].", OK])
    assert answer.graph["nodes"].count("planner") == 2 and answer.graph["iterations"] == 1
    assert answer.text == "Graffiti is vandalism [1]."
    assert answer.graph["first_draft"].endswith("[2].")
    retry_planner_prompt = agent.llm.calls[3][0]["content"]
    assert "failed review: the second sentence is not in the passages" in retry_planner_prompt


def test_the_answer_is_corrected_for_listening():
    answer = GraphAgent(FakeRetriever(), FakeLLM([PLAN, "Yes, graffiti is vandalism [1].", OK])).ask("What counts as vandalism?")
    assert answer.text == "Graffiti is vandalism [1]."


def test_repeated_failure_abstains_with_refusal():
    replies = [PLAN, "Claim [1].", BAD] * 3
    _, answer = run(replies)
    assert answer.text == REFUSAL and answer.graph["abstained"]
    assert answer.graph["iterations"] == 2 and [v["verdict"] for v in answer.graph["verdicts"]] == ["fail"] * 3
    assert answer.graph["cap"] is None


def test_token_cap_abstains_and_is_recorded():
    _, answer = run([PLAN, "Graffiti is vandalism [1].", OK], GraphCaps(max_tokens=150))
    assert answer.text == REFUSAL and answer.graph["cap"] == "max_tokens"
    assert answer.graph["nodes"][-1] == "abstain"


def test_a_verified_answer_is_kept_when_checking_it_crosses_the_token_cap():
    _, answer = run([PLAN, "Graffiti is vandalism [1].", OK], GraphCaps(max_tokens=250))
    assert answer.text == "Graffiti is vandalism [1]." and not answer.graph["abstained"]
    assert answer.graph["cap"] == "max_tokens" and answer.tokens == 300


@pytest.mark.parametrize("plan, query", [
    ({"searches": "graffiti", "sections": None}, "graffiti"),                  # a bare string is one search
    ({"searches": None, "sections": 5}, "Is graffiti a violation?"),           # nothing usable: search the question
    ("", "Is graffiti a violation?"),                                          # Groq rejected the reply as invalid JSON
])
def test_odd_plans_still_lead_to_a_lookup(plan, query):
    _, answer = run([plan, "Graffiti is vandalism [1].", OK])
    assert [c["args"] for c in answer.graph["tool_calls"]] == [{"query": query}]
    assert answer.text == "Graffiti is vandalism [1]."


def test_an_unusable_review_is_asked_for_once_more():
    agent, answer = run([PLAN, "Graffiti is vandalism [1].", "", OK])
    assert answer.text == "Graffiti is vandalism [1]." and answer.graph["iterations"] == 0
    assert len(agent.llm.calls) == 4 and answer.tokens == 400                  # both reviews are counted


def test_an_answer_that_could_not_be_checked_does_not_pass():
    _, answer = run([PLAN, "Claim [1].", "It looks fine.", {"problems": None}] * 3)
    assert answer.text == REFUSAL and answer.graph["abstained"]
    assert all(v["reasons"] == ["the answer could not be checked"] and not v["llm_checked"]
               for v in answer.graph["verdicts"])


def test_false_written_as_a_string_is_a_rejection():
    _, answer = run([PLAN, "It costs $500 [1].", {"supported": "false", "problems": "the $500 fine is made up"},
                     PLAN, "Graffiti is vandalism [1].", OK])
    assert answer.graph["verdicts"][0]["reasons"] == ["the $500 fine is made up"]
    assert answer.text == "Graffiti is vandalism [1]."


def test_tool_call_cap_abstains():
    _, answer = run([{"searches": ["a", "b"]}], GraphCaps(max_tool_calls=1))
    assert answer.graph["cap"] == "max_tool_calls" and answer.text == REFUSAL
    assert len(answer.graph["tool_calls"]) == 1


def test_step_cap_abstains():
    _, answer = run([PLAN, "Graffiti is vandalism [1].", OK], GraphCaps(max_steps=2))
    assert answer.graph["cap"] == "max_steps" and answer.graph["nodes"][-1] == "abstain"


def test_citations_to_unretrieved_passages_are_rejected_without_an_llm_call():
    agent, answer = run([PLAN, "Graffiti is vandalism [9].", {"searches": ["vandalism"]},
                         "Graffiti is vandalism [2].", OK])
    first = answer.graph["verdicts"][0]
    assert first["verdict"] == "fail" and not first["llm_checked"]
    assert "cites passage 9, but only 2 passages were retrieved" in first["reasons"]
    assert all(0 < n <= len(answer.hits) for n in cited_numbers(answer.text))


def test_a_refusal_gets_one_more_look_and_no_extra_answer_when_nothing_new_is_found():
    agent, answer = run([PLAN, REFUSAL, PLAN])
    assert answer.text == REFUSAL and not answer.graph["abstained"]
    assert [v["verdict"] for v in answer.graph["verdicts"]] == ["fail", "pass"]
    assert len(agent.llm.calls) == 3          # planner, answerer, planner: the second answer was skipped


def test_follow_ups_are_rewritten_with_the_conversation():
    agent, understood = GraphAgent(FakeRetriever(), FakeLLM(["Is a second graffiti offense worse?", PLAN, "Yes [1].", OK])), []
    answer = agent.ask("What about a second offense?", history=[("Is graffiti a violation?", "Yes, it is [1].")], on_question=understood.append)
    assert understood == ["Is a second graffiti offense worse?"]
    rewrite, planner = agent.llm.calls[0], agent.llm.calls[1]
    assert "Is graffiti a violation?" in rewrite[0]["content"]
    assert planner[-1]["content"] == "Is a second graffiti offense worse?"
    assert answer.question == "What about a second offense?" and answer.text == "Yes [1]."


def test_a_shortened_refusal_gets_another_look_and_is_still_reported_as_a_refusal():
    short = "I couldn't find that in the Code of Conduct."
    _, answer = run([PLAN, short] * 3)
    assert [v["verdict"] for v in answer.graph["verdicts"]] == ["fail"] * 3      # as in the evaluated runs
    assert answer.refused and answer.text == REFUSAL


def test_one_trace_line_per_question(tmp_path):
    path = tmp_path / "graph.trace.jsonl"
    agent = GraphAgent(FakeRetriever(), FakeLLM([PLAN, "A [1].", OK, PLAN, "B [2].", OK]))
    for qid in ("a1", "a2"):
        answer = agent.ask(f"question {qid}")
        with path.open("a") as f:
            f.write(json.dumps(trace_line(qid, f"question {qid}", answer)) + "\n")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["id"] for line in lines] == ["a1", "a2"]
    for line in lines:
        assert {"nodes", "tool_calls", "passage_ids", "verdicts", "tokens", "latency_s", "cap"} <= line.keys()
        assert line["tool_calls"][0] == {"tool": "search_code", "args": {"query": "graffiti vandalism"},
                                         "passages": [1, 2]}
