import json
from types import SimpleNamespace

from echosight.agent import Agent, tool_schemas
from echosight.chunking import Chunk
from echosight.llm import Completion
from echosight.retrieval import Hit


def chunk(i, section, path):
    return Chunk(f"c{i}", f"Text of {section} part {i}.", section, path, 9)


DOXING = ("Standards of Conduct", "DOXING")
CHUNKS = [chunk(0, "DOXING", DOXING), chunk(1, "DOXING", DOXING),
          chunk(2, "VANDALISM", ("Standards of Conduct", "VANDALISM"))]


class FakeRetriever:
    chunks = CHUNKS

    def search(self, query, k=None):
        return [Hit(CHUNKS[2], 0.9), Hit(CHUNKS[0], 0.5)]


def call(name, args, id_="t1"):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class FakeLLM:
    """Replays a script of replies; each is (content, tool_calls)."""
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def complete(self, messages, tools=None, tool_choice=None, **_):
        self.seen.append((json.loads(json.dumps(messages, default=str)), tool_choice))
        content, calls = self.script.pop(0)
        return SimpleNamespace(content=content, tool_calls=calls), 100

    def chat(self, messages, **_):
        self.rewrite_prompt = messages[0]["content"]
        return Completion("Is a second graffiti offense worse?", 0.1, 0.2)


def agent_with(script):
    agent = Agent.__new__(Agent)
    agent.retriever, agent.llm = FakeRetriever(), FakeLLM(script)
    agent.numbers = ["0", "6.12"]
    agent.section_paths = {"6.12": DOXING}
    agent.system, agent.tools = "system", tool_schemas(agent.numbers)
    return agent


def test_the_answer_is_corrected_for_listening():
    answer = agent_with([("Yes, graffiti is named in passage 1.", None)]).ask("What counts as vandalism?")
    assert answer.text == "Graffiti is named in the Code."


def test_tool_results_are_numbered_and_cited():
    agent = agent_with([(None, [call("search_code", {"query": "graffiti"})]),
                        ("Graffiti is vandalism [1].", None)])
    answer = agent.ask("Is graffiti a violation?")
    assert [h.chunk.id for h in answer.hits] == ["c2", "c0"]
    assert [h.chunk.section for h in answer.cited] == ["VANDALISM"]
    tool_message = agent.llm.seen[1][0][-1]
    assert tool_message["role"] == "tool" and json.loads(tool_message["content"])["passages"][0]["number"] == 1
    assert answer.tool_calls == [{"tool": "search_code", "args": {"query": "graffiti"}}] and answer.tokens == 200


def test_read_section_keeps_numbers_stable_across_calls():
    agent = agent_with([(None, [call("search_code", {"query": "doxing"})]),
                        (None, [call("read_section", {"number": "6.12"}, "t2")]),
                        ("Doxing is defined there [2][3].", None)])
    answer = agent.ask("What is doxing?")
    # c0 was already passage 2 from the search; read_section adds only c1 as passage 3.
    assert [h.chunk.id for h in answer.hits] == ["c2", "c0", "c1"]
    assert [h.chunk.id for h in answer.cited] == ["c0", "c1"]


def test_model_must_answer_after_the_last_tool_round():
    script = [(None, [call("search_code", {"query": f"q{i}"}, f"t{i}")]) for i in range(3)]
    agent = agent_with(script + [("Final answer [1].", None)])
    answer = agent.ask("Anything?")
    assert agent.llm.seen[-1][1] == "none" and answer.text == "Final answer [1]."


def test_follow_ups_are_rewritten_with_the_conversation():
    agent, understood = agent_with([("Yes [1].", None)]), []
    answer = agent.ask("What about a second offense?", history=[("Is graffiti a violation?", "Yes, it is [1].")], on_question=understood.append)
    assert "Is graffiti a violation?" in agent.llm.rewrite_prompt and understood == ["Is a second graffiti offense worse?"]
    assert agent.llm.seen[0][0][-1] == {"role": "user", "content": "Is a second graffiti offense worse?"}
    assert answer.question == "What about a second offense?"


def test_unknown_section_is_reported_to_the_model():
    agent = agent_with([(None, [call("read_section", {"number": "99"})]), ("I couldn't find that.", None)])
    agent.ask("?")
    assert "unknown tool or section" in agent.llm.seen[1][0][-1]["content"]


def test_arguments_that_are_not_an_object_get_an_error_reply_not_a_crash():
    for arguments in ("null", '"graffiti"', "[1]", "{broken"):
        bad = SimpleNamespace(id="t1", function=SimpleNamespace(name="search_code", arguments=arguments))
        agent = agent_with([(None, [bad]), ("I couldn't find that.", None)])
        agent.ask("?")
        assert "no query" in agent.llm.seen[1][0][-1]["content"]


def test_a_long_section_says_how_much_of_it_is_shown():
    agent, long = agent_with([]), ("Sanctions",)
    agent.section_paths = {"6.12": DOXING, "7": long}
    agent.retriever.chunks = CHUNKS + [chunk(10 + i, "Sanctions", long) for i in range(8)]
    shown = json.loads(agent._run_tool("read_section", {"number": "7"}, []))
    assert len(shown["passages"]) == 6 and "first 6 of this section's 8 passages" in shown["note"]
    whole = json.loads(agent._run_tool("read_section", {"number": 7}, [], section_limit=None))
    assert len(whole["passages"]) == 8 and "note" not in whole
    assert "note" not in json.loads(agent._run_tool("read_section", {"number": "6.12"}, []))
    agent.section_paths |= {"6": ("Standards of Conduct",), "6.12.1": ("Standards of Conduct", "DOXING", "Examples"), "60": ("Records",)}
    assert json.loads(agent._run_tool("read_section", {"number": "6"}, []))["note"].endswith("goes on in 6.12")      # not 60, and not 6.12.1
    agent.section_paths["6.13"] = ("Standards of Conduct", "FAILURE TO COMPLY")
    assert json.loads(agent._run_tool("read_section", {"number": "6"}, []))["note"].endswith("goes on in 6.12 to 6.13")
