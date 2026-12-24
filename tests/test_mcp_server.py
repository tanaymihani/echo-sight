import asyncio
import json
import time

from mcp.client.client import Client

from echosight import mcp_server
from echosight.agent import SECTION_PASSAGES, Agent
from echosight.chunking import Chunk
from echosight.mcp_server import build_server
from echosight.retrieval import Hit

DOXING = ("Standards of Conduct", "DOXING")
CHUNKS = [Chunk("c0", "Publishing personal information.", "DOXING", DOXING, 9),
          Chunk("c1", "Doxing, continued.", "DOXING", DOXING, 9)]


LONG = [Chunk(f"s{i}", f"Sanction {i}.", "Sanctions", ("Sanctions",), 20) for i in range(9)]


class FakeRetriever:
    chunks = CHUNKS + LONG

    def search(self, query, k=None):
        return [Hit(CHUNKS[1], 0.9), Hit(CHUNKS[0], 0.4)]


def toolbox():
    agent = Agent.__new__(Agent)
    agent.retriever, agent.section_paths = FakeRetriever(), {"6.12": DOXING, "7": ("Sanctions",)}
    return agent


def payload(result):
    structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    return structured if structured else json.loads(result.content[0].text)


def test_tools_and_table_of_contents_over_the_mcp_protocol():
    async def scenario():
        async with Client(build_server(toolbox())) as client:
            listed = await client.list_tools()
            assert {t.name for t in listed.tools} == {"search_code", "read_section"}

            found = payload(await client.call_tool("search_code", {"query": "doxing"}))
            assert [p["number"] for p in found["passages"]] == [1, 2]
            assert found["passages"][0] == {"number": 1, "section": "Standards of Conduct > DOXING", "page": 9,
                                            "text": "Doxing, continued."}

            section = payload(await client.call_tool("read_section", {"number": "6.12"}))
            assert [p["text"] for p in section["passages"]] == ["Publishing personal information.", "Doxing, continued."]
            assert "error" in payload(await client.call_tool("read_section", {"number": "99"}))
            whole = payload(await client.call_tool("read_section", {"number": "7"}))
            assert len(whole["passages"]) == len(LONG) > SECTION_PASSAGES and "note" not in whole

            toc = await client.read_resource("echosight://table-of-contents")
            assert "Doxing" in toc.contents[0].text
    asyncio.run(scenario())


def test_parallel_first_calls_load_the_search_models_once(monkeypatch):
    built = []

    def slow_agent(*_args, **_kwargs):
        built.append(True)
        time.sleep(0.2)
        return toolbox()

    monkeypatch.setattr(mcp_server, "Agent", slow_agent)
    monkeypatch.setattr("echosight.retrieval.Retriever", lambda: None)

    async def scenario():
        async with Client(build_server()) as client:
            return await asyncio.gather(*(client.call_tool("search_code", {"query": "doxing"}) for _ in range(3)))

    results = asyncio.run(scenario())
    assert len(built) == 1 and all(len(payload(r)["passages"]) == 2 for r in results)
