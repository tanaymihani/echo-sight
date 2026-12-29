"""MCP server that exposes Echo-Sight's lookup tools over stdio.

    python -m echosight.mcp_server

Any MCP client (Claude Desktop, Claude Code, an IDE agent) can then call `search_code` and `read_section`
on Northeastern University's Code of Student Conduct, and read the table of contents as a resource. The
tools are the same ones the tool-calling agent and the LangGraph graph use (echosight/agent.py), and the
server needs no model or API key: only the local retriever.
"""

import json
import threading
from types import SimpleNamespace

from mcp.server.mcpserver import MCPServer

from echosight.agent import Agent, toc_text

INSTRUCTIONS = ("Look things up in Northeastern University's Code of Student Conduct. Use search_code first; "
                "use read_section with a number from the table-of-contents resource to read a section. Its note "
                "names the sections inside it, if there are any: read those too.")


def build_server(toolbox: Agent | None = None) -> MCPServer:
    """The MCP server. `toolbox` is an Agent whose tools to expose (built lazily from the real index if None)."""
    server = MCPServer("echo-sight", instructions=INSTRUCTIONS)
    lock = threading.Lock()     # clients may call tools in parallel: load the models once, search one at a time

    def run(name: str, args: dict) -> dict:
        nonlocal toolbox
        with lock:
            if toolbox is None:
                from echosight.retrieval import Retriever
                toolbox = Agent(Retriever(), llm=SimpleNamespace(name="tools-only"))      # no model calls
            return json.loads(toolbox._run_tool(name, args, [], section_limit=None))

    @server.tool(description="Search the Code of Student Conduct. Returns the most relevant passages, "
                             "each with a number, its section and its page.")
    def search_code(query: str) -> dict:
        return run("search_code", {"query": query})

    @server.tool(description="Read one section of the Code by its number in the table of contents, for "
                             "example 6.3.3. The echosight://table-of-contents resource lists the numbers.")
    def read_section(number: str) -> dict:
        return run("read_section", {"number": number})

    @server.resource("echosight://table-of-contents", name="table-of-contents", mime_type="text/plain",
                     description="Numbered table of contents of the Code of Student Conduct")
    def table_of_contents() -> str:
        return toc_text()

    return server


def main():
    build_server().run("stdio")


if __name__ == "__main__":
    main()
