"""
m05_client.py  (수업 m05_ynat_client.py 구조를 그대로 따름)
Gemini 없이 MCP 서버의 도구가 잘 동작하는지 확인한다.
"""
import asyncio
import sys
from pathlib import Path
from pprint import pprint
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

BASE_DIR = Path(__file__).resolve().parent
SERVER_PATH = BASE_DIR / "m04_server.py"


def print_tool_result(title: str, result) -> None:
    print(f"\n=== {title} ===")
    print("오류 여부: ", result.is_error)
    if result.structured_content is not None:
        pprint(result.structured_content)
    else:
        for block in result.content:
            print(block.text if isinstance(block, types.TextContent) else block)


async def run_client() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("서버에 등록된 도구:", [t.name for t in tools.tools])

            print_tool_result("list_options", await session.call_tool("list_options", arguments={}))
            print_tool_result("tone_summary (언론성향, 2023년 이후)",
                              await session.call_tool("tone_summary", arguments={"group_by": "언론성향",
                                                                                 "start_date": "2023-01-01"}))
            print_tool_result("search_sentences (늘봄, 부정, 3개)",
                              await session.call_tool("search_sentences", arguments={"keyword": "늘봄",
                                                                                     "label": "부정", "limit": 3}))


def main():
    asyncio.run(run_client())


if __name__ == "__main__":
    main()
