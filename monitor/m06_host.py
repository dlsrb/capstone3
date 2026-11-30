"""
m06_host.py  (수업 m06_ynat_host.py를 그대로 쓰고 서버 경로·시스템 프롬프트·반복 질문만 바꿈)
Gemini가 질문을 보고 MCP 도구(m04_server.py)를 골라 실행한 뒤, 결과로 답한다.
준비: 이 폴더에 .env 파일을 만들고 GEMINI_API_KEY=키값 을 적는다 (수업 때와 같음)
"""
import asyncio
import os
import sys
from pathlib import Path
from pprint import pprint

import mcp_types as mcp_types
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# 1. 기본 설정 : host 실행과 동시에 서버를 실행함 (원칙적으로는 서버가 실행되어있다고 가정)
BASE_DIR = Path(__file__).resolve().parent
SERVER_PATH = BASE_DIR / "m04_server.py"
MODEL_NAME = "gemini-3.1-flash-lite"

SYSTEM_PROMPT = """
당신은 저출생 관련 뉴스 기사 문장 데이터베이스를 조회하는 도우미입니다.
각 문장은 KoELECTRA 모델이 긍정/부정/중립/관계없음으로 분류한 결과를 가지고 있습니다.

사용자의 요청에 답하기 위해 데이터베이스 조회가 필요하면
제공된 도구 중 가장 적절한 도구를 선택하세요.
- 비율·건수 비교 질문 → tone_summary
- 실제 문장·기사를 보여달라는 질문 → search_sentences
- 어떤 조건을 쓸 수 있는지 묻는 질문 → list_options

도구가 제공한 결과만 근거로 답하세요. 결과에 없는 내용을 추측하지 마세요.
검색 결과가 없으면 없다고 명확하게 말하세요.
분류 결과는 모델 예측이므로 오차가 있을 수 있다는 점을 필요할 때 짧게 알려주세요.
문장, 언론사, 날짜, 분류 결과를 읽기 쉽게 정리하세요.

현재 단계에서는 한 번의 도구 호출만 선택하세요.
"""

# 2. MCP 서버 실행
# 로컬 컴퓨터에 python m04_ynat_server.py를 실행했다면 필요없으나
# 이 경우에는 세팅이 복잡할 수 있음
def create_server_params() -> StdioServerParameters:
    if not SERVER_PATH.exists():
        raise FileNotFoundError(f"MCP 서버 파일을 찾을 수 없습니다: {SERVER_PATH}")
    return StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])

# 3. MCP 도구를 Gemini 도구 형식으로 변환
def convert_mcp_tools_to_gemini(mcp_tools: list) -> genai_types.Tool:
    """
    MCP 서버에서 발견한 도구 정보를 Gemini Function Declaration 형식 변환
    """
    function_declarations = []
    for tool in mcp_tools:
        declaration = genai_types.FunctionDeclaration(
            name=tool.name,
            description=tool.description or "",
            parameters_json_schema=tool.input_schema
        )
        function_declarations.append(declaration)

    return genai_types.Tool(function_declarations=function_declarations)

# 4. MCP 실행 결과를 Gemini에 전달할 형태로 변환
def convert_mcp_result(result) -> dict:
    """
    MCP CallToolResult를 Gemini function response에 넣을 수 있는 딕셔너리 변환
    """
    if result.structured_content is not None:
        data = result.structured_content
    else:
        data = []
        for block in result.content:
            if isinstance(block, mcp_types.TextContent):
                data.append(block.text)
            else:
                data.append(block.model_dump(mode="json"))
    return {
        "is_error" : bool(result.is_error),
        "data" : data
    }

# [변경] 질문 1개를 처리하는 부분(원래 4~7단계)을 함수로 분리해 반복 호출
async def answer_one(gemini_client, session, gemini_tool, user_input: str) -> None:
    user_content = genai_types.Content(
        role="user",
        parts=[genai_types.Part.from_text(text=user_input)]
    )

    # Gemini에게 도구 목록과 사용자 질문을 전달
    print("=== 5. Gemini 도구 선택 요청 ===")
    first_response = await gemini_client.aio.models.generate_content(
        model=MODEL_NAME,
        contents=[user_content],
        config=genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            tools=[gemini_tool],
            automatic_function_calling=(
                genai_types.AutomaticFunctionCallingConfig(disable=True)
            )
        )
    )
    function_calls = first_response.function_calls or []
    # Gemini가 도구 선택을 안할 경우
    if not function_calls:
        print("Gemini 도구 선택 안함, 직접 응답합니다.")
        print(first_response.text)
        return

    function_call = function_calls[0]
    tool_name = function_call.name
    tool_arguments = dict(function_call.args or {})

    print("Gemini가 선택한 도구 : ", tool_name)
    print("Gemini가 생성한 파라메터(인자) : ")
    pprint(tool_arguments)

    print("=== 6. MCP 도구 실행 ===")
    mcp_result = await session.call_tool(tool_name, arguments=tool_arguments)
    tool_result_data = convert_mcp_result(mcp_result)

    # 도구 결과를 Gemini 답변 형식으로 변환
    function_response_part = genai_types.Part.from_function_response(
        name=tool_name,
        response={"result": tool_result_data}
    )
    function_response_content = genai_types.Content(
        role="tool", parts=[function_response_part]
    )
    function_call_content = first_response.candidates[0].content

    print("=== 7. Gemini 최종 답변 생성 ===")
    final_response = await gemini_client.aio.models.generate_content(
        model=MODEL_NAME,
        contents=[user_content, function_call_content, function_response_content],
        config=genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            tools=[gemini_tool],
            tool_config=genai_types.ToolConfig(
                function_calling_config=genai_types.FunctionCallingConfig(mode="NONE")
            )
        )
    )
    print("=== 최종 답변 ===")
    print(final_response.text)


async def run_host() -> None:
    """Gemini와 MCP를 연결한 호스트 앱을 실행한다."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(".env 파일에서 GEMINI_API_KEY를 찾을 수 없습니다.")

    gemini_client = genai.Client(api_key=api_key)

    server_params = create_server_params()
    print("=== 1. 호스트 애플리케이션 시작 ===")
    print("Gemini 모델 : ", MODEL_NAME)
    print("MCP 서버: ", SERVER_PATH)

    # MCP 서버 실행 및 MCP 클라이언트 연결
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            print("=== 2. MCP 세션(서버, 클라이언트) 초기화")
            await session.initialize()
            print("MCP 서버 연결 완료")

            # MCP 도구 목록을 받아온다
            print("=== 3. MCP 도구 목록 조회 ===")
            tools_result = await session.list_tools()
            mcp_tools = tools_result.tools
            print("발견한 도구 수 :", len(mcp_tools))
            gemini_tool = convert_mcp_tools_to_gemini(mcp_tools)

            # [변경] 질문을 계속 받을 수 있게 반복 (종료/q/빈 입력이면 끝)
            print("=== 4. 사용자 입력 (끝내려면 '종료' 또는 q 입력) ===")
            while True:
                user_input = input("\n저출생 보도 데이터베이스에 질문하세요: ").strip()
                if user_input in ("", "종료", "q", "Q", "exit"):
                    print("질문을 끝냅니다.")
                    break
                # [변경] 한 질문에서 오류가 나도 프로그램이 멈추지 않게 함
                try:
                    await answer_one(gemini_client, session, gemini_tool, user_input)
                except Exception as e:
                    print("오류가 발생했습니다:", e)
    print("=== 8. 호스트 애플리케이션 종료 ===")


def main():
    asyncio.run(run_host())

if __name__ == "__main__":
    main()