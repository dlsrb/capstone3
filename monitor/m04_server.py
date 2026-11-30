"""
m04_server.py  (수업 m04_ynat_server.py 구조를 그대로 따름)
m03의 조회 함수 3개를 MCP 도구로 등록한다.
"""
from mcp.server import MCPServer

from m03_queries import (
    AreaName, GroupName, LabelName, LeanName,
    list_options as db_list_options,
    search_sentences as db_search_sentences,
    tone_summary as db_tone_summary,
)

mcp = MCPServer("저출생 보도 모니터링 서버")


@mcp.tool()
def list_options() -> dict:
    """검색에 쓸 수 있는 정책 영역, 언론사(성향), 기간, 라벨 목록을 조회한다."""
    return db_list_options()


@mcp.tool()
def tone_summary(group_by: GroupName, keyword: str | None = None,
                 start_date: str | None = None, end_date: str | None = None) -> list[dict]:
    """
    저출생 관련 기사 문장의 긍정·부정·중립 문장 수와 비율을 집단별로 집계한다. ('관계없음' 문장은 제외)

    Args:
        group_by: 정책영역, 언론사, 언론성향, 연도 중 하나.
        keyword: 문장에 이 단어가 들어간 경우만 집계 (예: 늘봄, 부모급여). 생략 가능.
        start_date: 시작일 YYYY-MM-DD. 생략 가능.
        end_date: 종료일 YYYY-MM-DD. 생략 가능.
    """
    return db_tone_summary(group_by=group_by, keyword=keyword, start_date=start_date, end_date=end_date)


@mcp.tool()
def search_sentences(keyword: str | None = None, label: LabelName | None = None,
                     area: AreaName | None = None, lean: LeanName | None = None,
                     start_date: str | None = None, end_date: str | None = None,
                     limit: int = 10) -> list[dict]:
    """
    조건에 맞는 기사 문장을 최신순으로 검색한다.

    Args:
        keyword: 문장에서 찾을 단어. 생략 가능.
        label: 긍정, 부정, 중립 중 하나. 생략하면 모두.
        area: 현금 지원, 육아휴직·근로시간, 보육·돌봄, 주거, 교육비, 일·가정 양립 중 하나. 생략 가능.
        lean: 진보, 보수, 경제 중 하나. 생략 가능.
        start_date: 시작일 YYYY-MM-DD. 생략 가능.
        end_date: 종료일 YYYY-MM-DD. 생략 가능.
        limit: 반환할 최대 문장 수. 1부터 20까지.
    """
    return db_search_sentences(keyword=keyword, label=label, area=area, lean=lean,
                               start_date=start_date, end_date=end_date, limit=limit)


if __name__ == "__main__":
    mcp.run(transport="stdio")
