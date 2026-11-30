"""
m03_queries.py  (수업 m03_ynat_queries.py 구조를 그대로 따름)
monitor.db를 조회하는 함수 3개. MCP 서버(m04)가 이 함수들을 도구로 등록한다.
"""
from pathlib import Path
from pprint import pprint
from typing import Literal
import sqlite3

LabelName = Literal["긍정", "부정", "중립"]
AreaName = Literal["현금 지원", "육아휴직·근로시간", "보육·돌봄", "주거", "교육비", "일·가정 양립"]
LeanName = Literal["진보", "보수", "경제"]
GroupName = Literal["정책영역", "언론사", "언론성향", "연도"]

VALID_LABELS = {"긍정", "부정", "중립"}
VALID_AREAS = {"현금 지원", "육아휴직·근로시간", "보육·돌봄", "주거", "교육비", "일·가정 양립"}
VALID_LEANS = {"진보", "보수", "경제"}
GROUP_COLUMN = {"언론사": "press", "언론성향": "outlet_lean", "연도": "substr(pub_date, 1, 4)"}

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "database" / "monitor.db"


def connect_db() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# 1. 사용할 수 있는 조건(정책 영역, 언론사, 기간) 목록
def list_options() -> dict:
    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute("SELECT DISTINCT press, outlet_lean FROM sentences ORDER BY outlet_lean, press")
    presses = [dict(r) for r in cursor.fetchall()]
    cursor.execute("SELECT MIN(pub_date) AS start, MAX(pub_date) AS end, COUNT(*) AS n FROM sentences")
    period = dict(cursor.fetchone())
    connection.close()
    return {"정책영역": sorted(VALID_AREAS), "언론사": presses, "기간": period,
            "라벨": ["긍정", "부정", "중립", "관계없음"]}


# 2. 집단별 긍정·부정·중립 문장 수와 비율 ('관계없음' 제외)
def tone_summary(group_by: GroupName, keyword: str | None = None,
                 start_date: str | None = None, end_date: str | None = None) -> list[dict]:
    if group_by not in {"정책영역", "언론사", "언론성향", "연도"}:
        raise ValueError("group_by는 정책영역, 언론사, 언론성향, 연도 중 하나입니다.")
    where = ["label != '관계없음'"]
    parameters = []
    if keyword:
        where.append("sentence LIKE ?"); parameters.append(f"%{keyword.strip()}%")
    if start_date:
        where.append("pub_date >= ?"); parameters.append(start_date)
    if end_date:
        where.append("pub_date <= ?"); parameters.append(end_date)

    connection = connect_db()
    cursor = connection.cursor()
    results = []
    if group_by == "정책영역":
        # 정책 영역은 문장에 키워드가 직접 있는 경우(area_source='직접')만 센다 (보고서 7.1절과 같은 기준)
        for area in sorted(VALID_AREAS):
            sql = f"""
                SELECT label, COUNT(*) AS n FROM sentences
                WHERE {' AND '.join(where)} AND area_source = '직접' AND policy_area LIKE ?
                GROUP BY label
            """
            cursor.execute(sql, parameters + [f"%{area}%"])
            counts = {r["label"]: r["n"] for r in cursor.fetchall()}
            results.append({"group": area, **counts})
    else:
        col = GROUP_COLUMN[group_by]
        sql = f"""
            SELECT {col} AS grp, label, COUNT(*) AS n FROM sentences
            WHERE {' AND '.join(where)}
            GROUP BY grp, label ORDER BY grp
        """
        cursor.execute(sql, parameters)
        table = {}
        for r in cursor.fetchall():
            table.setdefault(r["grp"], {})[r["label"]] = r["n"]
        results = [{"group": g, **c} for g, c in table.items()]
    connection.close()

    for row in results:                                   # 비율 계산
        total = sum(row.get(k, 0) for k in ("긍정", "부정", "중립"))
        row["전체"] = total
        for k in ("긍정", "부정", "중립"):
            row.setdefault(k, 0)
            row[f"{k}_비율"] = round(row[k] / total, 3) if total else None
    return results


# 3. 조건에 맞는 문장 검색
def search_sentences(keyword: str | None = None, label: LabelName | None = None,
                     area: AreaName | None = None, lean: LeanName | None = None,
                     start_date: str | None = None, end_date: str | None = None,
                     limit: int = 10) -> list[dict]:
    ###### 입력 오류 체크
    if label is not None and label not in VALID_LABELS:
        raise ValueError(f"label은 {sorted(VALID_LABELS)} 중 하나입니다.")
    if area is not None and area not in VALID_AREAS:
        raise ValueError(f"area는 {sorted(VALID_AREAS)} 중 하나입니다.")
    if lean is not None and lean not in VALID_LEANS:
        raise ValueError(f"lean은 {sorted(VALID_LEANS)} 중 하나입니다.")
    if limit < 1 or limit > 20:
        raise ValueError("limit는 1부터 20사이입니다.")

    sql = """
        SELECT pub_date, press, outlet_lean, title, sentence, label, policy_area
        FROM sentences
        WHERE label != '관계없음'
    """
    parameters = []
    if keyword:
        sql += " AND sentence LIKE ?"; parameters.append(f"%{keyword.strip()}%")
    if label:
        sql += " AND label = ?"; parameters.append(label)
    if area:
        sql += " AND policy_area LIKE ?"; parameters.append(f"%{area}%")
    if lean:
        sql += " AND outlet_lean = ?"; parameters.append(lean)
    if start_date:
        sql += " AND pub_date >= ?"; parameters.append(start_date)
    if end_date:
        sql += " AND pub_date <= ?"; parameters.append(end_date)
    sql += " ORDER BY pub_date DESC LIMIT ?"
    parameters.append(limit)

    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute(sql, parameters)
    rows = cursor.fetchall()
    connection.close()
    return [dict(row) for row in rows]


def main():
    pprint(list_options())
    pprint(tone_summary("언론성향", start_date="2023-01-01"))
    for r in search_sentences(keyword="늘봄", label="부정", limit=3):
        pprint(r)


if __name__ == "__main__":
    main()
