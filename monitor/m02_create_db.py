"""
m02_create_db.py  (수업 m02_create_ynat_db.py 구조를 그대로 따름)
KoELECTRA 분류 결과 + 문장 정보(언론사·날짜·정책 영역)를 SQLite 데이터베이스로 만든다.

입력: ../data/processed/sentences.csv, ../koelectra/predictions_all.csv
출력: database/monitor.db  (기사 원문 문장이 들어 있으므로 GitHub에 올리지 않음)
"""
from pathlib import Path
import sqlite3

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SENT_PATH = BASE_DIR.parent / "data" / "processed" / "sentences.csv"
PRED_PATH = BASE_DIR.parent / "koelectra" / "predictions_all.csv"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "monitor.db"

# 1. 파일 읽기 + 합치기 (sent_id 기준)
sent = pd.read_csv(SENT_PATH, dtype=str, keep_default_na=False)
pred = pd.read_csv(PRED_PATH, dtype={"sent_id": str})
df = sent.merge(pred[["sent_id", "pred"]], on="sent_id", how="inner")
print("문장 수:", len(df))

# 2. 데이터베이스 폴더 생성 + 연결
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
connection = sqlite3.connect(DATABASE_PATH)
cursor = connection.cursor()

# 3. 테이블 생성 (기존 테이블은 삭제)
cursor.execute("DROP TABLE IF EXISTS sentences")
cursor.execute(
    """
    CREATE TABLE sentences (
        sent_id TEXT PRIMARY KEY,
        press TEXT NOT NULL,          -- 언론사
        outlet_lean TEXT NOT NULL,    -- 언론 성향 (진보/보수/경제)
        article_type TEXT,            -- 스트레이트 / 사설·칼럼·기고
        pub_date TEXT NOT NULL,       -- 발행일 YYYY-MM-DD
        title TEXT,                   -- 기사 제목
        sentence TEXT NOT NULL,       -- 문장
        policy_area TEXT,             -- 정책 영역 (여러 개면 ; 로 구분)
        area_source TEXT,             -- 영역 태그 근거 (직접 = 문장에 키워드가 직접 있음)
        label TEXT NOT NULL           -- KoELECTRA 분류 결과 (긍정/부정/중립/관계없음)
    )
    """
)

# 4. 데이터 삽입
rows = list(df[["sent_id", "press", "outlet_lean", "article_type", "pub_date", "title",
                "sentence", "policy_area", "area_source", "pred"]].itertuples(index=False, name=None))
cursor.executemany("INSERT INTO sentences VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
connection.commit()
print(f"문장 {len(rows):,}개를 sentences 테이블에 적재 완료")

# 5. 확인: 라벨별 문장 수
cursor.execute("SELECT label, COUNT(*) FROM sentences GROUP BY label ORDER BY COUNT(*) DESC")
for label, n in cursor.fetchall():
    print(label, n)
connection.close()
