"""
11_sample_article.py
기사 한 건을 골라 본문 전체 문장과 모델 예측 라벨을 순서대로 정리한다 (보고서 3.1절 샘플용).

입력
    data/processed/sentences.csv      정제 문장 (기사 본문을 나눈 것)
    koelectra/predictions_all.csv     KoELECTRA 전체 분류 결과
출력
    화면 출력 + results/sample_article.md  (README에 붙여 넣을 수 있는 마크다운)

주의: 출력에는 기사 원문 문장이 들어간다. results/sample_article.md는 .gitignore에 추가되어 있어
      GitHub에 자동으로 올라가지 않는다. README에 붙일지는 저작권을 고려해 직접 결정한다.
실행:  python src/11_sample_article.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# 샘플 기사 선택: 기사 제목에 들어 있는 단어로 고른다 (여러 개면 첫 번째)
TITLE_KEYWORD = "육아 인프라 확충보다 출산장려금"

sent = pd.read_csv(ROOT / "data/processed/sentences.csv", dtype=str, keep_default_na=False)
pred = pd.read_csv(ROOT / "koelectra/predictions_all.csv", dtype={"sent_id": str})
df = sent.merge(pred[["sent_id", "pred"]], on="sent_id", how="inner")

hit = df[df["title"].str.contains(TITLE_KEYWORD, regex=False)]
if hit.empty:
    raise SystemExit(f"제목에 '{TITLE_KEYWORD}'가 들어간 기사가 없습니다.")
aid = hit["aid"].iloc[0]
art = df[df["aid"] == aid].sort_values("sent_id").reset_index(drop=True)
art["번호"] = range(1, len(art) + 1)


def to_ranges(nums):
    """[1,2,3,5,7,8] -> '1~3, 5, 7~8'"""
    out, start, prev = [], None, None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}" if start == prev else f"{start}~{prev}")
            start = prev = n
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}~{prev}")
    return ", ".join(out)


info = art.iloc[0]
lines = [f"**{info['press']} {info['pub_date']} 「{info['title']}」** (본문 {len(art)}문장)", ""]

# 1) 라벨별 문장 번호 요약 (예: 긍정 1~2 / 중립 3~20 / 부정 21 / 관계없음 22)
summary = []
for lab in ["긍정", "부정", "중립", "관계없음"]:
    nums = art.loc[art["pred"] == lab, "번호"].tolist()
    if nums:
        summary.append(f"{lab} {to_ranges(nums)} ({len(nums)}문장)")
lines += ["- " + " / ".join(summary), ""]

# 2) 문장 전체와 라벨
lines += ["| 번호 | 문장 | 모델 예측 |", "|---|---|---|"]
for _, r in art.iterrows():
    text = r["sentence"].replace("|", "｜").replace("~", "\\~")
    lines.append(f"| {r['번호']} | {text} | {r['pred']} |")

md = "\n".join(lines)
print(md)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/sample_article.md").write_text(md, encoding="utf-8")
print("\n저장: results/sample_article.md")
