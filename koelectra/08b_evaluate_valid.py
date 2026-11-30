"""
08b_evaluate_valid.py  (koelectra 폴더에서 실행)
학습이 끝난 모델(model_koelectra_capstone)을 '검증 데이터'로 라벨별 평가한다.

검증 데이터 = 수업 코드(KOELECTRA-Finetune-capstone.py)가 train_data.txt를
            train_test_split(test_size=0.2, random_state=2026)으로 나눈 20% (449문장)
            → 같은 방법으로 나누므로 학습 때와 똑같은 문장이 뽑힌다.

출력
    - 정확도 (학습 때 마지막 epoch 검증 정확도와 같아야 함)
    - 라벨별 문장 수, 맞힌 문장, 맞힌 비율
    - 모델이 그 라벨로 예측한 문장 중 실제로 그 라벨인 비율
    - 혼동행렬 그림 → images/koelectra_confusion_matrix.png
    - 틀린 문장 목록 → koelectra/valid_errors.csv
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import ElectraForSequenceClassification, ElectraTokenizer, logging

os.chdir(os.path.dirname(os.path.abspath(__file__)))
logging.set_verbosity_error()
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

MODEL_DIR = "model_koelectra_capstone"
TOKENIZER_DIR = "koelectra-base-v3-discriminator"
LABEL_NAMES = ["관계없음", "중립", "부정", "긍정"]

# 1. 수업 코드와 똑같은 방법으로 검증 데이터 찾기
dataset = pd.read_csv("train_data.txt", sep="\t").dropna(axis=0).reset_index(drop=True)
label = dataset["label"].values
_, valid_idx, _, _ = train_test_split(np.arange(len(dataset)), label, test_size=0.2, random_state=2026)
valid = dataset.iloc[valid_idx].reset_index(drop=True)
texts = list(valid["document"].values)
y_true = valid["label"].values

# 2. 예측
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = ElectraTokenizer.from_pretrained(TOKENIZER_DIR)
model = ElectraForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()
y_pred = []
for i in range(0, len(texts), 32):
    batch = tokenizer(texts[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
    y_pred.extend(torch.argmax(logits, dim=1).cpu().numpy())
y_pred = np.array(y_pred)

# 3. 결과 (쉬운 표현으로)
print(f"검증 문장 수: {len(y_true)}")
print(f"정확도: {np.mean(y_true == y_pred):.4f}  ({np.sum(y_true == y_pred)}/{len(y_true)})")
print(f"모두 '관계없음'으로 찍었을 때 정확도: {np.mean(y_true == 0):.4f}\n")
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
print("실제 라벨 | 문장 수 | 맞힌 문장 | 맞힌 비율 | 그 라벨로 예측한 문장 | 그중 실제로 맞은 비율")
for k, name in enumerate(LABEL_NAMES):
    n_true, n_pred, hit = cm[k].sum(), cm[:, k].sum(), cm[k, k]
    print(f"{name:6s} | {n_true:4d} | {hit:4d} | {hit / n_true:6.1%} | {n_pred:4d} | {hit / n_pred if n_pred else 0:6.1%}")
print("\n혼동행렬 (행 = 실제, 열 = 예측, 순서: 관계없음/중립/부정/긍정)")
print(cm)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(4)); ax.set_xticklabels(LABEL_NAMES)
ax.set_yticks(range(4)); ax.set_yticklabels(LABEL_NAMES)
ax.set_xlabel("모델 예측"); ax.set_ylabel("실제 라벨"); ax.set_title(f"검증 데이터 혼동행렬 ({len(y_true)}문장)")
for r in range(4):
    for c in range(4):
        ax.text(c, r, cm[r, c], ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "black")
plt.colorbar(im)
plt.tight_layout()
os.makedirs("../images", exist_ok=True)
plt.savefig("../images/koelectra_confusion_matrix.png", dpi=200)

err = valid.assign(pred=y_pred)
err = err[err["label"] != err["pred"]].copy()
err["label"] = err["label"].map(dict(enumerate(LABEL_NAMES)))
err["pred"] = err["pred"].map(dict(enumerate(LABEL_NAMES)))
err.to_csv("valid_errors.csv", index=False, encoding="utf-8-sig")
print("\n혼동행렬 그림 → images/koelectra_confusion_matrix.png")
print(f"틀린 문장 {len(err)}개 → koelectra/valid_errors.csv")
