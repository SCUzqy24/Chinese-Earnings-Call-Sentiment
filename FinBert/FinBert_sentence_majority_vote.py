"""
FinBERT 三分类句子预测 + 回答级多数投票评价

功能：
1. 读取人工标注的 data.csv（默认列：sentence、label）。
2. 按中文/英文句末标点切分管理层完整回答，并保留原回答 ID。
3. 使用原始中文 FinBERT 三分类模型逐句预测：Neutral / Positive / Negative。
4. 按正负句子数量多数投票，聚合回回答级标签。
5. 与人工二分类标签比较，计算六项指标并输出混淆矩阵、ROC 曲线及类别分布。

"""

import os
import re
import json
import random
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
)

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from modelscope import snapshot_download

warnings.filterwarnings("ignore")


# ============================================================
# 1. 参数设置（按实际数据修改）
# ============================================================

MODEL_ID = snapshot_download(
    "finbert-tone-chinese"
)
DATA_PATH = "data.csv"
OUTPUT_DIR = "./finbert_sentence_majority_output"

TEXT_COLUMN = "sentence"
LABEL_COLUMN = "label"

# 若 data.csv 中有原回答 ID 列，在此填写准确列名，例如 "response_id"。
# 设置为 None 时，程序会自动尝试识别常见 ID 列；若均不存在，则使用 CSV 原始行号。
RESPONSE_ID_COLUMN = None
ID_CANDIDATES = [
    "response_id", "Response_ID", "responseId",
    "answer_id", "Answer_ID", "id", "ID"
]

# FinBERT 原始三分类标签映射（依据该模型公开配置）
FINBERT_LABEL_IDS = {
    "neutral": 0,
    "positive": 1,
    "negative": 2,
}

# 分句规则：以句末标点切分；中文逗号、顿号、冒号不切分。
# 兼容中文句号/问号/感叹号/分号及英文句末标点。
SENTENCE_SPLIT_PATTERN = r"(?<=[。！？；!?;])"

MAX_LENGTH = 512
BATCH_SIZE = 32
RANDOM_SEED = 42
NUM_WORKERS = 0

# FinBERT 原始模型是三分类模型；不设置 ignore_mismatched_sizes，
# 避免意外重置/替换分类头。
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 中文字体按系统环境自动回退
plt.rcParams["font.sans-serif"] = [
    "SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 2. 通用函数
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def split_chinese_sentences(text):
    """按句末标点切分，去除空白片段，保留句子原文。"""
    if pd.isna(text):
        return []
    text = str(text).strip()
    if not text:
        return []

    # 换行视为段落边界，先统一为句末边界
    text = re.sub(r"[\r\n]+", "。", text)
    parts = re.split(SENTENCE_SPLIT_PATTERN, text)
    sentences = []
    for part in parts:
        part = part.strip()
        if part:
            sentences.append(part)
    return sentences


def resolve_id_column(df):
    if RESPONSE_ID_COLUMN is not None:
        if RESPONSE_ID_COLUMN not in df.columns:
            raise ValueError(
                f"指定的 RESPONSE_ID_COLUMN='{RESPONSE_ID_COLUMN}' 不在数据列中："
                f"{list(df.columns)}"
            )
        return RESPONSE_ID_COLUMN

    for col in ID_CANDIDATES:
        if col in df.columns:
            return col
    return None


def normalize_binary_labels(series):
    """检查人工标签为 0/1，并明确 0=负面、1=正面。"""
    labels = pd.to_numeric(series, errors="coerce")
    if labels.isna().any():
        bad_count = int(labels.isna().sum())
        raise ValueError(f"人工标签列存在 {bad_count} 个缺失值或非数值标签。")
    unique_labels = set(labels.astype(int).unique().tolist())
    if not unique_labels.issubset({0, 1}) or not unique_labels:
        raise ValueError(
            f"人工标签必须为 0/1（0=负面，1=正面），当前取值为：{sorted(unique_labels)}"
        )
    return labels.astype(int)


def load_model():
    print("\n[1/6] 下载/加载原始中文 FinBERT 三分类模型...")
    # 该原始中文 FinBERT 是 Hugging Face 模型仓库模型，直接通过模型 ID 加载。
    # 首次运行需要能够访问 Hugging Face，或提前配置本地缓存/镜像。
    model_path = MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    if model.config.num_labels != 3:
        raise ValueError(
            f"模型分类头不是三分类：num_labels={model.config.num_labels}。"
            "请确认 MODEL_ID 指向原始三分类中文 FinBERT。"
        )

    # 核对配置中的标签 id；若模型 config 有 id2label，则打印供核验。
    print("Model path:", model_path)
    print("Model num_labels:", model.config.num_labels)
    print("Model id2label:", getattr(model.config, "id2label", None))

    model.to(DEVICE)
    model.eval()
    return model_path, tokenizer, model


@torch.no_grad()
def predict_sentences(sentences, tokenizer, model):
    """批量预测句子，返回预测类别、三类概率。"""
    pred_ids_all = []
    probs_all = []

    print(f"\n[3/6] 开始逐句预测，共 {len(sentences):,} 个句子...")
    for start in range(0, len(sentences), BATCH_SIZE):
        batch_texts = sentences[start:start + BATCH_SIZE]
        encoded = tokenizer(
            batch_texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        pred_ids = np.argmax(probs, axis=1)

        probs_all.append(probs)
        pred_ids_all.extend(pred_ids.tolist())

        done = min(start + len(batch_texts), len(sentences))
        if done % (BATCH_SIZE * 20) == 0 or done == len(sentences):
            print(f"  已完成：{done:,}/{len(sentences):,}")

    return np.asarray(pred_ids_all, dtype=int), np.vstack(probs_all)


def calculate_metrics(y_true, y_pred, continuous_score):
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    # 若人工标签仅包含一个类别，ROC-AUC 无定义。
    if len(np.unique(y_true)) == 2:
        auc_value = roc_auc_score(y_true, continuous_score)
    else:
        auc_value = np.nan

    return {
        "Accuracy": acc,
        "Balanced Accuracy": bal_acc,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "AUC": auc_value,
    }


# ============================================================
# 3. 主程序
# ============================================================

def main():
    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 76)
    print("Original Chinese FinBERT: Sentence Prediction + Response-level Majority Vote")
    print("=" * 76)
    print("Device:", DEVICE)
    print("Model ID:", MODEL_ID)
    print("Data:", DATA_PATH)
    print("Output:", OUTPUT_DIR)

    # ---------- 读取回答级数据 ----------
    print("\n[2/6] 读取人工标注数据...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"找不到 {DATA_PATH}。请将 data.csv 放在脚本目录，或修改 DATA_PATH。"
        )

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    required = [TEXT_COLUMN, LABEL_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"data.csv 缺少必要列 {missing}；当前列名：{list(df.columns)}"
        )

    id_col = resolve_id_column(df)
    df = df.copy()
    df["_source_row_number"] = np.arange(len(df)) + 1

    if id_col is None:
        # 若数据没有显式 ID，使用 CSV 原始行号作为可追溯的回答 ID。
        df["_response_id"] = df["_source_row_number"]
        response_id_col = "_response_id"
        print(
            "提示：未检测到显式回答 ID 列，已使用 data.csv 原始行号作为 response_id。"
            "如有真实 ID，请设置 RESPONSE_ID_COLUMN。"
        )
    else:
        response_id_col = id_col
        if df[response_id_col].isna().any():
            raise ValueError(f"回答 ID 列 {response_id_col} 存在缺失值。")

    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()
    df[LABEL_COLUMN] = normalize_binary_labels(df[LABEL_COLUMN])

    if df[response_id_col].duplicated().any():
        duplicated = int(df[response_id_col].duplicated().sum())
        print(
            f"警告：回答 ID 列存在 {duplicated} 条重复记录。"
            "程序仍按每一行作为一条回答处理；请确认 ID 是否唯一。"
        )

    print("回答数量:", len(df))
    print("人工标签分布（0=负面，1=正面）:")
    print(df[LABEL_COLUMN].value_counts().sort_index().to_string())

    # ---------- 分句并保留回答 ID ----------
    sentence_records = []
    no_sentence_ids = []

    for _, row in df.iterrows():
        response_id = row[response_id_col]
        pieces = split_chinese_sentences(row[TEXT_COLUMN])
        if not pieces:
            no_sentence_ids.append(response_id)
            continue

        for sent_idx, sent in enumerate(pieces, start=1):
            sentence_records.append({
                "response_id": response_id,
                "sentence_id_within_response": sent_idx,
                "sentence": sent,
            })

    if not sentence_records:
        raise ValueError("没有切分出任何有效句子，请检查文本列和分句规则。")

    sentence_df = pd.DataFrame(sentence_records)
    print("切分后有效句子数量:", len(sentence_df))
    print("未切分出有效句子的回答数量:", len(no_sentence_ids))

    # ---------- 加载模型并逐句预测 ----------
    model_path, tokenizer, model = load_model()
    sentences = sentence_df["sentence"].astype(str).tolist()
    pred_ids, probs = predict_sentences(sentences, tokenizer, model)

    # 按模型公开配置：0 Neutral, 1 Positive, 2 Negative
    sentence_df["finbert_pred_id"] = pred_ids
    sentence_df["finbert_pred_label"] = pd.Series(pred_ids).map({
        0: "Neutral", 1: "Positive", 2: "Negative"
    }).values
    sentence_df["prob_neutral"] = probs[:, FINBERT_LABEL_IDS["neutral"]]
    sentence_df["prob_positive"] = probs[:, FINBERT_LABEL_IDS["positive"]]
    sentence_df["prob_negative"] = probs[:, FINBERT_LABEL_IDS["negative"]]

    # ---------- 回答级聚合 ----------
    print("\n[4/6] 按多数投票规则聚合到回答级...")
    counts = (
        sentence_df.groupby("response_id")["finbert_pred_label"]
        .value_counts()
        .unstack(fill_value=0)
    )
    for col in ["Positive", "Negative", "Neutral"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts[["Positive", "Negative", "Neutral"]].rename(columns={
        "Positive": "positive_sentence_count",
        "Negative": "negative_sentence_count",
        "Neutral": "neutral_sentence_count",
    })
    counts["effective_sentence_count"] = (
        counts["positive_sentence_count"] + counts["negative_sentence_count"]
    )
    counts["total_sentence_count"] = (
        counts["effective_sentence_count"] + counts["neutral_sentence_count"]
    )

    # 正面句数严格大于负面句数才判正面；平票/全中性均判负面。
    counts["pred_label"] = np.where(
        counts["positive_sentence_count"] > counts["negative_sentence_count"],
        1, 0
    )

    # 连续 AUC 得分：(正面句数 - 负面句数) / 该回答全部有效句子数。
    # 分母包含正面、负面和中性句子；全中性回答得分为 0。
    counts["continuous_score"] = np.where(
        counts["total_sentence_count"] > 0,
        (
            counts["positive_sentence_count"] -
            counts["negative_sentence_count"]
        ) / counts["total_sentence_count"].replace(0, np.nan),
        0.0,
    )

    # 合并回人工标签，未切出有效句子的回答也保留，按规则暂判负面。
    response_df = df[[response_id_col, LABEL_COLUMN, TEXT_COLUMN]].copy()
    response_df = response_df.rename(columns={
        response_id_col: "response_id",
        LABEL_COLUMN: "true_label",
        TEXT_COLUMN: "original_response",
    })
    response_df = response_df.merge(
        counts.reset_index(), on="response_id", how="left"
    )

    count_cols = [
        "positive_sentence_count", "negative_sentence_count",
        "neutral_sentence_count", "effective_sentence_count",
        "total_sentence_count"
    ]
    response_df[count_cols] = response_df[count_cols].fillna(0).astype(int)
    response_df["pred_label"] = response_df["pred_label"].fillna(0).astype(int)
    response_df["continuous_score"] = response_df["continuous_score"].fillna(0.0)
    response_df["vote_result"] = np.where(
        response_df["pred_label"] == 1, "Positive", "Negative"
    )

    y_true = response_df["true_label"].astype(int).to_numpy()
    y_pred = response_df["pred_label"].astype(int).to_numpy()
    y_score = response_df["continuous_score"].astype(float).to_numpy()

    # ---------- 指标与输出 ----------
    print("\n[5/6] 计算回答级评价指标...")
    metrics = calculate_metrics(y_true, y_pred, y_score)
    metrics_df = pd.DataFrame([metrics])

    print("\n" + "=" * 62)
    print("Response-level Evaluation Results")
    print("=" * 62)
    for name, value in metrics.items():
        print(f"{name:<22}: {value:.6f}" if pd.notna(value) else f"{name:<22}: NA")
    print("=" * 62)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Negative", "Actual_Positive"],
        columns=["Pred_Negative", "Pred_Positive"],
    )

    pred_dist = (
        response_df["vote_result"].value_counts()
        .reindex(["Negative", "Positive"], fill_value=0)
        .rename_axis("Predicted_Class")
        .reset_index(name="Count")
    )
    pred_dist["Proportion"] = pred_dist["Count"] / len(response_df)

    true_dist = (
        response_df["true_label"].value_counts()
        .reindex([0, 1], fill_value=0)
        .rename_axis("True_Label")
        .reset_index(name="Count")
    )
    true_dist["Class"] = true_dist["True_Label"].map({0: "Negative", 1: "Positive"})
    true_dist["Proportion"] = true_dist["Count"] / len(response_df)

    # 保存 CSV
    sentence_path = os.path.join(OUTPUT_DIR, "sentence_level_predictions.csv")
    response_path = os.path.join(OUTPUT_DIR, "response_level_predictions.csv")
    metrics_path = os.path.join(OUTPUT_DIR, "evaluation_metrics.csv")
    sentence_df.to_csv(sentence_path, index=False, encoding="utf-8-sig")
    response_df.to_csv(response_path, index=False, encoding="utf-8-sig")
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    # 保存 Excel 工作簿
    excel_path = os.path.join(OUTPUT_DIR, "FinBERT_sentence_majority_results.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        response_df.to_excel(writer, sheet_name="Response_Predictions", index=False)
        sentence_df.to_excel(writer, sheet_name="Sentence_Predictions", index=False)
        cm_df.to_excel(writer, sheet_name="Confusion_Matrix")
        pred_dist.to_excel(writer, sheet_name="Predicted_Distribution", index=False)
        true_dist.to_excel(writer, sheet_name="True_Distribution", index=False)

    # 混淆矩阵图
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative (0)", "Positive (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_png = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_png, dpi=300, bbox_inches="tight")
    plt.close()

    # ROC 曲线：连续分数越高越倾向正面
    if len(np.unique(y_true)) == 2:
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        auc_value = roc_auc_score(y_true, y_score)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, label=f"ROC(AUC = {auc_value:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2,color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        roc_png = os.path.join(OUTPUT_DIR, "roc_curve.png")
        plt.savefig(roc_png, dpi=300, bbox_inches="tight")
        plt.close()

        pd.DataFrame({
            "FPR": fpr,
            "TPR": tpr,
            "Threshold": thresholds,
        }).to_csv(
            os.path.join(OUTPUT_DIR, "roc_curve_coordinates.csv"),
            index=False, encoding="utf-8-sig"
        )
    else:
        print("警告：人工标签只有一个类别，无法计算 AUC 或绘制 ROC 曲线。")

    # 预测类别分布图
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(pred_dist["Predicted_Class"], pred_dist["Count"])
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Number of Responses")
    ax.set_title("Predicted Class Distribution")
    for i, row in pred_dist.iterrows():
        ax.text(i, row["Count"], f'{int(row["Count"])}', ha="center", va="bottom")
    plt.tight_layout()
    dist_png = os.path.join(OUTPUT_DIR, "predicted_class_distribution.png")
    plt.savefig(dist_png, dpi=300, bbox_inches="tight")
    plt.close()

    # 记录模型版本、分句规则、标签规则和预测参数，便于复现实验
    metadata = {
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "resolved_model_path": model_path,
        "model_num_labels": int(model.config.num_labels),
        "model_id2label": {
            str(k): str(v) for k, v in getattr(model.config, "id2label", {}).items()
        },
        "finbert_label_mapping": FINBERT_LABEL_IDS,
        "human_label_mapping": {"0": "Negative", "1": "Positive"},
        "data_path": DATA_PATH,
        "text_column": TEXT_COLUMN,
        "human_label_column": LABEL_COLUMN,
        "response_id_column": response_id_col,
        "response_id_fallback": "CSV原始行号（仅当未检测到ID列时）",
        "sentence_split_rule": (
            "以 。！？；!?; 后切分；换行先替换为 。；"
            "逗号、顿号、冒号不作为切分符；删除空片段。"
        ),
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "truncation": True,
        "padding": "batch内动态padding",
        "device": DEVICE,
        "random_seed": RANDOM_SEED,
        "aggregation_rule": (
            "正面句数 > 负面句数判正面；否则判负面；"
            "中性句不参与正负票数比较；平票及全中性判负面。"
        ),
        "auc_score_rule": (
            "(正面句数-负面句数)/该回答全部有效句子数（正面+负面+中性）；"
            "全中性回答得分为0。"
        ),
        "number_of_responses": int(len(response_df)),
        "number_of_sentences": int(len(sentence_df)),
        "number_of_responses_without_sentences": int(len(no_sentence_ids)),
    }
    with open(
        os.path.join(OUTPUT_DIR, "experiment_metadata.json"),
        "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    # 输出预测类别分布与混淆矩阵
    print("\n预测类别分布：")
    print(pred_dist.to_string(index=False))
    print("\n混淆矩阵（行=真实类别，列=预测类别；0=负面，1=正面）：")
    print(cm_df.to_string())

    print("\n[6/6] 全部完成。结果文件：")
    for path in [
        sentence_path, response_path, metrics_path, excel_path,
        cm_png, dist_png,
    ]:
        print(" -", path)
    if len(np.unique(y_true)) == 2:
        print(" -", os.path.join(OUTPUT_DIR, "roc_curve.png"))
    print(" -", os.path.join(OUTPUT_DIR, "experiment_metadata.json"))


if __name__ == "__main__":
    main()
