# ==========================================================
# Import Libraries
# ==========================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from datetime import datetime

from modelscope.trainers import build_trainer
from modelscope.msdatasets import MsDataset
from modelscope.metainfo import Metrics
from modelscope.hub.api import HubApi
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (

    accuracy_score,

    balanced_accuracy_score,

    precision_recall_fscore_support,

    roc_auc_score,

    roc_curve,

    auc,

    confusion_matrix,

    ConfusionMatrixDisplay

)

warnings.filterwarnings("ignore")

# ==========================================================
# Basic Parameters
# ==========================================================

MODEL_ID = "iic/nlp_structbert_sentiment-classification_chinese-base"

DATA_PATH = "data.csv"

TEXT_COLUMN = "sentence"

LABEL_COLUMN = "label"

MAX_EPOCHS = 8

N_SPLITS = 5

RANDOM_SEED = 42

OUTPUT_DIR = "StructBERT_finetuned_Results"

# ==========================================================
# Create Output Folder
# ==========================================================

os.makedirs(

    OUTPUT_DIR,

    exist_ok=True

)

# ==========================================================
# Login ModelScope
# ==========================================================

api = HubApi()

api.login("your_modelscope_loginApi")

# ==========================================================
# Load Dataset
# ==========================================================

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

# 生成匿名 response_id，若原数据已有该列则直接沿用
if "response_id" not in df.columns:
    df["response_id"] = [f"R{i + 1:06d}" for i in range(len(df))]
else:
    df["response_id"] = df["response_id"].astype(str)

# 保留文本、标签和匿名ID
df = df[[TEXT_COLUMN, LABEL_COLUMN, "response_id"]].dropna().reset_index(drop=True)

df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

# 检查ID是否唯一
if df["response_id"].duplicated().any():
    raise ValueError("response_id 必须唯一，请检查数据。")

print(f"Total Samples : {len(df)}")

print("\nClass Distribution")

print(df[LABEL_COLUMN].value_counts())

# ==========================================================
# Stratified Five-Fold
# ==========================================================

skf = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=RANDOM_SEED

)

# ==========================================================
# Containers for Metrics
# ==========================================================

all_acc = []

all_bal_acc = []

all_prec = []

all_rec = []

all_f1 = []

all_auc = []


# ==========================================================
# Containers for Whole Dataset Prediction
# ==========================================================

all_y_true = []

all_y_pred = []

all_prob = []

prediction_records = []

# 保存五折划分记录
split_records = []

roc_infos = []

print("\nInitialization Finished.")

print("=" * 70)

print("Start Five-Fold Cross Validation")

print("=" * 70)

# ==========================================================
# Start Five-Fold Cross Validation
# ==========================================================

for fold, (train_idx, val_idx) in enumerate(

        skf.split(df, df[LABEL_COLUMN])

):

    print("\n" + "=" * 70)

    print(f"Fold {fold + 1}/{N_SPLITS}")

    print("=" * 70)

    # ======================================================
    # Split Dataset
    # ======================================================

    train_df = df.iloc[train_idx].reset_index(drop=True)

    valid_df = df.iloc[val_idx].reset_index(drop=True)
    # ======================================================
    # 保存本折数据划分记录
    # ======================================================

    split_records.extend([
        {
            "response_id": rid,
            "fold": fold + 1,
            "dataset_role": "train",
            "label": int(label)
        }
        for rid, label in zip(
            train_df["response_id"],
            train_df[LABEL_COLUMN]
        )
    ])

    split_records.extend([
        {
            "response_id": rid,
            "fold": fold + 1,
            "dataset_role": "validation",
            "label": int(label)
        }
        for rid, label in zip(
            valid_df["response_id"],
            valid_df[LABEL_COLUMN]
        )
    ])

    print("\nTrain Distribution")

    print(train_df[LABEL_COLUMN].value_counts())

    print("\nValidation Distribution")

    print(valid_df[LABEL_COLUMN].value_counts())

    print("\nTrain Distribution")

    print(train_df[LABEL_COLUMN].value_counts())

    print("\nValidation Distribution")

    print(valid_df[LABEL_COLUMN].value_counts())

    # ======================================================
    # Save CSV
    # ======================================================

    train_file = f"train_fold_{fold + 1}.csv"

    valid_file = f"valid_fold_{fold + 1}.csv"

    train_df.to_csv(

        train_file,

        index=False

    )

    valid_df.to_csv(

        valid_file,

        index=False

    )

    # ======================================================
    # Load MsDataset
    # ======================================================

    train_dataset = MsDataset.load(

        "csv",

        data_files=train_file

    )

    valid_dataset = MsDataset.load(

        "csv",

        data_files=valid_file

    )

    WORK_DIR = f"workspace_fold_{fold + 1}"


    # ======================================================
    # Modify Config
    # ======================================================

    def cfg_modify_fn(cfg):

        cfg.train.max_epochs = MAX_EPOCHS

        cfg.train.hooks = [

            {

                "type": "TextLoggerHook",

                "interval": 100

            },

            {

                "type": "CheckpointHook",

                "interval": 1

            }

        ]

        cfg.evaluation.metrics = [

            Metrics.seq_cls_metric

        ]

        cfg["dataset"] = {

            "train": {

                "labels": [

                    "0",

                    "1"

                ],

                "first_sequence": TEXT_COLUMN,

                "label": LABEL_COLUMN,

            }

        }

        cfg.train.lr_scheduler = {

            "type": "CosineAnnealingLR",

            "T_max": 4,

            "options": {

                "warmup": {

                    "type": "LinearWarmup",

                    "warmup_iters": 4

                }

            }

        }

        return cfg


    # ======================================================
    # Build Trainer
    # ======================================================

    kwargs = dict(

        model=MODEL_ID,

        train_dataset=train_dataset,

        eval_dataset=valid_dataset,

        work_dir=WORK_DIR,

        cfg_modify_fn=cfg_modify_fn

    )

    trainer = build_trainer(

        name="nlp-base-trainer",

        default_args=kwargs

    )

    print("\nStart Training...")

    trainer.train()

    print("Training Finished.")

    # ======================================================
    # Load Fine-tuned Model
    # ======================================================

    semantic_cls = pipeline(

        Tasks.text_classification,

        model=f"{WORK_DIR}/output"

    )

    print("Fine-tuned model loaded.")

    # ======================================================
    # Validation Prediction
    # ======================================================

    texts = valid_df[TEXT_COLUMN].tolist()

    y_true = valid_df[LABEL_COLUMN].tolist()

    y_pred = []

    y_prob = []

    results = semantic_cls(texts)

    label_map = {
        "1": 1,
        "0": 0
    }

    # ======================================================
    # Prediction
    # ======================================================

    for r in results:

        scores = np.array(r["scores"])

        labels = r["labels"]

        # --------------------------------------------------
        # 找到预测类别
        # --------------------------------------------------

        pred_idx = np.argmax(scores)

        pred_label_text = labels[pred_idx]

        pred_label = label_map[pred_label_text]

        y_pred.append(pred_label)

        # --------------------------------------------------
        # 提取"正类(Positive=1)"概率
        # 用于ROC-AUC
        # --------------------------------------------------

        prob_positive = 0.0

        for label, score in zip(labels, scores):

            if label == "1":
                prob_positive = score

                break

        y_prob.append(prob_positive)
        # ======================================================
        # 保存本折验证集样本外预测记录
        # ======================================================

        prediction_records.extend([
            {
                "response_id": rid,
                "true_label": int(true_label),
                "fold": fold + 1,
                "predicted_label": int(pred_label),
                "positive_probability": float(pos_prob)
            }
            for rid, true_label, pred_label, pos_prob in zip(
                valid_df["response_id"].tolist(),
                y_true,
                y_pred,
                y_prob
            )
        ])

    # ======================================================
    # Accuracy
    # ======================================================

    acc = accuracy_score(
        y_true,
        y_pred
    )

    # ======================================================
    # Balanced Accuracy
    # ======================================================

    bal_acc = balanced_accuracy_score(
        y_true,
        y_pred
    )

    # ======================================================
    # Precision / Recall / F1
    # ======================================================

    precision, recall, f1, _ = precision_recall_fscore_support(

        y_true,

        y_pred,

        average="macro",

        zero_division=0

    )

    # ======================================================
    # ROC-AUC
    # ======================================================

    auc_score = roc_auc_score(
        y_true,
        y_prob
    )

    # ======================================================
    # ROC Curve
    # ======================================================

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    roc_infos.append(
        (fpr, tpr, roc_auc)
    )

    plt.figure(figsize=(6, 6))

    plt.plot(
        fpr,
        tpr,
        lw=2,
        label=f"AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(f"Fold {fold + 1} ROC")

    plt.legend(loc="lower right")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"ROC_Fold_{fold + 1}.png"
        ),
        dpi=300
    )

    plt.close()

    # ======================================================
    # Confusion Matrix
    # ======================================================

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    disp.plot(
        cmap="Blues",
        ax=ax,
        colorbar=False
    )

    plt.title(f"Fold {fold + 1} Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"ConfusionMatrix_Fold_{fold + 1}.png"
        ),
        dpi=300
    )

    plt.close()

    # ======================================================
    # 保存全部预测结果
    # ======================================================

    all_y_true.extend(y_true)

    all_y_pred.extend(y_pred)

    # ======================================================
    # 保存评价指标
    # ======================================================

    all_acc.append(acc)

    all_bal_acc.append(bal_acc)

    all_prec.append(precision)

    all_rec.append(recall)

    all_f1.append(f1)

    all_auc.append(auc_score)

    # ======================================================
    # 输出本折结果
    # ======================================================

    print(f"\nFold {fold + 1} Results")

    print(f"Accuracy            : {acc:.4f}")

    print(f"Balanced Accuracy   : {bal_acc:.4f}")

    print(f"Macro Precision     : {precision:.4f}")

    print(f"Macro Recall        : {recall:.4f}")

    print(f"Macro F1            : {f1:.4f}")

    print(f"ROC-AUC             : {auc_score:.4f}")
# ==========================================================
# 五折平均结果
# ==========================================================

print("\n" + "=" * 70)
print("Final 5-Fold Results")
print("=" * 70)

print(f"Mean Accuracy            : {np.mean(all_acc):.4f}")
print(f"Mean Balanced Accuracy   : {np.mean(all_bal_acc):.4f}")
print(f"Mean Macro Precision     : {np.mean(all_prec):.4f}")
print(f"Mean Macro Recall        : {np.mean(all_rec):.4f}")
print(f"Mean Macro F1            : {np.mean(all_f1):.4f}")
print(f"Mean ROC-AUC             : {np.mean(all_auc):.4f}")

print("\nStandard Deviation")

print(f"Accuracy            : {np.std(all_acc, ddof=1):.4f}")
print(f"Balanced Accuracy   : {np.std(all_bal_acc, ddof=1):.4f}")
print(f"Macro Precision     : {np.std(all_prec, ddof=1):.4f}")
print(f"Macro Recall        : {np.std(all_rec, ddof=1):.4f}")
print(f"Macro F1            : {np.std(all_f1, ddof=1):.4f}")
print(f"ROC-AUC             : {np.std(all_auc, ddof=1):.4f}")

# ==========================================================
# Mean ROC Curve
# ==========================================================

mean_fpr = np.linspace(0, 1, 100)

tprs = []

aucs = []

for fpr, tpr, roc_auc in roc_infos:
    interp_tpr = np.interp(mean_fpr, fpr, tpr)

    interp_tpr[0] = 0.0

    tprs.append(interp_tpr)

    aucs.append(roc_auc)

mean_tpr = np.mean(tprs, axis=0)

mean_tpr[-1] = 1.0

mean_auc = auc(mean_fpr, mean_tpr)

std_auc = np.std(aucs)

plt.figure(figsize=(6, 6))

plt.plot(
    mean_fpr,
    mean_tpr,
    lw=2,
    label=f"Mean ROC (AUC={mean_auc:.4f}±{std_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    linewidth=1.2,
    color="gray"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("Mean ROC Curve")

plt.legend(loc="lower right")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Mean_ROC.png"
    ),
    dpi=300
)

plt.close()

print("\nMean ROC Saved.")

# ==========================================================
# Overall Confusion Matrix
# ==========================================================

cm = confusion_matrix(
    all_y_true,
    all_y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

fig, ax = plt.subplots(figsize=(6, 5))

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=True
)

plt.title("Overall Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Overall_ConfusionMatrix.png"
    ),
    dpi=300
)

plt.close()

print("Overall Confusion Matrix Saved.")

# ==========================================================
# 导出论文Excel
# ==========================================================

result = pd.DataFrame({

    "Metric": [

        "Accuracy",

        "Balanced Accuracy",

        "Macro Precision",

        "Macro Recall",

        "Macro F1",

        "ROC-AUC"

    ],

    "Mean ± Std": [

        f"{np.mean(all_acc):.4f} ± {np.std(all_acc, ddof=1):.4f}",

        f"{np.mean(all_bal_acc):.4f} ± {np.std(all_bal_acc, ddof=1):.4f}",

        f"{np.mean(all_prec):.4f} ± {np.std(all_prec, ddof=1):.4f}",

        f"{np.mean(all_rec):.4f} ± {np.std(all_rec, ddof=1):.4f}",

        f"{np.mean(all_f1):.4f} ± {np.std(all_f1, ddof=1):.4f}",

        f"{np.mean(all_auc):.4f} ± {np.std(all_auc, ddof=1):.4f}"

    ]

})

result.to_excel(

    os.path.join(

        OUTPUT_DIR,

        "StructBERT_finetuned_Results.xlsx"

    ),

    index=False

)

print("\nResults Excel Saved.")

print("\nAll Finished.")

# ==========================================================
# 保存五折划分记录
# ==========================================================

split_records_df = pd.DataFrame(
    split_records,
    columns=["response_id", "fold", "dataset_role", "label"]
)

split_records_df.to_csv(
    os.path.join(OUTPUT_DIR, "cv_split_records.csv"),
    index=False,
    encoding="utf-8-sig"
)


# ==========================================================
# 保存样本外预测记录
# ==========================================================

oof_df = pd.DataFrame(
    prediction_records,
    columns=[
        "response_id",
        "true_label",
        "fold",
        "predicted_label",
        "positive_probability"
    ]
)

oof_df.to_csv(
    os.path.join(OUTPUT_DIR, "oof_predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)


# ==========================================================
# 检查五折划分和OOF记录完整性
# ==========================================================

role_counts = split_records_df.groupby(
    ["response_id", "dataset_role"]
).size().unstack(fill_value=0)

if not (role_counts["train"] == N_SPLITS - 1).all():
    raise RuntimeError("训练折数检查失败。")

if not (role_counts["validation"] == 1).all():
    raise RuntimeError("验证折数检查失败。")

if oof_df["response_id"].duplicated().any() or len(oof_df) != len(df):
    raise RuntimeError("OOF预测记录检查失败。")


# ==========================================================
# 保存实验元数据
# ==========================================================

experiment_meta = {
    "experiment_name": "StructBERT_finetuned_five_fold_CV",
    "model_family": "StructBERT",
    "model_checkpoint": MODEL_ID,

    "data_file": DATA_PATH,
    "text_column": TEXT_COLUMN,
    "label_column": LABEL_COLUMN,
    "response_id_column": "response_id",

    "label_mapping": {
        "0": "Negative",
        "1": "Positive"
    },

    "n_samples": int(len(df)),

    "class_distribution": {
        str(k): int(v)
        for k, v in df[LABEL_COLUMN].value_counts().sort_index().items()
    },

    "cross_validation": {
        "method": "StratifiedKFold",
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_seed": RANDOM_SEED,
        "split_record_file": "cv_split_records.csv",
        "oof_prediction_file": "oof_predictions.csv"
    },

    "training_parameters": {
        "max_epochs": MAX_EPOCHS,
        "scheduler": "CosineAnnealingLR",
        "T_max": 4,
        "warmup_type": "LinearWarmup",
        "warmup_iters": 4
    },

    "model_initialization": (
        "每一折均通过 ModelScope build_trainer 的 model 参数加载 MODEL_ID。"
    ),

    "prediction_rule": (
        "预测类别取模型输出分数最大者；"
        "positive_probability取标签1对应的score。"
    ),

    "created_at": datetime.now().astimezone().isoformat()
}

with open(
    os.path.join(OUTPUT_DIR, "experiment_meta.json"),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        experiment_meta,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\nCV split records saved.")
print("OOF predictions saved.")
print("experiment_meta.json saved.")
