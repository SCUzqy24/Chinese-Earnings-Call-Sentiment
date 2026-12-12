# -*- coding: utf-8 -*-
"""
统计 2017–2022 年管理层回答的 FinBERT / StructBERT Token 长度。

输入：
    17-22_bePredicted.csv
    CSV 必须包含 name、answer、year 三列

统计口径：
    1. 使用两个模型各自的预训练模型目录加载 tokenizer。
    2. 对 answer 原文分词，不做截断，不设置 max_length。
    3. add_special_tokens=True，因此长度包含 [CLS]、[SEP] 等特殊标记。
    4. 超长定义为 Token 总数 > 512；恰好 512 不算超长。
    5. 分母为 answer 非缺失且去除首尾空白后非空的有效回答数。
    6. 同时输出总体统计、逐条统计、超长回答明细和模型间一致性检查。


"""

import os
import json
import numpy as np
import pandas as pd

from modelscope import snapshot_download
from transformers import AutoTokenizer, BertTokenizer
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


# ============================================================
# 1. 用户需要确认/修改的参数
# ============================================================

DATA_FILE = "2017-22_bePredicted.csv"
TEXT_COLUMN = "answer"

# 与 FinBERT 微调代码中的 MODEL_PATH 来源一致
FINBERT_MODEL_ID = "finbert-tone-chinese"

# 与 StructBERT 微调代码中的 model_id 一致
STRUCTBERT_MODEL_ID = (
    "iic/nlp_structbert_sentiment-classification_chinese-base"
)

MAX_TOKENS = 512
BATCH_SIZE = 128

OUTPUT_EXCEL = "17-22_token_length_statistics.xlsx"
OUTPUT_CSV = "17-22_token_length_details.csv"


# ============================================================
# 2. 加载模型目录和各自 tokenizer
# ============================================================

def download_model(model_id, model_name):
    print(f"\n正在获取 {model_name} 模型目录：{model_id}")
    model_dir = snapshot_download(model_id)
    print(f"{model_name} 模型目录：{model_dir}")
    return model_dir



def load_tokenizer(model_dir, model_name, use_fast=True):

    print(f"\n正在加载 {model_name} tokenizer……")

    if model_name == "StructBERT":

        # 优先从模型目录加载原生 BertTokenizer
        vocab_path = os.path.join(model_dir, "vocab.txt")

        # 兼容实际文件名为 vacab.txt 的情况
        if not os.path.exists(vocab_path):
            alternative_path = os.path.join(model_dir, "vacab.txt")
            if os.path.exists(alternative_path):
                vocab_path = alternative_path

        if not os.path.exists(vocab_path):
            raise FileNotFoundError(
                f"StructBERT 词表文件不存在：{model_dir}"
            )

        tokenizer = BertTokenizer(
            vocab_file=vocab_path,
            do_lower_case=False,
            tokenize_chinese_chars=True,
            do_basic_tokenize=True
        )

    else:

        # FinBERT 沿用微调代码中的 AutoTokenizer 加载方式
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            use_fast=use_fast,
            trust_remote_code=True
        )

    if tokenizer.cls_token is None or tokenizer.sep_token is None:
        raise ValueError(
            f"{model_name} tokenizer 未正确识别 CLS/SEP 标记。"
        )

    print(f"{model_name} tokenizer 类型：{tokenizer.__class__.__name__}")
    print(f"{model_name} 词表大小：{len(tokenizer)}")
    print(f"{model_name} CLS：{tokenizer.cls_token}")
    print(f"{model_name} SEP：{tokenizer.sep_token}")
    print(f"{model_name} 是否 fast tokenizer：{tokenizer.is_fast}")

    return tokenizer


# ============================================================
# 3. 不截断地计算 Token 长度
# ============================================================

def count_tokens(texts, tokenizer, model_name, batch_size=128):
    """
    对完整原文进行分词。
    truncation=False，且不传入 max_length。
    add_special_tokens=True，长度包含 [CLS]、[SEP] 等特殊标记。
    """
    lengths = []

    total = len(texts)
    for start in range(0, total, batch_size):
        batch_texts = texts[start:start + batch_size]

        encoded = tokenizer(
            batch_texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False
        )

        batch_lengths = [len(ids) for ids in encoded["input_ids"]]
        lengths.extend(batch_lengths)

        done = min(start + batch_size, total)
        print(
            f"\r{model_name}: 已完成 {done:,}/{total:,}",
            end="",
            flush=True
        )

    print()
    return lengths


# ============================================================
# 4. 计算描述性统计
# ============================================================

def make_summary(model_name, lengths, total_rows, missing_rows):
    arr = np.asarray(lengths, dtype=np.int64)
    n = len(arr)

    over_mask = arr > MAX_TOKENS
    over_count = int(over_mask.sum())
    over_ratio = over_count / n * 100 if n else np.nan

    return {
        "Model": model_name,
        "CSV总行数": total_rows,
        "有效回答数（非空answer）": n,
        "缺失或空回答数": missing_rows,
        "平均Token长度（含特殊标记）": float(arr.mean()) if n else np.nan,
        "中位数Token长度（含特殊标记）": float(np.median(arr)) if n else np.nan,
        "超过512 Tokens的回答数量": over_count,
        "超过512 Tokens的回答比例（%）": over_ratio,
        "最大Token长度": int(arr.max()) if n else np.nan,
        "恰好512 Tokens的回答数量": int((arr == MAX_TOKENS).sum())
    }


# ============================================================
# 5. 主程序
# ============================================================

def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"找不到数据文件：{DATA_FILE}\n"
            "请将 17-22_bePredicted.csv 放在本脚本同一目录，"
            "或修改 DATA_FILE 为实际路径。"
        )

    print("=" * 72)
    print("管理层回答 FinBERT / StructBERT Token 长度统计")
    print("=" * 72)

    # 读取 CSV
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

    required_columns = {"name", "answer", "year"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"CSV 缺少必要列：{sorted(missing_columns)}")

    total_rows = len(df)

    # 保留原始行号，便于追溯源文件
    df.insert(0, "source_row", np.arange(2, total_rows + 2))

    # 仅对非空回答计算 Token 长度；不改变原始文本内容，仅判断空值
    answer_series = df[TEXT_COLUMN]
    valid_mask = answer_series.notna() & answer_series.astype(str).str.strip().ne("")
    missing_rows = int((~valid_mask).sum())

    valid_df = df.loc[valid_mask].copy()
    valid_texts = valid_df[TEXT_COLUMN].astype(str).tolist()

    if len(valid_texts) == 0:
        raise ValueError("answer 列没有可用于统计的非空回答。")

    print(f"\nCSV 总行数：{total_rows:,}")
    print(f"有效回答数：{len(valid_texts):,}")
    print(f"缺失或空回答数：{missing_rows:,}")

    # 下载模型文件
    fb_dir = download_model(FINBERT_MODEL_ID, "FinBERT")
    sb_dir = download_model(STRUCTBERT_MODEL_ID, "StructBERT")

    # 分别加载 tokenizer
    # FinBERT：与其微调代码 AutoTokenizer.from_pretrained(MODEL_PATH) 对应
    fb_tokenizer = load_tokenizer(
        fb_dir, "FinBERT", use_fast=True
    )

    # StructBERT：从原始 ModelScope 模型目录读取其 tokenizer 配置。
    # use_fast=False 使用 Python BertTokenizer 实现，避免 fast/slow
    # 后端差异；若其训练时实际预处理器配置不同，应以训练环境为准。
    sb_tokenizer = load_tokenizer(
        sb_dir, "StructBERT", use_fast=False
    )

    # 分别计算完整文本的 Token 长度
    print("\n开始统计 FinBERT Token 长度（不截断）……")
    fb_lengths = count_tokens(
        valid_texts, fb_tokenizer, "FinBERT", BATCH_SIZE
    )

    print("\n开始统计 StructBERT Token 长度（不截断）……")
    sb_lengths = count_tokens(
        valid_texts, sb_tokenizer, "StructBERT", BATCH_SIZE
    )

    if len(fb_lengths) != len(valid_df) or len(sb_lengths) != len(valid_df):
        raise RuntimeError("Token 统计数量与有效回答数量不一致。")

    # 逐条结果
    result_df = valid_df[["source_row", "name", "answer", "year"]].copy()
    result_df["FinBERT_Token_Length"] = fb_lengths
    result_df["StructBERT_Token_Length"] = sb_lengths

    result_df["FinBERT_Over_512"] = (
        result_df["FinBERT_Token_Length"] > MAX_TOKENS
    )
    result_df["StructBERT_Over_512"] = (
        result_df["StructBERT_Token_Length"] > MAX_TOKENS
    )
    result_df["Token_Length_Identical"] = (
        result_df["FinBERT_Token_Length"]
        == result_df["StructBERT_Token_Length"]
    )

    # 分别汇总
    summary_rows = [
        make_summary(
            "FinBERT", fb_lengths, total_rows, missing_rows
        ),
        make_summary(
            "StructBERT", sb_lengths, total_rows, missing_rows
        )
    ]
    summary_df = pd.DataFrame(summary_rows)

    # 一致性检查：这里比较的是 Token 数量，不是 Token 序列本身
    count_identical = int(
        (result_df["FinBERT_Token_Length"]
         == result_df["StructBERT_Token_Length"]).sum()
    )
    sequence_count = len(result_df)

    consistency_df = pd.DataFrame([{
        "有效回答数": sequence_count,
        "Token数量相同的回答数": count_identical,
        "Token数量相同的比例（%）":
            count_identical / sequence_count * 100,
        "Token数量不同的回答数": sequence_count - count_identical,
        "说明": "此处比较 Token 数量，不代表 Token 序列完全一致"
    }])

    # 超长明细
    fb_long = result_df[
        result_df["FinBERT_Over_512"]
    ].copy()

    sb_long = result_df[
        result_df["StructBERT_Over_512"]
    ].copy()

    # 保存 Excel
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    def clean_excel_text(value):
        """仅清除 Excel 不允许写入的控制字符"""
        if isinstance(value, str):
            return ILLEGAL_CHARACTERS_RE.sub("", value)
        return value


    # Excel 导出前清理非法字符
    summary_df = summary_df.apply(lambda col: col.map(clean_excel_text))
    consistency_df = consistency_df.apply(lambda col: col.map(clean_excel_text))
    result_df = result_df.apply(lambda col: col.map(clean_excel_text))
    fb_long = fb_long.apply(lambda col: col.map(clean_excel_text))
    sb_long = sb_long.apply(lambda col: col.map(clean_excel_text))


    # 导出 Excel
    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
        summary_df.to_excel(
            writer, sheet_name="Summary", index=False
        )
        consistency_df.to_excel(
            writer, sheet_name="Count_Consistency", index=False
        )
        result_df.to_excel(
            writer, sheet_name="All_Answers", index=False
        )
        fb_long.to_excel(
            writer, sheet_name="FinBERT_Over512", index=False
        )
        sb_long.to_excel(
            writer, sheet_name="StructBERT_Over512", index=False
        )

    # 导出 CSV
    result_df.to_csv(
        OUTPUT_CSV, index=False, encoding="utf-8-sig"
    )

    print(f"Excel 已保存：{OUTPUT_EXCEL}")
    print(f"CSV 已保存：{OUTPUT_CSV}")

    # 控制台报告
    print("\n" + "=" * 72)
    print("统计结果（Token 长度包含 [CLS]、[SEP] 等特殊标记）")
    print("=" * 72)

    for _, row in summary_df.iterrows():
        print(f"\n【{row['Model']}】")
        print(f"语料总量（有效回答）：{int(row['有效回答数（非空answer）']):,}")
        print(f"平均 Token 长度：{row['平均Token长度（含特殊标记）']:.4f}")
        print(f"中位数 Token 长度：{row['中位数Token长度（含特殊标记）']:.4f}")
        print(f"超过 512 Tokens 数量：{int(row['超过512 Tokens的回答数量']):,}")
        print(f"超过 512 Tokens 比例：{row['超过512 Tokens的回答比例（%）']:.4f}%")
        print(f"最大 Token 长度：{int(row['最大Token长度']):,}")

    print("\n【Token 数量一致性】")
    print(f"Token 数量相同：{count_identical:,}/{sequence_count:,}")
    print(
        "Token 数量相同的比例："
        f"{count_identical / sequence_count * 100:.4f}%"
    )
    print(
        "注意：Token 数量相同不等于 Token 序列完全相同。"
    )

    print("\n输出文件：")
    print(f"1. {OUTPUT_EXCEL}")
    print(f"2. {OUTPUT_CSV}")
    print("\n统计完成。")


if __name__ == "__main__":
    main()
