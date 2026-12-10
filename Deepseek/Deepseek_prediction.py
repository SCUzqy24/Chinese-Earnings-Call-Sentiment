# ============================================================
# DeepSeek Zero-shot Prediction
# ============================================================


import os
import json
import time
import threading
import re

import pandas as pd

from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# 1. 基础参数
# ============================================================

# ------------------------------------------------------------
# 输入文件
# ------------------------------------------------------------

DATA_PATH = "2017-22_bePredicted.csv"

# ------------------------------------------------------------
# 输出目录
# ------------------------------------------------------------

OUTPUT_DIR = "2017-22_DeepSeek_Prediction"

BATCH_DIR = os.path.join(
    OUTPUT_DIR,
    "batches"
)

FINAL_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "2017-22_DeepSeek_Prediction.csv"
)


# ------------------------------------------------------------
# DeepSeek模型
# ------------------------------------------------------------

MODEL_NAME = "deepseek-v4-flash"


# ------------------------------------------------------------
# Batch大小
#
# 建议先使用100。
#
# 如果出现：
# - 请求过大
# - timeout
# - API限流
# - 返回JSON不完整
#
# 可以改成50。
# ------------------------------------------------------------

BATCH_SIZE = 100


# ------------------------------------------------------------
# 并发线程数
#
# 10线程
# ------------------------------------------------------------

MAX_WORKERS = 10


# ------------------------------------------------------------
# API参数
# ------------------------------------------------------------

TEMPERATURE = 0

MAX_RETRY = 5

RETRY_WAIT = 3


# ------------------------------------------------------------
# 请求超时时间
#
# 防止某一个请求长时间卡住
# ------------------------------------------------------------

REQUEST_TIMEOUT = 180


# ============================================================
# 2. API Key
# ============================================================

API_KEY = "your_deepseek_api_key"

if not API_KEY:

    raise RuntimeError(
        "\n未检测到 DEEPSEEK_API_KEY。\n\n"
        "请先设置环境变量，例如 Windows PowerShell：\n\n"
        '$env:DEEPSEEK_API_KEY="你的API Key"\n\n'
        "然后重新运行程序。\n"
    )


# ============================================================
# 3. 创建输出目录
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    BATCH_DIR,
    exist_ok=True
)


# ============================================================
# 4. DeepSeek Client
# ============================================================

client = OpenAI(

    api_key=API_KEY,

    base_url="https://api.deepseek.com",

    timeout=REQUEST_TIMEOUT

)


# ============================================================
# 5. System Prompt
# ============================================================

SYSTEM_PROMPT = """
你是一名金融学论文中的人工标注员。

你的任务是严格按照金融学论文中的人工标注规则，对上市公司业绩说明会管理层回复进行二分类。

========================
分类目标
========================

判断该回答是否向投资者释放了积极经营信息（Positive Financial Tone）。你的分类标准应尽可能接近金融学研究中的人工标注，而不是普通自然语言情感分析。

Positive 的比例通常明显高于 Negative。

只要回答中包含任何能够提高投资者对公司未来经营、竞争优势、研发能力、市场地位、战略布局、股东回报、成长能力、产生积极判断的信息，
即使没有披露利润增长，也判定为Positive。

只有回答明确包含经营恶化、风险增加、利润下降、收入下降、重大不确定性，才判定为Negative。

如果只是介绍事实、介绍产品、介绍项目、介绍研发、介绍规划，属于信息增量默认判定Positive。
========================
输出格式
========================

对于每条文本，请输出一个JSON数组(JSON Array)。

例如：

[
 {
   "id":1,
   "label":1,
   "positive_probability":0.91
 },
 {
   "id":2,
   "label":0,
   "positive_probability":0.08
 }
]

不要输出多个独立JSON对象。

不要输出JSON Lines。

整个回复必须是一个JSON数组。
要求：

label 只能是：

0

或

1

positive_probability 为属于 Positive 的概率。

取值范围：

0~1

不要输出解释。

不要输出 Markdown。

不要输出任何其它内容。

如果无法判断，不要输出 0.50。

请选择更符合上述人工标注规则的一侧。


"""


# ============================================================
# 6. 线程安全的统计变量
# ============================================================

counter_lock = threading.Lock()

completed_batches = 0

failed_batches = 0


# ============================================================
# 7. 构造Prompt
# ============================================================

def build_prompt(batch_df):

    records = []

    for _, row in batch_df.iterrows():

        records.append({

            "id": int(row["_prediction_id"]),

            "text": str(row["answer"])

        })

    # --------------------------------------------------------
    # 不使用 indent=2
    #
    # 减少不必要 token
    # --------------------------------------------------------

    return json.dumps(

        records,

        ensure_ascii=False

    )


# ============================================================
# 8. JSON解析
# ============================================================

def parse_json_response(text):

    if text is None:

        raise ValueError(
            "DeepSeek returned empty response."
        )


    text = text.strip()


    # --------------------------------------------------------
    # 去除 Markdown code fence
    # --------------------------------------------------------

    if "```json" in text:

        text = (
            text
            .split("```json", 1)[1]
            .split("```", 1)[0]
            .strip()
        )

    elif "```" in text:

        text = (
            text
            .split("```", 1)[1]
            .split("```", 1)[0]
            .strip()
        )


    # --------------------------------------------------------
    # 情况1：标准JSON Array
    # --------------------------------------------------------

    if text.startswith("["):

        return json.loads(text)


    # --------------------------------------------------------
    # 情况2：寻找JSON Array
    # --------------------------------------------------------

    start = text.find("[")

    end = text.rfind("]")

    if start != -1 and end != -1 and end > start:

        candidate = text[start:end + 1]

        try:

            return json.loads(candidate)

        except Exception:

            pass


    # --------------------------------------------------------
    # 情况3：JSON Lines
    # --------------------------------------------------------

    lines = [

        x.strip()

        for x in text.splitlines()

        if x.strip()

    ]

    results = []

    for line in lines:

        if line.startswith("{"):

            try:

                results.append(
                    json.loads(line)
                )

            except Exception:

                pass

    if results:

        return results


    # --------------------------------------------------------
    # 情况4：连续JSON对象
    # --------------------------------------------------------

    objects = re.findall(

        r"\{.*?\}",

        text,

        flags=re.S

    )

    if objects:

        results = []

        for obj in objects:

            try:

                results.append(
                    json.loads(obj)
                )

            except Exception:

                pass

        if results:

            return results


    raise ValueError(

        "Cannot parse DeepSeek JSON response:\n"
        + text[:3000]

    )


# ============================================================
# 9. 检查DeepSeek返回结果
# ============================================================

def validate_results(

    results,

    batch_df

):

    expected_ids = [

        int(x)

        for x in batch_df["_prediction_id"].tolist()

    ]

    returned_ids = [

        int(x["id"])

        for x in results

    ]


    # --------------------------------------------------------
    # 数量检查
    # --------------------------------------------------------

    if len(results) != len(batch_df):

        raise ValueError(

            f"Returned {len(results)} results, "

            f"but expected {len(batch_df)}."

        )


    # --------------------------------------------------------
    # ID检查
    # --------------------------------------------------------

    if set(returned_ids) != set(expected_ids):

        raise ValueError(

            "Returned IDs do not match input IDs."

        )


    # --------------------------------------------------------
    # ID重复检查
    # --------------------------------------------------------

    if len(set(returned_ids)) != len(returned_ids):

        raise ValueError(

            "Duplicate IDs returned."

        )


    # --------------------------------------------------------
    # label / probability检查
    # --------------------------------------------------------

    for result in results:

        if "label" not in result:

            raise ValueError(
                "Missing label."
            )

        if "positive_probability" not in result:

            raise ValueError(
                "Missing positive_probability."
            )


        label = int(
            result["label"]
        )

        probability = float(
            result["positive_probability"]
        )


        if label not in [0, 1]:

            raise ValueError(
                f"Invalid label: {label}"
            )


        if not 0 <= probability <= 1:

            raise ValueError(

                f"Invalid probability: "
                f"{probability}"

            )


# ============================================================
# 10. 单Batch预测
# ============================================================

def predict_batch(batch_id, batch_df):

    prompt = build_prompt(
        batch_df
    )


    last_error = None


    for retry in range(
        1,
        MAX_RETRY + 1
    ):

        try:

            response = client.chat.completions.create(

                model=MODEL_NAME,

                temperature=TEMPERATURE,

                extra_body={

                    "thinking": {

                        "type": "disabled"

                    }

                },

                messages=[

                    {

                        "role": "system",

                        "content": SYSTEM_PROMPT

                    },

                    {

                        "role": "user",

                        "content": prompt

                    }

                ]

            )


            content = (
                response
                .choices[0]
                .message
                .content
            )


            results = parse_json_response(
                content
            )


            validate_results(

                results,

                batch_df

            )


            # ------------------------------------------------
            # 建立 id -> prediction 映射
            # ------------------------------------------------

            result_map = {

                int(x["id"]): x

                for x in results

            }


            records = []


            # ------------------------------------------------
            # 严格按照原始 batch 顺序写入
            # ------------------------------------------------

            for _, row in batch_df.iterrows():

                prediction_id = int(
                    row["_prediction_id"]
                )

                result = result_map[
                    prediction_id
                ]


                records.append({

                    "_prediction_id":
                        prediction_id,

                    "deepseek_label":
                        int(result["label"]),

                    "deepseek_positive_probability":
                        float(
                            result[
                                "positive_probability"
                            ]
                        )

                })


            return pd.DataFrame(
                records
            )


        except Exception as e:

            last_error = e


            print(

                f"\n[Batch {batch_id}] "
                f"Retry {retry}/{MAX_RETRY}"

            )

            print(
                f"Error: {e}"
            )


            if retry < MAX_RETRY:

                time.sleep(

                    RETRY_WAIT * retry

                )


    raise RuntimeError(

        f"Batch {batch_id} failed "
        f"after {MAX_RETRY} retries: "
        f"{last_error}"

    )


# ============================================================
# 11. 保存Batch
# ============================================================

def batch_file(batch_id):

    return os.path.join(

        BATCH_DIR,

        f"batch_{batch_id:06d}.csv"

    )


# ============================================================
# 12. 检查Batch是否已经完成
# ============================================================

def batch_is_completed(batch_id):

    path = batch_file(
        batch_id
    )

    if not os.path.exists(path):

        return False


    try:

        df = pd.read_csv(
            path
        )

        required_columns = {

            "_prediction_id",

            "deepseek_label",

            "deepseek_positive_probability"

        }

        if not required_columns.issubset(
            df.columns
        ):

            return False


        return True


    except Exception:

        return False


# ============================================================
# 13. 处理单个Batch任务
# ============================================================

def process_batch(

    batch_id,

    batch_df

):

    global completed_batches
    global failed_batches


    # --------------------------------------------------------
    # 已完成
    # --------------------------------------------------------

    if batch_is_completed(
        batch_id
    ):

        return (

            batch_id,

            "skipped"

        )


    try:

        prediction_df = predict_batch(

            batch_id,

            batch_df

        )


        output_path = batch_file(
            batch_id
        )


        # ----------------------------------------------------
        # 原子写入
        #
        # 防止程序写到一半突然中断
        # ----------------------------------------------------

        temp_path = (
            output_path
            + ".tmp"
        )


        prediction_df.to_csv(

            temp_path,

            index=False,

            encoding="utf-8-sig"

        )


        os.replace(

            temp_path,

            output_path

        )


        with counter_lock:

            completed_batches += 1


        return (

            batch_id,

            "completed"

        )


    except Exception as e:

        with counter_lock:

            failed_batches += 1


        print(

            f"\n[Batch {batch_id}] "
            f"FINAL FAILED: {e}"

        )


        return (

            batch_id,

            "failed"

        )


# ============================================================
# 14. 主程序
# ============================================================

def main():

    global completed_batches
    global failed_batches


    print("=" * 70)

    print(
        "DeepSeek Zero-shot Batch Prediction"
    )

    print("=" * 70)


    print(
        f"Model       : {MODEL_NAME}"
    )

    print(
        f"Batch Size  : {BATCH_SIZE}"
    )

    print(
        f"Workers     : {MAX_WORKERS}"
    )

    print(
        f"Input       : {DATA_PATH}"
    )

    print(
        f"Output      : {FINAL_OUTPUT}"
    )

    print("=" * 70)


    # ========================================================
    # 读取数据
    # ========================================================

    print(
        "\nLoading dataset..."
    )


    df = pd.read_csv(
        DATA_PATH
    )


    # --------------------------------------------------------
    # 检查必要列
    # --------------------------------------------------------

    required_columns = {

        "name",

        "answer",

        "year"

    }


    missing = (
        required_columns
        - set(df.columns)
    )


    if missing:

        raise ValueError(

            f"Missing columns: "
            f"{missing}"

        )


    print(
        f"Total rows: {len(df):,}"
    )


    # ========================================================
    # 创建稳定ID
    # ========================================================

    # 注意：
    #
    # 不修改原始数据
    #
    # 这个ID仅用于内部匹配
    #

    df = df.copy()


    df["_prediction_id"] = range(
        len(df)
    )


    # ========================================================
    # 计算Batch
    # ========================================================

    num_batches = (

        len(df)
        + BATCH_SIZE
        - 1

    ) // BATCH_SIZE


    print(
        f"Total batches: "
        f"{num_batches:,}"
    )


    # ========================================================
    # 检查断点
    # ========================================================

    completed_ids = []


    for batch_id in range(
        num_batches
    ):

        if batch_is_completed(
            batch_id
        ):

            completed_ids.append(
                batch_id
            )


    print(

        f"Already completed: "
        f"{len(completed_ids):,} batches"

    )


    remaining = (

        num_batches
        - len(completed_ids)

    )


    print(

        f"Remaining: "
        f"{remaining:,} batches"

    )


    if remaining == 0:

        print(
            "\nAll batches completed."
        )

    else:

        # ====================================================
        # 构造待处理任务
        # ====================================================

        tasks = []


        for batch_id in range(
            num_batches
        ):

            if batch_id in completed_ids:

                continue


            start = (

                batch_id
                * BATCH_SIZE

            )


            end = min(

                start
                + BATCH_SIZE,

                len(df)

            )


            batch_df = df.iloc[
                start:end
            ].copy()


            tasks.append(

                (
                    batch_id,

                    batch_df

                )

            )


        print(
            "\nStarting parallel prediction..."
        )


        start_time = time.time()


        # ====================================================
        # 10线程并发
        # ====================================================

        with ThreadPoolExecutor(

            max_workers=MAX_WORKERS

        ) as executor:


            future_to_batch = {

                executor.submit(

                    process_batch,

                    batch_id,

                    batch_df

                ): batch_id

                for batch_id, batch_df
                in tasks

            }


            with tqdm(

                total=len(tasks),

                desc="DeepSeek Prediction",

                unit="batch"

            ) as pbar:


                for future in as_completed(

                    future_to_batch

                ):

                    batch_id = (
                        future_to_batch[
                            future
                        ]
                    )


                    try:

                        result = future.result()


                        status = result[1]


                        if status == "completed":

                            pbar.update(1)


                        elif status == "skipped":

                            pbar.update(1)


                        elif status == "failed":

                            pbar.update(1)


                            print(

                                f"\nBatch "
                                f"{batch_id} "
                                f"failed."

                            )


                    except Exception as e:

                        pbar.update(1)

                        print(

                            f"\nBatch "
                            f"{batch_id} "
                            f"exception: "
                            f"{e}"

                        )


        elapsed = (
            time.time()
            - start_time
        )


        print(
            "\nPrediction phase finished."
        )


        print(

            f"Elapsed time: "
            f"{elapsed / 3600:.2f} hours"

        )


    # ========================================================
    # 15. 检查是否存在失败Batch
    # ========================================================

    failed_batch_ids = []


    for batch_id in range(
        num_batches
    ):

        if not batch_is_completed(
            batch_id
        ):

            failed_batch_ids.append(
                batch_id
            )


    if failed_batch_ids:

        print(
            "\nWARNING!"
        )


        print(

            f"Still incomplete: "
            f"{len(failed_batch_ids)} batches"

        )


        print(
            "First failed batches:"
        )


        print(
            failed_batch_ids[:20]
        )


        print(

            "\n请重新运行程序。"
            "程序会自动跳过已经完成的Batch，"
            "只继续处理失败Batch。"

        )


        return


    # ========================================================
    # 16. 合并所有Batch
    # ========================================================

    print(
        "\nAll batches completed."
    )


    print(
        "Merging prediction files..."
    )


    prediction_parts = []


    for batch_id in tqdm(

        range(num_batches),

        desc="Merging batches",

        unit="batch"

    ):

        path = batch_file(
            batch_id
        )


        batch_prediction = pd.read_csv(
            path
        )


        prediction_parts.append(
            batch_prediction
        )


    predictions = pd.concat(

        prediction_parts,

        ignore_index=True

    )


    # ========================================================
    # 17. 按内部ID排序
    # ========================================================

    predictions = predictions.sort_values(

        "_prediction_id"

    ).reset_index(
        drop=True
    )


    # ========================================================
    # 18. 检查预测数量
    # ========================================================

    if len(predictions) != len(df):

        raise RuntimeError(

            f"Prediction count mismatch: "

            f"expected {len(df):,}, "

            f"got {len(predictions):,}"

        )


    # ========================================================
    # 19. 检查ID完整性
    # ========================================================

    expected_ids = set(

        df["_prediction_id"]

    )


    actual_ids = set(

        predictions["_prediction_id"]

    )


    if expected_ids != actual_ids:

        raise RuntimeError(

            "Prediction IDs do not "
            "match original data."

        )


    # ========================================================
    # 20. 合并原始数据
    # ========================================================

    print(
        "Restoring original columns..."
    )


    final_df = df.merge(

        predictions,

        on="_prediction_id",

        how="left",

        validate="one_to_one"

    )


    # ========================================================
    # 21. 删除内部ID
    # ========================================================

    final_df = final_df.drop(

        columns=[
            "_prediction_id"
        ]

    )


    # ========================================================
    # 22. 保持原始列在前
    # ========================================================

    original_columns = [

        "name",

        "answer",

        "year"

    ]


    prediction_columns = [

        "deepseek_label",

        "deepseek_positive_probability"

    ]


    final_df = final_df[

        original_columns
        + prediction_columns

    ]


    # ========================================================
    # 23. 最终保存
    # ========================================================

    temp_final = (

        FINAL_OUTPUT
        + ".tmp"

    )


    print(
        "\nSaving final CSV..."
    )


    final_df.to_csv(

        temp_final,

        index=False,

        encoding="utf-8-sig"

    )


    os.replace(

        temp_final,

        FINAL_OUTPUT

    )


    # ========================================================
    # 24. 最终检查
    # ========================================================

    print(
        "\nChecking final file..."
    )


    check_df = pd.read_csv(

        FINAL_OUTPUT

    )


    print(

        f"Final rows: "
        f"{len(check_df):,}"

    )


    print(
        "\nFinal columns:"
    )


    for column in check_df.columns:

        print(
            f"  - {column}"
        )


    # ========================================================
    # 25. 预测分布
    #
    # 不计算性能指标
    # ========================================================

    print(
        "\nPrediction Distribution:"
    )


    print(

        check_df[
            "deepseek_label"
        ].value_counts()

    )


    print(
        "\nPrediction Percentage:"
    )


    print(

        check_df[
            "deepseek_label"
        ].value_counts(
            normalize=True
        )

    )


    # ========================================================
    # 26. 完成
    # ========================================================

    print(
        "\n" + "=" * 70
    )


    print(
        "Prediction completed successfully!"
    )


    print(
        "=" * 70
    )


    print(
        f"\nFinal file:\n"
        f"{FINAL_OUTPUT}"
    )


    print(

        "\nBatch files:\n"
        f"{BATCH_DIR}"

    )


    print(
        "\nOriginal columns preserved:"
    )


    print(
        "name"
    )

    print(
        "answer"
    )

    print(
        "year"
    )


    print(
        "\nAdded prediction columns:"
    )


    print(
        "deepseek_label"
    )

    print(
        "deepseek_positive_probability"
    )


    print(
        "=" * 70
    )


# ============================================================
# 27. 程序入口
# ============================================================

if __name__ == "__main__":

    main()