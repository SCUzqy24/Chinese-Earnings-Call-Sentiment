#词典预测
import pandas as pd
import jieba
from tqdm import tqdm

# =======================
# 1. 文件路径
# =======================

INPUT_PATH = "2017-22_bePredicted.csv"
OUTPUT_PATH = "2017-22_dictionary_prediction.xlsx"

# =======================
# 2. 读取数据
# =======================

df = pd.read_csv(INPUT_PATH)

# 确保字段存在
df = df[['name', 'answer', 'year']].dropna()

texts = df['answer'].astype(str).tolist()

print(f"样本数: {len(texts)}")

# =======================
# 3. 加载词典
# =======================

def load_dict(path):
    with open(path, "r", encoding="utf-8") as f:
        return set([w.strip() for w in f if w.strip()])

lm_pos = load_dict("lm_pos.txt")
lm_neg = load_dict("lm_neg.txt")

du_pos = load_dict("du_pos.txt")
du_neg = load_dict("du_neg.txt")

print(f"LM 正词数: {len(lm_pos)}, 负词数: {len(lm_neg)}")
print(f"DU 正词数: {len(du_pos)}, 负词数: {len(du_neg)}")

# =======================
# 4. 词典预测函数
# =======================

def dict_predict(texts, pos_dict, neg_dict):
    preds = []

    for text in tqdm(texts):

        words = jieba.lcut(text)

        pos_cnt = sum(1 for w in words if w in pos_dict)
        neg_cnt = sum(1 for w in words if w in neg_dict)

        score = pos_cnt - neg_cnt

        if score > 0:
            preds.append(1)
        elif score < 0:
            preds.append(0)
        else:
            preds.append(0)  # 保守策略

    return preds

# =======================
# 5. LM 预测
# =======================

print("\nRunning LM dictionary prediction...")
lm_preds = dict_predict(texts, lm_pos, lm_neg)

# =======================
# 6. DU 预测
# =======================

print("\nRunning DU dictionary prediction...")
du_preds = dict_predict(texts, du_pos, du_neg)

# =======================
# 7. 合并结果
# =======================

df['LM_sentiment'] = lm_preds
df['DU_sentiment'] = du_preds

# （可选）情感标签版本（方便查看）
df['LM_label'] = df['LM_sentiment'].map({1: '正面', 0: '负面'})
df['DU_label'] = df['DU_sentiment'].map({1: '正面', 0: '负面'})

# =======================
# 8. 保存结果
# =======================

df.to_excel(OUTPUT_PATH, index=False)

print(f"\n预测完成，结果已保存至: {OUTPUT_PATH}")