# 中国上市公司业绩说明会管理层回复情感分析

本仓库提供关于**中国上市公司业绩说明会管理层回复情感识别与语调测量**研究的代码及相关复现材料。

本研究以中国上市公司业绩说明会问答环节中的管理层回复为研究对象，采用词典方法、预训练语言模型和大语言模型识别管理层回复的情感倾向，并进一步将回复层面的情感分类结果聚合至公司—年度层面，构建管理层回复净语调（Tone）指标。

本仓库主要包含六种情感测量方法的相关代码、模型训练与评价程序、全量文本预测程序、交叉验证记录、公司—年度净语调聚合程序，以及市场反应检验的相关代码和数据来源说明，旨在提高研究过程的透明度和结果的可复现性。

---

## 1. 研究概述

本研究聚焦于中国上市公司业绩说明会问答环节中的管理层回复，并将管理层回复情感识别构建为二分类任务。

**研究分析单位为完整的管理层回复（response-level）**，即每一条完整的管理层回答作为一个独立观测样本，而不是将单独句子作为主要分析单位。

人工标注数据采用以下二元标签定义：

| 标签 | 情感类别 |
|---|---|
| 0 | Negative（负向） |
| 1 | Positive（正向） |

本研究比较以下六种情感测量方法：

1. LM Dictionary
2. Chinese Financial Dictionary
3. FinBERT (fine-tuned)
4. StructBERT
5. StructBERT (fine-tuned)
6. DeepSeek-V4-Flash-0731 (zero-shot)

不同方法首先在管理层回复层面识别正向或负向情感，随后采用统一的净语调计算方法，构建公司—年度层面的 Tone 指标。

---

## 2. 数据集

### 2.1 人工标注数据

研究使用 **10,000 条人工标注的管理层回复**进行模型训练与评价。

样本类别分布如下：

| 标签 | 情感类别 | 样本数量 |
|---|---|---:|
| 0 | 负向 | 2,674 |
| 1 | 正向 | 7,326 |
| **合计** | | **10,000** |

人工标注数据采用回复层面（response-level）标注方式，每条完整管理层回复对应一个情感标签。

### 2.2 数据格式

模型训练和评价程序所使用的 CSV 文件至少需要包含以下字段：

```text
sentence
label
```

其中：

- `sentence`：完整的管理层回复文本。
- `label`：人工标注的二分类情感标签，0 表示负向，1 表示正向。

为支持交叉验证样本追踪及样本外预测结果核验，相关数据还可以包含：

- `response_id`：每条管理层回复的唯一标识符，用于关联样本划分记录和预测结果。

`response_id` 仅用于样本识别和结果追踪，不作为模型输入特征。

### 2.3 数据隐私

由于人工标注语料涉及原始管理层回复文本，公开复现材料不直接披露相关原始文本。

对于交叉验证记录及样本外预测记录，采用匿名化样本标识符（anonymized response ID），以便核查样本划分、预测类别及评价指标，同时保护原始文本内容。

---

## 3. 情感测量方法

本研究采用六种方法构建管理层回复情感指标。

### 3.1 LM Dictionary

采用 Loughran–McDonald（LM）金融情感词典识别管理层回复中的积极词汇和消极词汇。

相关词典文件及程序位于：

```text
Dictionary/
```

其中：

- `lm_pos.txt`：LM 积极词典。
- `lm_neg.txt`：LM 消极词典。

首先计算每条回复的词典情感得分：

```math
Score_{ij}=PosCount_{ij}-NegCount_{ij}
```

其中， $PosCount$ 和 $NegCount$ 分别表示积极词汇和消极词汇的数量, $i$ 表示公司， $j$ 表示该公司某年度的一条管理层回复。

随后采用以下规则确定回复类别：

- `Score > 0`：Positive（正向）；
- `Score <= 0`：Negative（负向）。

上述二分类阈值是本文为统一情感分类口径而设定的操作性规则。

### 3.2 Chinese Financial Dictionary

采用中文金融情感词典识别管理层回复中的积极和消极情感词汇。

相关词典文件包括：

- `du_pos.txt`：中文金融积极词典。
- `du_neg.txt`：中文金融消极词典。

情感得分及二分类规则与 LM Dictionary 保持一致，即积极词汇数量大于消极词汇数量时判定为正向，否则判定为负向。

### 3.3 FinBERT

研究采用中文金融情感模型 FinBERT 进行管理层回复情感分类。

FinBERT 相关程序位于：

```text
FinBert/
```

该目录包含模型微调、五折交叉验证、评价、预测及相关辅助程序。

模型最终采用与人工标注数据一致的二分类标签：

```text
0 = Negative
1 = Positive
```

对于模型预测结果，依据正向和负向类别对应的 Softmax 概率，采用最大概率原则确定最终预测类别。

同时保留正向类别的预测概率，用于 ROC-AUC 等分类性能评价。

### 3.4 StructBERT

研究采用中文 StructBERT 进行管理层回复情感分类，并分别考察未微调模型和微调模型的表现。

相关程序位于：

```text
StructBert/
```

其中：

- StructBERT：使用原始预训练情感分类模型进行基准评价。
- StructBERT (fine-tuned)：在本文人工标注的管理层回复数据上进一步训练，并进行模型评价和全量文本预测。

模型采用统一的二分类标签：

```text
0 = Negative
1 = Positive
```

对于模型输出，采用正向和负向类别 Softmax 概率的最大值确定最终预测类别，并保留正向类别预测概率用于 ROC-AUC 计算。

### 3.5 DeepSeek

研究进一步采用 DeepSeek 作为大语言模型比较方法。

相关程序位于：

```text
Deepseek/
```

DeepSeek 采用基于提示词的零样本分类（Prompt-based Zero-shot Classification），不对模型参数进行进一步训练。

模型针对每条管理层回复输出情感分类标签及正向类别预测概率。

其中：

- `label`：回复层面的最终分类结果；
- `positive_probability`：模型判断回复属于正向类别的预测概率。

DeepSeek 的分类标签用于后续净语调构建，正向预测概率用于分类性能评价。

运行相关程序需要使用者自行配置 API 凭证。本仓库不提供 API Key 或其他个人访问凭证。

### 3.6 六种方法的统一分类口径

尽管六种方法在原始输出形式上存在差异，但最终均转换为统一的二分类结果：

| 方法 | 回复层面的原始输出 | 正负类别判定 |
|---|---|---|
| LM Dictionary | 积极词数量、消极词数量 | 积极词数量大于消极词数量时为正向，否则为负向 |
| Chinese Financial Dictionary | 积极词数量、消极词数量 | 积极词数量大于消极词数量时为正向，否则为负向 |
| FinBERT (fine-tuned) | 正向、负向 Softmax 概率 | 选择概率较大的类别 |
| StructBERT | 正向、负向 Softmax 概率 | 选择概率较大的类别 |
| StructBERT (fine-tuned) | 正向、负向 Softmax 概率 | 选择概率较大的类别 |
| DeepSeek | 分类标签、正向预测概率 | 根据模型返回的分类标签确定类别 |

所有方法均采用：

```text
1 = Positive
0 = Negative
```

---

## 4. 模型训练与评价

### 4.1 五折交叉验证

对于 FinBERT (fine-tuned) 和 StructBERT (fine-tuned)，研究采用分层五折交叉验证（Stratified Five-fold Cross-validation）评价模型分类性能。

主要设置如下：

| 参数 | 设置 |
|---|---|
| 交叉验证方法 | Stratified K-fold |
| 折数 | 5 |
| 随机种子 | 42 |
| 训练集 | 每折约占 80% |
| 验证集 | 每折约占 20% |

每一折均独立进行模型初始化和训练，不沿用上一折训练结束后的模型权重。

每条人工标注回复在整个五折交叉验证中仅作为一次验证样本，并在其余四折中作为训练样本。

验证集用于模型性能评估及模型选择，不参与对应折的梯度更新。

### 4.2 评价指标

本研究采用以下指标评价模型分类性能：

- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- ROC-AUC
- Confusion Matrix

考虑到人工标注数据中正负类别存在一定程度的不平衡，研究同时报告宏平均指标，以更加全面地评价模型在不同类别上的分类表现。

对于深度学习模型和 DeepSeek，正向类别预测概率用于计算 ROC-AUC；最终预测标签用于计算其他分类评价指标。

### 4.3 交叉验证复现材料

FinBERT 和 StructBERT 目录中提供相应的交叉验证记录及实验元数据。

其中：

- `cv_split_records.csv`：记录每条匿名化样本在各折中的训练集或验证集身份。
- `oof_predictions.csv`：记录 FinBERT 五折交叉验证的样本外预测结果。
- `experiment_meta.json`：记录实验模型来源、标签映射、随机种子、交叉验证设置及相关实验信息。

样本外预测记录包含匿名化样本 ID、真实标签、所属 Fold、预测标签及正向类别预测概率，可用于重新计算分类评价指标和混淆矩阵。

---

## 5. 全量文本预测与公司—年度净语调构建

本研究不仅评价模型在人工标注数据上的分类表现，还进一步将六种方法应用于全量管理层回复数据，以构建公司—年度层面的语调变量。

### 5.1 全量管理层回复预测

各方法首先对管理层回复进行情感识别，生成回复层面的预测类别。

相关预测程序包括：

- 词典方法的全量文本预测；
- FinBERT (fine-tuned) 模型的全量文本预测；
- StructBERT 和 StructBERT (fine-tuned) 的全量文本预测；
- DeepSeek 零样本全量文本预测。

对于深度学习模型和 DeepSeek，预测程序还保留相应的正向类别预测概率。

需要注意，回复层面的预测概率主要用于模型分类性能评价和 ROC-AUC 计算，并不直接用于本文最终公司—年度净语调指标的计算。

### 5.2 公司—年度净语调指标

在获得每条管理层回复的正向或负向分类结果后，研究按照公司和年度进行聚合，分别统计每个公司—年度内的正向回复数量和负向回复数量。

最终净语调（Tone）计算公式为：

```math
Tone_{it} =
\frac{Positive_{it} - Negative_{it}}
{Positive_{it} + Negative_{it}}
```

其中：

* $Tone\_{it}$：公司 $i$ 在年度 $t$ 的净语调；
* $Positive\_{it}$：公司 $i$ 在年度 $t$ 的正向管理层回复数量；
* $Negative\_{it}$：公司 $i$ 在年度 $t$ 的负向管理层回复数量。

该指标取值范围为 $[-1,1]$。

* Tone 越接近 1，说明正向回复相对越多，管理层回复整体语调越积极；
* Tone 越接近 -1，说明负向回复相对越多，管理层回复整体语调越消极；
* Tone 等于 0，说明正向回复和负向回复数量相等。

六种方法均采用上述统一的公司—年度聚合公式，以保证不同情感测量方法之间的可比性。

### 5.3 缺失值与零分母处理

对于无法用于情感识别的缺失数据及无效回复，按照相应程序的有效性判断规则进行处理。

当某公司—年度的正向回复数量与负向回复数量之和为零时，净语调指标无法计算，记为缺失值，不人为赋值为零。

### 5.4 聚合程序

公司—年度净语调指标的统一构建程序位于仓库根目录：

```text
GetTone.py
```

该程序用于将不同方法生成的回复层面正负分类结果聚合为公司—年度层面的净语调指标。

---

## 6. 市场反应检验与 Token 长度统计

### 6.1 管理层回复 Token 长度统计

为考察模型最大输入长度限制可能导致的文本截断及潜在信息损失，本研究提供 `calculate_token_lengths.py`，用于分别调用 FinBERT 和 StructBERT 对应的分词器，对管理层回复的 Token 长度进行统计。

该程序统计有效回复数量、平均 Token 长度、中位数 Token 长度、超过 512 Tokens 的回复数量及其占比等指标。长度统计不进行 512 Tokens 截断，并按照程序设置处理模型输入所需的特殊标记。

运行前应根据本地环境配置输入文件路径、模型路径及相关依赖。该程序用于文本长度统计，不执行模型训练或情感预测。

### 6.2 市场反应检验

市场反应检验相关程序位于：

```text
Market-reaction validation/
```

该文件夹提供累计异常收益率（CAR）的计算程序、市场反应回归检验程序及数据来源说明。

| 文件 | 主要功能 |
|---|---|
| `calculate_CAR.do` | 采用事件研究法和市场模型，计算上市公司召开业绩说明会前后一个交易日（[-1,+1]）的累计异常收益率（CAR） |
| `Market_reaction.do` | 检验不同管理层回复语调测度与股票市场反应（CAR）之间的关系 |
| `Data_Sources.md` | 说明市场反应分析所涉及的数据来源、指标及获取渠道 |

`calculate_CAR.do` 根据个股日收益率和市场日收益率估计市场模型，计算实际收益率与预期收益率之差得到异常收益率，并对指定事件窗口内的异常收益率加总，构建 CAR。

`Market_reaction.do` 用于检验不同方法构建的管理层回复语调指标与 CAR 之间的关系。相关原始数据主要来源于 CSMAR 和 Wind 数据库。具体数据来源、指标说明及获取渠道见 [`Market-reaction validation/Data_Sources.md`](Market-reaction%20validation/Data_Sources.md)。

本仓库提供相关程序和数据来源说明，不直接提供 CSMAR、Wind 等商业数据库的原始数据。研究者可通过所在机构订阅的数据库或其他合法授权渠道获取所需数据。

---

## 7. 仓库结构

本仓库按照不同情感测量方法及其研究功能组织，具体目录如下：

```text
Chinese-Earnings-Call-Sentiment/
│
├── README.md
├── requirements.txt
├── GetTone.py
├── calculate_token_lengths.py
│
├── Deepseek/
│   ├── Deepseek_evaluate.py
│   └── Deepseek_prediction.py
│
├── Dictionary/
│   ├── Dictionary_evaluate.py
│   ├── Dictionary_prediction.py
│   ├── du_neg.txt
│   ├── du_pos.txt
│   ├── lm_neg.txt
│   └── lm_pos.txt
│
├── FinBert/
│   ├── custom_trainer.py
│   ├── train_cv.py
│   ├── utils.py
│   ├── FinBert-tone-chinese_finetuning.py
│   ├── FinBert_finetuned_prediction.py
│   ├── FinBert_sentence_majority_vote.py
│   ├── cv_split_records.csv
│   ├── oof_predictions.csv
│   └── experiment_meta.json
│
├── StructBert/
│   ├── StructBert_finetuning.py
│   ├── StructBert_baseline_evaluate.py
│   ├── StructBert_finetuned_evaluate.py
│   ├── StructBert_finetuned_prediction.py
│   ├── cv_split_records.csv
│   └── experiment_meta.json
│
└── Market-reaction validation/
    ├── calculate_CAR.do
    ├── Market_reaction.do
    └── Data_Sources.md
```

### 7.1 Deepseek 文件夹

| 文件 | 主要功能 |
|---|---|
| `Deepseek_evaluate.py` | DeepSeek 情感分类评价 |
| `Deepseek_prediction.py` | DeepSeek 对管理层回复进行情感预测 |

### 7.2 Dictionary 文件夹

| 文件 | 主要功能 |
|---|---|
| `Dictionary_evaluate.py` | 词典方法的情感分类评价 |
| `Dictionary_prediction.py` | 词典方法对管理层回复进行情感预测 |
| `lm_pos.txt` | LM 积极词典 |
| `lm_neg.txt` | LM 消极词典 |
| `du_pos.txt` | 中文金融积极词典 |
| `du_neg.txt` | 中文金融消极词典 |

### 7.3 FinBert 文件夹

| 文件 | 主要功能 |
|---|---|
| `custom_trainer.py` | FinBERT 训练过程所需的自定义 Trainer 程序 |
| `train_cv.py` | FinBERT 五折交叉验证程序 |
| `utils.py` | FinBERT 训练及评价所需的辅助函数 |
| `FinBert-tone-chinese_finetuning.py` | 中文 FinBERT 微调程序 |
| `FinBert_finetuned_prediction.py` | FinBERT (fine-tuned) 全量文本预测程序 |
| `FinBert_sentence_majority_vote.py` | FinBERT 基于句子级预测结果进行多数投票的补充分析程序 |
| `cv_split_records.csv` | 五折交叉验证样本划分记录 |
| `oof_predictions.csv` | 五折交叉验证样本外预测记录 |
| `experiment_meta.json` | FinBERT 实验元数据 |

### 7.4 StructBert 文件夹

| 文件 | 主要功能 |
|---|---|
| `StructBert_finetuning.py` | StructBERT 模型微调程序 |
| `StructBert_baseline_evaluate.py` | StructBERT 基准模型评价程序 |
| `StructBert_finetuned_evaluate.py` | StructBERT (fine-tuned) 模型评价程序 |
| `StructBert_finetuned_prediction.py` | StructBERT 和 StructBERT (fine-tuned) 全量文本预测程序 |
| `cv_split_records.csv` | 五折交叉验证样本划分记录 |
| `experiment_meta.json` | StructBERT 实验元数据 |

### 7.5 Market-reaction validation 文件夹

| 文件 | 主要功能 |
|---|---|
| `calculate_CAR.do` | 采用事件研究法和市场模型计算事件窗口 [-1,+1] 内的累计异常收益率（CAR） |
| `Market_reaction.do` | 检验不同管理层回复语调测度与股票市场反应（CAR）之间的关系 |
| `Data_Sources.md` | 市场反应分析的数据来源、指标及获取渠道说明 |

### 7.6 根目录文件

| 文件 | 主要功能 |
|---|---|
| `README.md` | 研究说明、代码结构及复现指南 |
| `requirements.txt` | Python 依赖包及版本 |
| `GetTone.py` | 将回复层面的情感分类结果聚合为公司—年度净语调指标 |
| `calculate_token_lengths.py` | 统计 FinBERT 和 StructBERT 分词器下的管理层回复 Token 长度 |

---

## 8. 运行环境与依赖

研究实验运行环境如下：

```text
Operating System: Ubuntu 22.04
Python: 3.12
CUDA: 12.8.1
PyTorch: 2.10.0
Transformers: 5.8.1
Datasets: 4.8.4
Scikit-learn: 1.9.0
Pandas: 2.3.3
NumPy: 2.5.1
```

主要 Python 依赖包及版本见：

```text
requirements.txt
```

安装依赖：

```bash
pip install -r requirements.txt
```

不同模型可能需要额外配置相应的模型下载环境、计算设备及 API 访问权限。具体运行参数、模型路径和输入文件路径应根据代码中的配置进行设置。市场反应检验程序为 Stata `.do` 文件，需在具备相应 Stata 环境及数据访问权限的条件下运行。

---

## 9. 复现流程说明

为便于理解本研究从回复层面情感识别到公司—年度净语调构建及市场反应检验的整体流程，主要步骤如下：

**Step 1：准备数据**

准备符合程序要求的管理层回复文本数据，并按照相应程序的要求提供文本字段及必要的样本标识信息。

**Step 2：模型训练与评价**

运行相应的模型微调、五折交叉验证及评价程序，获得模型分类性能指标和相关实验记录。

**Step 3：全量文本情感预测**

分别运行词典方法、FinBERT、StructBERT 和 DeepSeek 的预测程序，对全量管理层回复进行情感识别，生成回复层面的正负分类结果。

**Step 4：构建公司—年度净语调**

使用根目录下的 `GetTone.py`，将回复层面的正负分类结果按照公司和年度进行聚合，计算净语调指标。

**Step 5：统计 Token 长度**

根据需要运行根目录下的 `calculate_token_lengths.py`，统计 FinBERT 和 StructBERT 对应分词器下的管理层回复长度，以及超过 512 Tokens 的回复数量和比例。

**Step 6：计算 CAR 并检验市场反应**

在获取相应的股票市场交易数据及公司层面数据后，运行 `Market-reaction validation/calculate_CAR.do` 计算累计异常收益率（CAR），再运行 `Market_reaction.do` 检验不同语调测度与 CAR 之间的关系。具体数据来源及变量构建说明见 `Market-reaction validation/Data_Sources.md`。

---

## 10. 复现材料与可核验性

本仓库提供的代码和实验材料旨在支持研究过程的独立核验。

其中：

- 模型训练及评价程序用于核查模型训练和分类性能；
- 交叉验证划分记录用于核查训练集和验证集的样本身份；
- 样本外预测记录用于重新计算分类评价指标；
- 实验元数据用于记录模型来源、标签映射和实验设置；
- 全量文本预测程序用于核查管理层回复层面的情感识别过程；
- `GetTone.py` 用于核查回复层面分类结果向公司—年度净语调指标的聚合过程；
- `calculate_token_lengths.py` 用于核查两种模型对应分词器下的文本长度分布；
- 市场反应检验相关 `.do` 文件用于核查 CAR 的计算过程及语调指标与市场反应之间的实证检验；
- `Data_Sources.md` 用于说明市场反应分析所需数据的来源、指标及获取渠道。

本仓库不公开原始人工标注管理层回复文本，也不包含 DeepSeek API Key 等个人访问凭证。CSMAR 和 Wind 等商业数据库的原始数据不随仓库公开，研究者需通过合法授权渠道获取。

---

## 11. 联系方式

如对研究方法、模型实现或代码复现存在疑问，欢迎通过 GitHub Issues 进行交流，或联系对应研究论文的作者。
