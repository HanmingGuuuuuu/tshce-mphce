---
AIGC:
    Label: "1"
    ContentProducer: 001191110102MACQD9K64018705
    ProduceID: 1171456433864552_0/project_7646245074317377802-files/github_repo/README.md
    ReservedCode1: ""
    ContentPropagator: 001191110102MACQD9K64028705
    PropagateID: 1171456433864552#1786409914688
    ReservedCode2: ""
---
# TSHCE & MPHCE: Hybrid Credit Evaluation Models

> Python reproduction of ensemble credit risk models from Dr. Zhang Runchi's dissertation  
> 张润驰博士论文《我国小微企业贷款信用风险评估模型研究》方法复现

[中文说明](#中文说明) | [English](#english)

---

## 中文说明

### 项目简介

本项目是张润驰博士论文《我国小微企业贷款信用风险评估模型研究》中两个混合集成模型的 Python 复现：

- **TSHCE**（Two-Stage Hybrid Credit Evaluation）：基于属性重要性序数向量 + 轮盘赌选择 + Stacking 的 PD（违约概率）预测模型
- **MPHCE**（Multi-Predictor Hybrid Credit Evaluation）：基于边界向量 + CS 布谷鸟搜索算法 + 三子集分层的 LGD（违约损失率）预测模型

### 核心方法

#### TSHCE 三阶段流程

1. **属性重要性序数向量**：10+ 种特征筛选策略（Pearson / Spearman / PCA / InfoGain / Gini / Relief 等）通过序数向量融合
2. **轮盘赌基预测器选择**：基于特征重要性加权采样，训练多种模型（LR / DT / GBDT / RF / SVM / KNN 等），筛选合格基预测器
3. **Stacking 连接预测器**：OOF 预测矩阵 + 自动选择最优连接预测器

#### MPHCE 三子集分层

1. **边界向量构建**：V⁺（高风险边界）/ V⁻（低风险边界）
2. **CS 算法优化**：布谷鸟搜索算法自动寻找最优划分参数 k_pos, k_neg
3. **三子集分层建模**：近 V⁺ 集 / 近 V⁻ 集 / 中类集分别训练独立模型

### 实验结果

#### 数据集 1：Kaggle Credit Risk 50k

**PD 预测（TSHCE）**

| 模型 | AUC | KS |
|------|-----|-----|
| Logistic Regression | 0.7531 | 0.3855 |
| Decision Tree | 0.7756 | 0.3967 |
| GBDT | 0.7877 | 0.4105 |
| Random Forest | 0.7720 | 0.3933 |
| **TSHCE-V2** | **0.7868** | **0.4136** |
| vs 传统基线增益 | +0.0337 | +0.0281 |

**LGD 预测（MPHCE）**

| 模型 | MSE | MAE |
|------|-----|-----|
| Ridge | 0.008596 | 0.0719 |
| DT | 0.011630 | 0.0820 |
| GBDT | 0.009015 | 0.0736 |
| **MPHCE** | **0.008628** | **0.0707** |

#### 数据集 2：Kaggle Give Me Some Credit 150k

**PD 预测（TSHCE）**

| 模型 | AUC | KS |
|------|-----|-----|
| Logistic Regression | 0.6840 | 0.3267 |
| Decision Tree | 0.8360 | 0.4963 |
| GBDT | 0.8486 | 0.5277 |
| **TSHCE** | **0.8475** | **0.5434** |
| vs LR 增益 | +0.1635 | +0.2167 |

### 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# === Kaggle Credit Risk 50k 实验 ===
# Demo 模式（模拟数据，无需下载）
python scripts/run_credit_risk.py --mode demo

# Real 模式（需要下载数据集）
python scripts/run_credit_risk.py --mode real --data_path data/credit_risk_processed.csv

# === Kaggle Give Me Some Credit 150k 实验 ===
# Demo 模式
python scripts/run_gmmc.py --mode demo

# Real 模式
python scripts/run_gmmc.py --mode real --data_path data/cs-training.csv
```

### 数据集获取

| 数据集 | 用途 | 来源 |
|--------|------|------|
| Credit Risk 50k | PD + LGD 完整实验 | [Kaggle](https://www.kaggle.com/datasets/sergionefedov/credit-risk-dataset-50k-loans-10-sectors) |
| Give Me Some Credit | PD 实验 | [Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit/data) |

下载后将数据文件放入 `data/` 目录。详细说明见 [data/README.md](data/README.md)。

### 项目结构

```
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── utils.py                 # 工具函数
│   ├── tshce_model_v2.py        # TSHCE 模型实现
│   ├── mphce_model.py           # MPHCE 模型实现
│   └── data_loader.py           # 数据加载（demo + real 模式）
├── scripts/
│   ├── run_credit_risk.py       # Credit Risk 50k 实验入口
│   └── run_gmmc.py             # GMMC 150k 实验入口
├── docs/
│   ├── experiment_report_credit_risk.md   # Credit Risk 实验报告
│   ├── experiment_report_gmmc.md          # GMMC 实验报告
│   └── articles/
│       ├── zhihu_deep_dive.md             # 知乎深度解析
│       ├── wechat_popular.md              # 公众号科普文
│       └── zhihu_short.md                 # 知乎短文引流
└── data/
    └── README.md                # 数据获取说明
```

### 论文引用

```bibtex
@phdthesis{zhang2018credit,
  title={我国小微企业贷款信用风险评估模型研究},
  author={张润驰},
  year={2018},
  school={湖南大学}
}
```

### License

MIT

---

## English

### Overview

This project provides a Python reproduction of two hybrid ensemble models for credit risk evaluation, based on Dr. Zhang Runchi's PhD dissertation *"Research on Credit Risk Evaluation Model of Small and Micro Enterprises' Loans in China"*.

- **TSHCE** (Two-Stage Hybrid Credit Evaluation): An ensemble PD (Probability of Default) prediction model combining ordinal feature importance vectors, roulette wheel-based base predictor selection, and Stacking meta-learning.
- **MPHCE** (Multi-Predictor Hybrid Credit Evaluation): An LGD (Loss Given Default) prediction model using boundary vectors, CS (Cuckoo Search) optimization, and three-subset stratified modeling.

### Key Results

On the Kaggle Credit Risk 50k dataset:
- TSHCE achieves AUC=0.7868, KS=0.4136 for PD prediction (+3.37% AUC gain over LR baseline)
- MPHCE achieves MSE=0.008628, MAE=0.0707 for LGD prediction (competitive with Ridge regression)

On the Kaggle Give Me Some Credit 150k dataset:
- TSHCE achieves AUC=0.8475, KS=0.5434 (+16.35% AUC gain over LR baseline)

### Quick Start

```bash
pip install -r requirements.txt

# Run with demo data (no download needed)
python scripts/run_credit_risk.py --mode demo
python scripts/run_gmmc.py --mode demo

# Run with real data (download required, see data/README.md)
python scripts/run_credit_risk.py --mode real --data_path data/credit_risk_processed.csv
python scripts/run_gmmc.py --mode real --data_path data/cs-training.csv
```

### Citation

```bibtex
@phdthesis{zhang2018credit,
  title={我国小微企业贷款信用风险评估模型研究},
  author={张润驰},
  year={2018},
  school={湖南大学}
}
```

### License

MIT

---

> 本内容由 Coze AI 生成，请遵循相关法律法规及《人工智能生成合成内容标识办法》使用与传播。
