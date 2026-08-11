---
AIGC:
    Label: "1"
    ContentProducer: 001191110102MACQD9K64018705
    ProduceID: 1171456433864552_0/project_7646245074317377802-files/github_repo/data/README.md
    ReservedCode1: ""
    ContentPropagator: 001191110102MACQD9K64028705
    PropagateID: 1171456433864552#1786409952990
    ReservedCode2: ""
---
# 数据集说明 / Dataset Information

## 数据集 1：Credit Risk 50k

**用途**：PD（违约概率）+ LGD（违约损失率）完整实验

**来源**：[Kaggle - Credit Risk Dataset 50k](https://www.kaggle.com/datasets/sergionefedov/credit-risk-dataset-50k-loans-10-sectors)

**下载步骤**：
1. 访问上述 Kaggle 链接
2. 下载数据集（需 Kaggle 账号）
3. 将文件放入此目录，命名为 `credit_risk_processed.csv`

**运行命令**：
```bash
python scripts/run_credit_risk.py --mode real --data_path data/credit_risk_processed.csv
```

---

## 数据集 2：Give Me Some Credit (GMMC)

**用途**：PD（违约概率）实验（无 LGD 标签）

**来源**：[Kaggle - Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)

**下载步骤**：
1. 访问上述 Kaggle 链接
2. 下载 `cs-training.csv`
3. 将文件放入此目录

**运行命令**：
```bash
python scripts/run_gmmc.py --mode real --data_path data/cs-training.csv
```

---

## Demo 模式

无需下载数据即可运行演示：

```bash
python scripts/run_credit_risk.py --mode demo
python scripts/run_gmmc.py --mode demo
```

Demo 模式使用模拟数据验证代码逻辑和模型流程。

---

## Dataset 1: Credit Risk 50k

**Source**: [Kaggle](https://www.kaggle.com/datasets/sergionefedov/credit-risk-dataset-50k-loans-10-sectors)  
**File**: `credit_risk_processed.csv`  
**Use**: PD + LGD full experiment

## Dataset 2: Give Me Some Credit

**Source**: [Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit/data)  
**File**: `cs-training.csv`  
**Use**: PD experiment only (no LGD labels)

---

> 本内容由 Coze AI 生成，请遵循相关法律法规及《人工智能生成合成内容标识办法》使用与传播。
