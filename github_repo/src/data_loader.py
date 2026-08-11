# -*- coding: utf-8 -*-
"""
数据加载模块 - 支持两种模式
1. demo模式：模拟数据（模拟小微企业客群特征分布），快速验证代码逻辑
2. real模式：Kaggle Credit Risk Dataset 50k，真实信贷数据验证方法论
"""
import numpy as np
import pandas as pd
import os
import sys

# ============================================================
# Demo模式：模拟数据
# ============================================================

FEATURE_NAMES_DEMO = [
    "近6月逾期次数", "近12月查询次数", "信用卡使用率", "贷款余额比",
    "账户年限", "近3月逾期天数", "历史最大逾期天数", "当前逾期期数",
    "年营收", "净利润率", "资产负债率", "流动比率", "经营现金流比", "纳税金额",
    "从业人数", "经营年限", "行业景气度", "供应商数量", "客户集中度", "水电费月均",
    "注册资本", "实控人年龄", "实控人学历",
    "区域GDP增速", "行业违约率", "基准利率"
]

DIRECTION = np.array([
    1, 1, 1, 1, -1, 1, 1, 1,
    -1, -1, 1, -1, -1, -1,
    -1, -1, -1, -1, 1, -1,
    -1, 1, -1,
    -1, 1, 1
])


def generate_pd_data(n=5000, seed=42):
    np.random.seed(seed)
    n_features = len(FEATURE_NAMES_DEMO)
    X = np.random.randn(n, n_features)
    latent = X @ DIRECTION * 0.3 + np.random.randn(n) * 0.5
    threshold = np.percentile(latent, 70)
    y = (latent > threshold).astype(int)
    for j in range(n_features):
        X[y == 1, j] += DIRECTION[j] * 0.4
    print("[DATA] PD模拟数据: {}样本, 违约率={:.1%}".format(n, y.mean()))
    return X, y, FEATURE_NAMES_DEMO


def generate_lgd_data(n=500, seed=42):
    np.random.seed(seed + 100)
    n_features = len(FEATURE_NAMES_DEMO)
    X = np.random.randn(n, n_features)
    lgd = np.random.beta(2, 5, size=n)
    lgd_direction = DIRECTION.copy().astype(float)
    lgd_direction[4] = -0.5
    lgd_direction[9] = -0.3
    lgd_direction[10] = 0.4
    lgd_direction[15] = -1
    noise = np.random.randn(n) * 0.1
    lgd_adjusted = lgd + (X @ lgd_direction) * 0.02 + noise
    lgd_adjusted = np.clip(lgd_adjusted, 0.01, 0.99)
    print("[DATA] LGD模拟数据: {}样本, 均值={:.3f}".format(n, lgd_adjusted.mean()))
    return X, lgd_adjusted, FEATURE_NAMES_DEMO


# ============================================================
# Real模式：Kaggle Credit Risk Dataset 50k
# ============================================================

REAL_NUMERIC_COLS = [
    'credit_score', 'ead', 'coupon_rate', 'leverage',
    'interest_coverage', 'debt_to_equity', 'pd_annual',
    'lgd_prior', 'maturity_months', 'initial_rating_num'
]


def _build_features(df):
    """从DataFrame构建特征矩阵"""
    sector_dummies = pd.get_dummies(df['sector'], prefix='sector', drop_first=True).astype(float)
    loan_dummies = pd.get_dummies(df['loan_type'], prefix='loan_type', drop_first=True).astype(float)
    coll_dummies = pd.get_dummies(df['collateral'], prefix='coll', drop_first=True).astype(float)
    X_df = pd.concat([df[REAL_NUMERIC_COLS], sector_dummies, loan_dummies, coll_dummies], axis=1)
    return X_df


def load_real_pd_data(data_path):
    """加载真实信贷数据，返回PD建模所需格式"""
    df = pd.read_csv(data_path)
    X_df = _build_features(df)
    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float64)
    y = df['defaulted'].values.astype(int)
    sector = df['sector'].values

    print("[DATA] PD真实数据: {}样本, 违约率={:.1%} ({}违约)".format(
        len(y), y.mean(), y.sum()))
    print("[DATA] 特征维度: {} ({}连续 + {}one-hot)".format(
        len(feature_names), len(REAL_NUMERIC_COLS), len(feature_names) - len(REAL_NUMERIC_COLS)))
    return X, y, feature_names, sector


def load_real_lgd_data(data_path):
    """加载真实信贷数据中的违约子集，用于LGD建模"""
    df = pd.read_csv(data_path)
    default_mask = df['defaulted'] == 1
    lgd_df = df[default_mask].copy()

    X_df = _build_features(lgd_df)
    feature_names = list(X_df.columns)

    # LGD目标：优先用recovery_rate反推，否则用lgd_prior
    lgd_y = []
    valid_idx = []
    for i, (idx, row) in enumerate(lgd_df.iterrows()):
        if row['recovery_rate'] is not None and not np.isnan(row['recovery_rate']):
            lgd_val = 1.0 - row['recovery_rate']
        else:
            lgd_val = row['lgd_prior']
        if lgd_val > 0.001:
            lgd_y.append(lgd_val)
            valid_idx.append(i)

    X = X_df.iloc[valid_idx].values.astype(np.float64)
    y_arr = np.array(lgd_y, dtype=np.float64)
    sector = lgd_df['sector'].values[valid_idx]

    print("[DATA] LGD真实数据: {}违约样本 (排除完全回收后), LGD均值={:.3f}".format(
        len(y_arr), y_arr.mean()))
    print("[DATA] LGD范围: [{:.3f}, {:.3f}]".format(y_arr.min(), y_arr.max()))
    return X, y_arr, feature_names, sector


# ============================================================
# 统一入口
# ============================================================

def load_data(mode='demo', data_path=None):
    """
    统一数据加载入口

    Parameters
    ----------
    mode : str  'demo' 或 'real'
    data_path : str  real模式时的数据文件路径

    Returns
    -------
    pd_data : dict  {'X', 'y', 'feature_names', 'sector'}
    lgd_data : dict  {'X', 'y', 'feature_names', 'sector'}
    """
    if mode == 'real':
        if data_path is None:
            data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     'credit_risk_processed.csv')
        if not os.path.exists(data_path):
            print("[WARNING] 数据文件不存在: {}".format(data_path))
            print("[FALLBACK] 切换到demo模式")
            mode = 'demo'

    if mode == 'demo':
        X_pd, y_pd, feat_pd = generate_pd_data()
        X_lgd, y_lgd, feat_lgd = generate_lgd_data()
        return (
            {'X': X_pd, 'y': y_pd, 'feature_names': feat_pd, 'sector': None},
            {'X': X_lgd, 'y': y_lgd, 'feature_names': feat_lgd, 'sector': None}
        )
    else:
        X_pd, y_pd, feat_pd, sec_pd = load_real_pd_data(data_path)
        X_lgd, y_lgd, feat_lgd, sec_lgd = load_real_lgd_data(data_path)
        return (
            {'X': X_pd, 'y': y_pd, 'feature_names': feat_pd, 'sector': sec_pd},
            {'X': X_lgd, 'y': y_lgd, 'feature_names': feat_lgd, 'sector': sec_lgd}
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='demo', choices=['demo', 'real'])
    parser.add_argument('--data_path', default=None)
    args = parser.parse_args()
    pd_data, lgd_data = load_data(mode=args.mode, data_path=args.data_path)
    print("\n=== PD数据 ===")
    print("X shape:", pd_data['X'].shape, "y分布:", np.bincount(pd_data['y']))
    print("\n=== LGD数据 ===")
    print("X shape:", lgd_data['X'].shape, "y范围: [{:.3f}, {:.3f}]".format(
        lgd_data['y'].min(), lgd_data['y'].max()))


# ============================================================
# Demo模式：生成完整DataFrame（用于scripts的demo模式）
# ============================================================

def generate_demo_data(n_samples=5000):
    """
    生成模拟的Credit Risk数据集DataFrame，格式与真实数据一致。
    用于demo模式验证代码流程。
    """
    np.random.seed(42)
    
    sectors = ['Technology', 'Healthcare', 'Manufacturing', 'Retail', 'Finance',
               'Energy', 'RealEstate', 'Transportation', 'Agriculture', 'Services']
    loan_types = ['term_loan', 'mortgage', 'revolving', 'bond', 'lease']
    collaterals = ['secured', 'unsecured', 'partially_secured']
    
    n = n_samples
    df = pd.DataFrame({
        'credit_score': np.random.normal(650, 80, n).clip(300, 850),
        'ead': np.random.lognormal(10, 1.5, n).clip(1000, 1e7),
        'coupon_rate': np.random.normal(0.06, 0.02, n).clip(0.01, 0.20),
        'leverage': np.random.lognormal(0.5, 0.8, n).clip(0.01, 30),
        'interest_coverage': np.random.lognormal(1, 1, n).clip(0.01, 50),
        'debt_to_equity': np.random.lognormal(0.8, 0.7, n).clip(0.01, 20),
        'pd_annual': np.random.beta(2, 15, n),
        'maturity_months': np.random.randint(6, 120, n),
        'initial_rating_num': np.random.randint(1, 22, n),
        'sector': np.random.choice(sectors, n),
        'loan_type': np.random.choice(loan_types, n),
        'collateral': np.random.choice(collaterals, n),
    })
    
    # 生成违约标签（与特征相关）
    latent = (
        (800 - df['credit_score']) / 500 * 0.4 +
        np.log1p(df['leverage']) * 0.15 +
        (1 - df['interest_coverage'] / 10) * 0.1 +
        df['pd_annual'] * 0.3 +
        np.random.randn(n) * 0.3
    )
    threshold = np.percentile(latent, 80)
    df['defaulted'] = (latent > threshold).astype(int)
    
    # 生成recovery_rate（仅违约样本有）
    df['recovery_rate'] = np.nan
    default_mask = df['defaulted'] == 1
    n_default = default_mask.sum()
    df.loc[default_mask, 'recovery_rate'] = np.random.beta(3, 2, n_default)
    
    # 生成lgd_prior
    df['lgd_prior'] = np.random.beta(2, 5, n) * 0.5 + 0.1
    
    print(f"[DATA] Demo Credit Risk data: {n} samples, default rate={df['defaulted'].mean():.1%}")
    return df


def generate_demo_gmmc_data(n_samples=10000):
    """
    生成模拟的GMMC数据集DataFrame，格式与cs-training.csv一致。
    用于demo模式验证代码流程。
    """
    np.random.seed(42)
    n = n_samples
    
    df = pd.DataFrame({
        'SeriousDlqin2yrs': 0,  # placeholder
        'RevolvingUtilizationOfUnsecuredLines': np.random.lognormal(0.3, 0.8, n).clip(0, 5),
        'age': np.random.normal(45, 15, n).clip(18, 90).astype(int),
        'NumberOfTime30-59DaysPastDueNotWorse': np.random.poisson(0.5, n).clip(0, 10),
        'DebtRatio': np.random.lognormal(0, 1, n).clip(0, 100),
        'MonthlyIncome': np.random.lognormal(7.5, 1, n).clip(0, 100000),
        'NumberOfOpenCreditLinesAndLoans': np.random.poisson(10, n).clip(0, 50),
        'NumberOfTimes90DaysLate': np.random.poisson(0.3, n).clip(0, 15),
        'NumberRealEstateLoansOrLines': np.random.poisson(2, n).clip(0, 20),
        'NumberOfTime60-89DaysPastDueNotWorse': np.random.poisson(0.2, n).clip(0, 10),
        'NumberOfDependents': np.random.poisson(1, n).clip(0, 10),
    })
    
    # 生成与特征相关的违约标签
    latent = (
        df['RevolvingUtilizationOfUnsecuredLines'] * 0.3 +
        df['NumberOfTimes90DaysLate'] * 0.25 +
        df['NumberOfTime30-59DaysPastDueNotWorse'] * 0.15 +
        (50 - df['age']) * 0.005 +
        np.random.randn(n) * 0.5
    )
    threshold = np.percentile(latent, 93.3)  # ~6.7% default rate
    df['SeriousDlqin2yrs'] = (latent > threshold).astype(int)
    
    # 添加一个ID列（与真实数据一致，第一列是ID）
    df.insert(0, 'Unnamed: 0', range(1, n + 1))
    
    print(f"[DATA] Demo GMMC data: {n} samples, default rate={df['SeriousDlqin2yrs'].mean():.1%}")
    return df
