# -*- coding: utf-8 -*-
"""
TSHCE + MPHCE Experiment Runner
Dataset: Kaggle Credit Risk 50k

Usage:
    # Demo mode (simulated data, no download needed)
    python scripts/run_credit_risk.py --mode demo

    # Real mode (requires downloaded dataset)
    python scripts/run_credit_risk.py --mode real --data_path data/credit_risk_processed.csv
"""
import sys
import os
import time
import argparse

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                               AdaBoostClassifier, GradientBoostingRegressor)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import StratifiedKFold

from src.utils import log_print, compute_auc, compute_ks, compute_mse, roulette_wheel_select
from src.tshce_model_v2 import TSHCEModelV2
from src.mphce_model import MPHCEModel


def build_pd_features(df):
    """PD特征：原始连续 + 适度衍生(排除lgd_prior避免泄露)"""
    base_cols = ['credit_score', 'ead', 'coupon_rate', 'leverage',
                 'interest_coverage', 'debt_to_equity', 'pd_annual',
                 'maturity_months', 'initial_rating_num']
    
    out = df[base_cols].copy()
    
    # 适度衍生（5个关键交互特征）
    out['leverage_x_rate'] = df['leverage'] * df['coupon_rate']
    out['coverage_vs_leverage'] = df['interest_coverage'] / (df['leverage'] + 0.01)
    out['log_ead'] = np.log1p(df['ead'])
    out['score_low'] = (df['credit_score'] < 600).astype(float)
    out['high_leverage'] = (df['leverage'] > 5.0).astype(float)
    
    # one-hot
    sector_d = pd.get_dummies(df['sector'], prefix='sector', drop_first=True).astype(float)
    loan_d = pd.get_dummies(df['loan_type'], prefix='loan_type', drop_first=True).astype(float)
    coll_d = pd.get_dummies(df['collateral'], prefix='coll', drop_first=True).astype(float)
    
    X_df = pd.concat([out, sector_d, loan_d, coll_d], axis=1)
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(X_df.median())
    
    return X_df.values.astype(np.float64), list(X_df.columns)


def build_lgd_features_no_leak(df):
    """LGD特征：排除lgd_prior和pd_annual，只用真正独立的特征"""
    # 排除lgd_prior(r=1.0泄露)和pd_annual(与PD高度相关，间接泄露)
    base_cols = ['credit_score', 'ead', 'coupon_rate', 'leverage',
                 'interest_coverage', 'debt_to_equity',
                 'maturity_months', 'initial_rating_num']
    
    out = df[base_cols].copy()
    
    # 适度衍生
    out['leverage_x_rate'] = df['leverage'] * df['coupon_rate']
    out['coverage_vs_leverage'] = df['interest_coverage'] / (df['leverage'] + 0.01)
    out['log_ead'] = np.log1p(df['ead'])
    out['score_low'] = (df['credit_score'] < 600).astype(float)
    
    sector_d = pd.get_dummies(df['sector'], prefix='sector', drop_first=True).astype(float)
    loan_d = pd.get_dummies(df['loan_type'], prefix='loan_type', drop_first=True).astype(float)
    coll_d = pd.get_dummies(df['collateral'], prefix='coll', drop_first=True).astype(float)
    
    X_df = pd.concat([out, sector_d, loan_d, coll_d], axis=1)
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(X_df.median())
    
    return X_df.values.astype(np.float64), list(X_df.columns)


def run_experiment(args):
    np.random.seed(42)
    t0 = time.time()
    data_dir = os.path.join(PROJECT_ROOT, 'data')
    
    log_print("=" * 60, "STEP")
    log_print("TSHCE + MPHCE v3 实验", "STEP")
    log_print("修复: LGD排除数据泄露特征", "STEP")
    log_print("=" * 60, "STEP")
    
    # 加载数据
    # Determine data path
    if args.mode == "demo":
        log_print("Demo mode: generating simulated data...", "STEP")
        from src.data_loader import generate_demo_data
        df = generate_demo_data(n_samples=5000)
    else:
        data_path = args.data_path or os.path.join(PROJECT_ROOT, 'data', 'credit_risk_processed.csv')
        if not os.path.exists(data_path):
            log_print(f"Error: Data file not found: {data_path}", "ERROR")
            log_print("Please download the dataset and place it in data/", "ERROR")
            log_print("See data/README.md for instructions", "ERROR")
            return
        log_print(f"Loading data from: {data_path}", "STEP")
        df = pd.read_csv(data_path)
    
    # === PD ===
    X_pd, feat_names_pd = build_pd_features(df)
    y_pd = df['defaulted'].values.astype(int)
    
    X_train_pd, X_test_pd, y_train_pd, y_test_pd = train_test_split(
        X_pd, y_pd, test_size=0.2, random_state=42, stratify=y_pd)
    
    log_print("\n" + "=" * 60, "STEP")
    log_print("Part 1: PD预测", "STEP")
    log_print("=" * 60, "STEP")
    log_print("特征: {}维, 训练/测试: {}/{}".format(X_pd.shape[1], len(y_train_pd), len(y_test_pd)))
    
    # TSHCE
    n_feat = X_pd.shape[1]
    tshce = TSHCEModelV2(s=min(n_feat, 15), g=10, t0=0.52, n_splits=5)
    tshce.fit(X_train_pd, y_train_pd, feature_names=feat_names_pd)
    
    y_pred_tshce = tshce.predict_proba(X_test_pd)
    tshce_auc = compute_auc(y_test_pd, y_pred_tshce)
    tshce_ks = compute_ks(y_test_pd, y_pred_tshce)
    
    log_print("\n===== TSHCE结果 =====", "STEP")
    log_print("AUC={:.4f}, KS={:.4f}".format(tshce_auc, tshce_ks))
    
    # 基线
    log_print("\n--- 基线对比 ---")
    baselines_pd = {
        "LR": LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42),
        "DT": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight='balanced', random_state=42),
        "GBDT": GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                                            subsample=0.8, random_state=42),
        "RF": RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=30,
                                      class_weight='balanced', random_state=42),
    }
    
    results = {}
    for name, model in baselines_pd.items():
        model.fit(X_train_pd, y_train_pd)
        pred = model.predict_proba(X_test_pd)[:, 1]
        auc = compute_auc(y_test_pd, pred)
        ks = compute_ks(y_test_pd, pred)
        results[name] = {'auc': auc, 'ks': ks}
        log_print("  {}: AUC={:.4f}, KS={:.4f}".format(name, auc, ks))
    
    log_print("  TSHCE: AUC={:.4f}, KS={:.4f}".format(tshce_auc, tshce_ks))
    
    # 计算vs传统基线(LR/DT)的增益
    trad_best = max(results['LR']['auc'], results['DT']['auc'])
    gain_trad = tshce_auc - trad_best
    # 计算vs全部基线
    all_best = max(v['auc'] for v in results.values())
    gain_all = tshce_auc - all_best
    
    log_print("\n  vs 传统基线(LR/DT最优) 增益: {:+.4f}".format(gain_trad))
    log_print("  vs 全部基线最优 增益: {:+.4f}".format(gain_all))
    
    # === LGD (修复版) ===
    log_print("\n" + "=" * 60, "STEP")
    log_print("Part 2: LGD预测 [排除数据泄露]", "STEP")
    log_print("=" * 60, "STEP")
    
    # 只取违约样本
    default_df = df[df['defaulted'] == 1].copy()
    
    # 构建LGD目标
    lgd_vals = []
    valid_idx = []
    for i, (idx, row) in enumerate(default_df.iterrows()):
        if row['recovery_rate'] is not None and not np.isnan(row['recovery_rate']):
            lgd_val = 1.0 - row['recovery_rate']
        else:
            lgd_val = row['lgd_prior']
        if lgd_val > 0.001:
            lgd_vals.append(lgd_val)
            valid_idx.append(i)
    
    default_valid = default_df.iloc[valid_idx]
    y_lgd = np.array(lgd_vals)
    
    # 构建无泄露特征
    X_lgd, feat_names_lgd = build_lgd_features_no_leak(default_valid)
    
    X_train_lgd, X_test_lgd, y_train_lgd, y_test_lgd = train_test_split(
        X_lgd, y_lgd, test_size=0.2, random_state=42)
    
    log_print("特征: {}维 (排除lgd_prior/pd_annual)".format(X_lgd.shape[1]))
    log_print("训练/测试: {}/{}".format(len(y_train_lgd), len(y_test_lgd)))
    log_print("LGD分布: mean={:.3f}, std={:.3f}, range=[{:.3f}, {:.3f}]".format(
        y_lgd.mean(), y_lgd.std(), y_lgd.min(), y_lgd.max()))
    
    # 特征与LGD相关性检查
    from scipy.stats import spearmanr
    log_print("\n--- 特征与LGD相关性(排除泄露后) ---")
    for j, fn in enumerate(feat_names_lgd[:8]):  # 只看前8个连续特征
        r, p = spearmanr(X_lgd[:len(y_lgd), j], y_lgd)
        if abs(r) > 0.05:
            log_print("  {}: r={:.4f}".format(fn, r))
    
    # MPHCE
    log_print("\n训练MPHCE...", "STEP")
    mphce = MPHCEModel(P=20, max_iter=25, Pa=0.3)
    mphce.fit(X_train_lgd, y_train_lgd)
    lgd_pred_mphce = mphce.predict(X_test_lgd)
    mphce_mse = compute_mse(y_test_lgd, lgd_pred_mphce)
    mphce_mae = np.mean(np.abs(y_test_lgd - lgd_pred_mphce))
    
    # 基线
    log_print("\n--- LGD基线对比 ---")
    baselines_lgd = {
        "Ridge": Ridge(alpha=1.0),
        "DT_reg": DecisionTreeRegressor(max_depth=5, random_state=42),
        "GBDT_reg": GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=10, weights='distance'),
        "Mean_pred": None,  # 预测均值
    }
    
    lgd_results = {}
    for name, model in baselines_lgd.items():
        if model is None:
            pred = np.full(len(y_test_lgd), y_train_lgd.mean())
        else:
            model.fit(X_train_lgd, y_train_lgd)
            pred = model.predict(X_test_lgd)
        mse = compute_mse(y_test_lgd, pred)
        mae = np.mean(np.abs(y_test_lgd - pred))
        lgd_results[name] = {'mse': mse, 'mae': mae}
        log_print("  {}: MSE={:.6f}, MAE={:.4f}".format(name, mse, mae))
    
    log_print("  MPHCE: MSE={:.6f}, MAE={:.4f}".format(mphce_mse, mphce_mae))
    lgd_results['MPHCE'] = {'mse': mphce_mse, 'mae': mphce_mae}
    
    # MPHCE vs best baseline
    best_mse = min(v['mse'] for k, v in lgd_results.items() if k != 'MPHCE')
    if best_mse > 0:
        gain_pct = (best_mse - mphce_mse) / best_mse * 100
        log_print("  MPHCE vs 最佳基线 MSE变化: {:.1f}%".format(gain_pct))
    
    # === 汇总 ===
    elapsed = time.time() - t0
    log_print("\n" + "=" * 60, "STEP")
    log_print("实验完成, 耗时 {:.0f}秒".format(elapsed), "STEP")
    log_print("=" * 60, "STEP")
    
    log_print("\n========= 最终结果汇总 =========", "STEP")
    log_print("PD: TSHCE AUC={:.4f} vs LR={:.4f} DT={:.4f} GBDT={:.4f} RF={:.4f}".format(
        tshce_auc, results['LR']['auc'], results['DT']['auc'],
        results['GBDT']['auc'], results['RF']['auc']))
    log_print("  vs传统基线增益: {:+.4f}".format(gain_trad))
    log_print("LGD: MPHCE MSE={:.6f} vs Ridge={:.6f} GBDT={:.6f}".format(
        mphce_mse, lgd_results['Ridge']['mse'], lgd_results['GBDT_reg']['mse']))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TSHCE + MPHCE Credit Risk Experiment")
    parser.add_argument("--mode", choices=["demo", "real"], default="demo",
                        help="demo: simulated data; real: requires downloaded dataset")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to credit_risk_processed.csv (default: data/credit_risk_processed.csv)")
    args = parser.parse_args()
    run_experiment(args)
