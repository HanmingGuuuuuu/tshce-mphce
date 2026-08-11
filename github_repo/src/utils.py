# -*- coding: utf-8 -*-
"""公共工具函数模块"""
import numpy as np
import time, sys

def log_print(msg, level="INFO"):
    """统一日志输出"""
    ts = time.strftime("%H:%M:%S", time.localtime())
    prefix = {"INFO":"[INFO]","WARN":"[WARN]","ERROR":"[ERROR]","STEP":"[STEP]"}.get(level,"[INFO]")
    print("{} {} {}".format(ts, prefix, msg))
    sys.stdout.flush()

def roulette_wheel_select(probabilities, n_select, exclude=None):
    """
    轮盘赌选择（不放回采样）
    probabilities: 每个个体的重要性得分
    n_select: 需要选择的数量
    exclude: 已选索引列表（不再选）
    """
    probs = np.array(probabilities, dtype=np.float64)
    if exclude:
        for idx in exclude:
            probs[idx] = 0.0
    total = probs.sum()
    if total <= 0:
        probs = np.ones(len(probs)) / len(probs)
        if exclude:
            for idx in exclude:
                probs[idx] = 0.0
            total = probs.sum()
            if total > 0:
                probs = probs / total
    else:
        probs = probs / total

    cum_probs = np.cumsum(probs)
    cum_probs[-1] = 1.0
    selected = []
    for _ in range(min(n_select, int(probs.sum() > 0) * len(probs))):
        r = np.random.random()
        idx = int(np.searchsorted(cum_probs, r))
        if idx >= len(probs):
            idx = len(probs) - 1
        if probs[idx] <= 0:
            continue
        selected.append(idx)
        probs[idx] = 0.0
        total = probs.sum()
        if total > 0:
            probs = probs / total
            cum_probs = np.cumsum(probs)
            cum_probs[-1] = 1.0
    return selected

def normalize_minmax(X, params=None):
    """MinMax归一化"""
    if params is None:
        col_min = X.min(axis=0)
        col_max = X.max(axis=0)
        denom = col_max - col_min
        denom[denom == 0] = 1.0
        X_norm = (X - col_min) / denom
        params = {"min": col_min, "denom": denom}
    else:
        X_norm = (X - params["min"]) / params["denom"]
    return X_norm, params

def weighted_manhattan_distance(X, Y, weights):
    """加权Manhattan距离: dist(X_a, X_b) = Σ w_j * |X_aj - X_bj|"""
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    weights = np.array(weights).reshape(-1)
    # X: (n, d), Y: (m, d) -> (n, m)
    distances = np.zeros((X.shape[0], Y.shape[0]))
    for j in range(Y.shape[0]):
        distances[:, j] = np.sum(weights * np.abs(X - Y[j:j+1]), axis=1)
    return distances

def compute_auc(labels, scores):
    """AUC - 梯形法"""
    order = np.argsort(-scores)
    labels_sorted = labels[order]
    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp, fp = 0, 0
    tpr_list, fpr_list = [0.0], [0.0]
    for i in range(len(labels_sorted)):
        if labels_sorted[i] == 1: tp += 1
        else: fp += 1
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)
    auc = 0.0
    for i in range(1, len(fpr_list)):
        auc += (fpr_list[i] - fpr_list[i-1]) * (tpr_list[i] + tpr_list[i-1]) / 2.0
    return auc

def compute_ks(labels, scores):
    """KS统计量"""
    order = np.argsort(-scores)
    labels_sorted = labels[order]
    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)
    if n_pos == 0 or n_neg == 0: return 0.0
    tp, fp, max_ks = 0, 0, 0.0
    for i in range(len(labels_sorted)):
        if labels_sorted[i] == 1: tp += 1
        else: fp += 1
        ks = abs(tp/n_pos - fp/n_neg)
        if ks > max_ks: max_ks = ks
    return max_ks

def compute_mse(y_true, y_pred):
    """均方误差"""
    return np.mean((np.array(y_true) - np.array(y_pred)) ** 2)
