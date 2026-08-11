# -*- coding: utf-8 -*-
"""
MPHCE模型：多预测器混合信用评估模型（用于LGD预测）
核心：边界向量V+/V- + CS算法优化划分参数 + 三子集分层建模
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from src.utils import log_print, normalize_minmax, weighted_manhattan_distance, compute_mse

class MPHCEModel:
    """
    MPHCE多预测器混合信用评估模型
    
    参数：
        P: CS种群大小（鸟巢数量）
        max_iter: CS最大迭代次数
        Pa: 宿主鸟察觉概率
    """
    def __init__(self, P=10, max_iter=15, Pa=0.25):
        self.P = P
        self.max_iter = max_iter
        self.Pa = Pa
        self.V_plus = None     # 正边界向量
        self.V_minus = None    # 负边界向量
        self.weights = None    # 加权Manhattan距离权重
        self.k_pos_opt = None  # 最优k_pos
        self.k_neg_opt = None  # 最优k_neg
        self.model_pos = None  # 近V+集预测器
        self.model_neg = None  # 近V-集预测器
        self.model_mid = None  # 中类集预测器
        self.d_max_pos = None  # 近V+集最远距离
        self.d_max_neg = None  # 近V-集最远距离
        self.norm_params = None
    
    # ========== 边界向量构建 ==========
    
    def _build_boundary_vectors(self, X, lgd):
        """
        构建正/负边界向量V+和V-
        先用Logistic回归（二值化LGD）确定属性正/负相关性
        """
        n, m = X.shape
        # 二值化LGD：>中位数 = 1（高损失）
        lgd_binary = (lgd > np.median(lgd)).astype(int)
        
        # Logistic回归确定正/负相关属性
        lr = LogisticRegression(max_iter=500, random_state=42)
        lr.fit(X, lgd_binary)
        coefs = lr.coef_[0]
        
        # 正相关属性集A+（系数>0），负相关属性集A-（系数<0）
        pos_mask = coefs > 0
        
        # 权重 = 系数绝对值（标准化）
        self.weights = np.abs(coefs)
        self.weights = self.weights / (self.weights.sum() + 1e-10)
        
        # V+（正边界向量 = "最坏样本"）
        # 正相关属性取max，负相关属性取min
        self.V_plus = np.zeros(m)
        self.V_minus = np.zeros(m)
        for j in range(m):
            if pos_mask[j]:
                self.V_plus[j] = X[:, j].max()
                self.V_minus[j] = X[:, j].min()
            else:
                self.V_plus[j] = X[:, j].min()
                self.V_minus[j] = X[:, j].max()
        
        log_print("边界向量构建完成: V+={}, V-={}".format(
            self.V_plus[:3].round(3), self.V_minus[:3].round(3)))
    
    # ========== CS布谷鸟搜索算法 ==========
    
    def _levy_flight(self, beta=1.5):
        """Lévy飞行步长"""
        from scipy.special import gamma
        sigma_u = (gamma(1+beta) * np.sin(np.pi*beta/2) / 
                   (gamma((1+beta)/2) * beta * 2**((beta-1)/2))) ** (1/beta)
        u = np.random.normal(0, sigma_u)
        v = np.random.normal(0, 1)
        step = u / (np.abs(v) ** (1/beta))
        return step
    
    def _cs_optimize(self, X, lgd):
        """
        CS算法优化k_pos和k_neg
        个体维度=2, 目标=最小化三子集加权MSE
        """
        n = X.shape[0]
        beta = 1.5
        
        # 初始化种群：P个鸟巢，每个是[k_pos, k_neg]
        nest = np.random.rand(self.P, 2) * 0.4 + 0.05  # 范围[0.05, 0.45]
        # 确保 k_pos + k_neg < 1
        for i in range(self.P):
            if nest[i].sum() >= 0.9:
                nest[i] = nest[i] / nest[i].sum() * 0.8
        
        best_nest = nest[0].copy()
        best_fitness = float('inf')
        
        for iteration in range(self.max_iter):
            # 计算每个鸟巢的适应度
            fitness = np.zeros(self.P)
            for i in range(self.P):
                k_pos, k_neg = nest[i]
                if k_pos <= 0 or k_neg <= 0 or k_pos + k_neg >= 1:
                    fitness[i] = float('inf')
                    continue
                fitness[i] = self._evaluate_split(X, lgd, k_pos, k_neg)
            
            # 更新最优
            min_idx = np.argmin(fitness)
            if fitness[min_idx] < best_fitness:
                best_fitness = fitness[min_idx]
                best_nest = nest[min_idx].copy()
            
            # Lévy飞行全局搜索
            for i in range(self.P):
                step = self._levy_flight(beta)
                alpha = 0.01 + 0.1 * (1 - iteration / self.max_iter)  # 步长递减
                new_nest = nest[i] + alpha * step * (best_nest - nest[i])
                # 边界约束
                new_nest = np.clip(new_nest, 0.05, 0.45)
                if new_nest.sum() >= 0.9:
                    new_nest = new_nest / new_nest.sum() * 0.8
                # 贪婪选择
                new_fitness = self._evaluate_split(X, lgd, new_nest[0], new_nest[1])
                if new_fitness < fitness[i]:
                    nest[i] = new_nest
            
            # 宿主鸟发现机制（局部搜索）
            for i in range(self.P):
                if np.random.random() < self.Pa:
                    a, b = np.random.choice(self.P, 2, replace=False)
                    step = np.random.random() * (nest[a] - nest[b])
                    new_nest = nest[i] + step
                    new_nest = np.clip(new_nest, 0.05, 0.45)
                    if new_nest.sum() >= 0.9:
                        new_nest = new_nest / new_nest.sum() * 0.8
                    new_fitness = self._evaluate_split(X, lgd, new_nest[0], new_nest[1])
                    if new_fitness < fitness[i]:
                        nest[i] = new_nest
            
            if iteration % 3 == 0:
                log_print("CS迭代 {}/{}: 最优k_pos={:.3f}, k_neg={:.3f}, MSE={:.4f}".format(
                    iteration+1, self.max_iter, best_nest[0], best_nest[1], best_fitness))
        
        return best_nest[0], best_nest[1]
    
    def _evaluate_split(self, X, lgd, k_pos, k_neg):
        """评估一个(k_pos, k_neg)划分的加权MSE"""
        n = X.shape[0]
        # 计算距离
        dist_pos = weighted_manhattan_distance(X, self.V_plus.reshape(1, -1), self.weights).flatten()
        dist_neg = weighted_manhattan_distance(X, self.V_minus.reshape(1, -1), self.weights).flatten()
        
        # 划分
        idx_pos = np.argsort(dist_pos)[:int(k_pos * n)]
        idx_neg = np.argsort(dist_neg)[:int(k_neg * n)]
        # 去除重叠
        overlap = set(idx_pos) & set(idx_neg)
        if overlap:
            idx_pos = np.array([i for i in idx_pos if i not in overlap])
        
        all_idx = set(range(n))
        idx_mid = np.array(list(all_idx - set(idx_pos) - set(idx_neg)))
        
        if len(idx_pos) < 5 or len(idx_neg) < 5 or len(idx_mid) < 5:
            return float('inf')
        
        # 快速评估：用简单模型（Ridge）估算MSE
        from sklearn.linear_model import Ridge
        mse_pos = self._quick_cv_mse(X[idx_pos], lgd[idx_pos], Ridge(alpha=1.0))
        mse_neg = self._quick_cv_mse(X[idx_neg], lgd[idx_neg], Ridge(alpha=1.0))
        mse_mid = self._quick_cv_mse(X[idx_mid], lgd[idx_mid], Ridge(alpha=1.0))
        
        return k_pos * mse_pos + k_neg * mse_neg + (1 - k_pos - k_neg) * mse_mid
    
    def _quick_cv_mse(self, X, y, model, n_folds=3):
        """快速交叉验证MSE"""
        if len(y) < n_folds * 3:
            return float('inf')
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        mse_list = []
        for train_idx, val_idx in kf.split(X):
            import sklearn
            m = sklearn.clone(model)
            m.fit(X[train_idx], y[train_idx])
            pred = m.predict(X[val_idx])
            mse_list.append(compute_mse(y[val_idx], pred))
        return np.mean(mse_list)
    
    # ========== 训练与预测 ==========
    
    def fit(self, X, lgd):
        """训练MPHCE模型"""
        log_print("===== MPHCE训练开始 =====", "STEP")
        
        # 归一化
        X_norm, self.norm_params = normalize_minmax(X)
        
        # 构建边界向量
        log_print("构建边界向量V+/V-", "STEP")
        self._build_boundary_vectors(X_norm, lgd)
        
        # CS算法优化k_pos/k_neg
        log_print("CS算法搜索最优划分参数", "STEP")
        self.k_pos_opt, self.k_neg_opt = self._cs_optimize(X_norm, lgd)
        log_print("最优参数: k_pos={:.3f}, k_neg={:.3f}".format(self.k_pos_opt, self.k_neg_opt))
        
        # 划分三子集
        n = X_norm.shape[0]
        dist_pos = weighted_manhattan_distance(X_norm, self.V_plus.reshape(1, -1), self.weights).flatten()
        dist_neg = weighted_manhattan_distance(X_norm, self.V_minus.reshape(1, -1), self.weights).flatten()
        
        idx_pos = np.argsort(dist_pos)[:int(self.k_pos_opt * n)]
        idx_neg = np.argsort(dist_neg)[:int(self.k_neg_opt * n)]
        overlap = set(idx_pos) & set(idx_neg)
        if overlap:
            idx_pos = np.array([i for i in idx_pos if i not in overlap])
        
        idx_mid = np.array(list(set(range(n)) - set(idx_pos) - set(idx_neg)))
        
        log_print("三子集划分: 近V+={}样本, 近V-={}样本, 中类={}样本".format(
            len(idx_pos), len(idx_neg), len(idx_mid)))
        
        # 记录最大距离
        if len(idx_pos) > 0:
            self.d_max_pos = dist_pos[idx_pos].max()
        if len(idx_neg) > 0:
            self.d_max_neg = dist_neg[idx_neg].max()
        
        # 训练三个子模型
        log_print("训练三个子模型", "STEP")
        self.model_pos = Ridge(alpha=1.0)
        self.model_neg = Ridge(alpha=1.0)
        self.model_mid = Ridge(alpha=1.0)
        
        if len(idx_pos) >= 5:
            self.model_pos.fit(X_norm[idx_pos], lgd[idx_pos])
            log_print("近V+集模型训练完成")
        if len(idx_neg) >= 5:
            self.model_neg.fit(X_norm[idx_neg], lgd[idx_neg])
            log_print("近V-集模型训练完成")
        if len(idx_mid) >= 5:
            self.model_mid.fit(X_norm[idx_mid], lgd[idx_mid])
            log_print("中类集模型训练完成")
        
        log_print("===== MPHCE训练完成 =====", "STEP")
        return self
    
    def predict(self, X):
        """预测LGD"""
        X_norm, _ = normalize_minmax(X, self.norm_params)
        n = X_norm.shape[0]
        predictions = np.zeros(n)
        
        dist_pos = weighted_manhattan_distance(X_norm, self.V_plus.reshape(1, -1), self.weights).flatten()
        dist_neg = weighted_manhattan_distance(X_norm, self.V_minus.reshape(1, -1), self.weights).flatten()
        
        for i in range(n):
            if dist_pos[i] < dist_neg[i]:
                if dist_pos[i] <= self.d_max_pos:
                    predictions[i] = self.model_pos.predict(X_norm[i:i+1])[0]
                else:
                    predictions[i] = self.model_mid.predict(X_norm[i:i+1])[0]
            else:
                if dist_neg[i] <= self.d_max_neg:
                    predictions[i] = self.model_neg.predict(X_norm[i:i+1])[0]
                else:
                    predictions[i] = self.model_mid.predict(X_norm[i:i+1])[0]
        
        return np.clip(predictions, 0, 1)
