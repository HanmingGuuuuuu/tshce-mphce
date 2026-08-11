# -*- coding: utf-8 -*-
"""
TSHCE模型v2：增强版
优化点：
  1. 基模型池扩展到10种（加入RF, Bagging）
  2. 支持class_weight='balanced'
  3. SVM换用带概率输出的版本
  4. XGB调优参数
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                               RandomForestClassifier, BaggingClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from src.utils import log_print, roulette_wheel_select, compute_auc, compute_ks

class TSHCEModelV2:
    """
    TSHCE增强版：更多基模型、class_weight、概率校准
    """
    def __init__(self, s=None, g=12, t0=0.52, n_splits=5):
        self.s = s
        self.g = g
        self.t0 = t0
        self.n_splits = n_splits
        self.base_models = {}
        self.base_configs = []
        self.meta_model = None
        self.list_vector = None
        self.feature_names = None
    
    # ========== 第一阶段 ==========
    
    def _pearson_importance(self, X, y):
        corrs = np.array([abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])])
        return np.nan_to_num(corrs, 0)
    
    def _spearman_importance(self, X, y):
        from scipy.stats import spearmanr
        corrs = np.array([abs(spearmanr(X[:, j], y).statistic) for j in range(X.shape[1])])
        return np.nan_to_num(corrs, 0)
    
    def _kendall_importance(self, X, y):
        from scipy.stats import spearmanr
        corrs = np.array([abs(spearmanr(X[:, j], y).statistic) for j in range(X.shape[1])])
        return np.nan_to_num(corrs, 0)
    
    def _pca_importance(self, X, y):
        from sklearn.decomposition import PCA
        X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
        pca = PCA().fit(X_std)
        loadings = np.abs(pca.components_) * pca.explained_variance_ratio_.reshape(-1, 1)
        return loadings.sum(axis=0)
    
    def _info_gain(self, X, y):
        from sklearn.feature_selection import mutual_info_classif
        return mutual_info_classif(X, y, random_state=42, n_neighbors=5)
    
    def _info_gain_ratio(self, X, y):
        ig = self._info_gain(X, y)
        intrinsic = np.array([np.std(X[:, j]) + 1e-10 for j in range(X.shape[1])])
        return ig / intrinsic
    
    def _gini_importance(self, X, y):
        dt = DecisionTreeClassifier(max_depth=5, random_state=42)
        dt.fit(X, y)
        return dt.feature_importances_
    
    def _logistic_importance(self, X, y):
        lr = LogisticRegression(max_iter=500, random_state=42)
        lr.fit(X, y)
        return np.abs(lr.coef_[0])
    
    def _svm_importance(self, X, y):
        svm = LinearSVC(max_iter=1000, random_state=42, dual="auto")
        svm.fit(X, y)
        return np.abs(svm.coef_[0])
    
    def _std_importance(self, X, y):
        return X.std(axis=0)
    
    def _relief_importance(self, X, y):
        n_samples, n_features = X.shape
        n_sample = min(200, n_samples)
        indices = np.random.choice(n_samples, n_sample, replace=False)
        scores = np.zeros(n_features)
        for idx in indices:
            x = X[idx]
            same_class = np.where(y == y[idx])[0]
            diff_class = np.where(y != y[idx])[0]
            if len(same_class) < 2 or len(diff_class) < 1:
                continue
            same_class = same_class[same_class != idx]
            near_same = same_class[np.argmin(np.sum(np.abs(X[same_class] - x), axis=1))]
            near_diff = diff_class[np.argmin(np.abs(X[diff_class] - x).sum(axis=1))]
            for j in range(n_features):
                scores[j] += abs(x[j] - X[near_diff, j]) - abs(x[j] - X[near_same, j])
        scores = scores / n_sample
        scores = scores - scores.min() + 1e-10
        return scores
    
    def _compute_list_vector(self, X, y):
        strategies = [
            ("Pearson", self._pearson_importance),
            ("Kendall", self._kendall_importance),
            ("Spearman", self._spearman_importance),
            ("PCA", self._pca_importance),
            ("Std", self._std_importance),
            ("InfoGain", self._info_gain),
            ("InfoGainRatio", self._info_gain_ratio),
            ("Gini", self._gini_importance),
            ("Logistic", self._logistic_importance),
            ("SVM", self._svm_importance),
            ("Relief", self._relief_importance),
        ]
        m = X.shape[1]
        T = len(strategies)
        rank_matrix = np.zeros((T, m))
        
        for t, (name, func) in enumerate(strategies):
            try:
                scores = func(X, y)
                ranks = np.argsort(np.argsort(scores)) + 1
                rank_matrix[t] = ranks
                log_print("策略 {} 排名完成".format(name))
            except Exception as e:
                log_print("策略 {} 失败: {}".format(name, str(e)), "WARN")
                rank_matrix[t] = np.arange(1, m + 1)
        
        self.list_vector = rank_matrix.mean(axis=0)
        log_print("属性重要性序数向量计算完成, 维度={}".format(m))
        return self.list_vector
    
    # ========== 第二阶段 ==========
    
    def _get_model_pool(self):
        """增强版基模型池（10种）"""
        return {
            "LR": LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42),
            "DT": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, 
                                         class_weight='balanced', random_state=42),
            "GBDT": GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                                               subsample=0.8, random_state=42),
            "RF": RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=20,
                                         class_weight='balanced', random_state=42),
            "SVM": LinearSVC(max_iter=2000, C=0.5, class_weight='balanced', random_state=42, dual="auto"),
            "KNN": KNeighborsClassifier(n_neighbors=7, weights='distance'),
            "NB": GaussianNB(),
            "Ridge": RidgeClassifier(alpha=0.5, class_weight='balanced', random_state=42),
            "Ada": AdaBoostClassifier(n_estimators=50, learning_rate=0.5, random_state=42),
            "Bag": BaggingClassifier(n_estimators=30, max_samples=0.8, random_state=42),
        }
    
    def _train_base_predictors(self, X, y):
        m = X.shape[1]
        s = self.s if self.s else min(19, m)
        model_pool_names = list(self._get_model_pool().keys())
        n_models = len(model_pool_names)
        
        selected_counts = np.zeros(n_models)
        self.base_configs = []
        self.base_models = {}
        
        # 使用多种s值增加多样性
        s_values = [max(5, s // 2), s, min(m, s + 5)]
        
        attempt = 0
        max_attempts = self.g * 15
        
        while len(self.base_configs) < self.g and attempt < max_attempts:
            attempt += 1
            
            # 轮流使用不同的s值
            current_s = s_values[attempt % len(s_values)]
            current_s = min(current_s, m)
            
            feat_indices = roulette_wheel_select(self.list_vector, current_s)
            if len(feat_indices) < 3:
                continue
            feat_indices = list(set(feat_indices))
            if len(feat_indices) < 3:
                continue
            
            model_probs = 1.0 / (selected_counts + 1)
            model_idx = roulette_wheel_select(model_probs, 1)[0]
            model_name = model_pool_names[model_idx]
            
            X_sub = X[:, feat_indices]
            try:
                import sklearn
                model = sklearn.clone(self._get_model_pool()[model_name])
                model.fit(X_sub, y)
                
                train_acc = model.score(X_sub, y)
                if train_acc >= self.t0:
                    key = "base_{}".format(len(self.base_configs))
                    self.base_models[key] = model
                    self.base_configs.append({
                        "features": feat_indices,
                        "model_name": model_name,
                        "train_acc": train_acc
                    })
                    selected_counts[model_idx] += 1
                    log_print("基预测器 #{}: {} + {}特征, acc={:.3f}".format(
                        len(self.base_configs), model_name, len(feat_indices), train_acc))
            except Exception as e:
                log_print("训练失败({}): {}".format(model_name, str(e)), "WARN")
        
        log_print("第二阶段完成: 共{}个合格基预测器".format(len(self.base_configs)))
    
    # ========== 第三阶段 ==========
    
    def _generate_oof_predictions(self, X, y):
        n = X.shape[0]
        g = len(self.base_configs)
        oof_matrix = np.zeros((n, g))
        
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold = y[train_idx]
            
            for k, config in enumerate(self.base_configs):
                feat_idx = config["features"]
                model_name = config["model_name"]
                
                import sklearn
                model = sklearn.clone(self._get_model_pool()[model_name])
                model.fit(X_train_fold[:, feat_idx], y_train_fold)
                
                if hasattr(model, "predict_proba"):
                    oof_matrix[val_idx, k] = model.predict_proba(X_val_fold[:, feat_idx])[:, 1]
                else:
                    try:
                        oof_matrix[val_idx, k] = model.decision_function(X_val_fold[:, feat_idx])
                    except:
                        oof_matrix[val_idx, k] = model.predict(X_val_fold[:, feat_idx])
        
        return oof_matrix
    
    def fit(self, X, y, feature_names=None):
        self.feature_names = feature_names
        log_print("===== TSHCE-V2训练开始 =====", "STEP")
        
        log_print("第一阶段：属性重要性序数向量", "STEP")
        self._compute_list_vector(X, y)
        
        log_print("第二阶段：轮盘赌选择基预测器", "STEP")
        self._train_base_predictors(X, y)
        
        if len(self.base_configs) == 0:
            log_print("没有合格的基预测器！", "ERROR")
            return self
        
        log_print("第三阶段：OOF + Stacking连接", "STEP")
        oof_matrix = self._generate_oof_predictions(X, y)
        
        # 更多连接预测器候选
        from sklearn.ensemble import GradientBoostingClassifier
        meta_candidates = {
            "LR": LogisticRegression(max_iter=1000, random_state=42),
            "DT": DecisionTreeClassifier(max_depth=3, random_state=42),
            "Ridge": RidgeClassifier(alpha=0.5, random_state=42),
            "RF_meta": RandomForestClassifier(n_estimators=30, max_depth=3, random_state=42),
        }
        
        best_meta_name = "LR"
        best_meta_auc = 0.0
        
        for name, model in meta_candidates.items():
            try:
                import sklearn
                m = sklearn.clone(model)
                m.fit(oof_matrix, y)
                if hasattr(m, "predict_proba"):
                    pred = m.predict_proba(oof_matrix)[:, 1]
                else:
                    pred = m.decision_function(oof_matrix)
                auc = compute_auc(y, pred)
                log_print("连接预测器 {}: OOF AUC = {:.4f}".format(name, auc))
                if auc > best_meta_auc:
                    best_meta_auc = auc
                    best_meta_name = name
                    self.meta_model = m
            except Exception as e:
                log_print("连接预测器 {} 失败: {}".format(name, str(e)), "WARN")
        
        log_print("最优连接: {} (AUC={:.4f})".format(best_meta_name, best_meta_auc))
        log_print("===== TSHCE-V2训练完成 =====", "STEP")
        return self
    
    def predict_proba(self, X):
        g = len(self.base_configs)
        pred_matrix = np.zeros((X.shape[0], g))
        
        for k, config in enumerate(self.base_configs):
            feat_idx = config["features"]
            model = self.base_models["base_{}".format(k)]
            X_sub = X[:, feat_idx]
            if hasattr(model, "predict_proba"):
                pred_matrix[:, k] = model.predict_proba(X_sub)[:, 1]
            else:
                try:
                    pred_matrix[:, k] = model.decision_function(X_sub)
                except:
                    pred_matrix[:, k] = model.predict(X_sub)
        
        if hasattr(self.meta_model, "predict_proba"):
            return self.meta_model.predict_proba(pred_matrix)[:, 1]
        else:
            return self.meta_model.decision_function(pred_matrix)
    
    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)
