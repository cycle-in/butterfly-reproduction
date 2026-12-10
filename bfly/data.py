"""bfly.data -- 临床数据 + MCAR 缺失 + 经典插补基线 + 下游 AUC.

论文协议 (arXiv:2606.03517 III 节):
    * 数据: MIMIC-III (需实名认证) => 本复现改用公开 UCI 心衰临床记录
      (heart failure clinical records, 299 例 x 12 特征, 自带
      DEATH_EVENT 二分类标签 -- 与论文"生存预测"性质相同).
    * 合成缺失: MCAR 30% (论文 III.B).
    * 评测: 插补后特征 -> 下游逻辑回归 -> 测试集 AUC (论文 III.C).
    * 经典基线 (论文 III.D): 零 / 均值 / KNN / MICE(线性, 贝叶斯脊) /
      MICE(随机森林 ~ MissForest). 论文的 Deep MICE (NN 条件模型)
      由 bfly.train 的同结构 MLP 对照承担.
"""
from __future__ import annotations

import os
from typing import Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = os.path.join(_HERE, "heart_failure.csv")

#: 12 个生理特征 (列名与 UCI id=519 一致; j=11 time / j=7 serum_creatinine
#: 是 Gini 重要性前两名, 论文协议的量子插补目标).
FEATS = ["age", "anaemia", "creatinine_phosphokinase", "diabetes",
         "ejection_fraction", "high_blood_pressure", "platelets",
         "serum_creatinine", "serum_sodium", "sex", "smoking", "time"]


def load_heart_failure(train_per_class: int = 120, test_per_class: int = 40,
                       seed: int = 0) -> Tuple[np.ndarray, np.ndarray, int]:
    """加载 UCI 心衰数据集, 分层划分训练/测试.

    返回 (X (N, 12) 原始特征, y (N,) 0/1, n_tr 训练样本数);
    数组顺序 = [训练样本..., 测试样本...].
    """
    if not os.path.exists(_CACHE):
        from ucimlrepo import fetch_ucirepo
        df = fetch_ucirepo(id=519).data.original
        df.to_csv(_CACHE, index=False)
    import pandas as pd
    df = pd.read_csv(_CACHE)
    X = df[FEATS].to_numpy(dtype=np.float64)
    y = df["death_event"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    n_tr0 = min(train_per_class, len(idx0) - test_per_class)
    n_tr1 = min(train_per_class, len(idx1) - test_per_class)
    tr = np.concatenate([idx0[:n_tr0], idx1[:n_tr1]])
    te = np.concatenate([idx0[n_tr0:n_tr0 + test_per_class],
                         idx1[n_tr1:n_tr1 + test_per_class]])
    rng.shuffle(tr)
    rng.shuffle(te)
    X = np.concatenate([X[tr], X[te]])
    y = np.concatenate([y[tr], y[te]])
    return X, y, len(tr)


def make_mcar_mask(X: np.ndarray, rate: float = 0.30,
                   seed: int = 0) -> np.ndarray:
    """MCAR 缺失掩码: True = 缺失, 每条目独立以 rate 概率缺失 [论文 III.B]."""
    return np.random.default_rng(seed).random(X.shape) < rate


def standardize(X: np.ndarray, mask: np.ndarray, n_tr: int
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """仅用训练集观测值计算列均值/标准差并标准化; 缺失处暂填 0.

    返回 (X_std, mu, sd); 标准化后 0 = 训练集列均值.
    """
    Xo = X.copy()
    Xo[mask] = np.nan
    mu = np.nanmean(Xo[:n_tr], axis=0)
    sd = np.nanstd(Xo[:n_tr], axis=0) + 1e-9
    Xs = (X - mu) / sd
    Xs[mask] = 0.0
    return Xs, mu, sd


#: 支持的经典插补方法 (论文 III.D 基线集).
IMPUTE_METHODS = ("zero", "mean", "knn", "mice_linear", "mice_forest")


def impute(X: np.ndarray, mask: np.ndarray, n_tr: int,
           method: str = "mean") -> np.ndarray:
    """返回插补后的标准化矩阵 (N, d).

    method in {zero, mean, knn, mice_linear, mice_forest}:
    前两者零计算 (标准化后 0 即均值), 后三者走 scikit-learn.
    """
    Xs, _, _ = standardize(X, mask, n_tr)
    if method in ("zero", "mean"):
        return Xs.copy()
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer, KNNImputer
    Xin = Xs.copy()
    Xin[mask] = np.nan
    if method == "knn":
        return KNNImputer(n_neighbors=5).fit_transform(Xin)
    if method == "mice_linear":
        return IterativeImputer(random_state=0, max_iter=10).fit_transform(Xin)
    if method == "mice_forest":
        from sklearn.ensemble import RandomForestRegressor
        return IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=20,
                                            random_state=0, n_jobs=-1),
            max_iter=10, random_state=0).fit_transform(Xin)
    raise ValueError(f"未知插补方法 {method!r}")


def downstream_auc(X_imp: np.ndarray, y: np.ndarray, n_tr: int) -> float:
    """下游二分类 AUC: 训练集逻辑回归 -> 测试集 AUC [论文 III.C]."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X_imp[:n_tr], y[:n_tr])
    p = clf.predict_proba(X_imp[n_tr:])[:, 1]
    return float(roc_auc_score(y[n_tr:], p))


__all__ = ["FEATS", "load_heart_failure", "make_mcar_mask", "standardize",
           "impute", "downstream_auc", "IMPUTE_METHODS"]
