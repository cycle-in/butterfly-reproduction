"""bfly.train -- 层式训练 / 联合训练 / 一特征插补协议 / 实验 CLI.

论文协议:
    * 层式训练 (II.B): m = 4 -> 8 -> ... -> n 逐阶段生长; 已训练层冻结,
      只训新的耦合层; 经典层跨阶段继承 (维度扩展开根复制).
    * 联合训练 (对照): 全部参数同时优化.
    * 一特征插补 (III.E): Gini 最高的特征 j 由混合模型插补,
      其余特征用经典方法 (均值) 插补; 下游 AUC 评测.
    * 经典 MLP 对照 (III.F): 同结构 d->128->n->n->128->1 纯经典网络
      (量子层换成 tanh 层).

CLI:
    python -m bfly.train 8            # n=8 完整实验 (约 5 分钟)
    python -m bfly.train 8 --quick    # 快速模式 (60 epoch/阶段)
    python -m bfly.train 16           # n=16 全量 (数小时, 建议夜间窗口)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from bfly.data import IMPUTE_METHODS, downstream_auc, impute, \
    load_heart_failure, make_mcar_mask
from bfly.model import Adam, HybridModel

ModelFactory = Callable[[np.ndarray, np.ndarray, int, int], Tuple[object, dict]]


# ------------------------------------------------------------------ 层式训练
def _inherit_classical(sub: HybridModel, prev: Optional[dict],
                       m: int) -> None:
    """经典层跨阶段继承: 输入/输出层直接复制, W2/W3 按旧维度截取复制."""
    if prev is None or prev["m"] > m:
        return
    pm = prev["m"]
    sub.W1[:] = prev["W1"]
    sub.b1[:] = prev["b1"]
    sub.W2[:, :pm] = prev["W2"]
    sub.b2[:pm] = prev["b2"]
    sub.W3[:pm, :] = prev["W3"]
    sub.b3[:] = prev["b3"]
    sub.W4[:] = prev["W4"]
    sub.b4[:] = prev["b4"]


def _inherit_theta(sub: HybridModel, prev_theta: Optional[dict]) -> None:
    """量子层继承: 按 (a, b) 门对从上一阶段参数表查值 (门对在子块内相同)."""
    if prev_theta is None:
        return
    for lay, pairs in enumerate(sub.layers):
        for g, (a, b) in enumerate(pairs):
            if (a, b) in prev_theta:
                sub.theta[lay][g] = prev_theta[(a, b)]


def train_layerwise(Xtr: np.ndarray, ytr: np.ndarray, n: int,
                    epochs_per_stage: int = 150, lr: float = 3e-3,
                    seed: int = 0, verbose: bool = False
                    ) -> Tuple[HybridModel, List[dict]]:
    """层式训练到 n 比特 [论文 II.B], 返回 (最终模型, 阶段日志).

    阶段 m in {4, 8, ..., n}: 结构 = 蝶形(m); 旧层参数查表继承并冻结,
    新耦合层 (= 当前结构最后一层) 从 0 起训; 第一阶段全部层都训.
    """
    d = Xtr.shape[1]
    stages = [4 * 2 ** k for k in range(int(np.log2(n)) - 1)]   # 4, 8, ..., n/2 * 2
    # 修正: 阶段序列必须终止于 n
    stages = [m for m in stages if m <= n]
    if stages[-1] != n:
        stages.append(n)
    log: List[dict] = []
    prev_theta: Optional[dict] = None
    prev_classical: Optional[dict] = None
    model: Optional[HybridModel] = None
    for m in stages:
        sub = HybridModel(d, m, seed=seed + m)
        _inherit_classical(sub, prev_classical, m)
        _inherit_theta(sub, prev_theta)
        n_layers = len(sub.layers)
        if prev_theta is not None:
            sub.theta[n_layers - 1][:] = 0.0              # 新耦合层从 0 起训
            trainable: Optional[List[int]] = [n_layers - 1]
        else:
            trainable = None                               # 第一阶段全训
        opt_c = Adam(sub.parameters(), lr=lr)
        train_idx = list(range(n_layers)) if trainable is None else trainable
        opt_q = Adam([sub.theta[t] for t in train_idx], lr=lr)
        t0 = time.time()
        hist = []
        for _ep in range(epochs_per_stage):
            loss, (g_in, g_out, g_theta) = sub.train_step(Xtr, ytr, trainable)
            hist.append(loss)
            opt_c.step([g_in.W1, g_in.b1, g_in.W2, g_in.b2,
                        g_out.W3, g_out.b3, g_out.W4, g_out.b4])
            # g_theta 是全长列表 (冻结层为 None); 按可训练下标对齐后传入
            opt_q.step([g_theta[t] for t in train_idx])
        log.append(dict(m=m, loss0=hist[0], final=hist[-1],
                        time=time.time() - t0))
        model = sub
        prev_theta = {(a, b): float(sub.theta[lay][g])
                      for lay, pairs in enumerate(sub.layers)
                      for g, (a, b) in enumerate(pairs)}
        prev_classical = dict(m=m, W1=sub.W1.copy(), b1=sub.b1.copy(),
                              W2=sub.W2.copy(), b2=sub.b2.copy(),
                              W3=sub.W3.copy(), b3=sub.b3.copy(),
                              W4=sub.W4.copy(), b4=sub.b4.copy())
        if verbose:
            print(f"      阶段 m={m:2d}: loss {hist[0]:.4f} -> {hist[-1]:.4f} "
                  f"({log[-1]['time']:.1f}s)", flush=True)
    assert model is not None
    return model, log


# ------------------------------------------------------------------ 联合训练
def train_joint(Xtr: np.ndarray, ytr: np.ndarray, n: int,
                epochs: int = 450, lr: float = 3e-3, seed: int = 0,
                verbose: bool = False) -> Tuple[HybridModel, dict]:
    """全部参数同时优化 (对照臂) [论文 II.B 的反面参照]."""
    model = HybridModel(Xtr.shape[1], n, seed=seed)
    opt_c = Adam(model.parameters(), lr=lr)
    opt_q = Adam(model.theta, lr=lr)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        loss, (g_in, g_out, g_theta) = model.train_step(Xtr, ytr)
        hist.append(loss)
        opt_c.step([g_in.W1, g_in.b1, g_in.W2, g_in.b2,
                    g_out.W3, g_out.b3, g_out.W4, g_out.b4])
        opt_q.step(g_theta)
        if verbose and ep % 100 == 0:
            print(f"      联合 ep {ep}: loss {hist[-1]:.4f}", flush=True)
    return model, dict(loss0=hist[0], final=hist[-1], time=time.time() - t0)


# ------------------------------------------------------------------ 经典 MLP 对照
class ClassicalMLP:
    """同结构纯经典对照: d->128->n->n->128->1, 量子层换成 tanh 层 [论文 III.F].

    forward 接口与 HybridModel 一致 (返回 (y, None, None)).
    """

    def __init__(self, d: int, n: int, seed: int = 0, hidden: int = 128):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden))
        self.b1 = np.zeros(hidden)
        self.Wq1 = rng.normal(0, 0.1, (hidden, n))
        self.bq1 = np.zeros(n)
        self.Wq2 = rng.normal(0, 0.1, (n, hidden))
        self.bq2 = np.zeros(hidden)
        self.W4 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1))
        self.b4 = np.zeros(1)

    def forward(self, X: np.ndarray):
        h = np.maximum(X @ self.W1 + self.b1, 0)
        z = np.tanh(h @ self.Wq1 + self.bq1)
        h2 = np.maximum(z @ self.Wq2 + self.bq2, 0)
        return h2 @ self.W4 + self.b4, None, None


def train_classical_mlp(Xtr: np.ndarray, ytr: np.ndarray, n: int,
                        seed: int = 0, epochs: int = 300, lr: float = 3e-3
                        ) -> Tuple[ClassicalMLP, dict]:
    """训练同结构经典 MLP (手工反传, 与 HybridModel 数值路径一致)."""
    model = ClassicalMLP(Xtr.shape[1], n, seed=seed)
    ps = [model.W1, model.b1, model.Wq1, model.bq1,
          model.Wq2, model.bq2, model.W4, model.b4]
    opt = Adam(ps, lr=lr)
    B = Xtr.shape[0]
    y = ytr.reshape(-1, 1)
    hist = []
    for _ep in range(epochs):
        h = np.maximum(Xtr @ model.W1 + model.b1, 0)
        z = np.tanh(h @ model.Wq1 + model.bq1)
        h2 = np.maximum(z @ model.Wq2 + model.bq2, 0)
        yh = h2 @ model.W4 + model.b4
        err = yh - y
        hist.append(float(np.mean(err ** 2)))
        dy = 2.0 * err / B
        gW4 = h2.T @ dy
        gb4 = dy.sum(0)
        dh2 = dy @ model.W4.T
        dh2[h2 <= 0] = 0
        gWq2 = z.T @ dh2
        gbq2 = dh2.sum(0)
        dz = dh2 @ model.Wq2.T * (1 - z ** 2)
        gWq1 = h.T @ dz
        gbq1 = dz.sum(0)
        dh = dz @ model.Wq1.T
        dh[h <= 0] = 0
        gW1 = Xtr.T @ dh
        gb1 = dh.sum(0)
        opt.step([gW1, gb1, gWq1, gbq1, gWq2, gbq2, gW4, gb4])
    return model, dict(final=hist[-1])


# ------------------------------------------------------------------ 一特征插补
def select_target_feature(X: np.ndarray, y: np.ndarray, n_tr: int,
                          seed: int = 0) -> int:
    """Gini 重要性 (随机森林) 最高的特征下标, 作为量子插补目标 [论文 III.E]."""
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(X[:n_tr], y[:n_tr])
    return int(np.argmax(clf.feature_importances_))


def evaluate_imputation(X: np.ndarray, mask: np.ndarray, y: np.ndarray,
                        n_tr: int, j: int, factory: ModelFactory,
                        seed: int = 0, n_qubits: int = 8
                        ) -> Tuple[float, object, dict]:
    """训练混合模型插补特征 j, 返回 (AUC, 模型, 日志) [论文 III.E].

    输入 = 均值插补后的完整矩阵; 训练目标 = 特征 j 的真值 (标准化),
    只用训练集中该特征观测到的样本; 测试时填补 j 的缺失值再评下游 AUC.
    """
    X_in = impute(X, mask, n_tr, "mean")
    tr_obs = np.arange(n_tr)[~mask[:n_tr, j]]
    Xtr = X_in[tr_obs]
    ytr = X[tr_obs, j]
    mu, sd = ytr.mean(), ytr.std() + 1e-9
    model, log = factory(Xtr, (ytr - mu) / sd, n_qubits, seed)
    yhat, _, _ = model.forward(X_in)
    yhat = yhat.reshape(-1) * sd + mu
    X_imp = X_in.copy()
    X_imp[mask[:, j], j] = yhat[mask[:, j]]
    auc = downstream_auc(X_imp, y, n_tr)
    return auc, model, log


# ------------------------------------------------------------------ 实验主入口
def run_experiment(n_qubits: int = 8, seed: int = 0, quick: bool = False
                   ) -> dict:
    """完整一特征插补实验 [论文 III/IV 协议], 返回结果字典.

    包含: 5 种经典插补基线 + 两个插补目标 (Gini 前两名) 各三臂
    (层式 / 联合 / 同结构经典 MLP).
    """
    X, y, n_tr = load_heart_failure()
    mask = make_mcar_mask(X, 0.30, seed=1)
    eps = 60 if quick else 150
    res: Dict[str, dict] = {}
    base = {}
    for m in IMPUTE_METHODS:
        base[m] = downstream_auc(impute(X, mask, n_tr, m), y, n_tr)
    res["classical_imputers"] = base
    print("  经典插补基线: " +
          ", ".join(f"{k}={v:.4f}" for k, v in base.items()), flush=True)
    for tag, j in (("gini_top(j=11,time)", 11), ("gini_2nd(j=7,creat)", 7)):
        print(f"  === 插补目标 {tag}, 缺失 {int(mask[:, j].sum())} 个 ===",
              flush=True)
        r: Dict[str, dict] = {}
        auc_lw, _, log_lw = evaluate_imputation(
            X, mask, y, n_tr, j,
            lambda Xtr, ytr, n, sd_: train_layerwise(
                Xtr, ytr, n, epochs_per_stage=eps, seed=sd_, verbose=True),
            seed=seed, n_qubits=n_qubits)
        auc_j, _, log_j = evaluate_imputation(
            X, mask, y, n_tr, j,
            lambda Xtr, ytr, n, sd_: train_joint(
                Xtr, ytr, n, epochs=eps * 2, seed=sd_, verbose=False),
            seed=seed, n_qubits=n_qubits)
        auc_c, _, log_c = evaluate_imputation(
            X, mask, y, n_tr, j,
            lambda Xtr, ytr, n, sd_: train_classical_mlp(
                Xtr, ytr, n, seed=sd_, epochs=eps * 2),
            seed=seed, n_qubits=n_qubits)
        r["layerwise"] = dict(
            auc=auc_lw,
            stages=[dict(m=l["m"], loss0=l["loss0"], final=l["final"],
                         time=l["time"]) for l in log_lw])
        r["joint"] = dict(auc=auc_j, loss0=log_j["loss0"],
                          final=log_j["final"], time=log_j["time"])
        r["classical_mlp"] = dict(auc=auc_c, final=log_c["final"])
        print(f"  层式 AUC={auc_lw:.4f}  联合 AUC={auc_j:.4f}  "
              f"同结构经典MLP AUC={auc_c:.4f}", flush=True)
        res[tag] = r
    return res


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    n = int(argv[0]) if argv and argv[0].isdigit() else 8
    quick = "--quick" in argv
    seeds = [int(s) for s in
             (next((a.split("=")[1] for a in argv if a.startswith("--seeds=")),
                   "0")).split(",")]
    multi = len(seeds) > 1
    out_name = f"results_hybrid{n}_seed{','.join(map(str, seeds))}.json"
    all_res = {}
    for sd in seeds:
        print(f"===== seed={sd} =====", flush=True)
        all_res[str(sd)] = run_experiment(n, seed=sd, quick=quick)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), out_name)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2, default=float)
    print(f"结果已保存 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
