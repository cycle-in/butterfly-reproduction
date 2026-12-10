"""bfly.model32 -- 32 比特精确扩展 (配对代数) + 耦合层训练.

论文 IV.D: butterfly(32) = butterfly(16)@[0..15] + butterfly(16)@[16..31]
+ 耦合层 (16 个 RBS, 门对 (i, i+16)). 论文用 MPS (键维数 32) 近似训练;
本实现基于 bfly.pairing 的配对代数, 在该结构下【精确】:

    * 两个 16 比特半电路 (层式训练产物, 冻结) 各给出单比特约化态;
    * 耦合层读出/梯度用 16 个 4x4 矩阵运算精确计算;
    * 耦合层输入梯度用输入位移规则 (x +- 1/4, 精确), 每输入 2 次前向.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from bfly.circuit import coupling_layer
from bfly.model import Adam, HybridModel
from bfly.pairing import composed_coupling_grads, composed_forward
from bfly.sim import State


class Hybrid32:
    """32 比特混合模型 = 两个 16q 半电路 (冻结) + 耦合层 (可训) + 经典层.

    前向: X (B, d) -> W1 -> ReLU -> W2 (128->32) -> tanh -> [0,1]
          -> 两个 16q 半电路 (xq 上下半) -> 单比特 <X>,<Z>
          -> 配对代数耦合层 -> <Z_i> (32) -> W3 -> ReLU -> W4 -> y.
    """

    def __init__(self, half_A: HybridModel, half_B: HybridModel, d: int,
                 seed: int = 0):
        if half_A.n != half_B.n:
            raise ValueError("两个半电路比特数须一致")
        self.n = 2 * half_A.n
        self.half = (half_A, half_B)
        self.d = d
        rng = np.random.default_rng(seed)
        hn = half_A.n
        self.theta_c = np.zeros(hn)            # 耦合层参数, 从 0 起训
        self.layers_c = coupling_layer(hn)      # [(i, i+hn)]
        hidden = half_A.hidden
        # 经典层: W2 拼接两半; W3 前半沿用 A, 后半用 B
        self.W1, self.b1 = half_A.W1.copy(), half_A.b1.copy()
        self.W2 = np.concatenate([half_A.W2, half_B.W2], axis=1)
        self.b2 = np.concatenate([half_A.b2, half_B.b2])
        self.W3 = rng.normal(0, np.sqrt(2.0 / self.n), (self.n, hidden))
        self.W3[:hn] = half_A.W3
        self.W3[hn:] = half_B.W3
        self.b3 = half_A.b3.copy()
        self.W4, self.b4 = half_A.W4.copy(), half_A.b4.copy()
        self._simA = State(hn, 1)
        self._simB = State(hn, 1)
        self._cache: dict = {}

    # ------------------------------------------------------------------ 前向
    def _halves_xz(self, xq_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """xq_full (2m, B) -> 两半的单比特 (<X>, <Z>) (各 (m, 2, B))."""
        B = xq_full.shape[1]
        half_n = self.half[0].n
        xqA, xqB = xq_full[:half_n], xq_full[half_n:]
        if self._simA.batch != B:
            self._simA = State(half_n, B)
            self._simB = State(half_n, B)
        self._simA.forward(xqA, self.half[0].layers, self.half[0].theta)
        xzA = self._simA.readout_xz()
        self._simB.forward(xqB, self.half[1].layers, self.half[1].theta)
        xzB = self._simB.readout_xz()
        return xzA, xzB

    def forward(self, X: np.ndarray):
        """X (B, d) -> y (B, 1)."""
        h = np.maximum(X @ self.W1 + self.b1, 0.0)
        z = np.tanh(h @ self.W2 + self.b2)          # (B, 32)
        xq_full = ((z + 1.0) / 2.0).T                 # (32, B)
        xzA, xzB = self._halves_xz(xq_full)
        zq = composed_forward([xzA, xzB], self.layers_c, self.theta_c)
        h3 = np.maximum(zq.T @ self.W3 + self.b3, 0.0)
        y = h3 @ self.W4 + self.b4
        self._cache.update(xq=xq_full, xzA=xzA, xzB=xzB, zq=zq,
                           h3=h3, h=h, z=z, X=X)
        return y

    # ------------------------------------------------------------------ 训练
    def train_coupling(self, X: np.ndarray, ytr: np.ndarray,
                       epochs: int = 200, lr: float = 3e-3,
                       verbose: bool = False) -> list:
        """只训练耦合层参数 + 经典层 (半电路冻结) [论文 IV.D 协议]."""
        params_c = [self.W1, self.b1, self.W2, self.b2,
                    self.W3, self.b3, self.W4, self.b4]
        opt_c = Adam(params_c, lr=lr)
        opt_q = Adam([self.theta_c], lr=lr)
        B = X.shape[0]
        y = ytr.reshape(-1, 1)
        hist = []
        half_n = self.half[0].n
        for ep in range(epochs):
            yhat = self.forward(X)
            err = yhat - y
            hist.append(float(np.mean(err ** 2)))
            c = self._cache
            # ---- 经典输出层反传 ----
            dy = 2.0 * err / B
            h3, zq = c["h3"], c["zq"]
            gW4 = h3.T @ dy
            gb4 = dy.sum(0)
            dh3 = dy @ self.W4.T
            dh3[h3 <= 0] = 0.0
            gW3 = zq @ dh3
            gb3 = dh3.sum(0)
            dzq = (dh3 @ self.W3.T).T                   # (32, B)
            # ---- 耦合层梯度 (配对代数): d<Z_a>/dth = -(XX+YY), b 比特反号 ----
            g = composed_coupling_grads([c["xzA"], c["xzB"]],
                                        self.layers_c, self.theta_c)
            grad_c = np.zeros(len(self.layers_c))
            for j, (a, b) in enumerate(self.layers_c):
                grad_c[j] = np.sum(dzq[a] * g[j] + dzq[b] * (-g[j]))
            # ---- 量子层输入梯度: 输入位移规则 (x +- 1/4), 精确 ----
            xq = c["xq"]
            dxq = np.zeros((2 * half_n, B))
            for k in range(2 * half_n):
                xp, xm = xq.copy(), xq.copy()
                xp[k] += 0.25
                xm[k] -= 0.25
                xzpA, xzpB = self._halves_xz(xp)
                zp = composed_forward([xzpA, xzpB], self.layers_c, self.theta_c)
                xzmA, xzmB = self._halves_xz(xm)
                zm = composed_forward([xzmA, xzmB], self.layers_c, self.theta_c)
                dxq[k] = np.pi * np.sum(dzq * (zp - zm), axis=0)
            # ---- 经典输入层反传 ----
            h, z, Xin = c["h"], c["z"], c["X"]
            dz2 = dxq.T * 0.5
            dtanh = (1.0 - z ** 2) * dz2
            gW2 = h.T @ dtanh
            gb2 = dtanh.sum(0)
            dh1 = dtanh @ self.W2.T
            dh1[h <= 0] = 0.0
            gW1 = Xin.T @ dh1
            gb1 = dh1.sum(0)
            opt_c.step([gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4])
            opt_q.step([grad_c])
            if verbose and ep % 50 == 0:
                print(f"      32q ep {ep}: loss {hist[-1]:.4f}", flush=True)
        return hist


__all__ = ["Hybrid32"]
