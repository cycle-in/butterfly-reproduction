"""bfly.model -- 混合模型 d->128->n->QNN->n->128->1 与 Adam 优化器.

论文 III.6 (Hybrid Model Specification):
    最优经典参照 d -> 128 -> 128 -> 128 -> 128 -> 1 的中央两层换成 QNN =>
    混合结构 d -> 128 -> n -> (QNN) -> n -> 128 -> 1, n in {8, 16, 32}.
    经典层 ReLU/tanh; 量子层 = 魔态 + RY 加载 + 蝶形 RBS 电路;
    输出 1 维 (插补目标的标准化值), 损失 MSE.

数值细节:
    * 量子层输入须落在 [0,1] (RY(2 pi x) 编码): W2 后接 tanh,
      x_q = (tanh + 1)/2.
    * 量子层视为固定映射参与经典反传: <Z> 对输入的雅可比由
      伴随法 (bfly.sim.adjoint_grads) 精确给出, 一次调用同时返回
      theta 梯度与输入梯度.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from bfly.circuit import CircuitSpec, butterfly_layers
from bfly.sim import State


class ClassicalGrads(NamedTuple):
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    W3: np.ndarray
    b3: np.ndarray
    W4: np.ndarray
    b4: np.ndarray


class HybridModel:
    """经典层 + 量子层 (蝶形 RBS) + 经典层.

    前向: X (B, d) -> W1 (d,128) ReLU -> W2 (128,n) tanh -> [0,1] 映射
          -> QNN (魔态+RY+蝶形) -> <Z_i> (n) -> W3 (n,128) ReLU -> W4 (128,1).
    """

    def __init__(self, d: int, n: int, seed: int = 0, hidden: int = 128):
        if n % 4 != 0 or (n & (n - 1)) != 0:
            raise ValueError(f"n 须为 4 的倍数且为 2 的幂, 得到 n={n}")
        rng = np.random.default_rng(seed)
        self.n = n
        self.hidden = hidden
        self.d = d
        # He/Xavier 初始化 (与旧实现同序, 保证同种子行为可比)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d), (d, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(1.0 / hidden), (hidden, n))
        self.b2 = np.zeros(n)
        self.W3 = rng.normal(0, np.sqrt(2.0 / n), (n, hidden))
        self.b3 = np.zeros(hidden)
        self.W4 = rng.normal(0, np.sqrt(1.0 / hidden), (hidden, 1))
        self.b4 = np.zeros(1)
        self.layers = butterfly_layers(n)
        self.theta = [rng.normal(0, 0.1, len(p)) for p in self.layers]
        self._sim = State(n, 1)
        self._cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ 前向
    def classical_in(self, X: np.ndarray) -> np.ndarray:
        """X (B, d) -> 量子层输入 xq (n, B), 落在 [0, 1]."""
        h = np.maximum(X @ self.W1 + self.b1, 0.0)
        z = np.tanh(h @ self.W2 + self.b2)
        xq = (z + 1.0) / 2.0
        self._cache.update(X=X, h1=h, z2=z)
        return xq.T

    def quantum_forward(self, xq: np.ndarray,
                        theta: Optional[Sequence[np.ndarray]] = None
                        ) -> np.ndarray:
        """xq (n, B) -> 每比特 <Z_i> (n, B)."""
        if theta is None:
            theta = self.theta
        B = xq.shape[1]
        if self._sim.batch != B:
            self._sim = State(self.n, B)
        return self._sim.forward(xq, self.layers, theta)

    def classical_out(self, zq: np.ndarray) -> np.ndarray:
        """zq (n, B) -> 输出 (B, 1)."""
        h = np.maximum(zq.T @ self.W3 + self.b3, 0.0)
        y = h @ self.W4 + self.b4
        self._cache["h3"] = h
        return y

    def forward(self, X: np.ndarray,
                theta: Optional[Sequence[np.ndarray]] = None
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """完整前向, 返回 (y (B,1), xq (n,B), zq (n,B))."""
        xq = self.classical_in(X)
        zq = self.quantum_forward(xq, theta)
        return self.classical_out(zq), xq, zq

    # ------------------------------------------------------------------ 反传
    def back_classical_out(self, dy: np.ndarray, zq: np.ndarray
                           ) -> Tuple[np.ndarray, ClassicalGrads]:
        """输出层反传. dy (B,1) = dL/dy (已含 1/B 归一化).

        返回 (dzq (n, B), 输出层经典参数梯度).
        """
        h3 = self._cache["h3"]
        gW4 = h3.T @ dy
        gb4 = dy.sum(0)
        dh = dy @ self.W4.T
        dh[h3 <= 0] = 0.0
        gW3 = zq @ dh
        gb3 = dh.sum(0)
        dzq = (dh @ self.W3.T).T
        return dzq, ClassicalGrads(W1=None, b1=None, W2=None, b2=None,   # type: ignore[arg-type]
                                   W3=gW3, b3=gb3, W4=gW4, b4=gb4)

    def quantum_grads(self, xq: np.ndarray, dzq: np.ndarray,
                      theta: Optional[Sequence[np.ndarray]] = None
                      ) -> Tuple[List[np.ndarray], np.ndarray]:
        """量子层全部 theta 梯度 + 输入梯度 (伴随法, 精确, 一次调用)."""
        if theta is None:
            theta = self.theta
        if self._sim.batch != xq.shape[1]:
            self._sim = State(self.n, xq.shape[1])
        return self._sim.adjoint_grads(xq, self.layers, theta, dzq)

    def back_classical_in(self, dxq: np.ndarray) -> Tuple[np.ndarray, ...]:
        """输入层反传: dxq (n, B) -> (gW1, gb1, gW2, gb2)."""
        X, h1, z2 = self._cache["X"], self._cache["h1"], self._cache["z2"]
        dz2 = dxq.T * 0.5                      # xq = (z + 1)/2 => dxq = dz/2
        dtanh = (1.0 - z2 ** 2) * dz2           # (B, n)
        gW2 = h1.T @ dtanh
        gb2 = dtanh.sum(0)
        dh1 = dtanh @ self.W2.T
        dh1[h1 <= 0] = 0.0
        gW1 = X.T @ dh1
        gb1 = dh1.sum(0)
        return gW1, gb1, gW2, gb2

    def parameters(self) -> List[np.ndarray]:
        """经典层参数 (Adam 就地更新的引用列表)."""
        return [self.W1, self.b1, self.W2, self.b2,
                self.W3, self.b3, self.W4, self.b4]

    def train_step(self, X: np.ndarray, y: np.ndarray,
                   theta_trainable: Optional[Sequence[int]] = None
                   ) -> Tuple[float, Tuple[ClassicalGrads, List[np.ndarray]]]:
        """一次全批训练步: 前向 + 反传, 返回 (loss, 梯度包).

        theta_trainable: 只更新这些层的 theta (层式训练冻结其余);
        None 表示全部层.
        """
        B = X.shape[0]
        yhat, xq, zq = self.forward(X)
        err = yhat - y.reshape(-1, 1)
        loss = float(np.mean(err ** 2))
        dy = 2.0 * err / B
        dzq, g_out = self.back_classical_out(dy, zq)
        g_theta, dxq = self.quantum_grads(xq, dzq)
        gin = self.back_classical_in(dxq)
        g_in = ClassicalGrads(gin[0], gin[1], gin[2], gin[3],
                              None, None, None, None)
        if theta_trainable is None:
            g_theta_sel = g_theta
        else:
            g_theta_sel = [g_theta[t] if t in theta_trainable else None
                           for t in range(len(self.layers))]
        return loss, (g_in, g_out, g_theta_sel)


class Adam:
    """Adam 优化器 (就地更新参数数组; None 梯度跳过)."""

    def __init__(self, params: Sequence[np.ndarray], lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.params = list(params)
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self, grads: Sequence[Optional[np.ndarray]]) -> None:
        self.t += 1
        for k, (p, g) in enumerate(zip(self.params, grads)):
            if g is None:
                continue
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g * g
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


__all__ = ["HybridModel", "Adam", "ClassicalGrads"]
