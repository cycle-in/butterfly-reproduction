"""bfly.sim -- Butterfly QNN 实振幅批量态矢量模拟器.

复刻论文 arXiv:2606.03517 II.1 节的量子层:

    (i)   魔态初始化: 每 4 比特一组 |phi> = (|0011> + |1100>)/sqrt(2)
          [论文 II.1.1, 式(1)(2); Oszmaniec et al. 的 magic-state loader]
    (ii)  数据加载: 每比特 RY(2 pi x_i) [论文 II.1.2, 式(3)]
    (iii) 可训练电路: 蝶形布局的 RBS 门 [论文 II.1.3, 式(4); 布局见 bfly.circuit]

关键数学事实 (全部由 bfly.tests 守卫):
    * 魔态 / RY / RBS 都是实矩阵 => 态矢量可用 float64 精确表示, <Y> 恒为 0.
    * RBS(a, b, theta) 只混合 |01> 与 |10> 两个振幅 (汉明重量守恒,
      论文 II.1.3), 其余分量原样通过.
    * 读出 = 每比特 <Z_i>.
    * 末层梯度关联子: d<Z_a>/dtheta = -(<X_a X_b> + <Y_a Y_b>),
      d<Z_b>/dtheta = +(<X_a X_b> + <Y_a Y_b>); 实振幅下
      <X_a X_b> + <Y_a Y_b> = 4 * psi01 * psi10 (bsim.pair_xx_yy).
      这是论文 II.3 PPS 在末层上的精确模拟等价形式.

比特约定: MSB 张量轴约定, 轴 q 即比特 q (与 4x4 基序 |q_a q_b> = |00>,|01>,|10>,|11>
一致, q_a 在高位/最左). n 必须是 4 的倍数 (魔态分块).
"""
from __future__ import annotations

from itertools import product
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from bfly.angles import DATA_ANGLE_FACTOR


class State:
    """批量实振幅态: 形状 (2,)*n + (B,).

    n 为比特数, B 为批大小. 所有门操作就地修改 self.tensor,
    批维 (最后一轴) 与单比特角 (B,) 广播对齐.
    """

    __slots__ = ("n", "batch", "tensor")

    def __init__(self, n: int, batch: int):
        if n % 4 != 0:
            raise ValueError(f"n 必须是 4 的倍数 (魔态按 4 比特分块), 得到 n={n}")
        if n < 4:
            raise ValueError(f"n >= 4 要求, 得到 n={n}")
        self.n = n
        self.batch = batch
        self.tensor = np.zeros((2,) * n + (batch,), dtype=np.float64)

    # ------------------------------------------------------------------ 初始化
    def prepare_magic(self) -> None:
        """|psi_MS> = 链积_k (|0011> + |1100>)_{4k..4k+3} / sqrt(2)  [论文式(2)].

        支撑集大小 2^{n/4}, 每个基矢振幅 2^{-n/8}.
        实现按块张量积, 复杂度 O(n/4) 次外积.
        """
        block = np.zeros((2, 2, 2, 2), dtype=np.float64)
        block[0, 0, 1, 1] = np.sqrt(0.5)
        block[1, 1, 0, 0] = np.sqrt(0.5)
        T = block
        for _ in range(self.n // 4 - 1):
            T = np.multiply.outer(T, block)
        T = T.reshape((2,) * self.n)                    # 纯态, 2^{n} 振幅
        self.tensor = np.broadcast_to(
            T[..., None], (2,) * self.n + (self.batch,)).copy()

    # ------------------------------------------------------------------ 门
    def apply_ry(self, q: int, phi) -> None:
        """RY(phi) = [[cos(phi/2), -sin(phi/2)], [sin(phi/2), cos(phi/2)]].

        phi: 标量或 (B,) 逐样本角度 (数据加载时逐样本).
        """
        phi = np.asarray(phi, dtype=np.float64)
        c = np.cos(phi / 2.0)
        s = np.sin(phi / 2.0)
        T = np.moveaxis(self.tensor, q, 0)      # (2, rest..., B)
        a0 = T[0].copy()
        a1 = T[1].copy()
        T[0] = c * a0 - s * a1
        T[1] = s * a0 + c * a1

    def apply_rbs(self, a: int, b: int, theta) -> None:
        """RBS_{a,b}(theta) [论文式(4)]: 只混合 |01> 与 |10> 振幅.

        (u, v) = (psi01, psi10) -> (cos*u - sin*v, sin*u + cos*v).
        """
        theta = np.asarray(theta, dtype=np.float64)
        c = np.cos(theta)
        s = np.sin(theta)
        T = np.moveaxis(self.tensor, [a, b], [0, 1])  # (2, 2, rest..., B)
        u = T[0, 1].copy()
        v = T[1, 0].copy()
        T[0, 1] = c * u - s * v
        T[1, 0] = s * u + c * v

    # ------------------------------------------------------------------ 读出
    def readout_z(self) -> np.ndarray:
        """每比特 <Z_i>, 返回 (n, B)."""
        out = np.empty((self.n, self.batch))
        for q in range(self.n):
            T = np.moveaxis(self.tensor, q, 0)
            a0 = T[0].reshape(-1, self.batch)
            a1 = T[1].reshape(-1, self.batch)
            out[q] = (a0 ** 2).sum(axis=0) - (a1 ** 2).sum(axis=0)
        return out

    def readout_xz(self) -> np.ndarray:
        """每比特 (<X_i>, <Z_i>), 返回 (n, 2, B). 实振幅 => <Y_i> 恒 0.

        供配对代数 (bfly.pairing) 提取单比特约化密度矩阵.
        """
        out = np.empty((self.n, 2, self.batch))
        for q in range(self.n):
            T = np.moveaxis(self.tensor, q, 0)
            a0 = T[0].reshape(-1, self.batch)
            a1 = T[1].reshape(-1, self.batch)
            out[q, 0] = 2.0 * (a0 * a1).sum(axis=0)
            out[q, 1] = (a0 ** 2).sum(axis=0) - (a1 ** 2).sum(axis=0)
        return out

    def pair_xx_yy(self, a: int, b: int) -> Tuple[np.ndarray, np.ndarray]:
        """输出态上比特对 (a, b) 的 <X_a X_b> 与 <Y_a Y_b>, 各返回 (B,).

        <X_a X_b> = 2*(psi01*psi10 + psi00*psi11)
        <Y_a Y_b> = 2*(psi01*psi10 - psi00*psi11)
        二者之和 = 4*psi01*psi10 = -d<Z_a>/dtheta (b 比特反号).
        """
        T = np.moveaxis(self.tensor, [a, b], [0, 1])
        p01 = T[0, 1].reshape(-1, self.batch)
        p10 = T[1, 0].reshape(-1, self.batch)
        p00 = T[0, 0].reshape(-1, self.batch)
        p11 = T[1, 1].reshape(-1, self.batch)
        s01 = (p01 * p10).sum(axis=0)
        s00 = (p00 * p11).sum(axis=0)
        return 2.0 * (s01 + s00), 2.0 * (s01 - s00)

    # ------------------------------------------------------------------ 前向
    def forward(
        self,
        x: np.ndarray,
        layers: Sequence[Sequence[Tuple[int, int]]],
        params: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """完整前向: 魔态 -> RY(2 pi x) -> 逐层 RBS -> 读出 <Z_i>.

        Parameters
        ----------
        x : (n, B) 特征矩阵 (取值任意; 编码角 = 2 pi x).
        layers : 每层门对列表 [[(a, b), ...], ...].
        params : 与 layers 同结构的 theta.

        返回 (n, B) 的每比特 <Z_i>.
        """
        if x.shape[0] != self.n:
            raise ValueError(f"x 首维 {x.shape[0]} != n {self.n}")
        self.prepare_magic()
        for q in range(self.n):
            self.apply_ry(q, DATA_ANGLE_FACTOR * x[q])
        for lay, pairs in enumerate(layers):
            for g, (a, b) in enumerate(pairs):
                self.apply_rbs(a, b, params[lay][g])
        return self.readout_z()

    # ------------------------------------------------------ 伴随梯度 (精确)
    def adjoint_grads(
        self,
        x: np.ndarray,
        layers: Sequence[Sequence[Tuple[int, int]]],
        params: Sequence[Sequence[float]],
        dz: np.ndarray,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """伴随法求全部量子参数梯度与输入梯度 (一次调用, 精确).

        对 dz (n, B) = dL/d(<Z_i>) 逐样本权重, 返回:
            (每层 dL/dtheta 汇总梯度列表, dL/dx 输入梯度 (n, B))

        数学推导 (教科书式伴随, 与参数偏移/有限差分精确等价):
            * 输出: L = sum_i dz_i <Z_i>, 实振幅下
              dL/dpsi_x = 2 psi_x * sum_i dz_i (1 - 2 bit_i(x)),
              即对偶态 lambda = 2 psi * (逐比特符号张量加权 dz).
            * 逐门 (严格电路逆序): lambda_in = V^dagger lambda_out,
              门贡献 = <lambda_in | K | phi_in>, K = V^dagger dV/dtheta
              (即生成元):
                RBS: K 在 (01,10) 块上 = [[0, -1], [1, 0]]
                     => 贡献 = lambda10 * phi01 - lambda01 * phi10;
                RY : K = 1/2 [[0, -1], [1, 0]]
                     => dL/dphi = 1/2 (lambda1*phi0 - lambda0*phi1),
                        dL/dx = 2 pi * dL/dphi = pi (lambda1*phi0 - lambda0*phi1).
            * 顺序不可乱: 每个门的贡献必须用"已反向穿过其后所有门"的对偶态
              (层内门不相交只保证 V^dagger 互相对易, 不保证切片贡献独立).

        成本: 内存 = 门数 x 态大小 (n=16 全批约 4.3 GB), 时间约 2 倍前向,
        与参数个数无关 (参数偏移口径是 4 x 参数次前向).
        """
        n, B = self.n, self.batch
        if x.shape[0] != n:
            raise ValueError(f"x 首维 {x.shape[0]} != n {n}")

        # ---- 前向: 记录每个门的输入态 ----
        self.prepare_magic()
        phi_in: List[np.ndarray] = []           # 门输入态, 与 gates 对齐
        gates: List[tuple] = []                 # ('ry', q, c, s) / ('rbs', a, b, c, s, lay, g)
        for q in range(n):
            ph = DATA_ANGLE_FACTOR * x[q]        # (B,)
            phi_in.append(self.tensor.copy())
            gates.append(("ry", q, np.cos(ph / 2.0), np.sin(ph / 2.0)))
            self.apply_ry(q, ph)
        for lay, pairs in enumerate(layers):
            for g, (a, b) in enumerate(pairs):
                theta = float(np.asarray(params[lay][g]))
                phi_in.append(self.tensor.copy())   # 施加本门之前
                gates.append(("rbs", a, b,
                              np.cos(theta), np.sin(theta), lay, g))
                self.apply_rbs(a, b, theta)

        # ---- 对偶态初值: lambda = 2 psi * (sum_i dz_i Z_i) ----
        # L = sum_i dz_i <Z_i> = sum_x psi_x^2 sum_i dz_i (1 - 2 bit_i(x))
        # => dL/dpsi_x = 2 psi_x sum_i dz_i (1 - 2 bit_i(x)), 即下面的逐比特符号张量加权.
        w = np.zeros_like(self.tensor)
        for i in range(n):
            shape = (1,) * i + (2,) + (1,) * (n - i)
            sign = np.array([1.0, -1.0]).reshape(shape)
            w = w + dz[i] * sign
        lam = 2.0 * self.tensor * w

        # ---- 严格电路逆序回传 ----
        grads = [np.zeros(len(p)) for p in layers]
        dx = np.zeros((n, B))
        rest_axes = tuple(range(n - 1))
        for gi in range(len(gates) - 1, -1, -1):
            gate = gates[gi]
            state_in = phi_in[gi]
            if gate[0] == "rbs":
                _, a, b, c, s, lay, g = gate
                Tlam = np.moveaxis(lam, [a, b], [0, 1])
                u = Tlam[0, 1].copy()
                v = Tlam[1, 0].copy()
                Tlam[0, 1] = c * u + s * v      # lambda_in = V^dagger lambda
                Tlam[1, 0] = -s * u + c * v
                Tphi = np.moveaxis(state_in, [a, b], [0, 1])
                grads[lay][g] = float(
                    (Tlam[1, 0] * Tphi[0, 1] - Tlam[0, 1] * Tphi[1, 0]).sum()
                )
            else:
                _, q, c, s = gate
                Tlam = np.moveaxis(lam, q, 0)
                u = Tlam[0].copy()
                v = Tlam[1].copy()
                Tlam[0] = c * u + s * v
                Tlam[1] = -s * u + c * v
                Tphi = np.moveaxis(state_in, q, 0)
                dx[q] = np.pi * (
                    (Tlam[1] * Tphi[0] - Tlam[0] * Tphi[1]).sum(axis=rest_axes)
                )
        return grads, dx


__all__ = ["State"]
