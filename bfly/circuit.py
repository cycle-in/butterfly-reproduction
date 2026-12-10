"""bfly.circuit -- 蝶形布局 / 耦合层 / 电路规格 / 论文表1成本口径.

蝶形布局 (论文 II.1.3, 参考 Cooley-Tukey FFT):
    n 比特 (2 的幂) => log2(n) 层; 第 l 层步长 s = 2^l,
    门对 (i, i+s), i 的第 l 个二进制位为 0. 每层恰好 n/2 个不相交门
    => 层内生成元互相对易 (论文 II.3 并行参数偏移的前提).
    参数总数 (n/2) * log2(n) = O(n log n).

组合性质 (论文 II.2 层式训练的依据):
    butterfly(2m) = butterfly(m)@[0..m-1] + butterfly(m)@[m..2m-1]
                    + 耦合层 (步长 m 的 m 个门, 恰为 butterfly(2m) 的最后一层)
    => 训练好的 m 比特子电路参数直接复制进大电路, 冻结, 只新训耦合层.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

Gate = Tuple[int, int]
Layer = List[Gate]


def butterfly_layers(n: int, offset: int = 0) -> List[Layer]:
    """n 比特蝶形层列表; offset 把子电路放到比特区间 [offset, offset+n).

    返回 [[(a, b), ...], ...], 层按步长 1, 2, ..., n/2 升序 (电路作用顺序).
    """
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"n 须为 2 的幂, 得到 n={n}")
    layers: List[Layer] = []
    for l in range(int(np.log2(n))):
        s = 1 << l
        layers.append([(offset + i, offset + i + s)
                       for i in range(n) if (i & s) == 0])
    return layers


def coupling_layer(n: int, offset: int = 0) -> Layer:
    """组合两个 n 比特半电路的耦合层: 门对 (i, i+n), i = 0..n-1.

    butterfly(2n) 的最后一层恰为 coupling_layer(n)@offset.
    """
    return [(offset + i, offset + i + n) for i in range(n)]


@dataclass
class CircuitSpec:
    """电路规格: 层结构 + 参数 + 可训练掩码 (层式训练的冻结标记).

    theta: 每层参数数组列表; trainable: 每层是否参与优化.
    compose / 层式生长全部通过本结构显式传递 (取代旧实现里按 (a,b) 门对
    查字典继承参数的隐式做法).
    """
    layers: List[Layer]
    theta: List[np.ndarray]
    trainable: List[bool] = field(default_factory=list)

    def __post_init__(self):
        if not self.trainable:
            self.trainable = [True] * len(self.layers)
        if len(self.layers) != len(self.theta) or len(self.layers) != len(self.trainable):
            raise ValueError("layers/theta/trainable 长度不一致")
        for lay, (pairs, th) in enumerate(zip(self.layers, self.theta)):
            if len(pairs) != len(th):
                raise ValueError(f"第 {lay} 层门数 {len(pairs)} != 参数数 {len(th)}")

    @property
    def n_gates(self) -> int:
        return sum(len(p) for p in self.layers)

    def trainable_layers(self) -> Sequence[int]:
        return [i for i, t in enumerate(self.trainable) if t]


def compose_butterfly(
    n_big: int,
    sub_params: Sequence[Sequence[np.ndarray]],
    offset: int = 0,
) -> CircuitSpec:
    """由两个 n_big/2 子电路参数组装 n_big 蝶形 CircuitSpec.

    sub_params: [params_A, params_B] (各自为半电路的层参数列表).
    新耦合层从 0 初始化并标记为唯一可训练层; 两个半电路全部冻结.
    """
    half = n_big // 2
    layers: List[Layer] = []
    theta: List[np.ndarray] = []
    trainable: List[bool] = []
    for src in (0, 1):
        sub_layers = butterfly_layers(half, offset + src * half)
        for lay in range(len(sub_layers)):
            layers.append(sub_layers[lay])
            theta.append(np.asarray(sub_params[src][lay], dtype=np.float64).copy())
            trainable.append(False)
    layers.append(coupling_layer(half, offset))
    theta.append(np.zeros(half, dtype=np.float64))
    trainable.append(True)
    return CircuitSpec(layers, theta, trainable)


def circuit_evaluations(n: int, scheme: str) -> int:
    """单个优化步 (单个样本) 的量子电路执行数 -- 论文表 1 口径.

    Parameters
    ----------
    n : 比特数 (2 的幂).
    scheme : "PS" (逐参数位移) 或 "PPS" (层式 + 并行位移).

    Notes
    -----
    论文表 1 (Table I):
        Qubits | Butterfly+PS | Butterfly+PPS
        8      | 48           | 12
        16     | 128          | 16
        32     | 320          | 20
        64     | 768          | 24

    PS : 式(6) 每参数 4 次位移求值 => 4 * (n/2) * log2(n).
    PPS: 式(7) 每层 4 次位移求值 (整层并行), 共 log2(n) 层 => 4 * log2(n).
    【口径说明】旧实现对 PPS 计了 3 (末层 Z/X/Y 三测量基的关联子捷径),
    与论文表 1 的 4*log2(n) 不一致; 本实现按论文口径计数, 测试断言
    与表 1 逐行相等. 本地模拟另有伴随法 (bfly.sim.adjoint_grads,
    与求值次数无关的精确等价), 不属于论文的硬件成本口径.
    """
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"n 须为 2 的幂, 得到 n={n}")
    n_layers = int(np.log2(n))
    if scheme == "PS":
        return 4 * (n // 2) * n_layers
    if scheme == "PPS":
        return 4 * n_layers
    raise ValueError(f"scheme 须为 'PS' 或 'PPS', 得到 {scheme!r}")


PAPER_TABLE_I = {8: (48, 12), 16: (128, 16), 32: (320, 20), 64: (768, 24)}
"""论文表 1 的逐行数字 (PS, PPS), 供测试与对标引用."""


__all__ = [
    "butterfly_layers", "coupling_layer", "CircuitSpec", "compose_butterfly",
    "circuit_evaluations", "PAPER_TABLE_I",
]
