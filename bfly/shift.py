"""bfly.shift -- 论文式(6)(7) 参数偏移规则与输入位移规则.

式(6) (单参数):
    df/dtheta_i = [f(theta_i + pi/4) - f(theta_i - pi/4)]
                  - (sqrt(2)-1)/2 * [f(theta_i + pi/2) - f(theta_i - pi/2)]

依据: RBS 生成元 G = (Y_a X_b - X_a Y_b)/2 的本征值为 {0, 0, +2, -2}
(作用在 |01>, |10> 张成的子空间), 谱的非零间隔 2 与 4 => 双频规则
位移 pi/4 与 pi/2 (标准参数偏移理论对谱 {0, +-r} 的推论).

式(7) (整层并行): 层内门作用在不相交比特对 => 生成元互相对易,
所有 theta 同时 +- pi/4 / +- pi/2, 每层 4 次电路求值即可恢复整层梯度
(论文表1 "Butterfly+PPS" 口径: 4 * log2(n)).

输入位移规则: 见 bfly.angles 模块文档 (x +- 1/4).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from bfly.angles import (DATA_ANGLE_FACTOR, INPUT_SHIFT, RBS_SECOND_COEFF,
                         RBS_SHIFT_LARGE, RBS_SHIFT_SMALL)


def rbs_shift_grad(
    f_plus: np.ndarray,
    f_minus: np.ndarray,
    f_plus2: np.ndarray,
    f_minus2: np.ndarray,
) -> np.ndarray:
    """论文式(6): 由四次位移求值计算 d f / d theta.

    Parameters
    ----------
    f_plus, f_minus : f(theta + pi/4), f(theta - pi/4) 的求值结果.
    f_plus2, f_minus2 : f(theta + pi/2), f(theta - pi/2) 的求值结果.

    返回值可为任意形状 (标量 / (n,) / (n, B) 逐样本), 广播按元素进行.
    """
    return (f_plus - f_minus) - RBS_SECOND_COEFF * (f_plus2 - f_minus2)


def shifted_theta(
    params: list[np.ndarray],
    layer: int,
    gate: int,
    delta: float,
) -> list[np.ndarray]:
    """返回 theta 的浅拷贝列表, 其中第 layer 层第 gate 个参数加上 delta.

    供"逐参数位移"的求值函数使用; 不修改原参数.
    """
    out = [p.copy() for p in params]
    out[layer][gate] = out[layer][gate] + delta
    return out


def shifted_layer(
    params: list[np.ndarray],
    layer: int,
    delta: float,
) -> list[np.ndarray]:
    """式(7) 整层并行位移: 第 layer 层全部参数同时 +delta.

    层内生成元对易 => 位移后的输出仍可分离出各参数的梯度
    (硬件上通过对角化梯度可观测量实现; 本地模拟用等价的伴随法).
    """
    out = [p.copy() for p in params]
    out[layer] = out[layer] + delta
    return out


def input_shift_grad(
    f: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    k: int,
) -> np.ndarray:
    """输入位移规则: d f / dx_k = pi * [f(x_k + 1/4) - f(x_k - 1/4)].

    f 接收 (n, B) 特征矩阵返回同形状结果; k 为特征下标.
    角度推导见 bfly.angles (phi = 2 pi x, 位移 pi/2).
    """
    xp = x.copy()
    xm = x.copy()
    xp[k] += INPUT_SHIFT
    xm[k] -= INPUT_SHIFT
    return np.pi * (f(xp) - f(xm))


def data_angle(x: np.ndarray) -> np.ndarray:
    """x (n, B) -> 编码角 phi = 2 pi x (n, B)."""
    return DATA_ANGLE_FACTOR * x


__all__ = [
    "rbs_shift_grad", "shifted_theta", "shifted_layer",
    "input_shift_grad", "data_angle",
]
