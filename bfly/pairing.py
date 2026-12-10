"""bfly.pairing -- 配对代数: 耦合层读出/梯度的精确 2 比特计算.

依据 (论文 II.2 组合性质的推论):
    耦合层是电路的最后一层, 且门作用在不相交比特对上. 因此对耦合层
    门 (a, b), 输出态上仅有 <Z_a>, <Z_b> 及其对该门角度的导数非平凡,
    且只依赖该门两端比特的【输入约化密度矩阵】与门角度
    (其他门与 Z_i / X_aX_b / Y_aY_b 对易, 不干扰该对比特).

=> 32 比特组合电路的全部 <Z_i> 读出无需 2^32 维态矢量:
   两个 16 比特半电路各自给出单比特约化态 (<X>, <Z>),
   再对 16 个耦合门逐个做 4x4 矩阵运算即可, 结果是【精确】的.
   (论文用 MPS 键维数 32 近似训练 32 比特; 本实现在该结构下精确.)

符号约定: 4x4 基序 |q_a q_b> = |00>, |01>, |10>, |11>, q_a 为 0 号比特
(高位/最左), 与 bfly.sim 的张量轴约定一致.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------- 4x4 矩阵
RBS_MAT_CACHE: dict = {}


def rbs_mat(theta: float) -> np.ndarray:
    """RBS(theta) 的 4x4 矩阵 [论文式(4)]; theta 为 Python float."""
    key = round(float(theta), 12)
    M = RBS_MAT_CACHE.get(key)
    if M is None:
        c, s = np.cos(key), np.sin(key)
        M = np.array([[1, 0, 0, 0],
                      [0, c, -s, 0],
                      [0, s, c, 0],
                      [0, 0, 0, 1]], dtype=np.float64)
        RBS_MAT_CACHE[key] = M
    return M


_X = np.array([[0, 1], [1, 0]], dtype=np.float64)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.array([[1, 0], [0, -1]], dtype=np.float64)
_XX4 = np.kron(_X, _X)
_YY4 = np.kron(_Y, _Y).real
_ZA4 = np.kron(_Z, np.eye(2))
_ZB4 = np.kron(np.eye(2), _Z)


def rho_from_xz(x_val, z_val) -> np.ndarray:
    """实约化态 rho = (I + x*X + z*Z)/2.

    x_val/z_val 形状 (...), 返回 (..., 2, 2); 支持批量.
    (实振幅电路 => <Y> = 0, 约化态由 <X>, <Z> 完全决定.)
    """
    x_val = np.asarray(x_val, dtype=np.float64)
    z_val = np.asarray(z_val, dtype=np.float64)
    batch_shape = np.broadcast(x_val, z_val).shape
    rho = 0.5 * (np.eye(2)
                 + np.multiply.outer(x_val, _X).reshape(batch_shape + (2, 2))
                 + np.multiply.outer(z_val, _Z).reshape(batch_shape + (2, 2)))
    return rho


def pair_evolve(rho_a: np.ndarray, rho_b: np.ndarray, theta) -> np.ndarray:
    """配对演化: 输入两端约化态 -> RBS(theta) 后的 2 比特约化态 (..., 4, 4).

    两种干净入口:
      * 标量: rho_a/rho_b (2, 2), theta 标量 -> 返回 (4, 4);
      * 批量: rho_a/rho_b (B, 2, 2), theta (B,) -> 返回 (B, 4, 4).

    联合输入态 = rho_a (x) rho_b (精确条件: 该门在耦合层, 其余门与两端
    可观测量对易 => 两比特无关联项).
    """
    theta = np.asarray(theta, dtype=np.float64)
    if rho_a.ndim == 2 and rho_b.ndim == 2 and theta.ndim == 0:
        R = rbs_mat(float(theta))
        return R @ np.kron(rho_a, rho_b) @ R.T
    if rho_a.ndim == 3 and rho_b.ndim == 3 and theta.ndim == 1:
        B = rho_a.shape[0]
        if rho_b.shape[0] != B or theta.shape[0] != B:
            raise ValueError("批量配对演化要求 rho_a/rho_b/theta 批维一致")
        rho = np.einsum("bij,bkl->bikjl", rho_a, rho_b).reshape(B, 4, 4)
        R = np.zeros((B, 4, 4))
        R[:, 0, 0] = 1.0
        R[:, 3, 3] = 1.0
        R[:, 1, 1] = np.cos(theta)
        R[:, 2, 2] = np.cos(theta)
        R[:, 1, 2] = -np.sin(theta)
        R[:, 2, 1] = np.sin(theta)
        return R @ rho @ np.swapaxes(R, -1, -2)
    raise ValueError(
        "pair_evolve 支持 (2,2)+标量 或 (B,2,2)+(B,), 得到 "
        f"{rho_a.shape} / {rho_b.shape} / {theta.shape}")


def pair_readouts(sigma: np.ndarray) -> Tuple[np.ndarray, ...]:
    """2 比特约化态 (..., 4, 4) -> (<Z_a>, <Z_b>, <X_aX_b>, <Y_aY_b>), 各 (...).

    Tr(sigma @ O) = <O>_sigma (sigma 厄米实, 迹在末两轴).
    """
    za = np.trace(sigma @ _ZA4, axis1=-2, axis2=-1)
    zb = np.trace(sigma @ _ZB4, axis1=-2, axis2=-1)
    xx = np.trace(sigma @ _XX4, axis1=-2, axis2=-1)
    yy = np.trace(sigma @ _YY4, axis1=-2, axis2=-1)
    return za, zb, xx, yy


# ---------------------------------------------------------------- 组合读出
def _gather_pair_states(
    half_xz: Sequence[np.ndarray],
    coupling_pairs: Sequence[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """提取每个耦合门两端的批量约化态与角度广播工具.

    返回 (rho_a (n_g, B, 2, 2), rho_b (n_g, B, 2, 2), b 局部索引 (n_g,)).
    """
    xzA, xzB = half_xz
    m = xzA.shape[0]
    a_idx = np.array([p[0] for p in coupling_pairs])
    b_idx = np.array([p[1] - m for p in coupling_pairs])
    rho_a = rho_from_xz(xzA[a_idx, 0, :], xzA[a_idx, 1, :])   # (n_g, B, 2, 2)
    rho_b = rho_from_xz(xzB[b_idx, 0, :], xzB[b_idx, 1, :])
    return rho_a, rho_b, b_idx


def _broadcast_theta(theta, n_g: int, B: int) -> np.ndarray:
    th = np.asarray(theta, dtype=np.float64)
    if th.ndim == 1:
        th = np.broadcast_to(th[:, None], (n_g, B))
    if th.shape != (n_g, B):
        raise ValueError(f"coupling_theta 形状 {th.shape} != {(n_g, B)}")
    return th


def composed_forward(
    half_xz: Sequence[np.ndarray],
    coupling_pairs: Sequence[Tuple[int, int]],
    coupling_theta,
) -> np.ndarray:
    """两半电路单比特读出 -> 组合电路全部 <Z_i> (精确).

    Parameters
    ----------
    half_xz : [xz_A, xz_B], 各 (m, 2, B) 的 (<X>, <Z>).
    coupling_pairs : [(a, b), ...], a 属半 A (局部 0..m-1), b = a + m 属半 B.
    coupling_theta : (n_gates,) 标量参数或 (n_gates, B) 逐样本角度.

    返回 (2m, B) 的 <Z_i> (全局比特顺序 0..2m-1).
    """
    xzA, xzB = half_xz
    m, _, B = xzA.shape
    n_g = len(coupling_pairs)
    th = _broadcast_theta(coupling_theta, n_g, B)
    rho_a, rho_b, _ = _gather_pair_states(half_xz, coupling_pairs)
    out = np.empty((2 * m, B))
    for g in range(n_g):
        # rho_a[g], rho_b[g]: (B, 2, 2); theta (B,)
        sig = pair_evolve(rho_a[g], rho_b[g], th[g])    # (B, 4, 4)
        za, zb, _, _ = pair_readouts(sig)
        a, b = coupling_pairs[g]
        out[a] = za
        out[b] = zb
    return out


def composed_coupling_grads(
    half_xz: Sequence[np.ndarray],
    coupling_pairs: Sequence[Tuple[int, int]],
    coupling_theta,
) -> np.ndarray:
    """耦合层全部参数的精确梯度 (配对代数).

    d<Z_a>/dtheta_g = -(<XX> + <YY>), d<Z_b>/dtheta_g = +(<XX> + <YY>).
    返回 (n_gates, B) 的 g_g: d<Z_a>/dtheta_g = g_g (b 比特取反号).
    """
    xzA, xzB = half_xz
    m, _, B = xzA.shape
    n_g = len(coupling_pairs)
    th = _broadcast_theta(coupling_theta, n_g, B)
    rho_a, rho_b, _ = _gather_pair_states(half_xz, coupling_pairs)
    grads = np.empty((n_g, B))
    for g in range(n_g):
        sig = pair_evolve(rho_a[g], rho_b[g], th[g])
        _, _, xx, yy = pair_readouts(sig)
        grads[g] = -(xx + yy)
    return grads


__all__ = [
    "rbs_mat", "rho_from_xz", "pair_evolve", "pair_readouts",
    "composed_forward", "composed_coupling_grads",
]
