"""bfly.decompose -- RBS -> 2 CNOT + 单比特旋转 的精确硬件分解.

本源悟空原生门集为 RPhi / CZ(CNOT), 无原生 RBS. 分解模板:

    RBS(a, b, theta) = R2 . CNOT(a->b) . R1 . CNOT(a->b) . R0,

其中 Rk = 两个比特上各自独立的一般单比特门 RZ(a) RY(b) RZ(c)
(悟空的 RPhi 可直接实现 RZ).

实现方式: 对 18 个 ZYZ 角度参数做数值最小二乘求解 (scipy), 求解后
严格自检 |U - RBS(theta)| < 1e-10, 不过关抛异常 (不允许静默近似);
结果按 theta 缓存. 每个新 theta 首次求解约 0.1-1 秒.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.optimize import least_squares

from bfly.pairing import rbs_mat

GateSeq = List[Tuple[str, int, float]]

_DEC_CACHE: dict = {}
_DEC_TOL = 1e-10


def _cnot(ctrl: int, targ: int) -> np.ndarray:
    """4x4 CNOT, 基序 |q_a q_b> = |00>,|01>,|10>,|11> (q_a 为 0 号比特).

    _cnot(0, 1): q_a 控制 -> 交换 |10> <-> |11>;
    _cnot(1, 0): q_b 控制 -> 交换 |01> <-> |11>.
    """
    M = np.eye(4)
    if (ctrl, targ) == (0, 1):
        M[[2, 3]] = M[[3, 2]]
    elif (ctrl, targ) == (1, 0):
        M[[1, 3]] = M[[3, 1]]
    else:
        raise ValueError(f"非法 CNOT 参数 ({ctrl}, {targ})")
    return M


def _ry_on(q: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle / 2.0), np.sin(angle / 2.0)
    R = np.array([[c, -s], [s, c]])
    return np.kron(R, np.eye(2)) if q == 0 else np.kron(np.eye(2), R)


def _rz_on(q: int, angle: float) -> np.ndarray:
    z = np.array([[np.exp(-0.5j * angle), 0], [0, np.exp(0.5j * angle)]])
    return np.kron(z, np.eye(2)) if q == 0 else np.kron(np.eye(2), z)


def _uzyz(p) -> np.ndarray:
    """单比特门 RZ(a) RY(b) RZ(c), p = (a, b, c)."""
    a, b, c = float(p[0]), float(p[1]), float(p[2])
    rz_a = np.array([[np.exp(-0.5j * a), 0], [0, np.exp(0.5j * a)]])
    rz_c = np.array([[np.exp(-0.5j * c), 0], [0, np.exp(0.5j * c)]])
    cs, sn = np.cos(b / 2.0), np.sin(b / 2.0)
    ry = np.array([[cs, -sn], [sn, cs]])
    return rz_a @ ry @ rz_c


def _slot(p) -> np.ndarray:
    """槽位层: 两个比特上独立的一般单比特门张量积, p = 6 个角 (a1b1c1 a2b2c2)."""
    return np.kron(_uzyz(p[:3]), _uzyz(p[3:]))


def _template(ang: np.ndarray) -> np.ndarray:
    """分解模板矩阵: R2 . CNOT . R1 . CNOT . R0 (矩阵左乘 = 电路后作用)."""
    M = np.eye(4)
    for k in range(3):
        M = _slot(ang[6 * k:6 * k + 6]) @ M
        if k < 2:
            M = _cnot(0, 1) @ M
    return M


def _gate_seq(ang: np.ndarray) -> GateSeq:
    """把 18 个求解角展开成门序列 (电路作用顺序, ZYZ 逆序展开)."""
    seq: GateSeq = []
    for k in range(3):
        angles = ang[6 * k:6 * k + 6]
        for q in (0, 1):
            a, b, c = angles[3 * q:3 * q + 3]
            # u = RZ(a) RY(b) RZ(c): 电路里先作用 RZ(c), 再 RY(b), 再 RZ(a)
            seq.append(("RZ", q, float(c)))
            seq.append(("RY", q, float(b)))
            seq.append(("RZ", q, float(a)))
        if k < 2:
            seq.append(("CNOT", 0, float("nan")))   # 第三元占位, 控制位 0->1
    return seq


def rebuild_matrix(seq: GateSeq) -> np.ndarray:
    """按门序列重乘矩阵 (自检/测试用)."""
    M = np.eye(4)
    for g, q, ang in seq:
        if g == "CNOT":
            M = _cnot(0, 1) @ M
        elif g == "RZ":
            M = _rz_on(q, ang) @ M
        elif g == "RY":
            M = _ry_on(q, ang) @ M
        else:
            raise ValueError(f"未知门类型 {g!r}")
    return M


def rbs_decompose(theta: float) -> GateSeq:
    """RBS(theta) 的精确 2-CNOT 分解 (数值求解 + 严格自检 + 缓存).

    返回门序列 [('RZ', q, ang) / ('RY', q, ang) / ('CNOT', 0, nan)].
    求解失败或自检不过 => RuntimeError (绝不静默返回近似).
    """
    import zlib
    key = round(float(theta), 12)
    if key in _DEC_CACHE:
        return _DEC_CACHE[key]

    target = rbs_mat(key)

    def residual(ang: np.ndarray) -> np.ndarray:
        return (_template(ang) - target).ravel().view(np.float64)

    rng = np.random.default_rng(zlib.crc32(np.float64(key).tobytes()) & 0x7FFFFFFF)
    best = None
    starts = [np.zeros(18)]
    starts += [rng.uniform(-np.pi, np.pi, 18) for _ in range(40)]
    starts += [None]  # 占位: 已缓存解作为起点 (首次运行为空则跳过)
    for x0 in starts:
        if x0 is None:
            continue
        r = least_squares(residual, x0)
        if best is None or r.cost < best.cost:
            best = r
            if best.cost < 1e-24:
                break
    if best is None or not best.cost < 1e-20:
        cost = best.cost if best is not None else float("inf")
        raise RuntimeError(
            f"RBS({theta}) 2-CNOT 分解求解失败, 残差平方 = {cost:.2e}")

    seq = _gate_seq(best.x)
    chk = rebuild_matrix(seq)
    if not np.allclose(chk, target, atol=_DEC_TOL):
        err = float(np.abs(chk - target).max())
        raise RuntimeError(f"RBS({theta}) 分解自检失败, 最大误差 {err:.2e}")
    _DEC_CACHE[key] = seq
    return seq


def verify_decomposition(n_grid: int = 13) -> float:
    """对 [-pi, pi] 上 n_grid 个 theta 验证分解精确性, 返回最大误差 (供测试)."""
    worst = 0.0
    for th in np.linspace(-np.pi, np.pi, n_grid):
        seq = rbs_decompose(float(th))
        worst = max(worst, float(np.abs(rebuild_matrix(seq) - rbs_mat(th)).max()))
    return worst


__all__ = ["rbs_decompose", "verify_decomposition", "rebuild_matrix",
           "GateSeq"]
