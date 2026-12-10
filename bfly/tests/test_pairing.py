"""bfly.tests.test_pairing -- 配对代数 vs 直接态矢量模拟 (组合电路精确性)."""
from __future__ import annotations

import numpy as np

from bfly.circuit import butterfly_layers, coupling_layer
from bfly.pairing import (composed_coupling_grads, composed_forward,
                          pair_evolve, pair_readouts, rho_from_xz)
from bfly.sim import State
from bfly.tests._framework import check

rng = np.random.default_rng(31)


def test_pair_evolve_scalar():
    """rho_from_xz + pair_evolve: 对已知输入核对 <Z> 读出."""
    # 输入两端都是 |0> (x=0, z=1): RBS(任意) 不改变 |00> => <Z_a>=<Z_b>=1
    rho_a = rho_from_xz(0.0, 1.0)
    rho_b = rho_from_xz(0.0, 1.0)
    sig = pair_evolve(rho_a, rho_b, 0.9)
    za, zb, xx, yy = pair_readouts(sig)
    check("pair_evolve: |0>(x)|0> 经 RBS 不变",
          np.isclose(za, 1.0) and np.isclose(zb, 1.0))
    # 输入 (|0>+|1>)/sqrt2 x |0>: <XX>+<YY> 与 4*psi01*psi10 通路一致
    rho_a = rho_from_xz(1.0, 0.0)
    rho_b = rho_from_xz(0.0, 1.0)
    sig = pair_evolve(rho_a, rho_b, 0.5)
    za, zb, xx, yy = pair_readouts(sig)
    # 直接构造 4 维态对拍: q_a 在叠加, q_b 在 |0> => 非零分量 |00>(idx 0) 与 |10>(idx 2)
    # RBS(θ) 只混 |01>(idx 1) 与 |10>(idx 2) => |10> 分量被旋入 |01>
    # 解析: <Z_a> = sin^2(theta)
    psi = np.zeros(4)
    psi[0] = np.sqrt(0.5)
    psi[2] = np.sqrt(0.5)
    R = np.array([[1, 0, 0, 0],
                  [0, np.cos(0.5), -np.sin(0.5), 0],
                  [0, np.sin(0.5), np.cos(0.5), 0],
                  [0, 0, 0, 1]])
    psi_out = R @ psi
    za_ref = psi_out[0] ** 2 + psi_out[1] ** 2 - psi_out[2] ** 2 - psi_out[3] ** 2
    check("pair_evolve: 叠加输入 <Z_a> 与 4 维直算一致",
          np.isclose(za, za_ref) and np.isclose(za, np.sin(0.5) ** 2),
          f"{za:.6f} vs {za_ref:.6f} (解析 sin^2(0.5)={np.sin(0.5)**2:.6f})")


def test_composed_forward():
    """组合电路: 配对代数 == 直接 8 比特模拟 (全部 <Z_i>)."""
    n, half, B = 8, 4, 5
    layers8 = butterfly_layers(n)
    params8 = [rng.uniform(-1, 1, len(p)) for p in layers8]
    x8 = rng.uniform(0, 1, (n, B))
    sim8 = State(n, B)
    z_direct = sim8.forward(x8, layers8, params8)

    simA = State(half, B)
    simB = State(half, B)
    parA = [params8[0][:2], params8[1][:2]]
    parB = [params8[0][2:], params8[1][2:]]
    simA.forward(x8[:half], butterfly_layers(half), parA)
    xzA = simA.readout_xz()
    simB.forward(x8[half:], butterfly_layers(half), parB)
    xzB = simB.readout_xz()
    coupling = coupling_layer(half)
    th_c = params8[2]
    z_pair = composed_forward([xzA, xzB], coupling, th_c)
    check("配对代数 == 直接模拟 (组合电路 <Z>)",
          np.allclose(z_direct, z_pair, atol=1e-10),
          f"max|diff|={np.abs(z_direct - z_pair).max():.2e}")

    # 逐样本耦合角度 (B 维) 也精确
    th_b = rng.uniform(-1, 1, (half, B))
    z_pair_b = composed_forward([xzA, xzB], coupling, th_b)
    # 直接模拟对照: 每列用各自的耦合参数
    ok = True
    worst = 0.0
    for col in range(B):
        pcol = [p.copy() for p in params8]
        pcol[2] = th_b[:, col]
        zcol = sim8.forward(x8, layers8, pcol)[:, col]
        d = float(np.abs(zcol - z_pair_b[:, col]).max())
        worst = max(worst, d)
        ok &= d < 1e-10
    check("配对代数 (逐样本角度) == 直接模拟", ok, f"max|diff|={worst:.2e}")

    # 耦合梯度: 配对代数 == 有限差分
    grads_pair = composed_coupling_grads([xzA, xzB], coupling, th_c)
    gidx = 2
    a, b = coupling[gidx]
    eps = 1e-6
    pp = [p.copy() for p in params8]
    pp[2][gidx] += eps
    pm = [p.copy() for p in params8]
    pm[2][gidx] -= eps
    fd = (sim8.forward(x8, layers8, pp) - sim8.forward(x8, layers8, pm)) / (2 * eps)
    check("耦合梯度: 配对代数 == 有限差分 (<Z_a>)",
          np.allclose(grads_pair[gidx], fd[a], atol=1e-6),
          f"max|diff|={np.abs(grads_pair[gidx] - fd[a]).max():.2e}")
    check("耦合梯度: <Z_b> 反号",
          np.allclose(-grads_pair[gidx], fd[b], atol=1e-6))


def main() -> int:
    test_pair_evolve_scalar()
    test_composed_forward()
    from bfly.tests._framework import finish
    return finish("test_pairing")


if __name__ == "__main__":
    raise SystemExit(main())
