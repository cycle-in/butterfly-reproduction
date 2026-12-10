"""bfly.tests.test_sim -- 模拟器基本正确性: 魔态 / RY / RBS / 读出 / 关联子."""
from __future__ import annotations

import numpy as np

from bfly.sim import State
from bfly.tests._framework import check

rng = np.random.default_rng(7)


def test_magic_state():
    sim = State(8, 2)
    sim.prepare_magic()
    amps = sim.tensor.reshape(-1, 2)
    norm = np.linalg.norm(amps, axis=0)
    nz = int(np.count_nonzero(np.abs(amps[:, 0]) > 1e-12))
    check("魔态归一化", np.allclose(norm, 1.0))
    check("魔态非零振幅数 = 2^(n/4)", nz == 2 ** 2, f"nz={nz}")
    # 每块处于 (|0011>+|1100>)/sqrt2: 检查块 0 的边缘概率
    T = sim.tensor
    p0011 = (T[(0, 0, 1, 1)] ** 2).sum(axis=(0, 1, 2, 3))[0]
    p1100 = (T[(1, 1, 0, 0)] ** 2).sum(axis=(0, 1, 2, 3))[0]
    check("魔态块结构 P(0011)=P(1100)=1/2",
          np.isclose(p0011, 0.5) and np.isclose(p1100, 0.5),
          f"P={p0011:.3f}/{p1100:.3f}")


def test_rbs_gate():
    sim = State(4, 3)
    sim.tensor[...] = rng.normal(size=sim.tensor.shape)
    sim.tensor /= np.linalg.norm(
        sim.tensor.reshape(-1, sim.batch), axis=0)
    psi0 = sim.tensor.copy()
    th = 0.7
    sim.apply_rbs(1, 3, th)
    # 手工对拍: 提取比特 (1,3) 的 (01,10) 块
    T = np.moveaxis(psi0, [1, 3], [0, 1])
    u, v = T[0, 1].copy(), T[1, 0].copy()
    T[0, 1] = np.cos(th) * u - np.sin(th) * v
    T[1, 0] = np.sin(th) * u + np.cos(th) * v
    # T 是 psi0 的转轴视图, 就地写入后应与 sim.tensor 逐元素一致
    check("RBS 门作用与手工对拍一致", np.allclose(sim.tensor, psi0))
    # 汉明重量守恒: 魔态经随机 RBS 后权重 2 的概率仍为 1
    sim2 = State(4, 2)
    sim2.prepare_magic()
    for _ in range(5):
        a, b = rng.choice(4, size=2, replace=False)
        sim2.apply_rbs(int(a), int(b), rng.uniform(-np.pi, np.pi))
    probs = sim2.tensor.reshape(-1, sim2.batch) ** 2
    wt = np.array([bin(i).count("1") for i in range(16)])
    p_w2 = probs[(wt == 2)].sum(axis=0)
    check("RBS 汉明重量守恒 (P(权重2)=1)", np.allclose(p_w2, 1.0))


def test_readouts():
    # <Z>: 已知态 |0> 与 |1>
    sim = State(4, 1)
    sim.tensor[0, 0, 0, 0, 0] = 1.0
    z = sim.readout_z()
    check("<Z> = +1 (|0...0>)", np.allclose(z[:, 0], 1.0))
    sim.tensor[...] = 0.0
    sim.tensor[1, 1, 1, 1, 0] = 1.0
    z = sim.readout_z()
    check("<Z> = -1 (|1...1>)", np.allclose(z[:, 0], -1.0))
    # <X>: (|0>+|1>)/sqrt2 => <X>=1, <Z>=0
    sim.tensor[...] = 0.0
    sim.tensor[0, 0, 0, 0, 0] = np.sqrt(0.5)
    sim.tensor[1, 0, 0, 0, 0] = np.sqrt(0.5)
    xz = sim.readout_xz()
    check("<X>=1, <Z>=0 (叠加态)",
          np.isclose(xz[0, 0, 0], 1.0) and np.isclose(xz[0, 1, 0], 0.0))
    # pair_xx_yy: |phi+> 型关联
    sim.tensor[...] = 0.0
    # 比特 0,1 处于 (|00>+|11>)/sqrt2 (|phi+>) => <XX>=1, <YY>=-1, <ZZ>=1
    # 公式: <XX> = 2*(psi01*psi10 + psi00*psi11) = 2*(0 + 1/2) = 1
    #       <YY> = 2*(psi01*psi10 - psi00*psi11) = 2*(0 - 1/2) = -1
    a = np.sqrt(0.5)
    sim.tensor[0, 0, 0, 0, 0] = a
    sim.tensor[1, 1, 0, 0, 0] = a
    xx, yy = sim.pair_xx_yy(0, 1)
    check("<XX>=1, <YY>=-1 (|phi+> Bell 态)",
          np.isclose(xx[0], 1.0) and np.isclose(yy[0], -1.0),
          f"xx={xx[0]:.3f} yy={yy[0]:.3f}")


def main() -> int:
    test_magic_state()
    test_rbs_gate()
    test_readouts()
    from bfly.tests._framework import finish
    return finish("test_sim")


if __name__ == "__main__":
    raise SystemExit(main())
