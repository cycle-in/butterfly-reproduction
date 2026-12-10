"""bfly.tests.test_circuit -- 蝶形结构 / 组合性质 / 论文表1成本口径."""
from __future__ import annotations

import numpy as np

from bfly.circuit import (PAPER_TABLE_I, CircuitSpec, butterfly_layers,
                          compose_butterfly, coupling_layer,
                          circuit_evaluations)
from bfly.sim import State
from bfly.tests._framework import check

rng = np.random.default_rng(23)


def test_layout():
    layers = butterfly_layers(8)
    check("8q 蝶形层数 = 3", len(layers) == 3)
    check("每层门数 = n/2 = 4", all(len(p) == 4 for p in layers))
    check("参数总数 = 12 (论文 O(n log n))",
          sum(len(p) for p in layers) == 12)
    # 每层门不相交 (并行位移前提)
    disjoint = True
    for pairs in layers:
        used = [q for pair in pairs for q in pair]
        disjoint &= len(used) == len(set(used))
    check("每层门作用在不相交比特对 (对易前提)", disjoint)
    # 步长序列 1, 2, 4
    strides = [pairs[0][1] - pairs[0][0] for pairs in layers]
    check("层步长 = 1, 2, 4 (FFT 蝶形)", strides == [1, 2, 4])
    # 耦合层
    cl = coupling_layer(4)
    check("耦合层 = 4 个步长 4 的门", len(cl) == 4 and cl[0] == (0, 4))


def test_compose():
    n = 8
    layers8 = butterfly_layers(n)
    params8 = [rng.uniform(-1, 1, len(p)) for p in layers8]
    x8 = rng.uniform(0, 1, (n, 4))
    sim8 = State(n, 4)
    z_direct = sim8.forward(x8, layers8, params8)

    # 两个半电路 (与全电路前两层参数一致)
    half = 4
    layA = butterfly_layers(half)
    simA = State(half, 4)
    parA = [params8[0][:2], params8[1][:2]]
    zA = simA.forward(x8[:4], layA, parA)
    simB = State(half, 4)
    parB = [params8[0][2:], params8[1][2:]]
    zB = simB.forward(x8[4:], layB := butterfly_layers(half), parB)

    # compose: 冻结半电路 + 新耦合层 (= 全电路最后一层参数)
    spec = compose_butterfly(8, [parA, parB])
    check("compose 层数 = 2*log2(半)+1 = 5", len(spec.layers) == 5)
    check("compose 门数 = 12", spec.n_gates == 12)
    check("compose 只有耦合层可训练", spec.trainable == [False, False, False, False, True])
    z_comp = sim8.forward(x8, spec.layers, spec.theta)
    # 用全电路的耦合层参数替换 0 初始化
    spec.theta[4] = params8[2].copy()
    z_comp = sim8.forward(x8, spec.layers, spec.theta)
    check("组合性质: compose(带全电路耦合参数) == 直接 8q 模拟",
          np.allclose(z_direct, z_comp, atol=1e-12),
          f"max|diff|={np.abs(z_direct - z_comp).max():.2e}")
    # 耦合层 0 => 两个半电路直通
    spec.theta[4] = np.zeros(4)
    z2 = sim8.forward(x8, spec.layers, spec.theta)
    zc = np.concatenate([zA, zB], axis=0)
    check("compose(新耦合层=0) == 两个半电路直通",
          np.allclose(z2, zc, atol=1e-12))


def test_paper_table1():
    ok_ps = all(circuit_evaluations(n, "PS") == v[0] for n, v in PAPER_TABLE_I.items())
    ok_pps = all(circuit_evaluations(n, "PPS") == v[1] for n, v in PAPER_TABLE_I.items())
    check("论文表1 PS 列: 48/128/320/768", ok_ps)
    check("论文表1 PPS 列: 12/16/20/24 (旧实现误计 9/12/15/18, 已对齐论文口径)", ok_pps)
    print("    成本表 (PS, PPS):",
          {n: (circuit_evaluations(n, "PS"), circuit_evaluations(n, "PPS"))
           for n in PAPER_TABLE_I})


def main() -> int:
    test_layout()
    test_compose()
    test_paper_table1()
    from bfly.tests._framework import finish
    return finish("test_circuit")


if __name__ == "__main__":
    raise SystemExit(main())
