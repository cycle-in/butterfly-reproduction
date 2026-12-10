"""bfly.tests.test_grad -- 梯度四向对拍 (核心测试).

伴随法 (bfly.sim.adjoint_grads) / 论文式(6) 参数偏移 / 有限差分 /
末层关联子公式, 四种方法在随机电路上逐参数对拍到机器精度.
任何一处不一致 = 内核数值错误, 禁止进入训练.
"""
from __future__ import annotations

import numpy as np

from bfly.circuit import butterfly_layers, coupling_layer, compose_butterfly
from bfly.pairing import composed_coupling_grads, composed_forward
from bfly.shift import rbs_shift_grad, shifted_theta
from bfly.sim import State
from bfly.tests._framework import check

rng = np.random.default_rng(11)


def _random_circuit(n: int, B: int):
    layers = butterfly_layers(n)
    params = [rng.uniform(-1.5, 1.5, len(p)) for p in layers]
    x = rng.uniform(0.05, 0.95, (n, B))
    return layers, params, x


def test_shift_vs_fd():
    """论文式(6) == 有限差分 (所有层的抽查参数)."""
    n, B = 8, 4
    layers, params, x = _random_circuit(n, B)
    sim = State(n, B)

    def fwd(th):
        return sim.forward(x, layers, th)

    eps = 1e-6
    ok, worst = True, 0.0
    for lay in (0, 1, 2):
        for j in range(len(layers[lay])):
            fp = fwd(shifted_theta(params, lay, j, np.pi / 4))
            fm = fwd(shifted_theta(params, lay, j, -np.pi / 4))
            fp2 = fwd(shifted_theta(params, lay, j, np.pi / 2))
            fm2 = fwd(shifted_theta(params, lay, j, -np.pi / 2))
            g6 = rbs_shift_grad(fp, fm, fp2, fm2)
            pp = [p.copy() for p in params]
            pp[lay][j] += eps
            pm = [p.copy() for p in params]
            pm[lay][j] -= eps
            fd = (fwd(pp) - fwd(pm)) / (2 * eps)
            d = float(np.abs(g6 - fd).max())
            worst = max(worst, d)
            if d > 1e-8:
                ok = False
    check("式(6) 参数偏移 == 有限差分 (抽查全部层)", ok, f"max|diff|={worst:.2e}")


def test_correlator_last_layer():
    """末层关联子公式 == 有限差分 (PPS 的末层精确等价形式)."""
    n, B = 4, 5
    layers, params, x = _random_circuit(n, B)
    sim = State(n, B)
    g = 1
    a, b = layers[-1][g]
    eps = 1e-6
    pp = [p.copy() for p in params]
    pp[-1][g] += eps
    pm = [p.copy() for p in params]
    pm[-1][g] -= eps
    fd = (sim.forward(x, layers, pp) - sim.forward(x, layers, pm)) / (2 * eps)
    # 在当前输出态上计算关联子
    sim.forward(x, layers, params)
    xx, yy = sim.pair_xx_yy(a, b)
    grad_a = -(xx + yy)
    check("末层关联子 == 有限差分 (<Z_a>)",
          np.allclose(grad_a, fd[a], atol=1e-6),
          f"max|diff|={np.abs(grad_a - fd[a]).max():.2e}")
    check("末层关联子 == 有限差分 (<Z_b>, 反号)",
          np.allclose(-grad_a, fd[b], atol=1e-6))
    others = np.delete(fd, [a, b], axis=0)
    check("末层梯度只影响门两端比特 (汉明重量守恒)",
          np.allclose(others, 0.0, atol=1e-9))


def test_adjoint_input_shift():
    """输入位移规则独立测试: d f/dx_k = pi [f(x+1/4) - f(x-1/4)] vs 有限差分."""
    n, B = 8, 3
    layers, params, x = _random_circuit(n, B)
    sim = State(n, B)
    eps = 1e-7
    ok, worst = True, 0.0
    for k in (0, 3, 7):
        xp = x.copy()
        xm = x.copy()
        xp[k] += 0.25
        xm[k] -= 0.25
        xpe = x.copy()
        xme = x.copy()
        xpe[k] += eps
        xme[k] -= eps
        shift = np.pi * (sim.forward(xp, layers, params) - sim.forward(xm, layers, params))
        fd = (sim.forward(xpe, layers, params) - sim.forward(xme, layers, params)) / (2 * eps)
        d = float(np.abs(shift - fd).max())
        worst = max(worst, d)
        if d > 1e-5:
            ok = False
    check("输入位移规则 == 有限差分 (抽查 3 个输入)", ok, f"max|diff|={worst:.2e}")


# 伴随梯度主对拍 (theta 全参数 + 输入位移) -- 干净闭包版
def test_adjoint_vs_shift_main():
    n, B = 8, 3
    layers, params, x = _random_circuit(n, B)
    dz = rng.normal(0, 1, (n, B))
    sim = State(n, B)
    grads_adj, dx_adj = sim.adjoint_grads(x, layers, params, dz)

    sim2 = State(n, B)

    def fwd(th):
        return sim2.forward(x, layers, th)

    def fwd_x(x_new):
        return sim2.forward(x_new, layers, params)

    ok, worst = True, 0.0
    for lay in range(len(layers)):
        for j in range(len(layers[lay])):
            fp = fwd(shifted_theta(params, lay, j, np.pi / 4))
            fm = fwd(shifted_theta(params, lay, j, -np.pi / 4))
            fp2 = fwd(shifted_theta(params, lay, j, np.pi / 2))
            fm2 = fwd(shifted_theta(params, lay, j, -np.pi / 2))
            g6 = rbs_shift_grad(fp, fm, fp2, fm2)
            ref = float(np.sum(dz * g6))
            d = abs(grads_adj[lay][j] - ref)
            worst = max(worst, d)
            if d > 1e-8:
                ok = False
    check("伴随梯度 == 式(6) 位移 (全部 12 个参数)", ok, f"最大偏差 {worst:.2e}")

    ok, worst = True, 0.0
    for k in range(n):
        xp = x.copy()
        xm = x.copy()
        xp[k] += 0.25
        xm[k] -= 0.25
        ref = float(np.pi * np.sum(dz * (fwd_x(xp) - fwd_x(xm))))
        d = abs(float(dx_adj[k].sum()) - ref)
        worst = max(worst, d)
        if d > 1e-7:
            ok = False
    check("伴随输入梯度 == 输入位移规则 (全部 8 个输入)", ok, f"最大偏差 {worst:.2e}")


def main() -> int:
    test_shift_vs_fd()
    test_correlator_last_layer()
    test_adjoint_input_shift()
    test_adjoint_vs_shift_main()
    from bfly.tests._framework import finish
    return finish("test_grad")


if __name__ == "__main__":
    raise SystemExit(main())
