"""bfly.tests.test_decompose -- RBS 2-CNOT 硬件分解验证."""
from __future__ import annotations

from bfly.decompose import rebuild_matrix, rbs_decompose, verify_decomposition
from bfly.pairing import rbs_mat
from bfly.tests._framework import check


def main() -> int:
    worst = verify_decomposition(13)
    check("RBS 2-CNOT 分解在 13 个 theta 上精确 (误差<1e-10)", worst < 1e-10,
          f"最大误差 {worst:.2e}")
    # 缓存一致性: 同一 theta 二次调用返回同一结果
    s1 = rbs_decompose(0.7)
    s2 = rbs_decompose(0.7)
    check("分解结果缓存一致", s1 is s2)
    check("门序列重乘 == RBS 矩阵 (0.7)",
          abs(float(abs(rebuild_matrix(s1) - rbs_mat(0.7)).max())) < 1e-10)
    from bfly.tests._framework import finish
    return finish("test_decompose")


if __name__ == "__main__":
    raise SystemExit(main())
