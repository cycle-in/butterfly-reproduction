"""bfly.tests.run_all -- 全部单元测试入口.

运行 (工作区根目录): python -m bfly.tests.run_all
"""
from __future__ import annotations

import sys

from bfly.tests import test_circuit, test_grad, test_pairing, test_sim
from bfly.tests._framework import FAILURES


def main() -> int:
    print("[bfly] test_sim")
    rc = test_sim.main()
    print("\n[bfly] test_grad")
    rc |= test_grad.main()
    print("\n[bfly] test_circuit")
    rc |= test_circuit.main()
    print("\n[bfly] test_pairing")
    rc |= test_pairing.main()
    print("\n[bfly] test_decompose")
    from bfly.tests import test_decompose
    rc |= test_decompose.main()
    print("\n======== 全部测试汇总 ========")
    if FAILURES:
        print(f"失败 {len(FAILURES)} 项: {FAILURES}")
        return 1
    print("全部通过")
    return rc


if __name__ == "__main__":
    sys.exit(main())
