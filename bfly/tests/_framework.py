"""bfly.tests._framework -- 极简测试框架: check() + 汇总退出码."""
from __future__ import annotations

import sys

FAILURES: list = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def finish(scope: str) -> int:
    print(f"\n==== {scope} 结束 ====")
    if FAILURES:
        print("失败项:", FAILURES)
        print("有失败, 退出码 1")
        return 1
    print("全部通过")
    return 0
