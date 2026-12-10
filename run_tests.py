"""run_tests.py -- 测试启动器 (vendor python 为隔离模式, 需显式插 sys.path).

运行: python run_tests.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfly.tests import run_all

if __name__ == "__main__":
    sys.exit(run_all.main())
