"""run_bfly.py -- bfly 命令行启动器 (vendor python 为隔离模式, 显式插 sys.path).

用法:
    python run_bfly.py train 8 [--quick] [--seeds=0,1,2]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfly import train

if __name__ == "__main__":
    sys.exit(train.main(sys.argv[1:]))
