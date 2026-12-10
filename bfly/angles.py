"""bfly.angles -- 全项目唯一的角度与位移约定.

论文 arXiv:2606.03517 中出现三套角度, 全部集中定义在此模块;
其他模块【禁止】出现裸的 pi / 0.25 / 0.5 魔法数.

约定一览
--------
1. 数据编码角 (论文 II.1.2, 式(3)):
       phi = DATA_ANGLE_FACTOR * x = 2*pi*x,  x in [0, 1]
   RY 生成元谱为 {+1/2, -1/2} (以 RY(phi)=exp(-i phi Y/2) 计),
   标准位移规则 => 对 phi 的位移为 +-pi/2, 折算到 x 上即:

       d f / dx = pi * [ f(x + INPUT_SHIFT) - f(x - INPUT_SHIFT) ],
       INPUT_SHIFT = 1/4.

   【历史坑(已修复, 有测试守卫)】phi +- pi (即 x +- 1/2) 会让 RY 差分恒为零:
   RY(phi+pi) 与 RY(phi-pi) 只差全局符号, 实振幅下输出完全相同,
   输入梯度静默为零 -> 训练卡死在 0.5 损失. 见 bfly/tests/test_shift.py.

2. RBS 参数偏移 (论文 II.3, 式(6)):
       RBS 生成元谱 {0, +-2} => 双频位移规则, 位移量 RBS_SHIFT_SMALL=pi/4
       与 RBS_SHIFT_LARGE=pi/2, 系数 (sqrt(2)-1)/2. 详见 bfly.shift.
"""
from __future__ import annotations

import numpy as np

#: 数据编码: x -> phi 的倍率 (论文 II.1.2: RY(2 pi x)).
DATA_ANGLE_FACTOR: float = 2.0 * np.pi

#: 输入位移: x -> x +- INPUT_SHIFT 对应 phi -> phi +- pi/2.
INPUT_SHIFT: float = 0.25

#: RBS 式(6) 小位移 (pi/4).
RBS_SHIFT_SMALL: float = np.pi / 4.0

#: RBS 式(6) 大位移 (pi/2).
RBS_SHIFT_LARGE: float = np.pi / 2.0

#: 式(6) 第二项系数 (sqrt(2)-1)/2.
RBS_SECOND_COEFF: float = 0.5 * (np.sqrt(2.0) - 1.0)

__all__ = [
    "DATA_ANGLE_FACTOR", "INPUT_SHIFT",
    "RBS_SHIFT_SMALL", "RBS_SHIFT_LARGE", "RBS_SECOND_COEFF",
]
