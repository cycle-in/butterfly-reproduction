"""bfly -- Butterfly QNN 复刻包 (arXiv:2606.03517).

分层:
    angles     角度与位移约定 (全项目唯一的魔法数来源)
    sim        实振幅批量态矢量模拟器 (魔态 / RY / RBS / 读出)
    shift      论文式(6)(7) 参数偏移规则 与 输入位移规则
    circuit    蝶形布局 / 耦合层 / 电路规格 / 论文表1成本口径
    pairing    配对代数 (32 比特精确组合)
    decompose  RBS -> 2 CNOT + 单比特旋转 硬件分解
    model      混合模型 d->128->n->QNN->n->128->1 与 Adam
    model32    32 比特精确扩展 (两个 16q 半电路 + 耦合层)
    data       UCI 心衰数据 / MCAR / 经典插补基线 / 下游 AUC
    train      层式与联合训练 + 一特征插补协议 + 实验 CLI

运行方式 (工作区根目录):
    python -m bfly.tests.run_all        # 全部单元测试
    python -m bfly.train 8              # n=8 完整实验
"""
from bfly.angles import DATA_ANGLE_FACTOR, INPUT_SHIFT, RBS_SHIFT_SMALL, RBS_SHIFT_LARGE
from bfly.circuit import CircuitSpec, butterfly_layers, coupling_layer, compose_butterfly, circuit_evaluations
from bfly.pairing import pair_evolve, pair_readouts, rho_from_xz, composed_forward, composed_coupling_grads
from bfly.shift import rbs_shift_grad, input_shift_grad

__all__ = [
    "DATA_ANGLE_FACTOR", "INPUT_SHIFT", "RBS_SHIFT_SMALL", "RBS_SHIFT_LARGE",
    "CircuitSpec", "butterfly_layers", "coupling_layer", "compose_butterfly",
    "circuit_evaluations",
    "pair_evolve", "pair_readouts", "rho_from_xz", "composed_forward",
    "composed_coupling_grads",
    "rbs_shift_grad", "input_shift_grad",
]
