[![tests](https://github.com/cycle-in/butterfly-reproduction/actions/workflows/tests.yml/badge.svg)](https://github.com/cycle-in/butterfly-reproduction/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
[![arXiv:2606.03517](https://img.shields.io/badge/arXiv-2606.03517-b31b1b.svg)](https://arxiv.org/abs/2606.03517)

# butterfly-reproduction

[English](README.en.md) | 简体中文

独立复现论文 __Scalable On-Hardware Training of Quantum Neural Networks and Application to Clinical Data Imputation__（Mathur, Barkoutsos, Yamada, Roetteler, Kerenidis；IonQ / IRIF / QC Ware / Quantum Signals，[arXiv:2606.03517](https://arxiv.org/abs/2606.03517)）的核心训练方法与基准实验：

**魔态初始化 + 蝶形电路（RBS 门网络）+ 层式训练（layerwise）+ 并行参数偏移。**

## 复现结果

数据集口径：论文用 MIMIC-III（需实名认证）；本复现改用同性质的公开 **UCI heart failure clinical records**（299 例 × 12 特征，`bfly/heart_failure.csv`），MCAR 30% 缺失，任务为插补后下游分类 AUC（协议同论文 III 节）。

**n = 8（10 种子，均值±标准差）**

| 插补目标 | 层式训练 | 联合训练 | 经典 MLP |
| --- | --- | --- | --- |
| j=7（serum_creatinine） | **0.6976 ± 0.0075** | 0.6949 ± 0.0090 | 0.6923 ± 0.0022 |
| j=11（time） | 0.5829 ± 0.0083 | 0.5863 ± 0.0069 | 0.5842 ± 0.0027 |

**n = 16（3 种子）**

| 插补目标 | 层式训练 | 联合训练 | 经典 MLP |
| --- | --- | --- | --- |
| j=7 | **0.7000 ± 0.0035** | 0.6965 ± 0.0103 | 0.6902 ± 0.0010 |
| j=11 | 0.5850 ± 0.0078 | 0.5856 ± 0.0045 | 0.5883 ± 0.0059 |

经典插补基线（n=16 下游 AUC）：KNN 0.7356 / MICE(linear) 0.7131 / zero & mean 0.7025 / MICE(forest) 0.7006。

![benchmark](fig/benchmark_auc.png)

（图可用 `python scripts/make_figure.py` 从仓库自带数据重新生成，需 matplotlib。）

### 结论（诚实口径）

1. 论文的方法学主张成立：**层式训练收敛更稳、方差更小**，j=7 下量子模型与经典 MLP 匹配（+0.005，处于种子噪声带边缘）；j=11 上三类方法无差异。
2. 单种子曾观察到「0.706 > 0.690 首超经典」，多种子下落回噪声带——正确表述是**匹配**而非**超越**，本复现如实记录该修正。
3. 论文表 I（门数 / CNOT 成本模型）逐行复现相等（`bfly/circuit.py`）。
4. 参数偏移并行化（论文式 (6)(7)）在 `bfly/shift.py` 实现，与梯度自检（伴随法 vs 参数偏移）逐位对齐。

## 相对论文的三处增强

- **32 比特精确模拟**：论文该规模用 MPS 近似，本复现利用 RBS 蝶形电路的配对代数（pairing algebra）做**精确**模拟——口径强于论文。
- **零量子 SDK 依赖**：自带实振幅（real-amplitude）模拟器与伴随法（adjoint）梯度，训练与基准全部本地可复现。
- **RBS→2CNUM 分解自检**：最小二乘拟合分解参数，数值残差 ~2e-13。

## 真机验证

`hardware/wukong_bf_results.json`：本源悟空 **WK_C180_2**、4000 shots，16q 与 32q 电路各 2 样本。本地模拟 z 值 vs 真机 z 值的 MAD：16q = 0.114 / 0.131，32q = 0.177 / 0.202——在该芯片噪声量级的预期带内，确认**电路翻译链路（角度约定 / RBS 分解 / 比特序）正确**；同时训练信号在此噪声预算下衰减殆尽，与论文「梯度估计成本是硬件训练瓶颈」的动机一致。

（论文在 IonQ 硬件上训练；本验证在超导链上独立确认翻译正确性与信号量级。真机提交客户端不在本仓库内，属另一项目的共享基础设施。）

## 代码结构

| 文件 | 职责 |
| --- | --- |
| `bfly/angles.py` | 角度约定唯一来源（避免多处硬编码约定漂移） |
| `bfly/sim.py` | 实振幅模拟器 + 伴随法梯度 |
| `bfly/shift.py` | 论文式 (6)(7) 并行参数偏移 |
| `bfly/circuit.py` | 蝶形电路 + CircuitSpec + 论文表 I 成本模型 |
| `bfly/pairing.py` | 配对代数（32 比特精确模拟） |
| `bfly/decompose.py` | RBS→2CNUM 分解（least_squares，残差 ~2e-13） |
| `bfly/model.py` / `model32.py` | n≤16 / n=32 模型封装 |
| `bfly/data.py` | 临床数据 + MCAR 缺失 + 经典插补基线 + 下游 AUC |
| `bfly/train.py` | 层式 / 联合训练 + MLP 对照 |
| `bfly/tests/` | 60+ 断言（模拟器、梯度、电路、配对、分解） |
| `scripts/make_figure.py` | 从仓库自带数据重新生成 fig/benchmark_auc.png |

结果文件：`bfly/benchmark_n8_summary.json`、`bfly/benchmark_n16_summary.json` 与逐种子 `bfly/results_hybrid*.json`（n=16 种子 0 与被替换的旧实现逐位一致，保证数值行为可回归）。

## 运行

```
pip install numpy scipy

python run_tests.py            # 全部 60+ 断言
python run_bfly.py train 8     # 单次 n=8 实验（层式/联合/MLP 三线齐跑）
python benchmark_bfly.py 0,1,2 # n=8 多种子批量（逐种子落盘）
python benchmark16.py          # n=16 三种子
python aggregate_bfly.py       # 汇总为 benchmark_n8_summary.json
python aggregate_bfly16.py     # 汇总为 benchmark_n16_summary.json
```

依赖：Python 3.10+，numpy，scipy（`decompose.py` 用 `scipy.optimize`）。数据已附仓库（UCI id=519，公开许可），无需另外下载。

## 姊妹仓库

同一作者的其他论文复现：

- [nbfnet-low-vram-reproduction](https://github.com/cycle-in/nbfnet-low-vram-reproduction)
  —— NBFNet（NeurIPS 2021）单张 6GB 矿卡对齐官方 4×V100 数字，含崩溃取证；
- [qelm-reproduction](https://github.com/cycle-in/qelm-reproduction)
  —— QELM 量子储备池复现（arXiv:2603.13005），本源悟空三规模真机验证 +
  原始数据发布（真机管线与本仓库的硬件验证同期完成）。

## 引用

如需引用本复现，请使用仓库根目录的 [`CITATION.cff`](CITATION.cff)（GitHub 侧栏 "Cite this repository" 可直接导出 BibTeX）。

## License

MIT。
