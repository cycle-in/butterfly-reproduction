[![tests](https://github.com/cycle-in/butterfly-reproduction/actions/workflows/tests.yml/badge.svg)](https://github.com/cycle-in/butterfly-reproduction/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
[![arXiv:2606.03517](https://img.shields.io/badge/arXiv-2606.03517-b31b1b.svg)](https://arxiv.org/abs/2606.03517)

# butterfly-reproduction

[简体中文](README.md) | English

Independent reproduction of **Scalable On-Hardware Training of Quantum Neural
Networks and Application to Clinical Data Imputation** (Mathur, Barkoutsos,
Yamada, Roetteler, Kerenidis; IonQ / IRIF / QC Ware / Quantum Signals,
[arXiv:2606.03517](https://arxiv.org/abs/2606.03517)) — core training method
and benchmark experiments:

**magic-state init + butterfly circuit (RBS gate network) + layerwise
training + parallel parameter shift.**

## Results

Dataset note: the paper uses MIMIC-III (credentialed access); this
reproduction uses the public **UCI heart failure clinical records** dataset
(299 × 12, `bfly/heart_failure.csv`), MCAR 30% missing, downstream
classification AUC (protocol per paper §III).

**n = 8 (10 seeds, mean ± std)**

| target | layerwise | joint | classical MLP |
|---|---|---|---|
| j=7 (serum_creatinine) | **0.6976 ± 0.0075** | 0.6949 ± 0.0090 | 0.6923 ± 0.0022 |
| j=11 (time) | 0.5829 ± 0.0083 | 0.5863 ± 0.0069 | 0.5842 ± 0.0027 |

**n = 16 (3 seeds)**

| target | layerwise | joint | classical MLP |
|---|---|---|---|
| j=7 | **0.7000 ± 0.0035** | 0.6965 ± 0.0103 | 0.6902 ± 0.0010 |
| j=11 | 0.5850 ± 0.0078 | 0.5856 ± 0.0045 | 0.5883 ± 0.0059 |

Classical imputation baselines (n=16 downstream AUC): KNN 0.7356 /
MICE(linear) 0.7131 / zero & mean 0.7025 / MICE(forest) 0.7006.

![benchmark](fig/benchmark_auc.png)

(The figure regenerates from the bundled data via `python
scripts/make_figure.py`, requires matplotlib.)

### Conclusions (honest framing)

1. The paper's methodological claim holds: **layerwise training is more
   stable with lower variance**; at j=7 the quantum model matches the
   classical MLP (+0.005, at the edge of the seed-noise band); at j=11 no
   method separates.
2. A single-seed observation of "0.706 > 0.690, first beat classical" falls
   back into the noise band across seeds — the correct statement is
   **matches, not beats**. The correction is recorded as found.
3. Paper Table I (gate/CNOT cost model) reproduces line-by-line
   (`bfly/circuit.py`).
4. Parallel parameter shift (paper eqs. (6)(7)) is implemented in
   `bfly/shift.py` and cross-checked bitwise against adjoint gradients.

## What's stronger than the paper

- **Exact 32-qubit simulation**: the paper uses an MPS approximation at this
  scale; this reproduction exploits the pairing-algebra structure of RBS
  butterfly circuits for **exact** simulation — a strictly stronger claim.
- **Zero quantum-SDK dependency**: ships a real-amplitude simulator with
  adjoint gradients; training and benchmarks run fully locally.
- **RBS→2CNUM decomposition self-check**: least-squares fitted, numerical
  residual ~2e-13.

## Real-hardware check

`hardware/wukong_bf_results.json`: Origin Wukong **WK_C180_2**, 4000 shots,
2 samples each for 16q and 32q circuits. MAD between locally simulated and
hardware z-values: 16q = 0.114 / 0.131, 32q = 0.177 / 0.202 — within the
expected band for that chip's noise level, confirming the **translation
chain (angle conventions / RBS decomposition / bit order) is correct**; the
training signal itself dies within that noise budget, consistent with the
paper's motivation that gradient-estimation cost bottlenecks hardware
training. (The paper trains on IonQ hardware; this check independently
confirms translation correctness and signal scale on a superconducting
chain. The submission client is not part of this repo.)

## Code layout

| file | role |
|---|---|
| `bfly/angles.py` | single source of truth for angle conventions |
| `bfly/sim.py` | real-amplitude simulator + adjoint gradients |
| `bfly/shift.py` | parallel parameter shift, paper eqs. (6)(7) |
| `bfly/circuit.py` | butterfly circuit + CircuitSpec + Table I cost model |
| `bfly/pairing.py` | pairing algebra (exact 32-qubit simulation) |
| `bfly/decompose.py` | RBS→2CNUM (least_squares, residual ~2e-13) |
| `bfly/model.py` / `model32.py` | n≤16 / n=32 model wrappers |
| `bfly/data.py` | clinical data + MCAR missing + classical baselines + AUC |
| `bfly/train.py` | layerwise / joint training + MLP control |
| `bfly/tests/` | 60+ assertions (sim, gradients, circuit, pairing, decomposition) |
| `scripts/make_figure.py` | regenerates fig/benchmark_auc.png from bundled data |

Result files: `bfly/benchmark_n8_summary.json`,
`bfly/benchmark_n16_summary.json` and per-seed `bfly/results_hybrid*.json`
(n=16 seed 0 is bitwise identical to the replaced legacy implementation,
keeping the numbers regression-checkable).

## Running

```bash
pip install numpy scipy

python run_tests.py            # all 60+ assertions
python run_bfly.py train 8     # single n=8 experiment (layerwise/joint/MLP)
python benchmark_bfly.py 0,1,2 # multi-seed batch (per-seed files)
python benchmark16.py          # n=16, three seeds
python aggregate_bfly.py       # -> benchmark_n8_summary.json
python aggregate_bfly16.py     # -> benchmark_n16_summary.json
```

Requires Python 3.10+, numpy, scipy (`decompose.py` uses `scipy.optimize`).
The dataset is bundled (UCI id=519, public license).

## Sister repositories

Other paper reproductions by the same author:

- [nbfnet-low-vram-reproduction](https://github.com/cycle-in/nbfnet-low-vram-reproduction)
  — NBFNet (NeurIPS 2021) on a single 6 GB mining GPU matching the official
  4×V100 numbers, with crash forensics;
- [qelm-reproduction](https://github.com/cycle-in/qelm-reproduction)
  — QELM quantum-reservoir reproduction (arXiv:2603.13005) with a
  three-scale real-hardware validation on Origin Wukong and released raw
  data (its hardware pipeline was built alongside this repo's checks).

## Citation

To cite this reproduction, use [`CITATION.cff`](CITATION.cff) at the repo
root (GitHub exposes it via the "Cite this repository" button with BibTeX
export).

## License

MIT.
