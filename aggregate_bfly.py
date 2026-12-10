"""aggregate_bfly.py -- 聚合 n=8 多种子结果 -> mean/std 对标表 (论文表 II 口径)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
TAGS = (("gini_top(j=11,time)", "j11"), ("gini_2nd(j=7,creat)", "j7"))


def main():
    per_seed = {}
    for sd in SEEDS:
        p = os.path.join("bfly", f"results_hybrid8_seed{sd}.json")
        if sd == 0:
            p = os.path.join("bfly", "results_hybrid_new.json")  # seed 0 首轮
        if not os.path.exists(p):
            print(f"缺 {p}")
            continue
        data = json.load(open(p, encoding="utf-8"))
        if str(sd) in data:            # train.main 存的是 {seed: 结果} 嵌套
            data = data[str(sd)]
        per_seed[sd] = data
    out = {}
    for key, tag in TAGS:
        arms = {}
        for arm in ("layerwise", "joint", "classical_mlp"):
            vals = [per_seed[sd][key][arm]["auc"] for sd in sorted(per_seed)]
            arms[arm] = dict(mean=float(np.mean(vals)),
                             std=float(np.std(vals, ddof=1)),
                             n=len(vals),
                             all=[round(v, 4) for v in vals])
        out[tag] = arms
        print(f"{tag} (n={len(per_seed)} 种子):")
        for arm, st in arms.items():
            print(f"    {arm:14s}: {st['mean']:.4f} +/- {st['std']:.4f}")
    # 经典插补基线 (确定性, 与种子无关)
    base = per_seed[sorted(per_seed)[0]]["classical_imputers"]
    out["classical_imputers"] = base
    print("经典插补基线:", base)
    with open(os.path.join("bfly", "benchmark_n8_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved bfly/benchmark_n8_summary.json")


if __name__ == "__main__":
    main()
