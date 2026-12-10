"""aggregate_bfly16.py -- 聚合 n=16 多种子结果 (种子落齐后运行)."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TAGS = (("gini_top(j=11,time)", "j11"), ("gini_2nd(j=7,creat)", "j7"))


def main():
    per_seed = {}
    for p in glob.glob(os.path.join("bfly", "results_hybrid16_seed*.json")):
        sd = int(p.split("seed")[1].split(".")[0])
        data = json.load(open(p, encoding="utf-8"))
        if str(sd) in data:
            data = data[str(sd)]
        per_seed[sd] = data
    if not per_seed:
        print("尚无种子完成")
        return
    out = {}
    for key, tag in TAGS:
        arms = {}
        for arm in ("layerwise", "joint", "classical_mlp"):
            vals = [per_seed[sd][key][arm]["auc"] for sd in sorted(per_seed)]
            arms[arm] = dict(mean=float(np.mean(vals)),
                             std=float(np.std(vals, ddof=1)) if len(vals) > 1
                             else 0.0,
                             n=len(vals), all=[round(v, 4) for v in vals])
        out[tag] = arms
        print(f"{tag} (n={len(per_seed)} 种子):")
        for arm, st in arms.items():
            print(f"    {arm:14s}: {st['mean']:.4f} +/- {st['std']:.4f}")
    base = per_seed[sorted(per_seed)[0]]["classical_imputers"]
    out["classical_imputers"] = base
    print("经典基线:", base)
    with open(os.path.join("bfly", "benchmark_n16_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved bfly/benchmark_n16_summary.json")


if __name__ == "__main__":
    main()
