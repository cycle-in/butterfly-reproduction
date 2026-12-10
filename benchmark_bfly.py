"""benchmark_bfly.py -- Butterfly n=8 多种子对标批量跑 (后台).

逐种子跑 run_experiment, 每种子结果单独落盘 + 汇总行追加 benchmark_log.txt.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfly import train

LOG = os.path.join("bfly", "benchmark_log.txt")


def log(line):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 \
        else list(range(2, 10))
    for sd in seeds:
        t0 = time.time()
        res = train.run_experiment(8, seed=sd, quick=False)
        rows = []
        for tag, key in (("j11", "gini_top(j=11,time)"),
                         ("j7", "gini_2nd(j=7,creat)")):
            r = res[key]
            rows.append(f"{tag}: lw={r['layerwise']['auc']:.4f} "
                        f"joint={r['joint']['auc']:.4f} "
                        f"mlp={r['classical_mlp']['auc']:.4f}")
        log(f"seed={sd} ({time.time()-t0:.0f}s)  " + "  ".join(rows))
        out = os.path.join("bfly", f"results_hybrid8_seed{sd}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
