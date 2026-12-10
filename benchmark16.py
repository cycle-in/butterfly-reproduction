"""benchmark16.py -- Butterfly n=16 多种子对标 (过夜批量, 每种子约 2.7h).

逐种子逐目标跑层式+联合+MLP, 每个目标完成即落盘, 汇总行追加 benchmark16_log.txt.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bfly import train

LOG = os.path.join("bfly", "benchmark16_log.txt")


def log(line):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 \
        else [0, 1, 2]
    for sd in seeds:
        t0 = time.time()
        res = train.run_experiment(16, seed=sd, quick=False)
        rows = []
        for tag, key in (("j11", "gini_top(j=11,time)"),
                         ("j7", "gini_2nd(j=7,creat)")):
            r = res[key]
            rows.append(f"{tag}: lw={r['layerwise']['auc']:.4f} "
                        f"joint={r['joint']['auc']:.4f} "
                        f"mlp={r['classical_mlp']['auc']:.4f}")
        log(f"seed={sd} ({time.time()-t0:.0f}s)  " + "  ".join(rows))
        out = os.path.join("bfly", f"results_hybrid16_seed{sd}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2, default=float)
        log(f"seed={sd} results saved {out}")


if __name__ == "__main__":
    main()
