"""Score result files and print per-dataset + macro-averaged tables.

    python -m setqa.evaluate results/dev_qwen3-4b*.jsonl [--csv out.csv]
"""
import argparse
import csv
import glob
from collections import defaultdict

import numpy as np

from .data import DATASETS, load
from .metrics import N_TIERS, aggregate, score_question
from .run import safe_iter_jsonl

COLS = ["precision", "recall", "f1", "tail_recall"]

METHOD_ORDER = [
    "greedy",
    "temp_1.0/union", "temp_1.0/vote",
    "temp_1.5/union", "temp_1.5/vote",
    "top_k/union", "top_k/vote",
    "top_p/union", "top_p/vote",
    "typical/union", "typical/vote",
    "eta/union", "eta/vote",
    "min_p/union", "min_p/vote",
    "top_nsigma/union", "top_nsigma/vote",
    "edt/union", "edt/vote",
    "wor_trie",
    "dola/union", "dola/vote",
    "exclusion",
    "verbalized/union", "verbalized/vote",
    "sample_verify",
]


def _method_sort_key(m):
    return (METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER), m)


def evaluate(paths):
    items = {it["qid"]: it for it in load()}
    dedup_rows = {}
    for p in paths:
        for f in sorted(glob.glob(p)):
            for r in safe_iter_jsonl(f):
                if r["qid"] in items:
                    dedup_rows[(r["qid"], r["method"])] = r

    scores = defaultdict(list)
    tokens = defaultdict(list)
    for r in dedup_rows.values():
        s = score_question(items[r["qid"]], r["answers"])
        for ds in (r["dataset"], "all"):
            scores[(r["method"], ds)].append(s)
            tokens[(r["method"], ds)].append(r["tokens"])

    table = {}
    for k, v in scores.items():
        a = aggregate(v)
        a["tokens"] = float(sum(tokens[k]) / len(tokens[k]))
        table[k] = a

    # Also compute equal-weight macro average across the 3 benchmarks when all 3 are present
    methods = {m for m, _ in table}
    for m in methods:
        present_ds = [d for d in DATASETS if (m, d) in table]
        if len(present_ds) >= 2:
            mac = {
                c: float(np.mean([table[(m, d)][c] for d in present_ds])) for c in COLS
            }
            mac["n_pred"] = float(np.mean([table[(m, d)]["n_pred"] for d in present_ds]))
            mac["tokens"] = float(np.mean([table[(m, d)]["tokens"] for d in present_ds]))
            mac["n_questions"] = sum(table[(m, d)]["n_questions"] for d in present_ds)
            mac["recall_by_tier"] = {
                t: float(np.mean([table[(m, d)]["recall_by_tier"][t] for d in present_ds]))
                for t in range(1, N_TIERS + 1)
            }
            table[(m, "macro_avg")] = mac
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args()
    t = evaluate(a.paths)
    ds_order = [d for d in (*DATASETS, "macro_avg", "all") if any(ds == d for _, ds in t)]
    methods = sorted({m for m, _ in t}, key=_method_sort_key)
    for d in ds_order:
        print(f"\n== {d} ==")
        print(f"{'method':24s} {'P':>6s} {'R':>6s} {'F1':>6s} {'TailR':>6s} {'#pred':>6s} {'tok':>6s} {'n':>4s}")
        for m in methods:
            r = t.get((m, d))
            if r:
                print(f"{m:24s} {r['precision']:6.1f} {r['recall']:6.1f} {r['f1']:6.1f} "
                      f"{r['tail_recall']:6.1f} {r['n_pred']:6.1f} {r['tokens']:6.0f} {r['n_questions']:4d}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "method", *COLS, "n_pred", "tokens", "n_questions",
                        *[f"recall_tier{k}" for k in range(1, N_TIERS + 1)]])
            for d in ds_order:
                for m in methods:
                    r = t.get((m, d))
                    if r:
                        w.writerow([d, m, *[round(r[c], 2) for c in COLS], round(r["n_pred"], 1),
                                    round(r["tokens"]), r["n_questions"],
                                    *[round(r["recall_by_tier"][k], 2) for k in range(1, N_TIERS + 1)]])


if __name__ == "__main__":
    main()
