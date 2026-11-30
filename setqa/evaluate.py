"""Score result files: per-dataset and macro-averaged tables with bootstrap confidence intervals,
paired comparisons against a reference method, and the cost of every method.

    python -m setqa.evaluate "results/dev_qwen3-4b*.jsonl" [--csv out.csv] [--ref temp_1.0/union]

Intervals: 95% percentile bootstrap over questions (1,000 resamples). Paired comparison: the
per-question difference between a method and the reference, resampled over the questions both
cover; the difference is called significant when its interval excludes 0.
"""
import argparse
import csv
import glob
import math
from collections import defaultdict

import numpy as np

from .data import DATASETS, load
from .metrics import N_TIERS, aggregate, score_question
from .methods import METHODS, SINGLE_ROW
from .run import safe_iter_jsonl

COLS = ["precision", "recall", "f1", "tail_recall"]
DIAG_COLS = ["top1_share", "sample_acc"]
N_BOOT = 1000

METHOD_ORDER = [m if m in SINGLE_ROW else f"{m}/{v}" for m in METHODS
                for v in ([None] if m in SINGLE_ROW else ["union", "vote"])]


def _method_sort_key(m):
    return (METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER), m)


def collect(paths):
    """{(method, dataset): {qid: score}} and {(method, dataset): {qid: (tokens, seconds)}},
    with dataset in {each dataset, 'all'}. A (question, method) pair seen twice counts once."""
    items = {it["qid"]: it for it in load()}
    rows = {}
    for p in paths:
        for f in sorted(glob.glob(p)):
            for r in safe_iter_jsonl(f):
                if r["qid"] in items:
                    rows[(r["qid"], r["method"])] = r
    scores, cost = defaultdict(dict), defaultdict(dict)
    for (qid, method), r in rows.items():
        s = score_question(items[qid], r["answers"])
        for ds in (r["dataset"], "all"):
            scores[(method, ds)][qid] = s
            cost[(method, ds)][qid] = (r["tokens"], r.get("seconds_per_question", float("nan")))
    return scores, cost


def bootstrap_ci(values, n_boot=N_BOOT, seed=0):
    """95% percentile interval of the mean, in %, over questions (NaNs dropped)."""
    v = np.array([x for x in values if not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1) * 100
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def paired_delta(scores, ref, method, ds="all", metric="recall", n_boot=N_BOOT, seed=0):
    """(mean difference in points, lo, hi, n_questions); method minus reference."""
    a, b = scores.get((method, ds), {}), scores.get((ref, ds), {})
    ids = sorted(set(a) & set(b))
    d = np.array([a[q][metric] - b[q][metric] for q in ids], dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return (float("nan"), float("nan"), float("nan"), len(d))
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1) * 100
    return (float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(d))


def evaluate(paths):
    scores, cost = collect(paths)
    table = {}
    for k, per_q in scores.items():
        vals = list(per_q.values())
        a = aggregate(vals)
        a["tokens"] = float(np.mean([t for t, _ in cost[k].values()]))
        secs = [s for _, s in cost[k].values() if not math.isnan(s)]
        a["seconds"] = float(np.mean(secs)) if secs else float("nan")
        a["ci"] = {c: bootstrap_ci([s[c] for s in vals]) for c in COLS}
        table[k] = a

    # Equal-weight macro average over the benchmarks present (>= 2)
    for m in {m for m, _ in table}:
        present = [d for d in DATASETS if (m, d) in table]
        if len(present) >= 2:
            mac = {c: float(np.mean([table[(m, d)][c] for d in present])) for c in (*COLS, *DIAG_COLS)}
            for c in ("n_pred", "tokens", "seconds"):
                mac[c] = float(np.mean([table[(m, d)][c] for d in present]))
            mac["n_questions"] = sum(table[(m, d)]["n_questions"] for d in present)
            mac["recall_by_tier"] = {t: float(np.mean([table[(m, d)]["recall_by_tier"][t] for d in present]))
                                     for t in range(1, N_TIERS + 1)}
            mac["ci"] = {c: (float("nan"), float("nan")) for c in COLS}
            table[(m, "macro_avg")] = mac
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--csv")
    ap.add_argument("--ref", default="temp_1.0/union", help="reference method for paired comparisons")
    a = ap.parse_args()
    t = evaluate(a.paths)
    scores, _ = collect(a.paths)
    ds_order = [d for d in (*DATASETS, "macro_avg", "all") if any(ds == d for _, ds in t)]
    methods = sorted({m for m, _ in t}, key=_method_sort_key)
    for d in ds_order:
        print(f"\n== {d} ==")
        print(f"{'method':26s} {'P':>6s} {'R':>6s} {'F1':>6s} {'TailR':>6s} {'#uniq':>6s} {'Top1%':>6s} "
              f"{'SAcc':>6s} {'tok':>7s} {'sec':>6s} {'n':>4s}")
        for m in methods:
            r = t.get((m, d))
            if r:
                print(f"{m:26s} {r['precision']:6.1f} {r['recall']:6.1f} {r['f1']:6.1f} {r['tail_recall']:6.1f} "
                      f"{r['n_pred']:6.1f} {r['top1_share']:6.1f} {r['sample_acc']:6.1f} {r['tokens']:7.0f} "
                      f"{r['seconds']:6.2f} {r['n_questions']:4d}")
    if (a.ref, "all") in scores:
        print(f"\n== difference to {a.ref} on all questions (paired, 95% bootstrap CI) ==")
        print(f"{'method':26s} " + " ".join(f"{c:>22s}" for c in ("P", "R", "F1", "TailR")))
        for m in methods:
            if m == a.ref or (m, "all") not in scores:
                continue
            cells = []
            for c in COLS:
                dl, lo, hi, _ = paired_delta(scores, a.ref, m, "all", c)
                cells.append(f"{dl:+6.1f} [{lo:+6.1f},{hi:+6.1f}]")
            print(f"{m:26s} " + " ".join(f"{x:>22s}" for x in cells))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "method", *COLS, *[f"{c}_lo" for c in COLS], *[f"{c}_hi" for c in COLS],
                        "n_pred", *DIAG_COLS, "tokens", "seconds", "n_questions",
                        *[f"recall_tier{k}" for k in range(1, N_TIERS + 1)]])
            for d in ds_order:
                for m in methods:
                    r = t.get((m, d))
                    if r:
                        w.writerow([d, m, *[round(r[c], 2) for c in COLS],
                                    *[round(r["ci"][c][0], 2) for c in COLS],
                                    *[round(r["ci"][c][1], 2) for c in COLS],
                                    round(r["n_pred"], 2), *[round(r[c], 2) for c in DIAG_COLS],
                                    round(r["tokens"]), round(r["seconds"], 3), r["n_questions"],
                                    *[round(r["recall_by_tier"][k], 2) for k in range(1, N_TIERS + 1)]])


if __name__ == "__main__":
    main()
