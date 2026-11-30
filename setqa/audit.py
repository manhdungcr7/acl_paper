"""Open-world audit of the closed-world precision.

Reference sets are incomplete, so an answer that is correct but missing from the reference counts as
wrong. For each audited method we draw a random sample of the distinct answers it produced that match
no reference answer, and two people check them (web search), blind to the method:

    python -m setqa.audit --results "results/dev_qwen3-4b.shard*.jsonl" \
        --methods temp_1.0/union,min_p_T1.5/union --n 100 --out results/audit

Writes `audit_blind.csv` (row, question, answer, annotator1, annotator2: fill with 1 = correct,
0 = wrong) and `audit_key.csv` (row -> method, dataset, qid). An answer produced by several audited
methods appears once; the key lists all its methods.

Reading: r_m = share of the sampled answers of method m that are in fact correct, with a Wilson 95%
interval. Corrected precision of m = P + (1 - P) * r_m, where P is the closed-world precision of m
(its interval is the interval of r_m scaled by 1 - P), reported per dataset.
"""
import argparse
import csv
import glob
import os
import random

from .data import Matcher, dedup, load, norm
from .run import safe_iter_jsonl


def wrong_answers(paths, methods):
    items = {it["qid"]: it for it in load()}
    out = {m: {} for m in methods}                      # method -> {(qid, norm answer): answer}
    for p in paths:
        for f in sorted(glob.glob(p)):
            for r in safe_iter_jsonl(f):
                if r["method"] in out and r["qid"] in items:
                    m = Matcher(items[r["qid"]]["answers"])
                    for ans, g in dedup(r["answers"], m):
                        if g is None:
                            out[r["method"]][(r["qid"], norm(ans))] = ans
    return items, out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--methods", required=True, help="comma-separated, e.g. temp_1.0/union,min_p_T1.5/union")
    ap.add_argument("--n", type=int, default=100, help="distinct wrong answers sampled per method and dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    methods = a.methods.split(",")
    items, wrong = wrong_answers(a.results, methods)
    rng = random.Random(a.seed)
    chosen = {}                                          # (qid, norm) -> {answer, methods}
    for m in methods:
        for ds in sorted({items[q]["dataset"] for q, _ in wrong[m]}):
            pool = sorted((k for k in wrong[m] if items[k[0]]["dataset"] == ds))
            for k in rng.sample(pool, min(a.n, len(pool))):
                e = chosen.setdefault(k, {"answer": wrong[m][k], "methods": set()})
                e["methods"].add(m)
    keys = sorted(chosen)
    rng.shuffle(keys)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "audit_blind.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "answer", "annotator1_correct(1/0)", "annotator2_correct(1/0)"])
        for i, k in enumerate(keys):
            w.writerow([i, items[k[0]]["question"], chosen[k]["answer"], "", ""])
    with open(os.path.join(a.out, "audit_key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "qid", "dataset", "methods"])
        for i, k in enumerate(keys):
            w.writerow([i, k[0], items[k[0]]["dataset"], "|".join(sorted(chosen[k]["methods"]))])
    print(f"{len(keys)} answers to check -> {a.out}/audit_blind.csv")


if __name__ == "__main__":
    main()
