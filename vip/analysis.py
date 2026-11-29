"""Turn raw result files into the numbers, tables and figures of the paper."""
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from .common import load_jsonl, norm
from .metrics import (auroc, auprc, best_lambda, bin_of, bootstrap_mean, gold_index,
                      habit_slope, inversion_rate, match, per_question, pr_curve,
                      quintile_edges, recall_at_precision)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFS = {"ref_bar": "type-level", "ref_super": "supertype", "ref_empty": "empty", "ref_inv": "inverted"}


def load_items():
    items = {}
    for d in ("wikidata", "quest"):
        p = os.path.join(ROOT, "data", f"{d}.jsonl")
        if os.path.exists(p):
            for it in load_jsonl(p):
                items[it["qid"]] = it
    return items


def edges_by_dataset(items):
    by = defaultdict(list)
    for it in items.values():
        by[it["dataset"]].append(it)
    return {d: quintile_edges(v) for d, v in by.items()}


def scoring_rows(path, items, edges, split=None, dataset=None):
    """{qid: [row,...]} with 'bin' added, from an E1/E2 scoring file."""
    out = {}
    for rec in load_jsonl(path):
        if split and rec["split"] != split:
            continue
        if dataset and rec["dataset"] != dataset:
            continue
        e = edges[rec["dataset"]]
        rows = rec["rows"]
        for r in rows:
            r["bin"] = bin_of(r["popularity"], e)
        out[rec["qid"]] = rows
    return out


# ---------------------------------------------------------------------------
# hyper-parameters for E3 (estimated on QUEST development questions, Section 4)
# ---------------------------------------------------------------------------
def select_hparams(scoring_path, items, survival=0.95):
    edges = edges_by_dataset(items)
    rq = scoring_rows(scoring_path, items, edges, split="dev")
    lam_sum = best_lambda(rq, "ref_bar")
    # length-normalised alternative
    for rows in rq.values():
        for r in rows:
            r["_gen_mean"] = r["gen"] / max(r["ntok"], 1)
            r["_bar_mean"] = r["ref_bar"] / max(r.get("ref_bar_ntok", r["ntok"]), 1)
    grid = [round(0.1 * i, 1) for i in range(16)]
    best_mean = None
    for lam in grid:
        v = per_question(rq, lambda rows: inversion_rate(rows, lambda r: r["_gen_mean"] - lam * r["_bar_mean"]))
        m = float(np.mean(v)) if v else float("nan")
        if best_mean is None or m < best_mean[1]:
            best_mean = (lam, m)
    length_norm = best_mean[1] < lam_sum[1]
    lam = best_mean[0] if length_norm else lam_sum[0]
    # beta: largest value such that >= `survival` of correct tail answers keep their first token
    tail_first = [r["gen_rel_first"] for rows in rq.values() for r in rows if r["correct"] and r["bin"] == 0]
    beta = 1e-4
    if tail_first:
        q = float(np.quantile(tail_first, 1 - survival))       # log-ratio to the max token
        beta = float(min(1e-1, max(1e-8, math.exp(q))))
    return {"lam": lam, "beta": beta, "length_norm": bool(length_norm),
            "dev_inversion_summed": lam_sum, "dev_inversion_mean": best_mean,
            "n_dev_questions": len(rq)}


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------
def e1_table(scoring_path, lists_path, items, tau=0.5):
    edges = edges_by_dataset(items)
    rows = scoring_rows(scoring_path, items, edges)
    gen = {r["qid"]: r["lists"] for r in load_jsonl(lists_path)}
    stats = defaultdict(lambda: defaultdict(list))
    for qid, rs in rows.items():
        if qid not in gen or items[qid]["split"] != "test":
            continue
        idx = gold_index(items[qid])
        generated = {match(a, idx) for l in gen[qid] for a in l} - {None}
        for r in rs:
            grp = "Top" if r["bin"] == 4 else ("Tail" if r["bin"] == 0 else "Middle")
            if r["correct"]:
                stats[grp]["accepted"].append(r["val"] >= tau)
                g = r["aid"] in generated
                stats[grp]["generated"].append(g)
                stats[grp]["gen_filt"].append(g and r["val"] >= tau)
            else:
                stats[grp]["wrong_accepted"].append(r["val"] >= tau)
    return {g: {k: float(np.mean(v)) if v else float("nan") for k, v in d.items()} for g, d in stats.items()}


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------
def e2_summary(scoring_path, items, lam=None):
    edges = edges_by_dataset(items)
    rq = scoring_rows(scoring_path, items, edges)
    test = {q: r for q, r in rq.items() if items[q]["split"] == "test"}
    out = {"n_questions": len(test)}
    out["inv_plain"] = bootstrap_mean(per_question(test, lambda rs: inversion_rate(rs, lambda r: r["gen"])))
    out["val_auroc"] = bootstrap_mean(per_question(
        test, lambda rs: auroc([r["val"] for r in rs if r["correct"]], [r["val"] for r in rs if not r["correct"]])))
    out["inv_validator"] = bootstrap_mean(per_question(test, lambda rs: inversion_rate(rs, lambda r: r["val"])))
    allrows = [r for rs in test.values() for r in rs]
    out["habit_slope"] = habit_slope(allrows) if allrows else float("nan")
    dev = {q: r for q, r in rq.items() if items[q]["split"] == "dev"} or test
    for key, name in REFS.items():
        lam_k = best_lambda(dev, key)[0] if lam is None else lam
        out[f"lam_{name}"] = lam_k
        out[f"inv_{name}"] = bootstrap_mean(per_question(
            test, lambda rs, k=key, l=lam_k: inversion_rate(rs, lambda r: r["gen"] - l * r[k])))
    out["inv_type_lam1"] = bootstrap_mean(per_question(
        test, lambda rs: inversion_rate(rs, lambda r: r["gen"] - r["ref_bar"])))
    for b in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
        tail = [r for r in allrows if r["correct"] and r["bin"] == 0]
        out[f"tail_survival_first_{b:g}"] = float(np.mean([r["gen_rel_first"] >= math.log(b) for r in tail])) if tail else float("nan")
    return out


# ---------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------
def e3_candidates(paths):
    """{(model, method): {qid: [candidates]}} from VIP and baseline result files."""
    out = defaultdict(dict)
    for p in paths:
        for r in load_jsonl(p):
            out[(r["model"], r["method"])][r["qid"]] = r["candidates"]
    return out


def e3_table(paths, items, precision_target=0.5):
    edges = edges_by_dataset(items)
    cands = e3_candidates(paths)
    res = {}
    for (model, method), per_q in cands.items():
        for ds in ("wikidata", "quest"):
            pq = {q: c for q, c in per_q.items() if items[q]["dataset"] == ds}
            if not pq:
                continue
            thr, P, R, RT = pr_curve(pq, items, edges[ds])
            res[(model, method, ds)] = {
                "auprc": auprc(P, R), "tail_auprc": auprc(P, RT),
                "recall@p": recall_at_precision(P, R, precision_target),
                "tail_recall@p": recall_at_precision(P, RT, precision_target),
                "n_questions": len(pq),
                "curve": {"thr": thr.tolist(), "P": P.tolist(), "R": R.tolist(), "RT": RT.tolist()}}
    return res


def cost_table(paths):
    agg = defaultdict(lambda: {"tok": [], "sec": []})
    for p in paths:
        for r in load_jsonl(p):
            agg[(r["model"], r["method"])]["tok"].append(r["token_evals"])
            agg[(r["model"], r["method"])]["sec"].append(r["seconds"])
    return {k: {"mean_token_evals": float(np.mean(v["tok"])), "mean_seconds": float(np.mean(v["sec"]))}
            for k, v in agg.items()}


# ---------------------------------------------------------------------------
# open-world audit sample
# ---------------------------------------------------------------------------
def audit_sample(paths, items, n_per_cell=20, seed=0):
    """Pool every unmatched candidate over all methods (TREC-style) and draw a sample
    stratified by method; the annotators do not see the method column (blind)."""
    import random
    rng = random.Random(seed)
    cells = defaultdict(list)
    for (model, method), per_q in e3_candidates(paths).items():
        for qid, cs in per_q.items():
            idx = gold_index(items[qid])
            for c in cs:
                if match(c["answer"], idx) is None:
                    cells[method].append({"qid": qid, "question": items[qid]["question"],
                                          "answer": c["answer"], "method": method, "model": model})
    rows = []
    for m, lst in cells.items():
        uniq = {(r["qid"], norm(r["answer"])): r for r in lst}
        pick = rng.sample(sorted(uniq.values(), key=lambda r: (r["qid"], r["answer"])), min(n_per_cell, len(uniq)))
        rows += pick
    rng.shuffle(rows)
    return rows
