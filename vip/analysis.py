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


def edges_by_dataset(items, key="popularity"):
    by = defaultdict(list)
    for it in items.values():
        by[it["dataset"]].append(it)
    return {d: quintile_edges(v, key) for d, v in by.items()}


def scoring_rows(path, items, edges, split=None, dataset=None, key="popularity"):
    """{qid: [row,...]} with 'bin' added (0 = tail ... 4 = head, -1 = unknown) from an E1/E2
    scoring file. `key` selects the popularity measure: sitelinks ('popularity'), English
    page views ('popularity_en') or OLMo-2 pretraining counts ('popularity_olmo')."""
    out = {}
    for rec in load_jsonl(path):
        if split and rec["split"] != split:
            continue
        if dataset and rec["dataset"] != dataset:
            continue
        e = edges[rec["dataset"]]
        it = items[rec["qid"]]
        pop = {x["id"]: x.get(key) for x in it["gold"] + it["wrong"]}
        rows = rec["rows"]
        for r in rows:
            r["pop"] = pop.get(r["aid"], r.get(key))
            r["bin"] = bin_of(r["pop"], e, key)
        out[rec["qid"]] = rows
    return out


# ---------------------------------------------------------------------------
# hyper-parameters for E3 (estimated on QUEST development questions, Section 4)
# ---------------------------------------------------------------------------
def select_hparams(scoring_path, items, survival=0.95, tail_pass=0.80):
    """lambda* (min inversion on QUEST dev, summed scores as in Eq. 3), first-token beta (keeps
    `survival` of correct tail answers), loop threshold (lets `tail_pass` of correct tail
    answers through, so an underconfident validator does not end enumeration early)."""
    edges = edges_by_dataset(items)
    rq = scoring_rows(scoring_path, items, edges, split="dev")
    lam_sum = best_lambda(rq, "ref_bar")
    lam, length_norm = lam_sum[0], False
    tail_val = [r["val"] for rows in rq.values() for r in rows if r["correct"] and r["bin"] == 0]
    tau_loop = float(np.clip(np.quantile(tail_val, 1 - tail_pass), 0.05, 0.5)) if tail_val else 0.5
    # beta: largest value such that >= `survival` of correct tail answers keep their first token
    tail_first = [r["gen_rel_first"] for rows in rq.values() for r in rows if r["correct"] and r["bin"] == 0]
    beta = 1e-4
    if tail_first:
        q = float(np.quantile(tail_first, 1 - survival))       # log-ratio to the max token
        beta = float(min(1e-1, max(1e-8, math.exp(q))))
    return {"lam": lam, "beta": beta, "length_norm": bool(length_norm), "tau_loop": tau_loop,
            "dev_inversion": lam_sum, "n_dev_questions": len(rq)}


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------
def e1_table(scoring_path, lists_path, items, tau=0.5, dataset=None):
    edges = edges_by_dataset(items)
    rows = scoring_rows(scoring_path, items, edges, dataset=dataset)
    gen = {r["qid"]: r["lists"] for r in load_jsonl(lists_path)}
    stats = defaultdict(lambda: defaultdict(list))
    for qid, rs in rows.items():
        if qid not in gen or items[qid]["split"] != "test":
            continue
        idx = gold_index(items[qid])
        generated = {match(a, idx) for l in gen[qid] for a in l} - {None}
        for r in rs:
            if r.get("extra"):
                continue                     # head distractors are for E2 only
            if r["bin"] < 0:
                continue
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
def e2_summary(scoring_path, items, lam=None, key="popularity"):
    edges = edges_by_dataset(items, key)
    rq = scoring_rows(scoring_path, items, edges, key=key)
    test = {q: r for q, r in rq.items() if items[q]["split"] == "test"}
    out = {"n_questions": len(test)}
    out["inv_plain"] = bootstrap_mean(per_question(test, lambda rs: inversion_rate(rs, lambda r: r["gen"])))
    out["val_auroc"] = bootstrap_mean(per_question(
        test, lambda rs: auroc([r["val"] for r in rs if r["correct"]], [r["val"] for r in rs if not r["correct"]])))
    out["inv_validator"] = bootstrap_mean(per_question(test, lambda rs: inversion_rate(rs, lambda r: r["val"])))
    # continuous belief margin on the same pairs: median over pairs of the validator's log-odds
    # difference l(correct tail) - l(wrong head), l = log V/(1-V) = logit(Yes) - logit(No);
    # a global shift toward "Yes" moves every l by the same amount and cancels.
    def _lo(v):
        v = min(max(v, 1e-6), 1 - 1e-6)
        return math.log(v / (1 - v))

    def dv_margin(rs):
        t = [_lo(r["val"]) for r in rs if r["correct"] and r["bin"] == 0]
        h = [_lo(r["val"]) for r in rs if (not r["correct"]) and r["bin"] == 4]
        if not t or not h:
            return None
        return float(np.median(np.subtract.outer(np.array(t), np.array(h))))
    out["dv_margin"] = bootstrap_mean(per_question(test, dv_margin))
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


def e2_base_contrast(post_path, base_path, items, key="popularity"):
    """Contrastive reference = the BASE model's score of the same answer under the same question
    and plain template: log p_post(y|q) - lam * log p_base(y|q). It divides out only what
    post-training added, so it cannot remove habit the base model already has. lam is chosen on
    development questions like the other references. Same pairs as e2_summary."""
    edges = edges_by_dataset(items, key)
    post = scoring_rows(post_path, items, edges, key=key)
    base = scoring_rows(base_path, items, edges, key=key)
    merged = {}
    for q, rs in post.items():
        if q not in base:
            continue
        b = {r["aid"]: r["gen"] for r in base[q]}
        rows = [dict(r, ref_base=b[r["aid"]]) for r in rs if r["aid"] in b]
        merged[q] = rows
    test = {q: r for q, r in merged.items() if items[q]["split"] == "test"}
    dev = {q: r for q, r in merged.items() if items[q]["split"] == "dev"} or test
    lam = best_lambda(dev, "ref_base")[0]
    return {"lam_base": lam, "inv_base": bootstrap_mean(per_question(
        test, lambda rs: inversion_rate(rs, lambda r: r["gen"] - lam * r["ref_base"]))),
        "n_questions": len(test)}


def e2_pair_counts(scoring_path, items, key="popularity"):
    """Per dataset: questions with at least one (correct tail, wrong head) pair, and pairs."""
    edges = edges_by_dataset(items, key)
    rq = scoring_rows(scoring_path, items, edges, key=key)
    out = defaultdict(lambda: {"questions": 0, "with_pair": 0, "pairs": 0})
    for q, rs in rq.items():
        if items[q]["split"] != "test":
            continue
        t = sum(1 for r in rs if r["correct"] and r["bin"] == 0)
        h = sum(1 for r in rs if not r["correct"] and r["bin"] == 4)
        d = out[items[q]["dataset"]]
        d["questions"] += 1
        d["with_pair"] += bool(t * h)
        d["pairs"] += t * h
    return dict(out)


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


def alias_rate(per_q, items):
    """Share of proposals that are another surface form of a correct answer already proposed."""
    dup = tot = 0
    for qid, cs in per_q.items():
        idx, seen = gold_index(items[qid]), set()
        for c in cs:
            g = match(c["answer"], idx)
            tot += 1
            if g is not None:
                dup += g in seen
                seen.add(g)
    return dup / tot if tot else float("nan")


def e3_table(paths, items, precisions=(0.5, 0.7, 0.9), key="popularity"):
    """Primary metric: tail recall at a matched precision level (0.5 / 0.7 / 0.9), plus AUPRC
    over all answers. Tail recall is read only at equal precision, so a method cannot look better
    on the tail merely by padding its output with easy head answers."""
    edges = edges_by_dataset(items, key)
    cands = e3_candidates(paths)
    res = {}
    for (model, method), per_q in cands.items():
        for ds in ("wikidata", "quest"):
            pq = {q: c for q, c in per_q.items() if items[q]["dataset"] == ds}
            if not pq:
                continue
            thr, P, R, RT, PT = pr_curve(pq, items, edges[ds], key=key)
            r = {"auprc": auprc(P, R), "n_questions": len(pq), "alias_rate": alias_rate(pq, items),
                 "curve": {"thr": thr.tolist(), "P": P.tolist(), "R": R.tolist(), "RT": RT.tolist(),
                           "PT": PT.tolist()}}
            for p in precisions:
                r[f"recall@{p}"] = recall_at_precision(P, R, p)
                # main metric: tail recall at matched TAIL precision (no credit for head answers)
                r[f"tail_recall@{p}"] = recall_at_precision(PT, RT, p)
                r[f"tail_recall_at_overall_p@{p}"] = recall_at_precision(P, RT, p)
                ok = PT >= p
                r[f"thr_tail@{p}"] = float(thr[ok][np.argmax(RT[ok])]) if ok.any() else float("nan")
            res[(model, method, ds)] = r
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
def audit_methods(e3, model="qwen3-8b", p=0.7, n_baselines=2):
    """Rule fixed in advance: VIP, VIP with lambda = 0, and the n_baselines baselines with the
    highest tail recall at tail precision p (mean over datasets)."""
    base = defaultdict(list)
    for (m, meth, ds), r in e3.items():
        if m == model and not meth.startswith("vip"):
            v = r.get(f"tail_recall@{p}")
            base[meth].append(0.0 if v is None or v != v else v)
    best = sorted(base, key=lambda k: -float(np.mean(base[k])))[:n_baselines]
    return ["vip", "vip_lam0"] + best


def audit_sample(paths, items, e3, n_per_cell=50, seed=0, model="qwen3-8b", p=0.7):
    """Stratified, blind audit at the operating point. For each audited method (audit_methods)
    and dataset, take the candidates the method OUTPUTS at the threshold where its tail precision
    reaches p, keep those the reference lists mark wrong, deduplicate, and draw n_per_cell.
    The estimated rate r applies to exactly the answers counted as false positives there."""
    import random
    rng = random.Random(seed)
    methods = audit_methods(e3, model, p)
    cells = defaultdict(list)
    for (m, method), per_q in e3_candidates(paths).items():
        if (model and m != model) or method not in methods:
            continue
        for qid, cs in per_q.items():
            ds = items[qid]["dataset"]
            thr = e3.get((m, method, ds), {}).get(f"thr_tail@{p}", float("nan"))
            if thr != thr:
                continue
            idx = gold_index(items[qid])
            for c in cs:
                if c.get("V", 0) >= thr and match(c["answer"], idx) is None:
                    cells[(method, items[qid]["dataset"])].append(
                        {"qid": qid, "question": items[qid]["question"], "answer": c["answer"],
                         "method": method, "model": m, "dataset": items[qid]["dataset"]})
    rows = []
    for m, lst in cells.items():
        uniq = {(r["qid"], norm(r["answer"])): r for r in lst}
        pick = rng.sample(sorted(uniq.values(), key=lambda r: (r["qid"], r["answer"])), min(n_per_cell, len(uniq)))
        rows += pick
    rng.shuffle(rows)
    return rows
