"""Answer matching and every statistic reported in the paper."""
import math

import numpy as np

from .common import norm


# ---------------------------------------------------------------------------
# matching generated strings to gold answers (closed world)
# ---------------------------------------------------------------------------
def gold_index(item):
    idx = {}
    for g in item["gold"]:
        for s in [g["name"], g.get("title", "")] + list(g.get("aliases", [])):
            k = norm(s)
            if k:
                idx.setdefault(k, g["id"])
    return idx


def match(answer, idx):
    return idx.get(norm(answer))


# ---------------------------------------------------------------------------
# popularity bins: quintiles of log popularity over all gold answers of a dataset
# ---------------------------------------------------------------------------
def quintile_edges(items):
    pv = np.array([math.log1p(g["popularity"]) for it in items for g in it["gold"] if g["popularity"] > 0])
    return np.quantile(pv, [0.2, 0.4, 0.6, 0.8])


def bin_of(popularity, edges):
    """0 = tail ... 4 = head; -1 = unknown popularity (title not linked to Wikidata)."""
    if not popularity or popularity <= 0:
        return -1
    return int(np.searchsorted(edges, math.log1p(popularity), side="right"))


# ---------------------------------------------------------------------------
# E2: inversion rate, validator AUROC, habit slope, lambda*
# ---------------------------------------------------------------------------
def inversion_rate(rows, score_fn):
    """rows: answers of ONE question with keys correct(bool), bin(int). Pairs = correct tail
    (bin 0) x wrong head (bin 4). Returns fraction ranked the wrong way (ties count 1/2)."""
    tail = [score_fn(r) for r in rows if r["correct"] and r["bin"] == 0]
    head = [score_fn(r) for r in rows if (not r["correct"]) and r["bin"] == 4]
    if not tail or not head:
        return None
    t, h = np.array(tail)[:, None], np.array(head)[None, :]
    return float(((h > t) + 0.5 * (h == t)).mean())


def auroc(pos, neg):
    if not pos or not neg:
        return None
    p, n = np.array(pos)[:, None], np.array(neg)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def per_question(rows_by_q, fn):
    vals = [fn(rows) for rows in rows_by_q.values()]
    return [v for v in vals if v is not None]


def bootstrap_mean(vals, n=1000, seed=0):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
    return float(vals.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def habit_slope(rows):
    """OLS of log p(y|qbar) on log1p(popularity), controlling for #tokens. Returns the slope."""
    y = np.array([r["ref_bar"] for r in rows])
    X = np.column_stack([np.ones(len(rows)),
                         [math.log1p(r["popularity"]) for r in rows],
                         [r["ntok"] for r in rows]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[1])


def best_lambda(rows_by_q, ref_key, grid=None):
    grid = grid if grid is not None else [round(0.1 * i, 1) for i in range(16)]
    best = None
    for lam in grid:
        v = per_question(rows_by_q, lambda rows: inversion_rate(rows, lambda r: r["gen"] - lam * r[ref_key]))
        m = float(np.mean(v)) if v else float("nan")
        if best is None or m < best[1]:
            best = (lam, m)
    return best


# ---------------------------------------------------------------------------
# E3: precision-recall over the evaluation threshold
# ---------------------------------------------------------------------------
def pr_curve(per_q, items_by_id, edges, thresholds=None):
    """per_q: {qid: [{'answer':..,'V':..}, ...]} candidates (any order).
    Precision = correct accepted / accepted; recall = matched gold / all gold (micro over
    questions); tail recall = matched tail gold / all tail gold.
    Returns arrays (thr, precision, recall, tail_recall)."""
    thresholds = thresholds if thresholds is not None else np.linspace(0, 1, 201)
    recs = []
    n_gold = n_tail = 0
    for qid, cands in per_q.items():
        it = items_by_id[qid]
        idx = gold_index(it)
        bins = {g["id"]: bin_of(g["popularity"], edges) for g in it["gold"]}
        n_gold += len(it["gold"])
        n_tail += sum(1 for b in bins.values() if b == 0)
        best = {}
        for c in cands:
            gid = match(c["answer"], idx)
            key = gid or ("__wrong__", norm(c["answer"]))
            best[key] = max(best.get(key, -1e9), c["V"])
        for key, v in best.items():
            is_gold = not isinstance(key, tuple)
            recs.append((v, is_gold, is_gold and bins[key] == 0))
    V = np.array([r[0] for r in recs])
    C = np.array([r[1] for r in recs])
    T = np.array([r[2] for r in recs])
    if len(V) and (V.min() < 0 or V.max() > 1):
        # scores are not validator probabilities (e.g. the no-validator ablation ranks by the
        # corrected log-ratio): sweep thresholds over the empirical quantiles instead
        thresholds = np.unique(np.quantile(V, np.linspace(0, 1, 201)))
    P, R, RT = [], [], []
    for th in thresholds:
        sel = V >= th
        k = sel.sum()
        P.append(float(C[sel].sum() / k) if k else 1.0)
        R.append(float(C[sel].sum() / max(n_gold, 1)))
        RT.append(float(T[sel].sum() / max(n_tail, 1)))
    return np.asarray(thresholds), np.array(P), np.array(R), np.array(RT)


def auprc(precision, recall):
    """Area under precision as a function of recall (step interpolation, recall increasing)."""
    o = np.argsort(recall)
    r, p = recall[o], precision[o]
    r = np.concatenate([[0.0], r])
    p = np.concatenate([[p[0] if len(p) else 1.0], p])
    return float(np.sum(np.diff(r) * p[1:]))


def recall_at_precision(precision, recall, target):
    ok = precision >= target
    return float(recall[ok].max()) if ok.any() else float("nan")
