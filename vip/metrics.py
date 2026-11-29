"""Answer matching and every statistic reported in the paper (4 Evaluation Pillars + E1/E2)."""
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
# surface similarity helpers (P2 diverse cueing & D2 herd-trapping diagnostic)
# ---------------------------------------------------------------------------
def char_ngrams(text, n=3):
    s = f" {norm(text)} "
    if len(s) < n:
        return {s} if s.strip() else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard_distance(a, b, n=3):
    ga, gb = char_ngrams(a, n), char_ngrams(b, n)
    union = len(ga | gb)
    if union == 0:
        return 0.0
    return 1.0 - (len(ga & gb) / union)


# ---------------------------------------------------------------------------
# popularity bins: quintiles of log popularity over all gold answers of a dataset
# ---------------------------------------------------------------------------
# Measures where 0 is a real observation (the name never occurs in the pretraining data).
# For sitelinks / page views, 0 means the answer is not linked to Wikidata (unknown).
# None always means "not measured" (e.g. OLMo counts on QUEST titles, see add_olmo_counts.py).
ZERO_IS_OBSERVED = {"popularity_olmo"}


def known(popularity, key="popularity"):
    if popularity is None or popularity < 0:
        return False
    return popularity > 0 or key in ZERO_IS_OBSERVED


def quintile_edges(items, key="popularity"):
    pv = [math.log1p(g.get(key)) for it in items for g in it["gold"] if known(g.get(key), key)]
    if not pv:
        return None
    return np.quantile(np.array(pv), [0.2, 0.4, 0.6, 0.8])


def bin_of(popularity, edges, key="popularity"):
    """0 = tail ... 4 = head; -1 = unknown popularity. Uses log(1 + popularity)."""
    if edges is None or not known(popularity, key):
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
    """OLS of log p(y|qbar) on log1p(popularity), controlling for #tokens. Returns the slope.
    Uses r['pop'] (the measure chosen in scoring_rows) and skips rows whose popularity is unknown."""
    rows = [r for r in rows if r.get("bin", 0) >= 0 and r.get("pop", r.get("popularity")) is not None]
    if len(rows) < 3:
        return float("nan")
    y = np.array([r["ref_bar"] for r in rows])
    X = np.column_stack([np.ones(len(rows)),
                         [math.log1p(r.get("pop", r.get("popularity"))) for r in rows],
                         [r["ntok"] for r in rows]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[1])


def best_lambda(rows_by_q, ref_key, grid=None):
    grid = grid if grid is not None else [round(0.1 * i, 1) for i in range(16)]
    best = None
    for lam in grid:
        v = per_question(rows_by_q, lambda rows: inversion_rate(rows, lambda r: r["gen"] - lam * r[ref_key]))
        if not v:
            continue                       # no (correct tail, wrong head) pair at all
        m = float(np.mean(v))
        if best is None or m < best[1]:
            best = (lam, m)
    return best if best is not None else (1.0, float("nan"))   # no evidence: use the theory value


# ---------------------------------------------------------------------------
# E3: precision-recall over the evaluation threshold + 4 Evaluation Pillars
# ---------------------------------------------------------------------------
def pr_curve(per_q, items_by_id, edges, thresholds=None, key="popularity"):
    """per_q: {qid: [{'answer':..,'V':..}, ...]} candidates (any order).
    Precision = correct accepted / accepted; recall = matched gold / all gold (micro over
    questions); tail recall = matched tail gold / all tail gold.
    Tail precision = correct tail / (correct tail + wrong). Returns arrays
    (thr, precision, recall, tail_recall, tail_precision)."""
    thresholds = thresholds if thresholds is not None else np.linspace(0, 1, 201)
    recs = []
    n_gold = n_tail = 0
    for qid, cands in per_q.items():
        it = items_by_id[qid]
        idx = gold_index(it)
        bins = {g["id"]: bin_of(g.get(key), edges, key) for g in it["gold"]}
        n_gold += len(it["gold"])
        n_tail += sum(1 for b in bins.values() if b == 0)
        best = {}
        for c in cands:
            gid = match(c["answer"], idx)
            ck = gid or ("__wrong__", norm(c["answer"]))
            best[ck] = max(best.get(ck, -1e9), c["V"])
        for ck, v in best.items():
            is_gold = not isinstance(ck, tuple)
            recs.append((v, is_gold, is_gold and bins[ck] == 0))
    V = np.array([r[0] for r in recs], dtype=float)
    C = np.array([r[1] for r in recs], dtype=bool)
    T = np.array([r[2] for r in recs], dtype=bool)
    if len(V) and (V.min() < 0 or V.max() > 1):
        # scores are not validator probabilities (e.g. the no-validator ablation ranks by the
        # corrected log-ratio): sweep thresholds over the empirical quantiles instead
        thresholds = np.unique(np.quantile(V, np.linspace(0, 1, 201)))
    P, R, RT, PT = [], [], [], []
    for th in thresholds:
        sel = V >= th
        k = sel.sum()
        P.append(float(C[sel].sum() / k) if k else 1.0)
        R.append(float(C[sel].sum() / max(n_gold, 1)))
        RT.append(float(T[sel].sum() / n_tail) if n_tail else float("nan"))
        # tail precision: correct tail answers / (correct tail + wrong answers); correct head and
        # middle answers are left out of numerator AND denominator, so they earn no credit.
        # Convention: PT = 0 when tp_t == 0 so empty tail sets cannot pass a target precision.
        wrong = k - C[sel].sum()
        tp_t = T[sel].sum()
        PT.append(float(tp_t / (tp_t + wrong)) if tp_t > 0 else 0.0)
    return np.asarray(thresholds), np.array(P), np.array(R), np.array(RT), np.array(PT)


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


def stratum_evenness(stratum_recalls):
    """Normalized Shannon entropy across active popularity quintile recalls R_0..R_4 in [0, 1].
    Equals 1.0 iff all active strata have identical positive recall; 0.0 if recall collapses to
    a single stratum or is 0 everywhere."""
    active = [r for r in stratum_recalls if r is not None and not math.isnan(r)]
    if len(active) <= 1:
        return float("nan")
    tot = sum(active)
    if tot <= 0:
        return 0.0
    w = [r / tot for r in active if r > 0]
    ent = -sum(p * math.log(p) for p in w)
    return float(ent / math.log(len(active)))


def open_world_precision(p_closed, p_tail_closed, r_hat):
    """Exact open-world precision adjustments given estimated rate r_hat in [0, 1] of marked-wrong
    outputs that are actually valid unindexed answers:
      - Overall open-world precision: P_open = P + (1 - P) * r_hat
      - Tail open-world precision if unindexed valid items are tail: P_tail + (1 - P_tail) * r_hat
      - Tail open-world precision lower bound (if unindexed valid items are non-tail):
            P_tail / (1 - (1 - P_tail) * r_hat)   for P_tail > 0, else 0.0
    """
    p_open = p_closed + (1.0 - p_closed) * r_hat
    if p_tail_closed <= 0.0 or math.isnan(p_tail_closed):
        pt_tail = 0.0 if p_tail_closed == 0.0 else float("nan")
        pt_min = pt_tail
    else:
        pt_tail = p_tail_closed + (1.0 - p_tail_closed) * r_hat
        denom = 1.0 - (1.0 - p_tail_closed) * r_hat
        pt_min = p_tail_closed / denom if denom > 0 else 1.0
    return {"p_open": float(p_open), "p_tail_open_if_tail": float(pt_tail),
            "p_tail_open_min": float(pt_min)}


def four_pillar_metrics(per_q, items_by_id, edges, precisions=(0.5, 0.7, 0.9),
                        key="popularity", sampled_gold_by_q=None, thresholds=None):
    """Comprehensive evaluation across all 4 Pillars on deduplicated canonical entity IDs:
      Pillar 1 (Overall Coverage & Calibration): recall@p, auprc, thr_overall@p
      Pillar 2 (Tail & Behavioral Hard-to-Access): tail_recall@p (at P_tail>=p),
               hard_recall@p (0/16 ungenerated gold at P_hard>=p), nontail_hard_recall@p
      Pillar 3 (Epistemic Stratum Diversity): stratum_evenness@p, q_stratum_cov@p,
               macro_stratum_recall@p (all evaluated on unique canonical IDs at thr_overall@p)
      Pillar 4 (Precision Curves): thr, P, R, RT, PT
    """
    thresholds = thresholds if thresholds is not None else np.linspace(0, 1, 201)
    has_sampled = sampled_gold_by_q is not None

    recs = []   # (qid, V, is_gold, bin_id, is_hard, is_nt_hard)
    n_gold = 0
    n_bin = [0] * 5
    n_hard = n_nt_hard = 0
    q_active_bins = {}

    for qid, cands in per_q.items():
        it = items_by_id[qid]
        idx = gold_index(it)
        bins = {g["id"]: bin_of(g.get(key), edges, key) for g in it["gold"]}
        n_gold += len(it["gold"])
        for b in bins.values():
            if 0 <= b < 5:
                n_bin[b] += 1
        ab = {b for b in bins.values() if 0 <= b < 5}
        if ab:
            q_active_bins[qid] = ab

        has_q_samp = has_sampled and (qid in sampled_gold_by_q)
        samp = sampled_gold_by_q[qid] if has_q_samp else None
        if has_q_samp:
            for gid, b in bins.items():
                if gid not in samp:
                    n_hard += 1
                    if b >= 1:
                        n_nt_hard += 1

        best = {}
        for c in cands:
            gid = match(c["answer"], idx)
            ck = gid or ("__wrong__", norm(c["answer"]))
            best[ck] = max(best.get(ck, -1e9), c["V"])
        for ck, v in best.items():
            is_gold = not isinstance(ck, tuple)
            b = bins[ck] if is_gold else -1
            ih = bool(is_gold and has_q_samp and (ck not in samp))
            inth = bool(ih and b >= 1)
            recs.append((qid, float(v), is_gold, b, ih, inth))

    V = np.array([r[1] for r in recs], dtype=float)
    C = np.array([r[2] for r in recs], dtype=bool)
    B = np.array([r[3] for r in recs], dtype=int)
    T = C & (B == 0)
    H = np.array([r[4] for r in recs], dtype=bool)
    NTH = np.array([r[5] for r in recs], dtype=bool)
    QIDS = [r[0] for r in recs]

    if len(V) and (V.min() < 0 or V.max() > 1):
        thresholds = np.unique(np.quantile(V, np.linspace(0, 1, 201)))
    thresholds = np.asarray(thresholds, dtype=float)

    P, R, RT, PT = [], [], [], []
    RH, PH, RNTH, PNTH = [], [], [], []
    for th in thresholds:
        sel = V >= th
        k = int(sel.sum())
        tp = int(C[sel].sum())
        wrong = k - tp
        P.append(float(tp / k) if k else 1.0)
        R.append(float(tp / max(n_gold, 1)))

        tp_t = int(T[sel].sum())
        RT.append(float(tp_t / n_bin[0]) if n_bin[0] else float("nan"))
        PT.append(float(tp_t / (tp_t + wrong)) if tp_t > 0 else 0.0)

        if has_sampled:
            tp_h = int(H[sel].sum())
            RH.append(float(tp_h / n_hard) if n_hard else float("nan"))
            PH.append(float(tp_h / (tp_h + wrong)) if tp_h > 0 else 0.0)
            tp_nth = int(NTH[sel].sum())
            RNTH.append(float(tp_nth / n_nt_hard) if n_nt_hard else float("nan"))
            PNTH.append(float(tp_nth / (tp_nth + wrong)) if tp_nth > 0 else 0.0)

    P = np.array(P)
    R = np.array(R)
    RT = np.array(RT)
    PT = np.array(PT)
    RH = np.array(RH) if has_sampled else None
    PH = np.array(PH) if has_sampled else None
    RNTH = np.array(RNTH) if has_sampled else None
    PNTH = np.array(PNTH) if has_sampled else None

    out = {
        "auprc": auprc(P, R),
        "n_questions": len(per_q),
        "curve": {"thr": thresholds.tolist(), "P": P.tolist(), "R": R.tolist(),
                  "RT": RT.tolist(), "PT": PT.tolist()},
    }

    for p in precisions:
        # Pillar 1: Overall Recall at Overall Precision p
        out[f"recall@{p}"] = recall_at_precision(P, R, p)
        ok_p = P >= p
        if ok_p.any():
            best_idx = int(np.where(ok_p)[0][np.argmax(R[ok_p])])
            th_star = float(thresholds[best_idx])
        else:
            th_star = float("nan")
        out[f"thr_overall@{p}"] = th_star

        # Pillar 2a: Distributional Tail Recall at Tail Precision p
        out[f"tail_recall@{p}"] = recall_at_precision(PT, RT, p)
        out[f"tail_recall_at_overall_p@{p}"] = recall_at_precision(P, RT, p)
        ok_pt = PT >= p
        out[f"thr_tail@{p}"] = float(thresholds[ok_pt][np.argmax(RT[ok_pt])]) if ok_pt.any() else float("nan")

        # Pillar 2b: Behavioral Hard-to-Access (0/16 ungenerated) Recall
        if has_sampled and n_hard > 0:
            out[f"hard_recall@{p}"] = recall_at_precision(PH, RH, p)
            out[f"hard_recall_at_overall_p@{p}"] = recall_at_precision(P, RH, p)
        else:
            out[f"hard_recall@{p}"] = float("nan")
            out[f"hard_recall_at_overall_p@{p}"] = float("nan")

        if has_sampled and n_nt_hard > 0:
            out[f"nontail_hard_recall@{p}"] = recall_at_precision(P, RNTH, p)
            out[f"nontail_hard_recall_strict@{p}"] = recall_at_precision(PNTH, RNTH, p)
        else:
            out[f"nontail_hard_recall@{p}"] = float("nan")
            out[f"nontail_hard_recall_strict@{p}"] = float("nan")

        # Pillar 3: Epistemic Stratum Diversity at operating point thr_overall@p
        if not math.isnan(th_star):
            sel_star = V >= th_star
            s_recs = [float(((C & (B == s)) & sel_star).sum() / n_bin[s]) if n_bin[s] > 0 else float("nan")
                      for s in range(5)]
            out[f"stratum_recalls@{p}"] = s_recs
            out[f"stratum_evenness@{p}"] = stratum_evenness(s_recs)
            active_s = [x for x in s_recs if not math.isnan(x)]
            out[f"macro_stratum_recall@{p}"] = float(np.mean(active_s)) if active_s else float("nan")
            if q_active_bins:
                hit_bins = {q: set() for q in q_active_bins}
                for idx_r, flag in enumerate(sel_star):
                    if flag and C[idx_r] and 0 <= B[idx_r] < 5 and QIDS[idx_r] in hit_bins:
                        hit_bins[QIDS[idx_r]].add(int(B[idx_r]))
                q_covs = [len(hit_bins[q]) / len(ab) for q, ab in q_active_bins.items()]
                out[f"q_stratum_cov@{p}"] = float(np.mean(q_covs))
            else:
                out[f"q_stratum_cov@{p}"] = float("nan")
        else:
            out[f"stratum_recalls@{p}"] = [float("nan")] * 5
            out[f"stratum_evenness@{p}"] = float("nan")
            out[f"macro_stratum_recall@{p}"] = float("nan")
            out[f"q_stratum_cov@{p}"] = float("nan")

    return out
