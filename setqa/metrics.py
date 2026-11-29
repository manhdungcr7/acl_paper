"""The four metrics (computed per question, then averaged over questions, in %):

  Precision   = correct predicted answers / predicted answers      (0 if nothing predicted)
  Recall      = correct predicted answers / gold answers
  F1          = 2PR / (P + R)
  Tail Recall = correct predicted tail answers / tail answers,
                tail = the 20% least popular gold answers of the question (Wikidata sitelinks;
                ties broken by id; answers of unknown popularity are left out of the tail)

Predicted answers are deduplicated first: strings that name the same gold entity count once.
Also: recall per popularity tier (5 equal tiers per question), for the figure.
"""
import math

import numpy as np

from .data import Matcher, dedup

TAIL_FRACTION = 0.2
N_TIERS = 5


def ranked_by_popularity(answers):
    known = [a for a in answers if a.get("popularity") is not None]
    return sorted(known, key=lambda a: (a["popularity"], a["id"]))      # least popular first


def tail_ids(answers):
    r = ranked_by_popularity(answers)
    if not r:
        return set()
    k = max(1, round(TAIL_FRACTION * len(r)))
    return {a["id"] for a in r[:k]}


def tiers(answers):
    """Tier 1 = most popular fifth ... tier 5 = least popular fifth."""
    r = ranked_by_popularity(answers)[::-1]
    n = len(r)
    return {a["id"]: 1 + (i * N_TIERS) // n for i, a in enumerate(r)} if n else {}


def score_question(item, preds):
    m = Matcher(item["answers"])
    uniq = dedup(preds, m)
    hit = {g for _, g in uniq if g is not None}
    gold = {a["id"] for a in item["answers"]}
    hit &= gold
    p = len(hit) / len(uniq) if uniq else 0.0
    r = len(hit) / len(gold)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    tail = tail_ids(item["answers"])
    tr = len(hit & tail) / len(tail) if tail else float("nan")
    t = tiers(item["answers"])
    by_tier = {}
    for k in range(1, N_TIERS + 1):
        ids = {i for i, v in t.items() if v == k}
        by_tier[k] = len(hit & ids) / len(ids) if ids else float("nan")
    return {"precision": p, "recall": r, "f1": f1, "tail_recall": tr, "n_pred": len(uniq),
            "n_correct": len(hit), "recall_by_tier": by_tier}


def aggregate(scores):
    """Macro average over questions, in %."""
    out = {}
    for k in ("precision", "recall", "f1", "tail_recall"):
        v = [s[k] for s in scores if not (isinstance(s[k], float) and math.isnan(s[k]))]
        out[k] = 100 * float(np.mean(v)) if v else float("nan")
    out["n_pred"] = float(np.mean([s["n_pred"] for s in scores])) if scores else float("nan")
    out["n_questions"] = len(scores)
    out["recall_by_tier"] = {}
    for k in range(1, N_TIERS + 1):
        v = [s["recall_by_tier"][k] for s in scores if not math.isnan(s["recall_by_tier"][k])]
        out["recall_by_tier"][k] = 100 * float(np.mean(v)) if v else float("nan")
    return out
