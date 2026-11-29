"""QUEST answer sets are small (about 10 answers), so popularity-matched wrong answers rarely
contain a head-quintile answer, and most questions would have no (correct tail, wrong head)
pair for E2. Each QUEST question therefore also receives up to 20 wrong answers drawn from the
head quintile (sitelinks) of its domain: correct answers of OTHER queries of the same domain
that are not correct for this one. They are stored apart (`wrong_head`) so that E1, whose
wrong answers must be popularity-matched, does not use them; E2 scores them.
    python scripts/add_head_distractors.py
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vip.metrics import bin_of, quintile_edges  # noqa: E402

N_HEAD = 20


def main():
    path = os.path.join(ROOT, "data", "quest.jsonl")
    items = [json.loads(l) for l in open(path, encoding="utf-8")]
    edges = quintile_edges(items, "popularity")
    pool = {}
    for it in items:
        for g in it["gold"]:
            if bin_of(g.get("popularity"), edges) == 4:
                pool.setdefault(it["answer_type"], {})[g["id"]] = g
    n_pairs_q = 0
    for it in items:
        rng = random.Random(f"head-{it['qid']}")
        own = {g["id"] for g in it["gold"]} | {w["id"] for w in it["wrong"]}
        cand = sorted((e for i, e in pool.get(it["answer_type"], {}).items() if i not in own),
                      key=lambda e: e["id"])
        it["wrong_head"] = [dict(e) for e in rng.sample(cand, min(N_HEAD, len(cand)))]
        n_pairs_q += bool(it["wrong_head"])
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{n_pairs_q}/{len(items)} QUEST questions received head distractors")


if __name__ == "__main__":
    main()
