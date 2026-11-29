"""False-negative audit of the WRONG answers used in E1/E2 (paper, Sec. 4 "Wrong answers").
Born-in wrong answers are wrong by construction (one birthplace). Studied-at wrong answers
(a person may have attended several universities, not all recorded) and QUEST wrong answers
(incomplete lists) are audited: 200 random (question, wrong answer) pairs each.
Writes data/audit/wrong_answers_audit.csv; annotators fill `actually_correct(1/0)` by web search.
The false-negative rate per group is reported with a Wilson 95% interval.
    python scripts/sample_wrong_audit.py
"""
import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 200


def main():
    rng = random.Random(0)
    groups = {"studied_at": [], "quest": []}
    for f in ("wikidata.jsonl", "quest.jsonl"):
        for l in open(os.path.join(ROOT, "data", f), encoding="utf-8"):
            it = json.loads(l)
            if it["split"] != "test":
                continue
            g = "quest" if it["dataset"] == "quest" else (
                "studied_at" if it.get("relation") == "educated_at" else None)
            if g:
                groups[g] += [(it["qid"], it["question"], w["name"]) for w in it["wrong"]]
    os.makedirs(os.path.join(ROOT, "data", "audit"), exist_ok=True)
    out = os.path.join(ROOT, "data", "audit", "wrong_answers_audit.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "qid", "question", "wrong_answer", "actually_correct(1/0)", "source_url"])
        for g, pairs in groups.items():
            for qid, q, a in rng.sample(pairs, min(N, len(pairs))):
                w.writerow([g, qid, q, a, "", ""])
    print({g: len(p) for g, p in groups.items()}, "->", out)


if __name__ == "__main__":
    main()
