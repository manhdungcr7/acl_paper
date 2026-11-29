"""QUEST (Malaviya et al., 2023) -> data/quest.jsonl.

Keeps queries with at least 10 unique canonical entities, so every question has both popular
and rare answers across all 5 popularity tiers.
dev  = 100 queries sampled from the official validation split
test = 300 queries sampled from the official test split
Each answer is a Wikipedia title, resolved to its Wikidata item (QID) to get its popularity
(sitelinks) and English aliases.

Needs data/raw/quest_{val,test}.jsonl (the official QUEST files).
    python scripts/build_quest.py
"""
import json
import os
import random

from wiki import RAW, DATA, aliases_by_qid, qid_by_title, sitelinks_by_qid, strip_disambig, write_jsonl

MIN_ANSWERS = 10
N = {"dev": ("val", 100), "test": ("test", 300)}
SEED = 0


def main():
    pool_by_split = {}
    for split, (src, n) in N.items():
        ex = [json.loads(l) for l in open(os.path.join(RAW, f"quest_{src}.jsonl"), encoding="utf-8")]
        ex = [e for e in ex if len(set(e["docs"])) >= MIN_ANSWERS]
        rng = random.Random(f"{SEED}-{split}")
        # Sample a small buffer in case redirect deduplication merges two docs below 10
        pool_by_split[split] = rng.sample(ex, min(len(ex), n + 15))

    titles = {t for cands in pool_by_split.values() for e in cands for t in e["docs"]}
    t2q = qid_by_title(titles, os.path.join(RAW, "qid_by_title.json"))
    qids = {q for q in t2q.values() if q}
    sl = sitelinks_by_qid(qids, os.path.join(RAW, "sitelinks_by_qid.json"))
    al = aliases_by_qid(qids, os.path.join(RAW, "aliases_by_qid.json"))

    items = []
    idx = 0
    for split, (_, target_n) in N.items():
        kept = 0
        for e in pool_by_split[split]:
            if kept >= target_n:
                break
            by_id = {}
            for t in e["docs"]:
                q = t2q.get(t)
                cid = q or f"title:{t}"
                name = strip_disambig(t)
                aliases = ({t, *al.get(q, [])} if q else ({t} if t != name else set()))
                if cid in by_id:
                    by_id[cid]["aliases"].update(aliases | {name})
                else:
                    by_id[cid] = {
                        "id": cid, "name": name, "aliases": set(aliases),
                        "popularity": sl.get(q) if q else None,
                    }
            if len(by_id) < MIN_ANSWERS:
                continue
            answers = [
                {"id": v["id"], "name": v["name"], "aliases": sorted(v["aliases"] - {v["name"]}),
                 "popularity": v["popularity"]}
                for v in by_id.values()
            ]
            items.append({
                "qid": f"quest_{split}_{idx:03d}", "dataset": "quest", "split": split,
                "question": e["query"], "answers": answers,
                "meta": {"domain": e["metadata"]["domain"], "template": e["metadata"]["template"]},
            })
            idx += 1
            kept += 1
        assert kept == target_n, f"QUEST {split}: got {kept} < {target_n}"

    write_jsonl(items, os.path.join(DATA, "quest.jsonl"))
    unk = sum(a["popularity"] is None for it in items for a in it["answers"])
    print(f"answers without popularity: {unk} / {sum(len(it['answers']) for it in items)}")


if __name__ == "__main__":
    main()
