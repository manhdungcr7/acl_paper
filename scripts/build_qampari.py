"""QAMPARI (Amouyal et al., 2023) -> data/qampari.jsonl.

Keeps questions with 10-150 UNIQUE canonical entity answers.
dev  = 50 questions sampled from the official dev split
test = 300 questions sampled from the official test split
Each answer is resolved to its Wikidata item through its Wikipedia URL (or, when the dataset
gives no URL, through its answer text taken as a Wikipedia title), for popularity (sitelinks)
and English aliases. The dataset's own aliases are kept.

Needs the official zip:  https://aggreg-qa.s3.amazonaws.com/qampari.zip
    python scripts/build_qampari.py path/to/qampari.zip
"""
import json
import os
import random
import sys
import urllib.parse
import zipfile

from wiki import RAW, DATA, aliases_by_qid, clean_text, qid_by_title, sitelinks_by_qid, write_jsonl

MIN_ANSWERS, MAX_ANSWERS = 10, 150
N = {"dev": 50, "test": 300}
SEED = 0


def url_title(url):
    if not url or "/wiki/" not in url:
        return None
    return urllib.parse.unquote(url.split("/wiki/", 1)[1]).replace("_", " ")


def _prelim_unique_count(e):
    return len({url_title(a.get("answer_url")) or clean_text(a["answer_text"]).lower()
                for a in e["answer_list"]})


def main(zip_path):
    z = zipfile.ZipFile(zip_path)
    pool_by_split = {}
    for split, n in N.items():
        ex = [json.loads(l) for l in z.read(f"qampari_data/{split}_data.jsonl").decode("utf-8").splitlines()]
        ex = [e for e in ex if MIN_ANSWERS <= _prelim_unique_count(e) <= MAX_ANSWERS]
        rng = random.Random(f"{SEED}-{split}")
        pool_by_split[split] = rng.sample(ex, min(len(ex), n + 35))

    title_of = {}
    for cands in pool_by_split.values():
        for e in cands:
            for a in e["answer_list"]:
                title_of[a["aid"]] = url_title(a.get("answer_url")) or clean_text(a["answer_text"])

    t2q = qid_by_title(set(title_of.values()), os.path.join(RAW, "qid_by_title.json"))
    qids = {q for q in t2q.values() if q}
    sl = sitelinks_by_qid(qids, os.path.join(RAW, "sitelinks_by_qid.json"))
    al = aliases_by_qid(qids, os.path.join(RAW, "aliases_by_qid.json"))

    items = []
    idx = 0
    for split, target_n in N.items():
        kept = 0
        for e in pool_by_split[split]:
            if kept >= target_n:
                break
            by_id = {}
            for a in e["answer_list"]:
                q = t2q.get(title_of[a["aid"]])
                key = q or f"text:{clean_text(a['answer_text']).lower()}"
                name = clean_text(a["answer_text"])
                aliases = {clean_text(x) for x in a.get("aliases", [])} | set(al.get(q, []))
                if title_of[a["aid"]]:
                    aliases.add(title_of[a["aid"]])
                if key in by_id:
                    by_id[key]["aliases"].update(aliases | {name})
                else:
                    by_id[key] = {
                        "id": key, "name": name, "aliases": set(aliases),
                        "popularity": sl.get(q) if q else None,
                    }
            if not (MIN_ANSWERS <= len(by_id) <= MAX_ANSWERS):
                continue
            answers = [
                {"id": v["id"], "name": v["name"], "aliases": sorted(v["aliases"] - {v["name"]}),
                 "popularity": v["popularity"]}
                for v in by_id.values()
            ]
            items.append({
                "qid": f"qampari_{split}_{idx:03d}", "dataset": "qampari", "split": split,
                "question": clean_text(e["question_text"]), "answers": answers,
                "meta": {"type": "__".join(e["qid"].split("__")[1:-1]), "source_qid": e["qid"]},
            })
            idx += 1
            kept += 1
        assert kept == target_n, f"QAMPARI {split}: got {kept} < {target_n}"

    write_jsonl(items, os.path.join(DATA, "qampari.jsonl"))
    unk = sum(a["popularity"] is None for it in items for a in it["answers"])
    print(f"answers without popularity: {unk} / {sum(len(it['answers']) for it in items)}")


if __name__ == "__main__":
    main(sys.argv[1])
