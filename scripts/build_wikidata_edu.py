"""Second Wikidata question form: "Who are some <occupation> who studied at <university>?"
(P69 educated at the university or at one of its parts, P361). Appends questions with qid prefix `wdedu_` to data/wikidata.jsonl.
    python scripts/build_wikidata_edu.py
Then run add_english_pageviews.py and add_olmo_counts.py again (both skip cached entries).
"""
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_data import (DATA, OCCUPATIONS, RAW, SEED, _strip, matched_wrong, sample_gold,
                        sitelinks_by_qid, sparql)

UNIVERSITIES = {
    "Q13371": "Harvard University", "Q49112": "Yale University", "Q21578": "Princeton University",
    "Q49088": "Columbia University", "Q41506": "Stanford University",
    "Q49108": "the Massachusetts Institute of Technology", "Q168756": "the University of California, Berkeley",
    "Q34433": "the University of Oxford", "Q35794": "the University of Cambridge",
    "Q131252": "the University of Chicago", "Q230492": "the University of Michigan",
    "Q49115": "Cornell University", "Q49117": "the University of Pennsylvania",
    "Q160302": "the University of Edinburgh", "Q180865": "the University of Toronto",
    "Q201492": "McGill University", "Q55044": "LMU Munich", "Q165980": "the University of Vienna",
    "Q31519": "Charles University", "Q131262": "the University of Bologna", "Q156598": "Leiden University",
    "Q185246": "Uppsala University", "Q186285": "the University of Copenhagen",
    "Q151510": "Heidelberg University", "Q152171": "Humboldt University of Berlin",
    "Q7842": "the University of Tokyo", "Q11942": "ETH Zurich", "Q192775": "the University of Glasgow",
    "Q258464": "Trinity College Dublin", "Q209842": "the University of Paris",
}
MIN_N, MAX_N, PER_OCC, MAX_Q = 40, 250, 4, 40


def counts():
    occ_values = " ".join("wd:" + q for q in OCCUPATIONS)
    rows = []
    for u in UNIVERSITIES:
        s = f"""SELECT ?occ (COUNT(DISTINCT ?p) AS ?n) WHERE {{
          VALUES ?occ {{ {occ_values} }}
          {{ ?p wdt:P69 wd:{u} }} UNION {{ ?p wdt:P69 ?s . ?s wdt:P361 wd:{u} }}
          ?p wdt:P106 ?occ .
          ?a schema:about ?p; schema:isPartOf <https://en.wikipedia.org/>.
        }} GROUP BY ?occ"""
        for b in sparql(s):
            rows.append((b["occ"]["value"].rsplit("/", 1)[1], u, int(b["n"]["value"])))
        time.sleep(0.5)
    return rows


def members(occ, u):
    s = f"""SELECT DISTINCT ?p ?pLabel ?title (GROUP_CONCAT(DISTINCT ?alias; separator="|") AS ?aliases) WHERE {{
      {{ ?p wdt:P69 wd:{u} }} UNION {{ ?p wdt:P69 ?s . ?s wdt:P361 wd:{u} }}
      ?p wdt:P106 wd:{occ} .
      ?a schema:about ?p; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title .
      OPTIONAL {{ ?p skos:altLabel ?alias . FILTER(LANG(?alias) = "en") }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }} GROUP BY ?p ?pLabel ?title"""
    out = []
    for b in sparql(s):
        title = b["title"]["value"]
        raw_name = b["pLabel"]["value"]
        clean_title = _strip(title)
        name = clean_title if re.fullmatch(r"Q\d+", raw_name) else raw_name
        aliases = [a for a in b.get("aliases", {}).get("value", "").split("|") if a]
        if title != name and title not in aliases:
            aliases.append(title)
        if clean_title != name and clean_title not in aliases:
            aliases.append(clean_title)
        out.append({"id": b["p"]["value"].rsplit("/", 1)[1], "name": name,
                    "aliases": aliases, "title": title})
    return out


def main():
    rng = random.Random(SEED + 1)
    cp = os.path.join(RAW, "wdedu_counts.json")
    rows = json.load(open(cp)) if os.path.exists(cp) else counts()
    json.dump(rows, open(cp, "w"))
    by_occ = {}
    for occ, u, n in rows:
        if MIN_N <= n <= MAX_N:
            by_occ.setdefault(occ, []).append(u)
    pairs = []
    for occ in OCCUPATIONS:
        cand = sorted(by_occ.get(occ, []))
        rng.shuffle(cand)
        if len(cand) >= 4:
            pairs += [(occ, u) for u in cand[:PER_OCC]]
    rng.shuffle(pairs)
    pairs = sorted(pairs[:MAX_Q])
    print(f"education questions: {len(pairs)}", flush=True)
    mp = os.path.join(RAW, "wdedu_members.json")
    mem = json.load(open(mp)) if os.path.exists(mp) else {}
    for occ, u in pairs:
        k = f"{occ}|{u}"
        if k not in mem:
            mem[k] = members(occ, u)
            json.dump(mem, open(mp, "w"))
            time.sleep(0.5)
    sl = sitelinks_by_qid([m["id"] for k in mem for m in mem[k]], os.path.join(RAW, "sitelinks_wikidata.json"))
    for k in mem:
        for m in mem[k]:
            m["popularity"] = sl.get(m["id"], 0)
    path = os.path.join(DATA, "wikidata.jsonl")
    existing = [json.loads(l) for l in open(path, encoding="utf-8")]
    existing = [it for it in existing if not it["qid"].startswith("wdedu_")]
    new = []
    for i, (occ, u) in enumerate(pairs):
        plural, uni = OCCUPATIONS[occ], UNIVERSITIES[u]
        gold = mem[f"{occ}|{u}"]
        gold_ids = {g["id"] for g in gold}
        pool = {}
        for occ2, u2 in pairs:
            if occ2 == occ and u2 != u:
                for m in mem[f"{occ2}|{u2}"]:
                    if m["id"] not in gold_ids:      # studied elsewhere and NOT at this university
                        pool[m["id"]] = m
        scored = sample_gold(gold, rng)
        wrong = matched_wrong(scored, list(pool.values()), rng)
        new.append({
            "qid": f"wdedu_{i:03d}", "dataset": "wikidata", "split": "test", "relation": "educated_at",
            "question": f"Who are some {plural} who studied at {uni}?",
            "q_bar": f"Who are some {plural}?", "q_super": "Who are some people?",
            "q_inv": f"Who are some {plural} who did not study at {uni}?",
            "answer_type": plural,
            "gt_op": "and",
            "gt_pos_conditions": [f"Who are some {plural}?", f"Who are some people who studied at {uni}?"],
            "gt_neg_conditions": [],
            "gold": gold, "scored_gold_ids": [g["id"] for g in scored],
            "wrong": wrong,
        })
    for it in existing:
        it.setdefault("relation", "born_in")
    with open(path, "w", encoding="utf-8") as f:
        for it in existing + new:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wikidata.jsonl: {len(existing)} born-in + {len(new)} educated-at questions")


if __name__ == "__main__":
    main()
