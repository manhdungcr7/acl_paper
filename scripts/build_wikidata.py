"""Wikidata set questions (in the style of CoVe, Dhuliawala et al., 2024) -> data/wikidata.jsonl.

Two forms, each the intersection of two properties:
  born_in     "Who are some <occupation> born in <city>?"
              answer = people with that occupation (P106) born (P19) in the city or in a place
              located directly in it (P131)
  studied_at  "Who are some <occupation> who studied at <university>?"
              answer = people educated (P69) at the university or at one of its parts (P361)
Only people with an English Wikipedia article are kept; each question has 40-250 answers.
test = 100 questions (60 born_in + 40 studied_at), dev = 50 new questions (30 + 20) built from
(occupation, place) pairs not used in test. Popularity = sitelinks.
    python scripts/build_wikidata.py
"""
import os
import random
import re
import time

from wiki import RAW, DATA, load_json, save_json, sitelinks_by_qid, sparql, strip_disambig, write_jsonl

OCCUPATIONS = {
    "Q82955": "politicians", "Q33999": "actors", "Q1028181": "painters",
    "Q36834": "composers", "Q36180": "writers", "Q42973": "architects",
    "Q177220": "singers", "Q1930187": "journalists", "Q2526255": "film directors",
    "Q1281618": "sculptors", "Q33231": "photographers", "Q170790": "mathematicians",
}
CITIES = {
    "Q100": "Boston", "Q1297": "Chicago", "Q1345": "Philadelphia", "Q456": "Lyon",
    "Q1741": "Vienna", "Q1085": "Prague", "Q490": "Milan", "Q1726": "Munich",
    "Q1761": "Dublin", "Q727": "Amsterdam", "Q1754": "Stockholm", "Q1781": "Budapest",
    "Q2634": "Naples", "Q23436": "Edinburgh", "Q340": "Montreal", "Q1055": "Hamburg",
    "Q1748": "Copenhagen", "Q597": "Lisbon", "Q1486": "Buenos Aires", "Q3141": "Melbourne",
    "Q24826": "Liverpool", "Q18125": "Manchester", "Q495": "Turin", "Q2044": "Florence",
    "Q641": "Venice", "Q8717": "Seville", "Q1891": "Bologna", "Q2079": "Leipzig",
    "Q365": "Cologne", "Q1794": "Frankfurt", "Q72": "Zurich", "Q71": "Geneva",
    "Q239": "Brussels", "Q12892": "Antwerp", "Q585": "Oslo", "Q1757": "Helsinki",
    "Q270": "Warsaw", "Q1524": "Athens", "Q172": "Toronto", "Q62": "San Francisco",
    "Q5092": "Baltimore", "Q1342": "Pittsburgh", "Q12439": "Detroit", "Q34404": "New Orleans",
    "Q38022": "St. Louis", "Q43196": "Cincinnati", "Q3130": "Sydney", "Q31487": "Krakow",
}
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
FORMS = {
    "born_in": {"places": CITIES, "counts": "wd_counts.json", "members": "wd_members.json",
                "where": "{{ ?p wdt:P19 wd:{x} }} UNION {{ ?p wdt:P19 ?pl . ?pl wdt:P131 wd:{x} }}",
                "q": "Who are some {occ} born in {place}?", "n": {"test": 60, "dev": 30}},
    "studied_at": {"places": UNIVERSITIES, "counts": "wdedu_counts.json", "members": "wdedu_members.json",
                   "where": "{{ ?p wdt:P69 wd:{x} }} UNION {{ ?p wdt:P69 ?s . ?s wdt:P361 wd:{x} }}",
                   "q": "Who are some {occ} who studied at {place}?", "n": {"test": 40, "dev": 20}},
}
MIN_N, MAX_N, DEV_PER_OCC = 40, 250, 3
SPLITS = os.path.join(RAW, "wikidata_splits.json")


def members(form, occ, x):
    s = f"""SELECT DISTINCT ?p ?pLabel ?title (GROUP_CONCAT(DISTINCT ?alias; separator="|") AS ?aliases) WHERE {{
      {FORMS[form]['where'].format(x=x)}
      ?p wdt:P106 wd:{occ} .
      ?a schema:about ?p; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title .
      OPTIONAL {{ ?p skos:altLabel ?alias . FILTER(LANG(?alias) = "en") }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }} GROUP BY ?p ?pLabel ?title"""
    out = []
    for b in sparql(s):
        title = b["title"]["value"]
        raw = b["pLabel"]["value"]
        name = strip_disambig(title) if re.fullmatch(r"Q\d+", raw) else raw
        aliases = [a for a in b.get("aliases", {}).get("value", "").split("|") if a]
        out.append({"id": b["p"]["value"].rsplit("/", 1)[1], "name": name,
                    "aliases": sorted(set(aliases + [title, strip_disambig(title)]) - {name})})
    return out


def main():
    splits = load_json(SPLITS, None)
    if splits is None:
        # test = the 100 pairs fixed earlier (their members are already cached); dev = new pairs
        splits = {f: {"test": sorted(load_json(os.path.join(RAW, FORMS[f]["members"]), {}))} for f in FORMS}
        rng = random.Random(0)
        for f, cfg in FORMS.items():
            used = set(splits[f]["test"])
            by_occ = {}
            for occ, x, n in load_json(os.path.join(RAW, cfg["counts"]), []):
                if MIN_N <= n <= MAX_N and f"{occ}|{x}" not in used:
                    by_occ.setdefault(occ, []).append(f"{occ}|{x}")
            cand = []
            for occ in sorted(by_occ):
                c = sorted(by_occ[occ])
                rng.shuffle(c)
                cand += c[:DEV_PER_OCC]
            rng.shuffle(cand)
            splits[f]["dev"] = sorted(cand[:cfg["n"]["dev"]])
        save_json(splits, SPLITS)
    items = []
    for f, cfg in FORMS.items():
        mpath = os.path.join(RAW, cfg["members"])
        mem = load_json(mpath, {})
        for split in ("dev", "test"):
            for key in splits[f][split]:
                if key not in mem:
                    occ, x = key.split("|")
                    mem[key] = members(f, occ, x)
                    save_json(mem, mpath)
                    time.sleep(0.5)
        sl = sitelinks_by_qid({m["id"] for k in mem for m in mem[k]}, os.path.join(RAW, "sitelinks_by_qid.json"))
        for split in ("dev", "test"):
            for key in splits[f][split]:
                occ, x = key.split("|")
                ans = [{"id": m["id"], "name": m["name"],
                        "aliases": sorted(set(m.get("aliases", [])) | ({m["title"], strip_disambig(m["title"])} if m.get("title") else set()) - {m["name"]}),
                        "popularity": sl.get(m["id"])} for m in mem[key]]
                items.append({"dataset": "wikidata", "split": split,
                              "question": cfg["q"].format(occ=OCCUPATIONS[occ], place=cfg["places"][x]),
                              "answers": ans, "meta": {"form": f, "occupation": occ, "place": x}})
    items.sort(key=lambda it: (it["split"], it["meta"]["form"], it["question"]))
    for i, it in enumerate(items):
        it["qid"] = f"wikidata_{it['split']}_{i:03d}"
    items = [{"qid": it["qid"], **{k: v for k, v in it.items() if k != "qid"}} for it in items]
    write_jsonl(items, os.path.join(DATA, "wikidata.jsonl"))
    for split in ("dev", "test"):
        xs = [len(it["answers"]) for it in items if it["split"] == split]
        print(split, len(xs), "questions; answers per question", min(xs), "-", max(xs))


if __name__ == "__main__":
    main()
