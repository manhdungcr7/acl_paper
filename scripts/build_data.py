"""Build the evaluation data used by every experiment (runs on CPU, needs internet).

Outputs (committed to the repo so that GPU notebooks need no network):
  data/wikidata.jsonl   constrained one-to-many questions built from Wikidata
  data/quest.jsonl      QUEST queries (dev = official val subset, test = test subset)

Each line:
  {qid, dataset, split, question, q_bar, q_super, q_inv, answer_type,
   gold:  [{id, name, aliases, title, popularity}],
   wrong: [{id, name, aliases, title, popularity}]}

popularity = number of Wikipedia language editions (Wikidata sitelinks) of the entity.

`gold` is the full reference answer set (used for recall); `wrong` are same-type
answers known not to satisfy the condition, matched in popularity to a sample of
gold answers (used by E1/E2 scoring).

Usage:  python scripts/build_data.py            (both datasets)
"""
import json
import os
import random
import re
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
UA = "acl-enumeration-research/0.1 (academic research script)"
SPARQL = "https://query.wikidata.org/sparql"
SEED = 13
MAX_SCORED_GOLD = 100        # gold answers sampled per question for E1/E2 scoring
QUEST_DEV_N, QUEST_TEST_N = 100, 400

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
_session = requests.Session()
_session.headers.update({"User-Agent": UA})


def sparql(query, tries=5):
    for k in range(tries):
        try:
            r = _session.get(SPARQL, params={"query": query},
                             headers={"Accept": "application/sparql-results+json"}, timeout=120)
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(10 * (k + 1))
                continue
            r.raise_for_status()
        except requests.RequestException:
            time.sleep(10 * (k + 1))
    raise RuntimeError("SPARQL failed:\n" + query[:300])


def _batches(xs, n):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def sitelinks_by_qid(qids, cache_path):
    """Popularity = number of Wikipedia language editions with an article (Wikidata sitelinks)."""
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    todo = sorted({q for q in qids if q not in cache})
    print(f"sitelinks(qid): {len(cache)} cached, {len(todo)} to fetch", flush=True)
    for chunk in _batches(todo, 300):
        vals = " ".join("wd:" + q for q in chunk)
        for b in sparql(f"SELECT ?p ?sl WHERE {{ VALUES ?p {{ {vals} }} ?p wikibase:sitelinks ?sl }}"):
            cache[b["p"]["value"].rsplit("/", 1)[1]] = int(b["sl"]["value"])
        for q in chunk:
            cache.setdefault(q, 0)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
        time.sleep(1.0)
    return cache


def sitelinks_by_title(titles, cache_path):
    """Sitelink count of the Wikidata item linked to each English Wikipedia title."""
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    todo = sorted({t for t in titles if t and t not in cache})
    print(f"sitelinks(title): {len(cache)} cached, {len(todo)} to fetch", flush=True)
    for chunk in _batches(todo, 150):
        vals = " ".join(json.dumps(t, ensure_ascii=False) + "@en" for t in chunk)
        q = f"""SELECT ?title ?sl WHERE {{ VALUES ?title {{ {vals} }}
              ?a schema:name ?title; schema:isPartOf <https://en.wikipedia.org/>; schema:about ?p .
              ?p wikibase:sitelinks ?sl }}"""
        for b in sparql(q):
            cache[b["title"]["value"]] = int(b["sl"]["value"])
        for t in chunk:
            cache.setdefault(t, 0)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
        time.sleep(1.0)
    return cache


# ---------------------------------------------------------------------------
# Popularity-matched wrong answers
# ---------------------------------------------------------------------------
def matched_wrong(gold_sample, pool, rng):
    """For each sampled gold answer, take the unused pool entity closest in log popularity."""
    import math
    pool = sorted(pool, key=lambda e: e["popularity"])
    keys = [math.log1p(e["popularity"]) for e in pool]
    used, out = set(), []
    import bisect
    for g in sorted(gold_sample, key=lambda e: rng.random()):
        k = math.log1p(g["popularity"])
        i = bisect.bisect_left(keys, k)
        best = None
        for d in range(0, len(pool)):
            for j in (i - d, i + d):
                if 0 <= j < len(pool) and j not in used:
                    best = j
                    break
            if best is not None:
                break
        if best is None:
            break
        used.add(best)
        out.append(pool[best])
    return out


def sample_gold(gold, rng):
    """Stratified (by popularity quintile within question) sample of at most MAX_SCORED_GOLD."""
    if len(gold) <= MAX_SCORED_GOLD:
        return list(gold)
    g = sorted(gold, key=lambda e: e["popularity"])
    n, k = len(g), 5
    out = []
    for b in range(k):
        chunk = g[b * n // k:(b + 1) * n // k]
        out += rng.sample(chunk, min(len(chunk), MAX_SCORED_GOLD // k))
    return out


# ---------------------------------------------------------------------------
# Wikidata questions: "Who are some <occupation> born in <city>?"
# ---------------------------------------------------------------------------
OCCUPATIONS = {  # QID: (plural label)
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
MIN_N, MAX_N, PER_OCC, MAX_Q = 40, 250, 6, 60

BORN_IN = "{{ ?p wdt:P19 wd:{c} }} UNION {{ ?p wdt:P19 ?pl . ?pl wdt:P131 wd:{c} }}"


def wd_counts():
    occ_values = " ".join("wd:" + q for q in OCCUPATIONS)
    rows = []
    for c, cname in CITIES.items():
        s = f"""SELECT ?occ (COUNT(DISTINCT ?p) AS ?n) WHERE {{
          VALUES ?occ {{ {occ_values} }}
          {BORN_IN.format(c=c)}
          ?p wdt:P106 ?occ .
          ?a schema:about ?p; schema:isPartOf <https://en.wikipedia.org/>.
        }} GROUP BY ?occ"""
        for b in sparql(s):
            rows.append((b["occ"]["value"].rsplit("/", 1)[1], c, int(b["n"]["value"])))
        time.sleep(0.5)
    return rows


def wd_members(occ, city):
    s = f"""SELECT DISTINCT ?p ?pLabel ?title (GROUP_CONCAT(DISTINCT ?alias; separator="|") AS ?aliases) WHERE {{
      {BORN_IN.format(c=city)}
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
        out.append({
            "id": b["p"]["value"].rsplit("/", 1)[1],
            "name": name,
            "aliases": aliases,
            "title": title,
        })
    return out


def build_wikidata():
    rng = random.Random(SEED)
    counts_path = os.path.join(RAW, "wd_counts.json")
    if os.path.exists(counts_path):
        rows = json.load(open(counts_path))
    else:
        rows = wd_counts()
        json.dump(rows, open(counts_path, "w"))
    # choose pairs: per occupation, cities with MIN_N<=n<=MAX_N, spread, at most PER_OCC
    by_occ = {}
    for occ, c, n in rows:
        if MIN_N <= n <= MAX_N:
            by_occ.setdefault(occ, []).append((c, n))
    pairs = []
    for occ in OCCUPATIONS:
        cand = sorted(by_occ.get(occ, []))
        rng.shuffle(cand)
        if len(cand) >= 4:   # need sibling cities to draw wrong answers from
            pairs += [(occ, c) for c, _ in cand[:PER_OCC]]
    rng.shuffle(pairs)
    pairs = sorted(pairs[:MAX_Q])
    print(f"wikidata: {len(pairs)} questions selected", flush=True)

    members_path = os.path.join(RAW, "wd_members.json")
    members = json.load(open(members_path)) if os.path.exists(members_path) else {}
    for occ, c in pairs:
        key = f"{occ}|{c}"
        if key not in members:
            members[key] = wd_members(occ, c)
            json.dump(members, open(members_path, "w"))
            time.sleep(0.5)
    pv = sitelinks_by_qid([m["id"] for k in members for m in members[k]],
                          os.path.join(RAW, "sitelinks_wikidata.json"))
    for k in members:
        for m in members[k]:
            m["popularity"] = pv.get(m["id"], 0)

    items = []
    for i, (occ, c) in enumerate(pairs):
        plural, city = OCCUPATIONS[occ], CITIES[c]
        gold = members[f"{occ}|{c}"]
        gold_ids = {g["id"] for g in gold}
        pool = {}
        for occ2, c2 in pairs:
            if occ2 == occ and c2 != c:
                for m in members[f"{occ2}|{c2}"]:
                    if m["id"] not in gold_ids:
                        pool[m["id"]] = m
        scored = sample_gold(gold, rng)
        wrong = matched_wrong(scored, list(pool.values()), rng)
        items.append({
            "qid": f"wd_{i:03d}", "dataset": "wikidata", "split": "test", "relation": "born_in",
            "question": f"Who are some {plural} born in {city}?",
            "q_bar": f"Who are some {plural}?",
            "q_super": "Who are some people?",
            "q_inv": f"Who are some {plural} who were not born in {city}?",
            "answer_type": plural,
            "gt_op": "and",
            "gt_pos_conditions": [f"Who are some {plural}?", f"Who are some people born in {city}?"],
            "gt_neg_conditions": [],
            "gold": gold, "scored_gold_ids": [g["id"] for g in scored], "wrong": wrong,
        })
    return items


# ---------------------------------------------------------------------------
# QUEST
# ---------------------------------------------------------------------------
QUEST_TYPE = {"films": ("films", "works"), "books": ("books", "works"),
              "plants": ("plants", "organisms"), "animals": ("animals", "organisms")}


def _strip(title):
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def _fmt_quest_clause(plural, clause):
    clause = clause.strip()
    return f"Name some {plural}: {clause}." if not clause.lower().startswith(plural) else f"Name some {clause}."


def _parse_quest_gt_conditions(plural, ex):
    tpl = ex["metadata"]["template"]
    marks = [_fmt_quest_clause(plural, m) for m in re.findall(r"<mark>(.*?)</mark>", ex.get("original_query", ""))]
    if tpl == "_":
        return "single", marks, []
    if tpl in ("_ that are also _", "_ that are also both _ and _"):
        return "and", marks, []
    if tpl in ("_ or _", "_ or _ or _"):
        return "or", marks, []
    if tpl in ("_ that are not _", "_ that are also _ but not _"):
        return "and_not", marks[:-1], marks[-1:]
    return ("single" if len(marks) <= 1 else "and"), marks, []


def build_quest():
    rng = random.Random(SEED)
    files = {s: os.path.join(RAW, f"quest_{s}.jsonl") for s in ("train", "val", "test")}
    for s, p in files.items():
        if not os.path.exists(p):
            r = _session.get(f"https://storage.googleapis.com/gresearch/quest/{s}.jsonl", timeout=120)
            r.raise_for_status()
            open(p, "w", encoding="utf-8").write(r.text)
    data = {s: [json.loads(l) for l in open(p, encoding="utf-8")] for s, p in files.items()}
    dev = rng.sample(data["val"], QUEST_DEV_N)
    test = rng.sample(data["test"], QUEST_TEST_N)
    # wrong-answer pools per domain from every split
    pool_titles = {}
    for s in data:
        for ex in data[s]:
            pool_titles.setdefault(ex["metadata"]["domain"], set()).update(ex["docs"])
    chosen = [("dev", ex) for ex in dev] + [("test", ex) for ex in test]
    # candidate wrong titles: sample per domain to bound the number of lookups
    pool_sample = {d: sorted(rng.sample(sorted(t), min(len(t), 3000))) for d, t in pool_titles.items()}
    need = {t for _, ex in chosen for t in ex["docs"]} | {t for d in pool_sample for t in pool_sample[d]}
    pv = sitelinks_by_title(need, os.path.join(RAW, "sitelinks_quest.json"))

    def ent(t):
        return {"id": t, "name": _strip(t), "aliases": [t] if _strip(t) != t else [],
                "title": t, "popularity": pv.get(t, 0)}

    items = []
    for i, (split, ex) in enumerate(chosen):
        dom = ex["metadata"]["domain"]
        plural, sup = QUEST_TYPE[dom]
        gold = [ent(t) for t in ex["docs"]]
        gold_set = set(ex["docs"])
        pool = [ent(t) for t in pool_sample[dom] if t not in gold_set]
        scored = sample_gold(gold, rng)
        wrong = matched_wrong(scored, pool, rng)
        gt_op, gt_pos, gt_neg = _parse_quest_gt_conditions(plural, ex)
        items.append({
            "qid": f"quest_{split}_{i:04d}", "dataset": "quest", "split": split,
            "question": f"Name some {plural}: {ex['query']}." if not ex["query"].lower().startswith(plural) else f"Name some {ex['query']}.",
            "q_bar": f"Name some {plural}.",
            "q_super": f"Name some {sup}.",
            "q_inv": f"Name some {plural} that do not match this description: {ex['query']}.",
            "answer_type": plural, "template": ex["metadata"]["template"],
            "n_conditions": ex["metadata"]["template"].count("_"),
            "gt_op": gt_op, "gt_pos_conditions": gt_pos, "gt_neg_conditions": gt_neg,
            "gold": gold, "scored_gold_ids": [g["id"] for g in scored], "wrong": wrong,
        })
    return items


def write(items, name):
    p = os.path.join(DATA, name)
    with open(p, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {p}: {len(items)} questions, "
          f"{sum(len(x['gold']) for x in items)} gold, {sum(len(x['wrong']) for x in items)} wrong")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    which = sys.argv[1:] or ["wikidata", "quest"]
    if "wikidata" in which:
        write(build_wikidata(), "wikidata.jsonl")
    if "quest" in which:
        write(build_quest(), "quest.jsonl")
