"""Small helpers for Wikidata / Wikipedia lookups used by the build scripts (CPU, internet).
All requests are serial and rate-limited; results are cached in data/raw/."""
import json
import os
import re
import time
import unicodedata

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
UA = "setqa-research/0.1 (academic research script)"
SPARQL = "https://query.wikidata.org/sparql"
WIKI_API = "https://en.wikipedia.org/w/api.php"

S = requests.Session()
S.headers.update({"User-Agent": UA})


def load_json(path, default):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else default


def save_json(obj, path):
    json.dump(obj, open(path, "w", encoding="utf-8"), ensure_ascii=False)


def batches(xs, n):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def sparql(query, tries=5):
    for k in range(tries):
        try:
            r = S.get(SPARQL, params={"query": query},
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


def sitelinks_by_qid(qids, cache_path):
    """Popularity = number of Wikipedia language editions with an article (Wikidata sitelinks)."""
    cache = load_json(cache_path, {})
    todo = sorted({q for q in qids if q and q not in cache})
    print(f"sitelinks(qid): {len(cache)} cached, {len(todo)} to fetch", flush=True)
    for chunk in batches(todo, 300):
        vals = " ".join("wd:" + q for q in chunk)
        for b in sparql(f"SELECT ?p ?sl WHERE {{ VALUES ?p {{ {vals} }} ?p wikibase:sitelinks ?sl }}"):
            cache[b["p"]["value"].rsplit("/", 1)[1]] = int(b["sl"]["value"])
        for q in chunk:
            cache.setdefault(q, None)
        save_json(cache, cache_path)
        time.sleep(1.0)
    return cache


def qid_by_title(titles, cache_path):
    """English Wikipedia title -> Wikidata QID, following redirects (MediaWiki API, 50/request).
    Unresolved titles map to None."""
    cache = load_json(cache_path, {})
    todo = sorted({t for t in titles if t and t not in cache})
    print(f"qid(title): {len(cache)} cached, {len(todo)} to fetch", flush=True)
    for i, chunk in enumerate(batches(todo, 50)):
        for k in range(5):
            try:
                r = S.get(WIKI_API, params={"action": "query", "format": "json", "redirects": 1,
                                            "prop": "pageprops", "ppprop": "wikibase_item",
                                            "titles": "|".join(chunk)}, timeout=60)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(10 * (k + 1))
        q = r.json().get("query", {})
        # map every requested title through normalization and redirects to its final page
        alias = {t: t for t in chunk}
        for n in q.get("normalized", []):
            alias = {t: (n["to"] if v == n["from"] else v) for t, v in alias.items()}
        for n in q.get("redirects", []):
            alias = {t: (n["to"] if v == n["from"] else v) for t, v in alias.items()}
        page_qid = {p.get("title"): p.get("pageprops", {}).get("wikibase_item")
                    for p in q.get("pages", {}).values()}
        for t in chunk:
            cache[t] = page_qid.get(alias[t])
        if i % 20 == 0:
            save_json(cache, cache_path)
        time.sleep(1.0)
    save_json(cache, cache_path)
    return cache


def aliases_by_qid(qids, cache_path):
    """QID -> [English label + English aliases] (used for matching model outputs)."""
    cache = load_json(cache_path, {})
    todo = sorted({q for q in qids if q and q not in cache})
    print(f"aliases(qid): {len(cache)} cached, {len(todo)} to fetch", flush=True)
    for chunk in batches(todo, 200):
        vals = " ".join("wd:" + q for q in chunk)
        res = sparql(f"""SELECT ?p ?l WHERE {{ VALUES ?p {{ {vals} }}
              {{ ?p rdfs:label ?l }} UNION {{ ?p skos:altLabel ?l }} FILTER(LANG(?l) = "en") }}""")
        got = {}
        for b in res:
            got.setdefault(b["p"]["value"].rsplit("/", 1)[1], []).append(b["l"]["value"])
        for q in chunk:
            cache[q] = sorted(set(got.get(q, [])))
        save_json(cache, cache_path)
        time.sleep(1.0)
    return cache


def strip_disambig(title):
    """'Heat (manga)' -> 'Heat'."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def clean_text(s):
    s = s.replace("[[", "").replace("]]", "")
    return unicodedata.normalize("NFC", s).strip()


def write_jsonl(items, path):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} -> {os.path.relpath(path, ROOT)}")
