"""Add a second popularity measure: English Wikipedia page views over the last 60 days
(field `popularity_en`), used to check that answers do not depend on the sitelink measure.

Polite by design: one request per second, 50 titles per request, serial.
    python scripts/add_english_pageviews.py
"""
import json
import os
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "raw", "pageviews_en_60d.json")
API = "https://en.wikipedia.org/w/api.php"
S = requests.Session()
S.headers.update({"User-Agent": "acl-enumeration-research/0.1 (academic research script)"})


def fetch(titles):
    params = {"action": "query", "prop": "pageviews", "pvipdays": 60, "format": "json",
              "formatversion": 2, "redirects": 1, "titles": "|".join(titles), "maxlag": 5}
    for k in range(6):
        r = S.get(API, params=params, timeout=60)
        if r.status_code == 200 and "query" in r.json():
            q = r.json()["query"]
            back = {}
            for m in q.get("normalized", []) + q.get("redirects", []):
                back[m["to"]] = back.get(m["from"], m["from"])
            out = {}
            for p in q.get("pages", []):
                views = sum(v or 0 for v in (p.get("pageviews") or {}).values())
                t = p["title"]
                out[back.get(t, t)] = views
                out[t] = views
            return out
        time.sleep(30 * (k + 1))          # back off hard on any refusal
    raise RuntimeError(f"pageviews refused: {r.status_code}")


def main():
    files = [os.path.join(ROOT, "data", f) for f in ("wikidata.jsonl", "quest.jsonl")]
    items = {f: [json.loads(l) for l in open(f, encoding="utf-8")] for f in files}
    titles = sorted({e["title"] for its in items.values() for it in its
                     for e in it["gold"] + it["wrong"] if e.get("title")})
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    todo = [t for t in titles if t not in cache]
    print(f"{len(titles)} titles, {len(todo)} to fetch (~{len(todo)//50} requests)", flush=True)
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        got = fetch(chunk)
        for t in chunk:
            cache[t] = got.get(t, 0)
        if (i // 50) % 20 == 0:
            json.dump(cache, open(CACHE, "w", encoding="utf-8"))
            print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
        time.sleep(1.0)
    json.dump(cache, open(CACHE, "w", encoding="utf-8"))
    for f, its in items.items():
        for it in its:
            for e in it["gold"] + it["wrong"]:
                e["popularity_en"] = cache.get(e.get("title"), 0)
        with open(f, "w", encoding="utf-8") as fh:
            for it in its:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("done")


if __name__ == "__main__":
    main()
