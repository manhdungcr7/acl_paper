"""Add a third popularity measure: how often each answer's name occurs in OLMo-2's
pretraining corpus (olmo-mix-1124, pretraining only), counted exactly with the public
infini-gram API (field `popularity_olmo`). Wikidata answers only: QUEST titles are often
ordinary words ("Up", "Her", "Crash") whose raw counts mostly count other uses, so the
field is None there. A name whose count could not be fetched is also None (not 0).
    python scripts/add_olmo_counts.py
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "raw", "olmo_mix_counts.json")
API = "https://api.infini-gram.io/"
INDEX = "v4_olmo-mix-1124_llama"
WORKERS = 4                     # small, polite concurrency
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "s"):
        LOCAL.s = requests.Session()
        LOCAL.s.headers.update({"User-Agent": "acl-enumeration-research/0.1 (academic research script)"})
    return LOCAL.s


def count(name):
    for k in range(5):
        try:
            r = session().post(API, json={"index": INDEX, "query_type": "count", "query": name}, timeout=60)
            if r.status_code == 200 and "count" in r.json():
                time.sleep(0.1)
                return int(r.json()["count"])
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (k + 1))
    return None


def surface(e):
    return re.sub(r"\s*\([^)]*\)\s*$", "", e["name"]).strip()


def main():
    files = [os.path.join(ROOT, "data", f) for f in ("wikidata.jsonl", "quest.jsonl")]
    items = {f: [json.loads(l) for l in open(f, encoding="utf-8")] for f in files}
    names = sorted({surface(e) for its in items.values() for it in its if it["dataset"] != "quest"
                    for e in it["gold"] + it["wrong"]})
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    todo = [n for n in names if n and n not in cache]
    print(f"{len(names)} names, {len(todo)} to count", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (n, c) in enumerate(zip(todo, ex.map(count, todo))):
            if c is not None:
                cache[n] = c
            if i % 500 == 499:
                json.dump(cache, open(CACHE, "w", encoding="utf-8"))
                print(f"  {i + 1}/{len(todo)}", flush=True)
    json.dump(cache, open(CACHE, "w", encoding="utf-8"))
    missing = 0
    for f, its in items.items():
        for it in its:
            for e in it["gold"] + it["wrong"]:
                if it["dataset"] == "quest":
                    e["popularity_olmo"] = None
                else:
                    e["popularity_olmo"] = cache.get(surface(e))
                    missing += e["popularity_olmo"] is None
        with open(f, "w", encoding="utf-8") as fh:
            for it in its:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"done; {missing} Wikidata answers without a count")


if __name__ == "__main__":
    main()
