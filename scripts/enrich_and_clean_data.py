"""In-place hygiene and ground-truth condition enrichment for committed evaluation data.

1. Replaces all Wikidata Q-ID fallback labels (e.g. "Q18507707") in data/raw/*_members.json
   and data/wikidata.jsonl with clean human names stripped from their English Wikipedia titles,
   preserving all existing popularity metrics (sitelinks, pageviews_en, olmo_count) and aliases.
2. Populates canonical Boolean ground-truth condition fields (`gt_op`, `gt_pos_conditions`,
   `gt_neg_conditions`) in both data/wikidata.jsonl and data/quest.jsonl (from raw QUEST
   `<mark>...</mark>` annotations) for Diagnostic D3 and oracle-decomposition upper bounds.
   NOTE: Inference-time P3 never reads `gt_*` fields unless `factored_oracle=True` is explicitly
   requested in ablation; default P3 self-parses `item["question"]` closed-book.

Usage:
    python scripts/enrich_and_clean_data.py
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_data import DATA, RAW, _parse_quest_gt_conditions, _strip


def _clean_entity(e):
    changed = False
    if re.fullmatch(r"Q\d+", e.get("name", "")):
        title = e.get("title", "")
        clean = _strip(title)
        if clean and not re.fullmatch(r"Q\d+", clean):
            e["name"] = clean
            aliases = list(e.get("aliases", []))
            if title and title != clean and title not in aliases:
                aliases.append(title)
            e["aliases"] = aliases
            changed = True
    return changed


def clean_raw_members():
    for fname in ("wd_members.json", "wdedu_members.json"):
        p = os.path.join(RAW, fname)
        if not os.path.exists(p):
            continue
        mem = json.load(open(p, encoding="utf-8"))
        n_fixed = 0
        for ents in mem.values():
            for e in ents:
                n_fixed += _clean_entity(e)
        json.dump(mem, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{fname}: cleaned {n_fixed} raw member entries")


def clean_and_enrich_wikidata():
    p = os.path.join(DATA, "wikidata.jsonl")
    items = [json.loads(l) for l in open(p, encoding="utf-8")]
    olmo_cache_p = os.path.join(RAW, "olmo_mix_counts.json")
    olmo_cache = json.load(open(olmo_cache_p, encoding="utf-8")) if os.path.exists(olmo_cache_p) else {}
    n_fixed = 0
    for it in items:
        for k in ("gold", "wrong", "wrong_head"):
            for e in it.get(k, []):
                if _clean_entity(e):
                    n_fixed += 1
                    surf = _strip(e["name"])
                    e["popularity_olmo"] = olmo_cache.get(surf)
        q = it["question"]
        plural = it["answer_type"]
        if it.get("relation") == "educated_at":
            m = re.match(r"^Who are some .+ who studied at (.+)\?$", q)
            uni = m.group(1) if m else ""
            it["gt_op"] = "and"
            it["gt_pos_conditions"] = [f"Who are some {plural}?", f"Who are some people who studied at {uni}?"]
            it["gt_neg_conditions"] = []
        else:
            it.setdefault("relation", "born_in")
            m = re.match(r"^Who are some .+ born in (.+)\?$", q)
            city = m.group(1) if m else ""
            it["gt_op"] = "and"
            it["gt_pos_conditions"] = [f"Who are some {plural}?", f"Who are some people born in {city}?"]
            it["gt_neg_conditions"] = []
    with open(p, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wikidata.jsonl: cleaned {n_fixed} entity instances across {len(items)} questions")


def enrich_quest():
    p = os.path.join(DATA, "quest.jsonl")
    items = [json.loads(l) for l in open(p, encoding="utf-8")]
    raw_by_split = {}
    for split, rname in (("dev", "quest_val.jsonl"), ("test", "quest_test.jsonl")):
        rp = os.path.join(RAW, rname)
        raw_by_split[split] = [json.loads(l) for l in open(rp, encoding="utf-8")]

    matched = 0
    for it in items:
        plural = it["answer_type"]
        q_txt = it["question"]
        found = None
        for rx in raw_by_split[it["split"]]:
            rq = rx["query"]
            cand = f"Name some {plural}: {rq}." if not rq.lower().startswith(plural) else f"Name some {rq}."
            if cand == q_txt:
                found = rx
                break
        if found is None:
            raise RuntimeError(f"Unmatched QUEST question: {it['qid']} -> {q_txt}")
        gt_op, gt_pos, gt_neg = _parse_quest_gt_conditions(plural, found)
        it["gt_op"] = gt_op
        it["gt_pos_conditions"] = gt_pos
        it["gt_neg_conditions"] = gt_neg
        matched += 1

    with open(p, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"quest.jsonl: enriched {matched}/{len(items)} questions with ground-truth Boolean conditions")


if __name__ == "__main__":
    clean_raw_members()
    clean_and_enrich_wikidata()
    enrich_quest()
