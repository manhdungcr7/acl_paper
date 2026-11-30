"""Quadrant-4 Wikidata Set-QA Benchmark -> data/wikidata.jsonl (50 dev / 100 test).

Designed for Single-Answer Sampling evaluation (Quadrant 4 of Kirsten et al., arXiv:2609.04835:
correctly specified, finite entity sets where models possess strong head knowledge alongside a
genuine encyclopedic long tail).

Five balanced domains (complete English-Wikipedia-linked sets with 12 <= |G| <= 350):
  1. `award`   : Human laureates of major international prizes (Nobel, Turing, Fields, Oscars, Ballon d'Or...)
  2. `film`    : Feature films directed by major directors (Spielberg, Scorsese, Hitchcock, Nolan, Kubrick...)
  3. `book`    : Literary works written by major authors (Dickens, Christie, Verne, Tolstoy, Twain...)
  4. `world`   : Geographic, political, and scientific sets (sovereign states, U.S./German/Indian states,
                 chemical elements, IAU constellations, U.S. Presidents, U.K. Prime Ministers, National Parks...)
  5. `people`  : Notable scientists, composers, writers, and leaders educated at premier universities
                 or born in major world capitals (selected by highest head sitelink prominence).

Stratified split: 50 `dev` + 100 `test` = 150 questions (`1:2` ratio within every domain).
    python scripts/build_wikidata.py
"""
import os
import random
import re
import time

from wiki import (DATA, RAW, aliases_by_qid, load_json, save_json,
                  sitelinks_by_qid, sparql, strip_disambig, write_jsonl)

MIN_N, MAX_N = 12, 350
Q4_CACHE = os.path.join(RAW, "wd_q4_members.json")

AWARDS = [
    ("award_nobel_physics", "Who won the Nobel Prize in Physics?", "Q38104"),
    ("award_nobel_chem", "Who won the Nobel Prize in Chemistry?", "Q44585"),
    ("award_nobel_med", "Who won the Nobel Prize in Physiology or Medicine?", "Q80061"),
    ("award_nobel_lit", "Who won the Nobel Prize in Literature?", "Q37922"),
    ("award_nobel_peace", "Who won the Nobel Peace Prize?", "Q35637"),
    ("award_nobel_econ", "Who won the Nobel Memorial Prize in Economic Sciences?", "Q47170"),
    ("award_turing", "Who won the Turing Award?", "Q185667"),
    ("award_fields", "Who won the Fields Medal?", "Q28835"),
    ("award_abel", "Who won the Abel Prize?", "Q188184"),
    ("award_oscar_dir", "Who won the Academy Award for Best Director?", "Q103916"),
    ("award_oscar_actor", "Who won the Academy Award for Best Actor?", "Q103917"),
    ("award_oscar_actress", "Who won the Academy Award for Best Actress?", "Q103618"),
    ("award_oscar_sup_actor", "Who won the Academy Award for Best Supporting Actor?", "Q106291"),
    ("award_oscar_sup_actress", "Who won the Academy Award for Best Supporting Actress?", "Q106301"),
    ("award_ballon_dor", "Who won the Ballon d'Or?", "Q166177"),
    ("award_pulitzer_bio", "Who won the Pulitzer Prize for Biography or Autobiography?", "Q832424"),
    ("award_copley", "Who won the Copley Medal?", "Q28003"),
    ("award_pritzker", "Who won the Pritzker Architecture Prize?", "Q131406"),
]

DIRECTORS = [
    ("Q8877", "Steven Spielberg"), ("Q41148", "Martin Scorsese"), ("Q7374", "Alfred Hitchcock"),
    ("Q25191", "Christopher Nolan"), ("Q2001", "Stanley Kubrick"), ("Q3772", "Quentin Tarantino"),
    ("Q56005", "Ridley Scott"), ("Q55400", "Hayao Miyazaki"), ("Q8006", "Akira Kurosawa"),
    ("Q42574", "James Cameron"), ("Q56094", "Francis Ford Coppola"), ("Q184903", "David Fincher"),
    ("Q56008", "Tim Burton"), ("Q43203", "Clint Eastwood"), ("Q51547", "Billy Wilder"),
    ("Q7546", "Ingmar Bergman"), ("Q7371", "Federico Fellini"), ("Q51566", "Spike Lee"),
    ("Q51552", "Roman Polanski"), ("Q189526", "Brian De Palma"), ("Q51559", "Sidney Lumet"),
    ("Q179497", "Oliver Stone"), ("Q4465", "Peter Jackson"), ("Q219124", "Guillermo del Toro"),
    ("Q55432", "Wes Anderson"), ("Q2071", "David Lynch"), ("Q187364", "Robert Zemeckis"),
    ("Q103646", "Ron Howard"), ("Q134867", "Danny Boyle"), ("Q160726", "Ang Lee"),
    ("Q55171", "Pedro Almodovar"), ("Q51492", "John Ford"), ("Q53001", "Francois Truffaut"),
    ("Q315484", "Park Chan-wook"), ("Q55430", "Zhang Yimou"), ("Q51525", "Milos Forman"),
]

AUTHORS = [
    ("Q35064", "Agatha Christie"), ("Q47087", "Arthur C. Clarke"), ("Q35610", "Arthur Conan Doyle"),
    ("Q42511", "H. G. Wells"), ("Q123078", "Robert A. Heinlein"), ("Q7243", "Leo Tolstoy"),
    ("Q33977", "Jules Verne"), ("Q25161", "Roald Dahl"), ("Q23434", "Ernest Hemingway"),
    ("Q210059", "Neil Gaiman"), ("Q181659", "Ursula K. Le Guin"), ("Q7245", "Mark Twain"),
    ("Q183492", "Margaret Atwood"), ("Q49074", "Kurt Vonnegut"), ("Q5686", "Charles Dickens"),
    ("Q535", "Victor Hugo"), ("Q82925", "Joseph Conrad"), ("Q38392", "William Faulkner"),
    ("Q39212", "John Steinbeck"), ("Q991", "Fyodor Dostoevsky"), ("Q38337", "Alexandre Dumas"),
    ("Q134798", "Haruki Murakami"), ("Q37767", "Jack London"), ("Q37030", "Thomas Mann"),
    ("Q25973", "Hermann Hesse"), ("Q72334", "Toni Morrison"), ("Q272610", "Cormac McCarthy"),
]

WORLD_SETS = [
    ("world_us_states", "What is a U.S. state?", "?p wdt:P31 wd:Q35657 ."),
    ("world_de_states", "What is a federated state of Germany?", "?p wdt:P31 wd:Q1221156 ."),
    ("world_in_states", "What is a state of India?", "?p wdt:P31 wd:Q13390680 ."),
    ("world_br_states", "What is a federative unit of Brazil?", "?p wdt:P31 wd:Q485258 ."),
    ("world_it_regions", "What is a region of Italy?", "?p wdt:P31 wd:Q16110 ."),
    ("world_es_comms", "What is an autonomous community of Spain?", "?p wdt:P31 wd:Q10742 ."),
    ("world_jp_prefs", "What is a prefecture of Japan?", "?p wdt:P31 wd:Q50337 ."),
    ("world_ch_cantons", "What is a canton of Switzerland?", "?p wdt:P31 wd:Q23058 ."),
    ("world_eu_countries", "What is a sovereign state in Europe?", "?p wdt:P31 wd:Q3624078 ; wdt:P30 wd:Q46 ."),
    ("world_af_countries", "What is a sovereign state in Africa?", "?p wdt:P31 wd:Q3624078 ; wdt:P30 wd:Q15 ."),
    ("world_as_countries", "What is a sovereign state in Asia?", "?p wdt:P31 wd:Q3624078 ; wdt:P30 wd:Q48 ."),
    ("world_na_countries", "What is a sovereign state in North America?", "?p wdt:P31 wd:Q3624078 ; wdt:P30 wd:Q49 ."),
    ("world_eu_members", "What is a member state of the European Union?", "wd:Q458 wdt:P150 ?p . ?p wdt:P31 wd:Q3624078 ."),
    ("world_nato", "What is a member state of NATO?", "?p wdt:P463 wd:Q7184 ; wdt:P31 wd:Q3624078 ."),
    ("world_oecd", "What is a member state of the OECD?", "?p wdt:P463 wd:Q41550 ; wdt:P31 wd:Q3624078 ."),
    ("world_elements", "What is a chemical element?", "?p wdt:P31 wd:Q11344 ."),
    ("world_constellations", "What is a modern IAU constellation?", "?p wdt:P31 wd:Q8928 ."),
    ("world_us_pres", "Who served as President of the United States?", "?p wdt:P39 wd:Q11696 ; wdt:P31 wd:Q5 ."),
    ("world_uk_pm", "Who served as Prime Minister of the United Kingdom?", "?p wdt:P39 wd:Q14211 ; wdt:P31 wd:Q5 ."),
    ("world_ca_pm", "Who served as Prime Minister of Canada?", "?p wdt:P39 wd:Q839078 ; wdt:P31 wd:Q5 ."),
    ("world_fr_pres", "Who served as President of France?", "?p wdt:P39 wd:Q191954 ; wdt:P31 wd:Q5 ."),
    ("world_us_vp", "Who served as Vice President of the United States?", "?p wdt:P39 wd:Q11699 ; wdt:P31 wd:Q5 ."),
    ("world_us_cj", "Who served as Chief Justice of the United States?", "?p wdt:P39 wd:Q11147 ; wdt:P31 wd:Q5 ."),
    ("world_us_parks", "What is a National Park of the United States?", "?p wdt:P31 wd:Q34918903 ."),
    ("world_best_pic", "Which film won the Academy Award for Best Picture?", "?p wdt:P166 wd:Q102427 ."),
    ("world_palme_dor", "Which film won the Palme d'Or?", "?p wdt:P166 wd:Q179808 ."),
    ("world_booker", "Which novel won the Booker Prize?", "?p wdt:P166 wd:Q160082 ."),
    ("world_hugo", "Which novel won the Hugo Award for Best Novel?", "?p wdt:P166 wd:Q255032 ."),
]

OCCUPATIONS = {
    "Q82955": "politician", "Q33999": "actor", "Q1028181": "painter",
    "Q36834": "composer", "Q36180": "writer", "Q42973": "architect",
    "Q177220": "singer", "Q1930187": "journalist", "Q2526255": "film director",
    "Q1281618": "sculptor", "Q33231": "photographer", "Q170790": "mathematician",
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


def _rows_to_members(rows):
    by_id = {}
    for b in rows:
        qid = b["p"]["value"].rsplit("/", 1)[1]
        title = b["title"]["value"]
        raw = b["pLabel"]["value"]
        name = strip_disambig(title) if re.fullmatch(r"Q\d+", raw) else raw
        aliases = {title, strip_disambig(title)} | set(by_id.get(qid, {}).get("aliases", []))
        by_id[qid] = {"id": qid, "name": name, "aliases": sorted(aliases - {name})}
    return list(by_id.values())


def _batch_fetch(pairs, where_k, chunk=15):
    """Fetch `(cache_key, qid)` pairs in fast VALUES batches without expensive P279* MINUS scans."""
    out = {}
    for i in range(0, len(pairs), chunk):
        sub = pairs[i:i + chunk]
        vals = " ".join("wd:" + q for _, q in sub)
        res = sparql(f"""SELECT DISTINCT ?k ?p ?pLabel ?title WHERE {{
          VALUES ?k {{ {vals} }}
          {where_k}
          ?a schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title .
          MINUS {{ ?p wdt:P31 wd:Q4167410 }}
          MINUS {{ ?p wdt:P31 wd:Q13406463 }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}""")
        grouped = {q: [] for _, q in sub}
        for b in res:
            kq = b["k"]["value"].rsplit("/", 1)[1]
            if kq in grouped:
                grouped[kq].append(b)
        for ckey, q in sub:
            out[ckey] = _rows_to_members(grouped[q])
        time.sleep(0.5)
    return out


def main():
    cache = load_json(Q4_CACHE, {})

    miss_aw = [(key, qid) for key, _, qid in AWARDS if key not in cache]
    if miss_aw:
        print(f"Batch-fetching {len(miss_aw)} awards...", flush=True)
        cache.update(_batch_fetch(miss_aw, "?p wdt:P166 ?k ; wdt:P31 wd:Q5 ."))
        save_json(cache, Q4_CACHE)

    miss_dir = [(f"film_{qid}", qid) for qid, _ in DIRECTORS if f"film_{qid}" not in cache]
    if miss_dir:
        print(f"Batch-fetching {len(miss_dir)} director filmographies...", flush=True)
        cache.update(_batch_fetch(
            miss_dir,
            "?p wdt:P57 ?k ; wdt:P31/wdt:P279* wd:Q11424 . MINUS { ?p wdt:P31 wd:Q24862 }",
            chunk=12,
        ))
        save_json(cache, Q4_CACHE)

    miss_au = [(f"book_{qid}", qid) for qid, _ in AUTHORS if f"book_{qid}" not in cache]
    if miss_au:
        print(f"Batch-fetching {len(miss_au)} author bibliographies...", flush=True)
        cache.update(_batch_fetch(
            miss_au,
            "?p wdt:P50 ?k . MINUS { ?p wdt:P31 wd:Q13442814 } MINUS { ?p wdt:P31 wd:Q4167836 }",
            chunk=10,
        ))
        save_json(cache, Q4_CACHE)

    for key, qtxt, pat in WORLD_SETS:
        if key not in cache:
            print(f"Fetching {key}...", flush=True)
            rows = sparql(f"""SELECT DISTINCT ?p ?pLabel ?title WHERE {{
              {pat}
              ?a schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title .
              MINUS {{ ?p wdt:P31 wd:Q4167410 }}
              MINUS {{ ?p wdt:P31 wd:Q13406463 }}
              SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
            }}""")
            cache[key] = _rows_to_members(rows)
            save_json(cache, Q4_CACHE)
            time.sleep(0.3)

    pool_by_dom = {"award": [], "film": [], "book": [], "world": [], "people": []}
    for key, qtxt, _ in AWARDS:
        mem = cache[key]
        if MIN_N <= len(mem) <= MAX_N:
            pool_by_dom["award"].append((key, "award", qtxt, mem))
    for d_qid, d_name in DIRECTORS:
        key = f"film_{d_qid}"
        mem = cache[key]
        if MIN_N <= len(mem) <= MAX_N:
            pool_by_dom["film"].append((key, "film", f"Which feature film was directed by {d_name}?", mem))
    for a_qid, a_name in AUTHORS:
        key = f"book_{a_qid}"
        mem = cache[key]
        if MIN_N <= len(mem) <= MAX_N:
            pool_by_dom["book"].append((key, "book", f"Which literary work was written by {a_name}?", mem))
    for key, qtxt, _ in WORLD_SETS:
        mem = cache[key]
        if MIN_N <= len(mem) <= MAX_N:
            pool_by_dom["world"].append((key, "world", qtxt, mem))

    sl_existing = load_json(os.path.join(RAW, "sitelinks_by_qid.json"), {})
    people_cands = []
    for fname, places, tpl in [
        ("wdedu_members.json", UNIVERSITIES, "Who is a notable {occ} educated at {place}?"),
        ("wd_members.json", CITIES, "Who is a notable {occ} born in {place}?"),
    ]:
        raw_mem = load_json(os.path.join(RAW, fname), {})
        for k, mem in raw_mem.items():
            occ, pl = k.split("|")
            if occ not in OCCUPATIONS or pl not in places:
                continue
            by_id = {}
            for m in mem:
                by_id[m["id"]] = {
                    "id": m["id"], "name": m["name"],
                    "aliases": sorted(set(m.get("aliases", [])) - {m["name"]}),
                }
            dedup_mem = list(by_id.values())
            if not (MIN_N <= len(dedup_mem) <= MAX_N):
                continue
            top5_sl = sorted([sl_existing.get(m["id"]) or 0 for m in dedup_mem], reverse=True)[:5]
            head_score = sum(top5_sl) / max(1, len(top5_sl))
            article = "an" if OCCUPATIONS[occ][0] in "aeiou" else "a"
            qtxt = tpl.replace("a notable", f"{article} notable").format(occ=OCCUPATIONS[occ], place=places[pl])
            people_cands.append((head_score, f"people_{fname[:3]}_{k}", "people", qtxt, dedup_mem))

    people_cands.sort(key=lambda x: (-x[0], x[1]))
    for _, key, dom, qtxt, mem in people_cands:
        pool_by_dom["people"].append((key, dom, qtxt, mem))

    for dom, lst in pool_by_dom.items():
        print(f"Domain '{dom}': {len(lst)} valid queries", flush=True)

    quotas = {
        "award": (5, 10),
        "film": (12, 24),
        "book": (9, 18),
        "world": (8, 16),
        "people": (16, 32),
    }
    rng = random.Random(42)
    chosen = {"dev": [], "test": []}
    for dom, (n_dev, n_test) in quotas.items():
        avail = list(pool_by_dom[dom])
        assert len(avail) >= n_dev + n_test, f"{dom}: need {n_dev + n_test}, got {len(avail)}"
        if dom == "people":
            avail = avail[:n_dev + n_test]
        rng.shuffle(avail)
        chosen["dev"].extend(avail[:n_dev])
        chosen["test"].extend(avail[n_dev:n_dev + n_test])

    all_qids = {m["id"] for sp in ("dev", "test") for _, _, _, mem in chosen[sp] for m in mem}
    q4_qids = {m["id"] for sp in ("dev", "test") for _, dom, _, mem in chosen[sp]
               if dom != "people" for m in mem}
    sl = sitelinks_by_qid(all_qids, os.path.join(RAW, "sitelinks_by_qid.json"))
    al = aliases_by_qid(q4_qids, os.path.join(RAW, "aliases_by_qid.json"))

    items = []
    for split in ("dev", "test"):
        chosen[split].sort(key=lambda x: (x[1], x[2]))
        for idx, (key, dom, qtxt, mem) in enumerate(chosen[split]):
            ans = [
                {
                    "id": m["id"],
                    "name": m["name"],
                    "aliases": sorted((set(m["aliases"]) | set(al.get(m["id"], []))) - {m["name"]}),
                    "popularity": sl.get(m["id"]),
                }
                for m in mem
            ]
            items.append({
                "qid": f"wikidata_{split}_{idx:03d}",
                "dataset": "wikidata",
                "split": split,
                "question": qtxt,
                "answers": ans,
                "meta": {"domain": dom, "source_key": key},
            })

    write_jsonl(items, os.path.join(DATA, "wikidata.jsonl"))
    for split in ("dev", "test"):
        xs = [len(it["answers"]) for it in items if it["split"] == split]
        unk = sum(a["popularity"] is None for it in items if it["split"] == split for a in it["answers"])
        tot = sum(xs)
        print(f"{split}: {len(xs)} questions | gold answers min={min(xs)} med={sorted(xs)[len(xs)//2]} "
              f"max={max(xs)} | total={tot} | unknown_pop={unk}/{tot}")


if __name__ == "__main__":
    main()
