"""Experiment runners called from the Kaggle notebooks. Every runner appends one JSON line per
question to its output file and skips questions already present, so runs can resume."""
import gc
import json
import os
import random
import time
from dataclasses import asdict

import torch

from .common import append_jsonl, done_keys, list_prefix, load_jsonl, load_model, chat_prefix, LIST_INSTRUCTION, parse_list, TokenCounter
from .scoring import answer_logp, validator_scores
from .decoding import VIPConfig, VocabInfo, run_vip
from .baselines import run_baseline, _generate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_items(datasets=("wikidata", "quest"), splits=None, limit=None, seed=0):
    items = []
    for d in datasets:
        its = load_jsonl(os.path.join(ROOT, "data", f"{d}.jsonl"))
        if splits:
            its = [i for i in its if i["split"] in splits]
        if limit:
            its = sorted(its, key=lambda i: random.Random(f"{seed}{i['qid']}").random())[:limit]
        items += its
    return items


def free(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# E1/E2: score known answers
# ---------------------------------------------------------------------------
def run_scoring(model, tok, model_key, items, out_path, mode, batch_size=32, deadline=None):
    """Per answer: log p under the question and four references, plus the validator score."""
    done = done_keys(out_path)
    for n, it in enumerate(items):
        if it["qid"] in done:
            continue
        if deadline and time.time() > deadline:
            print("deadline reached; stopping (results so far are saved)", flush=True)
            return False
        t0 = time.time()
        scored = {g["id"] for g in it["gold"] if g["id"] in set(it["scored_gold_ids"])}
        ans = [(g, True) for g in it["gold"] if g["id"] in scored] + [(w, False) for w in it["wrong"]]
        seen_w = {w["id"] for w in it["wrong"]}
        extra = [w for w in it.get("wrong_head", []) if w["id"] not in seen_w]   # E2 only
        ans += [(w, False) for w in extra]
        extra_ids = {w["id"] for w in extra}
        names = [a["name"] for a, _ in ans]
        cols = {}
        for key, q in [("gen", it["question"]), ("ref_bar", it["q_bar"]), ("ref_super", it["q_super"]),
                       ("ref_inv", it["q_inv"]), ("ref_empty", "")]:
            cols[key] = answer_logp(model, tok, q, names, mode, batch_size=batch_size)
        val = validator_scores(model, tok, it["question"], names, mode, batch_size=batch_size)
        rows = []
        for j, (a, correct) in enumerate(ans):
            rows.append({"aid": a["id"], "name": a["name"], "correct": correct,
                         "extra": a["id"] in extra_ids and not correct,
                         "popularity": a["popularity"], "ntok": cols["gen"][j]["ntok"],
                         "gen": cols["gen"][j]["logp"], "gen_min_rel": cols["gen"][j]["min_rel"],
                         "gen_rel_first": cols["gen"][j]["rel_first"],
                         "gen_min_rel_rest": cols["gen"][j]["min_rel_rest"],
                         "gen_mean": cols["gen"][j]["logp"] / max(cols["gen"][j]["ntok"], 1),
                         "ref_bar": cols["ref_bar"][j]["logp"], "ref_bar_ntok": cols["ref_bar"][j]["ntok"],
                         "ref_super": cols["ref_super"][j]["logp"], "ref_inv": cols["ref_inv"][j]["logp"],
                         "ref_empty": cols["ref_empty"][j]["logp"], "val": val[j]})
        append_jsonl(out_path, [{"qid": it["qid"], "dataset": it["dataset"], "split": it["split"],
                                 "model": model_key, "mode": mode, "rows": rows,
                                 "seconds": time.time() - t0}])
        if n % 10 == 0:
            print(f"[{model_key}/{mode}] {n+1}/{len(items)} {it['qid']} {time.time()-t0:.1f}s", flush=True)
    return True


# ---------------------------------------------------------------------------
# E1: sampled lists
# ---------------------------------------------------------------------------
def run_sampled_lists(model, tok, model_key, items, out_path, k=16, temperature=1.0, per_call=8,
                      max_new=256, deadline=None):
    done = done_keys(out_path)
    for n, it in enumerate(items):
        if it["qid"] in done:
            continue
        if deadline and time.time() > deadline:
            print("deadline reached; stopping", flush=True)
            return False
        t0 = time.time()
        c = TokenCounter()
        lists = []
        while len(lists) < k:
            texts = _generate(model, tok, list_prefix(tok, it["question"], "chat"), c,
                              n=min(per_call, k - len(lists)), temperature=temperature, max_new=max_new)
            lists += [parse_list("-" + t) for t in texts]
        append_jsonl(out_path, [{"qid": it["qid"], "model": model_key, "lists": lists,
                                 "token_evals": c.n, "seconds": time.time() - t0}])
        if n % 10 == 0:
            print(f"[E1 {model_key}] {n+1}/{len(items)} {time.time()-t0:.1f}s", flush=True)
    return True


# ---------------------------------------------------------------------------
# E3: VIP variants and compute-matched baselines
# ---------------------------------------------------------------------------
VARIANTS = {
    "vip": {},
    "vip_lam0": {"lam": 0.0},
    "vip_ref_empty": {"reference": "empty"},
    "vip_ref_inv": {"reference": "q_inv"},
    "vip_share_list": {"share_list": True},
    "vip_no_validator": {"use_validator": False},
    "vip_no_c0": {"use_c0": False},
    # label-free defaults: nothing estimated on development questions
    "vip_default": {"lam": 1.0, "beta": 1e-3, "tau_loop": 0.5},
}


def run_vip_variant(model, tok, model_key, items, out_path, variant, hparams, deadline=None):
    cfg = VIPConfig(**{**hparams, **VARIANTS[variant]})
    done = done_keys(out_path)
    vi = None
    for n, it in enumerate(items):
        if it["qid"] in done:
            continue
        if deadline and time.time() > deadline:
            print("deadline reached; stopping", flush=True)
            return False
        if vi is None:
            from .common import model_device
            vi = VocabInfo(tok, model.get_output_embeddings().weight.shape[0], model_device(model))
        res = run_vip(model, tok, it, cfg, vi)
        row = asdict(res)
        row.update({"model": model_key, "method": variant, "config": asdict(cfg)})
        append_jsonl(out_path, [row])
        print(f"[{variant} {model_key}] {n+1}/{len(items)} {it['qid']} rounds={res.rounds} "
              f"accepted={len(res.accepted)} tok={res.token_evals} {res.seconds:.0f}s", flush=True)
    return True


def run_baselines(model, tok, model_key, items, out_path, names, budget_path, default_budget=60000,
                  deadline=None):
    budgets = {}
    if os.path.exists(budget_path):
        for r in load_jsonl(budget_path):
            budgets[r["qid"]] = r["token_evals"]
    done = {(r["qid"], r["method"]) for r in load_jsonl(out_path)} if os.path.exists(out_path) else set()
    for name in names:
        for n, it in enumerate(items):
            if (it["qid"], name) in done:
                continue
            if deadline and time.time() > deadline:
                print("deadline reached; stopping", flush=True)
                return False
            b = budgets.get(it["qid"], default_budget)
            res = run_baseline(model, tok, it, name, b)
            res["model"] = model_key
            append_jsonl(out_path, [res])
            print(f"[{name} {model_key}] {n+1}/{len(items)} units={res['units']} "
                  f"cands={len(res['candidates'])} tok={res['token_evals']}/{b} {res['seconds']:.0f}s", flush=True)
    return True
