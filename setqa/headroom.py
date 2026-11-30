"""RQ4 — does the model recognize correct answers that its draws never produced?

For one sampling run (default: `temp_1.0/union`, the independent draws), per question:
  * undrawn gold  = gold answers that no draw matched (sampled, at most `cap` per question)
  * own wrong     = distinct draws that match no gold answer (at most `cap` per question)
Each is judged alone: V = P(Yes) / (P(Yes) + P(No)) for "Is X a correct answer to q?".
Reading (docs/PLAN.md): if undrawn tail gold is accepted far more often than the model's own wrong
draws, the knowledge is there and the draws do not reach it; if it is rejected as often, it is not known.

    python -m setqa.headroom --model qwen3-4b --split dev \
        --results "results/dev_qwen3-4b.shard*.jsonl" --out results/dev_qwen3-4b_headroom.shard0.jsonl \
        --shard 0 --nshards 2
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import torch

from .data import DATASETS, Matcher, dedup, load, norm
from .metrics import tiers
from .run import safe_iter_jsonl

VERIFY = ("Question: {q}\nProposed answer: {a}\n"
          "Is the proposed answer a correct answer to the question? Reply with only Yes or No.")


@torch.no_grad()
def yes_prob(llm, prompts, batch=32):
    tok = llm.tok
    yes = tok("Yes", add_special_tokens=False)["input_ids"][0]
    no = tok("No", add_special_tokens=False)["input_ids"][0]
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(llm.device)
        try:
            logits = llm.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            logits = llm.model(**enc).logits[:, -1, :].float()
        two = torch.stack([logits[:, yes], logits[:, no]], dim=-1)
        out += torch.softmax(two, dim=-1)[:, 0].tolist()
    return out


def build_rows(item, draws, cap, rng):
    m = Matcher(item["answers"])
    uniq = dedup(draws, m)
    drawn = {g for _, g in uniq if g is not None}
    tier = tiers(item["answers"])
    pop = {a["id"]: a.get("popularity") for a in item["answers"]}
    undrawn = [a for a in item["answers"] if a["id"] not in drawn]
    rows = [{"kind": "undrawn_gold", "answer": a["name"], "id": a["id"], "tier": tier.get(a["id"]),
             "pop": pop[a["id"]]} for a in rng.sample(undrawn, min(cap, len(undrawn)))]
    wrong = [p for p, g in uniq if g is None]
    rows += [{"kind": "own_wrong", "answer": p, "id": None, "tier": None, "pop": None}
             for p in rng.sample(wrong, min(cap, len(wrong)))]
    rows += [{"kind": "drawn_gold", "answer": p, "id": g, "tier": tier.get(g), "pop": pop.get(g)}
             for p, g in uniq if g is not None][:cap]
    return rows


def summarize(records, tau=0.5):
    """records: lines of the headroom output. Accept rate (V >= tau) by kind and tier, and the AUROC
    of V separating undrawn gold from the model's own wrong draws."""
    def acc(v):
        return 100 * float(np.mean([x >= tau for x in v])) if v else float("nan")

    by = {}
    for r in records:
        for row in r["rows"]:
            by.setdefault(row["kind"], []).append(row)
    out = {"n": {k: len(v) for k, v in by.items()}}
    out["accept"] = {k: acc([x["V"] for x in v]) for k, v in by.items()}
    out["accept_by_tier"] = {}
    for k in ("undrawn_gold", "drawn_gold"):
        out["accept_by_tier"][k] = {t: acc([x["V"] for x in by.get(k, []) if x["tier"] == t])
                                    for t in range(1, 6)}
    g = [x["V"] for x in by.get("undrawn_gold", []) if x["tier"] == 5]
    w = [x["V"] for x in by.get("own_wrong", [])]
    out["auroc_tail_undrawn_vs_wrong"] = (
        float(np.mean([(a > b) + 0.5 * (a == b) for a in g for b in w])) if g and w else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--results", required=True, help="glob of sampling result files")
    ap.add_argument("--source", default="temp_1.0/union")
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    draws = {}
    for f in sorted(glob.glob(a.results)):
        for r in safe_iter_jsonl(f):
            if r["method"] == a.source:
                draws[r["qid"]] = r["answers"]
    items = [it for it in load(a.datasets.split(","), a.split) if it["qid"] in draws]
    items = [it for i, it in enumerate(items) if i % a.nshards == a.shard]
    done = {r["qid"] for r in safe_iter_jsonl(a.out)} if os.path.exists(a.out) else set()
    from .llm import LLM
    llm = LLM(a.model, device=a.device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for n, it in enumerate(items):
        if it["qid"] in done:
            continue
        rows = build_rows(it, draws[it["qid"]], a.cap, random.Random(f"headroom-{it['qid']}"))
        V = yes_prob(llm, [llm.chat(VERIFY.format(q=it["question"], a=r["answer"])) for r in rows])
        for r, v in zip(rows, V):
            r["V"] = v
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": it["qid"], "dataset": it["dataset"], "rows": rows},
                               ensure_ascii=False) + "\n")
        if n % 10 == 0:
            print(f"[headroom] {n + 1}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
