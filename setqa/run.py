"""Run single-answer sampling baselines on a split and write one JSON line per (question, method variant).

    python -m setqa.run --model qwen3-4b --split dev --methods all --samples 100 \
        --out results/dev_qwen3-4b.jsonl --shard 0 --nshards 2 --device cuda:0

Resumable: (question, method) pairs already in --out are skipped (even if an earlier run was
interrupted mid-file). Questions are processed in groups whose requests are batched together.
"""
import argparse
import json
import os
import time

import torch

from .data import DATASETS, load
from .llm import LLM
from .methods import METHODS


def safe_iter_jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue   # ignore a trailing truncated line from hard preemption


def done_pairs(path):
    return {(r["qid"], r["method"].split("/")[0]) for r in safe_iter_jsonl(path)}


def drive(llm, method, items, n_samples):
    """Advance one generator per question in lockstep; batch all pending requests."""
    gens, pending, results = {}, {}, {}
    for it in items:
        g = METHODS[method](llm, it["question"], n_samples)
        gens[it["qid"]] = g
        try:
            pending[it["qid"]] = next(g)
        except StopIteration as stop:
            results[it["qid"]] = stop.value
    while pending:
        order = list(pending)
        flat = [r for q in order for r in pending[q]]
        resps = llm.generate(flat) if flat else []
        k, new_pending = 0, {}
        for q in order:
            n = len(pending[q])
            try:
                new_pending[q] = gens[q].send(resps[k:k + n])
            except StopIteration as stop:
                results[q] = stop.value
            k += n
        pending = new_pending
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--methods", default="all")
    ap.add_argument("--samples", type=int, default=100,
                    help="number of single-answer draws per question (default N = 100)")
    ap.add_argument("--budget", type=int, default=0,
                    help="deprecated alias for --samples if set > 0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--group", type=int, default=16, help="questions processed together")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no new group starts")
    a = ap.parse_args()

    n_samples = a.budget if a.budget > 0 else a.samples
    items = load(a.datasets.split(","), a.split)
    items = [it for i, it in enumerate(items) if i % a.nshards == a.shard]
    if a.limit:
        items = items[:a.limit]
    methods = list(METHODS) if a.methods == "all" else a.methods.split(",")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.manual_seed(a.seed + a.shard)
    llm = LLM(a.model, device=a.device)
    for method in methods:
        done = done_pairs(a.out)
        todo = [it for it in items if (it["qid"], method) not in done]
        print(f"[{method}] {len(todo)} questions to run (N={n_samples})", flush=True)
        for j in range(0, len(todo), a.group):
            if a.deadline and time.time() > a.deadline:
                print("deadline reached; stopping (results so far are saved)", flush=True)
                return
            grp = todo[j:j + a.group]
            t0 = time.time()
            res = drive(llm, method, grp, n_samples)
            dt = (time.time() - t0) / len(grp)
            with open(a.out, "a", encoding="utf-8") as f:
                for it in grp:
                    variants, used = res[it["qid"]]
                    extra = {k: v for k, v in variants.items() if k.startswith("_")}
                    for v, answers in variants.items():
                        if v.startswith("_"):
                            continue
                        f.write(json.dumps({"qid": it["qid"], "dataset": it["dataset"], "split": it["split"],
                                            "model": a.model, "samples": n_samples,
                                            "method": method + (f"/{v}" if v else ""), "answers": answers,
                                            "tokens": used, "seconds_per_question": dt,
                                            "extra": extra}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{method}] {min(j + a.group, len(todo))}/{len(todo)}  {dt:.2f}s/question", flush=True)


if __name__ == "__main__":
    main()
