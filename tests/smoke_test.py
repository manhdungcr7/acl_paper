"""End-to-end smoke test on a tiny model (Qwen3-0.6B). Run before any long Kaggle job:
    python tests/smoke_test.py
It exercises scoring, the validator, every VIP variant and every baseline on one toy question,
and checks invariants (prefix-cached scoring == plain scoring, token accounting, blocking)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F

from vip.common import load_model, list_prefix, model_device, norm
from vip.scoring import answer_logp, validator_scores
from vip.decoding import VIPConfig, VocabInfo, run_vip
from vip.baselines import run_baseline
from vip.runners import VARIANTS, run_scoring

ITEM = {
    "qid": "toy_000", "dataset": "toy", "split": "test",
    "question": "Who are some physicists born in Germany?",
    "q_bar": "Who are some physicists?", "q_super": "Who are some people?",
    "q_inv": "Who are some physicists who were not born in Germany?",
    "answer_type": "physicists",
    "gold": [{"id": n, "name": n, "aliases": [], "title": n, "popularity": p}
             for n, p in [("Albert Einstein", 900000), ("Max Planck", 90000),
                          ("Werner Heisenberg", 120000), ("Lise Meitner", 60000)]],
    "scored_gold_ids": ["Albert Einstein", "Max Planck", "Werner Heisenberg", "Lise Meitner"],
    "wrong": [{"id": n, "name": n, "aliases": [], "title": n, "popularity": p}
              for n, p in [("Isaac Newton", 800000), ("Marie Curie", 700000),
                           ("Enrico Fermi", 100000), ("Niels Bohr", 200000)]],
}


def check_prefix_cache(model, tok):
    """Prefix-cached batched scoring must equal scoring each full sequence on its own."""
    pre = list_prefix(tok, ITEM["question"], "chat")
    names = ["Max Planck", "Lise Meitner", "Albert Einstein"]
    cached = answer_logp(model, tok, ITEM["question"], names, "chat")
    dev = model_device(model)
    for nm, c in zip(names, cached):
        p_ids = tok(pre, add_special_tokens=False)["input_ids"]
        c_ids = tok(f" {nm}\n", add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + c_ids], device=dev)
        with torch.no_grad():
            lp = F.log_softmax(model(ids).logits[0].float(), -1)
        ref = sum(float(lp[len(p_ids) - 1 + j, t]) for j, t in enumerate(c_ids))
        assert abs(ref - c["logp"]) < 0.05 * max(1, abs(ref)), (nm, ref, c["logp"])
    print("prefix-cache scoring matches full scoring:", [round(c["logp"], 2) for c in cached])


def main():
    model, tok = load_model("qwen3-0.6b")
    check_prefix_cache(model, tok)
    v = validator_scores(model, tok, ITEM["question"], ["Max Planck", "Isaac Newton"], "chat")
    print("validator:", [round(x, 3) for x in v])
    assert all(0.0 <= x <= 1.0 for x in v)
    v2 = validator_scores(model, tok, ITEM["question"], ["Max Planck"], "plain")
    print("plain validator:", v2)

    with tempfile.TemporaryDirectory() as d:
        for mode in ("plain", "chat"):
            p = os.path.join(d, f"s_{mode}.jsonl")
            run_scoring(model, tok, "qwen3-0.6b", [ITEM], p, mode)
            run_scoring(model, tok, "qwen3-0.6b", [ITEM], p, mode)   # resume: must skip
            assert sum(1 for _ in open(p, encoding="utf-8")) == 1
        print("scoring runner OK (plain + chat, resumable)")

    hp = dict(lam=1.0, beta=1e-4, width=4, m=2, tau_loop=0.5, patience=2, rounds=3, max_len=8)
    vi = VocabInfo(tok, model.get_output_embeddings().weight.shape[0], model_device(model))
    budget = None
    for name, over in VARIANTS.items():
        cfg = VIPConfig(**{**hp, **over})
        r = run_vip(model, tok, ITEM, cfg, vi)
        ks = [norm(c["answer"]) for c in r.candidates]
        assert len(ks) == len(set(ks)), f"{name}: a candidate was proposed twice"
        assert r.token_evals > 0
        print(f"{name:18s} rounds={r.rounds} cands={len(r.candidates)} accepted={r.accepted} "
              f"tok={r.token_evals} {r.seconds:.1f}s")
        if name == "vip":
            budget = r.token_evals
    for b in ("sample_t1", "sample_t15", "verbalized", "exclusion", "tail_prompt", "thinking"):
        res = run_baseline(model, tok, ITEM, b, budget=min(budget, 6000), max_units=2)
        print(f"{b:12s} units={res['units']} cands={len(res['candidates'])} tok={res['token_evals']}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
