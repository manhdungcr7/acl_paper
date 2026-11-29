"""Run the whole pipeline (E2 -> hparams -> E1 -> E3 -> analysis) on a few real questions with
Qwen3-0.6B, to check that every result file is produced in the format the analysis expects.
    python tests/integration_test.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vip.common import load_model
from vip.runners import load_items, run_scoring, run_sampled_lists, run_vip_variant, run_baselines
from vip.analysis import (load_items as all_items, select_hparams, e1_table, e2_summary,
                          e2_base_contrast, e2_pair_counts, e3_table, cost_table, audit_sample)


def main():
    items = (load_items(("wikidata",), limit=2) + load_items(("quest",), splits=("dev",), limit=3)
             + load_items(("quest",), splits=("test",), limit=2))
    for it in items:                      # keep the test short
        it["scored_gold_ids"] = it["scored_gold_ids"][:12]
        it["wrong"] = it["wrong"][:12]
        it["wrong_head"] = it.get("wrong_head", [])[:4]
    model, tok = load_model("qwen3-0.6b")
    every = all_items()
    with tempfile.TemporaryDirectory() as R:
        for mode in ("plain", "chat"):
            run_scoring(model, tok, "qwen3-0.6b", items, f"{R}/e2_qwen3-0.6b_{mode}.jsonl", mode)
        hp = select_hparams(f"{R}/e2_qwen3-0.6b_chat.jsonl", every)
        print("hparams:", hp)
        print("E2:", {k: v for k, v in e2_summary(f"{R}/e2_qwen3-0.6b_plain.jsonl", every).items()})
        print("E2 base contrast:", e2_base_contrast(f"{R}/e2_qwen3-0.6b_chat.jsonl", f"{R}/e2_qwen3-0.6b_plain.jsonl", every))
        print("E2 pairs:", e2_pair_counts(f"{R}/e2_qwen3-0.6b_chat.jsonl", every))
        test = [i for i in items if i["split"] == "test"]
        run_sampled_lists(model, tok, "qwen3-0.6b", test, f"{R}/e1_lists_qwen3-0.6b.jsonl", k=2, per_call=2, max_new=96)
        print("E1:", e1_table(f"{R}/e2_qwen3-0.6b_chat.jsonl", f"{R}/e1_lists_qwen3-0.6b.jsonl", every))
        HP = {"width": 4, "m": 2, "tau_loop": 0.5, "patience": 1, "rounds": 2, "max_len": 8,
              "lam": hp["lam"], "beta": hp["beta"], "length_norm": hp["length_norm"]}
        run_vip_variant(model, tok, "qwen3-0.6b", test, f"{R}/e3_vip_qwen3-0.6b.jsonl", "vip", HP)
        for v in ("vip_lam0", "vip_no_c0", "vip_default"):
            run_vip_variant(model, tok, "qwen3-0.6b", test, f"{R}/e3_{v}_qwen3-0.6b.jsonl", v, HP)
        run_baselines(model, tok, "qwen3-0.6b", test, f"{R}/e3_baselines_qwen3-0.6b.jsonl",
                      ["sample_t1", "exclusion", "alphabet"], budget_path=f"{R}/e3_vip_qwen3-0.6b.jsonl")
        paths = [f"{R}/{f}" for f in os.listdir(R) if f.startswith("e3_")]
        e3 = e3_table(paths, every)
        for k, v in e3.items():
            print("E3", k, {a: round(b, 3) for a, b in v.items() if isinstance(b, float)})
        print("cost:", cost_table(paths))
        print("audit rows:", len(audit_sample(paths, every, e3, n_per_cell=3, model="qwen3-0.6b", p=0.1)))
    print("INTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()
