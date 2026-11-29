"""Run every sampling baseline end to end on 3 dev questions (1 QUEST, 1 QAMPARI, 1 Wikidata)
batched together with a small GPU model (Qwen3-0.6B), verify strict token-budget compliance
and resumability, and score all 4 metrics.
    python tests/smoke_test.py [model_key]      (default qwen3-0.6b)
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from setqa.data import load  # noqa: E402
from setqa.evaluate import _method_sort_key, evaluate  # noqa: E402
from setqa.llm import LLM  # noqa: E402
from setqa.methods import METHODS  # noqa: E402
from setqa.run import done_pairs, drive  # noqa: E402


def main():
    model_key = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b"
    # 1 dev question from each of the 3 benchmarks, batched together (group=3)
    sample_items = [load((ds,), "dev")[0] for ds in ("quest", "qampari", "wikidata")]
    budget = 350
    llm = LLM(model_key, device="cuda:0")

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "smoke.jsonl")
        for method in METHODS:
            res = drive(llm, method, sample_items, budget)
            print(f"  [ok] {method}", flush=True)
            with open(out, "a", encoding="utf-8") as f:
                for it in sample_items:
                    variants, used = res[it["qid"]]
                    for v, answers in variants.items():
                        if v.startswith("_"):
                            continue
                        f.write(json.dumps({
                            "qid": it["qid"], "dataset": it["dataset"], "split": it["split"],
                            "model": model_key, "budget": budget,
                            "method": method + (f"/{v}" if v else ""),
                            "answers": answers, "tokens": used,
                        }, ensure_ascii=False) + "\n")

        # Check resume key detection
        dp = done_pairs(out)
        assert len(dp) == len(sample_items) * len(METHODS), (len(dp), len(METHODS))

        rows = [json.loads(l) for l in open(out, encoding="utf-8")]
        over = [r for r in rows if r["tokens"] > r["budget"]]
        assert not over, f"budget exceeded: {[(r['method'], r['tokens']) for r in over]}"

        t = evaluate([out])
        methods = sorted({m for m, _ in t}, key=_method_sort_key)
        assert len(methods) == 26, (len(methods), methods)
        print(f"Verified {len(methods)} method variants across QUEST, QAMPARI, and Wikidata:")
        for m in methods:
            r = t[(m, "macro_avg")]
            print(f"  {m:22s} P={r['precision']:5.1f} R={r['recall']:5.1f} F1={r['f1']:5.1f} "
                  f"TailR={r['tail_recall']:5.1f} #pred={r['n_pred']:5.1f} tok={r['tokens']:.0f}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
