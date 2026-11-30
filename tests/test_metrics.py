"""Unit tests for parsing, matching, the four metrics, and every custom LogitsProcessor (CPU).
    python tests/test_metrics.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from setqa.data import Matcher, dedup, norm, parse_list, parse_single  # noqa: E402
from setqa.metrics import aggregate, score_question, tail_ids  # noqa: E402
from setqa.samplers import (EDTProcessor, EtaProcessor, LocallyTypicalProcessor,  # noqa: E402
                            MinPProcessor, TopKProcessor, TopNSigmaProcessor,
                            TopPProcessor)


def item(n=10):
    return {"qid": "x", "answers": [{"id": f"Q{i}", "name": f"Person {chr(65 + i)}",
                                     "aliases": [f"P. {chr(65 + i)}"], "popularity": i + 1}
                                    for i in range(n)]}


def test_norm_and_match():
    assert norm("The Beatles!") == "beatles"
    assert norm("Ennio Morricone") == norm("ENNIO  MORRICONE")
    assert norm("Antonín Dvořák") == "antonin dvorak"
    m = Matcher([
        {"id": "Q1", "name": "Heat", "aliases": ["Heat (manga)"]},
        {"id": "Q2", "name": "Avengers: Endgame", "aliases": []},
        {"id": "Q3", "name": "Mission: Impossible – Fallout", "aliases": []},
    ])
    assert m("heat") == "Q1" and m("Heat (manga)") == "Q1" and m("Heat (film)") == "Q1"
    assert m("Avengers: Endgame") == "Q2"
    assert m("Mission: Impossible – Fallout") == "Q3"
    assert m("Heat: a Japanese manga") == "Q1"
    assert m("Cold") is None


def test_parse_list_preserves_subtitles_and_strips_glosses():
    t = (
        "Here are some:\n"
        "- Alice\n"
        "2. Bob (painter)\n"
        "* **Carol** - born 1900\n"
        "- Avengers: Endgame\n"
        "- Mission: Impossible – Fallout\n"
        "- Lise Meitner (probability: 0.08)\n"
        "- Dav"
    )
    assert parse_list(t) == [
        "Alice", "Bob", "Carol", "Avengers: Endgame",
        "Mission: Impossible – Fallout", "Lise Meitner", "Dav",
    ]
    assert parse_list(t, truncated=True) == [
        "Alice", "Bob", "Carol", "Avengers: Endgame",
        "Mission: Impossible – Fallout", "Lise Meitner",
    ]


def test_parse_single():
    assert parse_single("Albert Einstein.") == "Albert Einstein"
    assert parse_single("- **Marie Curie** (1867-1934)") == "Marie Curie"
    assert parse_single("Answer: Avengers: Endgame") == "Avengers: Endgame"
    assert parse_single("<think>\nlet me recall\n</think>\nMission: Impossible – Fallout") == (
        "Mission: Impossible – Fallout"
    )
    assert parse_single("2001: A Space Odyssey") == "2001: A Space Odyssey"
    assert parse_single("I don't know.") is None
    assert parse_single("   ") is None


def test_dedup_counts_aliases_once():
    it = item()
    m = Matcher(it["answers"])
    u = dedup(["Person A", "P. A", "person a", "Nobody", "nobody"], m)
    assert len(u) == 2 and u[0][1] == "Q0" and u[1][1] is None


def test_metrics_worked_example():
    it = item(10)                         # tail = 2 least popular: Q0, Q1
    assert tail_ids(it["answers"]) == {"Q0", "Q1"}
    s = score_question(it, ["Person A", "Person J", "Person I", "Made Up", "P. A"])
    assert s["n_pred"] == 4 and s["n_correct"] == 3
    assert math.isclose(s["precision"], 3 / 4)
    assert math.isclose(s["recall"], 3 / 10)
    assert math.isclose(s["f1"], 2 * 0.75 * 0.3 / 1.05)
    assert math.isclose(s["tail_recall"], 1 / 2)
    assert math.isclose(s["top1_share"], 2 / 5)     # Person A + P. A = 2 of 5 raw draws
    assert math.isclose(s["sample_acc"], 4 / 5)     # 4 of 5 raw draws match gold
    assert s["recall_by_tier"][1] == 1.0 and s["recall_by_tier"][5] == 0.5


def test_empty_prediction_and_unknown_popularity():
    it = item(5)
    it["answers"][0]["popularity"] = None   # unknown popularity: never in the tail
    s = score_question(it, [])
    assert s["precision"] == 0 and s["recall"] == 0 and s["f1"] == 0
    assert "Q0" not in tail_ids(it["answers"])
    a = aggregate([s, score_question(it, ["Person B"])])
    assert a["n_questions"] == 2 and math.isclose(a["recall"], 100 * (0 + 1 / 5) / 2)


def test_all_logit_processors_invariants():
    ids = torch.zeros((2, 4), dtype=torch.long)
    scores = torch.tensor([[10.0, 9.5, 8.0, 1.0, -3.0, -5.0],
                           [2.2, 2.1, 2.0, 1.9, 1.8, -4.0]], dtype=torch.float16)
    for proc in [
        TopKProcessor(2),
        TopPProcessor(0.8),
        MinPProcessor(0.1),
        TopNSigmaProcessor(1.0),
        LocallyTypicalProcessor(0.9),
        EtaProcessor(3e-4),
        EDTProcessor(t0=1.5, theta=1.0, base=0.8),
    ]:
        out = proc(ids, scores.clone())
        assert out.shape == scores.shape
        # Every row must retain at least 1 finite token and no NaNs
        assert not torch.isnan(out).any(), f"NaN in {type(proc).__name__}"
        assert torch.isfinite(out).any(dim=-1).all(), f"All -inf row in {type(proc).__name__}"

    # Verify Top-n-sigma temperature invariance: scaling logits by c > 0 masks exact same set
    p_ns = TopNSigmaProcessor(1.0)
    m1 = torch.isfinite(p_ns(ids, scores.float()))
    m2 = torch.isfinite(p_ns(ids, scores.float() / 1.5))
    assert torch.equal(m1, m2), "Top-n-sigma must be temperature-invariant"

    # Verify EDT lowers effective temperature (sharpens logits) on peaked vs flat distributions
    edt = EDTProcessor(t0=1.5, theta=1.0, base=0.8)
    peaked = torch.tensor([[20.0, 0.0, 0.0, 0.0]])
    flat = torch.tensor([[1.0, 0.9, 0.8, 0.7]])
    out_peaked = edt(ids[:1], peaked)
    out_flat = edt(ids[:1], flat)
    # Effective T = input_gap / output_gap: peaked must have smaller T than flat
    t_peaked = float((peaked[0, 0] - peaked[0, 1]) / (out_peaked[0, 0] - out_peaked[0, 1]))
    t_flat = float((flat[0, 0] - flat[0, 1]) / (out_flat[0, 0] - out_flat[0, 1]))
    assert t_peaked < t_flat, (t_peaked, t_flat)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("all metric and sampler tests passed")
