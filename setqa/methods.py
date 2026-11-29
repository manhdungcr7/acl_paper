"""Comprehensive Sampling Baseline & SOTA Suite (2018-2026) under fixed token budget B.

Each method is a Python generator yielding `list[Request]`, receiving `list[Response]`, and
returning `(variants_dict, total_tokens_used)` with strict guarantee `total_tokens_used <= B`.

For every multi-list sampling method, BOTH aggregation rules are evaluated at zero extra GPU cost:
  - `union` : all unique answers appearing >= 1 time (measures recall & long-tail exploration)
  - `vote`  : answers appearing in >= 2 sampled lists (Self-Consistency, Wang et al., ICLR 2023)
"""
from collections import Counter

from .data import norm, parse_list
from .llm import Request

LIST = ("{q}\nList as many correct answers as you can, one per line, each line starting with "
        "'- '. Give only the names, no explanations.")
MORE = ("{q}\nYou have already listed: {seen}.\nList more correct answers that are NOT already "
        "listed, one per line, each line starting with '- '. Give only the names, no explanations.")
VERBALIZED = (
    "{q}\nGenerate 5 correct answers and their corresponding probabilities (as a representative "
    "sample from your distribution), one per line, each line starting with '- ' followed by its "
    "probability in parentheses, e.g. '- Answer Name (probability: 0.08)'. Give only the 5 items."
)
VERIFY = ("Question: {q}\nProposed answer: {a}\nIs the proposed answer a correct answer to the "
          "question? Reply with only Yes or No.")

MAX_LIST = 512           # cap per single generated list (~80-100 entity lines; ensures >=6-10 lists at B=4000)
MIN_GEN = 48             # minimum remaining generation tokens required to launch a list call


def _left(budget, used, prompt_len):
    return budget - used - prompt_len


def _aggregate_lists(lists):
    union = [a for l in lists for a in l]
    counts = Counter()
    first = {}
    for l in lists:
        for a in {norm(x): x for x in l if norm(x)}.values():   # count once per list
            k = norm(a)
            counts[k] += 1
            first.setdefault(k, a)
    vote = [first[k] for k, c in counts.most_common() if c >= 2]
    return {"union": union, "vote": vote, "_lists": lists}


# ---------------------------------------------------------------------------
# Group 0: Deterministic Reference
# ---------------------------------------------------------------------------
def greedy(llm, q, budget):
    """0. Greedy decoding (T = 0)."""
    p = llm.chat(LIST.format(q=q))
    n = min(MAX_LIST, _left(budget, 0, llm.n_tokens(p)))
    if n < 1:
        return {"": []}, 0
    [r] = yield [Request(p, n, sampler={"kind": "greedy"})]
    return {"": parse_list(r.text, not r.finished)}, r.cost


# ---------------------------------------------------------------------------
# Groups 1-3 & DoLa: Repeated List Sampling with Static / Info-Theoretic / Adaptive SOTA Samplers
# ---------------------------------------------------------------------------
def repeated_sampling(llm, q, budget, sampler_spec, prompt_tpl=LIST, parallel=4, max_list=MAX_LIST):
    """Draw independent sampled lists under `sampler_spec` until `budget` is exhausted."""
    p = llm.chat(prompt_tpl.format(q=q))
    P = llm.n_tokens(p)
    used, lists = 0, []
    while True:
        per = min(max_list, (budget - used) // parallel - P)
        k = parallel
        if per < MIN_GEN:
            per, k = min(max_list, _left(budget, used, P)), 1
            if per < MIN_GEN:
                break
        rs = yield [Request(p, per, sampler=sampler_spec) for _ in range(k)]
        for r in rs:
            used += r.cost
            lists.append(parse_list(r.text, not r.finished))
    return _aggregate_lists(lists), used


# ---------------------------------------------------------------------------
# Group 4: Set-Level Without-Replacement, Conditional, Verbalized & CoVe
# ---------------------------------------------------------------------------
def sampling_without_replacement(llm, q, budget, temperature=1.0):
    """10. Sequential sampling without replacement, in the spirit of Kool et al. (ICML 2019).
    NOT Stochastic Beam Search / Gumbel-top-k: each new list is sampled while a prefix trie masks
    the last token of every entity already drawn, so an exact repeat of a known name cannot be
    completed. Variants of a name (other spelling, other order) are not blocked."""
    p = llm.chat(LIST.format(q=q))
    P = llm.n_tokens(p)
    used, seen, seen_norms = 0, [], set()
    rounds = 0
    while True:
        per = min(MAX_LIST, _left(budget, used, P))
        if per < MIN_GEN:
            break
        [r] = yield [Request(p, per, sampler={"kind": "temp", "temperature": temperature},
                             wor_seen=tuple(seen))]
        used += r.cost
        rounds += 1
        items = parse_list(r.text, not r.finished)
        added = 0
        for a in items:
            k = norm(a)
            if k and k not in seen_norms:
                seen_norms.add(k)
                seen.append(a)
                added += 1
        if added == 0 and rounds >= 2:
            break
    return {"": seen}, used


def exclusion_sampling(llm, q, budget, temperature=1.0):
    """12a. Iterative Conditional Exclusion Sampling (Kirsten et al., COLM 2026).
    Samples sequentially, conditioning each round's prompt on previously sampled answers."""
    used, seen, seen_norms = 0, [], set()
    stale = 0
    while stale < 2:
        p = llm.chat(MORE.format(q=q, seen="; ".join(seen)) if seen else LIST.format(q=q))
        n = min(256, _left(budget, used, llm.n_tokens(p)))
        if n < MIN_GEN:
            break
        [r] = yield [Request(p, n, sampler={"kind": "top_p", "temperature": temperature, "top_p": 0.95})]
        used += r.cost
        added = 0
        for a in parse_list(r.text, not r.finished):
            k = norm(a)
            if k and k not in seen_norms:
                seen_norms.add(k)
                seen.append(a)
                added += 1
        stale = 0 if added > 0 else (stale + 1)
    return {"": seen}, used


def sample_verify(llm, q, budget, temperature=1.0):
    """Aux: Sample + CoVe Factored Verification (Dhuliawala et al., Findings ACL 2024).
    Spends half the budget sampling candidate lists (T=1.0), ranks unique candidates by sample
    frequency, and spends the remaining budget verifying each independently (Yes/No)."""
    p = llm.chat(LIST.format(q=q))
    P = llm.n_tokens(p)
    gen_budget = budget // 2
    used, lists = 0, []
    while True:
        per = min(MAX_LIST, (gen_budget - used) // 2 - P)
        k = 2
        if per < MIN_GEN:
            per, k = min(MAX_LIST, _left(gen_budget, used, P)), 1
            if per < MIN_GEN:
                break
        rs = yield [Request(p, per, sampler={"kind": "temp", "temperature": temperature}) for _ in range(k)]
        for r in rs:
            used += r.cost
            lists.append(parse_list(r.text, not r.finished))
    agg = _aggregate_lists(lists)
    counts = Counter(norm(a) for l in lists for a in {norm(x): x for x in l if norm(x)}.values())
    surface = {}
    for a in agg["union"]:
        surface.setdefault(norm(a), a)
    cands = [surface[k] for k, _ in counts.most_common()]

    reqs, est_cost = [], used
    for a in cands:
        vp = llm.chat(VERIFY.format(q=q, a=a))
        c = llm.n_tokens(vp) + 2
        if est_cost + c > budget:
            break
        reqs.append((a, Request(vp, 2, sampler={"kind": "greedy"})))
        est_cost += c
    kept = []
    if reqs:
        rs = yield [x for _, x in reqs]
        for (a, _), v in zip(reqs, rs):
            used += v.cost
            if v.text.strip().lower().startswith("yes"):
                kept.append(a)
    return {"": kept, "_unverified": cands}, used


METHODS = {
    # Group 0: Deterministic anchor
    "greedy": greedy,
    # Group 1: Foundational Static Samplers
    "temp_1.0": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "temp", "temperature": 1.0}),
    "temp_1.5": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "temp", "temperature": 1.5}),
    "top_k": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "top_k", "temperature": 1.0, "top_k": 50}),
    "top_p": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "top_p", "temperature": 1.0, "top_p": 0.9}),
    # Group 2: Information-Theoretic Samplers (TACL 2023 / EMNLP 2022)
    "typical": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "typical", "temperature": 1.0, "typical_p": 0.9}),
    "eta": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "eta", "temperature": 1.0, "eta_eps": 3e-4}),
    # Group 3: Adaptive & Logit-Space Token SOTA (ICLR 2025 Oral / ACL 2025 / EDT 2024)
    "min_p": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "min_p", "temperature": 1.5, "min_p": 0.1}),
    "top_nsigma": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "top_nsigma", "temperature": 1.5, "nsigma": 1.0}),
    "edt": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "edt", "t0": 1.0, "theta": 1.0, "base": 0.8, "top_p": 0.95}),
    # Group 4: Sequence / Set-Level, Contrasted-Layer, Conditional & Verbalized SOTA
    "wor_trie": lambda llm, q, b: sampling_without_replacement(llm, q, b, temperature=1.0),
    "dola": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "dola", "temperature": 1.0, "alpha": 0.1}, parallel=2),
    "exclusion": lambda llm, q, b: exclusion_sampling(llm, q, b, temperature=1.0),
    "verbalized": lambda llm, q, b: repeated_sampling(
        llm, q, b, {"kind": "temp", "temperature": 1.0}, prompt_tpl=VERBALIZED, max_list=192),
    # Reference Post-Verification Baseline (ACL Findings 2024)
    "sample_verify": lambda llm, q, b: sample_verify(llm, q, b, temperature=1.0),
}
