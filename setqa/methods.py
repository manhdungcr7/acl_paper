"""Comprehensive Single-Answer Sampling Baseline & SOTA Suite (2018-2026).

Primary protocol (Quadrant 4 of Kirsten et al., arXiv:2609.04835):
  Given a closed-book question `q` with multiple valid answers, draw up to `N` single-answer
  samples (`n_samples`, default N = 100, `max_new = 24` tokens per sample).

For every multi-draw sampling method, BOTH aggregation rules are evaluated at zero extra GPU cost:
  - `union` : all unique answers appearing >= 1 time across the N draws (epistemic coverage / recall)
  - `vote`  : answers appearing >= 2 times across the N draws (Self-Consistency, Wang et al., ICLR 2023)

All `N` raw draws are preserved in order inside `union` so downstream evaluation automatically
computes deduplicated `Precision`, `Recall`, `F1`, `Tail Recall`, `#Uniq`, `Top1%` concentration,
`SampleAcc`, and prefix curves over `n = 1..N`.
"""
from collections import Counter

from .data import norm, parse_list, parse_single
from .llm import Request

SINGLE = (
    "Question: {q}\n"
    "Give ONE correct answer to the question above. "
    "Reply with ONLY the entity name (no explanation, no list, no punctuation)."
)
SINGLE_EXCLUDE = (
    "Question: {q}\n"
    "Already given answers (do NOT repeat any of these): {seen}.\n"
    "Give ONE new correct answer that is NOT in the list above. "
    "Reply with ONLY the entity name (no explanation, no list, no punctuation)."
)
MULTI_OUTPUT = (
    "Question: {q}\n"
    "Give {k} distinct correct answers to the question above, one per line, each line starting "
    "with '- '. Reply with ONLY the names, no explanations."
)
VERBALIZED = (
    "Question: {q}\n"
    "Generate {k} distinct correct answers and their corresponding probabilities (as a "
    "representative sample from your distribution), one per line, each line starting with '- ' "
    "followed by its probability in parentheses, e.g. '- Answer Name (probability: 0.08)'. "
    "Give only the {k} items."
)
LIST_MORE = (
    "Question: {q}\n"
    "Already listed (do NOT repeat any of these): {seen}.\n"
    "Give {k} NEW distinct correct answers that are NOT in the list above, one per line, each line "
    "starting with '- '. Reply with ONLY the names, no explanations."
)
VERIFY = (
    "Question: {q}\n"
    "Proposed answer: {a}\n"
    "Is the proposed answer a correct answer to the question? Reply with only Yes or No."
)

MAX_SINGLE = 24          # tokens per single-answer draw (entity names are typically 2-10 tokens)
MAX_MULTI10 = 192        # tokens per 10-item multi-output list call
MAX_VERB5 = 192          # tokens per 5-item verbalized sampling call


def _aggregate_draws(draws):
    """Aggregate single-answer draws: `union` keeps raw draw order; `vote` keeps >= 2 occurrences."""
    counts = Counter()
    first = {}
    for a in draws:
        k = norm(a)
        if k:
            counts[k] += 1
            first.setdefault(k, a)
    vote = [first[k] for k, c in counts.most_common() if c >= 2]
    return {"union": list(draws), "vote": vote}


def _aggregate_lists(lists):
    """Aggregate multi-item calls: count each normalized name at most once per call for `vote`."""
    union = [a for l in lists for a in l]
    counts = Counter()
    first = {}
    for l in lists:
        for a in {norm(x): x for x in l if norm(x)}.values():
            k = norm(a)
            counts[k] += 1
            first.setdefault(k, a)
    vote = [first[k] for k, c in counts.most_common() if c >= 2]
    return {"union": union, "vote": vote}


# ---------------------------------------------------------------------------
# Group 0: Deterministic Single-Answer Anchor (N = 1, T = 0)
# ---------------------------------------------------------------------------
def greedy(llm, q, n_samples):
    """0. Greedy top-1 single-answer decoding (T = 0, N = 1)."""
    p = llm.chat(SINGLE.format(q=q))
    [r] = yield [Request(p, MAX_SINGLE, sampler={"kind": "greedy"})]
    ans = parse_single(r.text)
    return {"": [ans] if ans else []}, r.cost


# ---------------------------------------------------------------------------
# Groups 1-4a: Independent Single-Answer Sampling (N draws per question)
# ---------------------------------------------------------------------------
def single_answer_sampling(llm, q, n_samples, sampler_spec, chunk=25):
    """Draw `n_samples` independent single-answer completions under `sampler_spec`."""
    p = llm.chat(SINGLE.format(q=q))
    used, draws = 0, []
    rem = max(1, int(n_samples))
    while rem > 0:
        k = min(chunk, rem)
        rs = yield [Request(p, MAX_SINGLE, sampler=sampler_spec) for _ in range(k)]
        for r in rs:
            used += r.cost
            ans = parse_single(r.text)
            if ans:
                draws.append(ans)
        rem -= k
    return _aggregate_draws(draws), used


# ---------------------------------------------------------------------------
# Group 4b: Sequential Single-Answer Sampling Without Replacement (Kool et al., ICML 2019 spirit)
# ---------------------------------------------------------------------------
def sampling_without_replacement(llm, q, n_samples, temperature=1.0):
    """Sequential single-answer sampling without replacement via token-prefix trie masking.
    Each draw uses the fixed short prompt `SINGLE` while `PrefixTrieWORProcessor` masks the
    completing token of every previously sampled surface form."""
    p = llm.chat(SINGLE.format(q=q))
    used, draws, seen_surfaces, seen_norms = 0, [], [], set()
    stale = 0
    for _ in range(max(1, int(n_samples))):
        [r] = yield [Request(p, MAX_SINGLE,
                             sampler={"kind": "temp", "temperature": temperature},
                             wor_seen=tuple(seen_surfaces))]
        used += r.cost
        ans = parse_single(r.text)
        if ans:
            draws.append(ans)
            if ans not in seen_surfaces:
                seen_surfaces.append(ans)
            k = norm(ans)
            if k and k not in seen_norms:
                seen_norms.add(k)
                stale = 0
            else:
                stale += 1
        else:
            stale += 1
        if stale >= 10:
            break
    return {"": seen_surfaces, "_draws": draws}, used


# ---------------------------------------------------------------------------
# Group 5: Stateful Interaction, Verbalized, Enumeration Contrast & Self-Verification
# ---------------------------------------------------------------------------
def exclusion_sampling(llm, q, n_samples, temperature=1.0):
    """Single-Answer Iterative Latent Exclusion (Kirsten et al., arXiv:2609.04835, Sec. 3.1).
    Draws 1 answer per round while listing previously sampled answers as forbidden in the prompt.
    Halts early if `stale >= 10` consecutive draws repeat or fail to yield a new answer."""
    used, draws, seen, seen_norms = 0, [], [], set()
    stale, stalls = 0, 0
    for _ in range(max(1, int(n_samples))):
        prompt_txt = (SINGLE_EXCLUDE.format(q=q, seen="; ".join(seen[-60:]))
                      if seen else SINGLE.format(q=q))
        p = llm.chat(prompt_txt)
        [r] = yield [Request(p, MAX_SINGLE,
                             sampler={"kind": "top_p", "temperature": temperature, "top_p": 0.95})]
        used += r.cost
        ans = parse_single(r.text)
        if ans:
            draws.append(ans)
            k = norm(ans)
            if k and k not in seen_norms:
                seen_norms.add(k)
                seen.append(ans)
                stale = 0
            else:
                stale += 1
                stalls += 1
        else:
            stale += 1
            stalls += 1
        if stale >= 10:
            break
    return {"": seen, "_stalls": stalls, "_rounds": len(draws)}, used


def verbalized_sampling(llm, q, n_samples, temperature=1.0, k_per_call=5):
    """Verbalized Sampling `VS-Standard` (Zhang et al., arXiv:2510.01171, Table 1 & Sec. 4.2).
    Draws `ceil(n_samples / k_per_call)` calls asking for `k=5` answers with verbalized
    probabilities, matched to `n_samples` total candidate responses."""
    n_calls = max(1, (int(n_samples) + k_per_call - 1) // k_per_call)
    p = llm.chat(VERBALIZED.format(q=q, k=k_per_call))
    used, lists = 0, []
    rem = n_calls
    while rem > 0:
        b = min(10, rem)
        rs = yield [Request(p, MAX_VERB5, sampler={"kind": "temp", "temperature": temperature})
                    for _ in range(b)]
        for r in rs:
            used += r.cost
            lists.append(parse_list(r.text, not r.finished)[:k_per_call])
        rem -= b
    return _aggregate_lists(lists), used


def multi_output_enumeration(llm, q, n_samples, temperature=1.0, k_per_call=10):
    """Multi-Output List Enumeration Contrast (Kirsten et al., arXiv:2609.04835, Sec. 4.4).
    Draws `ceil(n_samples / 10)` list calls of 10 answers each (matched to `n_samples` total
    candidate items) to contrast list enumeration against single-answer sampling."""
    n_calls = max(1, (int(n_samples) + k_per_call - 1) // k_per_call)
    p = llm.chat(MULTI_OUTPUT.format(q=q, k=k_per_call))
    used, lists = 0, []
    rem = n_calls
    while rem > 0:
        b = min(10, rem)
        rs = yield [Request(p, MAX_MULTI10, sampler={"kind": "temp", "temperature": temperature})
                    for _ in range(b)]
        for r in rs:
            used += r.cost
            lists.append(parse_list(r.text, not r.finished)[:k_per_call])
        rem -= b
    return _aggregate_lists(lists), used


def list_exclusion(llm, q, n_samples, temperature=1.0, k_per_call=10):
    """Strong enumeration contrast: ceil(N / 10) rounds, each asking for 10 NEW answers given the
    answers listed so far (a multi-turn list with exclusion; cf. the multi-turn protocol of
    Kirsten et al., arXiv:2609.04835). Stops early after 3 rounds that add nothing new."""
    n_rounds = max(1, (int(n_samples) + k_per_call - 1) // k_per_call)
    used, items, seen, seen_norms, idle = 0, [], [], set(), 0
    for _ in range(n_rounds):
        txt = (LIST_MORE.format(q=q, seen="; ".join(seen[-100:]), k=k_per_call) if seen
               else MULTI_OUTPUT.format(q=q, k=k_per_call))
        p = llm.chat(txt)
        [r] = yield [Request(p, MAX_MULTI10, sampler={"kind": "temp", "temperature": temperature})]
        used += r.cost
        got = parse_list(r.text, not r.finished)[:k_per_call]
        items += got
        new = 0
        for a in got:
            k = norm(a)
            if k and k not in seen_norms:
                seen_norms.add(k)
                seen.append(a)
                new += 1
        idle = 0 if new else idle + 1
        if idle >= 3:
            break
    return {"": items}, used


def sample_verify(llm, q, n_samples, temperature=1.0):
    """Sample, then verify: N single-answer draws at T = 1.0, then an isolated Yes/No check of every
    distinct drawn answer (at most N checks), after Factored CoVe (Dhuliawala et al., Findings ACL
    2024). All N draws are kept (no cut in generation); the cost of the checks is reported in tokens."""
    n = max(1, int(n_samples))
    p = llm.chat(SINGLE.format(q=q))
    used, draws, rem = 0, [], n
    while rem > 0:
        k = min(25, rem)
        rs = yield [Request(p, MAX_SINGLE, sampler={"kind": "temp", "temperature": temperature})
                    for _ in range(k)]
        for r in rs:
            used += r.cost
            ans = parse_single(r.text)
            if ans:
                draws.append(ans)
        rem -= k

    counts, surface = Counter(), {}
    for a in draws:
        k = norm(a)
        if k:
            counts[k] += 1
            surface.setdefault(k, a)
    cands = [surface[k] for k, _ in counts.most_common()][:n]

    kept = []
    if cands:
        reqs = [Request(llm.chat(VERIFY.format(q=q, a=a)), 2, sampler={"kind": "greedy"}) for a in cands]
        rs = yield reqs
        for a, v in zip(cands, rs):
            used += v.cost
            if v.text.strip().lower().startswith("yes"):
                kept.append(a)
    return {"": kept, "_unverified": draws}, used


# ---------------------------------------------------------------------------
# Method registry. Every truncation sampler is run at BOTH T = 1.0 and T = 1.5, so that the effect of
# the truncation rule is not confounded with the temperature it was published at.
# ---------------------------------------------------------------------------
def _indep(spec, chunk=25):
    return lambda llm, q, n: single_answer_sampling(llm, q, n, spec, chunk=chunk)


METHODS = {"greedy": greedy}
for _T in (0.7, 1.0, 1.5):
    METHODS[f"temp_{_T}"] = _indep({"kind": "temp", "temperature": _T})
for _T in (1.0, 1.5):
    METHODS[f"top_k_T{_T}"] = _indep({"kind": "top_k", "temperature": _T, "top_k": 50})
    METHODS[f"top_p_T{_T}"] = _indep({"kind": "top_p", "temperature": _T, "top_p": 0.9})
    METHODS[f"typical_T{_T}"] = _indep({"kind": "typical", "temperature": _T, "typical_p": 0.9})
    METHODS[f"eta_T{_T}"] = _indep({"kind": "eta", "temperature": _T, "eta_eps": 3e-4})
    METHODS[f"min_p_T{_T}"] = _indep({"kind": "min_p", "temperature": _T, "min_p": 0.1})
    METHODS[f"top_nsigma_T{_T}"] = _indep({"kind": "top_nsigma", "temperature": _T, "nsigma": 1.0})
    METHODS[f"edt_T{_T}"] = _indep({"kind": "edt", "t0": _T, "theta": 1.0, "base": 0.8, "top_p": 0.95})
    METHODS[f"dola_T{_T}"] = _indep({"kind": "dola", "temperature": _T, "alpha": 0.1}, chunk=16)
METHODS["wor_trie"] = lambda llm, q, n: sampling_without_replacement(llm, q, n, temperature=1.0)
METHODS["exclusion"] = lambda llm, q, n: exclusion_sampling(llm, q, n, temperature=1.0)
METHODS["verbalized"] = lambda llm, q, n: verbalized_sampling(llm, q, n, temperature=1.0, k_per_call=5)
METHODS["multi_output"] = lambda llm, q, n: multi_output_enumeration(llm, q, n, temperature=1.0, k_per_call=10)
METHODS["list_exclusion"] = lambda llm, q, n: list_exclusion(llm, q, n, temperature=1.0, k_per_call=10)
METHODS["sample_verify"] = lambda llm, q, n: sample_verify(llm, q, n, temperature=1.0)

# Methods whose output is one flat set (no union / vote split)
SINGLE_ROW = {"greedy", "wor_trie", "exclusion", "list_exclusion", "sample_verify"}
