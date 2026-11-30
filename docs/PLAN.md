# Research plan (revised 2026-11-30)

Working rule: baselines first, then analysis, then the method. Nothing below claims a result.

## 1. Problem

A question has many correct answers (*"Who won the Fields Medal?"*). We ask a frozen LLM, closed-book,
for **one** answer per call, and we call it `N` times. How should the `N` draws be sampled so that the
set of distinct answers covers more of the correct set, including its rare members, without adding wrong
answers?

This is *sampling*, not *enumeration*. Enumeration asks once for a list ("list all physicists"). Sampling
asks for one answer repeatedly and relies on randomness for variety. The known failure of sampling is
**concentration**: the draws repeat a few famous answers (Einstein), so `N` draws give far fewer than `N`
distinct answers (Kirsten et al., arXiv:2609.04835: Qwen3-4B names 2.78 distinct valid people in 10 draws
on average). Remedies that force variety (excluding named answers, high temperature) are known to
produce invalid names, but that paper does not measure precision and leaves mitigation to future work.

## 2. Research questions (fixed before running; each has its outcome reading)

**RQ1 — Concentration.** With the one-answer prompt, how concentrated are `N = 100` draws, and how much of
the correct set do they cover, per popularity tier?
Measured by: `Top1%`, `#Uniq`, `SampleAcc`, `Recall` and `Recall` by tier for `temp_1.0` (the reference).

| Outcome | Reading |
|---|---|
| high `Top1%`, tier-1 recall much above tier-5 recall | concentration on head answers is the problem to solve |
| low `Top1%` but low recall everywhere | the draws are varied but wrong or off-target: knowledge, not concentration, is the limit |

**RQ2 — Decoding samplers.** Do truncation, entropy-adaptive and layer-contrast decoders (top-k, top-p,
typical, eta, min-p, top-nσ, EDT, DoLa, temperature 0.7/1.0/1.5) cover more of the correct set than
`temp_1.0` at the same `N`, and at what cost in `Precision`?
Measured by: `P`, `R`, `F1`, `TailR` against `temp_1.0`, with bootstrap confidence intervals over questions.

| Outcome | Reading |
|---|---|
| a sampler raises `R` and `TailR` with `P` unchanged within the interval | token-level decoding already helps; our method must beat it |
| every sampler that raises `R` lowers `P` | a trade-off frontier: the target is to push it outward |
| no sampler moves `R` or `TailR` beyond the interval | decoding-time knobs do not address concentration |

**RQ3 — Stateful and set-level protocols.** Do protocols that use the draw history or ask for several
answers per call (without replacement, exclusion, verbalized sampling, multi-output lists,
sample-then-verify) beat independent sampling at the same `N`, and how does each behave as `n` grows from
1 to `N`?
Measured by: the same four metrics plus the curves of cumulative valid and invalid distinct answers over
`n`; for exclusion, the stall rate (draws that repeat an excluded answer).

| Outcome | Reading |
|---|---|
| a protocol has higher `R`/`TailR` and lower `P` than `temp_1.0`, with invalid answers growing faster than valid ones after some `n` | it buys coverage with errors |
| multi-output lists reach higher `R` than single-answer draws at equal `P` | enumeration is a strong competitor; the paper must say when sampling is preferable |
| sample-then-verify keeps `P` high but `TailR` collapses | a filter cannot recover what was not drawn |

**RQ4 — Headroom: does the model know what it does not say?** For correct answers that no draw produced,
does the model accept them when judged one at a time?
Measured by: for each gold answer, `V = P(Yes)/(P(Yes)+P(No))` for "Is X a correct answer to q?"; acceptance
rate (`V >= 0.5`) of gold answers that were never drawn, by tier, against acceptance of the model's own
wrong draws.

| Outcome | Reading |
|---|---|
| missed tail answers are accepted far more often than own wrong draws | headroom exists: the knowledge is there, the draws do not reach it |
| missed tail answers are rejected as often as wrong draws | the model does not know them; no sampler can recover them closed-book |
| everything is accepted, own wrong draws included (AUROC near 0.5) | the judge cannot tell right from wrong; no headroom is claimed either way |

The model's own wrong draws are the control: without them, a judge that says "Yes" to everything would look
like proof that the knowledge is present. (A 0.6B test model does exactly this.)

**RQ5 — Generality.** Do the RQ2/RQ3 conclusions hold for Qwen3-8B and OLMo-2-7B-Instruct?
Read as: same ordering of methods and same sign of the `P` versus `R` trade-off, or not.

(The question for our own method is added after the baselines are in; it cannot be stated before.)

## 3. Benchmarks (`data/*.jsonl`, one question per line)

All three have a finite, verifiable correct set `G(q)` of entities (Wikidata QID, aliases, popularity =
number of Wikipedia language editions, "sitelinks").

| Benchmark | What it is | dev / test | `|G|` |
|---|---|---:|---:|
| Wikidata | sets with an explicit rule: awards, offices, works by one author, notable people | 50 / 100 | 13 – 280 |
| QAMPARI (Amouyal et al., 2023) | multi-answer factual questions from Wikipedia | 50 / 300 | 10 – 119 |
| QUEST (Malaviya et al., 2023) | entity sets with AND / OR / NOT conditions | 100 / 300 | 10 – 20 |

Development questions are used for debugging and for any hyper-parameter; test questions are run once the
protocol is frozen. Known limits: reference sets are incomplete, so measured precision is a lower bound;
popularity is unknown for a few answers (they never enter the tail).

## 4. Metrics (per question, then averaged over questions, in %)

`P` = distinct answers drawn that are in `G` divided by distinct answers drawn. Strings naming the same
entity count once (name or alias match, after lowercasing and removing accents and punctuation).

* **Precision** = |P ∩ G| / |P| (0 if nothing was drawn)
* **Recall** = |P ∩ G| / |G|
* **F1** = 2 · Precision · Recall / (Precision + Recall)
* **Tail Recall** = |P ∩ G_tail| / |G_tail|, `G_tail` = tier T5: answers sorted by descending sitelinks (ties by id)
  and cut into 5 consecutive parts, the last part is the tail (2-4 answers per question on QUEST)

Diagnostics that are not headline numbers: `#Uniq` (distinct answers), `Top1%` (share of draws repeating
the most frequent answer), `SampleAcc` (share of raw draws that are correct). Figures: recall by
popularity tier; precision against tail recall; cumulative distinct valid and invalid answers over `n`.

## 5. Models

Primary: `Qwen/Qwen3-4B` (fp16, thinking off), `N = 100`, `max_new = 24` tokens per draw. Later: `Qwen3-8B`
and `OLMo-2-1124-7B-Instruct`. Hardware: Kaggle GPU T4 x2, one worker per GPU.

## 6. Methods run as baselines

26 configurations, 47 result rows; every truncation rule at T = 1.0 and T = 1.5 (so rule and temperature are
not confounded). See `docs/BASELINES.md` (settings, source, and where we differ from the source paper).
Cost (tokens evaluated, seconds per question) is reported for every row; `N` is matched, compute is not.
Statistics: 95% bootstrap intervals over questions; paired bootstrap against `temp_1.0/union`.
