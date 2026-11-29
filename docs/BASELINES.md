# Sampling baselines (Qwen3-4B, budget B = 4,000 tokens per question)

All methods use the same chat prompt (`LIST` in `setqa/methods.py`), the same model, and the same
budget: every call pays its prompt tokens plus the tokens it writes; a method stops before it
would exceed B. Multi-list methods are scored two ways from the same run:
**union** (every answer that appears) and **vote** (answers that appear in >= 2 lists, i.e.
self-consistency, Wang et al., ICLR 2023). 15 methods -> 26 rows.

"Faithful" = the same algorithm as the source paper. "Simplified" = a deliberate change, listed.

| # | Name | Setting | Source | Fidelity |
|---|---|---|---|---|
| 0 | `greedy` | T = 0, one list | - | exact |
| 1 | `temp_1.0` | T = 1.0, no truncation | ancestral sampling | exact |
| 2 | `temp_1.5` | T = 1.5, no truncation | ancestral sampling | exact |
| 3 | `top_k` | k = 50, T = 1.0 | Fan et al., ACL 2018 | exact |
| 4 | `top_p` | p = 0.9, T = 1.0 | Holtzman et al., ICLR 2020 | exact |
| 5 | `typical` | mass 0.9, T = 1.0 | Meister et al., TACL 2023 | exact |
| 6 | `eta` | epsilon = 3e-4, T = 1.0 | Hewitt et al., Findings EMNLP 2022 | exact formula min(eps, sqrt(eps)·exp(-H)) |
| 7 | `min_p` | min_p = 0.1, T = 1.5 | Nguyen et al., ICLR 2025 | exact (temperature, then truncation) |
| 8 | `top_nsigma` | n = 1.0, T = 1.5 | Tang et al., ACL 2025 | exact (truncation on raw logits, then temperature) |
| 9 | `edt` | T = T0·N^(theta/H), T0 = 1.5, N = 0.8, theta = 1.0, T clamped to [0.05, 1.5] | Zhang et al., 2024 | formula as published; **hyper-parameters not tuned or checked against the paper's defaults**; no truncation |
| 10 | `wor_trie` | T = 1.0; rounds of one list, a prefix trie blocks the last token of every name already drawn | in the spirit of Kool et al., ICML 2019 | **simplified**: not Stochastic Beam Search / Gumbel-top-k; only exact repeats are blocked |
| 11 | `dola` | final layer vs. the middle layer, alpha = 0.1, then T = 1.0 | Chuang et al., ICLR 2024 | **simplified**: one fixed premature layer instead of the paper's dynamic layer selection; sampled, not greedy |
| 12 | `exclusion` | rounds of "list more answers not already listed", T = 1.0, top-p 0.95, 256 tokens per call | iterative exclusion prompting (Kirsten et al.) | simplified: our prompt and sampler |
| 13 | `verbalized` | T = 1.0 with a prompt asking for answers with probabilities | Verbalized Sampling (Zhang et al.) | **simplified**: the stated probabilities are discarded; only the list is used |
| 14 | `sample_verify` | half the budget on 2-list batches at T = 1.0, then a Yes/No check of each unique answer in order of frequency | CoVe, Dhuliawala et al., Findings ACL 2024 | simplified: factored verification of the sampled pool, no revision step |

Per-list cap: 512 generated tokens (so a 4,000-token budget gives about 7 lists); a list cut off by
the cap loses its last line.

## Things to check before these rows go into a paper

* Venues and years of rows 9, 12, 13 were given by the authors from memory; verify them in the
  bibliography before citing.
* The default hyper-parameters of `eta`, `edt`, and `top_nsigma` come from the task description,
  not from tuning. A reviewer may ask for a small sweep; if so, tune on dev only.
* All numbers are closed-world: a correct answer missing from a reference list counts as wrong,
  so precision is a lower bound (see `docs/PLAN.md`).
