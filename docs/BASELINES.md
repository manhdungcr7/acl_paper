# Sampling baselines (Qwen3-4B, `N = 100` draws per question)

One frozen model (`Qwen/Qwen3-4B`, fp16, thinking off), closed book, one-answer prompt, at most 24 new
tokens per draw. **26 configurations -> 47 result rows**: the 21 independent-draw configurations are scored
as `union` (every distinct answer) and `vote` (answers drawn at least twice, self-consistency, Wang et
al., ICLR 2023); the other 5 (`greedy`, `wor_trie`, `exclusion`, `list_exclusion`, `sample_verify`) give one
row each.

Every truncation or adaptive rule runs at **T = 1.0 and T = 1.5**, so that a rule's effect is not
confounded with the temperature at which it was published. `N` is matched; **compute is not** (a prompt that
lists excluded names is longer, a list call writes many answers, a verification call writes one token), so
every row reports tokens evaluated (prompt + generated, summed over calls) and seconds per question.

| Method ID | Setting | Source | Fidelity |
|---|---|---|---|
| `greedy` | T = 0, N = 1 | - | exact |
| `temp_0.7`, `temp_1.0`, `temp_1.5` | no truncation | ancestral sampling | exact; `temp_1.0` is the reference |
| `top_k_T{1.0,1.5}` | k = 50 | Fan et al., ACL 2018 | exact |
| `top_p_T{1.0,1.5}` | p = 0.9 | Holtzman et al., ICLR 2020 | exact |
| `typical_T{1.0,1.5}` | mass 0.9 | Meister et al., TACL 2023 | exact |
| `eta_T{1.0,1.5}` | eps = 3e-4 | Hewitt et al., Findings EMNLP 2022 | exact formula min(eps, sqrt(eps) exp(-H)) |
| `min_p_T{1.0,1.5}` | p_min = 0.1 | Nguyen et al., ICLR 2025 | exact (temperature, then truncation) |
| `top_nsigma_T{1.0,1.5}` | n = 1.0 | Tang et al., ACL 2025 | exact (truncation on raw logits, then temperature) |
| `edt_T{1.0,1.5}` | T0 in {1.0, 1.5}, theta = 1, N0 = 0.8, then top-p 0.95 | Zhang et al., arXiv:2403.14541 | formula as published; defaults not tuned and not re-checked against the paper by us |
| `dola_T{1.0,1.5}` | alpha = 0.1 | Chuang et al., ICLR 2024 | **simplified**: early layer chosen among 3 candidate layers (L/2, 2L/3, 5L/6) instead of a whole bucket; sampled, not greedy; not run on 7-8B models |
| `wor_trie` | T = 1.0; a prefix trie blocks the last token of every name already drawn | in the spirit of Kool et al., ICML 2019 | **approximation**: not Stochastic Beam Search / Gumbel-top-k; only exact token sequences are blocked |
| `exclusion` | T = 1.0, top-p 0.95; prompt names the last 60 answers drawn; stops after 10 repeats in a row | Kirsten et al., arXiv:2609.04835 | close to their latent protocol; may use fewer than N draws |
| `verbalized` | 20 calls x 5 answers with verbalized probabilities, T = 1.0 | Zhang et al., arXiv:2510.01171 (VS-Standard) | probabilities are discarded, only the items are used |
| `sample_verify` | N draws at T = 1.0, then a Yes/No check of every distinct answer | after CoVe, Dhuliawala et al., Findings ACL 2024 | no revision step; all N draws kept (no cut in generation) |
| `multi_output` | 10 independent calls x 10 answers, T = 1.0 | enumeration baseline (Kirsten et al., multi-output) | independent calls: repeats the most likely names |
| `list_exclusion` | 10 rounds x 10 **new** answers given the list so far, T = 1.0 | enumeration with exclusion (cf. multi-turn of Kirsten et al.) | stronger enumeration baseline; stops after 3 rounds with nothing new |

## What the paper may and may not say

* **Venues.** The arXiv pages of Kirsten et al. (2609.04835) and of Verbalized Sampling (2510.01171) state
  **no venue**; cite them as arXiv preprints. Artificial Hivemind (2510.22954) states "NeurIPS 2025 D&B
  Paper (Oral)".
* **Hyper-parameters** (`eta`, `edt`, `top_nsigma`, `min_p`) are the stated defaults, not tuned. A reviewer
  may ask for a sweep; do it on development questions only.
* **Precision is a lower bound**: a correct answer missing from the reference counts as wrong. The open-world
  audit (`python -m setqa.audit`) estimates the size of this effect.
