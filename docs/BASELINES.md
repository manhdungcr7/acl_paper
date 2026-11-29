# Sampling Baselines & Source-Paper Verification (`Qwen3-4B`, `B = 4,000` tokens/question)

All methods use the same model (`Qwen/Qwen3-4B` in `float16`), closed-book evaluation, and strict
token budget $B = 4{,}000$ (every call pays `n_prompt + n_gen`; execution stops before exceeding $B$).
Multi-list samplers report two zero-extra-cost aggregations from the same trajectories:
- **`union`**: every unique answer appearing $\ge 1$ time
- **`vote`**: answers appearing in $\ge 2$ sampled lists (Self-Consistency, Wang et al., ICLR 2023)

Total: **15 methods $\rightarrow$ 26 evaluated rows**.

| # | Name | Exact Configuration | Verified Primary Citation | Fidelity Notes |
|---|---|---|---|---|
| 0 | `greedy` | $T = 0$, single list | Deterministic baseline | Exact |
| 1 | `temp_1.0` | $T = 1.0$, no truncation | Ancestral sampling | Exact |
| 2 | `temp_1.5` | $T = 1.5$, no truncation | High-temperature ancestral | Exact |
| 3 | `top_k` | $k = 50, T = 1.0$ | Fan et al., ACL 2018 | Exact |
| 4 | `top_p` | $p = 0.90, T = 1.0$ | Holtzman et al., ICLR 2020 | Exact |
| 5 | `typical` | $\tau = 0.90, T = 1.0$ | Meister et al., TACL 2023 | Exact |
| 6 | `eta` | $\epsilon = 3\times 10^{-4}, T = 1.0$, $\eta = \min(\epsilon, \sqrt{\epsilon}e^{-H})$ | Hewitt et al., Findings EMNLP 2022 (*Table 1 optimal $\epsilon \in \{3\text{e-}4, 9\text{e-}4\}$*) | Exact |
| 7 | `min_p` | $p_{\min} = 0.10, T = 1.5$ (temperature then $p_{\min} p_{\max}$ filter) | Nguyen et al., ICLR 2025 Oral (*arXiv:2407.01082*) | Exact |
| 8 | `top_nsigma` | $n = 1.0, T = 1.5$ ($z_v \ge z_{\max} - n\sigma(\mathbf{z})$, then temperature) | Tang et al., ACL 2025 Main (*arXiv:2411.07641, default $n=1.0$*) | Exact |
| 9 | `edt` | $T(H) = T_0 \cdot N^{\theta / H}$ ($T_0 = 1.0, \theta = 1.0, N = 0.8$, clamped $[0.05, 1.0]$) + `top_p = 0.95` | Shimao Zhang, Yu Bao, Shujian Huang, *arXiv:2403.14541* (2024) (*Sec. 3.3, Sec. 4.1 `p=0.95`, Table 4 QA best `T0=1.0, theta=1.0`*) | Exact |
| 10 | `wor_trie` | $T = 1.0$; sequential lists with a prefix trie masking the final token of every previously drawn entity surface | Inspired by Kool et al., ICML 2019 | Practical prefix-trie without-replacement over list items (**not** Gumbel-top-$k$ Stochastic Beam Search; lexical aliases of an already-drawn entity are not blocked) |
| 11 | `dola` | Dynamic per-step premature layer $j^* = \arg\max_{j \in \{L/2, 2L/3, 5L/6\}} \mathrm{JSD}(p_L \parallel p_j)$, APC $\alpha = 0.10$, sampled at $T = 1.0$ | Chuang et al., ICLR 2024 (*Eq. 2–5*) | Uses 3 representative upper-bucket layers for JSD selection (faster on T4 than checking every even layer) and samples ($T=1.0$) to produce multi-list sets |
| 12 | `exclusion` | Sequential rounds of `"list more answers NOT already listed"`, $T = 1.0$, `top_p = 0.95`, 256 max new tokens/round | Elisabeth Kirsten, Nicole Krämer, Muhammad Bilal Zafar, **COLM 2026** (*arXiv:2609.04835, Sec. 3.1 latent exclusion probing*) | Adapted to fixed token budget $B$ |
| 13 | `verbalized` | `VS-Standard`: $\lceil N/k \rceil$ calls asking for $k = 5$ answers with their probabilities at $T = 1.0$, collecting $(y_1,\dots,y_5)$ per call | Jiayi Zhang, Simon Yu, Derek Chong, Anthony Sicilia, Michael R. Tomz, Christopher D. Manning, Weiyan Shi, **ICML 2026** (*PMLR 306, Table 1 & Sec. 4.2*) | Exact `VS-Standard` ($k=5$ per call; in `VS-Standard`, verbalizing $\hat{p}_i$ conditions the distribution prompt while all $k$ sampled items are collected directly) |
| 14 | `sample_verify` | Half budget ($B/2$) sampling candidate lists at $T = 1.0$, remaining budget running isolated `Yes/No` verification ordered by candidate frequency | After Factored CoVe (Dhuliawala et al., Findings ACL 2024) | Factored Yes/No filtering of sampled candidates without final prose revision |

## Evaluation Notes

- **Per-list cap**: `512` generated tokens (`192` for 5-item `verbalized` calls); if a call is truncated at its token cap, the incomplete final line is dropped before parsing.
- **Closed-world lower bound**: Reference lists from Wikipedia/Wikidata are inevitably incomplete, so measured closed-world `Precision` is a conservative lower bound across all benchmarks (`docs/PLAN.md`).
