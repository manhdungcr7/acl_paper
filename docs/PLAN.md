# Research Plan (ACL 2027 Main Track — Sampling-First Workflow)

## Problem Statement

Given a question with multiple valid answers, how can a **frozen LLM**, under **closed-book**
conditions and a **finite token budget $B$**, generate an answer set with high overall coverage
and broad knowledge diversity — discovering **long-tail** and hard-to-access entities rather than
collapsing onto popular head answers — while maintaining **factual precision**?

Methodological direction: **Novel Inference-Time Sampling**.
Scientific discipline: **Baselines & Diagnostics First**. No manuscript claims or paper prose are
drafted prior to collecting and analyzing real empirical measurements.

## Benchmarks (`data/*.jsonl`)

| Benchmark | Description | `dev` / `test` | Gold Size | Popularity & Aliases |
|---|---|---:|---:|---|
| **QUEST** *(Malaviya et al., ACL 2023)* | Implicit set operations (`AND`, `OR`, `NOT`) across films, books, plants, animals | `100` / `300` | $\ge 10$ | Wikidata QID + sitelinks + aliases |
| **QAMPARI** *(Amouyal et al., GEM/NAACL 2023)* | Open-domain multi-answer questions over Wikipedia paragraphs & tables | `50` / `300` | $10\text{--}150$ | Wikidata QID + sitelinks + aliases |
| **Wikidata Set-QA** *(after CoVe, Findings ACL 2024)* | Controlled 2-constraint intersections (`born_in`, `studied_at`) | `50` / `100` | $40\text{--}245$ | Wikidata QID + sitelinks + aliases |

## Metrics (computed per question, then macro-averaged in %)

Let $G$ be canonical gold entity IDs and $P$ be deduplicated predicted answers (aliases merged):
1. **Precision (`P`)** $= |P \cap G| / |P|$ (`0` if $P = \emptyset$)
2. **Recall (`R`)** $= |P \cap G| / |G|$
3. **F1** $= 2PR / (P + R)$
4. **Tail Recall (`TailR`)** $= |P \cap G_{\text{tail}}| / |G_{\text{tail}}|$, where $G_{\text{tail}}$ is the 20% least popular gold entities of that question by Wikidata sitelinks.

Plus diagnostic curves of **Recall across 5 Popularity Tiers (`T1 Head` $\to$ `T5 Tail`)** and the **Precision vs. Tail Recall Pareto frontier**.

## Inference Budget & Backbone Models

- **Fixed Budget**: $B = 4{,}000$ tokens per question (all prompt prefill + generated tokens across calls). Every method terminates strictly at $\le B$ tokens.
- **Primary Model**: `Qwen/Qwen3-4B` (`float16`, 2 parallel workers on Kaggle `GPU T4 x2`).
- **Scale & Cross-Family Generalization (Stage 2)**: `Qwen/Qwen3-8B` and `allenai/OLMo-2-1124-7B-Instruct`.

## Sampling Baselines & Current SOTA (`setqa/samplers.py`, `setqa/methods.py`)

Multi-list samplers report both **`union`** ($\ge 1$ occurrence) and **`vote`** ($\ge 2$ occurrences, Self-Consistency) from the same sampled trajectories:

0. **`greedy`**: Deterministic decoding ($T = 0$).
1. **Foundational Static Samplers**:
   - `temp_1.0` ($T = 1.0$) & `temp_1.5` ($T = 1.5$)
   - `top_k` ($k = 50, T = 1.0$, Fan et al., ACL 2018)
   - `top_p` ($p = 0.9, T = 1.0$, Holtzman et al., ICLR 2020)
2. **Information-Theoretic Samplers**:
   - `typical` ($\tau = 0.9, T = 1.0$, Meister et al., TACL 2023)
   - `eta` ($\epsilon = 3\times 10^{-4}, T = 1.0$, Hewitt et al., Findings EMNLP 2022)
3. **2024–2025 Adaptive & Logit-Space SOTA**:
   - `min_p` ($p_{\min} = 0.1, T = 1.5$, Nguyen et al., ICLR 2025 Oral)
   - `top_nsigma` ($n = 1.0, T = 1.5$, Tang et al., ACL 2025 Main)
   - `edt` ($T_0 = 1.5, \theta = 1.0, N = 0.8$, Zhang et al., 2024 — Entropy-based Dynamic Temperature)
4. **Set-Level, Factuality-Contrasted & Conditional Sampling**:
   - `wor_trie` (Sequence-level Prefix-Trie Sampling Without Replacement, Kool et al., ICML 2019)
   - `dola` ($\alpha = 0.1, T = 1.0$, Chuang et al., ICLR 2024 — Contrasting Layers)
   - `exclusion` (Iterative Conditional Exclusion Sampling, Kirsten et al., COLM 2026)
   - `verbalized` (Verbalized Probability Sampling, Zhang et al., 2026)
   - `sample_verify` (Sample + CoVe Independent Verification, Dhuliawala et al., Findings ACL 2024)
