# Closed-Book Multi-Answer QA via Inference-Time Sampling

Benchmarking and developing inference-time sampling algorithms for frozen LLMs on set-seeking factual questions under a strict token budget ($B = 4{,}000$ tokens/question): maximizing **Recall** and **Long-Tail Recall** while preserving **Factual Precision**.

See [`docs/PLAN.md`](docs/PLAN.md) for full experimental specifications.

## Repository Structure

```text
data/            quest.jsonl (400), qampari.jsonl (350), wikidata.jsonl (150)
scripts/         build_quest.py, build_qampari.py, build_wikidata.py, build_notebook.py
setqa/           data.py (parsing & canonical entity matching), metrics.py (P, R, F1, TailR),
                 samplers.py (custom PyTorch LogitsProcessors for SOTA samplers),
                 headroom.py (RQ4: does the model accept the answers it never draws?),
                 audit.py (open-world audit sample),
                 llm.py (batched HF generation & strict token accounting),
                 methods.py (26 sampling configurations -> 47 result rows),
                 run.py (resumable multi-GPU shard runner), evaluate.py (tables & CSV)
notebooks/       01_sampling_baselines.ipynb  (ready-to-run on Kaggle GPU T4 x2)
tests/           test_metrics.py (CPU unit tests), smoke_test.py (end-to-end GPU test)
```

## Quick Start

### 1. Run on Kaggle (`GPU T4 x2`)
Upload [`notebooks/01_sampling_baselines.ipynb`](notebooks/01_sampling_baselines.ipynb) to Kaggle, select **GPU T4 x2** and **Internet On**, and click **Save & Run All**. Both T4 GPUs process shards in parallel and export `.jsonl` predictions, `.csv` summary tables, a booktabs `.tex` table, and tier/trade-off figures under `/kaggle/working/results/`.

### 2. Run Locally
```bash
python tests/test_metrics.py
python -m setqa.run --model qwen3-4b --split dev --budget 4000 --out results/dev_qwen3-4b.jsonl
python -m setqa.evaluate "results/dev_qwen3-4b*.jsonl" --csv results/dev_qwen3-4b_table.csv
```

*(Earlier exploratory draft archived on branch `archive/vip-draft`.)*
