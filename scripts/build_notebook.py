"""Generate notebooks/01_sampling_baselines.ipynb (Kaggle, GPU T4 x2).
    python scripts/build_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


CELLS = [
    md("""
# 01 — Sampling Baselines & Current SOTA (Qwen3-4B, Closed-Book, B = 4,000 Tokens)

**Kaggle Setup:**
1. Right sidebar -> **Session options**:
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: `On`
2. Click **Save Version -> Save & Run All (Commit)** (runs in the background up to 12h even if you close the browser).
3. **To resume** if a long run ever hits the time limit: attach the previous run's output via *Add Input -> Your Work*, then click *Save & Run All* again — completed `(question, method)` pairs are skipped automatically.

**Benchmarks (`data/*.jsonl`):**
- `QUEST` (100 dev / 300 test, `>= 10` gold answers)
- `QAMPARI` (50 dev / 300 test, `10 - 150` gold answers)
- `Wikidata` (50 dev / 100 test, `40 - 250` gold answers)

**Evaluated Methods (15 methods -> 26 variants with `union` & `vote`):**
- *Deterministic*: `greedy`
- *Static Samplers*: `temp_1.0`, `temp_1.5`, `top_k` (`k=50`), `top_p` (`p=0.9`)
- *Information-Theoretic*: `typical` (TACL 2023), `eta` (EMNLP Findings 2022)
- *Adaptive & Logit-Space SOTA*: `min_p` (ICLR 2025 Oral), `top_nsigma` (ACL 2025), `edt` (EDT 2024)
- *Set-Level / Factuality / Conditional*: `wor_trie` (sequential sampling without replacement by prefix-trie masking; a practical approximation, **not** Stochastic Beam Search), `dola` (static mid-layer variant of DoLa, ICLR 2024), `exclusion` (iterative exclusion prompting), `verbalized` (Verbalized-Sampling prompt; the stated probabilities are discarded), `sample_verify` (sample, then Yes/No check as in CoVe, ACL Findings 2024)

Exact hyper-parameters and how each method differs from its source paper: `docs/BASELINES.md`.
"""),
    code("""
# ---- Experiment Configuration ----
SPLIT = "dev"            # Run "dev" (200 questions) first for baseline analysis; set "test" (700 questions) when ready
MODEL = "qwen3-4b"       # "qwen3-4b" | "qwen3-8b" | "olmo2-7b"
BUDGET = 4000            # Total token budget (prompt + generated) per question
METHODS = "all"          # Or comma-separated subset, e.g. "greedy,temp_1.0,top_p,min_p,top_nsigma,edt"
GROUP_SIZE = 16          # Questions batched together per GPU worker
TIME_LIMIT_H = 11.2      # Cleanly stop starting new groups before Kaggle's 12h cap
REPO = "https://github.com/manhdungcr7/acl_paper.git"
BRANCH = "main"
"""),
    code("""
import glob, os, shutil, subprocess, sys, time
START = time.time()
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.abspath("./local_work")
CODE = "/tmp/acl_paper"
RES = os.path.join(WORK, "results")
os.makedirs(RES, exist_ok=True)

if os.path.exists(CODE):
    shutil.rmtree(CODE)
subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CODE], check=True)

import transformers
ver = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
if ver < (4, 51):
    print(f"Upgrading transformers ({transformers.__version__} -> >=4.51.0) for Qwen3 support...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate"], check=True)

# Resume support: copy any previous shard files attached under /kaggle/input
for f in glob.glob("/kaggle/input/**/results/*.jsonl", recursive=True):
    dst = os.path.join(RES, os.path.basename(f))
    if not os.path.exists(dst) or os.path.getsize(f) > os.path.getsize(dst):
        shutil.copy(f, dst)
        print("Resumed shard from input:", dst)

# Pre-download model weights once in the parent process so the 2 GPU workers don't race on HF cache
from huggingface_hub import snapshot_download
sys.path.insert(0, CODE)
from setqa.llm import MODELS
hf_repo = MODELS.get(MODEL, MODEL)
print("Pre-caching model snapshot:", hf_repo)
snapshot_download(repo_id=hf_repo)

import torch
ngpu = torch.cuda.device_count()
print(f"Ready: {ngpu} GPU(s) detected | transformers {transformers.__version__} | torch {torch.__version__}")
for i in range(ngpu):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
"""),
    code("""
# ---- Launch 1 worker per GPU in parallel (each processes 1/ngpu of the split) ----
n_workers = max(1, torch.cuda.device_count())
deadline = START + TIME_LIMIT_H * 3600
procs, log_files = [], []

for s in range(n_workers):
    out_path = os.path.join(RES, f"{SPLIT}_{MODEL}.shard{s}.jsonl")
    log_path = os.path.join(RES, f"{SPLIT}_{MODEL}.shard{s}.log")
    lf = open(log_path, "a", encoding="utf-8")
    log_files.append((log_path, lf))
    cmd = [
        sys.executable, "-m", "setqa.run",
        "--model", MODEL,
        "--split", SPLIT,
        "--methods", METHODS,
        "--budget", str(BUDGET),
        "--group", str(GROUP_SIZE),
        "--out", out_path,
        "--shard", str(s),
        "--nshards", str(n_workers),
        "--device", "cuda:0",
        "--deadline", str(deadline),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
    procs.append(subprocess.Popen(cmd, cwd=CODE, env=env, stdout=lf, stderr=subprocess.STDOUT))

print(f"Launched {n_workers} parallel GPU worker(s) on split='{SPLIT}', budget={BUDGET}...")
while any(p.poll() is None for p in procs):
    time.sleep(60)
    elapsed_m = (time.time() - START) / 60
    status = []
    for s, (lp, _) in enumerate(log_files):
        lines = open(lp, encoding="utf-8", errors="ignore").read().splitlines()
        last = lines[-1] if lines else "loading model..."
        status.append(f"GPU{s}: {last}")
    print(f"[{elapsed_m:5.1f}m] " + "  ||  ".join(status), flush=True)

for _, lf in log_files:
    lf.close()

codes = [p.returncode for p in procs]
print("Worker exit codes:", codes)
for s, (lp, _) in enumerate(log_files):
    print(f"\\n=== GPU {s} Log Tail ===")
    print("\\n".join(open(lp, encoding="utf-8", errors="ignore").read().splitlines()[-15:]))
assert all(c == 0 for c in codes), f"One or more workers failed: {codes}"
"""),
    code("""
# ---- Evaluate Precision, Recall, F1, Tail Recall & Export CSV + LaTeX Table ----
import pandas as pd
from setqa.evaluate import METHOD_ORDER, _method_sort_key, evaluate

shard_glob = os.path.join(RES, f"{SPLIT}_{MODEL}.shard*.jsonl")
t = evaluate([shard_glob])

rows = []
for (m, d), r in t.items():
    rows.append({
        "dataset": d, "method": m,
        "P": r["precision"], "R": r["recall"], "F1": r["f1"], "TailR": r["tail_recall"],
        "#pred": r["n_pred"], "tokens": r["tokens"], "n": r["n_questions"],
        **{f"R_tier{k}": r["recall_by_tier"][k] for k in range(1, 6)},
    })

df = pd.DataFrame(rows)
df["_ord"] = df["method"].map(lambda m: _method_sort_key(m)[0])
df = df.sort_values(["dataset", "_ord", "method"]).drop(columns="_ord")
csv_path = os.path.join(RES, f"{SPLIT}_{MODEL}_table.csv")
df.round(2).to_csv(csv_path, index=False)
print("Saved full CSV table ->", csv_path)

pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 220)
for d in ("quest", "qampari", "wikidata", "macro_avg"):
    sub = df[df.dataset == d]
    if not sub.empty:
        print(f"\\n==================== {d.upper()} ====================")
        print(sub.drop(columns="dataset").round(1).to_string(index=False))

# Generate ready-to-paste LaTeX booktabs table across QUEST, QAMPARI, Wikidata, and Macro Avg
methods_present = sorted({m for m, _ in t}, key=_method_sort_key)
tex_lines = [
    "% Auto-generated baseline table",
    "\\\\begin{table*}[t]",
    "\\\\centering\\\\small",
    "\\\\setlength{\\\\tabcolsep}{4.2pt}",
    "\\\\begin{tabular}{l cccc cccc cccc cccc}",
    "\\\\toprule",
    " & \\\\multicolumn{4}{c}{\\\\textbf{QUEST}} & \\\\multicolumn{4}{c}{\\\\textbf{QAMPARI}}"
    " & \\\\multicolumn{4}{c}{\\\\textbf{Wikidata}} & \\\\multicolumn{4}{c}{\\\\textbf{Macro Avg}} \\\\\\\\",
    "\\\\cmidrule(lr){2-5}\\\\cmidrule(lr){6-9}\\\\cmidrule(lr){10-13}\\\\cmidrule(lr){14-17}",
    "\\\\textbf{Method} & P & R & F1 & TailR & P & R & F1 & TailR & P & R & F1 & TailR & P & R & F1 & TailR \\\\\\\\",
    "\\\\midrule",
]
for m in methods_present:
    cells = [m.replace("_", "\\\\_")]
    for d in ("quest", "qampari", "wikidata", "macro_avg"):
        r = t.get((m, d))
        if r:
            cells += [f"{r['precision']:.1f}", f"{r['recall']:.1f}", f"{r['f1']:.1f}", f"{r['tail_recall']:.1f}"]
        else:
            cells += ["--"] * 4
    tex_lines.append(" & ".join(cells) + " \\\\\\\\")
tex_lines += [
    "\\\\bottomrule",
    f"\\\\caption{{Closed-book results on \\\\texttt{{{SPLIT}}} with \\\\texttt{{{MODEL}}} ($B={BUDGET}$ tokens/question).}}",
    "\\\\end{table*}",
]
tex_str = "\\n".join(tex_lines)
tex_path = os.path.join(RES, f"{SPLIT}_{MODEL}_latex.tex")
open(tex_path, "w", encoding="utf-8").write(tex_str)
print("\\nSaved LaTeX table ->", tex_path)
"""),
    code("""
# ---- Diagnostic Plots: (1) Recall across 5 Popularity Tiers & (2) Precision vs Tail Recall Frontier ----
import matplotlib.pyplot as plt

highlight = [
    "greedy", "temp_1.0/union", "temp_1.0/vote", "top_p/union",
    "min_p/union", "top_nsigma/union", "edt/union",
    "wor_trie", "dola/union", "exclusion", "sample_verify",
]

fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=False)
for ax, d, title in zip(
    axes,
    ("quest", "qampari", "wikidata", "macro_avg"),
    ("QUEST", "QAMPARI", "Wikidata", "Macro Average"),
):
    sub = df[(df.dataset == d) & (df.method.isin(highlight))].set_index("method")
    if sub.empty:
        continue
    for m in [x for x in highlight if x in sub.index]:
        vals = [sub.loc[m, f"R_tier{k}"] for k in range(1, 6)]
        ls = "--" if m.endswith("/vote") or m in ("greedy", "sample_verify") else "-"
        ax.plot(range(1, 6), vals, marker="o", markersize=4, linestyle=ls, label=m)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(["T1\\n(Head)", "T2", "T3", "T4", "T5\\n(Tail)"], fontsize=8)
    ax.set_xlabel("Popularity Tier")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Recall (%)")
axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
tier_fig = os.path.join(RES, f"{SPLIT}_{MODEL}_tiers.png")
plt.savefig(tier_fig, dpi=200, bbox_inches="tight")
plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_tiers.pdf"), bbox_inches="tight")
plt.show()
print("Saved tier figure ->", tier_fig)

# Plot 2: Precision vs. Tail Recall Pareto Scatter (Macro Average)
mac = df[df.dataset == "macro_avg"]
if not mac.empty:
    fig2, ax2 = plt.subplots(figsize=(7.5, 5.2))
    for _, row in mac.iterrows():
        m = row["method"]
        color = "#d62728" if m.endswith("/vote") or m == "sample_verify" else (
            "#2ca02c" if m in ("wor_trie", "exclusion", "greedy") else "#1f77b4"
        )
        ax2.scatter(row["TailR"], row["P"], s=55, color=color, alpha=0.85)
        ax2.annotate(m, (row["TailR"], row["P"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
    ax2.set_xlabel("Tail Recall (%)  [Bottom 20% Least Popular Entities]", fontsize=10)
    ax2.set_ylabel("Factual Precision (%)", fontsize=10)
    ax2.set_title(f"Precision vs. Long-Tail Recall Trade-off ({MODEL}, {SPLIT}, B={BUDGET})", fontsize=11)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    pareto_fig = os.path.join(RES, f"{SPLIT}_{MODEL}_tradeoff.png")
    plt.savefig(pareto_fig, dpi=200, bbox_inches="tight")
    plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_tradeoff.pdf"), bbox_inches="tight")
    plt.show()
    print("Saved tradeoff figure ->", pareto_fig)
"""),
]


def main():
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_dir = os.path.join(ROOT, "notebooks")
    os.makedirs(nb_dir, exist_ok=True)
    old_p = os.path.join(nb_dir, "01_baselines.ipynb")
    if os.path.exists(old_p):
        os.remove(old_p)
    p = os.path.join(nb_dir, "01_sampling_baselines.ipynb")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", p)


if __name__ == "__main__":
    main()
