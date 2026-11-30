"""Generate notebooks/01_sampling_baselines.ipynb (Kaggle, GPU T4 x2).
    python scripts/build_notebook.py
Cell sources are raw strings, so every backslash in them is written to the notebook as is.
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
    md(r"""
# 01 -- Single-answer sampling baselines (Qwen3-4B, closed book, N = 100 draws per question)

Each call asks a frozen model for **one** answer ("Give ONE correct answer ... Reply with ONLY the
entity name"); a method makes `N = 100` draws per question. Method settings and where each differs from
its source paper: `docs/BASELINES.md`. Research questions and how each result is read: `docs/PLAN.md`.

**Kaggle setup:** Session options -> Accelerator **GPU T4 x2**, Internet **On**. Then *Save Version ->
Save & Run All (Commit)*. To resume an interrupted run, attach the previous output (*Add Input -> Your
Work*) and run again: finished (question, method) pairs are skipped.

**Run time is not measured yet.** The log prints seconds per question for every method; the notebook stops
starting new question groups after `TIME_LIMIT_H` hours and can be resumed.

**Benchmarks** (`data/*.jsonl`): Wikidata (50 dev / 100 test), QAMPARI (50 / 300), QUEST (100 / 300).

**Methods** (26 methods; 47 result rows, because the 21 independent-draw methods are scored both as
`union` = every distinct answer and `vote` = answers drawn at least twice, and the other 5 give one row):
* `greedy` (one answer, N = 1) and temperature `temp_0.7`, `temp_1.0`, `temp_1.5`
* each of Top-k, Top-p, Typical, Eta, Min-p, Top-n-sigma, EDT, DoLa **at both T = 1.0 and T = 1.5**
  (`top_p_T1.0`, `top_p_T1.5`, ...), so that a truncation rule is not confounded with the temperature
  it was published at
* `wor_trie` (without replacement by prefix-trie masking), `exclusion` (name the answers to avoid),
  `verbalized` (Verbalized Sampling, 5 answers per call), `multi_output` (10 answers per call, independent
  calls), `list_exclusion` (10 new answers per round, given the list so far), `sample_verify`
  (N draws, then a Yes/No check of every distinct answer)

**Cost:** every row reports tokens evaluated (prompt + generated, summed over calls) and seconds per
question; "matched N" is not the same cost for every method, so read the cost columns next to the scores.

**RQ4 (headroom):** after sampling, the model judges, one at a time, gold answers that no draw produced and
its own wrong draws; a high acceptance of the first group means it knows what it does not say.
"""),
    code(r"""
# ---- Experiment configuration ----
SPLIT = "dev"            # "dev" for baseline analysis; "test" only once the protocol is frozen
MODEL = "qwen3-4b"       # "qwen3-4b" | "qwen3-8b" | "olmo2-7b"  (7-8B models are sharded over both GPUs, DoLa skipped)
SAMPLES = 100            # single-answer draws per question (N)
METHODS = "all"          # or a comma-separated subset, e.g. "greedy,temp_1.0,top_p_T1.0,min_p_T1.5"
GROUP_SIZE = 16          # questions batched together per worker
TIME_LIMIT_H = 11.2      # stop starting new groups before Kaggle's 12 h cap
RUN_HEADROOM = True      # RQ4 judgments (cheap)
REF = "temp_1.0/union"   # reference method for paired comparisons
REPO = "https://github.com/manhdungcr7/acl_paper.git"
BRANCH = "main"
"""),
    code(r"""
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

# Resume: copy earlier result files attached under /kaggle/input
for f in glob.glob("/kaggle/input/**/results/*.jsonl", recursive=True):
    dst = os.path.join(RES, os.path.basename(f))
    if not os.path.exists(dst) or os.path.getsize(f) > os.path.getsize(dst):
        shutil.copy(f, dst)
        print("Resumed from input:", dst)

# Download the weights once in this process so that the workers do not race on the cache
from huggingface_hub import snapshot_download
sys.path.insert(0, CODE)
from setqa.llm import MODELS
from setqa.methods import METHODS as ALL_METHODS
hf_repo = MODELS.get(MODEL, MODEL)
print("Pre-caching model snapshot:", hf_repo)
snapshot_download(repo_id=hf_repo)

import torch
ngpu = torch.cuda.device_count()
print(f"Ready: {ngpu} GPU(s) | transformers {transformers.__version__} | torch {torch.__version__}")
for i in range(ngpu):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
"""),
    code(r"""
# ---- Sampling: one worker per GPU (4B), or one worker over both GPUs (7-8B) ----
LARGE = MODEL in ("qwen3-8b", "olmo2-7b")
n_workers = 1 if LARGE else max(1, ngpu)
methods_arg = METHODS
if LARGE and METHODS == "all":
    methods_arg = ",".join(m for m in ALL_METHODS if not m.startswith("dola"))   # DoLa hooks need one device
deadline = START + TIME_LIMIT_H * 3600
procs, log_files = [], []

for s in range(n_workers):
    out_path = os.path.join(RES, f"{SPLIT}_{MODEL}.shard{s}.jsonl")
    log_path = os.path.join(RES, f"{SPLIT}_{MODEL}.shard{s}.log")
    lf = open(log_path, "a", encoding="utf-8")
    log_files.append((log_path, lf))
    cmd = [sys.executable, "-m", "setqa.run", "--model", MODEL, "--split", SPLIT, "--methods", methods_arg,
           "--samples", str(SAMPLES), "--group", str(GROUP_SIZE), "--out", out_path,
           "--shard", str(s), "--nshards", str(n_workers),
           "--device", "auto" if LARGE else "cuda:0", "--deadline", str(deadline)]
    env = dict(os.environ) if LARGE else dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
    procs.append(subprocess.Popen(cmd, cwd=CODE, env=env, stdout=lf, stderr=subprocess.STDOUT))

print(f"Launched {n_workers} worker(s): split={SPLIT}, N={SAMPLES}")
while any(p.poll() is None for p in procs):
    time.sleep(60)
    status = []
    for s, (lp, _) in enumerate(log_files):
        lines = open(lp, encoding="utf-8", errors="ignore").read().splitlines()
        status.append(f"W{s}: {lines[-1] if lines else 'loading model...'}")
    print(f"[{(time.time() - START) / 60:5.1f}m] " + "  ||  ".join(status), flush=True)

for _, lf in log_files:
    lf.close()
codes = [p.returncode for p in procs]
print("Worker exit codes:", codes)
for s, (lp, _) in enumerate(log_files):
    print(f"\n=== worker {s} log (tail) ===")
    print("\n".join(open(lp, encoding="utf-8", errors="ignore").read().splitlines()[-18:]))
assert all(c == 0 for c in codes), f"a worker failed: {codes}"
"""),
    code(r"""
# ---- RQ4: does the model accept the correct answers it never drew? ----
import json
from setqa.headroom import summarize
from setqa.run import safe_iter_jsonl
shard_glob = os.path.join(RES, f"{SPLIT}_{MODEL}.shard*.jsonl")
if RUN_HEADROOM and time.time() < deadline:
    hprocs = []
    for s in range(n_workers):
        cmd = [sys.executable, "-m", "setqa.headroom", "--model", MODEL, "--split", SPLIT,
               "--results", shard_glob, "--source", "temp_1.0/union", "--cap", "30",
               "--out", os.path.join(RES, f"{SPLIT}_{MODEL}_headroom.shard{s}.jsonl"),
               "--shard", str(s), "--nshards", str(n_workers), "--device", "auto" if LARGE else "cuda:0"]
        env = dict(os.environ) if LARGE else dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
        hprocs.append(subprocess.Popen(cmd, cwd=CODE, env=env))
    assert all(p.wait() == 0 for p in hprocs), "headroom worker failed"
    rec = [r for f in glob.glob(os.path.join(RES, f"{SPLIT}_{MODEL}_headroom.shard*.jsonl")) for r in safe_iter_jsonl(f)]
    hs = summarize(rec)
    json.dump(hs, open(os.path.join(RES, f"{SPLIT}_{MODEL}_headroom_summary.json"), "w"), indent=1)
    print(json.dumps(hs, indent=1))
"""),
    code(r"""
# ---- Scores with 95% bootstrap intervals, cost, paired differences; CSV and LaTeX ----
import pandas as pd
from setqa.evaluate import (COLS, METHOD_ORDER, _method_sort_key, collect, evaluate, paired_delta)

t = evaluate([shard_glob])
rows = []
for (m, d), r in t.items():
    rows.append({"dataset": d, "method": m,
                 "P": r["precision"], "R": r["recall"], "F1": r["f1"], "TailR": r["tail_recall"],
                 "P_lo": r["ci"]["precision"][0], "P_hi": r["ci"]["precision"][1],
                 "R_lo": r["ci"]["recall"][0], "R_hi": r["ci"]["recall"][1],
                 "TailR_lo": r["ci"]["tail_recall"][0], "TailR_hi": r["ci"]["tail_recall"][1],
                 "#uniq": r["n_pred"], "Top1%": r["top1_share"], "SampleAcc": r["sample_acc"],
                 "tokens": r["tokens"], "sec/q": r["seconds"], "n": r["n_questions"],
                 **{f"R_tier{k}": r["recall_by_tier"][k] for k in range(1, 6)}})
df = pd.DataFrame(rows)
df["_o"] = df["method"].map(lambda m: _method_sort_key(m)[0])
df = df.sort_values(["dataset", "_o", "method"]).drop(columns="_o")
df.round(2).to_csv(os.path.join(RES, f"{SPLIT}_{MODEL}_table.csv"), index=False)

pd.set_option("display.max_rows", 200); pd.set_option("display.width", 260)
show = ["method", "P", "R", "F1", "TailR", "#uniq", "Top1%", "SampleAcc", "tokens", "sec/q", "n"]
for d in ("wikidata", "qampari", "quest", "macro_avg", "all"):
    sub = df[df.dataset == d]
    if not sub.empty:
        print(f"\n==================== {d.upper()} ====================")
        print(sub[show].round(1).to_string(index=False))

# paired differences to the reference, all questions pooled
scores, _ = collect([shard_glob])
prow = []
if (REF, "all") in scores:
    for m in sorted({m for m, _ in scores}, key=_method_sort_key):
        if m == REF:
            continue
        row = {"method": m}
        for c, nm in zip(COLS, ("dP", "dR", "dF1", "dTailR")):
            dl, lo, hi, _n = paired_delta(scores, REF, m, "all", c)
            row[nm] = f"{dl:+.1f} [{lo:+.1f},{hi:+.1f}]"
        prow.append(row)
    pdf = pd.DataFrame(prow)
    pdf.to_csv(os.path.join(RES, f"{SPLIT}_{MODEL}_paired_vs_ref.csv"), index=False)
    print(f"\n==== difference to {REF} (all questions, paired, 95% bootstrap interval) ====")
    print(pdf.to_string(index=False))

# LaTeX booktabs table (Wikidata, QAMPARI, QUEST, macro average)
present = sorted({m for m, _ in t}, key=_method_sort_key)
tex = ["% auto-generated", r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.8pt}",
       r"\begin{tabular}{l cccc cccc cccc cccc}", r"\toprule",
       r" & \multicolumn{4}{c}{\textbf{Wikidata}} & \multicolumn{4}{c}{\textbf{QAMPARI}}"
       r" & \multicolumn{4}{c}{\textbf{QUEST}} & \multicolumn{4}{c}{\textbf{Macro Avg}} \\",
       r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}",
       r"\textbf{Method} & P & R & F1 & TailR & P & R & F1 & TailR & P & R & F1 & TailR & P & R & F1 & TailR \\",
       r"\midrule"]
for m in present:
    cells = [m.replace("_", r"\_")]
    for d in ("wikidata", "qampari", "quest", "macro_avg"):
        r = t.get((m, d))
        cells += ([f"{r['precision']:.1f}", f"{r['recall']:.1f}", f"{r['f1']:.1f}", f"{r['tail_recall']:.1f}"]
                  if r else ["--"] * 4)
    tex.append(" & ".join(cells) + r" \\")
tex += [r"\bottomrule", rf"\caption{{{MODEL}, {SPLIT}, $N={SAMPLES}$ draws per question.}}", r"\end{table*}"]
open(os.path.join(RES, f"{SPLIT}_{MODEL}_latex.tex"), "w", encoding="utf-8").write("\n".join(tex))
print("saved table, paired differences and LaTeX to", RES)
"""),
    code(r"""
# ---- Figures: recall by popularity tier, precision vs tail recall, valid vs invalid over n ----
import matplotlib.pyplot as plt
import numpy as np
from setqa.data import Matcher, dedup, load

highlight = ["greedy", "temp_1.0/union", "temp_1.0/vote", "temp_1.5/union", "top_p_T1.0/union",
             "top_p_T1.5/union", "min_p_T1.5/union", "top_nsigma_T1.5/union", "edt_T1.0/union",
             "dola_T1.0/union", "wor_trie", "exclusion", "multi_output/union", "list_exclusion", "sample_verify"]

fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
for ax, d, title in zip(axes, ("wikidata", "qampari", "quest", "macro_avg"),
                        ("Wikidata", "QAMPARI", "QUEST", "Macro average")):
    sub = df[(df.dataset == d) & (df.method.isin(highlight))].set_index("method")
    for m in [x for x in highlight if x in sub.index]:
        ax.plot(range(1, 6), [sub.loc[m, f"R_tier{k}"] for k in range(1, 6)], marker="o", markersize=4,
                linestyle="--" if m.endswith("/vote") or m in ("greedy", "sample_verify") else "-", label=m)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(["T1\n(head)", "T2", "T3", "T4", "T5\n(tail)"], fontsize=8)
    ax.set_xlabel("popularity tier"); ax.grid(alpha=0.25)
axes[0].set_ylabel("Recall (%)"); axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_tiers.png"), dpi=200, bbox_inches="tight")
plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_tiers.pdf"), bbox_inches="tight"); plt.show()

mac = df[df.dataset == "macro_avg"]
if not mac.empty:
    fig2, ax2 = plt.subplots(figsize=(8.2, 5.6))
    for _, row in mac.iterrows():
        m = row["method"]; base = m.split("/")[0]
        hot = ("1.5" in base)
        col = "#d62728" if m.endswith("/vote") else ("#2ca02c" if base in ("wor_trie", "exclusion", "list_exclusion",
              "verbalized", "multi_output", "sample_verify", "greedy") else "#1f77b4")
        ax2.scatter(row["TailR"], row["P"], s=55, color=col, marker="s" if hot else "o", alpha=0.85)
        ax2.annotate(m, (row["TailR"], row["P"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax2.set_xlabel("Tail Recall (%)"); ax2.set_ylabel("Precision (%)")
    ax2.set_title(f"Precision vs tail recall ({MODEL}, {SPLIT}, N={SAMPLES}; squares: T = 1.5)")
    ax2.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_tradeoff.png"), dpi=200, bbox_inches="tight")
    plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_tradeoff.pdf"), bbox_inches="tight"); plt.show()

# distinct valid / invalid answers as the number of draws n grows
items_by_id = {it["qid"]: it for it in load(split=SPLIT)}
matchers = {q: Matcher(it["answers"]) for q, it in items_by_id.items()}
curve_methods = ["temp_1.0/union", "temp_1.5/union", "top_p_T1.0/union", "min_p_T1.5/union",
                 "top_nsigma_T1.5/union", "edt_T1.0/union", "dola_T1.0/union", "wor_trie"]
steps = [k for k in (1, 2, 5, 10, 20, 30, 50, 75, 100) if k <= SAMPLES]
raw = {}
for f in sorted(glob.glob(shard_glob)):
    for r in safe_iter_jsonl(f):
        if r["method"] in curve_methods and r["qid"] in items_by_id:
            raw[(r["qid"], r["method"])] = r["answers"]
if raw:
    fig3, (ax_v, ax_i) = plt.subplots(1, 2, figsize=(13, 4.6))
    for m in curve_methods:
        qs = [q for q in items_by_id if (q, m) in raw]
        if not qs:
            continue
        vc, ic = [], []
        for k in steps:
            v_, i_ = [], []
            for q in qs:
                u = dedup(raw[(q, m)][:k], matchers[q])
                h = sum(1 for _, g in u if g is not None)
                v_.append(h); i_.append(len(u) - h)
            vc.append(np.mean(v_)); ic.append(np.mean(i_))
        ax_v.plot(steps, vc, marker="o", markersize=4, label=m); ax_i.plot(steps, ic, marker="s", markersize=4, label=m)
    ax_v.set_title("Distinct VALID answers vs n", fontweight="bold"); ax_i.set_title("Distinct INVALID answers vs n", fontweight="bold")
    for ax in (ax_v, ax_i):
        ax.set_xlabel("draws n"); ax.grid(alpha=0.25)
    ax_v.set_ylabel("mean per question"); ax_i.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_scaling_n.png"), dpi=200, bbox_inches="tight")
    plt.savefig(os.path.join(RES, f"{SPLIT}_{MODEL}_scaling_n.pdf"), bbox_inches="tight"); plt.show()
"""),
    code(r"""
# ---- Open-world audit sample: answers marked wrong that people should check ----
# the reference, the method with the highest recall and the method with the highest F1 (all questions)
al = df[(df.dataset == "all") & (df.method != "greedy")]
audit = [REF] + [m for m in (al.sort_values("R").iloc[-1]["method"], al.sort_values("F1").iloc[-1]["method"]) if m != REF]
audit = list(dict.fromkeys(audit))
print("auditing:", audit)
subprocess.run([sys.executable, "-m", "setqa.audit", "--results", shard_glob, "--methods", ",".join(audit),
                "--n", "100", "--out", os.path.join(RES, "audit")], cwd=CODE, check=True)
"""),
]


def main():
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    nb_dir = os.path.join(ROOT, "notebooks")
    os.makedirs(nb_dir, exist_ok=True)
    path = os.path.join(nb_dir, "01_sampling_baselines.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
