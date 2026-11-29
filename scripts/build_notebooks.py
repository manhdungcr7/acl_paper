"""Generate the Kaggle notebooks in notebooks/ (python scripts/build_notebooks.py)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks")

SETUP = r'''import os, sys, glob, shutil, subprocess, time, json
START = time.time()
REPO_URL = "https://github.com/manhdungcr7/acl_paper.git"
REPO = "/tmp/acl_paper"                      # code lives outside /kaggle/working
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", REPO_URL, REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{REPO}/requirements.txt"], check=True)
os.chdir(REPO); sys.path.insert(0, REPO)
os.environ["HF_HOME"] = "/tmp/hf"             # model weights: large scratch disk, not saved
os.environ["TOKENIZERS_PARALLELISM"] = "false"
RESULTS = "/kaggle/working/results"; os.makedirs(RESULTS, exist_ok=True)
# Resume: copy result files from any attached Kaggle dataset (outputs of earlier sessions).
for f in glob.glob("/kaggle/input/**/*.jsonl", recursive=True) + glob.glob("/kaggle/input/**/hparams_*.json", recursive=True):
    b = os.path.basename(f)
    if b.startswith(("e1_", "e2_", "e3_", "hparams_")):
        dst = os.path.join(RESULTS, b)
        if not os.path.exists(dst) or os.path.getsize(f) > os.path.getsize(dst):
            shutil.copy(f, dst); print("resumed from", f)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
import transformers, torch; print("transformers", transformers.__version__, "torch", torch.__version__)
'''

HELPERS = r'''from vip.common import MODELS, load_model
from vip.runners import load_items, free

def drop_weights(key):
    """Delete a model's downloaded weights to keep the scratch disk small."""
    d = os.path.join(os.environ["HF_HOME"], "hub", "models--" + MODELS.get(key, key).replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)

# stop starting new questions after this many hours (Kaggle sessions end at 12 h)
TIME_LIMIT_H = 11.0
DEADLINE = START + TIME_LIMIT_H * 3600
'''

SMOKE = r'''# Optional (about 2 minutes): end-to-end test on Qwen3-0.6B. Fails fast if the
# installed library versions behave differently from the tested ones.
RUN_SMOKE_TEST = True
if RUN_SMOKE_TEST:
    r = subprocess.run([sys.executable, "tests/smoke_test.py"], capture_output=True, text=True)
    print(r.stdout[-3000:]); print(r.stderr[-2000:])
    assert "SMOKE TEST PASSED" in r.stdout, "smoke test failed - see output above"
    drop_weights("qwen3-0.6b")
'''

SAVE_NOTE = """**Saving.** Results are written incrementally to `/kaggle/working/results/`.
After the session, use *Save Version* (or download the `results` folder). To continue an
unfinished job in a new session, attach that output as an input dataset: the setup cell
copies the files back and every runner skips questions that are already done."""


def nb(cells, path):
    n = nbf.v4.new_notebook()
    n["cells"] = cells
    n["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}}
    nbf.write(n, os.path.join(OUT, path))
    print("wrote", path)


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def build():
    os.makedirs(OUT, exist_ok=True)

    # -------------------------------------------------------------- E2 (+ chat scoring for E1/E3)
    nb([md("""# 01 - E2 (and E1 judgments): score known answers

**Kaggle settings:** GPU T4 x2, Internet ON.

For every question, every sampled correct answer and every popularity-matched wrong answer is
scored by each model, **without generating anything**:
* `gen` = log p(answer | question) in the list template,
* `ref_bar / ref_super / ref_empty / ref_inv` = log p(answer | reference question),
* `val` = validator score p(Yes) / (p(Yes) + p(No)).

`plain` jobs use one few-shot plain-text template for every checkpoint (Base -> SFT -> DPO -> RL),
so stages are not confounded with chat formatting (Section 5 of the paper). `chat` jobs score the
models used for enumeration with their own chat template; they provide E1's judgments and the
E3 hyper-parameters (lambda*, beta, length normalisation).

Expected time on T4 x2: about 20-40 minutes per job. Split `JOBS` over sessions if needed.

""" + SAVE_NOTE),
        code(SETUP), code(HELPERS), code(SMOKE),
        code(r'''JOBS = [
    ("olmo2-base", "plain"), ("olmo2-sft", "plain"), ("olmo2-dpo", "plain"), ("olmo2-instruct", "plain"),
    ("qwen3-8b-base", "plain"), ("qwen3-8b", "plain"),
    ("qwen3-8b", "chat"), ("olmo2-instruct", "chat"),
    # ("qwen3-32b", "chat"),   # later, on an A100, for the larger-model run
]
ITEMS = load_items(("wikidata", "quest"))        # 60 Wikidata + 100 QUEST dev + 400 QUEST test
print(len(ITEMS), "questions")
BATCH = 32'''),
        code(r'''from vip.runners import run_scoring
for key, mode in JOBS:
    out = f"{RESULTS}/e2_{key}_{mode}.jsonl"
    if os.path.exists(out) and sum(1 for _ in open(out)) >= len(ITEMS):
        print("done already:", out); continue
    if time.time() > DEADLINE: break
    t = time.time()
    model, tok = load_model(key)
    finished = run_scoring(model, tok, key, ITEMS, out, mode, batch_size=BATCH, deadline=DEADLINE)
    free(model); drop_weights(key)
    print(f"== {key}/{mode}: {'complete' if finished else 'partial'} in {(time.time()-t)/60:.1f} min")'''),
        code(r'''# Hyper-parameters for E3, estimated on QUEST development questions (Section 4 of the paper).
from vip.analysis import load_items as all_items, select_hparams
items = all_items()
for key in ("qwen3-8b", "olmo2-instruct", "qwen3-32b"):
    p = f"{RESULTS}/e2_{key}_chat.jsonl"
    if os.path.exists(p):
        hp = select_hparams(p, items)
        json.dump(hp, open(f"{RESULTS}/hparams_{key}.json", "w"), indent=1)
        print(key, hp)'''),
        ], "01_E2_scoring.ipynb")

    # -------------------------------------------------------------- E1
    nb([md("""# 02 - E1: sampled lists

**Kaggle settings:** GPU T4 x2, Internet ON.

Qwen3-8B (thinking off) samples 16 lists per test question at temperature 1. Together with
the validator judgments from notebook 01 (`e2_qwen3-8b_chat.jsonl`), this gives Table 1: the
share of correct answers that are accepted when asked about individually, generated in 16
lists, and kept after filtering.

Expected time on T4 x2: about 2-3 hours for 60 Wikidata + 200 QUEST test questions.

""" + SAVE_NOTE),
        code(SETUP), code(HELPERS), code(SMOKE),
        code(r'''MODEL = "qwen3-8b"
ITEMS = load_items(("wikidata",)) + load_items(("quest",), splits=("test",), limit=200, seed=1)
print(len(ITEMS), "questions")'''),
        code(r'''from vip.runners import run_sampled_lists
model, tok = load_model(MODEL)
run_sampled_lists(model, tok, MODEL, ITEMS, f"{RESULTS}/e1_lists_{MODEL}.jsonl",
                  k=16, temperature=1.0, per_call=8, max_new=256, deadline=DEADLINE)'''),
        ], "02_E1_sampled_lists.ipynb")

    # -------------------------------------------------------------- E3
    nb([md("""# 03 - E3: VIP, ablations and compute-matched baselines

**Kaggle settings:** GPU T4 x2, Internet ON.
**Input:** attach the output of notebook 01 (for `hparams_<model>.json`) and, when resuming,
earlier outputs of this notebook.

Order inside one model: (1) VIP, which fixes the per-question compute budget; (2) the
ablations (main model only); (3) every baseline, each given VIP's token-evaluation budget on the
same question and filtered by the same validator.

Run once per model: `qwen3-8b` (main, with ablations and thinking), then `olmo2-instruct`.
The larger model (`qwen3-32b`) is run later on an A100 with the same notebooks. Expect several
hours per model; the notebook stops starting new questions after `TIME_LIMIT_H` and resumes in
the next session. Which research question each output answers: `docs/RESEARCH_QUESTIONS.md`.

""" + SAVE_NOTE),
        code(SETUP), code(HELPERS), code(SMOKE),
        code(r'''MODEL = "qwen3-8b"                 # "qwen3-8b" | "olmo2-instruct" | later on A100: "qwen3-32b"
MAIN_ITEMS = load_items(("wikidata",)) + load_items(("quest",), splits=("test",), limit=150, seed=2)
ABLATION_ITEMS = load_items(("wikidata",)) + load_items(("quest",), splits=("test",), limit=50, seed=2)
RUN_ABLATIONS = MODEL == "qwen3-8b"
BASELINES = ["sample_t1", "sample_t15", "verbalized", "exclusion"] + (["thinking"] if MODEL.startswith("qwen3") else [])

hp_path = f"{RESULTS}/hparams_{MODEL}.json"
HP = {"width": 16, "m": 4, "tau_loop": 0.5, "patience": 2, "rounds": 30, "max_len": 12}
if os.path.exists(hp_path):
    sel = json.load(open(hp_path))
    HP.update(lam=sel["lam"], beta=sel["beta"], length_norm=sel["length_norm"])
else:
    print("WARNING: hparams file not found - using lambda=1, beta=1e-4 (run notebook 01 first)")
    HP.update(lam=1.0, beta=1e-4, length_norm=False)
print(HP); print(len(MAIN_ITEMS), "main questions,", len(ABLATION_ITEMS), "ablation questions")'''),
        code(r'''from vip.runners import run_vip_variant, run_baselines, VARIANTS
model, tok = load_model(MODEL)
vip_path = f"{RESULTS}/e3_vip_{MODEL}.jsonl"
run_vip_variant(model, tok, MODEL, MAIN_ITEMS, vip_path, "vip", HP, deadline=DEADLINE)'''),
        code(r'''if RUN_ABLATIONS:
    for v in [k for k in VARIANTS if k != "vip"]:
        if time.time() > DEADLINE: break
        run_vip_variant(model, tok, MODEL, ABLATION_ITEMS, f"{RESULTS}/e3_{v}_{MODEL}.jsonl", v, HP, deadline=DEADLINE)'''),
        code(r'''# Baselines need VIP's per-question budget, so they only run on questions VIP has finished.
from vip.common import done_keys
vip_done = done_keys(vip_path)
items_b = [it for it in MAIN_ITEMS if it["qid"] in vip_done]
run_baselines(model, tok, MODEL, items_b, f"{RESULTS}/e3_baselines_{MODEL}.jsonl", BASELINES,
              budget_path=vip_path, deadline=DEADLINE)'''),
        ], "03_E3_enumeration.ipynb")

    # -------------------------------------------------------------- analysis
    nb([md("""# 04 - Analysis: numbers, tables and figures for the paper

**Kaggle settings:** CPU is enough; Internet ON (to fetch the code).
**Input:** attach the outputs of notebooks 01-03.

Writes `/kaggle/working/results/paper/`:
* `numbers.json` - every number quoted in the paper,
* `table_e1.tex`, `table_e3.tex`, `table_ablation.tex` - LaTeX rows to paste into `paper/main.tex`,
* `fig_e2.pdf`, `fig_e3_compute.pdf`,
* `openworld_audit.csv` - blind sample for the two annotators (method column hidden in
  `openworld_audit_blind.csv`)."""),
        code(SETUP),
        code(r'''import numpy as np, glob, csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from vip.analysis import load_items, e1_table, e2_summary, e3_table, cost_table, audit_sample
items = load_items()
PAPER = f"{RESULTS}/paper"; os.makedirs(PAPER, exist_ok=True)
numbers = {}'''),
        code(r'''# ---- E1 (Table 1)
p_s, p_l = f"{RESULTS}/e2_qwen3-8b_chat.jsonl", f"{RESULTS}/e1_lists_qwen3-8b.jsonl"
if os.path.exists(p_s) and os.path.exists(p_l):
    e1 = e1_table(p_s, p_l, items); numbers["E1"] = e1
    with open(f"{PAPER}/table_e1.tex", "w") as f:
        for g in ("Top", "Middle", "Tail"):
            d = e1.get(g, {})
            f.write(f"{g} & {d.get('accepted', float('nan')):.2f} & {d.get('generated', float('nan')):.2f} & "
                    f"{d.get('gen_filt', float('nan')):.2f} & {d.get('wrong_accepted', float('nan')):.2f} \\\\\n")
    print(json.dumps(e1, indent=1))'''),
        code(r'''# ---- E2 (Figure 2): inversion along the training-stage chain and per reference
CHAIN = ["olmo2-base", "olmo2-sft", "olmo2-dpo", "olmo2-instruct", "qwen3-8b-base", "qwen3-8b"]
e2 = {}
for k in CHAIN:
    p = f"{RESULTS}/e2_{k}_plain.jsonl"
    if os.path.exists(p):
        e2[k] = e2_summary(p, items); print(k, {a: b for a, b in e2[k].items() if not isinstance(b, dict)})
numbers["E2"] = e2
if e2:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ks = [k for k in CHAIN if k in e2]
    xs = np.arange(len(ks))
    for key, lab in [("inv_plain", "generator"), ("inv_type-level", "corrected (type-level)"), ("inv_validator", "validator")]:
        m = [e2[k][key][0] for k in ks]; lo = [e2[k][key][0]-e2[k][key][1] for k in ks]; hi = [e2[k][key][2]-e2[k][key][0] for k in ks]
        ax[0].errorbar(xs, m, yerr=[lo, hi], marker="o", label=lab, capsize=2)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(ks, rotation=30, ha="right", fontsize=7); ax[0].set_ylabel("inversion rate"); ax[0].legend(fontsize=7)
    refs = ["type-level", "supertype", "empty", "inverted"]
    k0 = "olmo2-instruct" if "olmo2-instruct" in e2 else ks[-1]
    ax[1].bar(refs, [e2[k0][f"inv_{r}"][0] for r in refs]); ax[1].set_title(f"{k0}: inversion at lambda*", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{PAPER}/fig_e2.pdf"); plt.show()'''),
        code(r'''# ---- E3 (Table 2, ablations, compute curve)
paths = sorted(glob.glob(f"{RESULTS}/e3_*.jsonl"))
if paths:
    e3 = e3_table(paths, items); cost = cost_table(paths)
    numbers["E3"] = {f"{m}|{meth}|{ds}": {k: v for k, v in r.items() if k != "curve"} for (m, meth, ds), r in e3.items()}
    numbers["cost"] = {f"{m}|{meth}": v for (m, meth), v in cost.items()}
    order = ["sample_t1", "sample_t15", "verbalized", "exclusion", "thinking", "vip_lam0", "vip"]
    with open(f"{PAPER}/table_e3.tex", "w") as f:
        for m in sorted({k[0] for k in e3}):
            for meth in order:
                cells = []
                for ds in ("wikidata", "quest"):
                    r = e3.get((m, meth, ds))
                    cells += [f"{r['auprc']:.3f}", f"{r['tail_auprc']:.3f}"] if r else ["--", "--"]
                f.write(f"{m} & {meth} & " + " & ".join(cells) + " \\\\\n")
    with open(f"{PAPER}/table_ablation.tex", "w") as f:
        for meth in ["vip", "vip_lam0", "vip_ref_empty", "vip_ref_inv", "vip_share_list", "vip_no_validator"]:
            rs = [e3.get(("qwen3-8b", meth, ds)) for ds in ("wikidata", "quest")]
            rs = [r for r in rs if r]
            if rs:
                f.write(f"{meth} & {np.mean([r['tail_auprc'] for r in rs]):.3f} & {np.mean([r['auprc'] for r in rs]):.3f} \\\\\n")
    print(open(f"{PAPER}/table_e3.tex").read()); print(json.dumps(numbers["cost"], indent=1))
    # precision vs tail recall curves for the main model
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for meth in order:
        r = e3.get(("qwen3-8b", meth, "wikidata"))
        if r: ax.plot(r["curve"]["RT"], r["curve"]["P"], label=meth)
    ax.set_xlabel("tail recall"); ax.set_ylabel("precision"); ax.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f"{PAPER}/fig_e3_pr.pdf"); plt.show()'''),
        code(r'''# ---- open-world audit sample (pooled over all methods, stratified by method, blind)
if paths:
    rows = audit_sample(paths, items, n_per_cell=25)
    with open(f"{PAPER}/openworld_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "question", "answer", "method", "model"]); w.writeheader(); w.writerows(rows)
    with open(f"{PAPER}/openworld_audit_blind.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["row", "question", "answer", "annotator1_correct(1/0)", "annotator2_correct(1/0)"])
        for i, r in enumerate(rows): w.writerow([i, r["question"], r["answer"], "", ""])
    print(len(rows), "rows to annotate")
json.dump(numbers, open(f"{PAPER}/numbers.json", "w"), indent=1, default=float)
print("wrote", PAPER)'''),
        ], "04_analysis.ipynb")


if __name__ == "__main__":
    build()
