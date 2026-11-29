# Research questions, measurements, and how every outcome is read

The experiments answer four questions fixed **before** running anything. Each question has one
measurement and a pre-registered reading of every possible outcome. After the runs, the answer
is read off this table and the paper is revised from it. We do not redesign experiments or add
new exploratory ones in response to results.

Unit of analysis: questions (bootstrap 95% CI over questions). "Tail" = bottom popularity quintile,
"head" = top quintile, "middle" = quintiles 2-4. Test split only, unless noted.

**Three popularity measures.** Every reading below is computed with Wikidata sitelinks (`popularity`),
English Wikipedia page views over 60 days (`popularity_en`), and exact occurrence counts of the
answer name in OLMo-2's pretraining mix via infini-gram (`popularity_olmo`; Wikidata only, since QUEST
titles are often ordinary words; bins use log(1+count), so count 0 = tail). An answer is stated
where the measures agree; otherwise it is stated per measure.

---

## RQ1 - Where are rare correct answers lost: at generation or at judgment?

| | |
|---|---|
| Experiment | E1 (Qwen3-8B, chat template) |
| Notebooks / files | `01` -> `e2_qwen3-8b_chat.jsonl` (judgments); `02` -> `e1_lists_qwen3-8b.jsonl` (16 sampled lists) |
| Code | `vip.analysis.e1_table` |
| Measurement | per bin: `accepted` = P(V >= 0.5 \| correct), `generated` = P(appears in >= 1 of 16 lists \| correct), `gen_filt` = generated and V >= 0.5; plus `wrong_accepted` = P(V >= 0.5 \| wrong) |

| Outcome | Answer | What the paper says |
|---|---|---|
| (accepted - generated) larger in tail than head, CIs separate | lost at **generation** | Sec. 1/6: "rare correct answers are recognized but not generated"; motivates RQ2-RQ4 |
| tail `accepted` low (close to tail `generated`) | lost at **judgment** as well | the diagnosis is reframed: the validator shares the bias; RQ4 is read as a test of whether proposals help despite a biased judge |
| `wrong_accepted` high in some bin | validator uninformative in that bin | reported as a limitation of validator-based filtering in that bin |

## RQ2 - Does generation rank popular wrong answers above rare correct ones more often than the model's own judgment does?

| | |
|---|---|
| Experiment | E2 (every model, plain template) |
| Notebook / files | `01` -> `e2_<model>_plain.jsonl` |
| Code | `vip.analysis.e2_summary` -> `inv_plain`, `inv_validator` |
| Measurement | inversion rate = fraction of (correct tail, wrong head) pairs of a question ranked the wrong way, by the generator score `gen` vs. by the validator `val` |

| Outcome | Answer | What the paper says |
|---|---|---|
| `inv_plain` > `inv_validator`, CIs separate | **yes** - popularity inversion exists at generation | Sec. 3 condition is supported; reported per model |
| CIs overlap | **no** difference | generation and judgment rank equally; the inversion account is not supported; Sec. 3 is presented as a hypothesis that the data do not confirm |
| `inv_plain` < `inv_validator` | judgment is **more** inverted | reported as such; the validator, not generation, carries the bias |

## RQ3 - Does post-training increase inversion beyond what changes in belief explain?

| | |
|---|---|
| Experiment | E2 along two public chains: OLMo-2-7B base -> SFT -> DPO -> RL, and Llama-3.1-8B base -> Tulu-3 SFT -> DPO -> RL (base is gated: needs HF_TOKEN); plus Qwen3-8B base vs. post-trained |
| Templates | every chain under one plain few-shot template (format fixed), and the post-trained stages under their own chat template (format in distribution) |
| Notebook / files | `01` -> `e2_<stage>_{plain,chat}.jsonl` |
| Code | `e2_summary` -> `inv_plain` (generator), `inv_validator` and `dv_margin` (median log V(correct) - log V(wrong); both belief controls, on the SAME pairs), `habit_slope` |
| Measurement | change between consecutive stages of generator inversion vs. the two belief controls (validator inversion, validator margin) on the same (correct tail, wrong head) pairs |

| Outcome | Answer | What the paper says |
|---|---|---|
| generator inversion rises at a stage, validator inversion and margin both stable | that stage **sharpens habit** | "stage X makes popularity inversion more frequent without changing beliefs" - for transitions between post-trained stages only if both templates agree; transitions from a base model use the plain template |
| generator inversion rises and either belief control weakens | **confounded** with belief change | reported as an association, not attributed to sharpening |
| neither rises | post-training is **not** the source | the claim about post-training is removed; inversion is attributed to pretraining habit |
| the templates disagree | the effect **depends on format** | stated per template; no stage is credited |
| the chains disagree | effect is **chain-specific** | stated per chain |

## RQ4 - Does removing the inversion when proposing candidates recover more correct tail answers than compute-matched alternatives?

Part A (which reference removes it) - E2, all models:

| | |
|---|---|
| Code | `e2_summary` -> `inv_type-level`, `inv_supertype`, `inv_empty`, `inv_inverted`, `lam_*` |
| Measurement | inversion rate under `gen - lambda * ref` at each reference's lambda* (chosen on QUEST dev) |

| Outcome | Answer | What the paper says |
|---|---|---|
| type-level lowest | the **type-level** reference removes inversion best | supports the design choice in Sec. 4 |
| another reference lowest | that reference is better | Sec. 4 states it; E3 already includes empty and inverted references as ablations, so their E3 numbers are reported as well |
| lambda* far from 1 | alpha != alpha-bar | reported as an estimate of alpha / alpha-bar (Sec. 3) |

Part B (does it recover the tail) - E3, Qwen3-8B and OLMo-2-7B-Instruct:

| | |
|---|---|
| Notebook / files | `03` -> `e3_vip_<m>.jsonl`, `e3_vip_lam0_<m>.jsonl`, other ablations, `e3_baselines_<m>.jsonl`; VIP, all ablations and all baselines run on ONE set (all Wikidata + 150 QUEST test) |
| Code | `vip.analysis.e3_table` (tail recall at matched precision 0.5/0.7/0.9, AUPRC, alias rate), `cost_table` |
| Measurement | tail recall at precision 0.7 (main) of VIP vs. VIP with lambda = 0 (isolates the correction) and vs. each compute-matched baseline, including the tail prompt |

| Outcome | Answer | What the paper says |
|---|---|---|
| VIP > lambda = 0, CIs separate | removing the inversion **recovers** tail answers | main result |
| VIP ~ lambda = 0 | **no** recovery from the correction | "once repetition is blocked and a validator filters, inversion is not what limits recovery"; the gains (if any) are credited to the components that produce them |
| a baseline > VIP | that baseline recovers more at equal compute | reported; the method section is kept as an analysis tool, not as the best method |

The open-world audit (`04` -> `openworld_audit_blind.csv`) does not answer a question by itself;
it measures how much closed-world precision understates each method (30 judged answers per method x dataset
for Qwen3-8B = 480, Wilson CIs), and is reported next to Table 2.

## Not research questions (implementation settings, fixed before E3)

* lambda*, first-token beta (95% tail survival), loop threshold (80% of correct tail answers pass):
  chosen per model on QUEST dev by `vip.analysis.select_hparams` and frozen. Scores are summed
  over tokens (Eq. 3).
* Larger model: all four questions are answered again later on an A100 (Colab Pro or Modal) with
  the same notebooks; small models first.
