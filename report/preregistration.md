# Pre-registration: final improvement attempts

This file fixes the design, the test sample, the arms, the analysis and the success
criterion of the last improvement attempts **before any test run**. Every result is
reported, whatever it shows.

| Part | Arm | Status |
|---|---|---|
| A (written 2026-12-03) | `residual`: control-law residual evidence | **Failed its development check; not tested** (section A8) |
| B (written 2026-12-03) | `learned_prior`: leave-one-fault-out prior | **Abandoned before its variant was chosen; not tested** (section B8) |

| Item | Value |
|---|---|
| Frozen at commit | none: neither arm reached a test run |
| Test run | none: the seed-44 sample was never run, saved or inspected |

---

# Part A: control-law residual evidence (`residual` arm)

Part A is kept as it was written before its development check. Its result is in section A8.

## A1. Question

Does adding standard control, consistency and efficiency checks, computed on the rule's own data, help the LLM (qwen3.5:4b) classify GC-ARM rules better than the paper's RAG prompt (`paper_rag`)?

## A2. Arms run on the test sample

All three arms use prompt version `paper` (`config.yaml -> llm.prompt_version`), which is the paper reproduction's prompt, knowledge base and retrieval. They also share the same settings: qwen3.5:4b, temperature 0.7, top_p 0.7, 3 runs, RAG top-5, and `llm.plant_context["paper"]` in every prompt.

| Arm | What the LLM gets |
|---|---|
| `paper_norag` | the rule and the plant context, no knowledge base |
| `paper_rag` | + glossary lines and the top-5 knowledge chunks (the paper's method; the reference) |
| `residual` | `paper_rag` + at most 4 residual-evidence lines (section A3) |

`residual` and `paper_rag` differ only by the residual lines. The ablation `paper_rag_fixedkb` (prompt version `fixed`, PR #36) belongs to the development set only and is not run on the test sample.

## A3. Design of the residual evidence (`src/residuals.py`)

Each rule's checks are computed on the rows of its own fault file where the antecedent and consequent both hold. The checks come from the plant's control sequence and from physics, not from the list of injected faults, and the same checks run for every rule and every file.

| Check | Kind | Quantity | Normal reference |
|---|---|---|---|
| `chiller_setpoint` | control | CHL_SW_TEMP_i − CWL_PRI_SW_TEMPSPT (chiller i running) | own 5th–95th pct |
| `tower_setpoint` | control | CT_SW_TEMP_i − CT_SW_TEMPSPT (tower i fan running) | own 5th–95th pct |
| `dp_setpoint` | control | CWL_SEC_DP − CWL_SEC_DPSPT (secondary pump running) | own 5th–95th pct |
| `chw_mixing` | consistency | CWL_PRI_SW_TEMP − flow-weighted mix of running chillers' CHL_SW_TEMP | own 5th–95th pct |
| `cdw_mixing` | consistency | CDWL_RW_TEMP − flow-weighted mix of running chillers' CHL_SWCD_TEMP | own 5th–95th pct |
| `chiller_energy_balance` | consistency | condenser heat / (cooling + compressor power), chiller i | median at comparable load |
| `chiller_cop` | efficiency | CHL_COP_i | median at comparable load and wet-bulb |
| `tower_approach` | efficiency | CT_APPROACH_i | median at comparable wet-bulb and heat load |
| `tower_fan` | efficiency | CT_FAN_SPD_i | median at comparable wet-bulb and heat load |
| `plant_cop` | efficiency | PLANT_COP | median at comparable building load and wet-bulb |

Fixed parameters:
- **Source of "normal":** the fault-free year only (`ChillerPlant.parquet`). The band is the 5th–95th percentile of the check, or of value − reference for the "comparable" checks.
- **Comparable conditions:** 5 × 5 quantile bins, with at least 20 rows per cell; otherwise the overall median is used.
- **Units:** identical units are pooled.
- **Minimum tolerance:** ±0.2 F for temperature differences.
- **Minimum rows:** a check needs at least 4 rows (1 hour) where the rule holds and the check applies.
- **Line cap:** at most 4 lines. Checks outside normal come first (largest excess first), then the rest in table order.
- **Relevance:** a check is used only if it concerns equipment in the rule (same set _1/_2/_3, or plant-level).
- **Tautology guard:** a check is not computed when the rule itself constrains a variable the check measures.
- **Not used:** file name, fault name, labels, the rule's fault-free support or confidence.

Example line: *"Control check: when this rule holds, chiller 1 leaving chilled-water temperature is on average +1.50 F from the chilled-water set-point while chiller 1 runs (normal for this plant: -0.39 to +0.20 F); higher than normal."*

## A4. Test sample

- `python -m src.run_experiment --seed 44 --arms paper_norag paper_rag residual`
- 8 fault files × at most 40 labelled rules, at least 10 anomalies per file where available. Ambiguous rules are left out, as in every run.
- The rules of the development set (seed 42) and of the earlier test sample (seed 43) are excluded (`run_experiment.used_rule_keys`). On 2026-12-03 the seed-44 draw had 320 rules, with 0 overlap with seed 42 and 0 overlap with seed 43. This was checked in memory; the sample was not saved or inspected.
- Outputs: `results/tables/test_seed44/`.

## A5. Analysis and success criterion

- **Metrics:** as in `src/evaluate.py`: FAR = FP/(TP+FP), MAR = FN/(TP+FN), 4-class accuracy and macro-F1. A failed answer counts as label 0 (`evaluate.to_prediction`).
- **Test:** paired bootstrap over rules, 10,000 resamples, seed 44 (`evaluate.bootstrap_diff_runs`). Each arm's metric is the mean over its 3 runs.
- **Primary comparison:** `residual` vs `paper_rag`, with two one-sided hypotheses:
  - H1: FAR is lower.
  - H2: macro-F1 is higher.
- **Multiple testing:** Holm correction over {H1, H2}, α = 0.05.
- **Safeguard for H1:** MAR must not be significantly higher. MAR is significantly higher when the one-sided p that MAR increased is below 0.05 (`mar_p_worse`), without correction, which makes the safeguard strict.
- **Success** = (H1 rejected and MAR not significantly higher) **or** H2 rejected.
- **Accuracy alone does not count.** It is reported, but it is not part of the criterion.
- The verdict is computed by `run_experiment.prereg_verdict` and printed at the end of the test run, so it does not depend on later reading of the numbers.
- **Reported as descriptive only:** `paper_rag` vs `paper_norag` (the paper's RAG claim), accuracy, run-to-run consistency, McNemar per run pairing, results per fault file, and the number of residual lines per rule.

## A6. Freezing and deviations

1. **Development check:** the team runs `paper_rag` and `residual` on the development set (seed 42). If the design changes after that check, this file is updated, with the change and the reason, before the test run.
2. **Freeze:** record the commit hash in the table above. After that, no change to `src/residuals.py`, the prompt, the knowledge base, `config.yaml` or the analysis code before the test run.
3. **Test run:** run once. The prompt fingerprint is stored in each table, so anyone can check that the prompts came from the frozen commit. A re-run is allowed only for a technical failure (for example, the Ollama server stopped). In that case the whole arm is re-run with `--force`, and the re-run and its reason are reported here.
4. **Deviations:** any deviation from this plan is listed here with its date and reason.

## A7. Known risk, noted before the test

This was a label diagnostic on the development set, without any LLM call, and nothing was changed after it. The residual evidence describes the state of the *file* where the rule holds, while the ground truth asks whether the *rule* changed relative to the fault-free year. Where a fault is active, rules labelled normal also show its symptoms.

On the 320 dev rules, at least one line was outside normal for:
- 30 of the 104 anomaly rules (29%);
- 101 of the 216 normal rules (47%).

For chiller_bias_2, the counts were 9 of 10 anomaly rules and 23 of 30 normal rules. Lines per dev rule (0/1/2/3/4): 32/61/32/85/110. If the LLM reads "outside normal" as "anomaly", FAR is likely to increase. The arm is still tested as designed, and the result is reported whatever it is.

## A8. Development check result (2026-12-03): failed, not tested

The team ran `paper_rag` (prompt version `paper`, fingerprint `e99417ffa5014498`) and
`residual` (fingerprint `ba2e874975871a4d`) on the 320 development rules (seed 42), 3 runs each.

| Arm | Accuracy | FAR | MAR | Macro-F1 | Run agreement |
|---|---|---|---|---|---|
| `paper_rag` | 0.480 | 0.622 | 0.317 | 0.325 | 0.591 |
| `residual` | 0.493 | 0.628 | 0.397 | 0.327 | 0.631 |

`residual` vs `paper_rag` (paired bootstrap, one-sided p):
- FAR +0.6 pp (p = 0.62);
- MAR +8.0 pp, p(MAR higher) = 0.025, so **MAR is significantly higher**;
- macro-F1 +0.2 pp (p = 0.43);
- accuracy +1.2 pp (p = 0.31).

The pre-registered criterion is not met on the development set: FAR is not lower, MAR is
significantly higher, and macro-F1 does not change. As the known risk in section A7
expected, the evidence did not lower FAR; instead, the model flagged fewer real anomalies.
The arm was therefore **not run on the test sample**. Nothing in `src/residuals.py` was
changed after the check. This decision and these numbers are part of the reported results.

---

# Part B: learned prior (`learned_prior` arm)

Written on 2026-12-03, after part A failed and **before any test run** of this arm.

## B1. Question

The LLM ranks anomaly rules against normal rules poorly: on the dev set, the share of
`paper_rag` runs that flag a rule has AUC 0.60. Can a prior learned from labelled rules of
**other** known fault cases improve the diagnosis of the paper's RAG prompt (`paper_rag`)?

## B2. The prior (`src/learned_prior.py`)

- **Model:** logistic regression (L2, C = 0.5, `max_iter` 3000) on binary item tokens plus
  4 numbers. These are the settings of the earlier ceiling analysis, fixed before any prior
  was evaluated on the dev sample; they are **not tuned** here.
- **Features: only what the LLM sees.**
  - Per item: the variable with its side (antecedent/consequent), the variable, the
    variable without its set number (_1/_2/_3), and the full item with its bin.
  - Support, confidence, log(lift) and the number of items.
  - **Not used:** `supp_0`, `conf_0`, `delta` or `status` (the label is computed from
    them), the fault name, or the file name or identity. Only these five rule fields reach
    the model (`learned_prior.FEATURE_KEYS`); a test checks this.
- **Leave-one-fault-out:** the prior of a rule mined from fault file F comes from a model
  trained on the rules of the other 7 files. The file only selects which model is applied;
  it is not a feature.
- **Target:** anomaly (label 2 or 3) vs normal (label 0). Ambiguous rules have no label and
  are not used.
- **Training pool:** all labelled rules of the 8 fault files, except:
  - the dev sample (seed 42, 320 rules);
  - the test sample of seed 43 (320 rules);
  - the seed-44 test draw (320 rules), which is drawn in memory exactly as `--seed 44`
    draws it, and not saved.

  These come from `run_experiment.prior_excluded_keys` and config
  `improvement.prior_exclude_seeds: [43, 44]`. Pool: **57,096 rules, 18.7% anomalies**. No
  rule that is ever scored is a training example. The 8 models are identical for the dev
  check and for the test.

## B3. The two variants

| Variant | Arm | What changes |
|---|---|---|
| (a) context | `prior_context` | `paper_rag` + one line in [Context]: "Learned prior: among similar rules from other known fault cases, about X% were anomalies (base rate Y%)." X is the prior rounded to 5%; Y is the anomaly share of that model's training rules. LLM, 3 runs. |
| (b) filter | `prior_filter` | No LLM change. `paper_rag`'s answers are kept, but an anomaly answer becomes label 0 when the prior is below a threshold t. No LLM call. |

## B4. Pre-registered choice rules (dev set, seed 42)

1. **Threshold of (b):** the threshold t ∈ {0.05, 0.10, …, 0.95} (t = 0 = no filter) with the
   highest dev macro-F1, as the mean over the 3 `paper_rag` runs; on a tie, the smaller t
   (`learned_prior.choose_threshold`).
2. **Variant** (`learned_prior.choose_variant`), using `run_experiment.prereg_verdict` of each
   variant vs `paper_rag` on dev:
   - if exactly one variant meets the success criterion (B6), choose it;
   - otherwise choose the higher dev macro-F1. A difference below 0.005 counts as a tie,
     and a tie goes to (b).
3. **Recording the choice:** the chosen variant (and t) is written in
   `config.yaml -> improvement.prior_variant / prior_threshold` and in the table at the
   top. The commit is recorded, and then the design is frozen.
4. **Optimism of (b) on dev:** variant (b)'s dev numbers are in-sample (t is chosen on
   the same rules), while (a)'s are not. This favours (b) in the choice. It is accepted
   because the test sample is untouched and decides.

## B5. Development check (no LLM call yet), 2026-12-03

**Leave-one-fault-out AUC of the prior on the 320 dev rules** (`python -m src.analyse_prior`,
`results/tables/prior_auc_dev.csv`). The LLM column is the share of `paper_rag` runs that
flag the rule.

| Fault file | Anomalies / rules | Prior AUC | LLM (`paper_rag`) AUC |
|---|---|---|---|
| chiller_bias_2 | 10 / 40 | 0.61 | 0.26 |
| coolingtower_bias_2 | 10 / 40 | 0.84 | 0.72 |
| secondary_chilled_water_pressure_bias_020 | 10 / 40 | **0.06** | 0.28 |
| bypass_leakage_075 | 21 / 40 | 0.98 | 0.82 |
| bypass_stuck_050 | 20 / 40 | 0.83 | 0.78 |
| coolingtower_PI | 10 / 40 | 0.90 | 0.63 |
| coolingtower_fouling_065 | 10 / 40 | 0.78 | 0.72 |
| chiller_fouling_065 | 13 / 40 | 0.71 | 0.47 |
| **pooled** | 104 / 320 | **0.74** | 0.60 |
| mean over files | | 0.71 | 0.58 |

**Variant (b) on `paper_rag`'s dev answers** (`results/tables/prior_threshold_dev.csv`):
- The rule chose **t = 0.15**: 204 of the 320 rules have a prior below 0.15, and about 108
  anomaly answers per run are dropped.
- Comparison with `paper_rag` (in-sample, `results/tables/prior_filter_dev.csv`):

| | Accuracy | FAR | MAR | Macro-F1 |
|---|---|---|---|---|
| `paper_rag` | 0.480 | 0.622 | 0.317 | 0.325 |
| `prior_filter` (t = 0.15) | 0.723 | 0.353 | 0.500 | 0.455 |
| difference | +24.3 pp | −26.9 pp (p < 0.001) | +18.3 pp (p(MAR higher) < 0.001) | +13.0 pp (p < 0.001) |

The FAR criterion is not met (MAR is significantly higher). The **macro-F1 criterion is
met** in-sample. Macro-F1 stays above 0.43 for every t from 0.10 to 0.45, so the gain does
not depend on one exact threshold.

**Variant (a)** still needs its dev LLM run
(`python -m src.run_experiment --arms paper_rag prior_context`; `paper_rag` is reused from
its cache). After that run, the rules in B4 choose the variant.

## B6. Test and success criterion (same as part A)

- **Run:** `python -m src.run_experiment --seed 44 --arms paper_norag paper_rag learned_prior`.
  - `learned_prior` is replaced by the chosen arm. The run refuses to start without a
    chosen variant, and the filter refuses to run without a fixed threshold.
  - The test sample is the seed-44 draw (320 rules, 0 overlap with seed 42 or 43).
  - Outputs go to `results/tables/test_seed44/`.
- **Primary comparison:** the chosen arm vs `paper_rag`, with the paired bootstrap over
  rules (10,000 resamples, all runs).
  - Holm correction over {H1: FAR lower, H2: macro-F1 higher}, α = 0.05.
  - Safeguard for H1: MAR must not be significantly higher (p(MAR higher) < 0.05,
    uncorrected).
- **Success** = (H1 and MAR not significantly higher) or H2. Accuracy alone does not count.
- `run_experiment.prereg_verdict` computes the verdict and prints it after the run.
- **Reported as descriptive only:** `paper_rag` vs `paper_norag`, accuracy, per-file
  results, the prior's AUC per file on the test sample, and the number of answers dropped
  (variant b).
- **Freezing, technical re-runs and deviations:** as in section A6.

## B7. Known risks, noted before the test

1. **Most of the prior's skill comes from rules seen in other files.**
   - 265 of the 320 dev rules occur with exactly the same items and bins in another fault
     file's pool, and 91% of those matches carry the same anomaly/normal label.
   - On these 265 rules the prior has AUC 0.82. On the 55 rules without such a match (51
     of them anomalies) it has AUC 0.46, i.e. no skill.
   - The prior therefore mainly says: "this exact relationship also appears in other fault
     cases and was normal there". Fault-free statistics are not given to the model. But
     this cross-file regularity is a proxy for "the rule is unchanged from normal
     operation", which is what the label measures. Readers should judge the result with
     that in mind.
2. **Wrong direction for some faults.**
   - For the pressure-bias file the prior is inverted (AUC 0.06): its anomaly rules look
     like the normal rules of the other files.
   - A fault whose symptoms resemble no other known fault gets no help and may lose true
     detections. This is the main reason MAR rises in variant (b).
3. **Related faults.** bypass_leakage and bypass_stuck act on the same valve (TWV_CTRL).
   Leaving out one file still trains on the other. If both are left out together, the
   dev AUC falls from 0.98 to 0.89 (leakage) and from 0.83 to 0.76 (stuck). The design
   keeps the requested one-file-out rule.
4. **Base rate.** The training pool has 18.7% anomalies. The dev and test samples have
   about 32%, because at least 10 anomalies are sampled per file. The prior is not
   recalibrated to the sample.

## B8. Decision (2026-12-03): abandoned, not tested

The team abandoned the learned prior after the development check in B5. This was before
the variant (a) dev run, before a variant was chosen, and before any test run. The main
reason is risk B7.1. The prior's skill comes almost only from rules that occur unchanged
in other fault files (AUC 0.82 on those, 0.46 on the rest). That makes it a proxy for the
comparison with the fault-free year, which defines the label and which this project ruled
out as circular evidence for the LLM. A gain built on it would not show better diagnosis
by the LLM.

What remains as reported results:
- the dev AUCs in B5;
- the in-sample dev numbers of variant (b), which are not a test result.

`improvement.prior_variant` stays `null`, so the `learned_prior` arm refuses to run. The
code is kept so that the numbers in B5 can be reproduced (`python -m src.analyse_prior`).
The seed-44 sample was never run, saved or inspected, and it remains unused.
