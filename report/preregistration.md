# Pre-registration: control-law residual evidence ("residual" arm)

Written on 2026-12-03, **before any test run** of this arm. This file fixes the design, the
test sample, the arms, the analysis and the success criterion in advance. Every result is
reported, whatever it shows.

| Item | Value |
|---|---|
| Status | Design proposed; frozen after the development check (section 6) |
| Frozen at commit | _(fill in after the dev check, before the test run)_ |
| Test run date | _(fill in)_ |

## 1. Question

Does adding standard control, consistency and efficiency checks, computed on the rule's own data, help the LLM (qwen3.5:4b) classify GC-ARM rules better than the paper's RAG prompt (`paper_rag`)?

## 2. Arms run on the test sample

All three arms use prompt version `paper` (`config.yaml -> llm.prompt_version`), which is the paper reproduction's prompt, knowledge base and retrieval. They also share the same settings: qwen3.5:4b, temperature 0.7, top_p 0.7, 3 runs, RAG top-5, and `llm.plant_context["paper"]` in every prompt.

| Arm | What the LLM gets |
|---|---|
| `paper_norag` | the rule and the plant context, no knowledge base |
| `paper_rag` | + glossary lines and the top-5 knowledge chunks (the paper's method; the reference) |
| `residual` | `paper_rag` + at most 4 residual-evidence lines (section 3) |

`residual` and `paper_rag` differ only by the residual lines. The ablation `paper_rag_fixedkb` (prompt version `fixed`, PR #36) belongs to the development set only and is not run on the test sample.

## 3. Design of the residual evidence (`src/residuals.py`)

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

## 4. Test sample

- `python -m src.run_experiment --seed 44 --arms paper_norag paper_rag residual`
- 8 fault files × at most 40 labelled rules, at least 10 anomalies per file where available. Ambiguous rules are left out, as in every run.
- The rules of the development set (seed 42) and of the earlier test sample (seed 43) are excluded (`run_experiment.used_rule_keys`). On 2026-12-03 the seed-44 draw had 320 rules, with 0 overlap with seed 42 and 0 overlap with seed 43. This was checked in memory; the sample was not saved or inspected.
- Outputs: `results/tables/test_seed44/`.

## 5. Analysis and success criterion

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

## 6. Freezing and deviations

1. **Development check:** the team runs `paper_rag` and `residual` on the development set (seed 42). If the design changes after that check, this file is updated, with the change and the reason, before the test run.
2. **Freeze:** record the commit hash in the table above. After that, no change to `src/residuals.py`, the prompt, the knowledge base, `config.yaml` or the analysis code before the test run.
3. **Test run:** run once. The prompt fingerprint is stored in each table, so anyone can check that the prompts came from the frozen commit. A re-run is allowed only for a technical failure (for example, the Ollama server stopped). In that case the whole arm is re-run with `--force`, and the re-run and its reason are reported here.
4. **Deviations:** any deviation from this plan is listed here with its date and reason.

## 7. Known risk, noted before the test

This was a label diagnostic on the development set, without any LLM call, and nothing was changed after it. The residual evidence describes the state of the *file* where the rule holds, while the ground truth asks whether the *rule* changed relative to the fault-free year. Where a fault is active, rules labelled normal also show its symptoms.

On the 320 dev rules, at least one line was outside normal for:
- 30 of the 104 anomaly rules (29%);
- 101 of the 216 normal rules (47%).

For chiller_bias_2, the counts were 9 of 10 anomaly rules and 23 of 30 normal rules. Lines per dev rule (0/1/2/3/4): 32/61/32/85/110. If the LLM reads "outside normal" as "anomaly", FAR is likely to increase. The arm is still tested as designed, and the result is reported whatever it is.
