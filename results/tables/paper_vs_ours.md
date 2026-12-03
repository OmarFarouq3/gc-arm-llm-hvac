# Paper vs ours

| Setting | Metric | Paper: Qwen-3 (main) | Paper: ChatGPT-4o (best case) | Ours: dev (seed 42) | Ours: test (seed 43) |
|---|---|---|---|---|---|
| Data |  | real office building, Shenzhen; 296 expert-labelled rules | same as Qwen-3 | simulated LBNL plant, 8 fault files; 320 auto-labelled rules | same files; 320 fresh rules |
| Model |  | Qwen3-235B-A22B | ChatGPT-4o | qwen3.5:4b (local) | qwen3.5:4b (local) |
| LLM without RAG (Table 2) | Accuracy, 4-class (%) | 65.65 ± 1.70 | 83.56 ± 1.09 | 45.31 ± 4.41 |  |
|  | FAR (%) | 26.20 ± 2.35 | 3.15 ± 0.76 | 69.79 ± 5.19 |  |
|  | MAR (%) | 16.14 ± 0.61 | 37.90 ± 2.78 | 55.45 ± 7.83 |  |
|  | Consistency (%) | 69.26 | 86.15 | 26.88 |  |
|  | Macro-F1 (%) [ours only] |  |  | 29.22 ± 3.19 |  |
|  | AUC [ours only] |  |  | 0.46 |  |
| LLM with RAG (Table 2) | Accuracy, 4-class (%) | 71.73 ± 4.41 | 89.08 ± 1.70 | 48.02 ± 2.19 | 43.12 ± 1.88 |
|  | FAR (%) | 24.54 ± 3.80 | 7.13 ± 2.74 | 62.19 ± 1.61 | 65.69 ± 1.13 |
|  | MAR (%) | 16.14 ± 4.38 | 12.63 ± 8.35 | 31.73 ± 0.00 | 35.26 ± 3.09 |
|  | Consistency (%) | 56.42 | 82.43 | 59.06 | 59.38 |
|  | Macro-F1 (%) [ours only] |  |  | 32.50 ± 1.26 | 29.33 ± 1.11 |
|  | AUC [ours only] |  |  | 0.60 | 0.53 |
| LLM detection, anomaly vs normal (Table 3) | Detection accuracy (%) | 82.09 | 92.91 | 53.12 ± 2.50 | 48.23 ± 1.88 |
|  | FAR (%) | 20.40 | 8.96 | 62.19 ± 1.61 | 65.69 ± 1.13 |
|  | MAR (%) | 12.63 | 3.16 | 31.73 ± 0.00 | 35.26 ± 3.09 |
| Threshold detection (Table 3) | Detection accuracy (%) | 72.97 |  | 68.75 | 67.19 |
|  | FAR (%) | 31.34 |  | 25.00 | 60.00 |
|  | MAR (%) | 17.89 |  | 94.23 | 98.08 |
| GC-ARM (Section 4.3.1) | Rule reduction vs unconstrained (%) | 95.10 (6044 -> 296 rules) |  | 98.67-98.97 over 7 fault files (median 98.77) | same mining |
|  |   ChillerPlant (fault-free) |  |  | 98.74 (873,892 -> 11,026 rules) |  |
|  |   bypass_leakage_075 |  |  | 98.97 (552,543 -> 5,715 rules) |  |
|  |   bypass_stuck_050 |  |  | n/a (7,610 GC-ARM rules, no unconstrained run) |  |
|  |   chiller_bias_2 |  |  | 98.67 (777,551 -> 10,341 rules) |  |
|  |   chiller_fouling_065 |  |  | 98.73 (879,211 -> 11,154 rules) |  |
|  |   coolingtower_PI |  |  | 98.76 (879,786 -> 10,931 rules) |  |
|  |   coolingtower_bias_2 |  |  | 98.78 (896,461 -> 10,916 rules) |  |
|  |   coolingtower_fouling_065 |  |  | 98.77 (886,918 -> 10,899 rules) |  |
|  |   secondary_chilled_water_pressure_bias_020 |  |  | 98.77 (887,898 -> 10,906 rules) |  |

Notes:

1. Paper: Deng et al. (2026), Building and Environment 289, 114056, Tables 2-3 and Section 4.3.1. Main comparison: Qwen-3 (Qwen3-235B-A22B), same model family as ours; best case: ChatGPT-4o. Other paper models with RAG (accuracy): Deepseek-R1 76.13, Deepseek-V3 79.17, LLaMA-4 81.76.
2. Ground truth differs: the paper uses expert labels on real data from one office building in Shenzhen (296 rules); ours are automatic labels (report/labelling_scheme.md) on simulated LBNL chiller-plant data (8 fault files, 320 rules per sample). The numbers are not a like-for-like comparison.
3. Ours: qwen3.5:4b (local, 4B parameters vs 235B total / 22B active for Qwen3-235B-A22B), temperature 0.7, top_p 0.7, 3 runs, mean ± std over runs in %. FAR = FP/(TP+FP), MAR = FN/(TP+FN), as in the paper. Consistency (ours) = share of rules on which all 3 runs agree.
4. Detection rows (Table 3): ours are paper_rag (with RAG), anomaly vs normal. Ours without RAG on seed 43 was not run. The dev paper_norag answers carry no fingerprint; they were checked to cover the same 320 rules.
5. GC-ARM reduction (ours) = 1 - GC-ARM rules / unconstrained rules per file (results/tables/mining_summary.csv, itemsets up to 3 items in both); bypass_stuck_050 has no unconstrained run.
