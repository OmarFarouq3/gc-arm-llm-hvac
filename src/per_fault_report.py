"""Per-fault results of the paper's method (paper_rag) and the paper-vs-ours table. No LLM call.

Reads (never writes) the cached answers:
    dev (seed 42):  results/tables/experiment_rules.csv + llm_paper_rag.csv (+ llm_paper_norag.csv)
    test (seed 43): results/tables/test_seed43/experiment_rules.csv + llm_paper_rag.csv
Per fault file and overall: accuracy (4-class), FAR, MAR, macro-F1 as mean (std) over the
3 runs, as in the summary tables, and the AUC of the share of runs that flag the rule as an
anomaly (how well the LLM ranks anomaly vs normal rules; 0.5 = chance).
Per-file FAR is undefined (blank) in a run that flags nothing; the mean is over the
other runs.

Outputs (results/tables/):
    per_fault_paper_rag.csv   one row per sample x file (+ overall)
    paper_vs_ours.csv / .md   Deng et al. (2026) Tables 2-3 and GC-ARM reduction next to ours

Run: python -m src.per_fault_report
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as ev
from src import run_experiment as rx

TABLES = rx.TABLES
SAMPLES = {"dev (seed 42)": TABLES, "test (seed 43)": TABLES / "test_seed43"}
SHORT = "ChillerPlant_"


def _runs(answers: pd.DataFrame, n: int) -> list[list[int]]:
    return rx.predictions_by_run(answers, n)


def _auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y_bin, score)) if len(set(y_bin)) == 2 else float("nan")


def metrics(y: list[int], runs: list[list[int]]) -> dict:
    per = [ev.paper_metrics(y, r) | {"macro_f1": ev.per_class_report(y, r)["macro_f1"]} for r in runs]
    out = {}
    for m in ("accuracy", "far", "mar", "macro_f1"):
        v = np.array([p[m] for p in per], dtype=float)
        ok = v[~np.isnan(v)]
        out[m] = float(ok.mean()) if len(ok) else float("nan")
        out[f"{m}_std"] = float(ok.std(ddof=1)) if len(ok) > 1 else float("nan")
    out["far_runs_defined"] = int((~np.isnan([p["far"] for p in per])).sum())
    flag = np.mean([[int(p > 0) for p in r] for r in runs], axis=0)
    out["auc"] = _auc(np.array(y) > 0, flag)
    return out


def per_fault(sample: str, folder, arm: str = "paper_rag") -> pd.DataFrame:
    rules = pd.read_csv(folder / "experiment_rules.csv")
    answers = pd.read_csv(folder / f"llm_{arm}.csv")
    y = rules["label"].astype(int).tolist()
    runs = _runs(answers, len(rules))
    rows = []
    for f, idx in rules.groupby("file", sort=False).groups.items():
        idx = list(idx)
        rows.append({"sample": sample, "arm": arm, "file": f.replace(SHORT, ""), "rules": len(idx),
                     "anomalies": int((rules.loc[idx, "label"] > 0).sum()),
                     **metrics([y[i] for i in idx], [[r[i] for i in idx] for r in runs])})
    rows.append({"sample": sample, "arm": arm, "file": "ALL", "rules": len(y),
                 "anomalies": int(sum(v > 0 for v in y)), **metrics(y, runs)})
    return pd.DataFrame(rows)


def _summary(folder) -> pd.DataFrame:
    return pd.read_csv(folder / "experiment_summary.csv").set_index("arm")


def overall(folder, arm: str) -> dict | None:
    """Metrics of an arm over the whole sample, from its answers (None if not run there).
    The answers must be for the sample's rules (checked on the rule text)."""
    path = folder / f"llm_{arm}.csv"
    if not path.exists():
        return None
    rules = pd.read_csv(folder / "experiment_rules.csv")
    answers = pd.read_csv(path)
    m = answers.merge(rules[["rule_id", "antecedent", "consequent"]], on="rule_id", suffixes=("", "_r"))
    if len(m) != len(answers) or not ((m.antecedent == m.antecedent_r) & (m.consequent == m.consequent_r)).all():
        raise ValueError(f"{path} was not made for the rules in {folder / 'experiment_rules.csv'}")
    y = rules["label"].astype(int).tolist()
    runs = _runs(answers, len(y))
    det = np.array([rx._binary(y, r)["detection_accuracy"] for r in runs], dtype=float)
    return metrics(y, runs) | {"consistency": ev.run_agreement(runs)["all_agree"],
                               "detection_accuracy": float(det.mean()),
                               "detection_accuracy_std": float(det.std(ddof=1))}


# Deng et al. (2026), Building and Environment 289, 114056. Real office building
# (Shenzhen), 296 expert-labelled rules, 3 runs, mean +/- std, in %. Their Table 2 column
# order is Accuracy, MAR, FAR, Consistency; it is re-ordered here by metric name.
PAPER = {
    # Table 2, 4-class diagnosis
    ("no_rag", "qwen"):  {"accuracy": "65.65 ± 1.70", "mar": "16.14 ± 0.61", "far": "26.20 ± 2.35", "consistency": "69.26"},
    ("rag", "qwen"):     {"accuracy": "71.73 ± 4.41", "mar": "16.14 ± 4.38", "far": "24.54 ± 3.80", "consistency": "56.42"},
    ("no_rag", "gpt4o"): {"accuracy": "83.56 ± 1.09", "mar": "37.90 ± 2.78", "far": "3.15 ± 0.76", "consistency": "86.15"},
    ("rag", "gpt4o"):    {"accuracy": "89.08 ± 1.70", "mar": "12.63 ± 8.35", "far": "7.13 ± 2.74", "consistency": "82.43"},
    # Table 3, detection (anomaly vs normal)
    ("detect", "qwen"):  {"detection_accuracy": "82.09", "far": "20.40", "mar": "12.63"},
    ("detect", "gpt4o"): {"detection_accuracy": "92.91", "far": "8.96", "mar": "3.16"},
    ("threshold", None): {"detection_accuracy": "72.97", "far": "31.34", "mar": "17.89"},
    # Section 4.3.1: 6044 unconstrained rules -> 296 GC-ARM rules
    ("gcarm", None):     {"reduction": "95.10"},
}
COLUMNS = ["setting", "metric", "paper_qwen3_main", "paper_chatgpt4o_best", "ours_dev_seed42", "ours_test_seed43"]
NOTES = [
    "Paper: Deng et al. (2026), Building and Environment 289, 114056, Tables 2-3 and Section 4.3.1. "
    "Main comparison: Qwen-3 (Qwen3-235B-A22B), same model family as ours; best case: ChatGPT-4o. "
    "Other paper models with RAG (accuracy): Deepseek-R1 76.13, Deepseek-V3 79.17, LLaMA-4 81.76.",
    "Ground truth differs: the paper uses expert labels on real data from one office building in Shenzhen "
    "(296 rules); ours are automatic labels (report/labelling_scheme.md) on simulated LBNL chiller-plant "
    "data (8 fault files, 320 rules per sample). The numbers are not a like-for-like comparison.",
    "Ours: qwen3.5:4b (local, 4B parameters vs 235B total / 22B active for Qwen3-235B-A22B), temperature 0.7, top_p 0.7, "
    "3 runs, mean ± std over runs in %. FAR = FP/(TP+FP), MAR = FN/(TP+FN), as in the paper. "
    "Consistency (ours) = share of rules on which all 3 runs agree.",
    "Detection rows (Table 3): ours are paper_rag (with RAG), anomaly vs normal. "
    "Ours without RAG on seed 43 was not run. The dev paper_norag answers carry no fingerprint; they were "
    "checked to cover the same 320 rules.",
    "GC-ARM reduction (ours) = 1 - GC-ARM rules / unconstrained rules per file (results/tables/mining_summary.csv, "
    "itemsets up to 3 items in both); bypass_stuck_050 has no unconstrained run.",
]


def _pct(x, std=None) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = f"{100 * x:.2f}"
    return s if std is None or np.isnan(std) else f"{s} ± {100 * std:.2f}"


def gcarm_reduction() -> pd.DataFrame:
    """Rule reduction of GC-ARM vs unconstrained mining, per mined file."""
    ms = pd.read_csv(TABLES / "mining_summary.csv")
    wide = ms.pivot_table(index="dataset", columns="method", values="association_rules", aggfunc="first")
    wide["reduction"] = 1 - wide["gcarm"] / wide.get("unconstrained")
    return wide.reset_index()


def paper_vs_ours(per: pd.DataFrame) -> pd.DataFrame:
    """Rows = setting x metric; the paper's Qwen-3 (main) and ChatGPT-4o (best case)
    next to ours on the dev sample (seed 42) and the test sample (seed 43)."""
    llm = {arm: [overall(SAMPLES[s], arm) for s in SAMPLES] for arm in ("paper_norag", "paper_rag")}
    thr = [_summary(f).loc["threshold"] if "threshold" in _summary(f).index else None for f in SAMPLES.values()]
    rows = []

    def add(setting, metric, q="", g="", d="", t=""):
        rows.append(dict(zip(COLUMNS, (setting, metric, q, g, d, t))))

    add("Data", "", "real office building, Shenzhen; 296 expert-labelled rules",
        "same as Qwen-3", "simulated LBNL plant, 8 fault files; 320 auto-labelled rules",
        "same files; 320 fresh rules")
    add("Model", "", "Qwen3-235B-A22B", "ChatGPT-4o", "qwen3.5:4b (local)", "qwen3.5:4b (local)")
    for key, arm, setting in (("no_rag", "paper_norag", "LLM without RAG (Table 2)"),
                              ("rag", "paper_rag", "LLM with RAG (Table 2)")):
        d, t = llm[arm]
        for m, name in (("accuracy", "Accuracy, 4-class (%)"), ("far", "FAR (%)"), ("mar", "MAR (%)"),
                        ("consistency", "Consistency (%)")):
            ours = [_pct(o[m], o.get(f"{m}_std")) if o else "" for o in (d, t)]
            add(setting, name, PAPER[(key, "qwen")][m], PAPER[(key, "gpt4o")][m], *ours)
        add(setting, "Macro-F1 (%) [ours only]", "", "", *[_pct(o["macro_f1"], o["macro_f1_std"]) if o else "" for o in (d, t)])
        add(setting, "AUC [ours only]", "", "", *[f"{o['auc']:.2f}" if o else "" for o in (d, t)])
    d, t = llm["paper_rag"]
    for m, name in (("detection_accuracy", "Detection accuracy (%)"), ("far", "FAR (%)"), ("mar", "MAR (%)")):
        add("LLM detection, anomaly vs normal (Table 3)", name, PAPER[("detect", "qwen")][m],
            PAPER[("detect", "gpt4o")][m], *[_pct(o[m], o.get(f"{m}_std")) if o else "" for o in (d, t)])
    for m, name in (("detection_accuracy", "Detection accuracy (%)"), ("far", "FAR (%)"), ("mar", "MAR (%)")):
        add("Threshold detection (Table 3)", name, PAPER[("threshold", None)][m], "",
            *[_pct(float(r[m])) if r is not None else "" for r in thr])
    red = gcarm_reduction()
    faults = red[red["dataset"] != "ChillerPlant"].dropna(subset=["reduction"])
    add("GC-ARM (Section 4.3.1)", "Rule reduction vs unconstrained (%)",
        f"{PAPER[('gcarm', None)]['reduction']} (6044 -> 296 rules)", "",
        f"{100 * faults['reduction'].min():.2f}-{100 * faults['reduction'].max():.2f} over {len(faults)} fault files "
        f"(median {100 * faults['reduction'].median():.2f})", "same mining")
    for _, r in red.iterrows():
        val = (f"{100 * r['reduction']:.2f} ({int(r['unconstrained']):,} -> {int(r['gcarm']):,} rules)"
               if pd.notna(r["reduction"]) else f"n/a ({int(r['gcarm']):,} GC-ARM rules, no unconstrained run)")
        name = r["dataset"].replace(SHORT, "") if r["dataset"] != "ChillerPlant" else "ChillerPlant (fault-free)"
        add("GC-ARM (Section 4.3.1)", f"  {name}", "", "", val, "")
    for i, n in enumerate(NOTES, 1):
        add(f"Note {i}", n)
    return pd.DataFrame(rows, columns=COLUMNS)


def to_markdown(pv: pd.DataFrame) -> str:
    body = pv[~pv["setting"].str.startswith("Note")]
    head = ["Setting", "Metric", "Paper: Qwen-3 (main)", "Paper: ChatGPT-4o (best case)",
            "Ours: dev (seed 42)", "Ours: test (seed 43)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    last = None
    for r in body.itertuples(index=False):
        setting = "" if r.setting == last else r.setting
        last = r.setting
        lines.append("| " + " | ".join([setting, *[str(x) for x in r[1:]]]) + " |")
    notes = [f"{i}. {n}" for i, n in enumerate(NOTES, 1)]
    return "# Paper vs ours\n\n" + "\n".join(lines) + "\n\nNotes:\n\n" + "\n".join(notes) + "\n"


def main():
    pd.set_option("display.width", 220)
    per = pd.concat([per_fault(s, f) for s, f in SAMPLES.items()], ignore_index=True)
    # the overall rows must equal the experiment summaries
    for s, f in SAMPLES.items():
        a = per[(per["sample"] == s) & (per["file"] == "ALL")].iloc[0]
        b = _summary(f).loc["paper_rag"]
        for m in ("accuracy", "far", "mar", "macro_f1"):
            assert np.isclose(a[m], b[m]), (s, m, a[m], b[m])
    per.to_csv(TABLES / "per_fault_paper_rag.csv", index=False)
    show = per[["sample", "file", "rules", "anomalies", "accuracy", "far", "mar", "macro_f1", "auc",
                "far_runs_defined"]]
    print("paper_rag per fault file (mean over 3 runs; AUC of the share of runs flagging)")
    print(show.round(3).to_string(index=False))
    pv = paper_vs_ours(per)
    pv.to_csv(TABLES / "paper_vs_ours.csv", index=False, encoding="utf-8-sig")
    (TABLES / "paper_vs_ours.md").write_text(to_markdown(pv), encoding="utf-8")
    print("\n" + to_markdown(pv))
    print("saved results/tables/per_fault_paper_rag.csv, paper_vs_ours.csv and paper_vs_ours.md")


if __name__ == "__main__":
    main()
