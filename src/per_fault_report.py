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
    paper_vs_ours.csv         the paper's reported numbers (to fill in) next to ours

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
    return metrics(y, runs) | {"consistency": ev.run_agreement(runs)["all_agree"]}


def paper_vs_ours(per: pd.DataFrame) -> pd.DataFrame:
    """Rows = setting x metric. The paper's column is left blank: fill it in from
    Deng et al. (2026), Tables 2 and 3 (its numbers are not in this repository)."""
    dev, test = _summary(SAMPLES["dev (seed 42)"]), _summary(SAMPLES["test (seed 43)"])
    llm = {arm: [overall(SAMPLES[s], arm) for s in SAMPLES] for arm in ("paper_norag", "paper_rag")}
    rows = [{"setting": "Data / rules", "metric": "", "paper": "",
             "ours_dev": "LBNL chiller plant, 8 fault files, 320 rules",
             "ours_test": "same files, 320 fresh rules"},
            {"setting": "LLM", "metric": "", "paper": "",
             "ours_dev": "qwen3.5:4b (local), T 0.7, top_p 0.7, 3 runs", "ours_test": "same"}]

    def add(setting, metric, d, t, fmt="{:.1%}"):
        f = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)
        rows.append({"setting": setting, "metric": metric, "paper": "", "ours_dev": f(d), "ours_test": f(t)})

    def get(tab, arm, col):
        return float(tab.loc[arm, col]) if arm in tab.index and col in tab and pd.notna(tab.loc[arm, col]) else None

    names = {"paper_norag": "LLM without RAG (paper_norag)", "paper_rag": "LLM with RAG (paper_rag)"}
    for arm, (d, t) in llm.items():
        for m, col, fmt in (("Accuracy (4-class)", "accuracy", "{:.1%}"), ("FAR", "far", "{:.1%}"),
                            ("MAR", "mar", "{:.1%}"), ("Macro-F1", "macro_f1", "{:.1%}"),
                            ("Consistency (3 runs agree)", "consistency", "{:.1%}"),
                            ("AUC (share of runs flagging)", "auc", "{:.2f}")):
            add(names[arm], m, d and d[col], t and t[col], fmt)
    for m, col in (("Detection accuracy", "detection_accuracy"), ("FAR", "far"), ("MAR", "mar")):
        add("Threshold baseline (Table 3)", m, get(dev, "threshold", col), get(test, "threshold", col))
    return pd.DataFrame(rows)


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
    pv.to_csv(TABLES / "paper_vs_ours.csv", index=False)
    print("\n" + pv.to_string(index=False))
    print("\nsaved results/tables/per_fault_paper_rag.csv and results/tables/paper_vs_ours.csv")


if __name__ == "__main__":
    main()
