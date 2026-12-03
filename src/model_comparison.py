"""Model-size comparison of the paper's method on the seed-43 test sample. No LLM call.

Same rules (results/tables/test_seed43/experiment_rules.csv), same prompts (prompt version
"paper", paper_norag and paper_rag), different LLMs:
    test_seed43/llm_<arm>.csv                  qwen3.5:4b (the original runs; read only)
    test_seed43/model_<name>/llm_<arm>.csv     other models (run_experiment --model)
For every model and arm: accuracy, FAR, MAR, macro-F1 (mean ± std over runs), detection
accuracy, AUC of the share of runs flagging, consistency (all runs agree) and Fleiss'
kappa, next to the paper's Qwen-3 and ChatGPT-4o rows (Deng et al. 2026, Table 2; see
per_fault_report.PAPER). Also the AUC per fault file and model.

Outputs: results/tables/model_comparison.csv / .md, model_comparison_per_fault.csv
Run: python -m src.model_comparison
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate as ev
from src import per_fault_report as pf
from src import run_experiment as rx

SAMPLE = rx.TABLES / "test_seed43"
ARMS = ("paper_norag", "paper_rag")
RAG = {"paper_norag": "no", "paper_rag": "yes"}


def tables(sample: Path = SAMPLE) -> list[dict]:
    """Every (model, arm) answer table on the sample: the root folder, then model_*/."""
    found = []
    for folder in [sample, *sorted(p for p in sample.glob("model_*") if p.is_dir())]:
        for arm in ARMS:
            path = folder / f"llm_{arm}.csv"
            if path.exists():
                df = pd.read_csv(path)
                model = str(df["model"].iloc[0]) if "model" in df else folder.name
                base = str(df["base_url"].iloc[0]) if "base_url" in df else "local Ollama"
                found.append({"model": model, "base_url": base, "arm": arm, "path": path, "answers": df})
    return found


def _check_rules(df: pd.DataFrame, rules: pd.DataFrame, path: Path):
    m = df.merge(rules[["rule_id", "antecedent", "consequent"]], on="rule_id", suffixes=("", "_r"))
    if len(m) != len(df) or not ((m.antecedent == m.antecedent_r) & (m.consequent == m.consequent_r)).all():
        raise ValueError(f"{path} was not made for the rules in {SAMPLE / 'experiment_rules.csv'}")


def score(answers: pd.DataFrame, rules: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    y = rules["label"].astype(int).tolist()
    runs = rx.predictions_by_run(answers, len(y))
    m = pf.metrics(y, runs)
    det = np.array([rx._binary(y, r)["detection_accuracy"] for r in runs], dtype=float)
    agree = ev.run_agreement(runs) if len(runs) > 1 else {"all_agree": np.nan, "fleiss_kappa": np.nan}
    row = m | {"detection_accuracy": float(det.mean()),
               "detection_accuracy_std": float(det.std(ddof=1)) if len(det) > 1 else np.nan,
               "consistency": agree["all_agree"], "fleiss_kappa": agree["fleiss_kappa"],
               "runs": len(runs), "failed_answers": int(answers["failed"].astype(bool).sum())}
    per = []
    for f, idx in rules.groupby("file", sort=False).groups.items():
        idx = list(idx)
        flag = np.mean([[int(r[i] > 0) for i in idx] for r in runs], axis=0)
        per.append({"file": f.replace(pf.SHORT, ""),
                    "auc": pf._auc(np.array([y[i] for i in idx]) > 0, flag)})
    return row, pd.DataFrame(per)


def build(sample: Path = SAMPLE) -> tuple[pd.DataFrame, pd.DataFrame]:
    rules = pd.read_csv(sample / "experiment_rules.csv")
    rows, per_rows = [], []
    for t in tables(sample):
        _check_rules(t["answers"], rules, t["path"])
        row, per = score(t["answers"], rules)
        rows.append({"source": "ours (seed 43)", "model": t["model"], "endpoint": t["base_url"],
                     "rag": RAG[t["arm"]], "arm": t["arm"],
                     "table": str(t["path"].relative_to(rx.ROOT)) if t["path"].is_relative_to(rx.ROOT)
                     else str(t["path"]), **row})
        per_rows += [{"model": t["model"], "rag": RAG[t["arm"]], **r} for r in per.to_dict("records")]
    for key, model in (("qwen", "Qwen3-235B-A22B"), ("gpt4o", "ChatGPT-4o")):
        for setting, rag in (("no_rag", "no"), ("rag", "yes")):
            p = pf.PAPER[(setting, key)]
            rows.append({"source": "paper (Deng et al. 2026, Table 2)", "model": model, "rag": rag,
                         "paper_accuracy": p["accuracy"], "paper_far": p["far"], "paper_mar": p["mar"],
                         "paper_consistency": p["consistency"]})
    out = pd.DataFrame(rows)
    per = pd.DataFrame(per_rows)
    if len(per):
        per = per.pivot_table(index="file", columns=["model", "rag"], values="auc", sort=False)
        per.columns = [f"{m} (RAG {r})" for m, r in per.columns]
        per = per.reset_index()
    return out, per


def _fmt(row, m, pct=True) -> str:
    v = row.get(m)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = row.get(f"{m}_std")
    if not pct:
        return f"{v:.2f}"
    return f"{100 * v:.1f}" + ("" if s is None or (isinstance(s, float) and np.isnan(s)) else f" ± {100 * s:.1f}")


def to_markdown(out: pd.DataFrame, per: pd.DataFrame) -> str:
    head = ["Source", "Model", "RAG", "Accuracy", "FAR", "MAR", "Macro-F1", "Detection acc.",
            "AUC", "Consistency", "Fleiss κ"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in out.to_dict("records"):
        if r["source"].startswith("paper"):
            cells = [r["paper_accuracy"], r["paper_far"], r["paper_mar"], "", "", "", r["paper_consistency"], ""]
        else:
            cells = [_fmt(r, "accuracy"), _fmt(r, "far"), _fmt(r, "mar"), _fmt(r, "macro_f1"),
                     _fmt(r, "detection_accuracy"), _fmt(r, "auc", pct=False),
                     f"{100 * r['consistency']:.1f}", f"{r['fleiss_kappa']:.2f}"]
        lines.append("| " + " | ".join([r["source"], r["model"], r["rag"], *cells]) + " |")
    md = ["# Model comparison: the paper's method on the seed-43 sample", "", *lines, ""]
    if len(per):
        cols = list(per.columns)
        md += ["## AUC per fault file (share of runs flagging; 0.5 = chance)", "",
               "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join([r[cols[0]], *[("" if pd.isna(r[c]) else f"{r[c]:.2f}") for c in cols[1:]]]) + " |"
               for r in per.to_dict("records")]
        md.append("")
    md += ["Notes:", "",
           "1. All our rows: the same 320 seed-43 rules, prompt version \"paper\" (unchanged prompts and "
           "RAG), temperature 0.7, top_p 0.7, 3 runs, thinking off; mean ± std over runs in %. "
           "Each answer table records the request parameters actually sent (column \"request\").",
           "2. Paper rows: Deng et al. (2026), Building and Environment 289, 114056, Table 2; real office "
           "building, 296 expert-labelled rules. Our labels are automatic, on simulated LBNL data, so the "
           "paper rows are context, not a like-for-like comparison. Only the paper's Table 2 metrics are shown.",
           "3. Consistency = share of rules on which all runs agree. FAR = FP/(TP+FP), MAR = FN/(TP+FN).", ""]
    return "\n".join(md)


def main():
    pd.set_option("display.width", 220)
    out, per = build()
    out.drop(columns=[c for c in out.columns if c == "answers"]).to_csv(
        rx.TABLES / "model_comparison.csv", index=False, encoding="utf-8-sig")
    per.to_csv(rx.TABLES / "model_comparison_per_fault.csv", index=False)
    md = to_markdown(out, per)
    (rx.TABLES / "model_comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print("saved results/tables/model_comparison.csv, model_comparison.md, model_comparison_per_fault.csv")


if __name__ == "__main__":
    main()
