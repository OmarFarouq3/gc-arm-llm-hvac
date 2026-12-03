"""Idea A on the DEVELOPMENT set (seed 42, no LLM calls): flag a rule only when the model is sure.

The vote arm asked the LLM 5 times per rule (RAG, temperature 0.7). Instead of a simple
majority (3 of 5), flag a rule as an anomaly only if at least k of the 5 answers say anomaly.

1. Calibration: for rules with 0..5 "anomaly" votes, how many really are anomalies?
   If the share rises with the number of votes, the model is right more often when it is
   consistent, and a stricter k should cut false alarms more than real detections.
2. Metrics for k = 1..5, next to paper_rag (run 1, the paper's single answer), with the
   same significance tests as the experiment (exploratory: this is the dev set).

Run:  python -m src.analyse_vote_threshold
Owner: Omar
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as ev
from src import run_experiment as rx


def strict_vote(runs: list[list[int]], k: int) -> list[int]:
    """Anomaly only if >= k runs say anomaly; its label = most common anomaly label."""
    m = np.array(runs)
    out = []
    for col in m.T:
        anom = col[col != 0]
        out.append(int(np.bincount(anom).argmax()) if len(anom) >= k else 0)
    return out


def metrics(y, pred) -> dict:
    m = ev.paper_metrics(y, pred)
    return {"flag_pct": 100 * float(np.mean(np.array(pred) != 0)),
            "accuracy": 100 * m["accuracy"], "far": 100 * m["far"], "mar": 100 * m["mar"],
            "macro_f1": 100 * ev.per_class_report(y, pred)["macro_f1"]}


def main():
    s, specs = rx.settings(), rx.load_specs()
    rules = rx.evaluation_set(s, specs)
    y = [r["label"] for r in rules]
    n = len(rules)
    vote = rx.predictions_by_run(pd.read_csv(rx.TABLES / "llm_vote.csv"), n)
    base = rx.predictions_by_run(pd.read_csv(rx.TABLES / "llm_paper_rag.csv"), n)[0]
    print(f"development set: {n} rules, {sum(v != 0 for v in y)} anomalies")

    n_anom_votes = (np.array(vote) != 0).sum(axis=0)
    yb = np.array(y) != 0
    cal = pd.DataFrame({"anomaly_votes": n_anom_votes, "is_anomaly": yb}) \
        .groupby("anomaly_votes")["is_anomaly"].agg(rules="size", really_anomaly_pct=lambda x: 100 * x.mean())
    print("\n1. calibration: share of rules that really are anomalies, by number of 'anomaly' votes (of 5)")
    print(cal.round(1).to_string())

    rows = [{"method": "paper_rag (run 1)", **metrics(y, base)}]
    sig = []
    for k in range(1, 6):
        pred = strict_vote(vote, k)
        rows.append({"method": f"vote >= {k} of 5" + ("  (majority = current vote arm)" if k == 3 else ""),
                     **metrics(y, pred)})
        c = ev.compare_arms(y, base, pred, "paper_rag", f"vote>={k}", n_boot=2000, seed=s["seed"])
        sig.append({"k": k, "mcnemar_p": c["mcnemar"]["p_value"],
                    **{f"{m}_diff": 100 * c[m]["diff"] for m in ("accuracy", "far", "mar", "macro_f1")},
                    **{f"{m}_p": c[m]["p_value"] for m in ("far", "mar", "macro_f1")}})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n2. metrics (percent)")
    print(table.round(1).to_string(index=False))
    print("\n   vs paper_rag (diff in points; p one-sided 'better'; FAR/MAR: lower is better)")
    print(pd.DataFrame(sig).round(4).to_string(index=False))
    table.to_csv(rx.TABLES / "vote_threshold_dev.csv", index=False)
    cal.to_csv(rx.TABLES / "vote_calibration_dev.csv")
    print("\nsaved results/tables/vote_threshold_dev.csv and vote_calibration_dev.csv")


if __name__ == "__main__":
    main()
