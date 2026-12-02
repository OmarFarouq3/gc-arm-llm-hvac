"""Why did the confounder evidence not reduce false alarms?  (no LLM calls)

The `confounder` arm is `paper_rag` plus ONE extra context line per rule, so comparing the
two arms rule by rule isolates the effect of that line. This script:

1. Recomputes which line each of the 320 evaluation rules received:
       none        - check not applicable (rule contains outdoor temperature) or no line
       confounded  - "the association is likely explained by weather"
       holds       - "the association still holds within narrow bands ... not explained
                      by weather alone"
   (cached in results/tables/confounder_lines.csv, so a second run is instant)
2. Per group: how often each arm flags an anomaly, how many rules really are anomalies,
   and accuracy / FAR / MAR for both arms.
   -> results/tables/confounder_by_line.csv
3. Run-to-run consistency, paper_rag vs confounder (and vote vs full), on the same rules:
   McNemar on "all 3 runs agree" per rule, and a paired bootstrap CI for the Fleiss
   kappa difference.
   -> results/tables/consistency_test.csv

Run:  python -m src.analyse_confounder
Owner: Omar
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as ev
from src import run_experiment as rx

LINES_CSV = rx.TABLES / "confounder_lines.csv"


def line_type(line: str | None) -> str:
    if not line:
        return "none"
    return "confounded" if "explained by weather rather" in line else "holds"


def rule_lines(rules: list[dict], s: dict, specs: dict) -> pd.DataFrame:
    if LINES_CSV.exists():
        df = pd.read_csv(LINES_CSV)
        if len(df) == len(rules):
            print(f"reusing {LINES_CSV.relative_to(rx.ROOT)}")
            return df
    rows = []
    for i, r in enumerate(rules):
        line = rx.confounder_line(r, s, specs)
        rows.append({"rule_id": i, "file": r["file"], "fault": r["fault"], "label": r["label"],
                     "line_type": line_type(line), "line": line or ""})
        if (i + 1) % 20 == 0:
            print(f"  confounder check {i + 1}/{len(rules)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(LINES_CSV, index=False)
    return df


def arm_runs(name: str, n: int) -> list[list[int]]:
    return rx.predictions_by_run(pd.read_csv(rx.TABLES / f"llm_{name}.csv"), n)


def group_table(lines: pd.DataFrame, runs: dict, y: np.ndarray) -> pd.DataFrame:
    rows = []
    groups = [("all", np.ones(len(y), bool))] + \
             [(g, (lines["line_type"] == g).to_numpy()) for g in ("none", "confounded", "holds")]
    for g, mask in groups:
        if not mask.any():
            rows.append({"line_type": g, "rules": 0})
            continue
        row = {"line_type": g, "rules": int(mask.sum()),
               "true_anomaly_pct": 100 * float(np.mean(y[mask] != 0))}
        for arm, rr in runs.items():
            m = np.array(rr)[:, mask]                     # runs x rules in group
            row[f"{arm}_flag_pct"] = 100 * float(np.mean(m != 0))
            met = [ev.paper_metrics(list(y[mask]), list(p)) for p in m]
            for k in ("accuracy", "far", "mar"):
                row[f"{arm}_{k}"] = 100 * float(np.nanmean([x[k] for x in met]))
        rows.append(row)
    return pd.DataFrame(rows)


def consistency_test(runs_a, runs_b, name_a, name_b, n_boot=2000, seed=42) -> dict:
    a, b = np.array(runs_a), np.array(runs_b)
    agree_a = np.all(a == a[0], axis=0)
    agree_b = np.all(b == b[0], axis=0)
    a_only, b_only = int(np.sum(agree_a & ~agree_b)), int(np.sum(~agree_a & agree_b))
    k_a = ev.run_agreement(a)["fleiss_kappa"]
    k_b = ev.run_agreement(b)["fleiss_kappa"]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, a.shape[1], a.shape[1])
        d = ev.run_agreement(b[:, i])["fleiss_kappa"] - ev.run_agreement(a[:, i])["fleiss_kappa"]
        if not np.isnan(d):
            diffs.append(d)
    diffs = np.array(diffs)
    return {"a": name_a, "b": name_b, "runs_a": a.shape[0], "runs_b": b.shape[0],
            "all_agree_a": float(agree_a.mean()), "all_agree_b": float(agree_b.mean()),
            "a_only_agree": a_only, "b_only_agree": b_only,
            "mcnemar_p": ev._binom_two_sided(b_only, a_only + b_only),
            "kappa_a": k_a, "kappa_b": k_b, "kappa_diff": k_b - k_a,
            "kappa_ci_low": float(np.percentile(diffs, 2.5)),
            "kappa_ci_high": float(np.percentile(diffs, 97.5)),
            "kappa_p": float(np.mean(diffs <= 0))}


def main():
    s, specs = rx.settings(), rx.load_specs()
    rules = rx.evaluation_set(s, specs)
    y = np.array([r["label"] for r in rules])
    n = len(rules)
    print(f"evaluation set: {n} rules")

    lines = rule_lines(rules, s, specs)
    print("\nline received by each rule:", lines["line_type"].value_counts().to_dict())

    runs = {arm: arm_runs(arm, n) for arm in ("paper_rag", "confounder")}
    table = group_table(lines, runs, y)
    table.to_csv(rx.TABLES / "confounder_by_line.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nper line type (percent; flag = share of answers saying anomaly):")
    print(table.round(1).to_string(index=False))

    tests = [consistency_test(runs["paper_rag"], runs["confounder"], "paper_rag", "confounder")]
    vote_runs, full_runs = arm_runs("vote", n), arm_runs("full", n)
    tests.append(consistency_test(vote_runs, full_runs, "vote", "full"))
    ct = pd.DataFrame(tests)
    ct.to_csv(rx.TABLES / "consistency_test.csv", index=False)
    print("\nconsistency (same rules, same number of runs within each pair):")
    for t in tests:
        print(f"  {t['b']} vs {t['a']}: all-agree {100*t['all_agree_a']:.1f}% -> {100*t['all_agree_b']:.1f}% "
              f"(McNemar p = {t['mcnemar_p']:.4f}); Fleiss kappa {t['kappa_a']:.3f} -> {t['kappa_b']:.3f}, "
              f"diff {t['kappa_diff']:+.3f} 95% CI [{t['kappa_ci_low']:+.3f}, {t['kappa_ci_high']:+.3f}], "
              f"p = {t['kappa_p']:.4f}")
    print("\nsaved results/tables/confounder_lines.csv, confounder_by_line.csv, consistency_test.csv")


if __name__ == "__main__":
    main()
