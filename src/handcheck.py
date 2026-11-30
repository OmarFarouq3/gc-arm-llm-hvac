"""Hand check of the automatic ground-truth labels (report/labelling_scheme.md).

Why: our "true" labels come from src/labels.py, not from experts as in the paper. If they
are wrong, every accuracy number is meaningless. Two team members label a random sample
of rules BLIND and we measure how often they agree with the automatic labels.

Steps
1. python -m src.run_experiment --export-handcheck
      -> results/tables/handcheck_sheet.csv (no labels) + handcheck_key.csv (do not open)
2. Each person copies the sheet to results/tables/handcheck_<name>.csv and fills
   `your_label` ALONE, without looking at the key, the LLM answers or each other:
      0 = normal: the rule is ordinary plant behaviour, not caused by the fault
          (it holds about as well with and without the fault)
      2 = operational fault evidence (sensor bias, stuck valve, bad PI control)
      3 = degradation fault evidence (fouling)
      ?  = cannot decide (left out of the scores, counted separately)
   Ask: knowing which fault is in this file, does this rule show the fault?
   Compare the fault vs fault-free support/confidence and think about which variables
   the fault physically affects.
3. python -m src.handcheck results/tables/handcheck_omar.csv results/tables/handcheck_<other>.csv
      -> agreement with the automatic labels and between the two people,
         results/tables/handcheck_scores.csv and handcheck_disagreements.csv

Reported: agreement % and Cohen's kappa (agreement corrected for chance), 4-class and
binary (fault evidence yes/no). Rough reading of kappa: > 0.8 almost perfect,
0.6-0.8 substantial, 0.4-0.6 moderate.

Owner: Omar
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"


def cohen_kappa(a, b) -> float:
    """Cohen's kappa for two label lists of equal length."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    labels = np.union1d(a, b)
    p_o = float(np.mean(a == b))
    p_e = float(sum(np.mean(a == l) * np.mean(b == l) for l in labels))
    return 1.0 if np.isclose(p_e, 1.0) else (p_o - p_e) / (1 - p_e)


def agreement(a, b) -> dict:
    """Agreement and kappa, 4-class and binary (0 vs fault), on rules both labelled."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    ab, bb = a != 0, b != 0
    return {"n": int(len(a)),
            "agree": float(np.mean(a == b)) if len(a) else float("nan"),
            "kappa": cohen_kappa(a, b),
            "agree_binary": float(np.mean(ab == bb)) if len(a) else float("nan"),
            "kappa_binary": cohen_kappa(ab, bb)}


def read_labels(path) -> pd.Series:
    """your_label column as a Series indexed by id; '?' or blank -> NaN."""
    df = pd.read_csv(path)
    lab = pd.to_numeric(df["your_label"], errors="coerce")
    bad = lab.dropna()[~lab.dropna().isin([0, 1, 2, 3])]
    if len(bad):
        raise ValueError(f"{path}: labels must be 0-3 or '?', got {sorted(set(bad))}")
    return pd.Series(lab.values, index=df["id"].values, name=Path(path).stem.replace("handcheck_", ""))


def score(people: list[pd.Series], key: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    auto = pd.Series(key["auto_label"].values, index=key["id"].values, name="auto")
    rows = []
    for p in people:
        both = p.dropna().index.intersection(auto.dropna().index)
        rows.append({"compared": f"{p.name} vs auto", "undecided": int(p.isna().sum()),
                     **agreement(p[both], auto[both])})
    for p, q in combinations(people, 2):
        both = p.dropna().index.intersection(q.dropna().index)
        rows.append({"compared": f"{p.name} vs {q.name}", "undecided": None,
                     **agreement(p[both], q[both])})

    # Rules where anyone disagrees with the automatic label: read these, they show
    # where the labelling scheme and human judgement differ.
    table = key.set_index("id")[["fault", "status", "auto_label"]].copy()
    for p in people:
        table[p.name] = p
    humans = table[[p.name for p in people]]
    differs = humans.notna() & humans.ne(table["auto_label"], axis=0)
    return pd.DataFrame(rows), table[differs.any(axis=1)].reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheets", nargs="+", help="filled handcheck_<name>.csv files (one per person)")
    ap.add_argument("--key", default=str(TABLES / "handcheck_key.csv"))
    args = ap.parse_args(argv)

    key = pd.read_csv(args.key)
    people = [read_labels(f) for f in args.sheets]
    scores, disagree = score(people, key)

    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    print(f"\n{len(disagree)} of {len(key)} rules where someone disagrees with the automatic label")
    scores.to_csv(TABLES / "handcheck_scores.csv", index=False)
    disagree.merge(pd.read_csv(TABLES / "handcheck_sheet.csv")[["id", "antecedent", "consequent"]],
                   on="id", how="left").to_csv(TABLES / "handcheck_disagreements.csv", index=False)
    print("saved results/tables/handcheck_scores.csv and handcheck_disagreements.csv")


if __name__ == "__main__":
    main()
