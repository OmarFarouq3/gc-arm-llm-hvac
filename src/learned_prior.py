"""Learned prior: how often rules like this one were anomalies in OTHER known fault cases.

Final improvement attempt (report/preregistration.md, part B). A simple classifier is
trained only on labelled rules of the other fault files (leave-one-fault-out): the prior
of a rule mined from fault file F comes from a model fitted on the rules of the 7 other
files. It is used in one of two ways (the variant is chosen on the dev set, see
choose_variant):

  (a) "context": one extra context line for the LLM (paper prompt + RAG):
      "Among similar rules from other known fault cases, about X% were anomalies
       (base rate Y%)."
  (b) "filter":  no LLM change; paper_rag's answers are kept, but an anomaly answer is
      replaced by label 0 when the prior is below a threshold chosen on the dev set.

What the model may use (the same information the LLM sees):
  - the rule's items: variable per side, variable, variable without its set number
    (_1/_2/_3), and the full item with its bin, as binary tokens;
  - support, confidence, log(lift) and the number of items.
NOT used: supp_0 / conf_0 / delta / status (the label is computed from them), the fault
name, the file name or any file identity. The file only decides which leave-one-fault-out
model is applied (the one that never saw that file), it is not a feature.

Training pool: every labelled rule (label 0, 2 or 3; ambiguous rules have no label) of
the 8 fault files, EXCEPT the rules of the development sample (seed 42), of every test
sample already drawn (results/tables/test_seed*/) and of the pre-registered test draws
(config improvement.prior_exclude_seeds, drawn in memory if not saved yet). So no rule
that is ever scored is a training example. Target: anomaly (label > 0) vs normal.

Hyperparameters are FIXED, not tuned on the dev set: they are the settings of the
earlier ceiling analysis (logistic regression, L2, C = 0.5), which were set before any
prior was evaluated on the dev sample. The only quantity chosen on the dev set is the
variant (a/b) and, for (b), the threshold, by the pre-registered rules below.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

C = 0.5                 # fixed (ceiling analysis); not tuned on the dev set
MAX_ITER = 3000
THRESHOLD_GRID = tuple(round(x, 2) for x in np.arange(0.05, 0.951, 0.05))
VARIANTS = ("context", "filter")


# ---------------------------------------------------------------------------
# Features: only what the LLM sees
# ---------------------------------------------------------------------------

def _items(side) -> list[str]:
    if isinstance(side, str):
        return [s for s in side.split(" AND ") if s]
    return list(side)


def tokens(rule: dict) -> str:
    """Binary tokens of the rule's items (space separated)."""
    out = []
    for prefix, side in (("A", rule["antecedent"]), ("C", rule["consequent"])):
        for it in _items(side):
            var = it.split("=", 1)[0]
            base = re.sub(r"_\d$", "", var)
            out += [f"{prefix}V_{var}", f"V_{var}", f"B_{base}", f"I_{it}"]
    return " ".join(out)


def numbers(rule: dict) -> list[float]:
    n_items = len(_items(rule["antecedent"])) + len(_items(rule["consequent"]))
    return [float(rule["support"]), float(rule["confidence"]),
            math.log(max(float(rule["lift"]), 1e-9)), float(n_items)]


FEATURE_KEYS = ("antecedent", "consequent", "support", "confidence", "lift")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class PriorModel:
    held_out: str            # the fault file this model must be applied to (never trained on it)
    vectorizer: object
    clf: object
    base_rate: float         # anomaly share in its training rules
    n_train: int

    def _X(self, rules: list[dict]):
        from scipy.sparse import csr_matrix, hstack
        safe = [{k: r[k] for k in FEATURE_KEYS} for r in rules]     # nothing else can leak in
        return hstack([self.vectorizer.transform([tokens(r) for r in safe]),
                       csr_matrix(np.array([numbers(r) for r in safe], dtype=float))]).tocsr()

    def predict(self, rules: list[dict]) -> np.ndarray:
        if not rules:
            return np.array([])
        return self.clf.predict_proba(self._X(rules))[:, 1]


def fit(train: list[dict], held_out: str = "") -> PriorModel:
    """Fit on rules with a "label" (0 normal, >0 anomaly)."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    y = np.array([int(r["label"] > 0) for r in train])
    safe = [{k: r[k] for k in FEATURE_KEYS} for r in train]
    cv = CountVectorizer(token_pattern=r"\S+", binary=True, lowercase=False)
    X = hstack([cv.fit_transform([tokens(r) for r in safe]),
                csr_matrix(np.array([numbers(r) for r in safe], dtype=float))]).tocsr()
    clf = LogisticRegression(C=C, max_iter=MAX_ITER).fit(X, y)
    return PriorModel(held_out, cv, clf, float(y.mean()), len(y))


def fit_leave_one_fault_out(pool: list[dict]) -> dict[str, PriorModel]:
    """One model per fault file, trained on the pool rules of the OTHER files.
    pool: labelled rules with a "file" key."""
    files = sorted({r["file"] for r in pool})
    return {f: fit([r for r in pool if r["file"] != f], held_out=f) for f in files}


def priors(rules: list[dict], models: dict[str, PriorModel]) -> np.ndarray:
    """Prior anomaly probability of each rule, from the model that never saw its file."""
    out = np.full(len(rules), np.nan)
    for f, m in models.items():
        idx = [i for i, r in enumerate(rules) if r["file"] == f]
        if idx:
            out[idx] = m.predict([rules[i] for i in idx])
    if np.isnan(out).any():
        missing = sorted({rules[i]["file"] for i in np.flatnonzero(np.isnan(out))})
        raise KeyError(f"no leave-one-fault-out model for {missing}")
    return out


# ---------------------------------------------------------------------------
# Variant (a): context line
# ---------------------------------------------------------------------------

def _pct(p: float) -> str:
    v = int(round(p * 20)) * 5            # nearest 5%
    return "under 5%" if v == 0 else ("over 95%" if v == 100 else f"about {v}%")


def context_line(prior: float, base_rate: float) -> str:
    return (f"Learned prior: among similar rules from other known fault cases, {_pct(prior)} "
            f"were anomalies (base rate {base_rate * 100:.0f}%).")


# ---------------------------------------------------------------------------
# Variant (b): filter on paper_rag's answers
# ---------------------------------------------------------------------------

def apply_filter(runs: list[list[int]], prior: np.ndarray, threshold: float) -> list[list[int]]:
    """Anomaly answers (label > 0) become 0 where prior < threshold; nothing else changes."""
    low = np.asarray(prior) < threshold
    return [[0 if (p > 0 and low[i]) else p for i, p in enumerate(run)] for run in runs]


def threshold_table(y_true: list, runs: list[list[int]], prior: np.ndarray,
                    grid=THRESHOLD_GRID) -> pd.DataFrame:
    """Dev metrics (mean over runs) of the filter at every threshold; t = 0 is paper_rag."""
    from src import evaluate as ev
    rows = []
    for t in (0.0, *grid):
        res = ev.evaluate_runs(y_true, apply_filter(runs, prior, t))["summary"]
        changed = sum(int(a != b) for r0, r1 in zip(runs, apply_filter(runs, prior, t))
                      for a, b in zip(r0, r1)) / len(runs)
        rows.append({"threshold": t, "rules_below": int((np.asarray(prior) < t).sum()),
                     "answers_dropped_per_run": changed,
                     **{m: res[m]["mean"] for m in ("accuracy", "far", "mar", "macro_f1")}})
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame) -> float:
    """Pre-registered rule: the grid threshold with the highest dev macro-F1 (mean over
    runs); ties -> the smaller threshold (the smaller change). t = 0 (no filter) can win."""
    best = table["macro_f1"].max()
    return float(table.loc[np.isclose(table["macro_f1"], best), "threshold"].min())


def choose_variant(dev: dict) -> str:
    """Pre-registered choice between the variants on the dev set.

    dev: {"context": {"success": bool, "macro_f1": float}, "filter": {...}} where
    "success" is run_experiment.prereg_verdict of the variant vs paper_rag on the dev set
    and "macro_f1" its dev macro-F1 (mean over runs).
    1. If exactly one variant meets the pre-registered criterion on dev, take it.
    2. Otherwise take the higher dev macro-F1; a tie (|diff| < 0.005) -> "filter"
       (no LLM change, deterministic given paper_rag's answers).
    """
    ok = [v for v in VARIANTS if dev[v]["success"]]
    if len(ok) == 1:
        return ok[0]
    diff = dev["context"]["macro_f1"] - dev["filter"]["macro_f1"]
    return "context" if diff >= 0.005 else "filter"


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def auc_by_file(rules: list[dict], prior: np.ndarray) -> pd.DataFrame:
    """ROC AUC of the prior per fault file (anomaly vs normal), and pooled."""
    from sklearn.metrics import roc_auc_score
    df = pd.DataFrame({"file": [r["file"] for r in rules],
                       "y": [int(r["label"] > 0) for r in rules], "prior": prior})
    rows = []
    for f, g in df.groupby("file", sort=False):
        auc = roc_auc_score(g["y"], g["prior"]) if g["y"].nunique() == 2 else float("nan")
        rows.append({"file": f, "rules": len(g), "anomalies": int(g["y"].sum()), "auc": auc,
                     "mean_prior_anomaly": g.loc[g.y == 1, "prior"].mean(),
                     "mean_prior_normal": g.loc[g.y == 0, "prior"].mean()})
    rows.append({"file": "pooled", "rules": len(df), "anomalies": int(df["y"].sum()),
                 "auc": roc_auc_score(df["y"], df["prior"]),
                 "mean_prior_anomaly": df.loc[df.y == 1, "prior"].mean(),
                 "mean_prior_normal": df.loc[df.y == 0, "prior"].mean()})
    out = pd.DataFrame(rows)
    out.loc[len(out)] = {"file": "mean over files", "rules": len(df), "anomalies": int(df["y"].sum()),
                         "auc": out["auc"].iloc[:-1].mean(), "mean_prior_anomaly": np.nan,
                         "mean_prior_normal": np.nan}
    return out
