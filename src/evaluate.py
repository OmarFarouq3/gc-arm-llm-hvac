"""Evaluation metrics for the LLM rule diagnosis.

Paper (Deng et al., 2026, Section 4): accuracy, FAR, MAR and consistency.
    FAR = FP / (TP + FP)   (the paper's definition; this is 1 - precision)
    MAR = FN / (TP + FN)   (1 - recall)
Positive = anomaly rule (label 1, 2 or 3); negative = label 0.

Our additions: per-class precision/recall/F1, macro-F1, confusion matrix,
mean +/- std over runs, and run-to-run agreement (all-agree rate,
mean pairwise agreement, Fleiss' kappa).

Ground-truth labels come from report/labelling_scheme.md. Rules labelled
ambiguous (None or -1) are dropped before scoring.

Owner: Omar
"""

from itertools import combinations

import numpy as np

LABELS = (0, 1, 2, 3)
NAMES = {0: "normal", 1: "design", 2: "operational", 3: "degradation"}


# ---------------------------------------------------------------------------
# Turning LLM outputs into labels
# ---------------------------------------------------------------------------

def to_prediction(output):
    """Map one LLM output to a label 0-3.

    output: dict like {"validity": bool, "label": int, "reason": str},
            or None if the answer could not be parsed.

    Rules:
      - unparsable answer -> 0 (counted separately by count_failures)
      - validity false    -> 0, whatever the label says
      - otherwise         -> the label, if it is 0-3, else 0
    """
    if not isinstance(output, dict):
        return 0
    if not output.get("validity", False):
        return 0
    try:
        label = int(output.get("label", 0))
    except (TypeError, ValueError):
        return 0
    return label if label in LABELS else 0


def count_failures(outputs):
    """Number of outputs that were not a usable dict with a valid label."""
    bad = 0
    for o in outputs:
        if not isinstance(o, dict):
            bad += 1
            continue
        try:
            if int(o.get("label", -1)) not in LABELS:
                bad += 1
        except (TypeError, ValueError):
            bad += 1
    return bad


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(y_true, y_pred):
    """Drop rules whose ground truth is ambiguous (None or -1)."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} true vs {len(y_pred)} predicted")
    keep = [i for i, t in enumerate(y_true) if t is not None and t != -1]
    yt = np.array([int(y_true[i]) for i in keep], dtype=int)
    yp = np.array([int(y_pred[i]) for i in keep], dtype=int)
    return yt, yp


def _div(a, b):
    return float(a) / b if b else float("nan")


def confusion(y_true, y_pred, labels=LABELS):
    """Confusion matrix; rows = true label, columns = predicted label."""
    yt, yp = _clean(y_true, y_pred)
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(yt, yp):
        cm[idx[t], idx[p]] += 1
    return cm


# ---------------------------------------------------------------------------
# Paper metrics
# ---------------------------------------------------------------------------

def paper_metrics(y_true, y_pred):
    """Accuracy (4-class), FAR and MAR (anomaly vs normal), as in the paper."""
    yt, yp = _clean(y_true, y_pred)
    pos_t, pos_p = yt != 0, yp != 0
    tp = int(np.sum(pos_t & pos_p))
    fp = int(np.sum(~pos_t & pos_p))
    fn = int(np.sum(pos_t & ~pos_p))
    return {
        "n": int(len(yt)),
        "accuracy": _div(np.sum(yt == yp), len(yt)),
        "far": _div(fp, tp + fp),
        "mar": _div(fn, tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ---------------------------------------------------------------------------
# Our additions
# ---------------------------------------------------------------------------

def per_class_report(y_true, y_pred, labels=LABELS):
    """Precision, recall, F1 and support per class, plus macro-F1.

    Macro-F1 averages only over classes that occur in the ground truth,
    so the missing design class (1) does not count as a zero.
    """
    cm = confusion(y_true, y_pred, labels)
    report = {}
    f1s = []
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        precision = _div(tp, cm[:, i].sum())
        recall = _div(tp, cm[i, :].sum())
        if np.isnan(precision) or np.isnan(recall) or precision + recall == 0:
            f1 = 0.0 if cm[i, :].sum() else float("nan")
        else:
            f1 = 2 * precision * recall / (precision + recall)
        report[lab] = {
            "name": NAMES.get(lab, str(lab)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(cm[i, :].sum()),
        }
        if cm[i, :].sum() > 0:
            f1s.append(f1)
    report["macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    report["confusion"] = cm
    return report


def run_agreement(predictions_by_run, labels=LABELS):
    """How consistent the LLM is across repeated runs on the same rules.

    predictions_by_run: list of runs, each a list of labels (same rule order).

    Returns:
      all_agree      share of rules where every run gave the same label
                     (we use this as the paper's "consistency")
      mean_pairwise  average share of rules on which two runs agree
      fleiss_kappa   agreement corrected for chance
    """
    runs = [list(r) for r in predictions_by_run]
    if len(runs) < 2:
        raise ValueError("need at least 2 runs")
    n_rules = len(runs[0])
    if any(len(r) != n_rules for r in runs):
        raise ValueError("all runs must cover the same rules")
    m = np.array(runs, dtype=int)            # shape (runs, rules)
    n_raters = m.shape[0]

    all_agree = float(np.mean(np.all(m == m[0], axis=0)))
    pairwise = [np.mean(m[a] == m[b]) for a, b in combinations(range(n_raters), 2)]

    # Fleiss' kappa: counts[i, j] = how many runs gave rule i label j
    counts = np.stack([(m == lab).sum(axis=0) for lab in labels], axis=1)
    p_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = p_i.mean()
    p_j = counts.sum(axis=0) / (n_rules * n_raters)
    p_e = np.sum(p_j ** 2)
    kappa = 1.0 if np.isclose(p_e, 1.0) else float((p_bar - p_e) / (1 - p_e))

    return {
        "all_agree": all_agree,
        "mean_pairwise": float(np.mean(pairwise)),
        "fleiss_kappa": kappa,
    }


def evaluate_runs(y_true, predictions_by_run):
    """Score every run, then report mean and std like the paper (e.g. 89.08 +/- 1.70)."""
    per_run = []
    for preds in predictions_by_run:
        m = paper_metrics(y_true, preds)
        m["macro_f1"] = per_class_report(y_true, preds)["macro_f1"]
        per_run.append(m)

    summary = {}
    for key in ("accuracy", "far", "mar", "macro_f1"):
        values = np.array([r[key] for r in per_run], dtype=float)
        summary[key] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
        }

    # Agreement is measured on rules that have a ground-truth label.
    keep = [i for i, t in enumerate(y_true) if t is not None and t != -1]
    kept_runs = [[run[i] for i in keep] for run in predictions_by_run]
    agreement = run_agreement(kept_runs) if len(kept_runs) > 1 else None

    return {"per_run": per_run, "summary": summary, "agreement": agreement}


def format_summary(result):
    """One-line-per-metric text, percentages like the paper's tables."""
    lines = []
    for key, label in (("accuracy", "Accuracy"), ("far", "FAR"),
                       ("mar", "MAR"), ("macro_f1", "Macro-F1")):
        s = result["summary"][key]
        lines.append(f"{label:<9} {100 * s['mean']:6.2f} +/- {100 * s['std']:.2f} %")
    if result["agreement"]:
        a = result["agreement"]
        lines.append(f"{'Consist.':<9} {100 * a['all_agree']:6.2f} %  "
                     f"(pairwise {100 * a['mean_pairwise']:.2f} %, "
                     f"Fleiss kappa {a['fleiss_kappa']:.3f})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Significance: is arm B really better than arm A?
# ---------------------------------------------------------------------------
# Both arms diagnose the SAME rules, so the tests are paired (rule by rule).
# Dr. Zaher's condition was "show our results are better": these give the
# p-value and confidence interval for that claim.

from math import comb


def _binom_two_sided(k, n):
    """Exact two-sided binomial p-value for k successes out of n, p = 0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test on per-rule correctness (4-class label).

    Only the rules where the arms DISAGREE on correctness matter:
      a_only = A right, B wrong
      b_only = A wrong, B right
    If B is not really better, these two counts should be about equal.

    Returns dict with the counts, the p-value (two-sided, exact binomial)
    and which arm won more of the disagreements.
    """
    yt, pa = _clean(y_true, pred_a)
    _, pb = _clean(y_true, pred_b)
    ra, rb = pa == yt, pb == yt
    a_only = int(np.sum(ra & ~rb))
    b_only = int(np.sum(~ra & rb))
    winner = "B" if b_only > a_only else "A" if a_only > b_only else "tie"
    return {
        "n": int(len(yt)),
        "both_right": int(np.sum(ra & rb)),
        "both_wrong": int(np.sum(~ra & ~rb)),
        "a_only": a_only,
        "b_only": b_only,
        "p_value": _binom_two_sided(b_only, a_only + b_only),
        "winner": winner,
    }


def fast_metric(name, yt, yp):
    """accuracy / far / mar / macro_f1 for clean int arrays (labels 0-3), computed from a
    bincount confusion matrix. Same numbers as paper_metrics / per_class_report (tested),
    but fast enough for 10,000 bootstrap resamples x several runs."""
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4)
    n = cm.sum()
    if name == "accuracy":
        return np.trace(cm) / n if n else float("nan")
    tp = cm[1:, 1:].sum()            # true anomaly, predicted any anomaly
    fp = cm[0, 1:].sum()
    fn = cm[1:, 0].sum()
    if name == "far":
        return fp / (tp + fp) if tp + fp else float("nan")
    if name == "mar":
        return fn / (tp + fn) if tp + fn else float("nan")
    if name == "macro_f1":
        f1s = []
        for i in range(4):
            support = cm[i, :].sum()
            if not support:
                continue                 # class absent from the ground truth: not averaged
            col = cm[:, i].sum()
            tpi = cm[i, i]
            if not col or not tpi:
                f1s.append(0.0)
            else:
                prec, rec = tpi / col, tpi / support
                f1s.append(2 * prec * rec / (prec + rec))
        return float(np.mean(f1s)) if f1s else float("nan")
    raise ValueError(f"unknown metric {name}")


def _metric(name, yt, yp):
    return fast_metric(name, np.asarray(yt, dtype=int), np.asarray(yp, dtype=int))


def _mean_over_runs(name, yt, runs, idx=None):
    """Mean of the metric over runs (runs: 2-D int array runs x rules); NaN runs ignored."""
    vals = [fast_metric(name, yt if idx is None else yt[idx], r if idx is None else r[idx])
            for r in runs]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _clean_runs(y_true, runs):
    runs = [list(r) for r in runs]
    if not runs:
        raise ValueError("need at least one run")
    cleaned = [_clean(y_true, r) for r in runs]
    return cleaned[0][0], np.array([c[1] for c in cleaned], dtype=int)


def bootstrap_diff_runs(y_true, runs_a, runs_b, metric="accuracy",
                        n_boot=10000, seed=42, ci=0.95):
    """Paired bootstrap of metric(B) - metric(A), using ALL runs of each arm.

    runs_a / runs_b: list of runs, each one prediction per rule (same rule order).
    An arm's metric is the mean over its runs (as in the summary table), so an arm with
    3 runs is not judged on one lucky or unlucky run. A vote arm passes one run: its
    majority prediction. Each resample draws rules with replacement (the same rules for
    both arms and all runs). For far and mar LOWER is better, so a negative diff means
    B is better. p_value = share of resamples where B was not better (one-sided).
    p_worse = share of resamples where B was not worse (one-sided test that B is WORSE,
    e.g. "MAR significantly higher" in report/preregistration.md).
    """
    yt, ra = _clean_runs(y_true, runs_a)
    _, rb = _clean_runs(y_true, runs_b)
    rng = np.random.default_rng(seed)
    n = len(yt)
    observed = _mean_over_runs(metric, yt, rb) - _mean_over_runs(metric, yt, ra)

    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d = _mean_over_runs(metric, yt, rb, i) - _mean_over_runs(metric, yt, ra, i)
        if not np.isnan(d):
            diffs.append(d)
    diffs = np.array(diffs)
    if len(diffs) == 0:          # metric undefined (e.g. FAR when an arm never flags)
        lo = hi = p = p_worse = float("nan")
    else:
        lo, hi = np.percentile(diffs, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
        lower_is_better = metric in ("far", "mar")
        p = float(np.mean(diffs >= 0 if lower_is_better else diffs <= 0))
        p_worse = float(np.mean(diffs <= 0 if lower_is_better else diffs >= 0))
    return {
        "metric": metric,
        "diff": float(observed),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": p,
        "p_worse": p_worse,
        "n_boot": int(len(diffs)),
        "runs_a": int(len(ra)),
        "runs_b": int(len(rb)),
    }


def bootstrap_diff(y_true, pred_a, pred_b, metric="accuracy",
                   n_boot=10000, seed=42, ci=0.95):
    """Paired bootstrap of metric(B) - metric(A) for ONE prediction per arm
    (bootstrap_diff_runs with a single run each)."""
    return bootstrap_diff_runs(y_true, [pred_a], [pred_b], metric, n_boot, seed, ci)


def compare_arms_runs(y_true, runs_a, runs_b, name_a="A", name_b="B", n_boot=10000, seed=42):
    """Arm B vs arm A using all runs.

    Primary: paired bootstrap (bootstrap_diff_runs) for accuracy, FAR, MAR, macro-F1,
    each arm's metric = mean over its runs.
    Secondary: exact McNemar on per-rule correctness, once per run pairing (run i of A
    with run i of B; an arm with one prediction, e.g. a vote arm, is paired with every
    run of the other). "mcnemar" holds the counts and p-value of each pairing, plus
    "p_values" (list) and "p_median".
    """
    runs_a, runs_b = [list(r) for r in runs_a], [list(r) for r in runs_b]
    k = max(len(runs_a), len(runs_b))
    pairs = [mcnemar(y_true, runs_a[i % len(runs_a)], runs_b[i % len(runs_b)]) for i in range(k)]
    p_values = [m["p_value"] for m in pairs]
    mc = {
        "n": pairs[0]["n"],
        "pairs": pairs,
        "p_values": p_values,
        "p_median": float(np.median(p_values)),
        "a_only": float(np.mean([m["a_only"] for m in pairs])),
        "b_only": float(np.mean([m["b_only"] for m in pairs])),
        # p of the first pairing; kept so code that reads c["mcnemar"]["p_value"] still works
        "p_value": p_values[0],
    }
    out = {"a": name_a, "b": name_b, "runs_a": len(runs_a), "runs_b": len(runs_b), "mcnemar": mc}
    for m in ("accuracy", "far", "mar", "macro_f1"):
        out[m] = bootstrap_diff_runs(y_true, runs_a, runs_b, m, n_boot, seed)
    return out


def compare_arms(y_true, pred_a, pred_b, name_a="A", name_b="B", n_boot=10000, seed=42):
    """McNemar on accuracy + bootstrap CIs for accuracy, FAR, MAR, macro-F1,
    for ONE prediction per arm. For arms with several runs use compare_arms_runs.
    """
    out = {"a": name_a, "b": name_b, "mcnemar": mcnemar(y_true, pred_a, pred_b)}
    for m in ("accuracy", "far", "mar", "macro_f1"):
        out[m] = bootstrap_diff(y_true, pred_a, pred_b, m, n_boot, seed)
    return out


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (same order as the input).

    Controls the family-wise error rate when several arms are compared with the same
    reference. NaN p-values are left as NaN and do not count towards the family size.
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    if m == 0:
        return out.tolist()
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def majority_labels(predictions_by_run):
    """Per-rule most common label across runs (ties -> smallest label)."""
    m = np.array(predictions_by_run, dtype=int)
    return [int(np.bincount(col, minlength=len(LABELS)).argmax()) for col in m.T]


def format_comparison(c):
    """Short text block for the report / console."""
    mc = c["mcnemar"]
    runs = f", runs {c['runs_a']} vs {c['runs_b']}" if "runs_a" in c else ""
    lines = [f"{c['b']} vs {c['a']}  (n = {mc['n']} rules{runs})"]
    if "p_values" in mc:
        lines.append(f"  McNemar per run (secondary): {c['b']} right only {mc['b_only']:.1f}, "
                     f"{c['a']} right only {mc['a_only']:.1f} (mean), p = "
                     + ", ".join(f"{p:.4f}" for p in mc["p_values"]))
    else:
        lines.append(f"  McNemar: {c['b']} right only {mc['b_only']}, {c['a']} right only "
                     f"{mc['a_only']}, p = {mc['p_value']:.4f}")
    for m, label in (("accuracy", "Accuracy"), ("far", "FAR"),
                     ("mar", "MAR"), ("macro_f1", "Macro-F1")):
        b = c[m]
        lines.append(f"  {label:<9} diff {100 * b['diff']:+6.2f} pp  "
                     f"95% CI [{100 * b['ci_low']:+.2f}, {100 * b['ci_high']:+.2f}]  "
                     f"p = {b['p_value']:.4f}")
    return "\n".join(lines)
