"""Tests for the significance functions in src/evaluate.py."""
import numpy as np
import pytest

from src import evaluate as ev


def test_mcnemar_counts_and_textbook_p():
    # 20 rules: both right 10, A only 1, B only 9  ->  exact p = 2*P(X<=1 | n=10) = 0.0215
    y = [2] * 20
    a = [2] * 10 + [2] * 1 + [0] * 9
    b = [2] * 10 + [0] * 1 + [2] * 9
    r = ev.mcnemar(y, a, b)
    assert (r["both_right"], r["a_only"], r["b_only"], r["both_wrong"]) == (10, 1, 9, 0)
    assert abs(r["p_value"] - 22 / 1024) < 1e-12
    assert r["winner"] == "B"


def test_mcnemar_identical_arms():
    y = [0, 2, 3, 0]
    r = ev.mcnemar(y, [0, 2, 0, 0], [0, 2, 0, 0])
    assert r["a_only"] == r["b_only"] == 0 and r["p_value"] == 1.0 and r["winner"] == "tie"


def test_ambiguous_rules_dropped():
    y = [2, None, -1, 0]
    r = ev.mcnemar(y, [2, 0, 0, 0], [0, 2, 2, 0])
    assert r["n"] == 2 and r["a_only"] == 1


def test_bootstrap_clear_improvement():
    rng = np.random.default_rng(0)
    y = list(rng.choice([0, 2, 3], 200))
    a = [t if rng.random() < 0.6 else 0 for t in y]   # ~60-70% accurate
    b = [t if rng.random() < 0.95 else 0 for t in y]  # ~95% accurate
    r = ev.bootstrap_diff(y, a, b, "accuracy", n_boot=500)
    assert r["diff"] > 0 and r["ci_low"] > 0 and r["p_value"] < 0.01


def test_bootstrap_no_difference():
    y = [0, 2, 3, 2, 0] * 20
    r = ev.bootstrap_diff(y, y, y, "accuracy", n_boot=200)
    assert r["diff"] == 0 and r["p_value"] == 1.0


def test_far_direction():
    # B removes false alarms -> FAR diff negative and p small
    y = [0] * 50 + [2] * 50
    a = [2] * 25 + [0] * 25 + [2] * 50   # 25 FP
    b = [0] * 50 + [2] * 50              # 0 FP
    r = ev.bootstrap_diff(y, a, b, "far", n_boot=300)
    assert r["diff"] < 0 and r["p_value"] < 0.01


def test_majority_and_compare():
    runs = [[0, 2, 3], [0, 2, 0], [2, 2, 3]]
    assert ev.majority_labels(runs) == [0, 2, 3]
    c = ev.compare_arms([0, 2, 3], [0, 0, 0], [0, 2, 3], "paper", "full", n_boot=100)
    assert c["mcnemar"]["b_only"] == 2
    assert "full vs paper" in ev.format_comparison(c)


# ---------------------------------------------------------------------------
# Fast metrics, all-runs bootstrap, Holm
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(20))
def test_fast_metric_matches_slow_metrics(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    y = rng.choice([0, 2, 3] if seed % 2 else [0, 1, 2, 3], n)
    p = rng.choice([0, 0, 2, 3] if seed % 3 else [0], n)
    slow = ev.paper_metrics(list(y), list(p))
    slow["macro_f1"] = ev.per_class_report(list(y), list(p))["macro_f1"]
    for m in ("accuracy", "far", "mar", "macro_f1"):
        fast = ev.fast_metric(m, y.astype(int), p.astype(int))
        assert (np.isnan(fast) and np.isnan(slow[m])) or abs(fast - slow[m]) < 1e-12, m


def test_bootstrap_runs_single_run_equals_bootstrap_diff():
    rng = np.random.default_rng(1)
    y = list(rng.choice([0, 2, 3], 80))
    a = list(rng.choice([0, 2], 80))
    b = list(rng.choice([0, 2, 3], 80))
    r1 = ev.bootstrap_diff(y, a, b, "macro_f1", n_boot=300, seed=7)
    r2 = ev.bootstrap_diff_runs(y, [a], [b], "macro_f1", n_boot=300, seed=7)
    assert r1["diff"] == r2["diff"] and r1["ci_low"] == r2["ci_low"] and r1["p_value"] == r2["p_value"]


def test_bootstrap_runs_uses_mean_over_runs():
    # A: run 1 perfect, runs 2-3 all wrong -> mean accuracy 1/3, not run 1's 1.0
    y = [2, 0] * 30
    wrong = [0 if t else 2 for t in y]
    b = list(y)
    r = ev.bootstrap_diff_runs(y, [list(y), wrong, wrong], [b], "accuracy", n_boot=200)
    assert abs(r["diff"] - (1.0 - 1 / 3)) < 1e-12
    assert r["runs_a"] == 3 and r["runs_b"] == 1 and r["p_value"] < 0.01


def test_compare_arms_runs_mcnemar_per_run():
    y = [2, 0, 2, 0, 3]
    runs_a = [[2, 0, 0, 0, 3], [0, 0, 2, 0, 3], [2, 2, 2, 0, 0]]
    vote_b = [[2, 0, 2, 0, 3]]
    c = ev.compare_arms_runs(y, runs_a, vote_b, "paper_rag", "vote", n_boot=50)
    assert len(c["mcnemar"]["p_values"]) == 3          # vote paired with each run of A
    assert c["mcnemar"]["b_only"] == pytest.approx((1 + 1 + 2) / 3)
    assert "runs 3 vs 1" in ev.format_comparison(c)


def test_holm_textbook():
    # p = 0.01, 0.04, 0.03 -> sorted 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert ev.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_nan_and_cap():
    out = ev.holm([0.5, float("nan"), 0.6])
    assert out[0] == pytest.approx(1.0) and np.isnan(out[1]) and out[2] == pytest.approx(1.0)
    assert ev.holm([0.2]) == pytest.approx([0.2])
    assert ev.holm([]) == []
