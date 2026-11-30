"""Tests for the significance functions in src/evaluate.py."""
import numpy as np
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
