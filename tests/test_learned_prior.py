"""Learned prior (src/learned_prior.py) and its arms in src/run_experiment.py. No LLM calls."""
import numpy as np
import pandas as pd
import pytest

from src import learned_prior as lp
from src import run_experiment as rx


def rule(a, c, label, file, supp=0.05, conf=0.6, lift=2.0, **extra):
    return {"antecedent": [a], "consequent": [c], "support": supp, "confidence": conf,
            "lift": lift, "label": label, "file": file, **extra}


def synthetic_pool(n=60):
    """In every file, rules with item X=hi are anomalies and rules with Y=lo are normal."""
    rng = np.random.default_rng(0)
    pool = []
    for f in ("f1", "f2", "f3"):
        for k in range(n):
            bad = k % 2 == 0
            pool.append(rule("X=hi" if bad else "Y=lo", f"Z_{k % 3 + 1}=[{k},{k + 1})", 2 if bad else 0, f,
                             conf=float(rng.uniform(0.3, 1))))
    return pool


# ---------------------------------------------------------------------------
# Features and model
# ---------------------------------------------------------------------------

def test_tokens_cover_side_variable_set_and_bin():
    t = lp.tokens({"antecedent": ["CHL_COP_1=<1.7"], "consequent": ("CT_FAN_SPD_2=>=0.9",)}).split()
    assert {"AV_CHL_COP_1", "V_CHL_COP_1", "B_CHL_COP", "I_CHL_COP_1=<1.7",
            "CV_CT_FAN_SPD_2", "B_CT_FAN_SPD", "I_CT_FAN_SPD_2=>=0.9"} <= set(t)


def test_leave_one_fault_out_never_trains_on_its_file():
    pool = synthetic_pool()
    models = lp.fit_leave_one_fault_out(pool)
    assert set(models) == {"f1", "f2", "f3"}
    for f, m in models.items():
        assert m.held_out == f and m.n_train == sum(r["file"] != f for r in pool)


def test_prior_learns_across_files_and_ignores_metadata():
    pool = synthetic_pool()
    models = lp.fit_leave_one_fault_out(pool)
    new = [rule("X=hi", "Z_1=[0,1)", 0, "f1"), rule("Y=lo", "Z_1=[0,1)", 2, "f1")]
    p = lp.priors(new, models)
    assert p[0] > 0.7 and p[1] < 0.3                  # label of the rule itself is not used
    noisy = [dict(r, supp_0=0.9, conf_0=0.1, delta=0.5, status="anomaly", fault="x") for r in new]
    assert np.allclose(lp.priors(noisy, models), p)


def test_priors_need_a_model_for_the_file():
    models = lp.fit_leave_one_fault_out(synthetic_pool())
    with pytest.raises(KeyError):
        lp.priors([rule("X=hi", "Z_1=[0,1)", 0, "unknown")], models)


@pytest.mark.parametrize("p,text", [(0.01, "under 5%"), (0.42, "about 40%"), (0.99, "over 95%")])
def test_context_line(p, text):
    line = lp.context_line(p, 0.187)
    assert line == (f"Learned prior: among similar rules from other known fault cases, {text} "
                    "were anomalies (base rate 19%).")


# ---------------------------------------------------------------------------
# Variant (b) and the choice rules
# ---------------------------------------------------------------------------

def test_filter_only_drops_anomaly_answers_below_threshold():
    runs = [[2, 3, 0, 2], [0, 3, 2, 2]]
    prior = np.array([0.05, 0.5, 0.01, 0.2])
    assert lp.apply_filter(runs, prior, 0.0) == runs
    assert lp.apply_filter(runs, prior, 0.1) == [[0, 3, 0, 2], [0, 3, 0, 2]]
    assert lp.apply_filter(runs, prior, 1.0) == [[0, 0, 0, 0], [0, 0, 0, 0]]


def test_threshold_choice_highest_macro_f1_ties_smaller():
    table = pd.DataFrame({"threshold": [0.0, 0.05, 0.1, 0.15], "macro_f1": [0.3, 0.4, 0.4, 0.35]})
    assert lp.choose_threshold(table) == 0.05
    assert lp.choose_threshold(pd.DataFrame({"threshold": [0.0, 0.1], "macro_f1": [0.5, 0.4]})) == 0.0


def test_threshold_table_row_zero_is_the_source():
    y = [0, 2, 0, 3]
    runs = [[2, 2, 0, 3], [0, 2, 2, 3]]
    table = lp.threshold_table(y, runs, np.array([0.01, 0.9, 0.02, 0.8]), grid=(0.5,))
    assert list(table["threshold"]) == [0.0, 0.5]
    assert table.loc[0, "answers_dropped_per_run"] == 0 and table.loc[1, "far"] == 0.0
    assert table.loc[1, "accuracy"] == 1.0


@pytest.mark.parametrize("ctx,flt,choice", [
    ((True, 0.30), (False, 0.40), "context"),     # only one meets the criterion
    ((False, 0.40), (True, 0.30), "filter"),
    ((True, 0.40), (True, 0.30), "context"),      # both: higher macro-F1
    ((False, 0.302), (False, 0.30), "filter"),    # neither, tie -> filter
])
def test_variant_choice(ctx, flt, choice):
    dev = {"context": {"success": ctx[0], "macro_f1": ctx[1]}, "filter": {"success": flt[0], "macro_f1": flt[1]}}
    assert lp.choose_variant(dev) == choice


# ---------------------------------------------------------------------------
# Arms in run_experiment
# ---------------------------------------------------------------------------

def test_alias_needs_a_chosen_variant():
    s = rx.settings()
    with pytest.raises(SystemExit):
        rx.resolve_arms(["paper_rag", "learned_prior"], dict(s, prior_variant=None))
    assert rx.resolve_arms(["paper_norag", "paper_rag", "learned_prior"], dict(s, prior_variant="context")) == \
        ["paper_norag", "paper_rag", "prior_context"]
    # the filter needs paper_rag's answers first
    assert rx.resolve_arms(["learned_prior"], dict(s, prior_variant="filter")) == ["paper_rag", "prior_filter"]
    assert rx.resolve_arms(["prior_filter", "paper_rag"], s) == ["paper_rag", "prior_filter"]


def test_filter_arm_table():
    src = pd.DataFrame({"rule_id": [0, 1, 0, 1], "run": [1, 1, 2, 2], "validity": [True, True, False, True],
                        "label": [2, 3, 2, 3], "failed": [False] * 4, "reason": ["r"] * 4})
    out = rx.filter_arm(src, np.array([0.05, 0.9]), 0.1, "abc")
    assert out["label"].tolist() == [0, 3, 2, 3]            # rule 0 run 2 was already normal (validity False)
    assert out["validity"].tolist() == [False, True, False, True]
    assert out["reason"].iloc[0].startswith("[dropped by learned prior]")
    assert set(out["fingerprint"]) == {"abc|prior_filter@0.1"}
    assert src["label"].tolist() == [2, 3, 2, 3]            # source untouched


def test_filter_threshold_must_be_fixed_before_a_test(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "TABLES", tmp_path)
    s = dict(rx.settings(), prior_threshold=None)
    src = pd.DataFrame({"rule_id": [0, 1], "run": [1, 1], "validity": [True, True], "label": [2, 2],
                        "failed": [False, False]})
    with pytest.raises(SystemExit):
        rx.prior_threshold(s, [0, 2], src, np.array([0.1, 0.9]), dev=False)
    assert rx.prior_threshold(dict(s, prior_threshold=0.3), [0, 2], src, np.array([0.1, 0.9]), dev=False) == 0.3
    t = rx.prior_threshold(s, [0, 2], src, np.array([0.1, 0.9]), dev=True)
    assert t == 0.15 and (tmp_path / "prior_threshold_dev.csv").exists()


def test_context_arm_adds_the_prior_line_last(monkeypatch):
    s = rx.settings()
    monkeypatch.setattr(rx, "prior_line", lambda r, s, specs: "PRIOR")
    lines = rx.make_extra_lines(rx.ARMS["prior_context"], s, specs={})({"file": "f1"})
    assert lines == s["plant_context"][s["prompt_version"]] + ["PRIOR"]


def _write_rules(folder, keys):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"rule_id": i, "file": f, "antecedent": a, "consequent": c}
                  for i, (f, a, c) in enumerate(keys)]).to_csv(folder / "experiment_rules.csv", index=False)


def test_training_pool_excludes_dev_saved_and_unsaved_test_samples(tmp_path, monkeypatch):
    pool = [{"antecedent": [f"A={k}"], "consequent": ["B=1"], "support": 0.1, "confidence": 0.5,
             "lift": 1.0, "label": 2 if k % 3 == 0 else 0} for k in range(60)]
    monkeypatch.setattr(rx.lb, "FAULT_FILES", {"fault": "f1"})
    monkeypatch.setattr(rx, "labelled_rules", lambda fault, stem, specs: pool)
    tables = tmp_path / "results" / "tables"
    _write_rules(tables, [("f1", "A=0", "B=1")])                          # dev
    _write_rules(tables / "test_seed43", [("f1", "A=1", "B=1")])          # saved test sample
    (tables / "test_seed44" / "dry_run").mkdir(parents=True)              # 44: folder, no rules yet
    s = dict(rx.settings(), max_rules_per_file=5, min_anomaly_per_file=1, prior_exclude_seeds=[43, 44])
    excluded = rx.prior_excluded_keys(s, specs={}, tables=tables)
    assert excluded["dev (seed 42)"] == {("f1", "A=0", "B=1")}
    assert excluded["test_seed43"] == {("f1", "A=1", "B=1")}
    draw44 = rx.drawn_sample_keys(44, s, {}, tables)
    assert excluded["test_seed44"] == draw44 and len(draw44) == 5           # drawn in memory
    assert not draw44 & (excluded["dev (seed 42)"] | excluded["test_seed43"])
    # the in-memory draw is the one `--seed 44` will draw (same exclusions, same seed)
    used = rx.used_rule_keys(44, tables)
    run44 = rx.evaluation_set(dict(s, seed=44, exclude_keys=set().union(*used.values())), {})
    assert {rx._rule_key(r["file"], r["antecedent"], r["consequent"]) for r in run44} == draw44
    train, counts = rx.prior_pool(s, specs={}, tables=tables)
    keys = {rx._rule_key(r["file"], r["antecedent"], r["consequent"]) for r in train}
    assert not keys & set().union(*excluded.values()) and len(train) == 60 - 7
    assert all("supp_0" not in r and "status" not in r for r in train)
    assert not (tables / "test_seed44" / "experiment_rules.csv").exists()   # nothing saved
