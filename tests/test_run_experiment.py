"""Cache safety and significance table of src/run_experiment.py (no LLM calls)."""
import numpy as np
import pandas as pd
import pytest

from src import llm_diagnose as llm
from src import run_experiment as rx

RULES = [
    {"antecedent": ("CHL_CDDT_1=[7.5,8.1)",), "consequent": ("CHL_COOL_1=[129.7,191.1)",),
     "support": 0.02, "confidence": 0.85, "lift": 13.0, "file": "f1", "label": 2},
    {"antecedent": ("CT_FAN_SPD_1=>=0.9",), "consequent": ("CT_SW_TEMP_1=>=71.2",),
     "support": 0.15, "confidence": 0.79, "lift": 5.2, "file": "f2", "label": 0},
]


def _fake_answer(*a, **k):
    return {"validity": True, "label": 2, "reason": "", "failed": False, "error": "", "raw": "",
            "latency_s": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@pytest.fixture
def tables(monkeypatch, tmp_path):
    monkeypatch.setattr(rx, "TABLES", tmp_path)
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(llm, "classify_rule", _fake_answer)
    return tmp_path


def test_cache_new_then_cached_then_stale(tables):
    s = rx.settings()
    plan = rx.plan_arm("paper_norag", RULES, s, specs={})
    assert plan["status"] == "new"
    df = rx.run_arm(plan)
    assert set(df["fingerprint"]) == {plan["fingerprint"]}

    again = rx.plan_arm("paper_norag", RULES, s, specs={})
    assert again["status"] == "cached" and again["fingerprint"] == plan["fingerprint"]
    assert len(rx.run_arm(again)) == len(df)

    changed = [dict(RULES[0], confidence=0.5), RULES[1]]      # same count, different rules
    stale = rx.plan_arm("paper_norag", changed, s, specs={})
    assert stale["status"] == "stale"
    with pytest.raises(SystemExit, match="--force"):
        rx.run_arm(stale)
    assert rx.run_arm(stale, force=True)["fingerprint"].iloc[0] == stale["fingerprint"]


def test_table_without_fingerprint_is_stale(tables):
    pd.DataFrame({"rule_id": [0, 1], "run": [1, 1]}).to_csv(tables / "llm_paper_norag.csv", index=False)
    assert rx.plan_arm("paper_norag", RULES, rx.settings(), specs={})["status"] == "stale"


def test_settings_change_makes_cache_stale(tables):
    s = rx.settings()
    rx.run_arm(rx.plan_arm("paper_norag", RULES, s, specs={}))
    s2 = dict(s, plant_context=s["plant_context"] + ["one more fact"])
    assert rx.plan_arm("paper_norag", RULES, s2, specs={})["status"] == "stale"
    s3 = dict(s, runs=s["runs"] + 1)
    assert rx.plan_arm("paper_norag", RULES, s3, specs={})["status"] == "stale"


def test_prediction_runs_vote_vs_mean():
    df = pd.DataFrame({"rule_id": [0, 1] * 3, "run": [1, 1, 2, 2, 3, 3],
                       "validity": [True, False, True, True, False, False],
                       "label": [2, 0, 2, 3, 0, 0], "failed": [False] * 6})
    assert rx.prediction_runs("paper_rag", df, 2) == [[2, 0], [2, 3], [0, 0]]
    assert rx.prediction_runs("vote", df, 2) == [[2, 0]]


def test_significance_table_holm_family():
    rng = np.random.default_rng(0)
    y = list(rng.choice([0, 2, 3], 60))
    runs = lambda acc: [[t if rng.random() < acc else 0 for t in y] for _ in range(3)]
    arms = {"paper_norag": runs(0.4), "paper_rag": runs(0.5),
            "confounder": runs(0.6), "vote": [runs(0.7)[0]]}
    sig = rx.significance_table(arms, y, seed=1, n_boot=200)
    assert list(zip(sig.a, sig.b)) == [("paper_norag", "paper_rag"), ("paper_rag", "confounder"),
                                       ("paper_rag", "vote")]
    assert list(sig.runs_b) == [3, 3, 1]
    # paper_norag vs paper_rag is not in the Holm family
    assert sig.loc[0, "accuracy_p_holm"] == sig.loc[0, "accuracy_p"]
    fam = sig.iloc[1:]
    assert np.allclose(fam["accuracy_p_holm"], rx.ev.holm(fam["accuracy_p"].tolist()))
    assert (fam["accuracy_p_holm"] >= fam["accuracy_p"]).all()
    assert sig["mcnemar_p_runs"].str.count(";").tolist() == [2, 2, 2]
