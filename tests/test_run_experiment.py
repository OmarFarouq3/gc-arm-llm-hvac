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
    s2 = dict(s, plant_context={v: lines + ["one more fact"] for v, lines in s["plant_context"].items()})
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


# ---------------------------------------------------------------------------
# Prompt versions, residual arm, fresh test sample, pre-registered verdict
# ---------------------------------------------------------------------------

def test_arm_versions_and_version_in_fingerprint(tables):
    s = rx.settings()
    assert s["prompt_version"] == "paper"
    assert rx.arm_version("paper_rag", s) == "paper" and rx.arm_version("residual", s) == "paper"
    assert rx.arm_version("paper_rag_fixedkb", s) == "fixed"
    a = rx.plan_arm("paper_norag", RULES, s, specs={})
    b = rx.plan_arm("paper_norag", RULES, dict(s, prompt_version="fixed"), specs={})
    assert a["version"] == "paper" and b["version"] == "fixed"
    assert a["fingerprint"] != b["fingerprint"]
    user = a["prompts"][0][0][1]["content"]
    assert "0 Invalid rules" in user and s["plant_context"]["paper"][0] in user
    assert s["plant_context"]["fixed"][0] not in user        # layout line is fixed-only


def test_fixedkb_arm_has_its_own_table_and_version(tables, monkeypatch):
    from src import rag
    asked = []
    monkeypatch.setattr(rag, "retrieve", lambda text, k=None, version=None: asked.append(version) or [])
    s = rx.settings()
    fixed = rx.plan_arm("paper_rag_fixedkb", RULES, s, specs={})
    paper = rx.plan_arm("paper_rag", RULES, s, specs={})
    assert fixed["path"].name == "llm_paper_rag_fixedkb.csv" and paper["path"].name == "llm_paper_rag.csv"
    assert asked == ["fixed", "fixed", "paper", "paper"]
    assert "Categories:" in fixed["prompts"][0][0][1]["content"]
    assert "Categories:" not in paper["prompts"][0][0][1]["content"]
    rx.run_arm(fixed)
    assert rx.plan_arm("paper_rag", RULES, s, specs={})["status"] == "new"   # not mixed up


def test_residual_arm_adds_lines_after_plant_context(tables, monkeypatch):
    def fake_lines(rule, s, specs):
        return ["Control check: test line."]
    monkeypatch.setattr(rx, "residual_lines", fake_lines)
    s = rx.settings()
    fn = rx.make_extra_lines(rx.ARMS["residual"], s, specs={}, version="paper")
    lines = fn(RULES[0])
    assert lines == s["plant_context"]["paper"] + ["Control check: test line."]
    # paper_rag gets the same lines without the residual one
    assert rx.make_extra_lines(rx.ARMS["paper_rag"], s, specs={}, version="paper")(RULES[0]) == \
        s["plant_context"]["paper"]


def _write_rules(folder, keys):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"rule_id": i, "file": f, "antecedent": a, "consequent": c}
                  for i, (f, a, c) in enumerate(keys)]).to_csv(folder / "experiment_rules.csv", index=False)


def test_fresh_sample_excludes_dev_and_earlier_test_rules(tmp_path):
    _write_rules(tmp_path, [("f1", "A=1", "B=1")])
    _write_rules(tmp_path / "test_seed43", [("f1", "A=2", "B=2")])
    _write_rules(tmp_path / "test_seed44", [("f1", "A=3", "B=3")])     # the run itself: not excluded
    used = rx.used_rule_keys(44, tmp_path)
    assert set(used) == {"dev (seed 42)", "test_seed43"}
    assert set().union(*used.values()) == {("f1", "A=1", "B=1"), ("f1", "A=2", "B=2")}
    assert ("f1", "A=3", "B=3") in set().union(*rx.used_rule_keys(45, tmp_path).values())


def test_evaluation_set_respects_exclusions(monkeypatch):
    pool = [{"antecedent": [f"A={k}"], "consequent": ["B=1"], "label": k % 2 * 2} for k in range(30)]
    monkeypatch.setattr(rx.lb, "FAULT_FILES", {"fault": "f1"})
    monkeypatch.setattr(rx, "labelled_rules", lambda fault, stem, specs: pool)
    excl = {rx._rule_key("f1", [f"A={k}"], ["B=1"]) for k in range(20)}
    s = dict(rx.settings(), max_rules_per_file=40, exclude_keys=excl, seed=44)
    picked = rx.evaluation_set(s, specs={})
    assert len(picked) == 10 and all(int(r["antecedent"][0][2:]) >= 20 for r in picked)


def _sig(far_p, f1_p, mar_p_worse):
    return pd.DataFrame([{"a": "paper_rag", "b": "residual", "far_diff": -0.1, "far_p": far_p,
                          "mar_diff": 0.02, "mar_p_worse": mar_p_worse, "macro_f1_diff": 0.05,
                          "macro_f1_p": f1_p}])


@pytest.mark.parametrize("far_p,f1_p,mar_pw,success", [
    (0.01, 0.50, 0.40, True),      # FAR lower (Holm 0.02), MAR not worse
    (0.01, 0.50, 0.01, False),     # FAR lower but MAR significantly higher
    (0.50, 0.02, 0.01, True),      # macro-F1 higher counts on its own (Holm 0.04)
    (0.50, 0.50, 0.50, False),
])
def test_prereg_verdict(far_p, f1_p, mar_pw, success):
    v = rx.prereg_verdict(_sig(far_p, f1_p, mar_pw))
    assert v["success"] is success


def test_prereg_verdict_holm_is_applied():
    v = rx.prereg_verdict(_sig(0.03, 0.04, 0.50))      # both < 0.05 raw, but Holm -> 0.06, 0.06
    assert v["far_p_holm"] == pytest.approx(0.06) and v["macro_f1_p_holm"] == pytest.approx(0.06)
    assert v["success"] is False
    assert "NO SIGNIFICANT IMPROVEMENT" in rx.format_verdict(v)
    assert rx.prereg_verdict(_sig(0.01, 0.5, 0.5), arm="other")["available"] is False
