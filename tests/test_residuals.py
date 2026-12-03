"""Control-law residual evidence (src/residuals.py) on small synthetic plants."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import residuals as rs

ROOT = Path(__file__).resolve().parents[1]
N = 400


def plant(seed=0, sw_offset=0.0, cop_drop=0.0, chiller2=False):
    """One chiller running (chiller 2 optional); set-point tracking within ~0.1 F;
    COP = 2 + load/1000 (+ noise)."""
    rng = np.random.default_rng(seed)
    spt = rng.uniform(44, 54, N)
    load = rng.uniform(60, 400, N)
    wb = rng.uniform(30, 75, N)
    d = pd.DataFrame({
        "CHL_STA_1": 1.0, "CHL_STA_2": float(chiller2), "CHL_STA_3": 0.0,
        "CWL_PRI_SW_TEMPSPT": spt,
        "CHL_SW_TEMP_1": spt + rng.normal(0, 0.05, N) + sw_offset,
        "CHL_SW_TEMP_2": spt + rng.normal(0, 0.05, N),
        "CHL_COOL_1": load, "OA_TEMP_WB": wb, "OA_TEMP": wb + 5,
        "CHL_COP_1": 2 + load / 1000 + rng.normal(0, 0.02, N) - cop_drop,
    })
    return d


def tx_for(df, items_by_row):
    return [frozenset(items_by_row(i)) for i in range(len(df))]


# A rule about chiller 1 through its load: the set-point and COP checks of chiller 1 apply
# (load is only a conditioning variable of the COP check, so the guard does not drop it).
RULE = {"antecedent": ["CHL_COOL_1=hi"], "consequent": ["OA_TEMP=warm"]}


def every_row(i):
    return {"CHL_COOL_1=hi", "OA_TEMP=warm"}


@pytest.fixture(scope="module")
def reference():
    return rs.fit_reference(plant(seed=1))


# ---------------------------------------------------------------------------
# Relevance: equipment in the rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("var,groups", [
    ("CHL_COP_2", {("chiller", 2)}), ("CT_FAN_SPD_3", {("tower", 3)}),
    ("CT_SW_TEMPSPT", {("tower", "*")}), ("CWL_PRI_SW_TEMPSPT", {("primary", None)}),
    ("CWL_SEC_DP", {("secondary", None)}), ("CDWL_RW_TEMP", {("condenser", None)}),
    ("TWV_CTRL", {("condenser", None)}), ("PLANT_COP", {("plant", None)}),
    ("OA_TEMP", set()), ("OA_TEMP_WB", set()),
])
def test_variable_groups(var, groups):
    assert rs.variable_groups(var) == groups


def test_relevant_checks_follow_the_rule_equipment():
    ids = lambda rule: [(c.id, i) for c, i in rs.relevant_checks(rule)]
    chiller1 = ids({"antecedent": ["CHL_CDDT_1=[7.5,8.1)"], "consequent": ["CHL_COOL_1=x"]})
    assert ("chiller_setpoint", 1) in chiller1 and ("chiller_cop", 1) in chiller1
    assert ("chw_mixing", None) in chiller1                       # chillers feed the primary mix
    assert not any(i in (2, 3) for _, i in chiller1)              # other sets not included
    assert not any(c.startswith("tower") for c, _ in chiller1)
    towers = ids({"antecedent": ["CT_SW_TEMPSPT=x"], "consequent": ["OA_TEMP_WB=y"]})
    assert {i for c, i in towers if c == "tower_approach"} == {1, 2, 3}     # set-point is shared
    assert ids({"antecedent": ["OA_TEMP=x"], "consequent": ["OA_TEMP_WB=y"]}) == []


def test_every_check_documents_its_source():
    src = rs.check_sources()
    assert len(src) == len(rs.CHECKS) and src["source"].str.len().min() > 20
    assert set(src["kind"]) == {"control", "consistency", "efficiency"}


# ---------------------------------------------------------------------------
# Computation on the rule's own rows
# ---------------------------------------------------------------------------

def test_rule_mask_needs_antecedent_and_consequent():
    tx = [frozenset({"A=1", "B=1"}), frozenset({"A=1"}), frozenset({"A=1", "B=1", "C=1"})]
    m = rs.rule_mask({"antecedent": ["A=1"], "consequent": ["B=1"]}, tx)
    assert m.tolist() == [True, False, True]


def test_setpoint_offset_is_reported_with_tolerance(reference):
    df = plant(seed=2, sw_offset=1.5)
    lines = rs.residual_lines(RULE, df, tx_for(df, every_row), reference)
    sp = [l for l in lines if "leaving chilled-water temperature" in l]
    assert len(sp) == 1
    assert sp[0].startswith("Control check: when this rule holds, chiller 1 leaving chilled-water "
                            "temperature is on average +1.50 F from the chilled-water set-point")
    assert "(normal for this plant: -0.20 to +0.20 F)" in sp[0]   # 0.2 F floor > fault-free spread
    assert sp[0].endswith("higher than normal.")


def test_only_rule_rows_are_used(reference):
    # offset only in the first half; the rule holds only in the second half -> normal
    df = plant(seed=3)
    df.loc[: N // 2 - 1, "CHL_SW_TEMP_1"] += 3.0
    tx = tx_for(df, lambda i: every_row(i) if i >= N // 2 else {"OA_TEMP=warm"})
    res = dict((c.id, r) for c, r in rs.residual_results(RULE, df, tx, reference))
    assert res["chiller_setpoint"]["verdict"] == "within the normal range"
    assert res["chiller_setpoint"]["n"] == N - N // 2


def test_efficiency_compared_at_comparable_load(reference):
    df = plant(seed=4, cop_drop=0.3)
    rule, tx = RULE, tx_for(df, every_row)
    res = dict((c.id, r) for c, r in rs.residual_results(rule, df, tx, reference))
    cop = res["chiller_cop"]
    assert cop["verdict"] == "lower than normal"
    assert cop["residual"] == pytest.approx(-0.3, abs=0.03)        # vs the reference at the same load
    assert cop["reference"] == pytest.approx(df["CHL_COP_1"].mean() + 0.3, abs=0.03)
    line = [l for l in rs.residual_lines(rule, df, tx, reference) if "COP" in l][0]
    assert line.startswith("Efficiency check: when this rule holds, chiller 1 COP averages ")
    assert "normally at comparable chiller load and wet-bulb temperature (difference -0.3" in line


def test_fault_free_rows_are_within_normal(reference):
    df = plant(seed=5)
    lines = rs.residual_lines(RULE, df, tx_for(df, every_row), reference)
    assert len(lines) == 2 and all(l.endswith("within the normal range.") for l in lines)


def test_unit_not_running_and_too_few_rows_say_nothing(reference):
    df = plant(seed=6)
    rule2 = {"antecedent": ["CHL_SW_TEMP_2=x"], "consequent": ["OA_TEMP=y"]}
    tx = tx_for(df, lambda i: {"CHL_SW_TEMP_2=x", "OA_TEMP=y"})
    assert not any("chiller 2" in l for l in rs.residual_lines(rule2, df, tx, reference))
    few = tx_for(df, lambda i: every_row(i) if i < 3 else set())
    assert rs.residual_lines(RULE, df, few, reference, min_rows=4) == []
    nothing = {"antecedent": ["OA_TEMP=x"], "consequent": ["OA_TEMP_WB=y"]}
    assert rs.residual_lines(nothing, df, tx_for(df, lambda i: {"OA_TEMP=x", "OA_TEMP_WB=y"}),
                             reference) == []


def test_at_most_max_lines_and_outside_first(reference):
    df = plant(seed=7, sw_offset=2.0)
    lines = rs.residual_lines(RULE, df, tx_for(df, every_row), reference, max_lines=1)
    assert len(lines) == 1 and "set-point" in lines[0] and "higher than normal" in lines[0]


def test_tautology_guard_drops_checks_on_constrained_variables(reference):
    # Rows selected by a low-COP item are low-COP rows even without any fault:
    # the COP check would only repeat the rule, so it is not computed.
    df = plant(seed=10)
    low = df["CHL_COP_1"] < df["CHL_COP_1"].quantile(0.3)
    rule = {"antecedent": ["CHL_COP_1=low"], "consequent": ["OA_TEMP=warm"]}
    tx = tx_for(df, lambda i: {"CHL_COP_1=low", "OA_TEMP=warm"} if low.iloc[i] else {"OA_TEMP=warm"})
    ids = [c.id for c, _ in rs.relevant_checks(rule)]
    assert "chiller_cop" not in ids and "chiller_setpoint" in ids
    assert not any("COP" in l for l in rs.residual_lines(rule, df, tx, reference))
    sw = {"antecedent": ["CHL_SW_TEMP_1=hi"], "consequent": ["OA_TEMP=warm"]}
    assert "chiller_setpoint" not in [c.id for c, _ in rs.relevant_checks(sw)]
    assert "chw_mixing" not in [c.id for c, _ in rs.relevant_checks(sw)]


def test_label_file_and_fault_free_stats_are_ignored(reference):
    df = plant(seed=8, sw_offset=1.0)
    tx = tx_for(df, every_row)
    plain = rs.residual_lines(RULE, df, tx, reference)
    noisy = dict(RULE, label=2, file="ChillerPlant_chiller_bias_2", fault="chiller_bias",
                 supp_0=0.9, conf_0=0.1, status="anomaly")
    assert rs.residual_lines(noisy, df, tx, reference) == plain


def test_reference_comes_from_fault_free_only():
    healthy, faulty = plant(seed=9), plant(seed=9, sw_offset=5.0)
    assert rs.fit_reference(healthy)["chiller_setpoint"].band == pytest.approx((-0.2, 0.2))
    assert rs.fit_reference(faulty)["chiller_setpoint"].band != rs.fit_reference(healthy)["chiller_setpoint"].band


# ---------------------------------------------------------------------------
# Real fault-free year (skipped when the processed data are not present)
# ---------------------------------------------------------------------------

FF = ROOT / "data" / "processed" / "ChillerPlant.parquet"


@pytest.mark.skipif(not FF.exists(), reason="processed data not available")
def test_real_fault_free_bands_are_sensible():
    ref = rs.fit_reference(pd.read_parquet(FF))
    for cid in ("chiller_setpoint", "tower_setpoint", "chw_mixing", "cdw_mixing", "chiller_cop",
                "tower_approach", "plant_cop"):
        lo, hi = ref[cid].band
        assert lo < 0 < hi, cid                                  # residuals centred on normal
    assert ref["chiller_setpoint"].band[1] - ref["chiller_setpoint"].band[0] < 1.5   # ~1 F tracking


def test_mixing_check_needs_the_rule_chiller_running(reference):
    # rule about chiller 2, which is off: the mixing check would describe chiller 1 only
    df = plant(seed=11)
    df["CHL_CW_FLOW_1"] = 279.0
    df["CWL_PRI_SW_TEMP"] = df["CHL_SW_TEMP_1"]
    ref = rs.fit_reference(plant(seed=12).assign(CHL_CW_FLOW_1=279.0,
                                                 CWL_PRI_SW_TEMP=lambda d: d["CHL_SW_TEMP_1"]))
    off = {"antecedent": ["CHL_RW_TEMP_2=x"], "consequent": ["OA_TEMP=y"]}
    on = {"antecedent": ["CHL_RW_TEMP_1=x"], "consequent": ["OA_TEMP=y"]}
    loop = {"antecedent": ["CWL_PRI_RW_TEMP=x"], "consequent": ["OA_TEMP=y"]}
    def ids(rule):
        items = set(rule["antecedent"] + rule["consequent"])
        return [c.id for c, _ in rs.residual_results(rule, df, tx_for(df, lambda i: items), ref)]
    assert "chw_mixing" not in ids(off)
    assert "chw_mixing" in ids(on) and "chw_mixing" in ids(loop)


@pytest.mark.parametrize("x,fmt,out", [(-0.001, "+.2f", "+0.00"), (-0.001, ".2f", "0.00"),
                                       (-0.5, "+.2f", "-0.50"), (2.0, ".2f", "2.00")])
def test_no_negative_zero(x, fmt, out):
    assert rs._num(x, fmt) == out
