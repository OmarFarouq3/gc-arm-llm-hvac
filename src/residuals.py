"""Control-law residual evidence for the improvement arm "residual".

For every rule we compute, on the rule's OWN data (the rows of the file it was mined from
where its antecedent AND consequent hold, like the confounder line), a few standard checks
that an operator or a fault-detection tool would run, and give them to the LLM as plain
sentences with this plant's normal tolerance. The checks come from the plant's control
sequence and from physics, NOT from the list of injected faults, and exactly the same
checks run for every rule and every file.

Checks (CHECKS below; each one cites its source)
  a) Control: controlled variable vs its set-point, while the unit and its controller run.
     - chiller_setpoint  CHL_SW_TEMP_i - CWL_PRI_SW_TEMPSPT          (chiller i running)
     - tower_setpoint    CT_SW_TEMP_i - CT_SW_TEMPSPT                (tower i fan running)
     - dp_setpoint       CWL_SEC_DP - CWL_SEC_DPSPT                  (secondary pump running)
  b) Consistency between redundant measurements (mass / energy balances):
     - chw_mixing        CWL_PRI_SW_TEMP - flow-weighted mix of the running chillers' CHL_SW_TEMP
     - cdw_mixing        CDWL_RW_TEMP - flow-weighted mix of the running chillers' CHL_SWCD_TEMP
     - chiller_energy_balance  condenser heat / (cooling output + compressor power), chiller i,
                         compared with normal at comparable load
  c) Efficiency vs this plant's normal at comparable load or weather:
     - chiller_cop       CHL_COP_i at comparable chiller load and outdoor wet-bulb
     - tower_approach    CT_APPROACH_i at comparable wet-bulb and heat load of set i
     - tower_fan         CT_FAN_SPD_i at comparable wet-bulb and heat load of set i
     - plant_cop         PLANT_COP at comparable building load and wet-bulb

"Normal" comes only from the FAULT-FREE year (data/processed/ChillerPlant.parquet, the
same source as llm.plant_context): for checks a) and b) the 5th-95th percentile of the
check itself; for checks compared "at comparable conditions" the reference is the
fault-free median in the same cell of 5 x 5 quantile bins of the conditioning variables,
and the band is the 5th-95th percentile of (value - reference) in the fault-free year.
Identical units (chillers 1-3, towers 1-3) share one reference. Temperature differences
get a minimum tolerance of +/-0.2 F (a physical identity that is exact in the simulation
would otherwise make 0.01 F look abnormal). Nothing else is used: no file name, fault
name, label, or the rule's fault-free support/confidence.

Which checks a rule gets: only those about the equipment in the rule. A variable CHL_*_i
belongs to chiller i, CT_*_i to cooling tower i (CT_SW_TEMPSPT to every tower),
CWL_PRI_* to the primary loop, CWL_SEC_* to the secondary loop, CDWL_* and TWV_CTRL to
the condenser loop, PLANT_* to the plant; outdoor weather has no checks. A check is used
when it shares a group with the rule AND applies in at least `min_rows` rows where the rule
holds (e.g. chiller 2 checks are skipped when chiller 2 is off in those rows). The
mixing checks concern all running chillers; when a rule reaches them only through a
chiller (not through the primary or condenser loop), that chiller must run in at least
`min_rows` of the rule's rows, otherwise the check is about other equipment.

Tautology guard: a check is NOT computed when the rule itself constrains a variable the
check measures (Check.measures; conditioning variables such as load or wet-bulb do not
count). The rows are selected by the rule's items, so e.g. for the rule
"CHL_COP_1=[low bin] => ..." the rows are low-COP rows by construction and "COP is lower
than normal" would be true even in the fault-free year. (Found on the dev set from the
check usage alone: chiller_cop_1 was "lower" for 55 of 58 rules; no label was looked at.)

At most
`max_lines` lines: checks outside the normal range first (largest excess first), then the
others in the order of CHECKS. No line at all when nothing is relevant.

Owner: Omar (team lead)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

UNITS = (1, 2, 3)
BTU_PER_KWH = 3412.14
WATER_BTUH_PER_GPM_F = 500.0      # 8.33 lb/gal x 60 min/h x 1 Btu/(lb F), as in src/preprocess.py
TEMP_FLOOR = 0.2                  # degF, minimum half-width of a temperature tolerance
MIN_LOAD_KW = 50.0                # same "real load" threshold as preprocess.min_cool_kw
N_COND_BINS = 5
MIN_CELL_ROWS = 20

DEFAULTS = {"max_lines": 4, "min_rows": 4, "band": (5, 95)}


# ---------------------------------------------------------------------------
# Helpers on a processed table
# ---------------------------------------------------------------------------

def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df:
        return df[name].astype("float64")
    return pd.Series(np.nan, index=df.index)


def _on(df: pd.DataFrame, name: str) -> pd.Series:
    return _col(df, name).fillna(0) > 0.5


def _mix(df: pd.DataFrame, temp: str, flow: str) -> pd.Series:
    """Flow-weighted mean of temp_i over the running chillers (CHL_STA_i = 1)."""
    num = pd.Series(0.0, index=df.index)
    den = pd.Series(0.0, index=df.index)
    for i in UNITS:
        w = _col(df, f"{flow}_{i}").fillna(0) * _on(df, f"CHL_STA_{i}")
        num += _col(df, f"{temp}_{i}").fillna(0) * w
        den += w
    return num / den.where(den > 0)


def _heat_load(df: pd.DataFrame, i: int) -> pd.Series:
    """Heat set i must reject: chiller cooling output + compressor power (kW)."""
    return _col(df, f"CHL_COOL_{i}").fillna(0) + _col(df, f"CHL_POW_{i}").fillna(0)


def _energy_ratio(df: pd.DataFrame, i: int) -> pd.Series:
    q_cond = (WATER_BTUH_PER_GPM_F * _col(df, f"CHL_CD_FLOW_{i}") * _col(df, f"CHL_CDDT_{i}")
              / BTU_PER_KWH)
    return q_cond / (_col(df, f"CHL_COOL_{i}") + _col(df, f"CHL_POW_{i}"))


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Check:
    id: str
    kind: str                      # "control" | "consistency" | "efficiency"
    per_unit: bool
    groups: Callable[[int | None], set]
    applies: Callable[[pd.DataFrame, int | None], pd.Series]
    value: Callable[[pd.DataFrame, int | None], pd.Series]
    text: str                      # sentence template, see _sentence
    source: str
    cond: Callable[[pd.DataFrame, int | None], list] | None = None
    cond_text: str = ""
    floor: float = 0.0
    unit: str = ""
    fmt: str = "+.2f"
    measures: Callable[[int | None], set] = lambda i: set()   # variables the value is computed from


CHECKS: tuple[Check, ...] = (
    # a) control: controlled variable vs set-point
    Check(
        id="chiller_setpoint", kind="control", per_unit=True,
        groups=lambda i: {("chiller", i), ("primary", None)},
        applies=lambda d, i: _on(d, f"CHL_STA_{i}"),
        value=lambda d, i: _col(d, f"CHL_SW_TEMP_{i}") - _col(d, "CWL_PRI_SW_TEMPSPT"),
        measures=lambda i: {f"CHL_SW_TEMP_{i}", "CWL_PRI_SW_TEMPSPT"},
        text="chiller {i} leaving chilled-water temperature is on average {v} F from the "
             "chilled-water set-point while chiller {i} runs",
        source="Control sequence (knowledge_base/02_control_sequence.md): each chiller modulates "
               "its cooling power so that its leaving chilled-water temperature follows the "
               "set-point CWL_PRI_SW_TEMPSPT.",
        floor=TEMP_FLOOR, unit="F"),
    Check(
        id="tower_setpoint", kind="control", per_unit=True,
        groups=lambda i: {("tower", i)},
        # Fans stopped (cold weather, 60 F floor): the water drifts below the set-point by
        # design, the controller is not acting, so those rows are not a tracking test.
        applies=lambda d, i: _on(d, f"CT_STA_{i}") & (_col(d, f"CT_FAN_SPD_{i}").fillna(0) > 0.05),
        value=lambda d, i: _col(d, f"CT_SW_TEMP_{i}") - _col(d, "CT_SW_TEMPSPT"),
        measures=lambda i: {f"CT_SW_TEMP_{i}", "CT_SW_TEMPSPT"},
        text="cooling tower {i} leaving water is on average {v} F from the tower set-point "
             "while its fan runs",
        source="Control sequence (02_control_sequence.md): all running tower fans are "
               "controlled by a feedback loop so the tower leaving water tracks CT_SW_TEMPSPT.",
        floor=TEMP_FLOOR, unit="F"),
    Check(
        id="dp_setpoint", kind="control", per_unit=False,
        groups=lambda i: {("secondary", None)},
        applies=lambda d, i: _on(d, "CWL_SEC_PM_STA_1") | _on(d, "CWL_SEC_PM_STA_2"),
        value=lambda d, i: _col(d, "CWL_SEC_DP") - _col(d, "CWL_SEC_DPSPT"),
        measures=lambda i: {"CWL_SEC_DP", "CWL_SEC_DPSPT"},
        text="the secondary-loop differential pressure is on average {v} from its set-point "
             "while a secondary pump runs",
        source="Control sequence (02_control_sequence.md): secondary pump speed is modulated "
               "to hold CWL_SEC_DP at its set-point CWL_SEC_DPSPT."),
    # b) consistency of redundant measurements
    Check(
        id="chw_mixing", kind="consistency", per_unit=False,
        groups=lambda i: {("primary", None), ("chiller", "*")},
        applies=lambda d, i: _mix(d, "CHL_SW_TEMP", "CHL_CW_FLOW").notna(),
        value=lambda d, i: _col(d, "CWL_PRI_SW_TEMP") - _mix(d, "CHL_SW_TEMP", "CHL_CW_FLOW"),
        measures=lambda i: {"CWL_PRI_SW_TEMP"} | {f"CHL_SW_TEMP_{u}" for u in UNITS},
        text="the primary chilled-water supply temperature differs on average by {v} F from "
             "the flow-weighted mix of the running chillers' leaving temperatures",
        source="Physics: mass and energy balance of mixing streams; the primary supply is the "
               "mix of the chillers' leaving water (plant layout, 01_plant_design.md).",
        floor=TEMP_FLOOR, unit="F"),
    Check(
        id="cdw_mixing", kind="consistency", per_unit=False,
        groups=lambda i: {("condenser", None), ("chiller", "*")},
        applies=lambda d, i: _mix(d, "CHL_SWCD_TEMP", "CHL_CD_FLOW").notna(),
        value=lambda d, i: _col(d, "CDWL_RW_TEMP") - _mix(d, "CHL_SWCD_TEMP", "CHL_CD_FLOW"),
        measures=lambda i: {"CDWL_RW_TEMP"} | {f"CHL_SWCD_TEMP_{u}" for u in UNITS},
        text="the condenser-water return temperature differs on average by {v} F from the "
             "flow-weighted mix of the running chillers' condenser leaving temperatures",
        source="Physics: mixing balance; the condenser loop return is the mix of the "
               "chillers' condenser leaving water.",
        floor=TEMP_FLOOR, unit="F"),
    Check(
        id="chiller_energy_balance", kind="consistency", per_unit=True,
        groups=lambda i: {("chiller", i)},
        applies=lambda d, i: _on(d, f"CHL_STA_{i}") & (_col(d, f"CHL_COOL_{i}") >= MIN_LOAD_KW),
        value=_energy_ratio,
        measures=lambda i: {f"CHL_CDDT_{i}", f"CHL_SWCD_TEMP_{i}", f"CHL_RWCD_TEMP_{i}",
                            f"CHL_CD_FLOW_{i}", f"CHL_POW_{i}"},
        cond=lambda d, i: [_col(d, f"CHL_COOL_{i}")],
        cond_text="at comparable chiller load",
        text="chiller {i} condenser heat rejection divided by (cooling output + compressor "
             "power) averages {v}",
        source="Physics (first law): heat rejected in the condenser = heat removed in the "
               "evaporator + compressor work; compared with this plant's normal ratio at "
               "comparable load because the simulated plant does not close the balance exactly.",
        fmt=".2f"),
    # c) efficiency vs normal at comparable load / weather
    Check(
        id="chiller_cop", kind="efficiency", per_unit=True,
        groups=lambda i: {("chiller", i)},
        applies=lambda d, i: _col(d, f"CHL_COP_{i}").notna(),
        value=lambda d, i: _col(d, f"CHL_COP_{i}"),
        measures=lambda i: {f"CHL_COP_{i}", f"CHL_POW_{i}"},
        cond=lambda d, i: [_col(d, f"CHL_COOL_{i}"), _col(d, "OA_TEMP_WB")],
        cond_text="at comparable chiller load and wet-bulb temperature",
        text="chiller {i} COP averages {v}",
        source="Physics: chiller COP depends on part load and on condenser water temperature, "
               "which follows wet-bulb (02_control_sequence.md: tower set-point = wet-bulb + 8 F).",
        fmt=".2f"),
    Check(
        id="tower_approach", kind="efficiency", per_unit=True,
        groups=lambda i: {("tower", i)},
        applies=lambda d, i: _col(d, f"CT_APPROACH_{i}").notna(),
        value=lambda d, i: _col(d, f"CT_APPROACH_{i}"),
        measures=lambda i: {f"CT_APPROACH_{i}", f"CT_SW_TEMP_{i}"},
        cond=lambda d, i: [_col(d, "OA_TEMP_WB"), _heat_load(d, i)],
        cond_text="at comparable wet-bulb temperature and heat load",
        text="cooling tower {i} approach averages {v} F",
        source="Physics / control sequence: approach = tower leaving water - wet-bulb; the "
               "controller targets wet-bulb + 8 F with a 60 F floor, so it depends on weather "
               "and on the heat to reject.",
        unit="F", fmt=".2f"),
    Check(
        id="tower_fan", kind="efficiency", per_unit=True,
        groups=lambda i: {("tower", i)},
        applies=lambda d, i: _col(d, f"CT_APPROACH_{i}").notna(),
        value=lambda d, i: _col(d, f"CT_FAN_SPD_{i}"),
        measures=lambda i: {f"CT_FAN_SPD_{i}", f"CT_FAN_SPD_CTRL_{i}", f"CT_POW_{i}"},
        cond=lambda d, i: [_col(d, "OA_TEMP_WB"), _heat_load(d, i)],
        cond_text="at comparable wet-bulb temperature and heat load",
        text="cooling tower {i} fan speed averages {v}",
        source="Physics: fan effort needed to reject a given heat load at a given wet-bulb "
               "(more fan for the same duty = less efficient heat rejection).",
        fmt=".2f"),
    Check(
        id="plant_cop", kind="efficiency", per_unit=False,
        groups=lambda i: {("plant", None)},
        applies=lambda d, i: _col(d, "PLANT_COP").notna(),
        value=lambda d, i: _col(d, "PLANT_COP"),
        measures=lambda i: {"PLANT_COP", "PLANT_POW"},
        cond=lambda d, i: [_col(d, "CWL_SEC_LOAD"), _col(d, "OA_TEMP_WB")],
        cond_text="at comparable building load and wet-bulb temperature",
        text="plant COP averages {v}",
        source="Physics: plant COP depends on part load and on weather (condenser conditions).",
        fmt=".2f"),
)

KIND_PREFIX = {"control": "Control check", "consistency": "Consistency check",
               "efficiency": "Efficiency check"}


# ---------------------------------------------------------------------------
# Which equipment a rule is about
# ---------------------------------------------------------------------------

def _items(rule: dict) -> list[str]:
    out = []
    for side in ("antecedent", "consequent"):
        v = rule.get(side) or []
        out += [v] if isinstance(v, str) else list(v)
    return [x for item in out for x in str(item).split(" AND ")]


def rule_variables(rule: dict) -> list[str]:
    return [item.split("=", 1)[0].strip() for item in _items(rule)]


def variable_groups(var: str) -> set:
    """Equipment group(s) of one variable code (module docstring)."""
    import re
    m = re.match(r"^(.*)_(\d)$", var)
    unit = int(m.group(2)) if m else None
    if var == "CT_SW_TEMPSPT":
        return {("tower", "*")}
    if var.startswith("CHL_") and unit:
        return {("chiller", unit)}
    if var.startswith("CT_") and unit:
        return {("tower", unit)}
    if var.startswith("CWL_PRI_"):
        return {("primary", None)}
    if var.startswith("CWL_SEC_"):
        return {("secondary", None)}
    if var.startswith(("CDWL_", "TWV_")):
        return {("condenser", None)}
    if var.startswith("PLANT_"):
        return {("plant", None)}
    return set()


def rule_groups(rule: dict) -> set:
    return set().union(*[variable_groups(v) for v in rule_variables(rule)]) if _items(rule) else set()


def _matches(check_groups: set, groups: set) -> bool:
    for kind, unit in check_groups:
        for g_kind, g_unit in groups:
            if kind == g_kind and (unit == g_unit or "*" in (unit, g_unit)):
                return True
    return False


def relevant_checks(rule: dict) -> list[tuple[Check, int | None]]:
    """(check, unit) pairs about the equipment in the rule, in the order of CHECKS,
    without checks that measure a variable the rule itself constrains (tautology guard)."""
    groups = rule_groups(rule)
    constrained = set(rule_variables(rule))
    out = []
    for c in CHECKS:
        for i in (UNITS if c.per_unit else (None,)):
            if _matches(c.groups(i), groups) and not (c.measures(i) & constrained):
                out.append((c, i))
    return out


# ---------------------------------------------------------------------------
# Fault-free reference
# ---------------------------------------------------------------------------

@dataclass
class Normal:
    """Fault-free reference of one check (pooled over identical units)."""
    band: tuple[float, float]           # tolerance of the value (or of value - reference)
    edges: list | None = None           # quantile edges of each conditioning variable
    cells: dict | None = None           # cell -> fault-free median
    median: float = float("nan")        # overall fault-free median (fallback reference)

    def reference(self, cond: list[pd.Series] | None) -> pd.Series | None:
        if self.edges is None or cond is None:
            return None
        cell = _cells(cond, self.edges)
        ref = pd.Series([self.cells.get(c, self.median) for c in cell], index=cond[0].index)
        return ref


def _cells(cond: list[pd.Series], edges: list) -> list[tuple]:
    idx = [np.digitize(c.to_numpy(dtype="float64"), e) for c, e in zip(cond, edges)]
    return list(zip(*idx))


def _pooled(check: Check, df: pd.DataFrame):
    """Fault-free values (and conditioning columns) of a check, pooled over units."""
    vals, conds = [], []
    for i in (UNITS if check.per_unit else (None,)):
        m = check.applies(df, i).to_numpy()
        v = check.value(df, i)[m]
        ok = v.notna().to_numpy()
        if check.cond:
            cs = [c[m] for c in check.cond(df, i)]
            for c in cs:
                ok = ok & c.notna().to_numpy()
            conds.append([c[ok].reset_index(drop=True) for c in cs])
        vals.append(v[ok].reset_index(drop=True))
    value = pd.concat(vals, ignore_index=True) if vals else pd.Series(dtype=float)
    cond = ([pd.concat([c[k] for c in conds], ignore_index=True) for k in range(len(conds[0]))]
            if check.cond and conds else None)
    return value, cond


def fit_normal(check: Check, fault_free: pd.DataFrame, band=(5, 95)) -> Normal | None:
    value, cond = _pooled(check, fault_free)
    if len(value) < MIN_CELL_ROWS:
        return None
    if cond is None:
        lo, hi = np.percentile(value, band)
        return Normal(band=_widen(lo, hi, check.floor), median=float(value.median()))
    q = np.linspace(0, 1, N_COND_BINS + 1)[1:-1]
    edges = [list(np.unique(np.quantile(c, q))) for c in cond]
    cell = _cells(cond, edges)
    groups = pd.Series(value.to_numpy()).groupby(pd.Series(cell))
    med, cnt = groups.median(), groups.size()
    cells = {k: float(med[k]) for k in med.index if cnt[k] >= MIN_CELL_ROWS}
    normal = Normal(band=(0.0, 0.0), edges=edges, cells=cells, median=float(value.median()))
    resid = value - normal.reference(cond)
    lo, hi = np.percentile(resid, band)
    normal.band = _widen(lo, hi, check.floor)
    return normal


def _widen(lo, hi, floor):
    return (float(min(lo, -floor)), float(max(hi, floor))) if floor else (float(lo), float(hi))


def fit_reference(fault_free: pd.DataFrame, band=(5, 95)) -> dict:
    """{check id: Normal} from the fault-free year."""
    return {c.id: fit_normal(c, fault_free, band) for c in CHECKS}


# ---------------------------------------------------------------------------
# Evidence for one rule
# ---------------------------------------------------------------------------

def rule_mask(rule: dict, transactions) -> np.ndarray:
    """Rows where every item of the antecedent AND the consequent holds."""
    items = frozenset(_items(rule))
    return np.fromiter((items <= t for t in transactions), dtype=bool, count=len(transactions))


def evaluate_check(check: Check, i, df: pd.DataFrame, mask: np.ndarray, normal: Normal | None,
                   min_rows: int = 4) -> dict | None:
    """Mean of the check over the rule's rows; None when it does not apply there."""
    if normal is None:
        return None
    m = mask & check.applies(df, i).to_numpy()
    value = check.value(df, i)[m]
    ok = value.notna().to_numpy()
    ref = None
    if check.cond:
        cond = [c[m] for c in check.cond(df, i)]
        for c in cond:
            ok = ok & c.notna().to_numpy()
        if ok.sum() < min_rows:
            return None
        cond = [c[ok] for c in cond]
        ref = normal.reference(cond)
    if ok.sum() < min_rows:
        return None
    value = value[ok]
    resid = value - ref if ref is not None else value
    r = float(resid.mean())
    lo, hi = normal.band
    width = max(hi - lo, 1e-9)
    excess = (lo - r) / width if r < lo else (r - hi) / width if r > hi else 0.0
    verdict = ("lower than normal" if r < lo else "higher than normal" if r > hi
               else "within the normal range")
    return {"check": check.id, "unit": i, "kind": check.kind, "n": int(ok.sum()),
            "value": float(value.mean()), "reference": None if ref is None else float(ref.mean()),
            "residual": r, "band": (lo, hi), "excess": excess, "verdict": verdict}


def _num(x: float, fmt: str) -> str:
    """Format without a "-0.00"."""
    s = format(x, fmt)
    return s.replace("-", "+" if "+" in fmt else "", 1) if float(s) == 0 else s


def sentence(check: Check, res: dict) -> str:
    """One plain sentence with the value, this plant's normal tolerance and the verdict."""
    f = check.fmt
    unit = f" {check.unit}" if check.unit else ""
    lo, hi = res["band"]
    head = f"{KIND_PREFIX[check.kind]}: when this rule holds, "
    if res["reference"] is None:
        body = check.text.format(i=res["unit"], v=_num(res["value"], f))
        return (f"{head}{body} (normal for this plant: {_num(lo, f)} to {_num(hi, f)}{unit}); "
                f"{res['verdict']}.")
    body = check.text.format(i=res["unit"], v=_num(res["value"], f).lstrip("+"))
    return (f"{head}{body}, against {_num(res['reference'], f).lstrip('+')}{unit} normally "
            f"{check.cond_text} (difference {_num(res['residual'], '+.2f')}{unit}; normal difference "
            f"{_num(lo, '+.2f')} to {_num(hi, '+.2f')}{unit}); {res['verdict']}.")


def residual_results(rule: dict, df: pd.DataFrame, transactions, reference: dict,
                     max_lines: int = 4, min_rows: int = 4) -> list[tuple[Check, dict]]:
    """The selected (check, result) pairs for one rule, in the order they are shown."""
    checks = relevant_checks(rule)
    if not checks:
        return []
    mask = rule_mask(rule, transactions)
    if mask.sum() < min_rows:
        return []
    groups = rule_groups(rule)
    running = {u for kind, u in groups if kind == "chiller" and isinstance(u, int)
               and (mask & _on(df, f"CHL_STA_{u}").to_numpy()).sum() >= min_rows}
    results = []
    for order, (c, i) in enumerate(checks):
        direct = {g for g in c.groups(i) if g != ("chiller", "*")}
        if ("chiller", "*") in c.groups(i) and not _matches(direct, groups) and not running:
            continue        # reached only through a chiller that is off in the rule's rows
        res = evaluate_check(c, i, df, mask, reference.get(c.id), min_rows)
        if res is not None:
            results.append((order, c, res))
    outside = sorted([x for x in results if x[2]["excess"] > 0], key=lambda x: (-x[2]["excess"], x[0]))
    within = [x for x in results if x[2]["excess"] == 0]
    return [(c, res) for _, c, res in (outside + within)[:max_lines]]


def residual_lines(rule: dict, df: pd.DataFrame, transactions, reference: dict,
                   max_lines: int = 4, min_rows: int = 4) -> list[str]:
    """Plain sentences for the [Context] block (empty list: say nothing).

    rule:          antecedent / consequent items (other keys, e.g. label or file, are ignored)
    df:            the processed table of the file the rule was mined from
    transactions:  the discretised transactions of the same table (row-aligned with df)
    reference:     fit_reference(fault-free table)
    """
    return [sentence(c, res) for c, res in
            residual_results(rule, df, transactions, reference, max_lines, min_rows)]


def check_sources() -> pd.DataFrame:
    """One row per check: id, kind, source (for the report)."""
    return pd.DataFrame([{"check": c.id, "kind": c.kind, "per_unit": c.per_unit,
                          "measures": ", ".join(sorted(c.measures("i"))),
                          "compared": c.cond_text or "against its own normal range",
                          "source": c.source} for c in CHECKS])
