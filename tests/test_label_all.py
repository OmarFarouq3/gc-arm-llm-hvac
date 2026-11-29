"""End-to-end test of src/label_all.py on a small synthetic plant.

A fault-free year and a "cooling tower fouling" year are generated, discretised with the
real results/breakpoints.json bins, rules are mined from the fault year with gcarm, saved as
JSON (lists, like the real mining output), and labelled with label_all.

Run: python tests/test_label_all.py   (or: pytest tests/test_label_all.py)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import discretise as dz  # noqa: E402
from src import gcarm  # noqa: E402
from src import labels as lb  # noqa: E402
from src.label_all import label_all, unknown_items, valid_items  # noqa: E402

STEM = lb.FAULT_FILES["coolingtower_fouling"]
SPECS = {   # the real bins of these variables (results/breakpoints.json)
    "CHL_STA_1": {"type": "binary"},
    "OA_TEMP_WB": {"type": "interval", "breaks": [51.9, 58.4, 60.8, 67.6, 74.5]},
    "CHL_COP_1": {"type": "interval", "breaks": [1.7, 1.9, 2.9, 3.1]},
    "CT_APPROACH_1": {"type": "interval", "breaks": [8.0, 9.7, 12.3]},
    "CT_POW_1": {"type": "interval", "breaks": [1.3, 2.4, 4.6, 5.6, 7.8]},
}


def plant(n, fouled, seed):
    rng = np.random.default_rng(seed)
    wb = rng.uniform(45, 80, n)
    approach = 8.5 + rng.normal(0, 0.4, n) + (5.0 if fouled else 0.0)   # fouling: worse approach
    fan = np.clip(2 + 0.12 * (wb - 45) + (2.5 if fouled else 0) + rng.normal(0, .3, n), 0, 10)
    cop = 2.4 + 0.02 * (70 - wb) + rng.normal(0, 0.1, n)                 # unchanged by the fault
    return pd.DataFrame({"CHL_STA_1": 1.0, "OA_TEMP_WB": wb, "CHL_COP_1": cop,
                         "CT_APPROACH_1": approach, "CT_POW_1": fan})


def mine(df):
    tx = dz.to_transactions(dz.discretise(df, SPECS))
    itemsets = gcarm.apriori(tx, min_support=0.05, max_size=3)
    rules = gcarm.generate_rules(itemsets, min_confidence=0.5)
    return [{**r, "antecedent": list(r["antecedent"]), "consequent": list(r["consequent"])}
            for r in rules]                                              # JSON gives lists


def run_case(tmp: Path):
    (tmp / "processed").mkdir()
    (tmp / "rules").mkdir()
    plant(3000, False, 1).to_pickle(tmp / "processed" / "ChillerPlant.pkl")
    rules = mine(plant(3000, True, 2))
    (tmp / "rules" / f"{STEM}_gcarm.json").write_text(json.dumps(rules))
    (tmp / "bp.json").write_text(json.dumps(SPECS))
    table = label_all(rules_dir=tmp / "rules", out_dir=tmp / "labels", breakpoints=tmp / "bp.json",
                      only=["coolingtower_fouling"], tables_dir=tmp / "tables",
                      processed_dir=tmp / "processed")
    return rules, table


def test_label_all_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        rules, table = run_case(tmp)
        row = table[table.file == STEM].iloc[0]
        assert row.rules == len(rules) > 0
        assert row.normal + row.anomaly + row.ambiguous == row.rules
        assert row.anomaly > 0 and row.normal > 0          # fouling rules flagged, COP/weather rules normal
        assert (tmp / "tables" / "label_counts.csv").exists()

        out = tmp / "labels" / f"{STEM}_labels.json"
        payload = json.loads(out.read_text())
        assert payload["fault"] == "coolingtower_fouling" and payload["category"] == 3
        loaded = lb.load_rules(out)                         # what run_experiment.py reads
        assert len(loaded) == len(rules)
        assert all(isinstance(r["antecedent"], tuple) for r in loaded)
        for r in loaded:
            assert r["status"] in ("normal", "anomaly", "ambiguous")
            assert (r["label"] is None) == (r["status"] == "ambiguous")
            if r["status"] == "anomaly":
                assert r["label"] == 3 and lb.rule_variables(r) & {"CT_APPROACH_1", "CT_POW_1"}


def test_fast_index_matches_slow_loop():
    tx = [frozenset(t) for t in dz.to_transactions(dz.discretise(plant(800, False, 3), SPECS))]
    idx = lb.TransactionIndex(tx)
    for r in mine(plant(800, True, 4))[:200]:
        assert lb.rule_stats(r, idx) == lb.rule_stats(r, tx)


def test_missing_rules_file_is_reported():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / "processed").mkdir()
        plant(500, False, 5).to_pickle(tmp / "processed" / "ChillerPlant.pkl")
        (tmp / "bp.json").write_text(json.dumps(SPECS))
        table = label_all(rules_dir=tmp / "rules", out_dir=tmp / "labels", breakpoints=tmp / "bp.json",
                          only=["chiller_bias"], tables_dir=tmp / "tables", processed_dir=tmp / "processed")
        assert "missing" in table.iloc[0]["note"] and table.iloc[0]["rules"] == 0


def test_items_checked_against_breakpoints():
    allowed = valid_items(SPECS)
    assert "CHL_COP_1=[1.7,1.9)" in allowed and "CT_APPROACH_1=>=12.3" in allowed
    bad = unknown_items([{"antecedent": ("CHL_COP_1=[1.5,1.9)",), "consequent": ("CHL_STA_1=on",)}], allowed)
    assert bad == {"CHL_COP_1=[1.5,1.9)"}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
