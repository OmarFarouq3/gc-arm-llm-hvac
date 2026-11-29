"""Label the mined rules of all 8 fault files (report/labelling_scheme.md).

For each fault file in labels.FAULT_FILES:
  1. load results/rules/<stem>_gcarm.json with labels.load_rules()
  2. compare with the fault-free transactions: data/processed/ChillerPlant.parquet
     discretised with the SAME results/breakpoints.json used for mining
  3. labels.label_rules() -> results/labels/<stem>_labels.json
Then print one table with the normal / anomaly / ambiguous counts of every file
(also saved to results/tables/label_counts.csv).

run_experiment.py reads results/labels/<stem>_labels.json directly.

Run:
    python -m src.label_all                          # all 8 files
    python -m src.label_all --only coolingtower_fouling chiller_bias
    python -m src.label_all --rules-dir results/rules_dryrun --out-dir results/labels_dryrun

Owner: Member A (Nawaf)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import discretise as dz
from src import labels as lb
from src.graph import build_hvac_graph

ROOT = Path(__file__).resolve().parents[1]
FAULT_FREE_STEM = "ChillerPlant"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config() -> dict:
    p = ROOT / "config.yaml"
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def load_specs(path: str | Path = "results/breakpoints.json") -> dict:
    return json.loads(_path(path).read_text(encoding="utf-8"))


def load_processed(stem: str, folder: str | Path) -> pd.DataFrame:
    folder = _path(folder)
    for ext, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        p = folder / f"{stem}{ext}"
        if p.exists():
            return reader(p)
    raise FileNotFoundError(f"{stem}.parquet not found in {folder} - run python -m src.preprocess")


def fault_free_transactions(specs: dict, processed_dir: str | Path) -> list[frozenset]:
    """Fault-free year discretised with the mining breakpoints (same as run_experiment.py)."""
    df = load_processed(FAULT_FREE_STEM, processed_dir)
    d = dz.discretise(df[[c for c in specs if c in df.columns]], specs)
    return [frozenset(t) for t in dz.to_transactions(d)]


# ---------------------------------------------------------------------------
# Sanity check: do the rule items use the same bins as breakpoints.json?
# ---------------------------------------------------------------------------
def valid_items(specs: dict) -> set[str]:
    """Every item the breakpoints can produce, e.g. 'CHL_COP_1=[1.7,1.9)'."""
    items = set()
    for c, spec in specs.items():
        if spec["type"] == "binary":
            items |= {f"{c}=on", f"{c}=off"}
            continue
        edges = [-np.inf] + list(spec["breaks"]) + [np.inf]
        items |= {f"{c}={dz._label(lo, hi)}" for lo, hi in zip(edges[:-1], edges[1:])}
    return items


def unknown_items(rules: list[dict], allowed: set[str]) -> set[str]:
    used = {i for r in rules for i in r["antecedent"] + r["consequent"]}
    return used - allowed


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (tuple, set, frozenset)):
        return sorted(x) if isinstance(x, (set, frozenset)) else list(x)
    raise TypeError(f"not JSON serialisable: {type(x)}")


def save_labels(path: Path, labelled: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**meta, "rules": labelled}          # labels.load_rules() reads the "rules" key
    path.write_text(json.dumps(payload, indent=1, default=_jsonable), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def label_all(rules_dir="results/rules", out_dir="results/labels",
              breakpoints="results/breakpoints.json", only=None,
              suffix="_gcarm", tables_dir="results/tables", processed_dir=None) -> pd.DataFrame:
    cfg = load_config()
    s = lb.load_settings(ROOT / "config.yaml")
    processed = processed_dir or (cfg.get("data") or {}).get("processed_dir", "data/processed")
    specs = load_specs(breakpoints)
    allowed = valid_items(specs)

    t = time.time()
    t0 = lb.TransactionIndex(fault_free_transactions(specs, processed))
    print(f"fault-free transactions: {t0.n:,} (from {FAULT_FREE_STEM}, {time.time() - t:.1f} s)")
    G = build_hvac_graph()

    rows = []
    for fault, stem in lb.FAULT_FILES.items():
        if only and fault not in only:
            continue
        category, roots = lb.FAULTS[fault]
        src = _path(rules_dir) / f"{stem}{suffix}.json"
        row = {"file": stem, "fault": fault, "category": category, "rules": 0,
               "normal": 0, "anomaly": 0, "ambiguous": 0, "note": ""}
        if not src.exists():
            row["note"] = f"missing {src.name}"
            rows.append(row)
            print(f"  {stem}: {row['note']}")
            continue
        rules = lb.load_rules(src)
        bad = unknown_items(rules, allowed)
        if bad:
            row["note"] = f"{len(bad)} items not in breakpoints.json, e.g. {sorted(bad)[:2]}"
        labelled, counts = lb.label_rules(rules, t0, fault, G=G, settings=s)
        out = _path(out_dir) / f"{stem}_labels.json"
        save_labels(out, labelled, {
            "file": stem, "fault": fault, "category": category, "roots": list(roots),
            "affected": sorted(lb.affected_set(fault, G, s["hops"])),
            "settings": {k: s[k] for k in ("new_support", "stable_delta", "changed_delta", "hops")},
            "counts": counts, "source": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        })
        row.update(rules=len(rules), **counts)
        rows.append(row)
        print(f"  {stem}: {len(rules)} rules -> {counts}  saved {out.name}")

    table = pd.DataFrame(rows)
    if len(table):
        total = {"file": "TOTAL", "fault": "", "category": "", "note": ""}
        total.update({k: int(table[k].sum()) for k in ("rules", "normal", "anomaly", "ambiguous")})
        table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
        table["% ambiguous"] = (100 * table["ambiguous"] / table["rules"].replace(0, np.nan)).round(1)
        tables = _path(tables_dir)
        tables.mkdir(parents=True, exist_ok=True)
        table.to_csv(tables / "label_counts.csv", index=False)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description="Label the mined rules of all fault files.")
    p.add_argument("--rules-dir", default="results/rules")
    p.add_argument("--out-dir", default="results/labels")
    p.add_argument("--breakpoints", default="results/breakpoints.json")
    p.add_argument("--suffix", default="_gcarm", help="rules file = <stem><suffix>.json")
    p.add_argument("--tables-dir", default="results/tables")
    p.add_argument("--only", nargs="+", choices=list(lb.FAULT_FILES), help="label only these faults")
    a = p.parse_args(argv)
    table = label_all(a.rules_dir, a.out_dir, a.breakpoints, a.only, a.suffix, a.tables_dir)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print("\n" + table.to_string(index=False))
    print(f"\nsaved {Path(a.tables_dir) / 'label_counts.csv'}")


if __name__ == "__main__":
    main()
