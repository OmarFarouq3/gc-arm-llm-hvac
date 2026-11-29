import json
from pathlib import Path
import tempfile

import pandas as pd

from src.gcarm import apriori, iter_rules, generate_rules, unconstrained_baseline
from src import mine

TRANSACTIONS = [
    {"A=x", "B=x", "C=x"},
    {"A=x", "B=x", "C=y"},
    {"A=x", "B=y", "C=x"},
    {"A=y", "B=x", "C=x"},
    {"A=x", "B=x", "C=x"},
    {"A=y", "B=y", "C=y"},
]


def normalise_rules(rules):
    return sorted(
        (
            tuple(rule["antecedent"]),
            tuple(rule["consequent"]),
            round(rule["support"], 12),
            round(rule["confidence"], 12),
            round(rule["lift"], 12),
        )
        for rule in rules
    )


def test_sqlite_matches_dictionary_and_rules():
    with tempfile.TemporaryDirectory() as folder:
        db_path = Path(folder) / "itemsets.sqlite"
        memory_itemsets, memory_stats = apriori(
            TRANSACTIONS,
            min_support=0.3,
            max_size=3,
            allowed_pairs={frozenset(("A", "B")), frozenset(("A", "C"))},
            return_stats=True,
        )
        disk_itemsets, disk_stats = apriori(
            TRANSACTIONS,
            min_support=0.3,
            max_size=3,
            allowed_pairs={frozenset(("A", "B")), frozenset(("A", "C"))},
            return_stats=True,
            itemset_store_path=db_path,
        )

        assert disk_stats == memory_stats
        assert len(disk_itemsets) == len(memory_itemsets)
        assert dict(disk_itemsets.items()) == memory_itemsets
        for itemset, support in memory_itemsets.items():
            assert disk_itemsets.get(itemset) == support
            assert itemset in disk_itemsets

        memory_rules = generate_rules(memory_itemsets, 0.5)
        disk_rules = list(iter_rules(disk_itemsets, 0.5))
        assert normalise_rules(disk_rules) == normalise_rules(memory_rules)

        disk_itemsets.close(delete=True)
        assert not db_path.exists()


def test_unconstrained_baseline_sqlite_streaming():
    with tempfile.TemporaryDirectory() as folder:
        db_path = Path(folder) / "baseline.sqlite"
        memory = unconstrained_baseline(
            TRANSACTIONS, 0.3, 0.5, max_size=3, progress=False
        )
        disk = unconstrained_baseline(
            TRANSACTIONS,
            0.3,
            0.5,
            max_size=3,
            progress=False,
            stream_rules=True,
            itemset_store_path=db_path,
        )
        assert dict(disk["itemsets"].items()) == memory["itemsets"]
        assert disk["candidate_stats"] == memory["candidate_stats"]
        assert normalise_rules(list(disk["rules"])) == normalise_rules(
            memory["rules"]
        )
        disk["itemsets"].close(delete=True)
        assert not db_path.exists()


def test_mine_dataset_uses_and_cleans_temporary_sqlite(tmp_path, monkeypatch):
    dataset_path = tmp_path / "data" / "processed" / "toy.parquet"
    dataset_path.parent.mkdir(parents=True)
    output_dir = tmp_path / "results" / "rules"
    output_dir.mkdir(parents=True)

    frame = pd.DataFrame(
        {
            "A": ["x", "x", "x", "y", "x", "y"],
            "B": ["x", "x", "y", "x", "x", "y"],
            "C": ["x", "y", "x", "x", "x", "y"],
        }
    )
    monkeypatch.setattr(mine.pd, "read_parquet", lambda _path: frame.copy())
    monkeypatch.setattr(mine, "discretise", lambda df, _specs: df)
    monkeypatch.setattr(
        mine,
        "to_transactions",
        lambda df: [
            frozenset(f"{column}={value}" for column, value in row.items())
            for row in df.to_dict(orient="records")
        ],
    )
    monkeypatch.setattr(mine, "ROOT", tmp_path)

    config = {
        "arm": {
            "min_support": 0.3,
            "min_confidence": 0.5,
            "max_itemset_size": 3,
            "near_constant_support_threshold": 0.95,
        }
    }
    specs = {"A": {}, "B": {}, "C": {}}
    graph_pairs = {frozenset(("A", "B"))}

    summary = mine.mine_dataset(
        parquet_path=dataset_path,
        specs=specs,
        config=config,
        graph_pairs=graph_pairs,
        graph_k=2,
        removed_items={},
        output_dir=output_dir,
    )

    assert len(summary) == 2
    gc_path = output_dir / "toy_gcarm.json"
    baseline_path = output_dir / "toy_unconstrained.json"
    assert gc_path.exists() and baseline_path.exists()
    gc_data = json.loads(gc_path.read_text(encoding="utf-8"))
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert gc_data["metadata"]["method"] == "gcarm"
    assert baseline_data["metadata"]["method"] == "unconstrained"
    assert len(gc_data["itemsets"]) == summary[0]["frequent_itemsets"]
    assert len(baseline_data["rules"]) == summary[1]["association_rules"]
    assert not list(output_dir.glob("*.sqlite"))
    assert not list(output_dir.glob(".*.sqlite"))


if __name__ == "__main__":
    test_sqlite_matches_dictionary_and_rules()
    print("PASS test_sqlite_matches_dictionary_and_rules")
    test_unconstrained_baseline_sqlite_streaming()
    print("PASS test_unconstrained_baseline_sqlite_streaming")
    with tempfile.TemporaryDirectory() as folder:
        from pathlib import Path as _Path
        test_mine_dataset_uses_and_cleans_temporary_sqlite(_Path(folder), __import__("pytest").MonkeyPatch())
    print("PASS test_mine_dataset_uses_and_cleans_temporary_sqlite")
    print("All SQLite storage tests passed.")
