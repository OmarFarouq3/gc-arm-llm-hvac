
"""Run graph-constrained and unconstrained association rule mining.

Usage:
    python -m src.mine
    python -m src.mine --datasets ChillerPlant ChillerPlant_coolingtower_fouling_065
    python -m src.mine --all
    python -m src.mine --datasets ChillerPlant_bypass_stuck_050 --gcarm-only
"""

import argparse
import csv
import gc
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from src.discretise import discretise, to_transactions
from src.gcarm import apriori, iter_rules, unconstrained_baseline
from src.graph import build_hvac_graph, allowed_pairs


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASETS = [
    "ChillerPlant",
    "ChillerPlant_coolingtower_fouling_065",
]


def load_config():
    """Load the project configuration."""
    config_path = ROOT / "config.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_breakpoints():
    """Load the shared discretisation breakpoints."""
    path = ROOT / "results" / "breakpoints.json"

    if not path.exists():
        raise FileNotFoundError(f"Breakpoints file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        specs = json.load(file)

    if not isinstance(specs, dict) or not specs:
        raise ValueError("The breakpoints file is empty or invalid.")

    return specs


def find_near_constant_items(transactions, threshold):
    """Identify items whose support is strictly greater than threshold.

    This is called once on the fault-free reference dataset. The returned
    item-to-support mapping is reused unchanged for every dataset.
    """
    threshold = float(threshold)

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Near-constant support threshold must be between 0 and 1; "
            f"received {threshold}."
        )

    n_transactions = len(transactions)

    if n_transactions == 0:
        return {}

    counts = Counter(
        item
        for transaction in transactions
        for item in transaction
    )

    return {
        item: count / n_transactions
        for item, count in counts.items()
        if count / n_transactions > threshold
    }


def apply_item_filter(transactions, removed_items):
    """Apply the shared dropped-item list without recalculating support.

    ``removed_items`` maps each dropped item to its support in the
    fault-free reference dataset.
    """
    removed_items = dict(removed_items)
    removed_item_set = set(removed_items)

    filtered = [
        frozenset(transaction - removed_item_set)
        for transaction in transactions
    ]

    return filtered, removed_items


def filter_near_constant_items(transactions, threshold):
    """Backward-compatible helper that identifies and removes items.

    The main mining pipeline identifies the list on ChillerPlant once and
    calls ``apply_item_filter`` for every dataset.
    """
    removed_items = find_near_constant_items(transactions, threshold)
    return apply_item_filter(transactions, removed_items)


def identify_reference_items(parquet_path, specs, threshold):
    """Identify the shared dropped-item list using fault-free data only."""
    print("\nIdentifying shared near-constant items")
    print(f"Reference dataset: {parquet_path.stem}")

    df = pd.read_parquet(parquet_path)

    missing = sorted(set(specs) - set(df.columns))

    if missing:
        raise ValueError(
            f"{parquet_path.stem}: missing {len(missing)} breakpoint "
            f"variables: {missing}"
        )

    df = df[list(specs.keys())]
    df_discrete = discretise(df, specs)
    transactions = to_transactions(df_discrete)

    if len(transactions) != len(df_discrete):
        raise ValueError(
            f"{parquet_path.stem}: reference transaction count does not "
            "match DataFrame rows."
        )

    if not transactions:
        raise ValueError(
            f"{parquet_path.stem}: fault-free reference dataset contains no "
            "transactions."
        )

    removed_items = find_near_constant_items(transactions, threshold)

    print(f"  Reference transactions: {len(transactions):,}")
    print(f"  Near-constant threshold: {threshold:.2f}")
    print(f"  Shared items to remove: {len(removed_items):,}")

    del transactions, df_discrete, df
    gc.collect()

    return removed_items


def iter_serialised_itemsets(itemsets):
    """Yield JSON-friendly itemset records without building a second list."""
    for itemset, support in itemsets.items():
        yield {
            "items": sorted(itemset),
            "support": float(support),
        }


def iter_serialised_rules(rules):
    """Yield JSON-friendly rule records without building a second list."""
    for rule in rules:
        yield {
            "antecedent": list(rule["antecedent"]),
            "consequent": list(rule["consequent"]),
            "support": float(rule["support"]),
            "confidence": float(rule["confidence"]),
            "lift": float(rule["lift"]),
        }


def serialise_candidate_stats(stats):
    """Convert per-level candidate statistics into JSON records."""
    return {
        str(level): {
            "generated": int(values.get("generated", 0)),
            "pruned_by_graph": int(values.get("pruned_by_graph", 0)),
            "frequent": int(values.get("frequent", 0)),
        }
        for level, values in sorted(stats.items())
    }


def candidate_totals(stats):
    """Calculate total candidate counts across all itemset levels."""
    return {
        "generated": sum(
            values.get("generated", 0)
            for values in stats.values()
        ),
        "pruned_by_graph": sum(
            values.get("pruned_by_graph", 0)
            for values in stats.values()
        ),
        "frequent": sum(
            values.get("frequent", 0)
            for values in stats.values()
        ),
    }


def _write_json_array(file, records):
    """Write an iterable as a JSON array and return the record count."""
    file.write("[")
    count = 0

    for record in records:
        file.write("\n    " if count == 0 else ",\n    ")

        json.dump(
            record,
            file,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        count += 1

    if count:
        file.write("\n  ")

    file.write("]")

    return count


def save_results(path, metadata, itemsets, rules, candidate_stats):
    """Stream results to a temporary JSON file, then atomically replace it.

    Itemsets and rules are written one record at a time. This avoids
    constructing a second list containing all itemsets or rules.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as file:

            file.write("{\n  \"metadata\": ")

            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False,
            )

            file.write(",\n  \"itemsets\": ")

            itemset_count = _write_json_array(
                file,
                iter_serialised_itemsets(itemsets),
            )

            file.write(",\n  \"rules\": ")

            rule_count = _write_json_array(
                file,
                iter_serialised_rules(rules),
            )

            file.write(",\n  \"candidate_stats\": ")

            json.dump(
                serialise_candidate_stats(candidate_stats),
                file,
                indent=2,
                ensure_ascii=False,
            )

            file.write("\n}\n")

        # Keep an existing completed result if writing the new one failed.
        temporary_path.replace(path)

    except Exception:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass

        raise

    print(
        f"  Saved: {path.relative_to(ROOT)} "
        f"({itemset_count:,} itemsets, {rule_count:,} rules)"
    )

    return {
        "itemsets": itemset_count,
        "rules": rule_count,
    }


def _create_temporary_itemset_db(output_dir, dataset_stem, method):
    """Create a unique temporary SQLite path inside the results directory."""
    output_dir.mkdir(parents=True, exist_ok=True)

    descriptor, name = tempfile.mkstemp(
        prefix=f".{dataset_stem}_{method}_",
        suffix=".sqlite",
        dir=output_dir,
    )

    os.close(descriptor)

    return Path(name)


def _remove_temporary_itemset_db(database_path):
    """Remove a temporary SQLite database and any SQLite sidecar files."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        path = Path(str(database_path) + suffix)

        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _close_itemset_store(itemsets, database_path):
    """Close a disk-backed itemset store and remove its temporary files."""
    try:
        close = getattr(itemsets, "close", None)

        if callable(close):
            close()

    finally:
        _remove_temporary_itemset_db(database_path)


def mine_dataset(
    parquet_path,
    specs,
    config,
    graph_pairs,
    graph_k,
    output_dir,
    removed_items,
    gcarm_only=False,
):
    """Discretise and mine one processed HVAC dataset.

    By default, both GC-ARM and unconstrained ARM are executed.
    When ``gcarm_only=True``, only GC-ARM is executed.
    """
    stem = parquet_path.stem

    print(f"\n{'=' * 65}")
    print(f"Dataset: {stem}")
    print(f"{'=' * 65}")

    # ---------------------------------------------------------
    # 1. Load the processed Parquet file.
    # ---------------------------------------------------------

    df = pd.read_parquet(parquet_path)

    print(f"  Loaded rows: {len(df):,}")
    print(f"  Available columns: {len(df.columns)}")

    missing = sorted(set(specs) - set(df.columns))

    if missing:
        raise ValueError(
            f"{stem}: missing {len(missing)} breakpoint variables: {missing}"
        )

    # ---------------------------------------------------------
    # 2. Discretise using the shared breakpoints.
    # ---------------------------------------------------------

    df = df[list(specs.keys())]
    df_discrete = discretise(df, specs)

    # ---------------------------------------------------------
    # 3. Convert rows into transactions.
    # ---------------------------------------------------------

    transactions = to_transactions(df_discrete)

    if len(transactions) != len(df_discrete):
        raise ValueError(
            f"{stem}: transaction count does not match DataFrame rows."
        )

    transaction_count = len(transactions)

    items_before = {
        item
        for transaction in transactions
        for item in transaction
    }

    print(f"  Transactions: {transaction_count:,}")
    print(f"  Unique items before filtering: {len(items_before):,}")

    # ---------------------------------------------------------
    # 4. Apply the shared dropped-item list.
    # ---------------------------------------------------------

    arm_config = config.get("arm", {})

    threshold = float(
        arm_config.get("near_constant_support_threshold", 0.95)
    )

    filtered_transactions, shared_removed_items = apply_item_filter(
        transactions,
        removed_items,
    )

    items_after = {
        item
        for transaction in filtered_transactions
        for item in transaction
    }

    print(f"  Near-constant threshold: {threshold:.2f}")
    print(f"  Removed near-constant items: {len(shared_removed_items)}")
    print(f"  Unique items after filtering: {len(items_after):,}")

    # Release source DataFrames and original transactions.
    del transactions, df_discrete, df
    gc.collect()

    # ---------------------------------------------------------
    # 5. Read the unchanged ARM parameters.
    # ---------------------------------------------------------

    min_support = float(arm_config.get("min_support", 0.02))
    min_confidence = float(arm_config.get("min_confidence", 0.3))
    max_size = int(arm_config.get("max_itemset_size", 3))

    common_metadata = {
        "dataset": stem,
        "source_file": str(parquet_path.relative_to(ROOT)),
        "transaction_count": transaction_count,
        "unique_items_before_filtering": len(items_before),
        "unique_items_after_filtering": len(items_after),
        "near_constant_support_threshold": threshold,
        "near_constant_reference_dataset": "ChillerPlant",
        "removed_near_constant_items": [
            {
                "item": item,
                "support": float(support),
            }
            for item, support in sorted(shared_removed_items.items())
        ],
        "min_support": min_support,
        "min_confidence": min_confidence,
        "max_itemset_size": max_size,
        "breakpoints_file": "results/breakpoints.json",
    }

    # ---------------------------------------------------------
    # 6. Run GC-ARM.
    # ---------------------------------------------------------

    print("\n  Running GC-ARM (SQLite itemset storage)...")

    gc_db_path = _create_temporary_itemset_db(
        output_dir,
        stem,
        "gcarm",
    )

    gc_itemsets = None

    try:
        gc_itemsets, gc_stats = apriori(
            transactions=filtered_transactions,
            min_support=min_support,
            max_size=max_size,
            allowed_pairs=graph_pairs,
            return_stats=True,
            progress=True,
            itemset_store_path=gc_db_path,
        )

        gc_itemset_count = len(gc_itemsets)
        gc_totals = candidate_totals(gc_stats)

        gc_metadata = {
            **common_metadata,
            "method": "gcarm",
            "graph_k": graph_k,
            "allowed_graph_pairs": len(graph_pairs),
        }

        gc_path = output_dir / f"{stem}_gcarm.json"

        gc_saved_counts = save_results(
            gc_path,
            gc_metadata,
            gc_itemsets,
            iter_rules(gc_itemsets, min_confidence),
            gc_stats,
        )

        gc_rule_count = gc_saved_counts["rules"]

    finally:
        _close_itemset_store(gc_itemsets, gc_db_path)

    # The GC-ARM database is now closed and deleted.
    del gc_itemsets, gc_stats
    gc.collect()

    # Prepare the GC-ARM summary row.
    gcarm_summary = {
        "dataset": stem,
        "method": "gcarm",
        "transactions": transaction_count,
        "items_before_filtering": len(items_before),
        "items_after_filtering": len(items_after),
        "removed_near_constant_items": len(shared_removed_items),
        "near_constant_reference_dataset": "ChillerPlant",
        "generated_candidates": gc_totals["generated"],
        "pruned_by_graph": gc_totals["pruned_by_graph"],
        "frequent_candidates": gc_totals["frequent"],
        "frequent_itemsets": gc_itemset_count,
        "association_rules": gc_rule_count,
    }

    # ---------------------------------------------------------
    # GC-ARM-only mode.
    # ---------------------------------------------------------

    if gcarm_only:
        del filtered_transactions
        gc.collect()

        print("\n  Results:")
        print(
            f"    GC-ARM: {gc_itemset_count:,} itemsets, "
            f"{gc_rule_count:,} rules"
        )

        print("    Unconstrained: skipped")

        return [gcarm_summary]

    # ---------------------------------------------------------
    # 7. Run unconstrained Apriori.
    # ---------------------------------------------------------

    print(
        "\n  Running unconstrained baseline "
        "(SQLite itemset storage)..."
    )

    baseline_db_path = _create_temporary_itemset_db(
        output_dir,
        stem,
        "unconstrained",
    )

    baseline = None

    try:
        baseline = unconstrained_baseline(
            transactions=filtered_transactions,
            min_support=min_support,
            min_confidence=min_confidence,
            max_size=max_size,
            progress=True,
            stream_rules=True,
            itemset_store_path=baseline_db_path,
        )

        baseline_itemset_count = len(baseline["itemsets"])

        baseline_totals = candidate_totals(
            baseline["candidate_stats"]
        )

        baseline_metadata = {
            **common_metadata,
            "method": "unconstrained",
            "graph_k": None,
        }

        baseline_path = output_dir / f"{stem}_unconstrained.json"

        baseline_saved_counts = save_results(
            baseline_path,
            baseline_metadata,
            baseline["itemsets"],
            baseline["rules"],
            baseline["candidate_stats"],
        )

        baseline_rule_count = baseline_saved_counts["rules"]

    finally:
        if baseline is not None:
            _close_itemset_store(
                baseline["itemsets"],
                baseline_db_path,
            )
        else:
            _remove_temporary_itemset_db(baseline_db_path)

    # Release baseline and transaction memory.
    del baseline
    del filtered_transactions
    gc.collect()

    # Prepare the unconstrained summary row.
    baseline_summary = {
        "dataset": stem,
        "method": "unconstrained",
        "transactions": transaction_count,
        "items_before_filtering": len(items_before),
        "items_after_filtering": len(items_after),
        "removed_near_constant_items": len(shared_removed_items),
        "near_constant_reference_dataset": "ChillerPlant",
        "generated_candidates": baseline_totals["generated"],
        "pruned_by_graph": baseline_totals["pruned_by_graph"],
        "frequent_candidates": baseline_totals["frequent"],
        "frequent_itemsets": baseline_itemset_count,
        "association_rules": baseline_rule_count,
    }

    print("\n  Results:")
    print(
        f"    GC-ARM: {gc_itemset_count:,} itemsets, "
        f"{gc_rule_count:,} rules"
    )
    print(
        f"    Unconstrained: {baseline_itemset_count:,} itemsets, "
        f"{baseline_rule_count:,} rules"
    )

    return [gcarm_summary, baseline_summary]


def merge_summary_rows(existing_rows, new_rows):
    """Merge summary rows using dataset and method as their unique key.

    Existing rows are retained. A new result replaces an older row with
    the same dataset and method.
    """
    merged = {}

    for row in existing_rows:
        key = (row["dataset"], row["method"])
        merged[key] = row

    for row in new_rows:
        key = (row["dataset"], row["method"])
        merged[key] = row

    return list(merged.values())


def main():
    parser = argparse.ArgumentParser(
        description="Run GC-ARM and unconstrained association rule mining."
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Dataset names without the .parquet extension.",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run mining on every processed Parquet dataset.",
    )

    parser.add_argument(
        "--gcarm-only",
        action="store_true",
        help="Run GC-ARM only; skip unconstrained baseline.",
    )

    args = parser.parse_args()

    if args.all and args.datasets:
        parser.error("Use either --all or --datasets, not both.")

    # ---------------------------------------------------------
    # Load project settings and breakpoints.
    # ---------------------------------------------------------

    config = load_config()
    specs = load_breakpoints()

    data_dir = ROOT / config.get("data", {}).get(
        "processed_dir",
        "data/processed",
    )

    output_dir = ROOT / "results" / "rules"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Select datasets.
    # ---------------------------------------------------------

    if args.all:
        parquet_files = sorted(data_dir.glob("*.parquet"))

    else:
        dataset_names = args.datasets or DEFAULT_DATASETS
        parquet_files = []

        for name in dataset_names:
            stem = Path(name).stem
            path = data_dir / f"{stem}.parquet"

            if not path.exists():
                raise FileNotFoundError(
                    f"Processed dataset not found: {path}"
                )

            parquet_files.append(path)

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet datasets found in {data_dir}"
        )

    # ---------------------------------------------------------
    # Identify near-constant items ONCE using the fault-free dataset.
    # The same dropped-item list is applied to every selected dataset.
    # ---------------------------------------------------------

    arm_config = config.get("arm", {})

    threshold = float(
        arm_config.get("near_constant_support_threshold", 0.95)
    )

    reference_path = data_dir / "ChillerPlant.parquet"

    if not reference_path.exists():
        raise FileNotFoundError(
            "Fault-free reference dataset not found. Expected: "
            f"{reference_path}"
        )

    shared_removed_items = identify_reference_items(
        parquet_path=reference_path,
        specs=specs,
        threshold=threshold,
    )

    # ---------------------------------------------------------
    # Build the HVAC graph and allowed variable pairs.
    # ---------------------------------------------------------

    graph_k = int(config.get("graph", {}).get("k", 2))

    graph = build_hvac_graph()
    graph_pairs = allowed_pairs(graph, graph_k)

    print("\nHVAC ASSOCIATION RULE MINING")
    print("----------------------------")
    print(f"Datasets: {len(parquet_files)}")
    print(f"Breakpoint variables: {len(specs)}")
    print(f"Graph k: {graph_k}")
    print(f"Allowed graph pairs: {len(graph_pairs)}")
    print("Near-constant reference: ChillerPlant")
    print(f"Shared items removed: {len(shared_removed_items):,}")
    print(f"Output directory: {output_dir.relative_to(ROOT)}")

    if args.gcarm_only:
        print("Mining mode: GC-ARM only")
    else:
        print("Mining mode: GC-ARM + unconstrained")

    # ---------------------------------------------------------
    # Mine each selected dataset.
    # ---------------------------------------------------------

    new_summary_rows = []

    for parquet_path in parquet_files:
        rows = mine_dataset(
            parquet_path=parquet_path,
            specs=specs,
            config=config,
            graph_pairs=graph_pairs,
            graph_k=graph_k,
            output_dir=output_dir,
            removed_items=shared_removed_items,
            gcarm_only=args.gcarm_only,
        )

        new_summary_rows.extend(rows)

    # ---------------------------------------------------------
    # Merge summaries in GC-ARM-only mode.
    #
    # This preserves previous results for other datasets and methods.
    # Normal mode retains the original behaviour and creates a fresh
    # summary for the selected datasets.
    # ---------------------------------------------------------

    summary_json = output_dir / "mining_summary.json"
    summary_csv = output_dir / "mining_summary.csv"

    if args.gcarm_only and summary_json.exists():
        with summary_json.open("r", encoding="utf-8") as file:
            existing_summary_rows = json.load(file)

        if not isinstance(existing_summary_rows, list):
            raise ValueError(
                "Existing mining_summary.json must contain a list."
            )

        summary_rows = merge_summary_rows(
            existing_summary_rows,
            new_summary_rows,
        )

    else:
        summary_rows = new_summary_rows

    if not summary_rows:
        raise ValueError("No mining summary rows were generated.")

    # ---------------------------------------------------------
    # Save the experiment summaries.
    # ---------------------------------------------------------

    with summary_json.open("w", encoding="utf-8") as file:
        json.dump(
            summary_rows,
            file,
            indent=2,
            ensure_ascii=False,
        )

    with summary_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n{'=' * 65}")
    print("MINING COMPLETED")
    print(f"{'=' * 65}")
    print(f"Summary JSON: {summary_json.relative_to(ROOT)}")
    print(f"Summary CSV:  {summary_csv.relative_to(ROOT)}")
    print(f"Summary rows: {len(summary_rows)}")


if __name__ == "__main__":
    main()
