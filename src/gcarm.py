"""Graph-constrained association rule mining with batched Apriori.

The unconstrained baseline uses the same algorithm with graph pruning disabled.

For large runs, Apriori can store frequent itemsets in SQLite instead of
keeping every level in a Python dictionary. The current frequent level remains
in memory for candidate generation; older levels are stored on disk and are
looked up when association rules are generated.
"""

from collections import OrderedDict
from collections.abc import MutableMapping
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3

_EPS = 1e-12
DEFAULT_CANDIDATE_BATCH_SIZE = 5000
DEFAULT_PROGRESS_EVERY = 100_000
DEFAULT_SUPPORT_CACHE_SIZE = 50_000
_MISSING = object()


def _variable(item):
    """Extract the variable name from an item such as CHL_DT_1=low."""
    return item.split("=", 1)[0]


def _has_repeated_variable(itemset):
    """Check whether an itemset contains multiple values of one variable."""
    variables = [_variable(item) for item in itemset]
    return len(variables) != len(set(variables))


def _validate_threshold(value, name):
    """Validate a support or confidence threshold."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


# ---------------------------------------------------------------------------
# Disk-backed frequent-itemset storage
# ---------------------------------------------------------------------------

class SQLiteItemsetStore(MutableMapping):
    """Mapping-like frequent-itemset store backed by a temporary SQLite DB.

    Itemsets are stored as canonical JSON keys. Supports for itemsets smaller
    than the maximum mining size are cached in memory because rule generation
    repeatedly needs these subset supports. The largest level remains on disk.
    """

    def __init__(
        self,
        database_path,
        cache_size=DEFAULT_SUPPORT_CACHE_SIZE,
        cache_max_itemset_size=0,
        commit_interval=50_000,
    ):
        _validate_positive_int(cache_size, "cache_size")
        _validate_positive_int(commit_interval, "commit_interval")
        if (
            isinstance(cache_max_itemset_size, bool)
            or not isinstance(cache_max_itemset_size, int)
            or cache_max_itemset_size < 0
        ):
            raise ValueError("cache_max_itemset_size must be a non-negative integer")

        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_size = cache_size
        self.cache_max_itemset_size = cache_max_itemset_size
        self.commit_interval = commit_interval
        self._support_cache = {}
        self._fallback_cache = OrderedDict()
        self._pending_rows = 0
        self._closed = False

        self._connection = sqlite3.connect(str(self.database_path))
        # This database is a disposable intermediate, not a durable user file.
        # Disabling journaling/sync avoids a large write-ahead log during mining.
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-16384")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS frequent_itemsets (
                itemset_key TEXT PRIMARY KEY,
                itemset_size INTEGER NOT NULL,
                support REAL NOT NULL
            ) WITHOUT ROWID
            """
        )
        self._connection.execute("DELETE FROM frequent_itemsets")
        self._connection.commit()

    @staticmethod
    def _encode(itemset):
        return json.dumps(
            sorted(itemset),
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _decode(encoded):
        return frozenset(json.loads(encoded))

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("SQLiteItemsetStore is already closed")

    def add_many(self, records):
        """Insert a bounded batch and cache the lower-level support values."""
        self._ensure_open()
        rows = []
        cache_rows = []
        for itemset, support in records:
            encoded = self._encode(itemset)
            value = float(support)
            rows.append((encoded, len(itemset), value))
            if len(itemset) <= self.cache_max_itemset_size:
                cache_rows.append((encoded, value))

        if not rows:
            return

        self._connection.executemany(
            """
            INSERT OR REPLACE INTO frequent_itemsets
                (itemset_key, itemset_size, support)
            VALUES (?, ?, ?)
            """,
            rows,
        )
        for encoded, value in cache_rows:
            self._support_cache[encoded] = value
            self._fallback_cache.pop(encoded, None)

        self._pending_rows += len(rows)
        if self._pending_rows >= self.commit_interval:
            self.commit()

    def commit(self):
        self._ensure_open()
        self._connection.commit()
        self._pending_rows = 0

    def __getitem__(self, itemset):
        self._ensure_open()
        cached = self.get(itemset, _MISSING)
        if cached is _MISSING:
            raise KeyError(itemset)
        return cached

    def get(self, itemset, default=None):
        """Get support; lower-level itemsets use the in-memory support cache."""
        self._ensure_open()
        encoded = self._encode(itemset)

        if encoded in self._support_cache:
            return self._support_cache[encoded]

        cached = self._fallback_cache.get(encoded, _MISSING)
        if cached is not _MISSING:
            self._fallback_cache.move_to_end(encoded)
            return default if cached is None else cached

        row = self._connection.execute(
            "SELECT support FROM frequent_itemsets WHERE itemset_key = ?",
            (encoded,),
        ).fetchone()
        value = None if row is None else float(row[0])
        self._fallback_cache[encoded] = value
        if len(self._fallback_cache) > self.cache_size:
            self._fallback_cache.popitem(last=False)
        return default if value is None else value

    def __setitem__(self, itemset, support):
        self.add_many(((itemset, support),))

    def __delitem__(self, itemset):
        self._ensure_open()
        encoded = self._encode(itemset)
        cursor = self._connection.execute(
            "DELETE FROM frequent_itemsets WHERE itemset_key = ?",
            (encoded,),
        )
        self._connection.commit()
        self._support_cache.pop(encoded, None)
        self._fallback_cache.pop(encoded, None)
        if cursor.rowcount == 0:
            raise KeyError(itemset)

    def __iter__(self):
        for itemset, _support in self.items():
            yield itemset

    def __len__(self):
        self._ensure_open()
        row = self._connection.execute(
            "SELECT COUNT(*) FROM frequent_itemsets"
        ).fetchone()
        return int(row[0])

    def __contains__(self, itemset):
        return self.get(itemset, _MISSING) is not _MISSING

    def items(self):
        """Yield itemset/support pairs without materialising the full table."""
        self._ensure_open()
        cursor = self._connection.execute(
            "SELECT itemset_key, support FROM frequent_itemsets"
        )
        try:
            for encoded, support in cursor:
                yield self._decode(encoded), float(support)
        finally:
            cursor.close()

    def clear(self):
        self._ensure_open()
        self._connection.execute("DELETE FROM frequent_itemsets")
        self._connection.commit()
        self._support_cache.clear()
        self._fallback_cache.clear()
        self._pending_rows = 0

    def close(self, delete=False):
        """Close the database; optionally delete this temporary database file."""
        if self._closed:
            if delete:
                self._delete_database_files()
            return
        try:
            self.commit()
        finally:
            self._connection.close()
            self._support_cache.clear()
            self._fallback_cache.clear()
            self._closed = True
        if delete:
            self._delete_database_files()

    def _delete_database_files(self):
        for suffix in ("", "-wal", "-shm", "-journal"):
            path = Path(str(self.database_path) + suffix)
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        # Best-effort connection cleanup; callers should explicitly close().
        try:
            self.close()
        except Exception:
            pass

def _store_records(store, records):
    """Write a small batch to either the normal dict or SQLite store."""
    if isinstance(store, SQLiteItemsetStore):
        store.add_many(records)
    else:
        store.update(dict(records))


# ---------------------------------------------------------------------------
# Vertical bitset support counting
# ---------------------------------------------------------------------------

def _build_vertical_index(transactions):
    """Map each item to a bitset of transactions containing that item."""
    n_transactions = len(transactions)
    if n_transactions == 0:
        return {}

    n_bytes = (n_transactions + 7) // 8
    buffers = {}

    for transaction_id, transaction in enumerate(transactions):
        byte_index, bit_offset = divmod(transaction_id, 8)
        bit = 1 << bit_offset

        for item in transaction:
            buffer = buffers.get(item)
            if buffer is None:
                buffer = bytearray(n_bytes)
                buffers[item] = buffer
            buffer[byte_index] |= bit

    return {
        item: int.from_bytes(buffer, byteorder="little", signed=False)
        for item, buffer in buffers.items()
    }


def _count_support(candidates, transactions, vertical_index=None):
    """Calculate support using intersections of vertical bitsets."""
    if len(transactions) == 0:
        return {}

    if vertical_index is None:
        vertical_index = _build_vertical_index(transactions)

    n_transactions = len(transactions)
    supports = {}

    for candidate in candidates:
        candidate_items = iter(candidate)

        try:
            first_item = next(candidate_items)
        except StopIteration:
            supports[candidate] = 1.0
            continue

        mask = vertical_index.get(first_item, 0)
        for item in candidate_items:
            mask &= vertical_index.get(item, 0)
            if mask == 0:
                break

        supports[candidate] = mask.bit_count() / n_transactions

    return supports


# ---------------------------------------------------------------------------
# Batched candidate generation
# ---------------------------------------------------------------------------

def _iter_candidate_batches(
    frequent_prev,
    k,
    allowed_pairs=None,
    batch_size=DEFAULT_CANDIDATE_BATCH_SIZE,
):
    """Yield bounded candidate batches and candidate-stat deltas.

    Each yield is (candidate_batch, generated_delta, graph_pruned_delta).

    `generated` counts candidates after repeated-variable and standard
    Apriori subset pruning, but before graph pruning.

    Prefix joining only compares (k-1)-itemsets sharing their first k-2
    sorted items. Candidates are never accumulated for the whole level.
    """
    _validate_positive_int(batch_size, "batch_size")
    if k < 2:
        raise ValueError("Candidate size k must be at least 2")

    # Apriori passes a set of the previous frequent level. Reuse it rather
    # than making another full copy. Keep compatibility with other iterables.
    prev_set = (
        frequent_prev
        if isinstance(frequent_prev, (set, frozenset))
        else set(frequent_prev)
    )
    groups = {}

    for itemset in prev_set:
        ordered = tuple(sorted(itemset))
        if len(ordered) != k - 1:
            continue
        groups.setdefault(ordered[:-1], []).append(ordered[-1])

    batch = []
    generated_delta = 0
    graph_pruned_delta = 0

    for prefix in sorted(groups):
        last_items = sorted(groups[prefix])

        for left, right in combinations(last_items, 2):
            candidate = frozenset((*prefix, left, right))

            if _has_repeated_variable(candidate):
                continue

            if not all(
                frozenset(subset) in prev_set
                for subset in combinations(candidate, k - 1)
            ):
                continue

            generated_delta += 1

            if allowed_pairs is not None:
                variables = sorted(_variable(item) for item in candidate)
                violates_graph = any(
                    frozenset((var1, var2)) not in allowed_pairs
                    for var1, var2 in combinations(variables, 2)
                )
                if violates_graph:
                    graph_pruned_delta += 1
                    continue

            batch.append(candidate)

            if len(batch) >= batch_size:
                yield batch, generated_delta, graph_pruned_delta
                batch = []
                generated_delta = 0
                graph_pruned_delta = 0

    if batch or generated_delta or graph_pruned_delta:
        yield batch, generated_delta, graph_pruned_delta


def _generate_candidates(
    frequent_prev,
    k,
    allowed_pairs=None,
    return_stats=False,
):
    """Compatibility wrapper that collects a complete candidate level.

    `apriori()` uses the streaming generator directly to limit peak memory.
    """
    candidates = set()
    generated = 0
    pruned_by_graph = 0

    for batch, generated_delta, graph_pruned_delta in _iter_candidate_batches(
        frequent_prev, k, allowed_pairs=allowed_pairs
    ):
        candidates.update(batch)
        generated += generated_delta
        pruned_by_graph += graph_pruned_delta

    stats = {
        "generated": generated,
        "pruned_by_graph": pruned_by_graph,
    }
    if return_stats:
        return candidates, stats
    return candidates


# ---------------------------------------------------------------------------
# Apriori
# ---------------------------------------------------------------------------

def apriori(
    transactions,
    min_support,
    max_size=4,
    allowed_pairs=None,
    return_stats=False,
    candidate_batch_size=DEFAULT_CANDIDATE_BATCH_SIZE,
    progress=False,
    progress_every=DEFAULT_PROGRESS_EVERY,
    itemset_store_path=None,
):
    """Run Apriori with optional graph pruning and batched candidate checks.

    By default, the return value remains a normal dict for backwards
    compatibility. If `itemset_store_path` is supplied, frequent itemsets are
    stored in SQLite and the returned object is a SQLiteItemsetStore.

    Only the previous frequent level is retained in RAM for candidate
    generation. Candidate batches are discarded immediately after counting.
    """
    _validate_threshold(min_support, "min_support")
    _validate_positive_int(max_size, "max_size")
    _validate_positive_int(candidate_batch_size, "candidate_batch_size")
    _validate_positive_int(progress_every, "progress_every")

    result = (
        SQLiteItemsetStore(
            itemset_store_path,
            cache_max_itemset_size=max_size - 1,
        )
        if itemset_store_path is not None
        else {}
    )
    candidate_stats = {}

    transactions = [frozenset(transaction) for transaction in transactions]
    if not transactions:
        return (result, candidate_stats) if return_stats else result

    vertical_index = _build_vertical_index(transactions)

    # Level 1.
    items = {frozenset((item,)) for item in vertical_index}
    support = _count_support(items, transactions, vertical_index)

    frequent = set()
    level_records = []
    for candidate, value in support.items():
        if value >= min_support - _EPS:
            level_records.append((candidate, value))
            frequent.add(candidate)
    _store_records(result, level_records)
    if isinstance(result, SQLiteItemsetStore):
        result.commit()
    del level_records
    del support

    candidate_stats[1] = {
        "generated": len(items),
        "pruned_by_graph": 0,
        "frequent": len(frequent),
    }

    if progress:
        print(
            f"    Level 1: {len(items):,} generated, "
            f"{len(frequent):,} frequent",
            flush=True,
        )

    # Levels 2 through max_size.
    k = 2
    while frequent and k <= max_size:
        level_generated = 0
        level_graph_pruned = 0
        level_frequent = set()
        level_frequent_count = 0
        next_progress = progress_every

        batches = _iter_candidate_batches(
            frequent,
            k,
            allowed_pairs=allowed_pairs,
            batch_size=candidate_batch_size,
        )

        for batch, generated_delta, graph_pruned_delta in batches:
            level_generated += generated_delta
            level_graph_pruned += graph_pruned_delta

            if batch:
                batch_support = _count_support(
                    batch,
                    transactions,
                    vertical_index,
                )
                frequent_batch = []

                for candidate, value in batch_support.items():
                    if value >= min_support - _EPS:
                        frequent_batch.append((candidate, value))
                        level_frequent_count += 1

                        # The final level is never used to generate another
                        # level, so do not retain a redundant key set for it.
                        if k < max_size:
                            level_frequent.add(candidate)

                _store_records(result, frequent_batch)
                del frequent_batch
                del batch_support

            if progress and level_generated >= next_progress:
                print(
                    f"    Level {k}: {level_generated:,} generated so far; "
                    f"{level_graph_pruned:,} graph-pruned",
                    flush=True,
                )
                while next_progress <= level_generated:
                    next_progress += progress_every

        frequent = level_frequent
        if isinstance(result, SQLiteItemsetStore):
            result.commit()

        candidate_stats[k] = {
            "generated": level_generated,
            "pruned_by_graph": level_graph_pruned,
            "frequent": level_frequent_count,
        }

        if progress:
            print(
                f"    Level {k} complete: {level_generated:,} generated, "
                f"{level_graph_pruned:,} graph-pruned, "
                f"{level_frequent_count:,} frequent",
                flush=True,
            )

        k += 1

    if isinstance(result, SQLiteItemsetStore):
        result.commit()

    if return_stats:
        return result, candidate_stats
    return result


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------

def iter_rules(itemsets, min_confidence):
    """Yield association rules one at a time without storing or sorting them.

    Works with both ordinary dictionaries and SQLiteItemsetStore. With the
    SQLite store, itemsets are read incrementally; proper-subset supports are
    served from the in-memory cache, avoiding millions of individual SQL reads.
    """
    _validate_threshold(min_confidence, "min_confidence")

    for itemset, support_value in itemsets.items():
        if len(itemset) < 2:
            continue

        ordered_items = sorted(itemset)
        # The same proper subset appears as an antecedent in one partition
        # and a consequent in another. Resolve each subset only once per
        # source itemset, then reuse the value for its complementary split.
        subset_supports = {}

        def get_subset_support(subset):
            if subset not in subset_supports:
                subset_supports[subset] = itemsets.get(subset)
            return subset_supports[subset]

        for size in range(1, len(itemset)):
            for antecedent_items in combinations(ordered_items, size):
                antecedent = frozenset(antecedent_items)
                consequent = itemset - antecedent

                antecedent_support = get_subset_support(antecedent)
                consequent_support = get_subset_support(consequent)

                if antecedent_support is None or consequent_support is None:
                    continue
                if antecedent_support <= 0 or consequent_support <= 0:
                    continue

                confidence = support_value / antecedent_support
                if confidence < min_confidence - _EPS:
                    continue

                lift = confidence / consequent_support
                yield {
                    "antecedent": tuple(sorted(antecedent)),
                    "consequent": tuple(sorted(consequent)),
                    "support": float(support_value),
                    "confidence": float(confidence),
                    "lift": float(lift),
                }


def generate_rules(itemsets, min_confidence):
    """Generate and sort association rules (compatibility API).

    For large runs, use iter_rules() and stream the yielded rules to disk
    instead of collecting and sorting them all in memory.
    """
    rules = list(iter_rules(itemsets, min_confidence))
    rules.sort(
        key=lambda rule: (
            -rule["confidence"],
            -rule["lift"],
            rule["antecedent"],
            rule["consequent"],
        )
    )
    return rules


# ---------------------------------------------------------------------------
# Unconstrained baseline
# ---------------------------------------------------------------------------

def unconstrained_baseline(
    transactions,
    min_support,
    min_confidence,
    max_size=4,
    candidate_batch_size=DEFAULT_CANDIDATE_BATCH_SIZE,
    progress=True,
    stream_rules=False,
    itemset_store_path=None,
):
    """Run ordinary Apriori without graph constraints.

    Uses the same parameters as GC-ARM. Candidate generation and support
    counting are batched; graph pruning is disabled.

    Set `stream_rules=True` to return a lazy rule iterator. Supply
    `itemset_store_path` to keep frequent itemsets in SQLite rather than RAM.
    When using SQLite, close result["itemsets"] after consuming the rules and
    finishing serialization.
    """
    itemsets, candidate_stats = apriori(
        transactions=transactions,
        min_support=min_support,
        max_size=max_size,
        allowed_pairs=None,
        return_stats=True,
        candidate_batch_size=candidate_batch_size,
        progress=progress,
        itemset_store_path=itemset_store_path,
    )
    rules = (
        iter_rules(itemsets, min_confidence)
        if stream_rules
        else generate_rules(itemsets, min_confidence)
    )

    return {
        "itemsets": itemsets,
        "rules": rules,
        "candidate_stats": candidate_stats,
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    transactions = [
        {"dT=low", "P=low", "OA=cool"},
        {"dT=low", "P=low", "OA=cool"},
        {"dT=normal", "P=high", "OA=hot"},
        {"dT=low", "P=low", "OA=cool"},
        {"dT=normal", "P=high", "OA=hot"},
        {"dT=low", "P=high", "OA=hot"},
    ]

    min_support = 0.3
    min_confidence = 0.6
    max_size = 4

    itemsets, stats = apriori(
        transactions,
        min_support,
        max_size=max_size,
        return_stats=True,
    )

    print("\nFREQUENT ITEMSETS")
    print("-----------------")
    for itemset, support_value in sorted(
        itemsets.items(),
        key=lambda pair: (
            len(pair[0]),
            -pair[1],
            tuple(sorted(pair[0])),
        ),
    ):
        print(
            f"{len(itemset):>4}  {support_value:>7.3f}  "
            f"{{{', '.join(sorted(itemset))}}}"
        )

    print("\nCANDIDATE STATISTICS")
    print("--------------------")
    print(
        f"{'Level':<10}{'Generated':<15}"
        f"{'Graph-pruned':<17}{'Frequent':<12}"
    )
    for level, values in sorted(stats.items()):
        print(
            f"{level:<10}{values['generated']:<15}"
            f"{values['pruned_by_graph']:<17}{values['frequent']:<12}"
        )

    rules = generate_rules(itemsets, min_confidence)
    print(f"\nAssociation rules: {len(rules)}")
    for rule in rules:
        print(
            f"{rule['antecedent']} -> {rule['consequent']} "
            f"| Support: {rule['support']:.3f} "
            f"| Confidence: {rule['confidence']:.3f} "
            f"| Lift: {rule['lift']:.3f}"
        )

    baseline = unconstrained_baseline(
        transactions,
        min_support,
        min_confidence,
        max_size=max_size,
    )
    print(
        f"\nUnconstrained baseline: {len(baseline['itemsets'])} frequent "
        f"itemsets, {len(baseline['rules'])} rules"
    )
