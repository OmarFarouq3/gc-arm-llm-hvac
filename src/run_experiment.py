"""End-to-end experiment: labelled rules -> LLM diagnosis (paper baseline and our
improvement) -> metrics, plus the threshold baseline on the same rules.

Pipeline
1. Evaluation set: for each fault file in labels.FAULT_FILES, load the labelled GC-ARM
   rules (results/labels/<stem>_labels.json; if missing they are labelled here from
   results/rules/<stem>_gcarm.json). Ambiguous rules (label None) are left out. A fixed
   random sample of at most `max_rules_per_file` rules is taken per file, keeping at least
   `min_anomaly_per_file` anomaly rules when the file has them.
2. Every version ("arm") diagnoses the SAME rules:
       paper_norag  no knowledge, temperature 0.7, 3 runs         (paper Table 2, without RAG)
       paper_rag    RAG,          temperature 0.7, 3 runs         (paper Table 2, with RAG)
       confounder   RAG + confounder evidence, 3 runs             (our improvement, part 1)
       vote         RAG, majority vote over 5 runs                (our improvement, part 2)
       full         RAG + confounder evidence + majority vote     (our improvement)
   The plant's normal operating ranges (config.yaml -> llm.plant_context) are added to the
   context of every arm, so the comparison stays fair.
3. Scores (src/evaluate.py): accuracy, FAR, MAR, macro-F1, consistency between runs,
   and binary detection accuracy; the threshold baseline (src/baseline_threshold.py) is
   scored on the same rules (paper Table 3).
   Two estimators, on purpose: a NON-vote arm is scored as the MEAN over its runs (the
   paper reports mean +/- std over 3 runs); a VOTE arm is scored on its ONE majority-vote
   prediction, because the vote is the method. The significance tests use the same
   convention (all runs of a non-vote arm, the single vote prediction of a vote arm).
4. Cache safety: every llm_<arm>.csv stores a fingerprint (llm_diagnose.prompt_fingerprint)
   of all prompts the arm sends (rule set, retrieved knowledge, glossary, plant context,
   confounder lines, instructions) plus model, temperature, top_p and runs. A cached table
   is reused only when its fingerprint matches; otherwise the run stops BEFORE any LLM
   call and asks for --force (re-run) instead of silently scoring stale answers.

Outputs (results/tables/): llm_<arm>.csv (raw answers), experiment_rules.csv (the
evaluation set), experiment_summary.csv (one row per arm + threshold baseline),
significance.csv (paired bootstrap on all runs + run-level McNemar: paper_rag vs paper_norag,
each improvement arm vs paper_rag with Holm correction).

Run:
    python -m src.run_experiment --dry-run              # fake LLM, tests the pipeline
    python -m src.run_experiment --arms paper_norag paper_rag
    python -m src.run_experiment                        # all arms (cached arms are reused)
    python -m src.run_experiment --export-handcheck     # 50 rules for the blind hand check

The LLM never sees the fault name, the file, the ground-truth label or the fault-free
statistics: only the rule, its support / confidence / lift, and the context.

Owner: Omar (team lead)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import discretise as dz
from src import evaluate as ev
from src import labels as lb

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

DEFAULTS = {
    "max_rules_per_file": 40,     # our choice: 8 files x 40 = 320 rules (paper: 296)
    "min_anomaly_per_file": 10,   # our choice: keep anomalies represented in every file
    "seed": 42,
    "handcheck_size": 50,         # labelling_scheme.md section 5
}

ARMS = {
    "paper_norag": {"rag": False, "confounder": False, "vote": False},
    "paper_rag":   {"rag": True,  "confounder": False, "vote": False},
    "confounder":  {"rag": True,  "confounder": True,  "vote": False},
    "vote":        {"rag": True,  "confounder": False, "vote": True},
    "full":        {"rag": True,  "confounder": True,  "vote": True},
    # v2 (designed after the development run, see src/analyse_confounder.py): the line
    # "the association still holds ... not explained by weather alone" made the model flag
    # 85% of those rules as anomalies. v2 keeps only the "explained by weather" line and
    # says nothing otherwise. Evaluated on a FRESH rule sample (--seed), not the dev set.
    "confounder_v2": {"rag": True, "confounder": "confounded_only", "vote": False},
    "full_v2":       {"rag": True, "confounder": "confounded_only", "vote": True},
}
ORIGINAL_ARMS = ["paper_norag", "paper_rag", "confounder", "vote", "full"]


# ---------------------------------------------------------------------------
# Settings and data
# ---------------------------------------------------------------------------

def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}


def settings(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    s = dict(DEFAULTS)
    s.update(cfg.get("experiment") or {})
    llm = cfg.get("llm") or {}
    imp = cfg.get("improvement") or {}
    s["runs"] = int(llm.get("runs", 3))
    s["temperature"] = float(llm.get("temperature", 0.7))
    s["plant_context"] = list(llm.get("plant_context") or [])
    s["vote_runs"] = int(imp.get("vote_runs", 5))
    vt = imp.get("vote_temperature")
    s["vote_temperature"] = s["temperature"] if vt is None else float(vt)
    s["confounder_vars"] = list(imp.get("confounder_vars") or ["OA_TEMP", "OA_TEMP_WB"])
    return s


def _load_processed(stem: str) -> pd.DataFrame:
    folder = ROOT / ((load_config().get("data") or {}).get("processed_dir", "data/processed"))
    for ext, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        p = folder / f"{stem}{ext}"
        if p.exists():
            return reader(p)
    raise FileNotFoundError(f"{stem}.parquet not found in {folder} - run python -m src.preprocess")


_TX_CACHE: dict[str, list] = {}


def transactions(stem: str, specs: dict) -> list[frozenset]:
    """Discretised transactions of one processed file (same breakpoints for every file)."""
    if stem not in _TX_CACHE:
        df = _load_processed(stem)
        d = dz.discretise(df[[c for c in specs if c in df.columns]], specs)
        _TX_CACHE[stem] = [frozenset(t) for t in dz.to_transactions(d)]
    return _TX_CACHE[stem]


def load_specs() -> dict:
    return json.loads((ROOT / "results" / "breakpoints.json").read_text(encoding="utf-8"))


def labelled_rules(fault: str, stem: str, specs: dict) -> list[dict]:
    """Labelled rules of one fault file; labelled here if Nawaf's output is missing."""
    path = ROOT / "results" / "labels" / f"{stem}_labels.json"
    if path.exists():
        return lb.load_rules(path)
    rules_path = ROOT / "results" / "rules" / f"{stem}_gcarm.json"
    if not rules_path.exists():
        raise FileNotFoundError(f"neither {path.name} nor {rules_path.name} exists - run python -m src.mine")
    labelled, counts = lb.label_rules(lb.load_rules(rules_path), transactions("ChillerPlant", specs), fault)
    print(f"  labelled {stem}: {counts}")
    return labelled


def sample_rules(rules: list[dict], n: int, min_anomaly: int, seed: int) -> list[dict]:
    """Fixed random sample of labelled rules, keeping at least `min_anomaly` anomalies."""
    rng = random.Random(seed)
    scored = [r for r in rules if r.get("label") is not None]
    if len(scored) <= n:
        return scored
    anomalies = [r for r in scored if r["label"] != 0]
    normals = [r for r in scored if r["label"] == 0]
    k_anom = min(len(anomalies), max(min_anomaly, round(n * len(anomalies) / len(scored))))
    k_norm = min(len(normals), n - k_anom)
    return rng.sample(anomalies, k_anom) + rng.sample(normals, k_norm)


def _rule_key(file: str, antecedent, consequent) -> tuple:
    a = antecedent if isinstance(antecedent, str) else " AND ".join(antecedent)
    c = consequent if isinstance(consequent, str) else " AND ".join(consequent)
    return (file, a, c)


def dev_rule_keys() -> set:
    """Rules of the development run (results/tables/experiment_rules.csv)."""
    path = ROOT / "results" / "tables" / "experiment_rules.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return {_rule_key(r.file, r.antecedent, r.consequent) for r in df.itertuples()}


def evaluation_set(s: dict, specs: dict) -> list[dict]:
    exclude = s.get("exclude_keys") or set()
    rows = []
    for fault, stem in lb.FAULT_FILES.items():
        pool = [r for r in labelled_rules(fault, stem, specs)
                if _rule_key(stem, r["antecedent"], r["consequent"]) not in exclude]
        rules = sample_rules(pool, s["max_rules_per_file"],
                             s["min_anomaly_per_file"], s["seed"])
        for r in rules:
            rows.append({**r, "fault": fault, "file": stem})
    return rows


# ---------------------------------------------------------------------------
# Context lines
# ---------------------------------------------------------------------------

def confounder_line(rule: dict, s: dict, specs: dict, mode: str = "both") -> str | None:
    """One line of evidence from the confounder check, computed on the file the rule was
    mined from (the operator's own data). No line when there is nothing to say.

    mode "both" (v1): a line for "confounded" AND for "association holds".
    mode "confounded_only" (v2): a line only when the rule is likely explained by weather.
    """
    from src import improvement as im
    tx = transactions(rule["file"], specs)
    results = [(v, im.flag_confounded(rule, tx, v)) for v in s["confounder_vars"]]
    applicable = [(v, r) for v, r in results if r.get("applicable", True)]
    if not applicable:
        return None
    names = {"OA_TEMP": "outdoor dry-bulb temperature", "OA_TEMP_WB": "outdoor wet-bulb temperature"}
    for v, r in applicable:
        if r["confounded"]:
            return (f"Confounder check: within narrow bands of {names.get(v, v)} this rule's lift is "
                    f"{r['stratified_lift']:.2f} (overall {r['pooled_lift']:.2f}); the association is "
                    f"likely explained by weather rather than by the plant itself.")
    if mode == "confounded_only":
        return None
    held = [(v, r) for v, r in applicable if r["reason"] == "association holds within bins"]
    if len(held) == len(applicable):
        lifts = ", ".join(f"{r['stratified_lift']:.2f}" for _, r in held)
        return (f"Confounder check: the association still holds within narrow bands of outdoor "
                f"temperature (within-band lift {lifts}), so it is not explained by weather alone.")
    return None


def make_extra_lines(arm: dict, s: dict, specs: dict):
    def fn(rule):
        lines = list(s["plant_context"])
        if arm["confounder"]:
            mode = "confounded_only" if arm["confounder"] == "confounded_only" else "both"
            line = confounder_line(rule, s, specs, mode)
            if line:
                lines.append(line)
        return lines
    return fn


# ---------------------------------------------------------------------------
# Running and scoring
# ---------------------------------------------------------------------------

def _prompt_rules(rules: list[dict]) -> list[dict]:
    """Only what the LLM may see."""
    keep = ("antecedent", "consequent", "support", "confidence", "lift")
    return [{k: r[k] for k in keep if k in r} for r in rules]


def plan_arm(name: str, rules: list[dict], s: dict, specs: dict) -> dict:
    """Build the arm's prompts (retrieval included, no LLM call) and their fingerprint.

    Returns {"name", "prompt_rules", "prompts", "runs", "temperature", "fingerprint",
    "path", "status"} with status
      "cached"  llm_<arm>.csv exists and was made from exactly these prompts/settings
      "new"     no table yet
      "stale"   a table exists but its fingerprint differs (or it has none: made before
                fingerprinting); it must not be scored against the current rules.
    """
    from src import llm_diagnose as llm
    arm = ARMS[name]
    extra = make_extra_lines(arm, s, specs)
    prompt_rules = _prompt_rules(rules)
    # extra_lines_fn receives the prompt rule; look the full rule up by position
    lookup = {id(pr): rules[i] for i, pr in enumerate(prompt_rules)}
    prompts = llm.build_prompts(prompt_rules, arm["rag"], lambda pr: extra(lookup[id(pr)]))
    runs = s["vote_runs"] if arm["vote"] else s["runs"]
    temperature = s["vote_temperature"] if arm["vote"] else s["temperature"]
    fp = llm.prompt_fingerprint(prompts, runs, temperature, keys=[r.get("file") for r in rules])
    path = TABLES / f"llm_{name}.csv"
    status = "new"
    if path.exists():
        cached = pd.read_csv(path, usecols=lambda c: c in ("fingerprint", "rule_id"))
        stored = set(cached["fingerprint"].dropna().astype(str)) if "fingerprint" in cached else set()
        status = "cached" if stored == {fp} else "stale"
    return {"name": name, "prompt_rules": prompt_rules, "prompts": prompts, "runs": runs,
            "temperature": temperature, "fingerprint": fp, "path": path, "status": status}


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def stale_message(plans: list[dict]) -> str:
    lines = ["These cached LLM tables were NOT made from the current rules / prompts / settings:"]
    for p in plans:
        lines.append(f"  {_rel(p['path'])}  (current fingerprint {p['fingerprint']})")
    lines.append("Scoring them would mix old answers with the current evaluation set. Re-run these "
                 "arms with --force (this calls the LLM), or move the files away to keep them.")
    return "\n".join(lines)


def run_arm(plan: dict, force: bool = False) -> pd.DataFrame:
    """Reuse the cached table if its fingerprint matches, else call the LLM (see plan_arm)."""
    from src import llm_diagnose as llm
    if plan["status"] == "cached" and not force:
        print(f"  {plan['name']}: reusing {_rel(plan['path'])} "
              f"(fingerprint {plan['fingerprint']})")
        return pd.read_csv(plan["path"])
    if plan["status"] == "stale" and not force:
        raise SystemExit(stale_message([plan]))
    return llm.classify_all(
        plan["prompt_rules"],
        runs=plan["runs"],
        out_name=f"llm_{plan['name']}",
        temperature=plan["temperature"],
        prompts=plan["prompts"],
        fingerprint=plan["fingerprint"],
    )


def predictions_by_run(df: pd.DataFrame, n_rules: int) -> list[list[int]]:
    runs = []
    for _, g in df.sort_values(["run", "rule_id"]).groupby("run"):
        pred = {int(r.rule_id): ev.to_prediction({"validity": r.validity, "label": r.label}
                                                 if not bool(r.failed) else None)
                for r in g.itertuples()}
        runs.append([pred.get(i, 0) for i in range(n_rules)])
    return runs


def _binary(y_true, y_pred) -> dict:
    from src.baseline_threshold import detection_metrics
    return detection_metrics(y_true, y_pred)


def score_arm(name: str, df: pd.DataFrame, y_true: list) -> dict:
    """One summary row. Vote arms: metrics of the ONE majority-vote prediction
    (accuracy_std = 0). Other arms: MEAN (and std) of the metrics over their runs.
    consistency / fleiss_kappa always use the individual runs."""
    n = len(y_true)
    runs = predictions_by_run(df, n)
    failures = int(df["failed"].astype(bool).sum())
    row = {"arm": name, "rules": n, "answers": len(df), "failed_answers": failures}
    agreement = ev.run_agreement(runs) if len(runs) > 1 else None
    if ARMS.get(name, {}).get("vote"):
        from src import improvement as im
        voted = im.majority_vote(runs)["label"].tolist()
        pred = [0 if v is None else int(v) for v in voted]
        m = ev.paper_metrics(y_true, pred)
        row.update(accuracy=m["accuracy"], accuracy_std=0.0, far=m["far"], mar=m["mar"],
                   macro_f1=ev.per_class_report(y_true, pred)["macro_f1"],
                   detection_accuracy=_binary(y_true, pred)["detection_accuracy"])
    else:
        res = ev.evaluate_runs(y_true, runs)
        sm = res["summary"]
        row.update(accuracy=sm["accuracy"]["mean"], accuracy_std=sm["accuracy"]["std"],
                   far=sm["far"]["mean"], mar=sm["mar"]["mean"], macro_f1=sm["macro_f1"]["mean"],
                   detection_accuracy=float(np.mean([_binary(y_true, p)["detection_accuracy"] for p in runs])))
    if agreement:
        row.update(consistency=agreement["all_agree"], fleiss_kappa=agreement["fleiss_kappa"])
    return row


# ---------------------------------------------------------------------------
# Significance (is our arm really better than the paper's?)
# ---------------------------------------------------------------------------

REFERENCE = "paper_rag"   # the paper's method; every improvement arm is compared to it


def prediction_runs(name: str, df: pd.DataFrame, n_rules: int) -> list[list[int]]:
    """The predictions an arm is judged on, as a list of runs.

    Vote arms: ONE run, the majority-vote label (that is the method).
    Other arms: ALL their runs; tests then use the mean over runs, the same estimator as
    the summary table. (Until Dec 2026 only run 1 was used; with ~58% run-to-run
    agreement the result depended on which run happened to be first. Taking a majority
    of the 3 runs instead would quietly give the paper's method our voting.)
    """
    runs = predictions_by_run(df, n_rules)
    if ARMS.get(name, {}).get("vote"):
        from src import improvement as im
        voted = im.majority_vote(runs)["label"].tolist()
        return [[0 if v is None else int(v) for v in voted]]
    return runs


METRICS = ("accuracy", "far", "mar", "macro_f1")


def significance_table(runs_by_arm: dict, y_true: list, seed: int, n_boot: int = 10000) -> pd.DataFrame:
    """Paired tests for: paper_rag vs paper_norag (does RAG help, as in the paper?) and
    every improvement arm vs paper_rag (Dr. Zaher's "better" condition).

    runs_by_arm: {arm: prediction_runs(...)}.
    Primary test: paired bootstrap over rules using all runs (evaluate.bootstrap_diff_runs),
    one-sided p per metric. Secondary: exact McNemar per run pairing (mcnemar_p_runs).
    Holm correction (columns *_p_holm) over the family "improvement arms vs paper_rag",
    separately per metric; paper_rag vs paper_norag is a different question (the paper's
    RAG claim) and is not part of that family (its *_p_holm equals its *_p).
    """
    pairs = []
    if "paper_norag" in runs_by_arm and REFERENCE in runs_by_arm:
        pairs.append(("paper_norag", REFERENCE))
    if REFERENCE in runs_by_arm:
        pairs += [(REFERENCE, b) for b in runs_by_arm if b not in (REFERENCE, "paper_norag")]
    rows = []
    for a, b in pairs:
        c = ev.compare_arms_runs(y_true, runs_by_arm[a], runs_by_arm[b], a, b, n_boot=n_boot, seed=seed)
        print("\n" + ev.format_comparison(c))
        mc = c["mcnemar"]
        row = {"a": a, "b": b, "n": mc["n"], "runs_a": c["runs_a"], "runs_b": c["runs_b"],
               "a_only_right": mc["a_only"], "b_only_right": mc["b_only"],
               "mcnemar_p_runs": ";".join(f"{p:.4g}" for p in mc["p_values"]),
               "mcnemar_p_median": mc["p_median"]}
        for m in METRICS:
            row.update({f"{m}_diff": c[m]["diff"], f"{m}_ci_low": c[m]["ci_low"],
                        f"{m}_ci_high": c[m]["ci_high"], f"{m}_p": c[m]["p_value"]})
        rows.append(row)
    sig = pd.DataFrame(rows)
    if not len(sig):
        return sig
    family = (sig["a"] == REFERENCE).to_numpy()
    for m in METRICS:
        adj = sig[f"{m}_p"].astype(float).to_numpy().copy()
        if family.any():
            adj[family] = ev.holm(sig.loc[family, f"{m}_p"].astype(float).tolist())
        sig[f"{m}_p_holm"] = adj
    return sig


def score_threshold(rules: list[dict], y_true: list) -> dict:
    from src import baseline_threshold as bt
    pred = bt.classify_rules(rules)["anomaly"].tolist()
    m = _binary(y_true, pred)
    return {"arm": "threshold", "rules": len(rules), "answers": len(rules), "failed_answers": 0,
            "detection_accuracy": m["detection_accuracy"], "far": m["far"], "mar": m["mar"]}


# ---------------------------------------------------------------------------
# Hand check (labelling_scheme.md section 5)
# ---------------------------------------------------------------------------

def export_handcheck(s: dict, specs: dict) -> Path:
    """Blind sheet for the hand check (see src/handcheck.py for the instructions and scoring).

    Half normal, half anomaly rules (the two kinds the experiment scores; ambiguous rules
    have no automatic label, so they cannot be checked). The sheet shows what a human needs
    to judge the rule (the fault, and the rule's support/confidence with and without the
    fault) but NOT the automatic status or label; those go to the separate key file.
    """
    rng = random.Random(s["seed"] + 1)
    pool = {"normal": [], "anomaly": []}
    for fault, stem in lb.FAULT_FILES.items():
        for r in labelled_rules(fault, stem, specs):
            if r["status"] in pool:
                pool[r["status"]].append({**r, "fault": fault, "file": stem})
    n_anom = s["handcheck_size"] // 2
    picked = rng.sample(pool["anomaly"], min(n_anom, len(pool["anomaly"])))
    picked += rng.sample(pool["normal"], min(s["handcheck_size"] - len(picked), len(pool["normal"])))
    rng.shuffle(picked)

    def rnd(x, k):
        return "" if x is None else round(float(x), k)

    sheet = pd.DataFrame([{"id": i, "fault": r["fault"],
                           "antecedent": " AND ".join(r["antecedent"]),
                           "consequent": " AND ".join(r["consequent"]),
                           "support_fault": rnd(r["support"], 4), "confidence_fault": rnd(r["confidence"], 3),
                           "support_fault_free": rnd(r.get("supp_0"), 4),
                           "confidence_fault_free": rnd(r.get("conf_0"), 3),
                           "your_label": "", "notes": ""} for i, r in enumerate(picked)])
    key = pd.DataFrame([{"id": i, "file": r["file"], "fault": r["fault"], "status": r["status"],
                         "auto_label": r["label"]} for i, r in enumerate(picked)])
    TABLES.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(TABLES / "handcheck_sheet.csv", index=False)
    key.to_csv(TABLES / "handcheck_key.csv", index=False)
    print(f"saved {len(sheet)} rules to results/tables/handcheck_sheet.csv "
          f"(key in handcheck_key.csv - do not open it before labelling)")
    print("Each person: copy the sheet to handcheck_<name>.csv and fill your_label alone; "
          "instructions: python -m src.handcheck --help")
    return TABLES / "handcheck_sheet.csv"


# ---------------------------------------------------------------------------
# Dry run: a fake LLM, so the pipeline can be tested without Ollama
# ---------------------------------------------------------------------------

def _install_fake_llm(seed: int = 0):
    from src import llm_diagnose as llm
    from src import rag
    rng = random.Random(seed)

    def fake(prompt, temperature=None, top_p=None, model=None):
        label = rng.choice([0, 0, 0, 2, 3])
        return {"validity": label != 0, "label": label, "reason": "dry run", "failed": rng.random() < 0.02,
                "error": "", "raw": "", "latency_s": 0.0, "prompt_tokens": 0,
                "completion_tokens": 0, "total_tokens": 0}

    llm.classify_rule = fake
    rag.retrieve = lambda text, k=None: []
    rag.describe_variables = lambda text: []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=ORIGINAL_ARMS)
    p.add_argument("--seed", type=int, help="fresh test sample: new seed, development rules excluded, "
                                            "outputs in results/tables/test_seed<N>/")
    p.add_argument("--max-rules", type=int, help="override experiment.max_rules_per_file")
    p.add_argument("--force", action="store_true", help="re-run arms even if their CSV exists")
    p.add_argument("--dry-run", action="store_true", help="fake LLM answers (tests the pipeline)")
    p.add_argument("--export-handcheck", action="store_true")
    args = p.parse_args(argv)

    s, specs = settings(), load_specs()
    if args.max_rules:
        s["max_rules_per_file"] = args.max_rules
    global TABLES
    if args.seed is not None:
        s["exclude_keys"] = dev_rule_keys()
        if not s["exclude_keys"]:
            raise SystemExit("results/tables/experiment_rules.csv not found: run the development set first")
        s["seed"] = args.seed
        TABLES = TABLES / f"test_seed{args.seed}"
        from src import llm_diagnose as llm
        llm.RESULTS_DIR = TABLES
        print(f"FRESH TEST SAMPLE: seed {args.seed}, {len(s['exclude_keys'])} development rules excluded, "
              f"outputs in {TABLES.relative_to(ROOT)}")
    if args.export_handcheck:
        export_handcheck(s, specs)
        return
    if args.dry_run:
        _install_fake_llm(s["seed"])
        TABLES = TABLES / "dry_run"
        from src import llm_diagnose as llm
        llm.RESULTS_DIR = TABLES

    rules = evaluation_set(s, specs)
    y_true = [r["label"] for r in rules]
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"rule_id": i, "file": r["file"], "fault": r["fault"], "label": r["label"],
                   "antecedent": " AND ".join(r["antecedent"]), "consequent": " AND ".join(r["consequent"]),
                   "support": r["support"], "confidence": r["confidence"], "lift": r["lift"]}
                  for i, r in enumerate(rules)]).to_csv(TABLES / "experiment_rules.csv", index=False)
    counts = pd.Series(y_true).value_counts().sort_index().to_dict()
    print(f"evaluation set: {len(rules)} rules from {len(lb.FAULT_FILES)} files, labels {counts}")

    # Build every arm's prompts and check the caches BEFORE any LLM call, so a stale
    # table is reported at once and not after an hour of running the other arms.
    force = args.force or args.dry_run
    plans = {}
    for name in args.arms:
        plans[name] = plan_arm(name, rules, s, specs)
        print(f"  {name}: {plans[name]['status']} (fingerprint {plans[name]['fingerprint']})")
    stale = [p for p in plans.values() if p["status"] == "stale"]
    if stale and not force:
        raise SystemExit(stale_message(stale))

    rows = [score_threshold(rules, y_true)]
    runs_by_arm = {}
    for name in args.arms:
        print(f"\narm {name} {ARMS[name]}")
        df = run_arm(plans[name], force=force)
        rows.append(score_arm(name, df, y_true))
        runs_by_arm[name] = prediction_runs(name, df, len(rules))
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "experiment_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + summary.round(4).to_string(index=False))
    print(f"\nsaved {(TABLES / 'experiment_summary.csv').relative_to(ROOT)}")

    sig = significance_table(runs_by_arm, y_true, s["seed"])
    if len(sig):
        sig.to_csv(TABLES / "significance.csv", index=False)
        print(f"saved {(TABLES / 'significance.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
