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
       residual     RAG + control-law residual evidence, 3 runs   (final improvement, src/residuals.py)
       paper_rag_fixedkb  paper_rag with prompt version "fixed"   (ablation: PR #36 knowledge)
       prior_context  paper_rag + one learned-prior line, 3 runs  (src/learned_prior.py, variant a)
       prior_filter   paper_rag's answers, anomaly answers dropped where the learned prior is
                      below a threshold chosen on dev; NO LLM call (variant b)
       learned_prior  the variant chosen on dev (config improvement.prior_variant)
   Every arm uses the prompt version in config.yaml -> llm.prompt_version ("paper" by
   default), except paper_rag_fixedkb, which is always "fixed". The plant's normal
   operating ranges (llm.plant_context, per version) are added to the context of every
   arm, so the comparison stays fair.
3. Scores (src/evaluate.py): accuracy, FAR, MAR, macro-F1, consistency between runs,
   and binary detection accuracy; the threshold baseline (src/baseline_threshold.py) is
   scored on the same rules (paper Table 3).
   Two estimators, on purpose: a NON-vote arm is scored as the MEAN over its runs (the
   paper reports mean +/- std over 3 runs); a VOTE arm is scored on its ONE majority-vote
   prediction, because the vote is the method. The significance tests use the same
   convention (all runs of a non-vote arm, the single vote prediction of a vote arm).
4. Cache safety: every llm_<arm>.csv stores a fingerprint (llm_diagnose.prompt_fingerprint)
   of all prompts the arm sends (rule set, retrieved knowledge, glossary, plant context,
   confounder / residual lines, instructions) plus prompt version, model, temperature,
   top_p and runs. A cached table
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
    python -m src.run_experiment --arms paper_rag prior_context prior_filter
                                                        # dev check of the learned prior
    python -m src.run_experiment --seed 44 --arms paper_norag paper_rag learned_prior
                                                        # pre-registered test (report/preregistration.md)
    python -m src.run_experiment --seed 43 --arms paper_norag paper_rag --model qwen3:8b
    python -m src.run_experiment --seed 43 --arms paper_norag paper_rag \
        --model qwen/qwen3-235b-a22b-2507 --base-url https://openrouter.ai/api/v1
                                                        # model-size comparison on the seed-43 sample
    python -m src.run_experiment --seed 43 --arms paper_rag --model M --base-url U --check-model 2
                                                        # 2 test calls: what is sent, reasoning, JSON

Other models (--model / --base-url, src/llm_diagnose.configure): outputs go to
<sample folder>/model_<safe name>/, so the default model's tables are never touched. The
fingerprint then includes the model, the base URL and the reasoning switch. With --seed N
and a saved sample in test_seed<N>/, the draw must equal it (check_saved_sample).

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
    # Final improvement (report/preregistration.md): standard control / consistency /
    # efficiency checks on the rule's own data (src/residuals.py), same version as paper_rag.
    "residual":      {"rag": True, "confounder": False, "vote": False, "residual": True},
    # Ablation: the paper arm with the knowledge/prompt fixes of PR #36 ("fixed" version).
    "paper_rag_fixedkb": {"rag": True, "confounder": False, "vote": False, "version": "fixed"},
    # Learned prior (src/learned_prior.py, report/preregistration.md part B). "learned_prior"
    # stands for the variant chosen on the dev set (config improvement.prior_variant).
    "prior_context": {"rag": True, "confounder": False, "vote": False, "prior": "context"},
    "prior_filter":  {"rag": True, "confounder": False, "vote": False, "prior": "filter",
                      "derived_from": "paper_rag"},
    "learned_prior": {"alias": True},
}
PRIOR_ARMS = {"context": "prior_context", "filter": "prior_filter"}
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
    s["prompt_version"] = llm.get("prompt_version", "paper")
    pc = llm.get("plant_context") or {}
    if not isinstance(pc, dict):        # older config: one list for every version
        pc = {"paper": pc, "fixed": pc}
    s["plant_context"] = {v: list(pc.get(v) or []) for v in ("paper", "fixed")}
    s["residual_max_lines"] = int(imp.get("residual_max_lines", 4))
    s["residual_min_rows"] = int(imp.get("residual_min_rows", 4))
    s["residual_band"] = tuple(imp.get("residual_band", (5, 95)))
    s["prior_variant"] = imp.get("prior_variant")
    s["prior_threshold"] = imp.get("prior_threshold")
    s["prior_exclude_seeds"] = [int(x) for x in imp.get("prior_exclude_seeds") or []]
    return s


def resolve_arms(names: list[str], s: dict) -> list[str]:
    """Replace the alias learned_prior by the chosen variant's arm; put paper_rag before
    prior_filter (the filter is applied to paper_rag's answers)."""
    out = []
    for n in names:
        if ARMS[n].get("alias"):
            v = s.get("prior_variant")
            if v not in PRIOR_ARMS:
                raise SystemExit("learned_prior: set improvement.prior_variant (context or filter) in "
                                 "config.yaml first; it is chosen on the dev set "
                                 "(report/preregistration.md part B)")
            print(f"learned_prior = {PRIOR_ARMS[v]} (config improvement.prior_variant: {v})")
            n = PRIOR_ARMS[v]
        if n not in out:
            out.append(n)
    for n in list(out):
        src = ARMS[n].get("derived_from")
        if src and src not in out[:out.index(n)]:
            if src in out:
                out.remove(src)
            out.insert(out.index(n), src)
            print(f"{n} needs the answers of {src}: {src} is run (or reused) first")
    return out


def arm_version(name: str, s: dict) -> str:
    """Prompt version of an arm: its own ("version" in ARMS) or the config's."""
    return ARMS[name].get("version") or s["prompt_version"]


_DF_CACHE: dict[str, pd.DataFrame] = {}


def _load_processed(stem: str) -> pd.DataFrame:
    if stem not in _DF_CACHE:
        _DF_CACHE[stem] = _read_processed(stem)
    return _DF_CACHE[stem]


def _read_processed(stem: str) -> pd.DataFrame:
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


def _keys_of(path: Path) -> set:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return {_rule_key(r.file, r.antecedent, r.consequent) for r in df.itertuples()}


def dev_rule_keys() -> set:
    """Rules of the development run (results/tables/experiment_rules.csv)."""
    return _keys_of(ROOT / "results" / "tables" / "experiment_rules.csv")


def used_rule_keys(seed: int, tables: Path | None = None) -> dict:
    """Rules already used, to be excluded from a fresh test sample with `seed`:
    the development set (results/tables/experiment_rules.csv) and every earlier test
    sample (results/tables/test_seed<N>/experiment_rules.csv, N != seed).
    Returns {source name: set of keys}."""
    tables = tables or ROOT / "results" / "tables"
    used = {"dev (seed 42)": _keys_of(tables / "experiment_rules.csv")}
    for folder in sorted(tables.glob("test_seed*")):
        n = folder.name.replace("test_seed", "")
        if n.isdigit() and int(n) != seed:
            used[folder.name] = _keys_of(folder / "experiment_rules.csv")
    return used


def safe_model_name(model: str) -> str:
    """Folder-safe model name: "qwen/qwen3-235b-a22b-2507" -> "qwen_qwen3-235b-a22b-2507"."""
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def check_saved_sample(rules: list[dict], path: Path) -> bool:
    """True if `path` (a saved experiment_rules.csv) holds exactly these rules, in this
    order, with these labels; False if there is no saved sample; SystemExit on a mismatch."""
    if not path.exists():
        return False
    saved = pd.read_csv(path)
    now = [(r["file"], " AND ".join(r["antecedent"]), " AND ".join(r["consequent"]), int(r["label"]))
           for r in rules]
    old = list(zip(saved["file"], saved["antecedent"], saved["consequent"], saved["label"].astype(int)))
    if now != old:
        diff = sum(a != b for a, b in zip(now, old)) + abs(len(now) - len(old))
        raise SystemExit(f"the drawn sample differs from {_rel(path)} in {diff} rules: "
                         "results would not be comparable; nothing was run")
    return True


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


def drawn_sample_keys(seed: int, s: dict, specs: dict, tables: Path | None = None) -> set:
    """Keys of the test sample `--seed seed` draws (or drew): its saved
    experiment_rules.csv if present, else the same draw computed in memory (nothing saved)."""
    tables = tables or ROOT / "results" / "tables"
    saved = _keys_of(tables / f"test_seed{seed}" / "experiment_rules.csv")
    if saved:
        return saved
    used = used_rule_keys(seed, tables)
    draw = evaluation_set({**s, "seed": seed, "exclude_keys": set().union(*used.values())}, specs)
    return {_rule_key(r["file"], r["antecedent"], r["consequent"]) for r in draw}


def prior_excluded_keys(s: dict, specs: dict, tables: Path | None = None) -> dict:
    """Rules that must never train the learned prior: the dev sample, every saved test
    sample (test_seed*/) and the pre-registered test draws (improvement.prior_exclude_seeds)."""
    tables = tables or ROOT / "results" / "tables"
    out = used_rule_keys(-1, tables)                    # dev + every saved test_seed*/
    for seed in s.get("prior_exclude_seeds") or []:
        name = f"test_seed{seed}"
        if not out.get(name):
            out[name] = drawn_sample_keys(seed, s, specs, tables)
    return out


def prior_pool(s: dict, specs: dict, tables: Path | None = None) -> tuple[list[dict], dict]:
    """Training pool of the learned prior: every labelled rule of the fault files except
    the excluded samples. Returns (rules with "file", {source: number excluded})."""
    excluded = prior_excluded_keys(s, specs, tables)
    keys = set().union(*excluded.values())
    pool = []
    for fault, stem in lb.FAULT_FILES.items():
        for r in labelled_rules(fault, stem, specs):
            if r.get("label") is not None and _rule_key(stem, r["antecedent"], r["consequent"]) not in keys:
                pool.append({k: r[k] for k in ("antecedent", "consequent", "support", "confidence",
                                                "lift", "label")} | {"file": stem})
    return pool, {k: len(v) for k, v in excluded.items()}


_PRIOR_MODELS: dict = {}


def prior_models(s: dict, specs: dict) -> dict:
    """Leave-one-fault-out models of the learned prior (fitted once per process)."""
    key = tuple(s.get("prior_exclude_seeds") or [])
    if key not in _PRIOR_MODELS:
        from src import learned_prior as lp
        pool, excluded = prior_pool(s, specs)
        print(f"learned prior: training pool {len(pool)} labelled rules "
              f"(excluded {', '.join(f'{k}: {v}' for k, v in excluded.items())})")
        _PRIOR_MODELS[key] = lp.fit_leave_one_fault_out(pool)
    return _PRIOR_MODELS[key]


def rule_priors(rules: list[dict], s: dict, specs: dict):
    from src import learned_prior as lp
    return lp.priors(rules, prior_models(s, specs))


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


_REFERENCE: dict = {}


def residual_reference(s: dict) -> dict:
    """Fault-free reference of the residual checks (fitted once per process)."""
    from src import residuals as rs
    band = tuple(s["residual_band"])
    if band not in _REFERENCE:
        _REFERENCE[band] = rs.fit_reference(_load_processed("ChillerPlant"), band)
    return _REFERENCE[band]


def residual_lines(rule: dict, s: dict, specs: dict) -> list[str]:
    """Control / consistency / efficiency evidence for the rule, computed on the file it
    was mined from (src/residuals.py). Only the rule's items and its file are used."""
    from src import residuals as rs
    stem = rule["file"]
    return rs.residual_lines(rule, _load_processed(stem), transactions(stem, specs),
                             residual_reference(s), s["residual_max_lines"], s["residual_min_rows"])


def prior_line(rule: dict, s: dict, specs: dict) -> str:
    """Variant (a): the learned prior of the rule, from the model that never saw its file."""
    from src import learned_prior as lp
    m = prior_models(s, specs)[rule["file"]]
    return lp.context_line(float(m.predict([rule])[0]), m.base_rate)


def make_extra_lines(arm: dict, s: dict, specs: dict, version: str | None = None):
    version = version or arm.get("version") or s["prompt_version"]

    def fn(rule):
        lines = list(s["plant_context"][version])
        if arm["confounder"]:
            mode = "confounded_only" if arm["confounder"] == "confounded_only" else "both"
            line = confounder_line(rule, s, specs, mode)
            if line:
                lines.append(line)
        if arm.get("residual"):
            lines += residual_lines(rule, s, specs)
        if arm.get("prior") == "context":
            lines.append(prior_line(rule, s, specs))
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
    version = arm_version(name, s)
    extra = make_extra_lines(arm, s, specs, version)
    prompt_rules = _prompt_rules(rules)
    # extra_lines_fn receives the prompt rule; look the full rule up by position
    lookup = {id(pr): rules[i] for i, pr in enumerate(prompt_rules)}
    prompts = llm.build_prompts(prompt_rules, arm["rag"], lambda pr: extra(lookup[id(pr)]), version)
    runs = s["vote_runs"] if arm["vote"] else s["runs"]
    temperature = s["vote_temperature"] if arm["vote"] else s["temperature"]
    fp = llm.prompt_fingerprint(prompts, runs, temperature, keys=[r.get("file") for r in rules],
                                version=version)
    path = TABLES / f"llm_{name}.csv"
    status = "new"
    if path.exists():
        cached = pd.read_csv(path, usecols=lambda c: c in ("fingerprint", "rule_id"))
        stored = set(cached["fingerprint"].dropna().astype(str)) if "fingerprint" in cached else set()
        status = "cached" if stored == {fp} else "stale"
    return {"name": name, "prompt_rules": prompt_rules, "prompts": prompts, "runs": runs,
            "temperature": temperature, "fingerprint": fp, "path": path, "status": status,
            "version": version}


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


def filter_arm(source: pd.DataFrame, prior, threshold: float, source_fp: str) -> pd.DataFrame:
    """Variant (b): paper_rag's answers, with every anomaly answer (to_prediction > 0) of a
    rule whose learned prior is below `threshold` replaced by label 0. No LLM call."""
    df = source.copy()
    df["prior"] = [float(prior[int(i)]) for i in df["rule_id"]]
    pred = [ev.to_prediction({"validity": r.validity, "label": r.label} if not bool(r.failed) else None)
            for r in df.itertuples()]
    drop = (np.array(pred) > 0) & (df["prior"].to_numpy() < threshold)
    df.loc[drop, "validity"] = False
    df.loc[drop, "label"] = 0
    df.loc[drop, "reason"] = "[dropped by learned prior] " + df.loc[drop, "reason"].astype(str)
    df["fingerprint"] = f"{source_fp}|prior_filter@{threshold:g}"
    return df


def prior_threshold(s: dict, y_true: list, source: pd.DataFrame, prior, dev: bool) -> float:
    """The filter threshold: fixed in config, or (dev set only) chosen by the
    pre-registered rule learned_prior.choose_threshold."""
    from src import learned_prior as lp
    if s.get("prior_threshold") is not None:
        return float(s["prior_threshold"])
    if not dev:
        raise SystemExit("prior_filter on a test sample needs improvement.prior_threshold in "
                         "config.yaml (chosen on the dev set before the test)")
    table = lp.threshold_table(y_true, predictions_by_run(source, len(y_true)), prior)
    table.to_csv(TABLES / "prior_threshold_dev.csv", index=False)
    t = lp.choose_threshold(table)
    print(f"  prior_filter: threshold chosen on dev = {t} "
          f"(highest macro-F1; table in {_rel(TABLES / 'prior_threshold_dev.csv')})")
    return t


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
                        f"{m}_ci_high": c[m]["ci_high"], f"{m}_p": c[m]["p_value"],
                        f"{m}_p_worse": c[m]["p_worse"]})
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


PREREG_ALPHA = 0.05


def prereg_verdict(sig: pd.DataFrame, arm: str = "residual", alpha: float = PREREG_ALPHA) -> dict:
    """The pre-registered success criterion (report/preregistration.md), arm vs paper_rag.

    Two primary hypotheses, Holm-corrected together: H1 FAR lower, H2 macro-F1 higher
    (one-sided paired bootstrap over rules, all runs). Safeguard for H1: MAR must NOT be
    significantly higher (one-sided p_worse < alpha, uncorrected, i.e. strict).
    Success = (H1 rejected AND MAR not significantly higher) OR H2 rejected.
    Accuracy is reported but does not count.
    """
    row = sig[(sig["a"] == REFERENCE) & (sig["b"] == arm)]
    if row.empty:
        return {"arm": arm, "available": False}
    r = row.iloc[0]
    p_far, p_f1 = ev.holm([float(r["far_p"]), float(r["macro_f1_p"])])
    mar_worse = float(r["mar_p_worse"]) < alpha
    h1 = p_far < alpha and not mar_worse
    h2 = p_f1 < alpha
    return {"arm": arm, "available": True, "far_diff": float(r["far_diff"]), "far_p_holm": p_far,
            "mar_diff": float(r["mar_diff"]), "mar_p_worse": float(r["mar_p_worse"]),
            "mar_significantly_higher": mar_worse, "macro_f1_diff": float(r["macro_f1_diff"]),
            "macro_f1_p_holm": p_f1, "far_criterion": h1, "macro_f1_criterion": h2,
            "success": bool(h1 or h2)}


def format_verdict(v: dict) -> str:
    if not v.get("available"):
        return f"pre-registered criterion: {v['arm']} vs {REFERENCE} not available"
    return (f"PRE-REGISTERED CRITERION ({v['arm']} vs {REFERENCE}, Holm over FAR and macro-F1):\n"
            f"  FAR diff {v['far_diff']:+.4f}, Holm p {v['far_p_holm']:.4f}; MAR diff {v['mar_diff']:+.4f}, "
            f"p(MAR higher) {v['mar_p_worse']:.4f} -> FAR criterion {'MET' if v['far_criterion'] else 'not met'}\n"
            f"  macro-F1 diff {v['macro_f1_diff']:+.4f}, Holm p {v['macro_f1_p_holm']:.4f} -> "
            f"macro-F1 criterion {'MET' if v['macro_f1_criterion'] else 'not met'}\n"
            f"  RESULT: {'SUCCESS' if v['success'] else 'NO SIGNIFICANT IMPROVEMENT'}")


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
    rag.retrieve = lambda text, k=None, version=None: []
    rag.describe_variables = lambda text, version=None: []


# ---------------------------------------------------------------------------
# Test calls for a new model (--check-model)
# ---------------------------------------------------------------------------

def check_model(rules: list[dict], s: dict, specs: dict, n: int = 2) -> list[dict]:
    """Send the paper_rag prompts of the first n rules once; print the parameters sent
    (never the key), whether reasoning text came back and whether the JSON parsed."""
    from src import llm_diagnose as llm
    plan = plan_arm("paper_rag", rules[:n], s, specs)
    print(f"endpoint {llm.describe_endpoint()}")
    out = []
    for i, (prompt, _) in enumerate(plan["prompts"]):
        r = llm.classify_rule(prompt)
        out.append(r)
        print(f"\ncall {i + 1}: sent {r['request']}")
        print(f"  reasoning text returned: {r['reasoning_chars']} chars; JSON parsed: {not r['failed']}"
              f"{'' if not r['error'] else ' (' + r['error'][:200] + ')'}")
        print(f"  tokens prompt/completion: {r['prompt_tokens']}/{r['completion_tokens']}; "
              f"latency {r['latency_s'] and round(r['latency_s'], 1)} s")
        print(f"  answer: {r['raw'][:300]!r}")
    ok = all(not r["failed"] and r["reasoning_chars"] == 0 for r in out)
    print(f"\nCHECK {'PASSED' if ok else 'FAILED'}: {n} calls, no reasoning text and valid JSON required")
    return out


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
    p.add_argument("--model", help="LLM name (default: LLM_MODEL in .env / llm.model); outputs in "
                                   "<sample folder>/model_<name>/")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint (default: LLM_BASE_URL in .env); "
                                      "key from OPENROUTER_API_KEY (openrouter.ai) or OPENAI_API_KEY")
    p.add_argument("--check-model", type=int, metavar="N",
                   help="send N paper_rag prompts of the sample, print what was sent and returned, save nothing")
    args = p.parse_args(argv)

    s, specs = settings(), load_specs()
    if args.max_rules:
        s["max_rules_per_file"] = args.max_rules
    global TABLES
    if args.seed is not None:
        used = used_rule_keys(args.seed)
        if not used["dev (seed 42)"]:
            raise SystemExit("results/tables/experiment_rules.csv not found: run the development set first")
        s["exclude_keys"] = set().union(*used.values())
        s["seed"] = args.seed
        TABLES = TABLES / f"test_seed{args.seed}"
        from src import llm_diagnose as llm
        llm.RESULTS_DIR = TABLES
        print(f"FRESH TEST SAMPLE: seed {args.seed}, {len(s['exclude_keys'])} earlier rules excluded "
              f"({', '.join(f'{k}: {len(v)}' for k, v in used.items())}), "
              f"outputs in {TABLES.relative_to(ROOT)}")
    if args.export_handcheck:
        export_handcheck(s, specs)
        return
    sample_dir = TABLES
    if args.model or args.base_url:
        from src import llm_diagnose as llm
        endpoint = llm.configure(args.model, args.base_url,
                                 supported=[] if args.dry_run else None,   # dry run: no lookup
                                 require_key=not args.dry_run)
        TABLES = TABLES / f"model_{safe_model_name(llm.SETTINGS['model'])}"
        llm.RESULTS_DIR = TABLES
        print(f"MODEL: {endpoint} -> outputs in {_rel(TABLES)}")
    if args.dry_run:
        _install_fake_llm(s["seed"])
        TABLES = TABLES / "dry_run"
        from src import llm_diagnose as llm
        llm.RESULTS_DIR = TABLES

    arms = resolve_arms(args.arms, s)
    rules = evaluation_set(s, specs)
    y_true = [r["label"] for r in rules]
    if args.seed is not None and check_saved_sample(rules, sample_dir / "experiment_rules.csv"):
        print(f"sample check: the seed-{args.seed} draw equals {_rel(sample_dir / 'experiment_rules.csv')} "
              f"({len(rules)} rules, same order and labels)")
    if args.check_model:
        check_model(rules, s, specs, args.check_model)
        return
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
    for name in arms:
        if ARMS[name].get("derived_from"):
            print(f"  {name}: derived from {ARMS[name]['derived_from']} (no LLM call)")
            continue
        plans[name] = plan_arm(name, rules, s, specs)
        print(f"  {name}: {plans[name]['status']} (prompt version {plans[name]['version']}, "
              f"fingerprint {plans[name]['fingerprint']})")
    stale = [p for p in plans.values() if p["status"] == "stale"]
    if stale and not force:
        raise SystemExit(stale_message(stale))

    rows = [score_threshold(rules, y_true)]
    runs_by_arm = {}
    tables_by_arm = {}
    for name in arms:
        print(f"\narm {name} {ARMS[name]}")
        if ARMS[name].get("prior") == "filter":
            src = ARMS[name]["derived_from"]
            prior = rule_priors(rules, s, specs)
            t = prior_threshold(s, y_true, tables_by_arm[src], prior, dev=args.seed is None)
            df = filter_arm(tables_by_arm[src], prior, t, plans[src]["fingerprint"])
            df.to_csv(TABLES / f"llm_{name}.csv", index=False)
            print(f"  {name}: threshold {t}, {int((prior < t).sum())} rules below it; "
                  f"saved {_rel(TABLES / f'llm_{name}.csv')}")
        else:
            df = run_arm(plans[name], force=force)
        tables_by_arm[name] = df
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
        for arm in ("residual", "prior_context", "prior_filter"):
            if arm in runs_by_arm and REFERENCE in runs_by_arm:
                print("\n" + format_verdict(prereg_verdict(sig, arm)))


if __name__ == "__main__":
    main()
