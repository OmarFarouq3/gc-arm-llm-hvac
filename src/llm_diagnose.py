"""LLM rule classification.

Paper: Section 3.4, Fig. 10. Prompt = System / Rule / Context / User.
Output JSON: {"validity": bool, "label": 0-3, "reason": "<= 60 words"}.

The LLM is reached through an OpenAI-compatible API (by default a local Ollama
server). Settings come from .env (LLM_BASE_URL, LLM_MODEL, OPENAI_API_KEY) and
config.yaml (llm.temperature, llm.top_p, llm.runs, llm.max_reason_words).
LLM_MODEL in .env overrides llm.model in config.yaml.

Reasoning ("thinking") models such as Qwen 3.5: we send reasoning_effort="none".
Measured on Ollama 0.40.16 with qwen3.5:4b, this is the only option that turns
thinking off on the OpenAI-compatible endpoint (about 1 s instead of about 20 s per call);
extra_body={"think": False} and "/no_think" in the message were both ignored.
Any <think>...</think> block that still appears in the answer is stripped before parsing.

Prompt versions (config.yaml -> llm.prompt_version, default "paper"; see src/rag.py):
  "paper"  the prompt as reproduced before PR #36: label 0 "Invalid rules", no category
           definitions, the paper's knowledge base and retrieval.
  "fixed"  PR #36: label 0 "Normal operation", category definitions in [User], the
           corrected knowledge base and equipment query.
The version is part of prompt_fingerprint(), so a table made with one version is never
reused for the other.

Owner: Member C
"""

import json
import os
import re
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "tables"

load_dotenv(ROOT / ".env")
_CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

SETTINGS = {
    "base_url": os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    "api_key": os.getenv("OPENAI_API_KEY") or "ollama",   # Ollama ignores the key
    "model": os.getenv("LLM_MODEL") or _CONFIG["llm"]["model"],
    "temperature": _CONFIG["llm"]["temperature"],
    "top_p": _CONFIG["llm"]["top_p"],
    "runs": _CONFIG["llm"]["runs"],
    "max_reason_words": _CONFIG["llm"]["max_reason_words"],
}

# Extra request arguments that switch reasoning off (see module docstring).
NO_THINKING = {"reasoning_effort": "none"}

VERSIONS = ("paper", "fixed")
DEFAULT_VERSION = _CONFIG["llm"].get("prompt_version", "paper")


def _version(version):
    version = version or DEFAULT_VERSION
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; use one of {VERSIONS}")
    return version


# Label names of the "paper" prompt (before PR #36).
PAPER_LABELS = {
    0: "0 Invalid rules",
    1: "1 Design anomaly",
    2: "2 Operational anomaly",
    3: "3 Performance degradation",
}

# Label names of the "fixed" prompt (also used to parse answers of both versions).
LABELS = {
    0: "0 Normal operation",
    1: "1 Design anomaly",
    2: "2 Operational anomaly",
    3: "3 Performance degradation",
}

# Short definitions, given in the [User] block of every "fixed" prompt (all arms, with and
# without RAG). The paper's prompt lists only the label names; a 4B model cannot guess what we
# mean by them, and with top-k retrieval the definitions were never retrieved.
# Label 0 was "Invalid rules" in the paper. Our ground-truth label 0 is a rule whose
# behaviour did not change with the fault, i.e. normal operation, so it is named that way.
# Label 3 is defined against this plant's normal range, not "over time": a single static
# rule cannot show a trend.
CATEGORY_DEFINITIONS = {
    0: "the association is explained by the control sequence, the weather or the load "
       "(e.g. set-point reset with outdoor temperature, power falling with load, equipment "
       "status following staging), or is trivial; it shows no fault",
    1: "a mismatch built into the system: oversized or undersized equipment, unsuitable "
       "design set-points, or a layout that cannot meet design conditions",
    2: "wrong operation or control: sensor bias or offset, wrong set-points, stuck or "
       "leaking valves, poorly tuned controllers, pumps or fans running more than the load "
       "requires, low delta T from excessive flow",
    3: "efficiency or approach worse than this plant's normal range at comparable load or "
       "weather: low COP, high cooling-tower or condenser approach, or more power for the "
       "same cooling (e.g. fouled heat exchangers or tower fill)",
}

# Older answers (and the paper) use "Invalid rules" for label 0; accepted when parsing.
_LABEL_ALIASES = {"invalid": 0, "normal": 0}

SYSTEM_PROMPT = ("You are an expert in the HVAC field and now need to evaluate the "
                 "validity and category of the mined association rules.")

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url=SETTINGS["base_url"], api_key=SETTINGS["api_key"])
    return _client


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

def rule_to_text(rule):
    """Rule dict (format from src/gcarm.py) -> one readable line, e.g.
    "Antecedent: CT_SW_TEMP_1=high; Consequent: CT_FAN_SPD_1=high; Support: 0.0500;
     Confidence: 0.6200; Lift: 1.40". Several items are joined with " AND ".
    Metrics that are missing or None are left out."""
    parts = [f"Antecedent: {' AND '.join(rule['antecedent'])}",
             f"Consequent: {' AND '.join(rule['consequent'])}"]
    for key, fmt in (("support", "{:.4f}"), ("confidence", "{:.4f}"), ("lift", "{:.2f}")):
        if rule.get(key) is not None:
            parts.append(f"{key.capitalize()}: {fmt.format(rule[key])}")
    return "; ".join(parts)


def _context_lines(context):
    """Accept a string, a list of strings, or a list of retrieved chunk dicts."""
    if not context:
        return []
    if isinstance(context, str):
        return [context]
    return [c["text"] if isinstance(c, dict) else str(c) for c in context]


def build_prompt(rule_text, context, extra_lines=None, version=None):
    """The paper's 4-part prompt as chat messages.

    [System] -> system message. [Rule], [Context], [User] -> one user message.
    context:     string, list of strings, or list of chunks from rag.retrieve();
                 empty/None gives "[Context] None" (the no-knowledge setting).
    extra_lines: optional list of extra strings appended to [Context] as bullets.
                 Hook for Member D (e.g. confounder evidence); no other effect.
    version:     "paper" or "fixed" [User] block (module docstring); default from config.
    Returns a list of {"role", "content"} dicts ready for the chat API.
    """
    lines = _context_lines(context) + list(extra_lines or [])
    context_block = "\n".join(f"- {line}" for line in lines) if lines else "None"
    if _version(version) == "paper":
        labels = ", ".join(f'"{v}"' for v in PAPER_LABELS.values())
        user = (
            f"[Rule]\n{rule_text}\n\n"
            f"[Context]\n{context_block}\n\n"
            "[User]\nPlease reply in JSON with three fields: "
            '1. "validity": true or false; '
            f'2. "label": one of {{{labels}}}; '
            f'3. "reason": concise (<={SETTINGS["max_reason_words"]} words) explanation. '
            # Added after the first test: the model read "validity" as "the rule is true".
            "validity is true only if the rule indicates an anomaly (labels 1-3); "
            "for label 0 it is false."
        )
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    labels = ", ".join(f'"{v}"' for v in LABELS.values())
    definitions = "\n".join(f"- {LABELS[k]}: {d}" for k, d in CATEGORY_DEFINITIONS.items())
    user = (
        f"[Rule]\n{rule_text}\n\n"
        f"[Context]\n{context_block}\n\n"
        f"[User]\nCategories:\n{definitions}\n"
        "Please reply in JSON with three fields: "
        '1. "validity": true or false; '
        f'2. "label": one of {{{labels}}}; '
        f'3. "reason": concise (<={SETTINGS["max_reason_words"]} words) explanation. '
        # Added after the first test: the model read "validity" as "the rule is true".
        "validity is true only if the rule indicates an anomaly (label 1, 2 or 3); "
        "for label 0 (normal operation) it is false."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Parsing the answer
# ---------------------------------------------------------------------------

def _strip_think(text):
    """Remove <think>...</think> blocks (and an unclosed leading <think>)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "<think>" in text:                    # thinking cut off before </think>
        text = text.split("<think>")[0]
    return text.strip()


def _extract_json(text):
    """Parse JSON from the answer; fall back to the first {...} block in plain text."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            return json.loads(m.group(0))      # may raise; caught by the caller
        raise


def _parse_validity(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"bad validity: {value!r}")


def _parse_label(value):
    """Accept 2, "2", "2 Operational anomaly" or "Operational anomaly" -> 2."""
    if isinstance(value, int) and value in LABELS:
        return value
    s = str(value).strip()
    m = re.match(r"^([0-3])\b", s)
    if m:
        return int(m.group(1))
    for k, name in LABELS.items():
        if name[2:].lower().rstrip("s") in s.lower():
            return k
    for word, k in _LABEL_ALIASES.items():
        if word in s.lower():
            return k
    raise ValueError(f"bad label: {value!r}")


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------

def classify_rule(prompt, temperature=None, top_p=None, model=None):
    """Send one prompt (from build_prompt) to the LLM and parse the answer.

    Never raises. Returns a dict with:
      validity (bool or None), label (int 0-3 or None), reason (str),
      failed (bool), error (str), raw (raw answer text), latency_s,
      prompt_tokens, completion_tokens, total_tokens.
    """
    out = {"validity": None, "label": None, "reason": "", "failed": True, "error": "",
           "raw": "", "latency_s": None, "prompt_tokens": None,
           "completion_tokens": None, "total_tokens": None}
    t0 = time.perf_counter()
    try:
        resp = _get_client().chat.completions.create(
            model=model or SETTINGS["model"],
            messages=prompt,
            temperature=SETTINGS["temperature"] if temperature is None else temperature,
            top_p=SETTINGS["top_p"] if top_p is None else top_p,
            response_format={"type": "json_object"},     # ask for JSON mode
            **NO_THINKING,
        )
    except Exception as e:                               # server down, bad model name, ...
        out.update(latency_s=time.perf_counter() - t0, error=f"API error: {e}")
        return out

    out["latency_s"] = time.perf_counter() - t0
    if resp.usage is not None:
        out.update(prompt_tokens=resp.usage.prompt_tokens,
                   completion_tokens=resp.usage.completion_tokens,
                   total_tokens=resp.usage.total_tokens)
    out["raw"] = resp.choices[0].message.content or ""

    try:
        data = _extract_json(_strip_think(out["raw"]))
        out.update(validity=_parse_validity(data["validity"]),
                   label=_parse_label(data["label"]),
                   reason=str(data.get("reason", "")).strip(),
                   failed=False)
    except Exception as e:                               # bad JSON, missing field, ...
        out["error"] = f"parse error: {type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------------------
# Many rules
# ---------------------------------------------------------------------------

def build_prompts(rules, use_rag=True, extra_lines_fn=None, version=None):
    """Prompt for every rule, exactly as classify_all sends it.

    Returns a list of (prompt, sources) pairs; `sources` names the retrieved chunks
    ("file#id; ..."), empty without RAG. Retrieval is deterministic, so building the
    prompts first lets run_experiment fingerprint them before any LLM call.
    version: prompt version ("paper" / "fixed") of the [User] block, the knowledge base
    and the retrieval query.
    """
    version = _version(version)
    if use_rag:
        from src import rag
    out = []
    for rule in rules:
        rule_text = rule_to_text(rule)
        if use_rag:
            chunks = rag.retrieve(rule_text, version=version)
            context = rag.describe_variables(rule_text, version=version) + [c["text"] for c in chunks]
            sources = "; ".join(f"{c['source']}#{c['id']}" for c in chunks)
        else:
            context, sources = [], ""
        extra = extra_lines_fn(rule) if extra_lines_fn else None
        out.append((build_prompt(rule_text, context, extra, version), sources))
    return out


def prompt_fingerprint(prompts, runs, temperature=None, top_p=None, model=None, keys=None,
                       version=None):
    """Short hash of everything that decides the LLM's answers for one arm.

    Covers every prompt (rule text, retrieved knowledge, glossary lines, extra context,
    instructions), the rule identities `keys` (e.g. file names, so the same rule text
    from another file counts as different), the prompt version, the model, temperature,
    top_p and the number of runs. `prompts` is the output of build_prompts() or a plain
    list of prompts.
    """
    import hashlib
    msgs = [p[0] if isinstance(p, tuple) else p for p in prompts]
    payload = {
        "prompt_version": _version(version),
        "prompts": msgs,
        "keys": list(keys) if keys is not None else None,
        "model": model or SETTINGS["model"],
        "temperature": SETTINGS["temperature"] if temperature is None else temperature,
        "top_p": SETTINGS["top_p"] if top_p is None else top_p,
        "runs": runs,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def classify_all(rules, runs=None, use_rag=True, extra_lines_fn=None, out_name=None,
                 temperature=None, top_p=None, verbose=True, prompts=None, fingerprint=None,
                 version=None):
    """Classify every rule `runs` times; one DataFrame row per (rule, run).

    use_rag=True:   context = variable definitions from the glossary + top-k chunks
                    retrieved from the knowledge base (src/rag.py).
    use_rag=False:  empty context (baseline without knowledge).
    extra_lines_fn: optional function rule -> list of strings added to [Context]
                    (Member D's hook, e.g. confounder evidence).
    The table is saved to results/tables/<out_name>.csv
    (default "llm_rag" or "llm_norag"). Returns the DataFrame.
    prompts:     optional output of build_prompts() for these rules (use_rag and
                 extra_lines_fn are then not used again).
    fingerprint: optional prompt_fingerprint(); stored in every row (column
                 "fingerprint") so a cached table can be checked before it is reused.
    version:     prompt version used when the prompts are built here.
    """
    import pandas as pd
    from tqdm.auto import tqdm

    runs = runs or SETTINGS["runs"]
    # Retrieval is deterministic, so it is done once per rule, not per run.
    if prompts is None:
        prompts = build_prompts(rules, use_rag, extra_lines_fn, version)
    if len(prompts) != len(rules):
        raise ValueError(f"{len(prompts)} prompts for {len(rules)} rules")

    rows = []
    for rule_id, rule in enumerate(tqdm(rules, disable=not verbose, desc="rules")):
        prompt, sources = prompts[rule_id]
        for run in range(1, runs + 1):
            result = classify_rule(prompt, temperature, top_p)
            rows.append({
                "rule_id": rule_id, "run": run,
                "antecedent": " AND ".join(rule["antecedent"]),
                "consequent": " AND ".join(rule["consequent"]),
                "support": rule.get("support"), "confidence": rule.get("confidence"),
                "lift": rule.get("lift"),
                "use_rag": use_rag, "context_sources": sources,
                "model": SETTINGS["model"],
                "temperature": SETTINGS["temperature"] if temperature is None else temperature,
                "top_p": SETTINGS["top_p"] if top_p is None else top_p,
                "fingerprint": fingerprint,
                **result,
            })

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{out_name or ('llm_rag' if use_rag else 'llm_norag')}.csv"
    df.to_csv(path, index=False)
    if verbose:
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"saved {len(df)} rows to {shown}  "
              f"(failed: {int(df['failed'].sum())})")
    return df
