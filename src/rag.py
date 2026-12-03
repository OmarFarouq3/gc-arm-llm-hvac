"""Knowledge base and retrieval.

Paper: Section 3.4. Sources: design/nameplate data, normal operating ranges,
maintenance records and expert rules.

How it works
1. load_documents() reads knowledge_base/*.md and cuts each file into small chunks
   (one bullet point or one short paragraph each), remembering the source file.
2. build_index() turns every chunk into a vector with a sentence-transformers model
   and puts the vectors into a FAISS index (cosine similarity). The index is cached
   in .cache/rag/ and only rebuilt when the documents or the model change.
3. retrieve() embeds a query built from the rule (see below) and returns the k most
   similar chunks (k = rag.top_k in config.yaml, the paper's top-k mechanism).

The glossary (knowledge_base/glossary.md) is NOT indexed. Rule items use codes like
"CT_SW_TEMP_1=[60,62.1)" that an embedding model does not understand, so
describe_variables() looks the codes up in the glossary; its full output (with units and
this plant's normal range) goes into every RAG prompt as variable definitions.

Retrieval query (changed after the development-set review): the query used to be the
rule text plus the full glossary lines. Those lines are written in the vocabulary of
definitions (units, "degF", "GPM", "leaving minus entering"), so the nearest chunks were
the plant's unit and definition bullets: "Units in the data" was retrieved for 204 of 320
rules, while the category definitions and the expert rules on sensor bias, PI tuning and
low delta T were never retrieved. Two principled changes:
  a) The query describes WHAT the rule is about: the equipment its variables belong to
     ("chiller", "cooling tower", "three-way bypass valve", ...) plus the short name of
     each variable (glossary text before the first parenthesis). Numbers (bin edges,
     support, confidence, lift), units and normal ranges are left out: the embedding
     model cannot compare numbers, and they only pull the query towards definitional text.
  b) Information that is already in every prompt is not indexed (it would only take
     top-k slots): the glossary, units and variable definitions (moved into glossary.md),
     the category definitions (always in the [User] block, src/llm_diagnose.py) and the
     plant layout (01_plant_design.md; its bullets mention chillers, pumps and towers, so
     they matched almost every rule; a condensed layout line is in llm.plant_context,
     which every arm receives). Excluded files: config.yaml -> rag.exclude_from_index.
     HTML comments (<!-- ... -->) in the knowledge base are notes, not knowledge.

Prompt versions (config.yaml -> llm.prompt_version; every function takes `version`):
  "paper"  the method as reproduced before PR #36: knowledge_base/paper/ (a frozen copy),
           only the glossary is excluded from the index, and the query is the rule text
           plus its glossary lines (the old query described above).
  "fixed"  the changes a) and b) above, on knowledge_base/.
The version is part of every prompt fingerprint (src/llm_diagnose.py).

Retrieval frequency on the development set:  python -m src.rag --report [--version fixed]

Owner: Member C
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

# Load .env before sentence-transformers / huggingface_hub are imported (they are
# imported lazily in _get_model), so HF_HOME from .env sets the model cache folder.
load_dotenv(ROOT / ".env")
KB_DIR = ROOT / "knowledge_base"
CACHE_DIR = ROOT / ".cache" / "rag"          # git-ignored
GLOSSARY_FILE = "glossary.md"

_CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
DEFAULT_MODEL = _CONFIG["rag"]["embedding_model"]
DEFAULT_TOP_K = _CONFIG["rag"]["top_k"]
VERSIONS = ("paper", "fixed")
DEFAULT_VERSION = (_CONFIG.get("llm") or {}).get("prompt_version", "paper")
KB_DIRS = {"paper": KB_DIR / "paper", "fixed": KB_DIR}
_EXCLUDE_CFG = _CONFIG["rag"].get("exclude_from_index") or {}
if not isinstance(_EXCLUDE_CFG, dict):          # older config: one list for every version
    _EXCLUDE_CFG = {v: _EXCLUDE_CFG for v in VERSIONS}
INDEX_EXCLUDES = {v: tuple(_EXCLUDE_CFG.get(v) or (GLOSSARY_FILE,)) for v in VERSIONS}
INDEX_EXCLUDE = INDEX_EXCLUDES["fixed"]

# Loaded once per Python process (see _get_index / _get_model); one index per version.
_models = {}
_state = {}


def _version(version):
    version = version or DEFAULT_VERSION
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; use one of {VERSIONS}")
    return version


# ---------------------------------------------------------------------------
# 1. Documents -> chunks
# ---------------------------------------------------------------------------

def load_documents(folder=KB_DIR, exclude=INDEX_EXCLUDE):
    """Split every .md file in `folder` into chunks.

    A chunk is one bullet point ("- ...", continuation lines included) or one
    paragraph. Headings are not chunks; the nearest heading is kept as "section".

    Returns a list of dicts: {"id", "source", "section", "text"}.
    """
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        if path.name in exclude:
            continue
        section = ""
        current = []

        def flush():
            text = " ".join(current).strip()
            if text:
                chunks.append({"id": len(chunks), "source": path.name,
                               "section": section, "text": text})
            current.clear()

        text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):              # heading: new section
                flush()
                section = stripped.lstrip("#").strip()
            elif not stripped:                        # blank line ends a paragraph
                flush()
            elif re.match(r"^[-*]\s+", stripped):     # new bullet
                flush()
                current.append(re.sub(r"^[-*]\s+", "", stripped))
            else:                                     # continuation / paragraph text
                current.append(stripped)
        flush()
    return chunks


# ---------------------------------------------------------------------------
# 2. Chunks -> FAISS index (cached)
# ---------------------------------------------------------------------------

def _get_model(model_name):
    """Load a sentence-transformers model once and reuse it."""
    if model_name not in _models:
        from sentence_transformers import SentenceTransformer
        _models[model_name] = SentenceTransformer(model_name)
    return _models[model_name]


def _embed(texts, model_name):
    """Unit-length float32 vectors, so inner product = cosine similarity."""
    vecs = _get_model(model_name).encode(list(texts), normalize_embeddings=True,
                                         show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


def build_index(chunks, model_name=DEFAULT_MODEL, cache_dir=CACHE_DIR, version=None):
    """Embed the chunks and build a FAISS inner-product index.

    The cache key is a hash of the model name and all chunk texts, so editing any
    knowledge-base file (or switching model) triggers a rebuild automatically.
    Returns the FAISS index; row i of the index is chunks[i]. The index becomes the
    one retrieve() uses for `version`.
    """
    import faiss

    key = hashlib.sha256(json.dumps([model_name, [c["source"] + c["text"] for c in chunks]])
                         .encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(cache_dir)
    index_path = cache_dir / f"index_{key}.faiss"

    if index_path.exists():
        index = faiss.read_index(str(index_path))
    else:
        vecs = _embed([c["text"] for c in chunks], model_name)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        cache_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_path))

    _state[_version(version)] = {"index": index, "chunks": chunks, "model": model_name}
    return index


def documents(version=None):
    """The chunks that are indexed for a prompt version."""
    version = _version(version)
    return load_documents(KB_DIRS[version], INDEX_EXCLUDES[version])


def _get_index(version=None):
    """Return (index, chunks, model) of a version, building / loading it on first use."""
    version = _version(version)
    if version not in _state:
        build_index(documents(version), DEFAULT_MODEL, version=version)
    st = _state[version]
    return st["index"], st["chunks"], st["model"]


# ---------------------------------------------------------------------------
# 3. Glossary lookup for variable codes
# ---------------------------------------------------------------------------

def _load_glossary(folder=None, version=None):
    """{"CT_SW_TEMP": "water leaving ... (degF)", ...} from the version's glossary.md
    (`folder` overrides the version's knowledge-base folder)."""
    path = Path(folder or KB_DIRS[_version(version)]) / GLOSSARY_FILE
    glossary = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*-\s*([A-Z0-9_]+):\s*(.+)$", line)
            if m:
                glossary[m.group(1)] = m.group(2).strip()
    return glossary


_CODE_RE = re.compile(r"\b([A-Z][A-Z0-9_]*[A-Z0-9])\b")


def _rule_codes(text):
    """Variable codes in order of appearance, without duplicates."""
    seen = []
    for code in _CODE_RE.findall(text):
        if code not in seen:
            seen.append(code)
    return seen


def _glossary_entry(code, glossary):
    """(definition, unit number) for a code, or (None, None) if it is not in the glossary."""
    if code in glossary:
        return glossary[code], None
    m = re.match(r"^(.*)_(\d)$", code)
    if m and m.group(1) in glossary:
        return glossary[m.group(1)], m.group(2)
    return None, None


# Equipment a variable belongs to, from its prefix (longest prefix first).
EQUIPMENT = (
    ("CWL_PRI_", "primary chilled-water loop and pumps"),
    ("CWL_SEC_", "secondary chilled-water loop, pumps and differential pressure"),
    ("CDWL_", "condenser water loop and pumps"),
    ("CHL_", "chiller"),
    ("CT_", "cooling tower and fan"),
    ("TWV_", "three-way bypass valve"),
    ("OA_", "outdoor weather"),
    ("PLANT_", "whole-plant power and efficiency"),
)


def retrieval_query(rule_text, version=None):
    """What the rule is about, in words: its equipment, then the short name of each variable.

    e.g. "Antecedent: CT_FAN_SPD_1=>=0.9; Consequent: CT_SW_TEMP_1=>=71.2; ..." ->
         "cooling tower and fan. cooling tower fan speed; water leaving (supply)
          temperature of a cooling tower"
    Numbers, units and normal ranges are left out (see the module docstring).
    Falls back to the rule text when no code is known.
    version "paper": the old query, rule text + one glossary line per variable.
    """
    version = _version(version)
    if version == "paper":
        definitions = describe_variables(rule_text, version)
        return rule_text + ("\n" + "\n".join(definitions) if definitions else "")
    glossary = _load_glossary(version=version)
    equipment, names = [], []
    for code in _rule_codes(rule_text):
        for prefix, eq in EQUIPMENT:
            if code.startswith(prefix):
                if eq not in equipment:
                    equipment.append(eq)
                break
        definition, _ = _glossary_entry(code, glossary)
        if definition:
            name = definition.split(" (")[0].strip()
            if name not in names:
                names.append(name)
    if not names:
        return rule_text
    return "; ".join(equipment) + ". " + "; ".join(names)


def describe_variables(text, version=None):
    """Find variable codes in `text` and return one definition line per code,
    e.g. "CT_SW_TEMP_1 = water leaving (supply) temperature of a cooling tower (degF), unit 1".
    Unknown names (e.g. the paper's "Cooling capacity") are skipped. Definitions come
    from the glossary of the prompt version."""
    glossary = _load_glossary(version=version)
    lines = []
    for code in _rule_codes(text):
        definition, unit = _glossary_entry(code, glossary)   # unit number _1.._3 stripped
        if definition:
            lines.append(f"{code} = {definition}" + (f", unit {unit}" if unit else ""))
    return lines


# ---------------------------------------------------------------------------
# 4. Retrieval
# ---------------------------------------------------------------------------

def retrieve(rule_text, k=None, version=None):
    """Return the k knowledge chunks most similar to the rule.

    The query is retrieval_query(rule_text, version): for "fixed" the rule's equipment
    and variable names in words (see the module docstring for why not the raw rule
    text); for "paper" the rule text plus its glossary lines.
    Each result is a chunk dict with an extra "score" (cosine similarity).
    """
    k = k or DEFAULT_TOP_K
    index, chunks, model = _get_index(version)
    query = retrieval_query(rule_text, version)
    scores, ids = index.search(_embed([query], model), min(k, len(chunks)))
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]


def retrieval_report(rules_csv=ROOT / "results" / "tables" / "experiment_rules.csv", k=DEFAULT_TOP_K,
                     version=None):
    """How often each knowledge chunk is retrieved for the rules in `rules_csv`.

    Uses only the rule text (never the labels). Returns a DataFrame with one row per
    chunk: source, id, section, times retrieved, share of rules, start of the text.
    """
    import pandas as pd
    from src.llm_diagnose import rule_to_text
    df = pd.read_csv(rules_csv)
    _, chunks, _ = _get_index(version)
    counts = {c["id"]: 0 for c in chunks}
    for r in df.itertuples():
        rule = {"antecedent": r.antecedent.split(" AND "), "consequent": r.consequent.split(" AND "),
                "support": r.support, "confidence": r.confidence, "lift": r.lift}
        for c in retrieve(rule_to_text(rule), k, version):
            counts[c["id"]] += 1
    rep_ = pd.DataFrame([{"source": c["source"], "id": c["id"], "section": c["section"],
                          "retrieved": counts[c["id"]], "share_of_rules": counts[c["id"]] / len(df),
                          "text": c["text"][:90]} for c in chunks])
    return rep_.sort_values(["retrieved", "id"], ascending=[False, True]).reset_index(drop=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Knowledge-base retrieval")
    ap.add_argument("--report", action="store_true",
                    help="retrieval frequency per chunk on results/tables/experiment_rules.csv")
    ap.add_argument("--rules", default=str(ROOT / "results" / "tables" / "experiment_rules.csv"))
    ap.add_argument("--out", help="also save the report as CSV")
    ap.add_argument("--version", choices=VERSIONS, default=DEFAULT_VERSION)
    args = ap.parse_args()
    if args.report:
        import pandas as pd
        rep_ = retrieval_report(args.rules, version=args.version)
        pd.set_option("display.width", 220, "display.max_colwidth", 90, "display.max_rows", 200)
        print(rep_.drop(columns="section").to_string(index=False))
        print("\nby file:\n" + rep_.groupby("source")["retrieved"].sum().to_string())
        print(f"never retrieved: {int((rep_.retrieved == 0).sum())} of {len(rep_)} chunks")
        if args.out:
            rep_.to_csv(args.out, index=False)
    else:
        q = "Antecedent: CT_FAN_SPD_1=>=0.9; Consequent: CT_SW_TEMP_1=>=71.2"
        print("query:", retrieval_query(q, args.version))
        for c in retrieve(q, version=args.version):
            print(f"{c['score']:.3f}  [{c['source']}]  {c['text'][:100]}")
