"""Prompt, answer parsing, knowledge-base chunking, retrieval query and cache fingerprint.

No LLM and no embedding model are needed: retrieval itself is not called here.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src import llm_diagnose as llm
from src import rag

ROOT = Path(__file__).resolve().parents[1]
RULE = {"antecedent": ["CHL_CDDT_1=[7.5,8.1)"],
        "consequent": ["CHL_COOL_1=[129.7,191.1)", "CHL_SWCD_TEMP_1=[73.4,91.5)"],
        "support": 0.024, "confidence": 0.85, "lift": 13.06}


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

PAPER_USER = (
    '[User]\nPlease reply in JSON with three fields: 1. "validity": true or false; '
    '2. "label": one of {"0 Invalid rules", "1 Design anomaly", "2 Operational anomaly", '
    '"3 Performance degradation"}; 3. "reason": concise (<=60 words) explanation. '
    'validity is true only if the rule indicates an anomaly (labels 1-3); for label 0 it is false.')


def test_paper_version_is_the_pre_fix_prompt():
    user = llm.build_prompt(llm.rule_to_text(RULE), None, version="paper")[1]["content"]
    assert user.endswith("[Context]\nNone\n\n" + PAPER_USER)
    assert "Categories:" not in user and "Normal operation" not in user


def test_default_version_comes_from_config():
    assert llm.DEFAULT_VERSION == rag.DEFAULT_VERSION == "paper"
    rule_text = llm.rule_to_text(RULE)
    assert llm.build_prompt(rule_text, None) == llm.build_prompt(rule_text, None, version="paper")
    with pytest.raises(ValueError):
        llm.build_prompt(rule_text, None, version="other")


def test_prompt_has_category_definitions_without_context():
    user = llm.build_prompt(llm.rule_to_text(RULE), None, version="fixed")[1]["content"]
    assert "[Context]\nNone" in user                      # no-RAG arm still gets definitions
    for k, name in llm.LABELS.items():
        assert f"- {name}: {llm.CATEGORY_DEFINITIONS[k]}" in user
    assert "Invalid" not in user
    assert "0 Normal operation" in user
    assert "for label 0 (normal operation) it is false" in user


def test_degradation_defined_against_plant_range_not_time():
    d = llm.CATEGORY_DEFINITIONS[3]
    assert "normal range" in d and "over time" not in d


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (0, 0), ("2", 2), ("3 Performance degradation", 3), ("Operational anomaly", 2),
    ("0 Normal operation", 0), ("Normal operation", 0),
    ("0 Invalid rules", 0), ("Invalid rule", 0),            # old wording still parses
])
def test_parse_label(value, expected):
    assert llm._parse_label(value) == expected


def test_parse_label_rejects_garbage():
    with pytest.raises(ValueError):
        llm._parse_label("maybe")


# ---------------------------------------------------------------------------
# Fingerprint (cache safety)
# ---------------------------------------------------------------------------

def _prompts(rule=RULE, extra=None, version="fixed"):
    return [(llm.build_prompt(llm.rule_to_text(rule), None, extra, version), "")]


def test_fingerprint_includes_prompt_version():
    # the same messages under another version label must not share a cache
    same = _prompts()
    assert (llm.prompt_fingerprint(same, 3, 0.7, keys=["f1"], version="fixed")
            != llm.prompt_fingerprint(same, 3, 0.7, keys=["f1"], version="paper"))
    assert (llm.prompt_fingerprint(_prompts(version="paper"), 3, 0.7, keys=["f1"], version="paper")
            != llm.prompt_fingerprint(_prompts(version="fixed"), 3, 0.7, keys=["f1"], version="fixed"))


def test_fingerprint_is_stable_and_sensitive():
    base = llm.prompt_fingerprint(_prompts(), 3, 0.7, keys=["f1"])
    assert base == llm.prompt_fingerprint(_prompts(), 3, 0.7, keys=["f1"])
    other_rule = dict(RULE, confidence=0.5)
    variants = [
        llm.prompt_fingerprint(_prompts(other_rule), 3, 0.7, keys=["f1"]),       # rule set
        llm.prompt_fingerprint(_prompts(extra=["new line"]), 3, 0.7, keys=["f1"]),  # context
        llm.prompt_fingerprint(_prompts(), 5, 0.7, keys=["f1"]),                 # runs
        llm.prompt_fingerprint(_prompts(), 3, 0.2, keys=["f1"]),                 # temperature
        llm.prompt_fingerprint(_prompts(), 3, 0.7, keys=["f2"]),                 # rule identity
        llm.prompt_fingerprint(_prompts(), 3, 0.7, keys=["f1"], model="other"),  # model
    ]
    assert base not in variants and len(set(variants)) == len(variants)


def test_classify_all_stores_fingerprint(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(llm, "classify_rule", lambda *a, **k: {
        "validity": False, "label": 0, "reason": "", "failed": False, "error": "", "raw": "",
        "latency_s": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    df = llm.classify_all([RULE], runs=2, use_rag=False, out_name="x", verbose=False,
                          fingerprint="abc123")
    assert list(df["fingerprint"]) == ["abc123", "abc123"]
    assert set(pd.read_csv(tmp_path / "x.csv")["fingerprint"]) == {"abc123"}


# ---------------------------------------------------------------------------
# Knowledge base and retrieval query
# ---------------------------------------------------------------------------

def test_comments_are_not_chunks(tmp_path):
    (tmp_path / "a.md").write_text("# T\n\n<!-- a note\nover two lines -->\n\n- fact one\n- fact two\n",
                                   encoding="utf-8")
    chunks = rag.load_documents(tmp_path, exclude=())
    assert [c["text"] for c in chunks] == ["fact one", "fact two"]


def test_index_excludes_always_present_files():
    sources = {c["source"] for c in rag.documents("fixed")}
    assert "glossary.md" not in sources and "01_plant_design.md" not in sources
    texts = " ".join(c["text"] for c in rag.documents("fixed"))
    assert "Category 0" not in texts and "Units in the data" not in texts


def test_paper_index_is_the_frozen_knowledge_base():
    chunks = rag.documents("paper")
    sources = {c["source"] for c in chunks}
    assert sources == {"01_plant_design.md", "02_control_sequence.md", "03_expert_rules.md",
                       "04_rule_categories.md"}                  # glossary not indexed, README.txt ignored
    texts = " ".join(c["text"] for c in chunks)
    assert "Units in the data" in texts and "Category 0" in texts   # the pre-fix content
    assert len(chunks) == 44                                     # as reported before PR #36


def test_paper_query_is_rule_text_plus_glossary_lines():
    rule_text = llm.rule_to_text(RULE)
    q = rag.retrieval_query(rule_text, "paper")
    assert q == rule_text + "\n" + "\n".join(rag.describe_variables(rule_text, "paper"))
    assert rag.describe_variables(rule_text, "paper") == ["CHL_SWCD_TEMP_1 = condenser water leaving a chiller (degF), unit 1"]


def test_retrieval_query_has_equipment_and_names_but_no_numbers():
    q = rag.retrieval_query(llm.rule_to_text(RULE), "fixed")
    assert q.startswith("chiller. ")
    assert "condenser-water temperature rise through a chiller" in q
    assert not re.search(r"\d", q)                      # no bins, support, units' ranges
    assert "degF" not in q and "Support" not in q


def test_glossary_covers_every_mined_variable():
    specs = json.loads((ROOT / "results" / "breakpoints.json").read_text(encoding="utf-8"))
    g = rag._load_glossary(version="fixed")
    missing = [v for v in specs if rag._glossary_entry(v, g)[0] is None]
    assert missing == []


def test_knowledge_base_has_no_conflicting_plant_numbers():
    kb = " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "knowledge_base").glob("*.md"))
    assert "lower limit of 34" not in kb
    assert "52 degF when outdoor air" not in kb and "42 degF when it is 80" not in kb
    assert "COP about 5-7 at good" not in kb             # textbook range only as "does NOT apply"
