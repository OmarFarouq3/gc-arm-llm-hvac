"""--model / --base-url: provider options, keys, fingerprint, rejected parameters,
reasoning detection, sample check, output folder and the comparison table. No LLM calls."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import llm_diagnose as llm
from src import model_comparison as mc
from src import run_experiment as rx

OR = "https://openrouter.ai/api/v1"
PROMPT = [{"role": "user", "content": "x"}]


@pytest.fixture(autouse=True)
def restore_settings():
    saved = dict(llm.SETTINGS)
    yield
    llm.SETTINGS.clear()
    llm.SETTINGS.update(saved)
    llm._client = None


@pytest.mark.parametrize("url,prov", [("http://localhost:11434/v1", "ollama"), (OR, "openrouter"),
                                      ("https://api.openai.com/v1", "openai")])
def test_provider(url, prov):
    assert llm.provider(url) == prov


def test_reasoning_switch_per_provider():
    assert llm.request_options("qwen3:8b", "http://localhost:11434/v1") == {"reasoning_effort": "none"}
    assert llm.request_options("qwen/x", OR, supported=["top_p", "reasoning"]) == \
        {"reasoning": {"effort": "none"}}
    assert llm.request_options("qwen/qwen3-235b-a22b-2507", OR, supported=["top_p"]) == {}
    assert llm.request_options("gpt-4o", "https://api.openai.com/v1") == {}


def test_keys_come_from_the_right_variable_and_are_never_shown(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-SECRET")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oa-SECRET")
    shown = llm.configure("qwen/x", OR, supported=[])
    assert llm.SETTINGS["api_key"] == "sk-or-SECRET"
    fp = llm.prompt_fingerprint([PROMPT], 3, keys=["f"])
    assert "SECRET" not in json.dumps(shown) and "SECRET" not in fp
    llm.configure("gpt-4o", "https://api.openai.com/v1")
    assert llm.SETTINGS["api_key"] == "sk-oa-SECRET"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit) as e:
        llm.configure("qwen/x", OR, supported=[])
    assert "OPENROUTER_API_KEY" in str(e.value) and "SECRET" not in str(e.value)


def test_fingerprint_includes_model_and_endpoint_but_keeps_the_default():
    base = llm.prompt_fingerprint([PROMPT], 3, keys=["f"])
    llm.configure(None, "http://localhost:11434/v1", require_key=False)       # the default again
    assert llm.prompt_fingerprint([PROMPT], 3, keys=["f"]) == base             # old caches stay valid
    llm.configure("other-model", None, require_key=False)
    m = llm.prompt_fingerprint([PROMPT], 3, keys=["f"])
    llm.configure(None, OR, supported=[], require_key=False)
    u = llm.prompt_fingerprint([PROMPT], 3, keys=["f"])
    llm.configure(None, OR, supported=["reasoning"], require_key=False)
    r = llm.prompt_fingerprint([PROMPT], 3, keys=["f"])
    assert len({base, m, u, r}) == 4


class _Rejected(Exception):
    status_code = 400


def _fake_client(calls, reject=None, reasoning=None):
    def create(messages, **kw):
        calls.append(kw)
        if reject and reject in kw:
            raise _Rejected(f"Error code: 400 - unsupported parameter: {reject}")
        msg = SimpleNamespace(content='{"validity": true, "label": 2, "reason": "r"}',
                              model_extra={"reasoning": reasoning} if reasoning else {})
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_rejected_parameter_is_dropped_and_recorded(monkeypatch):
    llm.configure("m", "https://api.example.com/v1", require_key=False)
    calls = []
    monkeypatch.setattr(llm, "_get_client", lambda: _fake_client(calls, reject="top_p"))
    out = llm.classify_rule(PROMPT)
    assert not out["failed"] and out["label"] == 2
    assert "top_p" in calls[0] and "top_p" not in calls[1]
    assert "top_p" not in json.loads(out["request"]) and llm.SETTINGS["dropped"] == ["top_p"]
    llm.classify_rule(PROMPT)
    assert len(calls) == 3                                 # dropped for the rest of the run


def test_other_errors_are_not_retried(monkeypatch):
    llm.configure("m", "https://api.example.com/v1", require_key=False)
    calls = []
    monkeypatch.setattr(llm, "_get_client", lambda: _fake_client(calls, reject="model"))
    out = llm.classify_rule(PROMPT)                        # "model" is not an optional parameter
    assert out["failed"] and out["error"].startswith("API error") and len(calls) == 1


def test_reasoning_text_is_detected(monkeypatch):
    llm.configure("m", "https://api.example.com/v1", require_key=False)
    monkeypatch.setattr(llm, "_get_client", lambda: _fake_client([], reasoning="let me think"))
    assert llm.classify_rule(PROMPT)["reasoning_chars"] == len("let me think")
    msg = SimpleNamespace(content="", model_extra={})
    assert llm._reasoning_text(msg, "<think>abc</think>{}") == "abc"
    assert llm._reasoning_text(msg, '{"a": 1}') == ""


def test_safe_model_name():
    assert rx.safe_model_name("qwen/qwen3-235b-a22b-2507") == "qwen_qwen3-235b-a22b-2507"
    assert rx.safe_model_name("qwen3:8b") == "qwen3_8b"


def _rules():
    return [{"file": "f1", "antecedent": ["A=1"], "consequent": ["B=1"], "label": 0},
            {"file": "f1", "antecedent": ["A=2"], "consequent": ["B=2"], "label": 2}]


def _save(path, rules):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"rule_id": i, "file": r["file"], "label": r["label"],
                   "antecedent": " AND ".join(r["antecedent"]), "consequent": " AND ".join(r["consequent"])}
                  for i, r in enumerate(rules)]).to_csv(path, index=False)


def test_saved_sample_must_match(tmp_path):
    p = tmp_path / "experiment_rules.csv"
    assert rx.check_saved_sample(_rules(), p) is False
    _save(p, _rules())
    assert rx.check_saved_sample(_rules(), p) is True
    with pytest.raises(SystemExit):
        rx.check_saved_sample(list(reversed(_rules())), p)            # order matters (rule_id)
    changed = _rules()
    changed[1]["label"] = 3
    with pytest.raises(SystemExit):
        rx.check_saved_sample(changed, p)


def _answers(model, preds, base="http://x"):
    rows = []
    for run, pr in enumerate(preds, 1):
        for i, (r, p) in enumerate(zip(_rules(), pr)):
            rows.append({"rule_id": i, "run": run, "antecedent": r["antecedent"][0],
                         "consequent": r["consequent"][0], "validity": p > 0, "label": p,
                         "failed": False, "model": model, "base_url": base})
    return pd.DataFrame(rows)


def test_comparison_reads_root_and_model_folders(tmp_path):
    _save(tmp_path / "experiment_rules.csv", _rules())
    _answers("small", [[2, 2], [0, 2], [2, 2]]).to_csv(tmp_path / "llm_paper_rag.csv", index=False)
    (tmp_path / "model_big").mkdir()
    _answers("big", [[0, 2]] * 3).to_csv(tmp_path / "model_big" / "llm_paper_rag.csv", index=False)
    _answers("big", [[0, 0]] * 3).to_csv(tmp_path / "model_big" / "llm_paper_norag.csv", index=False)
    out, per = mc.build(tmp_path)
    ours = out[out["source"].str.startswith("ours")].set_index(["model", "arm"])
    assert ours.loc[("big", "paper_rag"), "accuracy"] == 1.0 and ours.loc[("big", "paper_rag"), "auc"] == 1.0
    assert ours.loc[("big", "paper_rag"), "consistency"] == 1.0
    assert np.isclose(ours.loc[("small", "paper_rag"), "accuracy"], (1 + 2 + 1) / 6)
    assert ours.loc[("big", "paper_norag"), "rag"] == "no"
    assert (out["source"].str.startswith("paper")).sum() == 4                  # Qwen-3, GPT-4o x RAG
    assert list(per.columns) == ["file", "small (RAG yes)", "big (RAG no)", "big (RAG yes)"]
    md = mc.to_markdown(out, per)
    assert "| ours (seed 43) | big | yes | 100.0 ± 0.0 |" in md


def test_comparison_rejects_answers_for_other_rules(tmp_path):
    _save(tmp_path / "experiment_rules.csv", _rules())
    bad = _answers("m", [[0, 2]] * 3)
    bad.loc[0, "antecedent"] = "Z=9"
    bad.to_csv(tmp_path / "llm_paper_rag.csv", index=False)
    with pytest.raises(ValueError):
        mc.build(tmp_path)
