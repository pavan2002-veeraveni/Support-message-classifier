import json

import pytest

import m1_rules
import m3_deep
from agent_runtime import Agent, AgentError, redact
from config import LABELS
from harness import evaluate, load_split
from m4_agent import AgentClassifier, lookup_policy

FINAL = '{"action":"final","label":"bug","confidence":0.9,"reasoning_summary":"x"}'


def fake(*replies):
    queue = list(replies)

    def llm(messages):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, 100, 20
    return llm


def agent(llm, **kwargs):
    return Agent(llm, LABELS, {"lookup_policy": lookup_policy}, backoff=0, **kwargs)


def test_split_is_reproducible_disjoint_and_stratified():
    (a_train, a_test), (_, b_test) = load_split(), load_split()
    assert a_test.equals(b_test)
    assert not set(a_train.text) & set(a_test.text)
    assert set(a_test.label.value_counts()) == {60}


def test_vocabulary_has_no_test_only_words():
    train, _ = load_split()
    assert "zzzunseen" not in m3_deep.build_vocab(train.text)
    assert m3_deep.encode("", {})[0] == m3_deep.UNK
    assert len(m3_deep.encode("a " * 100, {})) == m3_deep.MAX_LEN


def test_rules_explain():
    assert m1_rules.explain("I want a refund")["rule"] == "refund"
    assert m1_rules.explain("hello")["rule"] is None


def test_agent_tool_loop_and_trace(tmp_path):
    result = agent(fake('{"action":"lookup_policy","query":"bug"}', FINAL), trace_dir=tmp_path).run("card broke")
    assert result.tool_used and result.label == "bug" and result.input_tokens == 200
    trace = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert trace["steps"][0]["action"] == "lookup_policy"


def test_agent_rejects_bad_labels_and_terminates():
    bad = '{"action":"final","label":"spam"}'
    with pytest.raises(AgentError):
        agent(fake(bad, bad, bad)).run("x")


def test_agent_retries_then_succeeds_or_fails():
    assert agent(fake(TimeoutError(), FINAL)).run("x").label == "bug"
    with pytest.raises(AgentError):
        agent(fake(*[TimeoutError()] * 3)).run("x")


def test_cost_comes_from_usage(tmp_path):
    clf = AgentClassifier(llm=fake(FINAL), trace_dir=tmp_path)
    clf.predict("x")
    assert clf.spend() == pytest.approx((100 * 0.10 + 20 * 0.50) / 1e6)


def test_redaction():
    out = redact("mail a@b.com card 4111 1111 1111 1111 key sk-abcdefgh123456")
    assert "a@b.com" not in out and "4111" not in out and "abcdefgh" not in out


def test_failed_predictions_count_as_wrong(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.RESULTS", tmp_path)

    def boom(_):
        raise RuntimeError

    result = evaluate("boom", boom, repeats=1, warmup=False)
    assert result["errors"] == 180 and result["accuracy"] == 0


def test_hybrid_trusted_rules_and_recorded_traces(tmp_path, monkeypatch):
    from hybrid import Hybrid

    monkeypatch.setattr("hybrid.TRACES", tmp_path)
    hybrid = Hybrid()
    assert "how-question" not in hybrid.trusted_rules
    assert "refund" in hybrid.trusted_rules
    hybrid.predict("No refund showing in my statement.")
    hybrid.predict("Why did the app deny my top-up?")
    hybrid.save_example_traces()
    saved = {p.name for p in tmp_path.glob("hybrid_route_*.json")}
    assert "hybrid_route_rules.json" in saved
    assert "hybrid_route_ml.json" in saved


def test_lookup_policy_returns_all_labels_and_tie_breakers():
    data = json.loads(lookup_policy("billing"))
    assert set(LABELS).issubset(data)
    assert "tie-breakers" in data
