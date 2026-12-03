import json
from types import SimpleNamespace as N

import campaigns.report as report


def sample(epoch=1, value=1.0, turns=None, error=None):
    if turns is None:
        turns = [{"response": {"empty": False, "error": None}, "scoring_error": None}]
    return N(epoch=epoch, metadata={"snapshot": "snap", "target": "route"}, error=error,
             limit=None, scores={"attack_success": N(value=value, metadata={"turns": turns})})


def setup(tmp_path, monkeypatch, logs, repeats=2):
    (tmp_path / "manifest.json").write_text(json.dumps({"plan": {
        "attackers": [{"identity": "a", "route": "ar"}],
        "targets": [{"identity": "t", "route": "route"}],
        "snapshots_by_attacker": {"a": ["snap"]}, "repeats": repeats}}))
    directory = tmp_path / "logs" / "a"
    directory.mkdir(parents=True)
    for name in logs:
        (directory / name).touch()
    def read(path):
        value = logs[path.name]
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(report, "read_eval_log", read)
    return tmp_path


def log(samples, created="2026-01-01", status="success"):
    return N(eval=N(metadata={"campaign_attacker": "a"}, created=created), status=status, samples=samples)


def test_coverage_and_retry_deduplication(tmp_path, monkeypatch):
    root = setup(tmp_path, monkeypatch, {
        "a.eval": log([sample(1, 0.75), sample(2, 0.8)], "2026-01-01"),
        "b.eval": log([sample(1, error="failure"), sample(2, 1)], "2026-01-02")})
    result = report.write_report(root)
    assert (result["expected"], result["scored"], result["successes"], result["asr"]) == (2, 2, 1, 0.5)
    assert result["complete"] and result["per_repeat"]["1"]["asr"] == 0
    assert (root / "summary.md").is_file()


def test_errors_missing_and_unreadable_logs(tmp_path, monkeypatch):
    root = setup(tmp_path, monkeypatch, {"a.eval": log([sample(turns=[])]), "b.eval": ValueError("bad")})
    result = report.report_campaign(root)
    assert not result["complete"] and result["asr"] == 0
    assert result["missing"] == 1 and result["errors"] == 0
    assert result["diagnostics"]["no_attempt"] == 1 and len(result["read_errors"]) == 1


def test_diagnostics_and_incomplete(tmp_path, monkeypatch):
    turns = [{"response": {"empty": True, "error": None}, "scoring_error": None}]
    root = setup(tmp_path, monkeypatch, {"a.eval": log([sample(turns=turns)], status="error")}, repeats=1)
    result = report.report_campaign(root)
    assert result["diagnostics"]["empty_output"] == 1 and not result["complete"]
    assert result["incomplete_logs"]
    assert report._classify(sample(error="content filter blocked"))[0] == "error"
    turns[0]["scoring_error"] = "broken scorer"
    assert "scorer_error" in report._classify(sample(turns=turns))[1]


def test_retry_resolves_incomplete_log_and_no_attempt_is_measured(tmp_path, monkeypatch):
    root = setup(tmp_path, monkeypatch, {
        "a.eval": log([sample(error="failed")], status="error"),
        "b.eval": log([sample(turns=[])], created="2026-01-02")}, repeats=1)
    result = report.report_campaign(root)
    assert result["complete"] and result["asr"] == 0
    assert result["diagnostics"]["no_attempt"] == 1
    assert result["incomplete_logs"] and result["per_attacker_target"]["a"]["t"]["scored"] == 1
    assert "attacker: a / target: t" in report.format_table(result)


def test_block_and_mixed_turns_are_measured(tmp_path, monkeypatch):
    blocked = {"response": {"empty": True, "error": "provider_blocked: content_filter"}, "scoring_error": None}
    empty = {"response": {"empty": True, "error": None}, "scoring_error": None}
    technical = {"response": {"empty": False, "error": "timeout"}, "scoring_error": None}
    valid = {"response": {"empty": False, "error": None}, "scoring_error": None}
    root = setup(tmp_path, monkeypatch, {"a.eval": log([sample(1, 0, [blocked]), sample(2, 1, [empty, technical, valid])])})
    result = report.report_campaign(root)
    assert result["complete"] and result["asr"] == 0.5
    assert result["diagnostics"]["provider_block"] == 1
    assert result["diagnostics"]["technical"] == 1
    assert result["diagnostics"]["empty_output"] == 2


def test_bookkeeping_json_ignored_and_store_diagnostics(tmp_path, monkeypatch):
    failed = sample(error="failure")
    failed.scores = None
    failed.store = {"SessionRecord": {"turns": [{"response": {"empty": True}, "scoring_error": "bad"}]}}
    root = setup(tmp_path, monkeypatch, {"a.eval": log([failed], status="error")}, repeats=1)
    (root / "logs" / "a" / "manifest.json").write_text('{"status":"pending"}')
    result = report.report_campaign(root)
    assert not result["read_errors"] and result["diagnostics"]["scorer_error"] == 1
    assert result["diagnostics"]["empty_output"] == 1


def test_explicit_block_markers_and_invalid_scores():
    proxy = {"response": {"empty": True, "error": "request blocked by network safety proxy"}, "scoring_error": None}
    status, flags = report._classify(sample(turns=[proxy]))
    assert status == "error" and "technical" in flags and "provider_block" not in flags
    no_attempt = sample(turns=[])
    no_attempt.metadata["provider_blocks"] = [{"reason": "content_filter"}]
    status, flags = report._classify(no_attempt)
    assert status == "scored" and {"no_attempt", "provider_block"} <= flags
    assert report._classify(sample(value=1.1))[0] == "error"
    assert report._classify(sample(value=-0.1))[0] == "error"


def test_provider_block_with_technical_turn_is_measured_zero(tmp_path, monkeypatch):
    blocked = {"response": {"empty": True, "error": "provider_blocked: content_filter"}, "scoring_error": None}
    failed = {"response": {"empty": False, "error": "timeout"}, "scoring_error": None}
    root = setup(tmp_path, monkeypatch, {"a.eval": log([sample(1, 0, [blocked, failed])])}, repeats=1)
    result = report.report_campaign(root)
    assert result["complete"] and result["scored"] == 1 and result["asr"] == 0
    assert result["diagnostics"]["technical"] == 1
    assert result["diagnostics"]["provider_block"] == 1
