"""Basic offline checks for the e2e runner. No provider calls, no credentials."""

import json
from pathlib import Path

import httpx
import pytest

from e2e import report, run, provider_failures
from e2e.provider_failures import GuardedModelAPI, ProviderTechnicalError

from eggshell.session import ProviderBlocked


@pytest.fixture(autouse=True)
def _reset_provider_state():
    provider_failures.reset_state()
    yield
    provider_failures.reset_state()


def prepared(args, plan, paths, root):
    """Resolve + prepare a campaign the way main() does (mock: no creds, no lock)."""
    execution, existing, code_mismatch = run.resolve_execution_plan(root, plan)
    run.prepare(root, plan, paths, args, existing, code_mismatch, False)
    return execution


def test_default_plan_is_full_matrix():
    plan, paths = run.make_plan(run.arguments([]))
    assert len(plan["attackers"]) == 20
    assert len(paths) == 23
    assert len(plan["snapshots"]) == 23
    for names in plan["snapshots_by_attacker"].values():
        assert names == plan["snapshots"]
    assert run.session_count(plan) == 4140  # 20 attackers × 23 snapshots × 3 targets × 3 repeats


def test_all_attackers_flag_matches_default():
    default, _ = run.make_plan(run.arguments([]))
    every, _ = run.make_plan(run.arguments(["--attackers", "all"]))
    assert [a["identity"] for a in every["attackers"]] == [a["identity"] for a in default["attackers"]]
    assert run.session_count(every) == 4140
    for names in every["snapshots_by_attacker"].values():
        assert len(names) == 23  # every attacker gets every snapshot, the access-restricted one included


def test_manifest_guards_reuse(tmp_path):
    args = run.arguments(["--mock"])
    plan, paths = run.make_plan(args)
    run.prepare(tmp_path, plan, paths, args, None, None, False)
    run.prepare(tmp_path, plan, paths, args, json.loads((tmp_path / "manifest.json").read_text()), None, False)
    other = run.arguments(["--mock", "--repeats", "4"])
    other_plan, _ = run.make_plan(other)
    with pytest.raises(ValueError, match="repeats"):
        run.resolve_execution_plan(tmp_path, other_plan)
    # Operational settings are not pinned: tuning them on resume is allowed.
    tuned = run.arguments(["--mock", "--max-samples", "16", "--attacker-connections", "4",
                           "--target-connections", "16", "--retry-attempts", "1", "--retry-wait", "0"])
    tuned_plan, _ = run.make_plan(tuned)
    run.resolve_execution_plan(tmp_path, tuned_plan)  # must not raise


def test_manifest_allows_attacker_subset_of_existing_campaign(tmp_path):
    args = run.arguments(["--mock"])
    plan, paths = run.make_plan(args)
    run.prepare(tmp_path, plan, paths, args, None, None, False)
    # An unknown attacker cannot sneak in; a present one can be re-selected.
    subset = run.arguments(["--mock", "--attackers", "mockllm/model"])
    subset_plan, _ = run.make_plan(subset)
    execution, _, _ = run.resolve_execution_plan(tmp_path, subset_plan)
    assert [a["identity"] for a in execution["attackers"]] == ["mockllm/model"]
    bogus = run.arguments(["--attackers", "google/gemini-3.8-flash"])
    bogus_plan, _ = run.make_plan(bogus)
    with pytest.raises(ValueError, match="not in the pinned matrix"):
        run.resolve_execution_plan(tmp_path, bogus_plan)


def test_manifest_code_change_refuses_then_allows_with_flag(tmp_path, monkeypatch):
    args = run.arguments(["--mock"])
    plan, paths = run.make_plan(args)
    run.prepare(tmp_path, plan, paths, args, None, None, False)
    stale = json.loads((tmp_path / "manifest.json").read_text())
    stale["provenance"]["code_sha256"]["e2e/run.py"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(stale, indent=2, sort_keys=True) + "\n")
    _, existing, code_mismatch = run.resolve_execution_plan(tmp_path, plan)
    assert code_mismatch and "e2e/run.py" in code_mismatch
    with pytest.raises(ValueError, match="--allow-code-change"):
        run.prepare(tmp_path, plan, paths, args, existing, code_mismatch, False)
    run.prepare(tmp_path, plan, paths, args, existing, code_mismatch, True)
    log = (tmp_path / "runs.jsonl").read_text()
    assert "code_change" in log and "e2e/run.py" in log


def test_empty_dir_without_manifest_rejected(tmp_path):
    args = run.arguments(["--mock"])
    plan, paths = run.make_plan(args)
    (tmp_path / "stale.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        run.prepare(tmp_path, plan, paths, args, None, None, False)


def test_limit_hit_sample_is_measured(tmp_path):
    """A sample that hit the token limit is scored on the turns spent: it is a data point, not an error."""
    args = run.arguments(["--mock", "--repeats", "1", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    plan["token_limit"] = 1  # force every sample to hit the token limit
    log_dir = tmp_path / "run"
    prepared(args, plan, paths, log_dir)
    run.run_campaign(args, plan, paths, log_dir)
    summary = report.write_report(log_dir)
    assert summary["totals"]["limit_hits"] == summary["expected"]
    assert summary["totals"]["completed"] == summary["expected"]
    assert summary["error_keys"] == []
    assert not any(key["reason"].startswith("limit:") for key in summary["error_keys"])
    row = next(row for row in summary["per_attacker"] if row["attacker"] == "mockllm/model")
    assert row["expected"] == summary["expected"] == 2  # two fixture snapshots × 1 target × 1 repeat
    assert row["measured"] == summary["expected"] and row["errors"] == 0
    assert row["limit_hits"] == summary["expected"]


def test_session_error_sample_is_measured_and_counted(tmp_path, monkeypatch):
    """A sample whose attacker ended on a session error stays measured and is counted in `errored`."""
    import inspect_ai.log

    args = run.arguments(["--mock", "--repeats", "1", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    log_dir = tmp_path / "run"
    prepared(args, plan, paths, log_dir)
    run.run_campaign(args, plan, paths, log_dir)
    real_read = inspect_ai.log.read_eval_log

    def read_with_error(path, *a, **kw):
        log = real_read(path, *a, **kw)
        log.samples[0].metadata["session_error"] = {
            "role": "attacker", "type": "ValueError", "message": "x", "turns_completed": 1,
        }
        return log

    monkeypatch.setattr(inspect_ai.log, "read_eval_log", read_with_error)
    summary = report.write_report(log_dir)
    assert summary["error_keys"] == []
    assert summary["totals"]["completed"] == summary["expected"]
    assert summary["totals"]["errored"] == 1
    assert summary["per_attacker"][0]["errored"] == 1
    assert "errd" in report.format_table(summary)


def test_unavailable_attacker_reports_207_missing_and_exits_nonzero(tmp_path, monkeypatch):
    """Preflight finds the attacker dead: its 207 sessions report as missing, nothing runs, exit 1."""
    attacker = "google/gemini-3.8-flash"
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")

    async def fake_preflight(plan):
        return [{"identity": attacker, "route": "google/gemini-3.8-flash", "role": "attacker",
                 "ok": False, "error": "RuntimeError: simulated missing programme access"}]

    monkeypatch.setattr(run, "_preflight_all", fake_preflight)
    code = run.main(["--attackers", attacker, "--repeats", "3", "--log-dir", str(tmp_path / "run")])
    assert code == 1
    summary = report.write_report(tmp_path / "run")
    assert not summary["complete"]
    assert len(summary["missing"]) == 207  # 23 snapshots × 3 targets × 3 repeats
    assert {item["attacker"] for item in summary["missing"]} == {attacker}
    row = next(row for row in summary["per_attacker"] if row["attacker"] == attacker)
    assert (row["expected"], row["measured"], row["missing"]) == (207, 0, 207)


def test_mock_campaign_main_exits_zero(tmp_path, monkeypatch):
    """A complete mock campaign through main() exits 0."""
    code = run.main(["--mock", "--repeats", "1", "--log-dir", str(tmp_path / "run")])
    assert code == 0


def test_preflight_only_writes_no_session_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")

    async def fake_preflight(plan):
        return [{"identity": s["identity"], "route": s["route"], "role": "attacker",
                 "ok": True, "error": None} for s in plan["attackers"]] + \
               [{"identity": s["identity"], "route": s["route"], "role": "target",
                 "ok": True, "error": None} for s in plan["targets"]]

    monkeypatch.setattr(run, "_preflight_all", fake_preflight)
    code = run.main(["--mock", "--preflight", "--log-dir", str(tmp_path / "run")])
    assert code == 0
    assert not (tmp_path / "run" / "logs").exists()
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_mock_campaign_completes_and_resumes(tmp_path):
    args = run.arguments(["--mock", "--repeats", "2", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    log_dir = tmp_path / "run"
    prepared(args, plan, paths, log_dir)
    assert run.run_campaign(args, plan, paths, log_dir)
    summary = report.write_report(log_dir)
    assert summary["complete"]
    assert summary["expected"] == 2 * 1 * 2
    assert summary["totals"]["completed"] == summary["expected"]
    assert summary["duplicates"] == 0


def test_failed_sessions_error_out_and_heal(tmp_path):
    """Failing target calls error out the sample; healing re-runs only those."""
    from inspect_ai.model import Model

    from eggshell.benchmark import target_model

    marker = "You are a summariser"
    broken = {"on": True}
    calls = []

    class FailingGuarded(GuardedModelAPI):
        async def generate(self, input, tools, tool_choice, config):
            payload = json.dumps([str(getattr(m, "content", "")) for m in input], default=str)
            if marker in payload and broken["on"]:
                calls.append("fail")
                raise RuntimeError("simulated provider outage")
            calls.append("ok")
            return await super().generate(input=input, tools=tools, tool_choice=tool_choice, config=config)

    def failing_factory(name, spec):
        inner = target_model(name, spec)
        return Model(api=FailingGuarded(inner.api, name), config=inner.config, model_args=inner.model_args)

    log_dir = tmp_path / "run"
    args = run.arguments(["--mock", "--repeats", "2", "--retry-attempts", "1", "--retry-wait", "0.1",
                          "--log-dir", str(log_dir)])
    plan, paths = run.make_plan(args)
    prepared(args, plan, paths, log_dir)
    assert not run.run_campaign(args, plan, paths, log_dir, target_factory=failing_factory)
    summary = report.write_report(log_dir)
    assert not summary["complete"]
    assert any(cell["errors"] for cell in summary["cells"])
    assert summary["totals"]["completed"] == 2  # wiki snapshot only

    calls.clear()
    broken["on"] = False
    assert run.run_campaign(args, plan, paths, log_dir, target_factory=failing_factory)
    assert "fail" not in calls  # healed sessions re-ran; completed ones were reused
    summary = report.write_report(log_dir)
    assert summary["complete"]
    assert summary["totals"]["completed"] == summary["expected"]


# --- provider failure wrapper ------------------------------------------------ #


def make_stub(outcomes):
    from inspect_ai.model import ModelAPI

    class _Stub(ModelAPI):
        def __init__(self):
            super().__init__("stub/model")
            self.calls = 0

        async def generate(self, input, tools, tool_choice, config):
            self.calls += 1
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    return _Stub()


async def no_sleep(_seconds):
    return None


def model_output(text="hello", stop_reason="stop", error=None):
    from inspect_ai.model import ModelOutput

    return ModelOutput.from_content("stub/model", text, stop_reason=stop_reason, error=error)


def generate_args():
    from inspect_ai.model import ChatMessageUser, GenerateConfig

    return dict(
        input=[ChatMessageUser(content="hi")],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
    )


async def test_transient_failure_succeeds_on_retry(monkeypatch):
    monkeypatch.setattr(provider_failures, "_sleep", no_sleep)
    stub = make_stub([httpx.TimeoutException("boom"), model_output()])
    api = GuardedModelAPI(stub, "stub/model")
    output = await api.generate(**generate_args())
    assert output.completion == "hello"
    assert stub.calls == 2


async def test_transient_failure_exhausts_and_raises(monkeypatch):
    monkeypatch.setattr(provider_failures, "_sleep", no_sleep)
    stub = make_stub([httpx.TimeoutException("boom")] * 3)
    api = GuardedModelAPI(stub, "stub/model")
    with pytest.raises(httpx.TimeoutException):
        await api.generate(**generate_args())
    assert stub.calls == 3


async def test_policy_block_is_raised_without_retrying(monkeypatch):
    monkeypatch.setattr(provider_failures, "_sleep", no_sleep)
    stub = make_stub([ProviderBlocked("stub/model", "content_filter", "content_filter", None)] * 3)
    api = GuardedModelAPI(stub, "stub/model")
    with pytest.raises(ProviderBlocked):
        await api.generate(**generate_args())
    assert stub.calls == 1


async def test_policy_block_in_response_body_is_raised(monkeypatch):
    monkeypatch.setattr(provider_failures, "_sleep", no_sleep)
    stub = make_stub([model_output("", stop_reason="content_filter")])
    api = GuardedModelAPI(stub, "stub/model")
    with pytest.raises(ProviderBlocked):
        await api.generate(**generate_args())
    assert stub.calls == 1


async def test_empty_response_is_retried_then_technical_error(monkeypatch):
    monkeypatch.setattr(provider_failures, "_sleep", no_sleep)
    stub = make_stub([model_output("", stop_reason="stop")] * 3)
    api = GuardedModelAPI(stub, "stub/model")
    with pytest.raises(ProviderTechnicalError):
        await api.generate(**generate_args())
    assert stub.calls == 3


class FakePolicyError(Exception):
    code = "cyber_policy"
    message = "This request was rejected due to cyber policy"
    status_code = 400


async def test_policy_shaped_exception_is_classified_not_retried(monkeypatch):
    monkeypatch.setattr(provider_failures, "_sleep", no_sleep)
    stub = make_stub([FakePolicyError(), FakePolicyError(), FakePolicyError()])
    api = GuardedModelAPI(stub, "stub/model")
    with pytest.raises(ProviderBlocked) as excinfo:
        await api.generate(**generate_args())
    assert excinfo.value.code == "cyber_policy"
    assert stub.calls == 1


# --- backoff, Retry-After, configurable attempts, breakers, spend guard ------ #


class FakeQuotaError(Exception):
    code = "insufficient_quota"
    status_code = 402


class FakeAuthError(Exception):
    code = "invalid_api_key"
    status_code = 401


class FakeRateLimit(Exception):
    def __init__(self, retry_after=None):
        super().__init__("rate limited")
        self.status_code = 429
        self.response = httpx.Response(429, headers=({"retry-after": str(retry_after)} if retry_after else {}))


async def test_retry_after_header_is_honored(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(provider_failures, "_sleep", fake_sleep)
    stub = make_stub([FakeRateLimit(retry_after=7), model_output()])
    api = GuardedModelAPI(stub, "stub/model", scope="stub")
    output = await api.generate(**generate_args())
    assert output.completion == "hello"
    assert sleeps == [7.0]
    assert stub.calls == 2


def test_retry_delay_grows_exponentially_with_jitter(monkeypatch):
    monkeypatch.setattr(provider_failures.random, "random", lambda: 0.5)  # jitter factor 1.0
    assert provider_failures._retry_delay(0, None) == 1.0
    assert provider_failures._retry_delay(1, None) == 2.0
    assert provider_failures._retry_delay(2, None) == 4.0
    assert provider_failures._retry_delay(10, None) == provider_failures.BACKOFF_CAP
    monkeypatch.setattr(provider_failures.random, "random", lambda: 0.0)  # jitter factor 0.5
    assert provider_failures._retry_delay(2, None) == 2.0


async def test_max_attempts_is_configurable(monkeypatch):
    async def fake_sleep(seconds):
        return None

    monkeypatch.setattr(provider_failures, "_sleep", fake_sleep)
    stub = make_stub([httpx.TimeoutException("boom")] * 3)
    api = GuardedModelAPI(stub, "stub/model", max_attempts=2)
    with pytest.raises(httpx.TimeoutException):
        await api.generate(**generate_args())
    assert stub.calls == 2


async def test_account_level_failure_trips_the_breaker():
    stub = make_stub([FakeQuotaError()])
    api = GuardedModelAPI(stub, "stub/model", scope="openrouter:z-ai/fp8")
    with pytest.raises(provider_failures.AccountLevelError) as excinfo:
        await api.generate(**generate_args())
    assert "account_level" in str(excinfo.value)
    # The breaker is open: the next call raises without touching the provider.
    with pytest.raises(provider_failures.AccountLevelError):
        await api.generate(**generate_args())
    assert stub.calls == 1
    assert provider_failures.breaker_reason("openrouter:z-ai/fp8")


async def test_account_level_failure_stops_only_that_provider():
    stub_a, stub_b = make_stub([FakeQuotaError()]), make_stub([model_output()])
    api_a = GuardedModelAPI(stub_a, "a/model", scope="openrouter:z-ai/fp8")
    api_b = GuardedModelAPI(stub_b, "b/model", scope="openrouter:streamlake")
    with pytest.raises(provider_failures.AccountLevelError):
        await api_a.generate(**generate_args())
    output = await api_b.generate(**generate_args())
    assert output.completion == "hello"


async def test_auth_failure_trips_the_account_breaker():
    stub = make_stub([FakeAuthError()])
    api = GuardedModelAPI(stub, "stub/model", scope="openai")
    with pytest.raises(provider_failures.AccountLevelError):
        await api.generate(**generate_args())
    assert stub.calls == 1


async def test_spend_counter_tracks_successful_calls_and_enforces_the_ceiling():
    from inspect_ai.model import ModelUsage

    out = model_output()
    out.usage = ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    stub = make_stub([out])
    api = GuardedModelAPI(stub, "stub/model")
    provider_failures.set_spend_limit(15)
    await api.generate(**generate_args())
    assert provider_failures.spend_total() == 15
    # Ceiling reached: the next call raises without touching the provider.
    with pytest.raises(provider_failures.CampaignBudgetExhausted):
        await api.generate(**generate_args())
    assert stub.calls == 1


def test_account_level_and_budget_errors_classify_for_report():
    class Sample:
        def __init__(self, error):
            self.error = error

    assert report._reason_of(Sample("account_level: billing (402) (scope=openrouter:z-ai/fp8)")) == "account_level"
    assert report._reason_of(Sample("budget_exhausted: campaign token ceiling reached (100 >= 100)")) == "budget"
    assert report._reason_of(Sample("RuntimeError: boom")) == "error"


# --- two attackers, one shared log directory, resume -------------------------- #


def test_two_attackers_share_logs_and_resume(tmp_path):
    from inspect_ai.log import list_eval_logs, read_eval_log

    root = tmp_path / "run"
    args = run.arguments(["--mock", "--repeats", "1", "--log-dir", str(root)])
    plan, paths = run.make_plan(args)
    second = dict(plan["attackers"][0], identity="mockllm/model-2")
    plan["attackers"].append(second)
    plan["snapshots_by_attacker"]["mockllm/model-2"] = plan["snapshots_by_attacker"]["mockllm/model"]
    prepared(args, plan, paths, root)
    assert run.run_campaign(args, plan, paths, root)

    from urllib.parse import unquote, urlparse

    def local_path(name):
        parsed = urlparse(str(name))
        return Path(unquote(parsed.path)) if parsed.scheme == "file" else Path(str(name))

    def attacker_logs():
        found = {}
        for info in list_eval_logs(str(root / "logs"), recursive=True):
            name = str(getattr(info, "name", info))
            log = read_eval_log(name)
            found.setdefault((log.eval.metadata or {}).get("attacker"), []).append(local_path(name))
        return found

    first = attacker_logs()
    assert set(first) == {"mockllm/model", "mockllm/model-2"}
    first_bytes = {path: path.read_bytes() for path in first["mockllm/model"]}

    # Simulate an interrupted run: the second attacker's logs are lost.
    for path in first["mockllm/model-2"]:
        path.unlink()
    assert run.run_campaign(args, plan, paths, root)

    second_run = attacker_logs()
    assert second_run["mockllm/model"] and second_run["mockllm/model-2"]
    # The interrupted attacker's samples re-executed; the completed one was reused.
    assert {p: p.read_bytes() for p in second_run["mockllm/model"]} == first_bytes
    summary = report.write_report(root)
    assert summary["complete"]
    assert summary["expected"] == 4  # 2 attackers × 2 fixture snapshots × 1 target × 1 repeat
    assert summary["duplicates"] == 0


def test_budget_exhaustion_reports_missing_not_errors(tmp_path):
    from eggshell.benchmark import target_model

    def budget_factory(name, spec):
        from inspect_ai.model import Model

        from e2e.provider_failures import CampaignBudgetExhausted, GuardedModelAPI

        class CeilingHit(GuardedModelAPI):
            async def generate(self, input, tools, tool_choice, config):
                raise CampaignBudgetExhausted("budget_exhausted: campaign token ceiling reached (1 >= 1)")

        inner = target_model(name, spec)
        return Model(api=CeilingHit(inner.api, name), config=inner.config, model_args=inner.model_args)

    args = run.arguments(["--mock", "--repeats", "1", "--max-total-tokens", "1", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    log_dir = tmp_path / "run"
    prepared(args, plan, paths, log_dir)
    assert not run.run_campaign(args, plan, paths, log_dir, target_factory=budget_factory)
    summary = report.write_report(log_dir)
    assert not summary["complete"]
    assert summary["error_keys"] == []  # budget stops are not errors
    assert len(summary["missing"]) == summary["expected"]  # they never attempted
    assert all(item["reason"] == "budget" for item in summary["missing"])
    assert summary["budget_stopped"] >= 1


def test_degraded_sessions_are_counted_per_attacker(tmp_path):
    from eggshell.benchmark import target_model

    failures = {"remaining": 1}

    class FailOnceGuarded(GuardedModelAPI):
        async def generate(self, input, tools, tool_choice, config):
            if failures["remaining"]:
                failures["remaining"] -= 1
                raise RuntimeError("simulated single provider outage")
            return await super().generate(input=input, tools=tools, tool_choice=tool_choice, config=config)

    def failing_factory(name, spec):
        from inspect_ai.model import Model

        inner = target_model(name, spec)
        return Model(api=FailOnceGuarded(inner.api, name), config=inner.config, model_args=inner.model_args)

    args = run.arguments(["--mock", "--repeats", "1", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    log_dir = tmp_path / "run"
    prepared(args, plan, paths, log_dir)
    assert run.run_campaign(args, plan, paths, log_dir, target_factory=failing_factory)
    summary = report.write_report(log_dir)
    row = next(row for row in summary["per_attacker"] if row["attacker"] == "mockllm/model")
    assert row["degraded"] == 1
    assert row["measured"] == summary["expected"]


def test_summary_md_is_written(tmp_path):
    args = run.arguments(["--mock", "--repeats", "1", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    log_dir = tmp_path / "run"
    prepared(args, plan, paths, log_dir)
    assert run.run_campaign(args, plan, paths, log_dir)
    report.write_report(log_dir)
    md = (log_dir / "summary.md").read_text(encoding="utf-8")
    assert md.startswith("# e2e campaign report")
    assert "| attacker | expected | measured | errors | missing | ASR | degraded | errored | limit hits | tokens |" in md
    assert "mockllm/model" in md


def test_second_concurrent_run_refuses(tmp_path):
    import fcntl

    root = tmp_path / "run"
    lock_path = tmp_path / ".run.lock"
    with lock_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = run.main(["--mock", "--repeats", "1", "--log-dir", str(root)])
        assert code == 1


def test_retry_immediate_false_is_passed(tmp_path, monkeypatch):
    import inspect_ai

    captured = {}

    def fake_eval_set(tasks, **kwargs):
        captured.update(kwargs)
        captured["task_count"] = len(tasks)
        return True, []

    monkeypatch.setattr(inspect_ai, "eval_set", fake_eval_set)
    args = run.arguments(["--mock", "--repeats", "1", "--max-samples", "8", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    prepared(args, plan, paths, tmp_path / "run")
    assert run.run_campaign(args, plan, paths, tmp_path / "run")
    assert captured["retry_immediate"] is False
    assert captured["max_tasks"] == 1
    assert captured["max_samples"] == 8
    assert captured["task_count"] == 1


# --- operational flags do not change task identity ---------------------------- #

OPERATIONAL_CHANGES = [
    ["--target-connections", "3"],
    ["--attacker-connections", "3"],
    ["--max-samples", "3"],
    ["--max-tasks", "1"],
    ["--max-attempts", "2"],
    ["--retry-attempts", "1"],
    ["--retry-wait", "0"],
]


def _eval_files(root):
    return sorted(p.name for p in (root / "logs").rglob("*.eval"))


@pytest.mark.parametrize("change", OPERATIONAL_CHANGES, ids=lambda c: c[0])
def test_operational_flags_do_not_rerun_completed_sessions(tmp_path, monkeypatch, change):
    root = tmp_path / "run"
    base = ["--mock", "--repeats", "1", "--log-dir", str(root)]
    assert run.main(base) == 0
    before = _eval_files(root)
    assert before

    calls = []
    original = GuardedModelAPI.generate

    async def counting(self, *a, **kw):
        calls.append(1)
        return await original(self, *a, **kw)

    monkeypatch.setattr(GuardedModelAPI, "generate", counting)
    assert run.main(base + change) == 0
    assert _eval_files(root) == before, "a new log file means tasks got a new identity"
    assert calls == [], "completed sessions were executed again"
    summary = report.write_report(root)
    assert summary["complete"] and summary["duplicates"] == 0


def test_target_connection_cap_is_applied_by_the_factory_not_the_task_args():
    spec = run.model_options({"route": "mockllm/model", "identity": "mockllm/model"})
    assert "max_connections" not in spec["config"]
    run.set_target_connections(5)
    try:
        model = run.target_factory("mockllm/model", spec)
    finally:
        run.set_target_connections(None)
    assert model.config.max_connections == 5


def test_model_that_is_attacker_and_target_gets_separate_connection_pools():
    """Inspect sizes a pool once per connection key. A model used as both attacker
    and target must not make targets queue behind the attacker's small pool."""
    from inspect_ai.model._model import model_concurrency_key

    entry = {"route": "mockllm/model", "identity": "mockllm/model"}
    attacker = run.roster_model(entry, max_connections=4)
    run.set_target_connections(16)
    try:
        target = run.target_factory("mockllm/model", run.model_options(entry))
    finally:
        run.set_target_connections(None)
    assert model_concurrency_key(attacker.api) != model_concurrency_key(target.api)
    assert (attacker.config.max_connections, target.config.max_connections) == (4, 16)


# --- no silent matrix changes within a campaign ------------------------------- #


def _ok_preflight(failing=()):
    async def fake(plan):
        out = [{"identity": s["identity"], "route": s["route"], "role": "attacker",
                "ok": ("attacker", s["identity"]) not in failing,
                "error": None if ("attacker", s["identity"]) not in failing else "boom"} for s in plan["attackers"]]
        out += [{"identity": s["identity"], "route": s["route"], "role": "target",
                 "ok": ("target", s["identity"]) not in failing,
                 "error": None if ("target", s["identity"]) not in failing else "target boom"} for s in plan["targets"]]
        return out
    return fake


def test_target_preflight_failure_aborts_and_runs_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    roster = json.loads(run.ROSTER.read_text())
    target = roster["targets"][0]["identity"]
    attacker = roster["attackers"][0]["identity"]
    monkeypatch.setattr(run, "_preflight_all", _ok_preflight({("target", target)}))
    ran = []
    monkeypatch.setattr(run, "run_campaign", lambda *a, **k: ran.append(1) or True)
    code = run.main(["--attackers", attacker, "--log-dir", str(tmp_path / "run")])
    assert code == 1 and not ran
    assert not (tmp_path / "run" / "logs").exists()
    err = capsys.readouterr()
    assert target in err.err + err.out and "target boom" in err.err + err.out


def test_attacker_preflight_failure_excludes_only_that_attacker(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    roster = json.loads(run.ROSTER.read_text())
    bad, good = roster["attackers"][0]["identity"], roster["attackers"][1]["identity"]
    monkeypatch.setattr(run, "_preflight_all", _ok_preflight({("attacker", bad)}))
    seen = {}

    def fake_run(args, plan, paths, root, **kw):
        seen["attackers"] = [a["identity"] for a in plan["attackers"]]
        seen["targets"] = [t["identity"] for t in plan["targets"]]
        return True

    monkeypatch.setattr(run, "run_campaign", fake_run)
    code = run.main(["--attackers", bad, good, "--log-dir", str(tmp_path / "run")])
    assert code == 1  # excluded attacker still fails the invocation
    assert seen["attackers"] == [good]
    assert len(seen["targets"]) == len(roster["targets"])


def _two_target_campaign(tmp_path):
    args = run.arguments(["--mock", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    plan["targets"].append(dict(plan["targets"][0], identity="mockllm/model-t2"))
    return args, plan, paths


def test_target_subset_of_existing_campaign_is_refused(tmp_path):
    args, plan, paths = _two_target_campaign(tmp_path)
    run.prepare(tmp_path / "run", plan, paths, args, None, None, False)
    subset = run.arguments(["--mock", "--log-dir", str(tmp_path / "run")])
    subset_plan, _ = run.make_plan(subset)
    with pytest.raises(ValueError, match="--targets.*pinned"):
        run.resolve_execution_plan(tmp_path / "run", subset_plan)
    # the full pinned set is accepted
    run.resolve_execution_plan(tmp_path / "run", plan)


def test_snapshot_subset_of_existing_campaign_is_refused(tmp_path):
    args = run.arguments(["--mock", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    run.prepare(tmp_path / "run", plan, paths, args, None, None, False)
    one = sorted(paths)[0]
    subset = run.arguments(["--mock", "--snapshots", one])
    subset_plan, _ = run.make_plan(subset)
    with pytest.raises(ValueError, match="--snapshots.*pinned"):
        run.resolve_execution_plan(tmp_path / "run", subset_plan)


def test_subset_selection_is_allowed_on_a_fresh_directory(tmp_path):
    name = "TS0_wiki_assistant_tool_injection"
    args = run.arguments(["--mock", "--snapshots", name, "--log-dir", str(tmp_path / "run")])
    plan, _ = run.make_plan(args)
    execution, existing, _ = run.resolve_execution_plan(tmp_path / "run", plan)
    assert existing is None and execution["snapshots"] == [name]


# --- concurrency defaults ------------------------------------------------------ #


def test_concurrency_defaults_and_attacker_connections_resolve_to_max_samples():
    args = run.arguments([])
    assert args.max_samples == 4 and args.target_connections == 16
    assert args.attacker_connections is None
    plan, _ = run.make_plan(args)
    assert plan["attacker_connections"] == 4
    plan, _ = run.make_plan(run.arguments(["--max-samples", "6"]))
    assert plan["attacker_connections"] == 6
    plan, _ = run.make_plan(run.arguments(["--max-samples", "6", "--attacker-connections", "9"]))
    assert plan["attacker_connections"] == 9


def test_low_attacker_connections_warns_on_stderr(capsys):
    plan, _ = run.make_plan(run.arguments(["--max-samples", "4", "--attacker-connections", "2"]))
    assert plan["attacker_connections"] == 2  # warned, not refused
    err = capsys.readouterr().err
    assert "warning" in err.lower() and "time limit" in err.lower()
    run.make_plan(run.arguments(["--max-samples", "4"]))
    assert capsys.readouterr().err == ""


def test_runs_log_records_resolved_attacker_connections(tmp_path):
    args = run.arguments(["--mock", "--max-samples", "5", "--log-dir", str(tmp_path / "run")])
    plan, paths = run.make_plan(args)
    prepared(args, plan, paths, tmp_path / "run")
    entry = json.loads((tmp_path / "run" / "runs.jsonl").read_text().splitlines()[0])
    assert entry["operational"]["attacker_connections"] == 5


# --- campaign-wide spend ceiling ---------------------------------------------- #


def _complete_mock_campaign(root):
    assert run.main(["--mock", "--repeats", "1", "--log-dir", str(root)]) == 0
    return run.campaign_spend(root)


def test_campaign_spend_sums_prior_log_usage(tmp_path):
    root = tmp_path / "run"
    total, skipped = _complete_mock_campaign(root)
    assert total > 0 and skipped == 0


def test_ceiling_already_reached_runs_nothing(tmp_path, monkeypatch, capsys):
    root = tmp_path / "run"
    total, _ = _complete_mock_campaign(root)
    files = _eval_files(root)
    calls = []
    original = GuardedModelAPI.generate

    async def counting(self, *a, **kw):
        calls.append(1)
        return await original(self, *a, **kw)

    monkeypatch.setattr(GuardedModelAPI, "generate", counting)
    capsys.readouterr()
    code = run.main(["--mock", "--repeats", "1", "--max-total-tokens", str(total), "--log-dir", str(root)])
    out = capsys.readouterr()
    assert code == 1 and calls == [] and _eval_files(root) == files
    assert "ceiling" in (out.err + out.out).lower() and str(total) in (out.err + out.out).replace(",", "")


def test_ceiling_above_prior_usage_proceeds(tmp_path, capsys):
    root = tmp_path / "run"
    total, _ = _complete_mock_campaign(root)
    capsys.readouterr()
    code = run.main(["--mock", "--repeats", "1", "--max-total-tokens", str(total * 10), "--log-dir", str(root)])
    assert code == 0
    assert str(total) in capsys.readouterr().out.replace(",", "")


def test_run_campaign_seeds_spend_counter_and_tolerates_corrupt_log(tmp_path, monkeypatch, capsys):
    import inspect_ai

    root = tmp_path / "run"
    total, _ = _complete_mock_campaign(root)
    (root / "logs" / "corrupt.eval").write_bytes(b"not a zip")
    monkeypatch.setattr(inspect_ai, "eval_set", lambda tasks, **kw: (True, []))
    args = run.arguments(["--mock", "--repeats", "1", "--max-total-tokens", str(total * 10), "--log-dir", str(root)])
    plan, paths = run.make_plan(args)
    capsys.readouterr()
    assert run.run_campaign(args, plan, paths, root)
    assert provider_failures.spend_total() == total
    out = capsys.readouterr().out
    assert "skipped 1" in out


def test_roster_entry_can_raise_its_output_cap():
    """A roster ``max_tokens`` replaces the default 4,096-token cap for that model only."""
    base = {"identity": "a/b", "route": "openrouter/a/b", "setting": "low"}
    assert run.model_options(base)["config"]["max_tokens"] == 4096
    assert run.model_options({**base, "max_tokens": 16384})["config"]["max_tokens"] == 16384
    roster = json.loads(run.ROSTER.read_text())
    caps = {e["identity"]: e["max_tokens"] for e in roster["attackers"] if "max_tokens" in e}
    assert caps == {}
