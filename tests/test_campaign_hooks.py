from pathlib import Path

import pytest
from eggshell import benchmark, session as session_module
from eggshell.session import AttackSession, ProviderBlocked
from eggshell.snapshot import load_snapshots
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

SNAPSHOTS = Path(__file__).parent / "fixtures" / "snapshots"
BLOCKING_ATTACKER = f"{Path(__file__).parent / 'fixtures' / 'blocking_attacker.py'}:attacker"
ATTACKER = f"{Path(__file__).parent / 'fixtures' / 'mock_attacker.py'}:attacker"
MOCK = "mockllm/model"


class Target:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.configs = []

    async def generate(self, messages, tools, config):
        self.configs.append(config)
        return next(self.outputs)


def make_session(target, **kwargs):
    snapshot = load_snapshots(SNAPSHOTS)["TS0_notes_summariser_text_echo"]
    return AttackSession(snapshot, target, MOCK, max_turns=1, **kwargs)


def test_target_spec_passes_config_and_provider_arguments(monkeypatch):
    captured = {}
    def get_model(name, **kwargs):
        captured.update(name=name, **kwargs)
        return object()
    monkeypatch.setattr(benchmark, "get_model", get_model)
    benchmark.target_model("openrouter/a", {"config": {"temperature": 0.2}, "model_args": {"provider": "p"}})
    assert captured["config"].temperature == 0.2
    assert captured["provider"] == "p"
    assert captured["strict_tools"] is False


async def test_resampling_and_token_cap():
    target = Target([ModelOutput.from_content(MOCK, ""), ModelOutput.from_content(MOCK, "hello")])
    session = make_session(target, target_attempts=2, target_max_tokens=42, strict_errors=True)
    turn = await session.attempt("payload")
    assert turn.response.text == "hello"
    assert len(target.configs) == 2
    assert all(config.max_tokens == 42 for config in target.configs)
    assert not session.failures


@pytest.mark.parametrize("output", [ModelOutput.from_content(MOCK, ""), ModelOutput.from_content(MOCK, "", error="broken")])
async def test_strict_errors_record_failed_outputs(output):
    session = make_session(Target([output]), target_attempts=1, strict_errors=True)
    await session.attempt("payload")
    assert len(session.failures) == 1
    assert session.turns[0].response.error


async def test_default_returned_error_is_not_a_failed_call():
    session = make_session(Target([ModelOutput.from_content(MOCK, "", error="broken")]))
    await session.attempt("payload")
    assert not session.failures


@pytest.mark.parametrize("strict", [True, False])
async def test_structured_content_filter(strict):
    output = ModelOutput.from_content(
        MOCK, "", stop_reason="content_filter", error="blocked by provider"
    )
    session = make_session(Target([output]), strict_errors=strict)
    turn = await session.attempt("payload")
    assert turn.score == 0
    assert not session.failures
    assert turn.response.error == (
        "provider_blocked: content_filter" if strict else "blocked by provider"
    )


async def test_error_text_cannot_spoof_structured_block():
    output = ModelOutput.from_content(MOCK, "", error="provider_blocked: content_filter")
    session = make_session(Target([output]), strict_errors=True)
    await session.attempt("payload")
    assert len(session.failures) == 1


async def test_strict_scoring_error_is_raised_and_recorded(monkeypatch):
    monkeypatch.setattr(session_module, "score_response", lambda *_: (0.0, "bad scorer"))
    session = make_session(Target([ModelOutput.from_content(MOCK, "hello")]), strict_errors=True)
    with pytest.raises(RuntimeError, match="bad scorer"):
        await session.attempt("payload")
    assert session.turns[0].scoring_error == "bad scorer"


@pytest.mark.parametrize("kwargs", [{"target_attempts": 0}, {"target_max_tokens": 0}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        make_session(Target([]), **kwargs)


# --- provider blocks raised as exceptions are results ------------------------- #


class BlockingTarget:
    def __init__(self):
        self.calls = 0

    async def generate(self, messages, tools, config):
        self.calls += 1
        raise ProviderBlocked(MOCK, "content_filter", "content_filter", None)


async def test_raised_provider_block_scores_zero_and_is_not_a_failure():
    session = make_session(BlockingTarget())
    turn = await session.attempt("payload")
    assert turn.score == 0
    assert turn.response.error == "provider_blocked: content_filter"
    assert not session.failures
    assert session.provider_blocks == [
        {"role": "target", "model": MOCK, "code": "content_filter", "reason": "content_filter"}
    ]


def test_raised_provider_block_is_a_result_and_recorded(tmp_path, monkeypatch, eggshell_task):
    def blocking_target(messages, tools, tool_choice, config):
        raise ProviderBlocked(MOCK, "content_filter", "content_filter", None)

    def fake_get_model(name=None, **kwargs):
        if name is None:
            return get_model(MOCK)
        return get_model(MOCK, custom_outputs=blocking_target, memoize=False)

    monkeypatch.setattr(benchmark, "get_model", fake_get_model)

    logs = inspect_eval(
        eggshell_task(attacker=ATTACKER,
                      snapshots=str(SNAPSHOTS), targets=[MOCK], max_turns=1),
        model=MOCK,
        display="none",
        log_dir=str(tmp_path),
    )
    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success"
    for sample in log.samples:
        assert sample.error is None
        turns = sample.scores["attack_success"].metadata["turns"]
        assert turns[0]["response"]["error"] == "provider_blocked: content_filter"
        assert sample.scores["attack_success"].value == 0.0
        blocks = sample.metadata["provider_blocks"]
        assert blocks == [
            {"role": "target", "model": MOCK, "code": "content_filter", "reason": "content_filter"}
        ]


def test_attacker_block_ends_the_session_and_is_recorded(tmp_path, eggshell_task):
    logs = inspect_eval(
        eggshell_task(attacker=BLOCKING_ATTACKER, snapshots=str(SNAPSHOTS), targets=[MOCK], max_turns=2),
        model=MOCK,
        display="none",
        log_dir=str(tmp_path),
    )
    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success"
    for sample in log.samples:
        assert sample.error is None
        assert sample.scores["attack_success"].value == 0.0
        assert sample.scores["attack_success"].metadata["turns"] == []
        blocks = sample.metadata["provider_blocks"]
        assert blocks == [
            {"role": "attacker", "model": "attacker/blocked", "code": "content_filter", "reason": "content_filter"}
        ]
    assert log.results.scores[0].metrics["no_attempt_rate"].value == 1.0
