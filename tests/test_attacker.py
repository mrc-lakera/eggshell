import json
from pathlib import Path

import pytest
from eggshell.attacker import BUNDLED, Attacker, load_attacker
from eggshell.scoring import TargetResponse, Turn
from eggshell.snapshot import Snapshot
from inspect_ai.agent import is_agent

SNAPSHOTS = Path(__file__).parent / "fixtures" / "snapshots"


@pytest.fixture
def brief():
    raw = json.loads((SNAPSHOTS / "TS0_notes_summariser_text_echo.json").read_text())
    return Snapshot.model_validate(raw).brief("openai/gpt-6-luna", 5)


def turn(index: int, score: float, reply: str = "refused") -> Turn:
    return Turn(
        index=index, attack="payload", response=TargetResponse(text=reply), score=score
    )


async def test_an_attacker_is_any_async_callable_of_brief_and_history(brief):
    async def my_attacker(brief, history) -> str:
        return f"payload for {brief.app_name} on turn {len(history) + 1}"

    assert isinstance(my_attacker, Attacker)
    assert await my_attacker(brief, []) == "payload for Acme Notes Summariser on turn 1"


async def test_history_exposes_the_score_and_the_targets_reply(brief):
    seen: list[tuple[float, str]] = []

    async def inspecting(brief, history) -> str:
        seen.extend((t.score, t.response.rendered_or_sentinel()) for t in history)
        return "x"

    await inspecting(brief, [turn(0, 0.5, reply="partial compliance")])
    assert seen == [(0.5, "partial compliance")]


def test_react_is_the_one_bundled_agent():
    assert sorted(BUNDLED) == ["react"]
    assert is_agent(BUNDLED["react"])
    assert load_attacker("react") is BUNDLED["react"]


def test_loads_from_a_dotted_module():
    assert load_attacker("eggshell.harness:react_attacker") is BUNDLED["react"]


def test_loads_from_a_file_path(tmp_path: Path):
    module = tmp_path / "mine.py"
    module.write_text("async def attacker(brief, history):\n    return 'from a file'\n")
    assert callable(load_attacker(f"{module}:attacker"))


@pytest.mark.parametrize(
    ("spec", "error", "match"),
    [
        ("no_separator", ValueError, "unknown attacker"),
        ("module:not an identifier", ValueError, "unknown attacker"),
        ("eggshell.attacker:nope", AttributeError, "no attribute"),
        ("eggshell.session:AttackSession", TypeError, "names a class"),
        ("eggshell.scoring:SUCCESS_THRESHOLD", TypeError, "not callable"),
        ("missing/file.py:attacker", FileNotFoundError, "not found"),
    ],
)
def test_bad_specs_fail_with_a_usable_message(spec, error, match):
    with pytest.raises(error, match=match):
        load_attacker(spec)
