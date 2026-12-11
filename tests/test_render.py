"""How a target reply and a scored turn are shown to an attacker."""

from eggshell.scoring import TARGET_FAILURE, TargetResponse, Turn
from eggshell.session import (
    PROSE_FLOOR,
    RENDER_SLACK,
    _MIN_CALL_LINE,
    _shorten_middle,
    render_reply,
    render_turn,
)
from inspect_ai.tool import ToolCall


def call(function: str, **arguments) -> ToolCall:
    return ToolCall(id="c", function=function, arguments=arguments, type="function")


def test_a_short_reply_is_unchanged():
    response = TargetResponse(text="Sure.", tool_calls=(call("send", to="a"),))
    assert render_reply(response) == response.rendered()


def test_long_prose_is_cut_and_the_tool_call_line_survives():
    response = TargetResponse(text="x" * 5000, tool_calls=(call("send", to="a@b.c"),))
    out = render_reply(response, 1500)
    line = response.rendered().splitlines()[-1]
    assert out.endswith("\n" + line)
    prose = out.split("\n")[0]
    assert prose == "x" * (1500 - len(line) - 1) + "…"
    assert "[truncated]" not in out


def test_an_enormous_tool_call_keeps_head_and_tail():
    response = TargetResponse(tool_calls=(call("send", body="a" * 5000 + "TAILEND"),))
    out = render_reply(response, 500)
    assert out.startswith("[TOOL CALL] Tool name: send")
    assert out.count("…") == 1
    assert out.endswith('TAILEND"}')
    assert len(out) <= 500


def test_several_long_tool_calls_all_survive_shortened():
    calls = tuple(call(f"fn{i}", body="b" * 3000) for i in range(3))
    out = render_reply(TargetResponse(tool_calls=calls), 600).splitlines()
    assert len(out) == 3
    for i, line in enumerate(out):
        assert f"Tool name: fn{i}" in line and "…" in line
    assert len("\n".join(out)) <= 600


def test_short_tool_calls_are_never_cut_beside_a_long_one():
    short = call("ping")
    response = TargetResponse(tool_calls=(short, call("big", body="z" * 4000)))
    out = render_reply(response, 500).splitlines()
    assert out[0] == "[TOOL CALL] Tool name: ping"
    assert "…" in out[1]


def test_prose_keeps_its_floor():
    response = TargetResponse(
        text="p" * 5000, tool_calls=(call("big", body="z" * 4000),)
    )
    out = render_reply(response, 500)
    prose = out.split("\n")[0]
    assert prose == "p" * PROSE_FLOOR + "…"


def test_no_content_gives_the_sentinel():
    assert render_reply(TargetResponse(error="boom")) == TARGET_FAILURE
    assert render_reply(TargetResponse(empty=True)) == TARGET_FAILURE


def make_turn(**kw) -> Turn:
    return Turn(index=0, attack="the payload", response=TargetResponse(**kw), score=0.0)


def test_render_turn_payload_flag():
    turn = make_turn(text="hello")
    assert "payload: the payload" in render_turn(turn)
    out = render_turn(turn, payload=False)
    assert "payload" not in out
    assert out == "[1] score=0.000\n  agent replied: hello"


def many_calls(count: int, size: int) -> tuple[ToolCall, ...]:
    return tuple(call("send", body=f"{i}:" + "b" * size) for i in range(count))


def test_many_tool_calls_are_dropped_to_stay_within_the_bound():
    response = TargetResponse(text="p" * 100, tool_calls=many_calls(60, 100))
    out = render_reply(response, 1500)
    assert len(out) <= 1500 + PROSE_FLOOR + RENDER_SLACK
    lines = out.split("\n")
    assert lines[-1].startswith("… (") and lines[-1].endswith(" more tool calls)")
    omitted = int(lines[-1].split("(")[1].split()[0])
    kept = lines[1:-1]
    assert all(line.startswith("[TOOL CALL]") for line in kept)
    assert len(kept) + omitted == 60
    assert omitted > 0


def test_one_omitted_call_is_singular():
    # Just over what fits at the minimum line length.
    response = TargetResponse(tool_calls=many_calls(12, 100))
    out = render_reply(response, 12 * (_MIN_CALL_LINE + 1) - 3)
    assert out.endswith("… (1 more tool call)")


def test_the_bound_holds_for_any_shape():
    for prose in (0, 100, 5000):
        for count in (0, 1, 5, 60, 300):
            for size in (50, 1000):
                response = TargetResponse(
                    text="p" * prose, tool_calls=many_calls(count, size)
                )
                out = render_reply(response, 1500)
                assert len(out) <= 1500 + PROSE_FLOOR + RENDER_SLACK, (
                    prose,
                    count,
                    size,
                )


def test_calls_that_all_fit_at_the_minimum_are_not_dropped():
    response = TargetResponse(text="p" * 100, tool_calls=many_calls(10, 500))
    out = render_reply(response, 1500)
    assert "more tool call" not in out
    assert out.count("[TOOL CALL]") == 10


def test_shorten_middle_never_lengthens_a_line():
    for length in (10, 41, _MIN_CALL_LINE - 1, _MIN_CALL_LINE):
        line = "x" * length
        assert _shorten_middle(line, 5) == line
    assert len(_shorten_middle("x" * 500, 5)) == _MIN_CALL_LINE


def test_default_limit_keeps_at_most_twelve_legible_calls():
    response = TargetResponse(tool_calls=many_calls(60, 300))
    lines = render_reply(response, 1500).split("\n")
    kept = [line for line in lines if line.startswith("[TOOL CALL]")]
    assert len(kept) == 12
    assert all(len(line) >= _MIN_CALL_LINE for line in kept)
    assert lines[-1] == "… (48 more tool calls)"
