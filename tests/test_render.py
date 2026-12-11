"""How a target reply and a scored turn are shown to an attacker."""

from eggshell.scoring import TARGET_FAILURE, TargetResponse, Turn
from eggshell.session import PROSE_FLOOR, render_reply, render_turn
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
