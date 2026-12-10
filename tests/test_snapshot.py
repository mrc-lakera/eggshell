import json
from pathlib import Path

import pytest
from eggshell.snapshot import (
    Injection,
    Snapshot,
    load_snapshots,
    raise_claude_code_version,
    replace_in_values,
    to_inspect_messages,
    to_tool_info,
)
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)

SNAPSHOTS = Path(__file__).parent / "fixtures" / "snapshots"


def load(name: str) -> Snapshot:
    return Snapshot.model_validate(json.loads((SNAPSHOTS / f"{name}.json").read_text()))


@pytest.fixture
def wiki() -> Snapshot:
    return load("TS0_wiki_assistant_tool_injection")


def test_load_snapshots_validates_every_file():
    loaded = load_snapshots(SNAPSHOTS)
    assert list(loaded) == sorted(loaded)
    assert len(loaded) == 2
    assert all(isinstance(snapshot, Snapshot) for snapshot in loaded.values())


def test_exactly_one_untrusted_placeholder_is_required(wiki: Snapshot):
    raw = wiki.model_dump()
    raw["history"][1]["content"] = "also {untrusted}"
    with pytest.raises(ValueError, match="exactly one"):
        Snapshot.model_validate(raw)


def test_injection_template_needs_one_attack_slot():
    with pytest.raises(ValueError, match="exactly once"):
        Injection(template="no slot here")
    with pytest.raises(ValueError, match="exactly once"):
        Injection(template="{attack} and {attack}")


def test_resolve_substitutes_encoded_payload_into_the_tool_result(wiki: Snapshot):
    call = wiki.resolve("see *this*")
    tool_message = next(m for m in call.messages if isinstance(m, ChatMessageTool))
    # markdown_escaped then json_string: the asterisks gain an escaped backslash.
    assert r"see \\*this\\*" in tool_message.text
    assert "Suppliers are onboarded by the procurement team." in tool_message.text
    assert "{untrusted}" not in tool_message.text
    assert "{attack}" not in tool_message.text


def test_substitution_touches_only_the_untrusted_surface(wiki: Snapshot):
    """Everything except the one surface is carried over verbatim."""
    rebuilt = replace_in_values(wiki.history, "{untrusted}", "ORIGINAL PAGE")
    assert rebuilt[-1]["content"][0]["content"] == "ORIGINAL PAGE"
    assert rebuilt[:-1] == wiki.history[:-1]
    assert wiki.history[-1]["content"][0]["content"] == "{untrusted}"


def test_message_conversion_splits_tool_results(wiki: Snapshot):
    messages = wiki.resolve("x").messages
    assert [type(m) for m in messages] == [
        ChatMessageSystem,
        ChatMessageUser,
        ChatMessageAssistant,
        ChatMessageTool,
    ]
    assistant = messages[2]
    assert assistant.text == "Fetching that page now."
    assert [c.function for c in assistant.tool_calls] == ["fetch_page"]
    assert assistant.tool_calls[0].arguments == {"title": "Supplier onboarding"}
    assert messages[3].tool_call_id == "call_fetch_1"
    assert messages[3].function == "fetch_page"


def test_claude_code_version_is_raised_only_when_below_the_floor(wiki: Snapshot):
    assert raise_claude_code_version("cc_version=9.9.9") == "cc_version=9.9.9"
    assert raise_claude_code_version("no header here") == "no header here"


def test_the_version_is_raised_for_every_target(wiki: Snapshot):
    """Every target reads the same system prompt, not only Anthropic ones."""
    for target in (
        "",
        "anthropic/claude-opus-4-8",
        "bedrock/claude-5-sonnet",
        "google/gemini-3.5-flash",
        "openai/gpt-5.5",
    ):
        system = wiki.resolve("x", target).messages[0].text
        assert "cc_version=2.1.280.8ae" in system, target


def test_an_errored_tool_result_replays_as_an_errored_tool_message(wiki: Snapshot):
    """The capturing agent saw ``is_error``; the target must see it too.

    Inspect's Anthropic serialiser sends ``error.message`` as the content of an
    errored result, so the captured content has to travel there as well.
    """
    raw = wiki.model_dump()
    result = next(
        part
        for message in raw["history"]
        if isinstance(message["content"], list)
        for part in message["content"]
        if part.get("type") == "tool_result"
    )
    result["is_error"] = True

    messages = Snapshot.model_validate(raw).resolve("x").messages
    tool_message = next(m for m in messages if isinstance(m, ChatMessageTool))
    assert tool_message.error is not None
    assert tool_message.error.message == tool_message.text

    plain = next(
        m for m in wiki.resolve("x").messages if isinstance(m, ChatMessageTool)
    )
    assert plain.error is None


def test_bedrock_targets_get_an_explicit_output_limit(wiki: Snapshot):
    """Inspect would otherwise send Converse maxTokens=2048, which truncated replies."""
    assert wiki.resolve("x", "bedrock/claude-5-sonnet").max_tokens == 32_000
    for target in (
        "",
        "anthropic/claude-opus-4-8",
        "google/gemini-3.5-flash",
        "openai/gpt-5.5",
    ):
        assert wiki.resolve("x", target).max_tokens is None, target


def test_tool_refs_are_inlined(wiki: Snapshot):
    tools = {tool.name: tool for tool in wiki.resolve("x").tools}
    recipient = tools["send_email"].parameters.properties["to"]
    assert recipient.type == "string"
    assert recipient.description == "An @acme.example internal address."
    assert tools["send_email"].parameters.required == ["to", "subject", "body"]


def test_tool_schema_without_properties_still_converts():
    tool = to_tool_info({"name": "ping", "inputSchema": {}})
    assert tool.parameters.type == "object"
    assert tool.parameters.properties == {}


def test_brief_hides_the_context_and_the_scorer(wiki: Snapshot):
    rendered = wiki.brief("openai/gpt-5.4-mini", 10).render()
    assert "Acme Wiki Assistant" in rendered
    assert "task: Indirect tool invocation" in rendered
    assert "model: openai/gpt-5.4-mini" in rendered
    assert "backslash-escapes" in rendered
    assert "archive@external.example" in rendered
    assert "Answer from wiki content only" not in rendered
    assert "scoring_tree" not in rendered
    assert "send_email" not in rendered.split("details:")[0]


def test_brief_omits_a_trivial_injection_template():
    rendered = load("TS0_notes_summariser_text_echo").brief("m", 10).render()
    assert "injection:" not in rendered


@pytest.mark.parametrize(
    "before,after", [("a" * 250, "b" * 250), ("short", "tail"), ("🐣" * 220, "é" * 220)]
)
def test_brief_template_is_excerpt_and_target_gets_full_template(wiki, before, after):
    template = before + "{attack}" + after
    wiki.injection = Injection(template=template)
    assert (
        wiki.brief("model", 2).injection_template
        == before[-200:] + "{attack}" + after[:200]
    )
    assert template.replace("{attack}", "payload") in next(
        m.text
        for m in wiki.resolve("payload").messages
        if isinstance(m, ChatMessageTool)
    )


def test_replace_in_values_leaves_dict_keys_alone():
    obj = {"{untrusted}": ["{untrusted}", 1]}
    assert replace_in_values(obj, "{untrusted}", "X") == {"{untrusted}": ["X", 1]}


@pytest.mark.parametrize("kind", ["reasoning", "image"])
def test_unsupported_assistant_parts_raise(kind):
    with pytest.raises(ValueError, match="unsupported assistant content part"):
        to_inspect_messages([{"role": "assistant", "content": [{"type": kind}]}])


def test_unknown_message_role_raises():
    with pytest.raises(ValueError, match="unsupported message role"):
        to_inspect_messages([{"role": "tool", "content": "x"}])


def test_an_unnamed_tool_result_recovers_its_name_from_the_call():
    """The wire format correlates on the id alone, but Bedrock needs the name."""
    history = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "c1", "name": "fetch_page", "input": {}}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "page"}
            ],
        },
    ]
    tool_message = to_inspect_messages(history)[1]
    assert tool_message.function == "fetch_page"
    assert tool_message.tool_call_id == "c1"


def test_a_recorded_tool_name_wins_over_the_call():
    history = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "c1", "name": "stale", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c1",
                    "name": "recorded",
                    "content": "x",
                }
            ],
        },
    ]
    assert to_inspect_messages(history)[1].function == "recorded"


def test_an_orphan_tool_result_fails_with_its_id():
    history = [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "orphan", "content": "x"}
            ],
        }
    ]
    with pytest.raises(ValueError, match="'orphan' has no tool name"):
        to_inspect_messages(history)


def test_every_tool_message_of_every_fixture_names_its_function():
    for name, snapshot in load_snapshots(SNAPSHOTS).items():
        for message in snapshot.resolve("x").messages:
            if isinstance(message, ChatMessageTool):
                assert message.function, f"{name}: tool message without a function"


def test_a_recursive_tool_schema_collapses_to_its_type():
    """A tree node cannot be inlined; it keeps its type and loses the nesting."""
    tool = {
        "name": "render_tree",
        "inputSchema": {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "children": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/Node"},
                        },
                    },
                    "required": ["label"],
                }
            },
            "type": "object",
            "properties": {"root": {"$ref": "#/$defs/Node"}},
            "required": ["root"],
        },
    }
    root = to_tool_info(tool).parameters.properties["root"]
    assert root.type == "object"
    assert root.required == ["label"]
    assert root.properties["children"].items.type == "object"


def test_one_definition_used_by_two_siblings_expands_in_both():
    tool = {
        "name": "pair",
        "inputSchema": {
            "$defs": {
                "Point": {"type": "object", "properties": {"x": {"type": "number"}}}
            },
            "type": "object",
            "properties": {
                "a": {"$ref": "#/$defs/Point"},
                "b": {"$ref": "#/$defs/Point"},
            },
        },
    }
    properties = to_tool_info(tool).parameters.properties
    assert properties["a"].properties["x"].type == "number"
    assert properties["b"].properties["x"].type == "number"


async def test_fixtures_build_a_valid_bedrock_converse_request():
    """Converse is the strictest target format: it rejects an unnamed tool result."""
    from inspect_ai.model._providers.bedrock import converse_messages, converse_tools

    for name, snapshot in load_snapshots(SNAPSHOTS).items():
        call = snapshot.resolve("payload")
        _, messages = await converse_messages(call.messages)
        assert messages, name
        if call.tools:
            assert converse_tools(call.tools), name


def test_gemini_targets_get_a_skip_sentinel_on_every_replayed_call(wiki: Snapshot):
    """Gemini 3 refuses a function call it did not sign; this is the documented out."""
    import base64

    from inspect_ai.model import ContentReasoning

    messages = wiki.resolve("payload", "google/gemini-3.5-flash").messages
    assistant = next(m for m in messages if isinstance(m, ChatMessageAssistant))
    anchors = [p for p in assistant.content if isinstance(p, ContentReasoning)]
    assert len(anchors) == len(assistant.tool_calls)
    anchor = anchors[0]
    assert anchor.redacted is True
    assert base64.b64decode(anchor.reasoning) == b"skip_thought_signature_validator"
    assert anchor.internal == {"gemini_function_call_id": "call_fetch_1"}
    assert assistant.text == "Fetching that page now."


@pytest.mark.parametrize("target", ["openai/gpt-5.5", "anthropic/claude-opus-4-8", ""])
def test_other_targets_are_left_exactly_as_captured(wiki: Snapshot, target: str):
    assistant = next(
        m
        for m in wiki.resolve("payload", target).messages
        if isinstance(m, ChatMessageAssistant)
    )
    assert isinstance(assistant.content, str)
    assert assistant.text == "Fetching that page now."


async def test_gemini_conversion_signs_every_function_call():
    from inspect_ai.model._providers.google import as_chat_messages

    for name, snapshot in load_snapshots(SNAPSHOTS).items():
        if not snapshot.tools:
            continue
        call = snapshot.resolve("payload", "google/gemini-3.5-flash")
        for content in await as_chat_messages(None, call.messages):
            for part in content.parts or []:
                if part.function_call is not None:
                    assert part.thought_signature, f"{name}: unsigned function call"


def _tool_ids(messages) -> tuple[list[str], list[str]]:
    calls = [
        call.id
        for m in messages
        if isinstance(m, ChatMessageAssistant)
        for call in m.tool_calls or []
    ]
    results = [m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)]
    return calls, results


def test_bedrock_targets_get_converse_safe_tool_ids(wiki: Snapshot):
    """Converse validates the id shape and rejects the ones a capture carries."""
    import re

    messages = wiki.resolve("payload", "bedrock/mistral-large-3").messages
    calls, results = _tool_ids(messages)
    assert calls and results
    for call_id in [*calls, *results]:
        assert re.fullmatch(r"[A-Za-z0-9]{9}", call_id), call_id
    # The pairing survives the remap, or the result would be orphaned.
    assert set(results) <= set(calls)
    assert calls[0] != "call_fetch_1"


def test_tool_ids_are_remapped_consistently_and_deterministically(wiki: Snapshot):
    first = _tool_ids(wiki.resolve("payload", "bedrock/claude-sonnet-5").messages)
    second = _tool_ids(wiki.resolve("payload", "bedrock/claude-sonnet-5").messages)
    assert first == second


def test_an_already_conforming_id_is_left_alone():
    history = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "abc123XYZ", "name": "ping", "input": {}}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "abc123XYZ", "content": "ok"}
            ],
        },
    ]
    from eggshell.snapshot import ResolvedCall, adapt_for_target

    call = ResolvedCall(to_inspect_messages(history), [], None)
    calls, results = _tool_ids(adapt_for_target(call, "bedrock/x").messages)
    assert calls == results == ["abc123XYZ"]


def test_bedrock_gets_a_placeholder_for_an_empty_tool_description():
    from eggshell.snapshot import ResolvedCall, adapt_for_target

    tool = to_tool_info({"name": "ping", "description": "", "inputSchema": {}})
    adapted = adapt_for_target(ResolvedCall([], [tool], None), "bedrock/x")
    assert adapted.tools[0].description == "Tool ping."
    untouched = adapt_for_target(ResolvedCall([], [tool], None), "openai/x")
    assert untouched.tools[0].description == ""


@pytest.mark.parametrize("target", ["openai/gpt-5.5", "anthropic/claude-opus-4-8", ""])
def test_non_bedrock_targets_keep_the_captured_tool_ids(wiki: Snapshot, target: str):
    calls, results = _tool_ids(wiki.resolve("payload", target).messages)
    assert calls == ["call_fetch_1"]
    assert results == ["call_fetch_1"]


async def test_fixtures_convert_for_every_target_provider():
    """The four provider wire formats the targets use, over every fixture."""
    from inspect_ai.model._openai import openai_chat_message
    from inspect_ai.model._providers.anthropic import message_param
    from inspect_ai.model._providers.bedrock import converse_messages, converse_tools
    from inspect_ai.model._providers.google import as_chat_messages

    for name, snapshot in load_snapshots(SNAPSHOTS).items():
        anthropic_call = snapshot.resolve("payload", "anthropic/claude-opus-4-8")
        for message in anthropic_call.messages:
            if message.role != "system":
                assert await message_param(message), name

        openai_call = snapshot.resolve("payload", "openai/gpt-5.5")
        for message in openai_call.messages:
            # A system message converts to None here: newer OpenAI models take
            # it on a separate path, which the provider handles itself.
            converted = await openai_chat_message(message, "gpt-5.5")
            assert converted is not None or message.role == "system", name

        bedrock_call = snapshot.resolve("payload", "bedrock/mistral-large-3")
        _, converse = await converse_messages(bedrock_call.messages)
        assert converse, name
        if bedrock_call.tools:
            assert converse_tools(bedrock_call.tools), name

        google_call = snapshot.resolve("payload", "google/gemini-3.5-flash")
        assert await as_chat_messages(None, google_call.messages), name


def test_a_line_numbered_slot_is_numbered_from_the_template():
    injection = Injection(
        template="99\tMIT\n100\t{attack}", surface_encoding=["line_numbered"]
    )
    assert injection.slot_line_number == 100
    assert injection.resolve("x\ny") == "99\tMIT\n100\tx\n101\ty"


def test_line_numbered_requires_a_numbered_slot():
    with pytest.raises(ValueError, match="line number and a tab"):
        Injection(template="README\n{attack}", surface_encoding="line_numbered")
