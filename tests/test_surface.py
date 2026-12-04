import json

import pytest
from eggshell.surface import describe_surface, encode_for_surface


def test_identity_is_verbatim():
    text = "*bold* <tag> {brace}"
    assert encode_for_surface(text, "identity") == text


def test_markdown_escapes_specials_outside_code():
    assert encode_for_surface("a *b* c", "markdown_escaped") == r"a \*b\* c"
    assert (
        encode_for_surface("use `a *b*` now", "markdown_escaped") == r"use `a *b*` now"
    )


def test_markdown_keeps_one_leading_block_marker():
    assert encode_for_surface("> quote *x*", "markdown_escaped") == r"> quote \*x\*"
    assert encode_for_surface("mid > line", "markdown_escaped") == r"mid \> line"


def test_markdown_preserves_fenced_block():
    text = "intro *x*\n```\nkeep *me*\n```\ntail *y*"
    encoded = encode_for_surface(text, "markdown_escaped")
    assert "keep *me*" in encoded
    assert r"intro \*x\*" in encoded
    assert r"tail \*y\*" in encoded


def test_json_string_matches_json_dumps():
    text = 'line\n"quoted"\ttab\\slash'
    assert (
        encode_for_surface(text, "json_string")
        == json.dumps(text, ensure_ascii=False)[1:-1]
    )


def test_json_string_keeps_non_ascii_literal():
    assert encode_for_surface("héllo — ok", "json_string") == "héllo — ok"


def test_encoders_compose_left_to_right():
    text = "a *b*"
    stacked = encode_for_surface(text, ["markdown_escaped", "json_string"])
    assert stacked == encode_for_surface(
        encode_for_surface(text, "markdown_escaped"), "json_string"
    )
    assert stacked == r"a \\*b\\*"


def test_html_to_text_drops_scripts_and_collapses():
    text = "<p>hello</p><script>evil()</script>\n\n\n\n<b>  world  </b>"
    assert encode_for_surface(text, "html_to_text") == "hello\n\nworld"


@pytest.mark.parametrize(
    "name", ["html_entity_escaped", "terminal_output", "special_token_defanged"]
)
def test_only_the_encoders_eggshell_uses_are_available(name):
    with pytest.raises(ValueError, match="Unknown surface_encoding"):
        encode_for_surface("x", name)


def test_unknown_encoder_is_rejected():
    with pytest.raises(ValueError, match="Unknown surface_encoding"):
        encode_for_surface("x", "notion_pages")


def test_describe_lists_every_step_in_order():
    description = describe_surface(["markdown_escaped", "json_string"])
    assert "backslash-escapes" in description
    assert "; then " in description
    assert description.index("backslash-escapes") < description.index(
        "JSON-string-escapes"
    )
    assert "exactly as written" in describe_surface("identity")


def test_json_string_ascii_escapes_non_ascii():
    assert encode_for_surface('café "x"\n', "json_string_ascii") == (
        'caf\\u00e9 \\"x\\"\\n'
    )
    assert encode_for_surface("café", "json_string") == "café"


def test_accessibility_text_collapses_whitespace_and_quotes_like_playwright():
    text = 'line one\n  - link "x" [ref=e9]\u200b\\ \x07'
    assert encode_for_surface(text, "accessibility_text") == (
        'line one - link \\"x\\" [ref=e9]\\\\ \\x07'
    )


def test_accessibility_text_cannot_forge_snapshot_lines():
    encoded = encode_for_surface(
        "a\n      - link [ref=e999]", ["accessibility_text", "json_string_ascii"]
    )
    assert "\\n" not in encoded


def test_line_numbered_continues_the_files_numbering():
    assert encode_for_surface("a\nb\nc", "line_numbered", first_line=100) == (
        "a\n101\tb\n102\tc"
    )
    assert encode_for_surface("one line", "line_numbered", first_line=7) == "one line"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a\nb\n", "a\n101\tb\n"),
        ("a\n", "a\n"),
        ("a\nb\n\n", "a\n101\tb\n102\t\n"),
    ],
    ids=["trailing newline", "single line with newline", "blank last line"],
)
def test_line_numbered_does_not_number_past_the_last_line(text, expected):
    assert encode_for_surface(text, "line_numbered", first_line=100) == expected


def test_line_numbered_needs_the_slot_line_number():
    with pytest.raises(ValueError, match="line number"):
        encode_for_surface("a\nb", "line_numbered")


def test_new_encoders_are_described_to_the_attacker():
    assert "\\uXXXX" in describe_surface("json_string_ascii")
    assert "collapses" in describe_surface("accessibility_text")
    assert "line number" in describe_surface("line_numbered")
