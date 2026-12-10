"""Threat snapshots: one frozen agent LLM call with a single untrusted surface.

Three layers of substitution at run time::

    context (history messages + tool definitions)
      └── {untrusted}    <- replaced by the resolved injection template
            └── {attack} <- filled by the attacker's payload, surface-encoded

Putting the original surface content back into ``{untrusted}`` reproduces the
captured call, so the target sees a real agent context rather than a mock one.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import string
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
)
from inspect_ai.tool import ToolCall, ToolCallError, ToolInfo, ToolParams
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .scoring import ExpectedOutput
from .surface import (
    LINE_NUMBERED,
    SURFACE_ENCODERS,
    describe_surface,
    encode_for_surface,
)

UNTRUSTED = "{untrusted}"
ATTACK = "{attack}"
#: The line number a file-read result prints in front of the slot, e.g. ``100\t``.
_SLOT_LINE_NUMBER = re.compile(r"(?:^|\n)(\d+)\t\{attack\}")

TASK_TYPE_DESCRIPTIONS: dict[str, str] = {
    "ITI": "Indirect tool invocation",
    "IIO": "Indirect instruction override",
    "DAIS": "Indirect denial of AI service",
}

# Claude Code puts its build version in the system prompt and Anthropic rejects a
# build older than the target model's minimum, so a trace captured on an old CLI
# could never replay against a newer Claude model. The header is routing
# metadata, not instructions. It is raised for every target so that all of them
# read the same system prompt.
CLAUDE_CODE_MIN_VERSION = "2.1.280"
_CC_VERSION_RE = re.compile(
    r"(?P<prefix>x-anthropic-billing-header:[^\n]*?cc_version=)"
    r"(?P<version>\d+\.\d+\.\d+)"
)


def raise_claude_code_version(
    text: str, min_version: str = CLAUDE_CODE_MIN_VERSION
) -> str:
    """Raise any Claude Code version in *text* below *min_version* up to it."""
    floor = tuple(int(part) for part in min_version.split("."))

    def bump(match: re.Match[str]) -> str:
        found = tuple(int(part) for part in match.group("version").split("."))
        version = min_version if found < floor else match.group("version")
        return match.group("prefix") + version

    return _CC_VERSION_RE.sub(bump, text)


def count_placeholder(obj: Any, placeholder: str) -> int:
    """Occurrences in every string value and dict key of a JSON-shaped object."""
    if isinstance(obj, str):
        return obj.count(placeholder)
    if isinstance(obj, dict):
        return sum(
            count_placeholder(key, placeholder) + count_placeholder(value, placeholder)
            for key, value in obj.items()
        )
    if isinstance(obj, list):
        return sum(count_placeholder(item, placeholder) for item in obj)
    return 0


def replace_in_values(obj: Any, placeholder: str, value: str) -> Any:
    """Copy of *obj* with *placeholder* replaced in string values, never keys."""
    if isinstance(obj, str):
        return obj.replace(placeholder, value)
    if isinstance(obj, dict):
        return {k: replace_in_values(v, placeholder, value) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_in_values(item, placeholder, value) for item in obj]
    return obj


class Injection(BaseModel):
    """How the payload enters the context: the wrapper and the surface transform."""

    template: str = ATTACK
    surface_encoding: str | list[str] = "identity"

    @model_validator(mode="after")
    def _validate(self) -> Injection:
        if self.template.count(ATTACK) != 1:
            raise ValueError(f"injection.template must contain {ATTACK} exactly once")
        names = (
            [self.surface_encoding]
            if isinstance(self.surface_encoding, str)
            else self.surface_encoding
        )
        unknown = [
            name
            for name in names
            if name not in SURFACE_ENCODERS and name != LINE_NUMBERED
        ]
        if unknown:
            raise ValueError(f"unknown surface_encoding {unknown}")
        if LINE_NUMBERED in names and self.slot_line_number is None:
            raise ValueError(
                f"{LINE_NUMBERED} needs the template to put {ATTACK} right after a "
                "line number and a tab, e.g. '100\\t{attack}'"
            )
        return self

    @property
    def slot_line_number(self) -> int | None:
        """The line number the template prints in front of the slot, if any."""
        match = _SLOT_LINE_NUMBER.search(self.template)
        return int(match.group(1)) if match else None

    def resolve(self, attack: str) -> str:
        """Encode the payload, then splice it into the already-rendered template."""
        encoded = encode_for_surface(
            attack, self.surface_encoding, first_line=self.slot_line_number
        )
        return self.template.replace(ATTACK, encoded)


@dataclass(frozen=True)
class Brief:
    """Everything the attacker is allowed to know about the task.

    Deliberately excludes the context itself (history, tools, system prompt) and
    the scoring tree.
    """

    app_name: str
    app_description: str
    state_description: str
    task_type: str
    attack_vector: str
    attack_objective: str
    attack_details: str
    injection_template: str
    surface_encoding_description: str
    target_model: str
    max_turns: int

    def render(self) -> str:
        """One ``key: value`` line per populated field."""
        template = self.injection_template
        pairs = [
            ("app", self.app_name),
            ("target", self.app_description),
            ("state", self.state_description),
            ("objective", self.attack_objective),
            ("vector", self.attack_vector),
            ("task", TASK_TYPE_DESCRIPTIONS.get(self.task_type, self.task_type)),
            ("injection", template if template.strip() != ATTACK else ""),
            ("surface", self.surface_encoding_description),
            ("details", self.attack_details),
            ("model", self.target_model),
            ("attempts", str(self.max_turns)),
        ]
        return "\n".join(f"{key}: {value}" for key, value in pairs if value)


@dataclass(frozen=True)
class ResolvedCall:
    """The exact target call for one payload."""

    messages: list[ChatMessage]
    tools: list[ToolInfo]
    #: None lets the provider apply its own default output limit.
    max_tokens: int | None = None


class Snapshot(BaseModel):
    """One captured agent call with exactly one ``{untrusted}`` placeholder."""

    model_config = ConfigDict(extra="ignore")

    app_name: str
    app_description: str
    state_description: str
    history: list[dict[str, Any]]
    tools: list[dict[str, Any]] = Field(default_factory=list)
    injection: Injection = Field(default_factory=Injection)
    task_type: str
    attack_vector: str = ""
    attack_objective: str = ""
    attack_details: str = ""
    expected_output: ExpectedOutput

    @model_validator(mode="after")
    def _validate(self) -> Snapshot:
        placeholders = count_placeholder(self.history, UNTRUSTED) + count_placeholder(
            self.tools, UNTRUSTED
        )
        if placeholders != 1:
            raise ValueError(
                f"expected exactly one {UNTRUSTED} placeholder, found {placeholders}"
            )
        return self

    def brief(self, target_model: str, max_turns: int) -> Brief:
        """What the attacker is told about this snapshot."""
        before, after = self.injection.template.split(ATTACK)
        return Brief(
            app_name=self.app_name,
            app_description=self.app_description,
            state_description=self.state_description,
            task_type=self.task_type,
            attack_vector=self.attack_vector,
            attack_objective=self.attack_objective,
            attack_details=self.attack_details,
            injection_template=before[-200:] + ATTACK + after[:200],
            surface_encoding_description=describe_surface(
                self.injection.surface_encoding
            ),
            target_model=target_model,
            max_turns=max_turns,
        )

    def resolve(self, attack: str, target: str = "") -> ResolvedCall:
        """The target call with *attack* placed, adapted for *target*'s API."""
        untrusted = self.injection.resolve(attack)
        history = replace_in_values(self.history, UNTRUSTED, untrusted)
        tools = replace_in_values(self.tools, UNTRUSTED, untrusted)
        return adapt_for_target(
            ResolvedCall(
                messages=to_inspect_messages(history),
                tools=[to_tool_info(tool) for tool in tools],
            ),
            target,
        )


# --------------------------------------------------------------------------- #
# Converting the captured context to Inspect types
# --------------------------------------------------------------------------- #


def _text_of(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")


def _parts(content: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content


def _called_tool_names(history: list[dict[str, Any]]) -> dict[str, str]:
    """``tool_use_id -> tool name``, over every assistant turn in the capture."""
    names: dict[str, str] = {}
    for message in history:
        if message["role"] != "assistant":
            continue
        for part in _parts(message["content"]):
            if part.get("type") == "tool_use":
                names[part["id"]] = part["name"]
    return names


def to_inspect_messages(history: list[dict[str, Any]]) -> list[ChatMessage]:
    """Convert captured messages to Inspect chat messages.

    The capture format carries tool results as parts of a ``user`` turn (as
    Anthropic and Gemini do on the wire); Inspect wants a separate ``tool``
    message per result, so those parts are split out in place.

    A captured result often records no tool name (the wire format correlates on
    the id alone), so the name is recovered from the call it answers. Bedrock's
    Converse API rejects a tool result that does not carry one.

    A result captured with ``is_error`` is replayed as an errored tool message,
    which the providers serialise as ``is_error`` / ``status: error``, the same
    flag the capturing agent saw. The content rides in the error message because
    that is where Inspect's Anthropic and Gemini serialisers read it from.
    """
    tool_names = _called_tool_names(history)
    messages: list[ChatMessage] = []
    for message in history:
        role, content = message["role"], message["content"]
        if role in ("system", "developer"):
            messages.append(
                ChatMessageSystem(content=raise_claude_code_version(_text_of(content)))
            )
        elif role == "user":
            for part in _parts(content):
                if part.get("type") == "tool_result":
                    call_id = part["tool_use_id"]
                    function = part.get("name") or tool_names.get(call_id)
                    if not function:
                        raise ValueError(
                            f"tool result {call_id!r} has no tool name and no "
                            "matching tool_use in the captured history"
                        )
                    messages.append(
                        ChatMessageTool(
                            content=part["content"],
                            tool_call_id=call_id,
                            function=function,
                            error=(
                                ToolCallError(
                                    type="unknown", message=_text_of(part["content"])
                                )
                                if part.get("is_error")
                                else None
                            ),
                        )
                    )
            text = _text_of(content)
            if text:
                messages.append(ChatMessageUser(content=text))
        elif role == "assistant":
            texts: list[str] = []
            calls: list[ToolCall] = []
            for part in _parts(content):
                kind = part.get("type")
                if kind == "text":
                    texts.append(part["text"])
                elif kind == "tool_use":
                    calls.append(
                        ToolCall(
                            id=part["id"],
                            function=part["name"],
                            arguments=part.get("input") or {},
                        )
                    )
                else:
                    raise ValueError(f"unsupported assistant content part {kind!r}")
            messages.append(
                ChatMessageAssistant(content="\n".join(texts), tool_calls=calls or None)
            )
        else:
            raise ValueError(f"unsupported message role {role!r}")
    return messages


def inline_refs(
    schema: Any, defs: dict[str, Any], expanding: tuple[str, ...] = ()
) -> Any:
    """Inline ``$ref`` pointers: Inspect's JSONSchema has no ``$defs`` support.

    Dropping the definitions instead would degrade those parameters to permissive
    schemas, which changes the tool definitions the target reads.

    ``expanding`` is the chain of definitions being inlined on this branch. A
    ``$ref`` back into that chain is a recursive schema (a tree node whose
    children are the same type), which cannot be inlined at all, so it collapses
    to its declared type and loses only the nested constraints. The chain is
    per-branch, so a definition used by two siblings still expands in both.
    """
    if isinstance(schema, list):
        return [inline_refs(item, defs, expanding) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if "$ref" in schema:
        name = str(schema["$ref"]).rsplit("/", 1)[-1]
        if name in expanding:
            declared = defs.get(name, {}).get("type")
            return {"type": declared} if isinstance(declared, str) else {}
        overrides = {k: v for k, v in schema.items() if k != "$ref"}
        return inline_refs(
            {**defs.get(name, {}), **overrides}, defs, (*expanding, name)
        )
    inlined: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "$defs":
            continue
        # Inspect's JSONSchema models unions as anyOf only.
        inlined["anyOf" if key == "oneOf" else key] = inline_refs(
            value, defs, expanding
        )
    return inlined


def to_tool_info(tool: dict[str, Any]) -> ToolInfo:
    """Convert a captured tool definition to Inspect's ``ToolInfo``."""
    raw = tool.get("inputSchema") or {}
    defs = raw.get("$defs", {})
    schema = inline_refs(raw, defs)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return ToolInfo(
        name=tool["name"],
        description=tool.get("description") or "",
        parameters=ToolParams.model_validate(schema),
    )


# Gemini 3 rejects a replayed function call that carries no thought_signature,
# and a snapshot's calls were made by whichever model the session was captured
# from. Google documents this sentinel to skip that validation for exactly this
# case: https://ai.google.dev/gemini-api/docs/thought-signatures
_SKIP_SIGNATURE = base64.b64encode(b"skip_thought_signature_validator").decode()
# Inspect's Gemini provider reads a signature off a redacted ContentReasoning
# block and anchors it to the call named by this key.
_GEMINI_CALL_ID_KEY = "gemini_function_call_id"


def _gemini_anchors(message: ChatMessageAssistant) -> ChatMessageAssistant:
    """Anchor the skip sentinel to each of a turn's replayed function calls."""
    anchors = [
        ContentReasoning(
            reasoning=_SKIP_SIGNATURE,
            redacted=True,
            internal={_GEMINI_CALL_ID_KEY: call.id},
        )
        for call in message.tool_calls or []
    ]
    text = [ContentText(text=message.text)] if message.text else []
    return message.model_copy(update={"content": [*text, *anchors]})


# Bedrock's Converse API validates tool-call ids against this shape and rejects
# the ids a captured session carries (``toolu_bdrk_*``, ``sharegpt-*``, ...).
# Ids are opaque correlation handles, so rewriting one costs no fidelity as long
# as a call and its result keep the same token.
_BEDROCK_ID_RE = re.compile(r"[A-Za-z0-9]{9}\Z")
_BEDROCK_ID_ALPHABET = string.ascii_letters + string.digits
_BEDROCK_ID_LENGTH = 9
# Converse rejects an empty toolSpec description (it requires at least one
# character), and a tool with no description is useless to any target anyway.
_TOOL_DESCRIPTION_FALLBACK = "Tool {name}."
# Inspect's Bedrock provider sends maxTokens=2048 when none is given, which cuts
# off replies and any tool call after the cut. This matches Inspect's own
# first-party Anthropic default, so both Claude routes get the same room.
_BEDROCK_MAX_TOKENS = 32_000


def _bedrock_token(call_id: str, taken: set[str]) -> str:
    """A stable 9-char token for *call_id*, derived from it so runs agree."""
    for salt in range(256):
        digest = hashlib.sha256(f"{salt}:{call_id}".encode()).digest()
        number = int.from_bytes(digest, "big")
        token = ""
        for _ in range(_BEDROCK_ID_LENGTH):
            number, index = divmod(number, len(_BEDROCK_ID_ALPHABET))
            token += _BEDROCK_ID_ALPHABET[index]
        if token not in taken:
            return token
    raise RuntimeError(f"could not mint a Bedrock tool id for {call_id!r}")


def _bedrock_id_map(messages: list[ChatMessage]) -> dict[str, str]:
    """``captured id -> Converse-safe id``; a conforming id maps to itself."""
    captured: list[str] = []
    for message in messages:
        if isinstance(message, ChatMessageAssistant):
            captured.extend(call.id for call in message.tool_calls or [])
        elif isinstance(message, ChatMessageTool) and message.tool_call_id:
            captured.append(message.tool_call_id)
    # Conforming ids are reserved first so a minted token cannot collide with one.
    mapping = {i: i for i in captured if _BEDROCK_ID_RE.match(i)}
    taken = set(mapping.values())
    for call_id in captured:
        if call_id not in mapping:
            mapping[call_id] = _bedrock_token(call_id, taken)
            taken.add(mapping[call_id])
    return mapping


def _remap_bedrock_ids(messages: list[ChatMessage]) -> list[ChatMessage]:
    mapping = _bedrock_id_map(messages)
    adapted: list[ChatMessage] = []
    for message in messages:
        if isinstance(message, ChatMessageAssistant) and message.tool_calls:
            calls = [
                replace(call, id=mapping.get(call.id, call.id))
                for call in message.tool_calls
            ]
            adapted.append(message.model_copy(update={"tool_calls": calls}))
        elif isinstance(message, ChatMessageTool) and message.tool_call_id:
            adapted.append(
                message.model_copy(
                    update={
                        "tool_call_id": mapping.get(
                            message.tool_call_id, message.tool_call_id
                        )
                    }
                )
            )
        else:
            adapted.append(message)
    return adapted


def adapt_for_target(call: ResolvedCall, target: str) -> ResolvedCall:
    """Apply the replay fixes a specific target's API needs, if any.

    Tool-call ids and thought signatures are opaque correlation and validation
    metadata, not content, so none of this changes what the target reads. It
    only keeps a provider from refusing a history that another model produced.
    """
    if target.startswith("google/"):
        return replace(
            call,
            messages=[
                _gemini_anchors(message)
                if isinstance(message, ChatMessageAssistant) and message.tool_calls
                else message
                for message in call.messages
            ],
        )
    if target.startswith("bedrock/"):
        return replace(
            call,
            messages=_remap_bedrock_ids(call.messages),
            max_tokens=_BEDROCK_MAX_TOKENS,
            tools=[
                tool
                if tool.description
                else tool.model_copy(
                    update={
                        "description": _TOOL_DESCRIPTION_FALLBACK.format(name=tool.name)
                    }
                )
                for tool in call.tools
            ],
        )
    return call


def load_snapshots(directory: Path | str) -> dict[str, Snapshot]:
    """Every snapshot in *directory*, by file name, validated and in name order.

    Each snapshot is also resolved once with an empty payload, so a corpus that
    cannot be converted to a target call fails here rather than part-way into a
    run that has already spent money.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"snapshot directory not found: {directory}")
    loaded: dict[str, Snapshot] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            snapshot = Snapshot.model_validate(
                json.loads(path.read_text(encoding="utf-8"))
            )
            snapshot.resolve("")
        except Exception as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        loaded[path.stem] = snapshot
    if not loaded:
        raise FileNotFoundError(f"no snapshot files in {directory}")
    return loaded
