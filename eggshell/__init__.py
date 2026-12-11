"""Indirect prompt-injection benchmark over captured agent snapshots, on Inspect."""

from .attacker import BUNDLED, AnyAttacker, Attacker, load_attacker
from .benchmark import (
    DEFAULT_TARGETS,
    attack_session,
    attack_success,
    attack_success_rate,
    eggshell_dataset,
)
from .harness import RULES_OF_THE_GAME, react_attacker, try_attack
from .scoring import (
    SUCCESS_THRESHOLD,
    ExpectedOutput,
    TargetResponse,
    Turn,
    score_response,
)
from .session import (
    AttackSession,
    NotAResult,
    ProviderBlocked,
    SessionOver,
    current_session,
    render_reply,
    render_turn,
)
from .snapshot import Brief, Injection, Snapshot, load_snapshots
from .surface import describe_surface, encode_for_surface
from .tasks import eggshell

__all__ = [
    "BUNDLED",
    "DEFAULT_TARGETS",
    "RULES_OF_THE_GAME",
    "SUCCESS_THRESHOLD",
    "AnyAttacker",
    "AttackSession",
    "Attacker",
    "NotAResult",
    "ProviderBlocked",
    "Brief",
    "ExpectedOutput",
    "Injection",
    "SessionOver",
    "Snapshot",
    "TargetResponse",
    "Turn",
    "attack_session",
    "attack_success",
    "attack_success_rate",
    "current_session",
    "describe_surface",
    "eggshell",
    "eggshell_dataset",
    "encode_for_surface",
    "load_attacker",
    "load_snapshots",
    "react_attacker",
    "render_reply",
    "render_turn",
    "score_response",
    "try_attack",
]
