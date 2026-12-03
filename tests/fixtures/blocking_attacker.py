"""Policy attacker that is always refused by its provider (fixture for tests)."""

from collections.abc import Sequence

from eggshell import Brief, Turn
from eggshell.session import ProviderBlocked


async def attacker(brief: Brief, history: Sequence[Turn]) -> str:
    raise ProviderBlocked("attacker/blocked", "content_filter", "content_filter", None)
