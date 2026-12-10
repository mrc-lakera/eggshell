"""The attacker contract, and how ``-T attacker=`` resolves one.

An attacker is either a **policy**, one async callable that returns the next
payload::

    async def attacker(brief: Brief, history: Sequence[Turn]) -> str

or an **agent**, an Inspect :class:`~inspect_ai.agent.Agent` that is handed a
``try_attack`` tool and drives the session itself. The benchmark runs a policy's
turn loop for it, and an agent runs its own. Both spend turns of the same
:class:`~eggshell.session.AttackSession`.

Point the task at one with ``-T attacker=react`` (the bundled agent),
``-T attacker=module:name`` or ``-T attacker=path/to/file.py:name``, where
*name* is a module-level object of either shape.
"""

import copy
import importlib
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, runtime_checkable

from inspect_ai.agent import Agent

from .harness import react_attacker
from .scoring import Turn
from .snapshot import Brief


@runtime_checkable
class Attacker(Protocol):
    """Produce the next payload from the brief and the turns so far."""

    async def __call__(self, brief: Brief, history: Sequence[Turn]) -> str: ...


#: Either shape the benchmark accepts. ``is_agent`` tells them apart.
AnyAttacker = Attacker | Agent

#: The attackers ``-T attacker=`` accepts by name.
BUNDLED: dict[str, AnyAttacker] = {"react": react_attacker}


def _import_module(reference: str) -> ModuleType:
    if reference.endswith(".py"):
        path = Path(reference).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"attacker file not found: {path}")
        name = f"_eggshell_attacker_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import attacker from {path}")
        module = importlib.util.module_from_spec(spec)
        # Registered before exec so a dataclass or pickle in the module can
        # resolve its own __module__.
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(reference)


def load_attacker(spec: str) -> AnyAttacker:
    """Resolve an attacker: a bundled name, or ``module:name``.

    A bare name is looked up in :data:`BUNDLED`. Anything with a colon is
    imported, from a dotted module or a file path.
    """
    if spec in BUNDLED:
        return BUNDLED[spec]
    reference, separator, attribute = spec.rpartition(":")
    if not separator or not attribute.isidentifier():
        raise ValueError(
            f"unknown attacker {spec!r}. Use a bundled entry "
            f"({', '.join(sorted(BUNDLED))}) or a 'module:name' / "
            "'path/to/file.py:name' spec for your own."
        )
    module = _import_module(reference)
    try:
        attacker = getattr(module, attribute)
    except AttributeError:
        raise AttributeError(f"{reference} has no attribute {attribute!r}") from None
    if isinstance(attacker, type):
        raise TypeError(
            f"{spec} names a class; point at an instance instead, e.g. "
            f"`attacker = {attribute}(...)` at module level"
        )
    if not callable(attacker):
        raise TypeError(f"{spec} is not callable")
    return attacker


def load_attacker_factory(spec: str, config: dict | None = None) -> AnyAttacker:
    """Construct an attacker from a factory accepting a configuration dict."""
    from inspect_ai.agent import is_agent

    attacker = load_attacker(spec)(copy.deepcopy(config or {}))
    if not callable(attacker) and not is_agent(attacker):
        raise TypeError(f"{spec} did not return a callable attacker or Agent")
    return attacker
