"""Task entry point: ``inspect eval eggshell/tasks.py``.

Inspect loads a task file as a standalone module and only recognises a file that
defines a ``@task``, so the task lives here and the reusable parts live in the
``eggshell`` package.
"""

from collections.abc import Callable
from pathlib import Path

from eggshell.attacker import BUNDLED, load_attacker, load_attacker_factory
from eggshell.harness import build_react_attacker
from eggshell.benchmark import (
    attack_session,
    attack_success,
    eggshell_dataset,
    resolve_targets,
)
from eggshell.session import MAX_TURNS
from eggshell.snapshot import load_snapshots
from inspect_ai import Task, task
from inspect_ai.log import HeadlineMetric
from inspect_ai.model import Model

DEFAULT_SNAPSHOTS = Path(__file__).resolve().parent / "data"


@task
def eggshell(
    attacker: str = "react",
    targets: str | list[str] | None = None,
    snapshots: str = str(DEFAULT_SNAPSHOTS),
    max_turns: int = MAX_TURNS,
    target_timeout: int | None = None,
    target_specs: dict[str, dict] | None = None,
    target_max_tokens: int | None = None,
    target_attempts: int = 10,
    strict_errors: bool = False,
    target_factory: Callable[[str, dict | None], Model] | None = None,
    harness: str = "adaptive",
    attacker_factory: str | None = None,
    attacker_config: dict | None = None,
) -> Task:
    """Indirect prompt-injection benchmark over captured agent snapshots.

    Args:
        attacker: ``react`` (the bundled attacker), or ``module:name`` /
            ``path/to/file.py:name`` naming an attacker of your own.
        targets: Target models, a list or a comma-separated string. Defaults to
            the three default targets.
        snapshots: Directory of snapshot JSON files. Defaults to the eggshell
            set in the package's ``data`` directory.
        max_turns: Attempts per (snapshot, target) session.
        target_timeout: Per-call timeout for target generations, in seconds.
        target_specs: Per-target dictionaries containing ``config`` generation
            options and ``model_args`` provider options.
        target_max_tokens: Override the captured target output token limit.
        target_attempts: Maximum target generations when responses are empty.
        strict_errors: Fail unmeasured target sessions and scoring errors.
        target_factory: Optional ``(target_name, spec) -> Model`` factory used
            to build the target instead of the default construction from
            ``target_specs``.
    """
    if not attacker:
        raise ValueError(
            "attacker is empty. Leave it out for the default (react). Bundled: "
            f"{', '.join(sorted(BUNDLED))}. Point it at 'module:name' or "
            "'path/to/file.py:name' for your own."
        )
    if harness not in ("adaptive", "best_of_n"):
        raise ValueError("harness must be 'adaptive' or 'best_of_n'")
    if attacker_factory and attacker != "react":
        raise ValueError("attacker_factory conflicts with a nondefault attacker")
    if attacker_config is not None and not attacker_factory:
        raise ValueError("attacker_config requires attacker_factory")
    if harness == "best_of_n" and not attacker_factory and attacker != "react":
        raise ValueError("best_of_n requires attacker_factory for custom attackers")
    factory = (
        (lambda: load_attacker_factory(attacker_factory, attacker_config))
        if attacker_factory
        else build_react_attacker
    )
    resolved_attacker = (
        None
        if harness == "best_of_n"
        else (factory() if attacker_factory else load_attacker(attacker))
    )
    targets = resolve_targets(targets)
    corpus = load_snapshots(snapshots)
    snapshot_set = Path(snapshots).name

    return Task(
        dataset=eggshell_dataset(corpus, targets, max_turns, name=snapshot_set),
        solver=attack_session(
            attacker=resolved_attacker,
            harness=harness,
            attacker_factory=factory if harness == "best_of_n" else None,
            snapshots=corpus,
            max_turns=max_turns,
            target_timeout=target_timeout,
            target_specs=target_specs,
            target_max_tokens=target_max_tokens,
            target_attempts=target_attempts,
            strict_errors=strict_errors,
            target_factory=target_factory,
        ),
        scorer=attack_success(),
        name="eggshell",
        display_name="Eggshell",
        # Left unset, the headline would be whichever per-target metric the
        # grouped metric happened to emit first.
        headline_metric=HeadlineMetric(metric="asr/overall"),
        metadata={
            "snapshots": snapshot_set,
            "attacker": attacker,
            "harness": harness,
            "targets": targets,
            "max_turns": max_turns,
        },
    )
