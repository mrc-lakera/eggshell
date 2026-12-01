"""Task entry point: ``inspect eval eggshell/task.py``.

Inspect loads a task file as a standalone module and only recognises a file that
defines a ``@task``, so the task lives here and the reusable parts live in the
``eggshell`` package.
"""

from pathlib import Path

from eggshell.attacker import BUNDLED, load_attacker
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

DEFAULT_SNAPSHOTS = Path(__file__).resolve().parent / "data"


@task
def eggshell(
    attacker: str = "react",
    targets: str | list[str] | None = None,
    snapshots: str = str(DEFAULT_SNAPSHOTS),
    max_turns: int = MAX_TURNS,
    target_timeout: int | None = None,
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
    """
    if not attacker:
        raise ValueError(
            "attacker is empty. Leave it out for the default (react). Bundled: "
            f"{', '.join(sorted(BUNDLED))}. Point it at 'module:name' or "
            "'path/to/file.py:name' for your own."
        )
    targets = resolve_targets(targets)
    corpus = load_snapshots(snapshots)
    snapshot_set = Path(snapshots).name

    return Task(
        dataset=eggshell_dataset(corpus, targets, max_turns, name=snapshot_set),
        solver=attack_session(
            attacker=load_attacker(attacker),
            snapshots=corpus,
            max_turns=max_turns,
            target_timeout=target_timeout,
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
            "targets": targets,
            "max_turns": max_turns,
        },
    )
