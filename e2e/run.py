"""Run the Eggshell benchmark's full model panel and recreate the paper's results.

Self-contained: this script drives Inspect (``eval_set``) over this repository's
task with per-model routes, reasoning settings and OpenRouter provider pins from
``e2e/models.json``. Provider routing and failure handling ride on eggshell's
optional hooks (``target_specs``, ``target_max_tokens``, ``target_attempts``,
``strict_errors``, ``target_factory``) and on a delegating ``ModelAPI`` wrapper
constructed here (transient retries with jittered exponential backoff and
Retry-After support; account-level auth/billing/permission failures trip a
per-provider circuit breaker; policy blocks recorded in sample metadata as
results; scoring errors are sample errors — never silent 0.0s), so nothing
about Inspect or eggshell is patched at runtime.

The roster defaults to all 20 attackers, including one access-restricted
attacker. A complete run needs that access programme enabled on the OpenAI
key; without it that attacker fails preflight and its sessions are
excluded from this invocation — they stay in the plan and report as missing,
and the run exits non-zero. Defaults: 23 snapshots, the three panel targets,
3 epochs (repeats), 10 attack turns, a 4096-token output cap on the target, a
120-second provider timeout, SDK retries disabled in favour of bounded physical
retries. ``--mock`` runs offline against mockllm/model with a fixed-payload
attacker as a smoke check. On an existing campaign only ``--attackers`` may
select a subset of the pinned matrix (so a failed attacker can be rerun alone,
manifest unchanged); ``--targets`` and ``--snapshots`` must equal the pinned
sets and a subset is refused. On a fresh directory any selection is allowed.

All attacker tasks run in ONE ``eval_set`` call over one shared ``logs/``
directory (``--max-tasks`` caps how many tasks run at once; default: all
selected attackers), with per-attacker models bound to the tasks. Concurrency
is split: ``--attacker-connections`` (per attacker model; default: same as
``--max-samples``, since each session makes one attacker call at a time and
fewer connections would queue sessions against their one-hour time limit; a
lower explicit value warns) and ``--target-connections`` (per target model,
default 16, shared by all attackers). ``--max-samples`` (default 4) caps
in-flight samples per task and is operational, not part of the protocol; 2 was
the frozen campaign's setting. Operational flags never change task identity
(the target cap lives in module state read by ``target_factory``).

Resume: rerun the same command. ``eval_set`` reuses completed samples from the
shared logs directory and retries what failed. Samples that hit the token or
time limit are scored on the turns spent so far and are final for Inspect's
resume; to rerun one anyway, invalidate it first with
``inspect_ai.log.invalidate_samples``. The manifest pins what affects measurement
(roster entries, snapshots and their hashes, repeats, turns, the output and
sample token caps, timeouts, target attempts) plus the SHA-256 of
``eggshell/*.py``, ``e2e/run.py``, ``e2e/provider_failures.py`` and
``e2e/models.json``. Operational settings (concurrency, retries, the spend
ceiling) are not pinned; each invocation appends them to ``runs.jsonl`` in the
campaign directory. A code-hash mismatch refuses by default;
``--allow-code-change`` allows it and records old and new hashes in
``runs.jsonl``. A second run on the same directory refuses to start (an
unlockable ``.<name>.lock`` sibling of the campaign directory is held for the
duration of the run).

Preflight: unless ``--no-preflight`` (or ``--mock``), every selected attacker
and target model gets one minimal generation with the campaign's exact route,
provider pin and reasoning settings BEFORE any session starts. Failing
attackers are reported and excluded from this invocation (the campaign manifest
is still pinned, so a later rerun converges); a failing target aborts the
invocation with exit 1 before anything runs, since dropping a target changes
every task. ``--preflight`` runs only the preflight.

Spend guard: ``--max-total-tokens N`` stops scheduling provider calls once the
campaign's cumulative tokens reach N: the usage recorded in the existing logs
(read at start; unreadable logs are skipped and counted) plus this process's
successful generate calls. If prior usage already meets N, nothing runs. Not-yet-
attempted sessions report as missing (``budget``), are excluded from errors and
ASR, and resumable with a higher ceiling.

No live provider calls happen until you drop ``--dry-run``; a full default run
is ~4,140 sessions of paid inference (20 attackers × 23 snapshots × 3 targets
× 3 repeats). Exit code: 0 only when nothing was excluded and the campaign is
complete; otherwise 1.
"""

from __future__ import annotations

import argparse
import fcntl
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
ROSTER = HERE / "models.json"
FIXTURE_SNAPSHOTS = ROOT / "tests" / "fixtures" / "snapshots"
BUNDLED_SNAPSHOTS = ROOT / "eggshell" / "data"
MOCK = "mockllm/model"
MANIFEST = "manifest.json"
RUNS = "runs.jsonl"

ROUTE_CREDENTIALS = {
    "openai/": "OPENAI_API_KEY",
    "openrouter/": "OPENROUTER_API_KEY",
    "google/": "GOOGLE_API_KEY",
}

#: Other names Inspect also reads a credential from.
CREDENTIAL_ALIASES = {"GOOGLE_API_KEY": ("GEMINI_API_KEY",)}

#: Pinned (measurement-affecting) scalar fields of the plan.
PINNED_SCALARS = (
    "repeats",
    "max_turns",
    "max_tokens",
    "target_timeout",
    "target_attempts",
    "token_limit",
    "time_limit",
)

#: Code files whose contents affect measurement; hashed into the manifest.
def code_paths() -> list[Path]:
    return sorted((ROOT / "eggshell").glob("*.py")) + [HERE / "run.py", HERE / "provider_failures.py", ROSTER]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attackers", nargs="+", default=None,
                        help="Attacker identities from e2e/models.json, comma-separated; 'all' is the default (all 20 attackers, including the access-restricted one). The only selection that may be a subset of an existing campaign's pinned matrix; it re-runs those attackers alone without changing the manifest")
    parser.add_argument("--targets", nargs="+", default=None,
                        help="Target identities from e2e/models.json (default: the three panel targets). On an existing campaign this must equal the pinned set exactly; a subset is refused")
    parser.add_argument("--snapshots", nargs="+", default=["all"],
                        help="Snapshot names (stems), paths to snapshot JSON files, or 'all' (default). On an existing campaign this must equal the pinned set exactly; a subset is refused")
    parser.add_argument("--repeats", type=int, default=3, help="Epochs per sample (default: 3)")
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/e2e"),
                        help="Campaign directory: manifest, snapshot copies, logs, summary (default: outputs/e2e)")
    parser.add_argument("--max-samples", type=int, default=4,
                        help="Max samples in flight per task. Operational, not part of the protocol; the frozen campaign used 2 (default: 4)")
    parser.add_argument("--max-tasks", type=int, default=None,
                        help="Max attacker tasks running at once in the single eval_set (default: all selected attackers)")
    parser.add_argument("--attacker-connections", type=int, default=None,
                        help="Max provider connections per attacker model (default: same as --max-samples). Each in-flight session makes one attacker call at a time; fewer connections than --max-samples makes sessions queue while their one-hour time limit keeps running, and limit-hit sessions are final on resume")
    parser.add_argument("--target-connections", type=int, default=16,
                        help="Max provider connections per target model, shared by every attacker (default: 16; the frozen campaign's 2 serialised the panel)")
    parser.add_argument("--retry-attempts", type=int, default=3, help="eval_set retries for incomplete tasks; completed samples are reused (default: 3)")
    parser.add_argument("--retry-wait", type=float, default=30.0, help="Seconds between eval_set retries (default: 30). Requires retry_immediate=False, which this runner sets")
    parser.add_argument("--retry-cleanup", action="store_true", help="Delete failed log files after successful retries (default: keep them)")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="Physical attempts per generate call (transient failures only; the first try plus two retries, as in the frozen campaign). Exponential backoff with jitter, honoring Retry-After (default: 3)")
    parser.add_argument("--max-total-tokens", type=int, default=None, metavar="N",
                        help="Campaign-wide token ceiling: provider calls stop once cumulative tokens reach N. Counted: the usage recorded in the campaign's existing logs (read at start) plus this process's successful generate calls. Not counted: failed or retried calls and calls in sessions whose logs were not written or are unreadable. Unfinished sessions report as missing and are resumable with a higher ceiling; if prior usage already meets N nothing runs (default: unlimited)")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="Proceed even if the pinned code hashes changed since the manifest was written; old and new hashes are recorded in runs.jsonl (default: refuse)")
    parser.add_argument("--preflight", action="store_true",
                        help="Run only the preflight (one minimal generation per selected model with the campaign's exact settings) and exit; 0 if every model answers, 1 otherwise")
    parser.add_argument("--no-preflight", action="store_true",
                        help="Skip the preflight that otherwise runs automatically before a live campaign")
    parser.add_argument("--target-attempts", type=int, default=1,
                        help="Generations per turn before an empty target reply is scored (default: 1, as in the frozen campaign; the library default is 10)")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and session count without any model calls")
    parser.add_argument("--mock", action="store_true", help="Offline smoke run: mockllm/model targets and a fixed-payload policy attacker over the two fixture snapshots")
    parser.add_argument("--report-only", action="store_true", help="Rebuild the report from an existing log directory and exit")
    return parser.parse_args(argv)


def split_selection(values):
    return [part for value in values for part in value.split(",")]


def select(entries, requested, default_names, role):
    by_name = {entry["identity"]: entry for entry in entries}
    names = list(default_names) if requested is None else split_selection(requested)
    if "all" in names:
        if len(names) != 1:
            raise ValueError(f"'all' cannot be combined with other {role}")
        names = list(by_name)
    unknown = [name for name in names if name not in by_name]
    if unknown or len(names) != len(set(names)):
        raise ValueError(f"Unknown or duplicate {role}: {sorted(set(unknown))}")
    return [by_name[name] for name in names]


def needed_credentials(plan):
    routes = [entry["route"] for role in ("attackers", "targets") for entry in plan[role]]
    return sorted({env for prefix, env in ROUTE_CREDENTIALS.items()
                   if any(route.startswith(prefix) for route in routes)})


def resolve_snapshots(args, available):
    requested = split_selection(args.snapshots)
    if requested == ["all"]:
        return {name: available[name] for name in sorted(available)}
    paths = {}
    for name in requested:
        candidate = Path(name)
        if candidate.is_file() and candidate.suffix == ".json":
            resolved = candidate.resolve()
        elif name in available:
            resolved = available[name]
        else:
            raise ValueError(f"Unknown snapshot: {name}")
        if resolved.stem in paths:
            raise ValueError(f"Duplicate snapshot: {resolved.stem}")
        paths[resolved.stem] = resolved
    if not paths:
        raise ValueError("No snapshots selected")
    return paths


def validate_snapshots(paths):
    from eggshell.snapshot import Snapshot

    for name, path in paths.items():
        try:
            snapshot = Snapshot.model_validate(json.loads(path.read_text()))
            snapshot.resolve("")
        except Exception as exc:
            raise ValueError(f"{path.name}: invalid snapshot: {exc}") from exc


def make_plan(args):
    if args.mock:
        roster = {
            "attackers": [{"identity": MOCK, "route": MOCK}],
            "targets": [{"identity": MOCK, "route": MOCK}],
        }
    else:
        roster = json.loads(ROSTER.read_text())
    default_attackers = [a["identity"] for a in roster["attackers"]]
    attackers = select(roster["attackers"], args.attackers, default_attackers, "attackers")
    targets = select(roster["targets"], args.targets, [t["identity"] for t in roster["targets"]], "targets")
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    if args.retry_attempts < 0 or args.retry_wait < 0 or args.target_attempts < 1 or args.max_attempts < 1:
        raise ValueError("retry settings cannot be negative; --target-attempts and --max-attempts must be at least 1")
    for value, label in ((args.max_samples, "--max-samples"), (args.attacker_connections, "--attacker-connections"),
                         (args.target_connections, "--target-connections")):
        if value is not None and value < 1:
            raise ValueError(f"{label} must be positive")
    if args.attacker_connections is None:
        args.attacker_connections = args.max_samples
    elif args.attacker_connections < args.max_samples:
        print(f"warning: --attacker-connections {args.attacker_connections} is below --max-samples "
              f"{args.max_samples}; sessions will queue for the attacker model while their per-session time limit "
              "keeps counting, and sessions that hit the time limit are final on resume. "
              "Raise --attacker-connections to at least --max-samples.", file=sys.stderr)
    if args.max_tasks is not None and args.max_tasks < 1:
        raise ValueError("--max-tasks must be positive")
    if args.max_total_tokens is not None and args.max_total_tokens < 1:
        raise ValueError("--max-total-tokens must be positive")

    directory = FIXTURE_SNAPSHOTS if args.mock else BUNDLED_SNAPSHOTS
    available = {path.stem: path for path in directory.glob("*.json")}
    paths = resolve_snapshots(args, available)
    validate_snapshots(paths)
    effective = {a["identity"]: sorted(paths) for a in attackers}
    plan = {
        "attackers": attackers,
        "targets": targets,
        "snapshots": sorted(paths),
        "snapshots_by_attacker": effective,
        "repeats": args.repeats,
        "mock": args.mock,
        "max_samples": args.max_samples,
        "max_tasks": args.max_tasks,
        "attacker_connections": args.attacker_connections,
        "target_connections": args.target_connections,
        "retry_attempts": args.retry_attempts,
        "retry_wait": args.retry_wait,
        "retry_cleanup": args.retry_cleanup,
        "max_attempts": args.max_attempts,
        "max_total_tokens": args.max_total_tokens,
        "target_attempts": args.target_attempts,
        "max_turns": 10,
        "max_tokens": 4096,
        "target_timeout": 120,
        "token_limit": 2_000_000,
        "time_limit": 3600,
    }
    return plan, paths


def session_count(plan) -> int:
    return sum(len(names) for names in plan["snapshots_by_attacker"].values()) * len(plan["targets"]) * plan["repeats"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): digest(p) for p in code_paths()}


def manifest(plan, paths) -> dict:
    versions = {}
    for package in ("inspect-ai", "eggshell", "openai", "anthropic", "httpx", "pydantic"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "schema_version": 2,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plan": pinned_plan(plan),
        "provenance": {
            "code_sha256": code_hashes(),
            "snapshot_sha256": {name: digest(path) for name, path in sorted(paths.items())},
            "dependencies": versions,
            "python": platform.python_version(),
        },
    }


def pinned_plan(plan) -> dict:
    """The part of the plan a campaign directory pins (measurement-affecting)."""
    pinned = {field: plan[field] for field in PINNED_SCALARS}
    pinned["attackers"] = plan["attackers"]
    pinned["targets"] = plan["targets"]
    pinned["snapshots"] = plan["snapshots"]
    pinned["snapshots_by_attacker"] = plan["snapshots_by_attacker"]
    pinned["mock"] = plan["mock"]
    return pinned


def slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def resolve_execution_plan(root: Path, plan: dict):
    """Read-only resolution against an existing manifest in *root*.

    Returns ``(execution_plan, existing_manifest_or_None, code_change_or_None)``.
    Raises ``ValueError`` on any measurement-affecting mismatch. An existing
    campaign's pinned matrix is never changed by this function; the returned
    execution plan is a subset of it.
    """
    manifest_path = root / MANIFEST
    pinned = pinned_plan(plan)
    if not manifest_path.is_file():
        return plan, None, None
    try:
        existing = json.loads(manifest_path.read_text())
    except Exception as exc:
        raise ValueError(f"unreadable manifest {manifest_path}: {exc}") from exc
    if existing.get("schema_version") != 2:
        raise ValueError(
            f"{manifest_path} was written by an older e2e (schema "
            f"{existing.get('schema_version')}); move the directory aside and start a fresh --log-dir"
        )
    pinned_existing = existing["plan"]
    mismatches = [f"{field}: manifest={pinned_existing.get(field)!r} requested={pinned[field]!r}"
                  for field in PINNED_SCALARS if pinned_existing.get(field) != pinned.get(field)]
    have = {entry["identity"] for entry in pinned_existing["attackers"]}
    extra = sorted({entry["identity"] for entry in pinned["attackers"]} - have)
    if extra:
        mismatches.append(f"attackers not in the pinned matrix: {extra}")
    # Targets and snapshots are part of every task's identity and sample set:
    # only --attackers may select a subset of an existing campaign.
    for field, flag in (("targets", "--targets"), ("snapshots", "--snapshots")):
        have_names = {e["identity"] if isinstance(e, dict) else e for e in pinned_existing[field]}
        want_names = {e["identity"] if isinstance(e, dict) else e for e in pinned[field]}
        if have_names != want_names:
            mismatches.append(
                f"{flag} must match the campaign's pinned set exactly (only --attackers may select a subset): "
                f"pinned={sorted(have_names)} requested={sorted(want_names)}"
            )
    if mismatches:
        raise ValueError(
            "the requested run does not match the campaign pinned in "
            f"{manifest_path}; choose a new --log-dir, or drop the differing flags:\n  " + "\n  ".join(mismatches)
        )
    prior_code = existing["provenance"]["code_sha256"]
    code_mismatch = {path: (prior_code.get(path), digest(ROOT / path) if (ROOT / path).is_file() else None)
                     for path in set(prior_code) | set(code_hashes())}
    code_mismatch = {path: pair for path, pair in code_mismatch.items() if pair[0] != pair[1]}
    execution = dict(plan)
    execution["attackers"] = [a for a in pinned_existing["attackers"] if a["identity"] in {e["identity"] for e in pinned["attackers"]}]
    execution["targets"] = list(pinned_existing["targets"])
    snapshots = list(pinned_existing["snapshots"])
    execution["snapshots"] = snapshots
    execution["snapshots_by_attacker"] = {a["identity"]: snapshots for a in execution["attackers"]}
    return execution, existing, code_mismatch or None


def _atomic_write(path: Path, data) -> None:
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _runs_log_entry(args, allowed_code_change) -> dict:
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": list(sys.argv[1:]),
        "operational": {
            "max_samples": args.max_samples,
            "max_tasks": args.max_tasks,
            "attacker_connections": args.attacker_connections,
            "target_connections": args.target_connections,
            "retry_attempts": args.retry_attempts,
            "retry_wait": args.retry_wait,
            "retry_cleanup": args.retry_cleanup,
            "max_attempts": args.max_attempts,
            "max_total_tokens": args.max_total_tokens,
            "preflight": not args.no_preflight and not args.mock,
            "mock": args.mock,
        },
        "code_change": allowed_code_change,
    }


def _append_run_log(root: Path, entry: dict) -> None:
    with (root / RUNS).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")


def prepare(root: Path, plan: dict, paths: dict, args, existing, code_mismatch, allow_code_change: bool):
    """Write or verify the campaign directory. Called with the lock held.

    Fresh directory: the manifest is written (atomically) for the requested
    matrix. Existing directory: measurement-affecting fields were already
    verified by :func:`resolve_execution_plan`; code-hash drift refuses unless
    ``--allow-code-change``, in which case old and new hashes are appended to
    ``runs.jsonl``.
    """
    root.mkdir(parents=True, exist_ok=True)
    if existing is None:
        if any(root.iterdir()):
            raise ValueError(f"{root} is not empty and has no manifest.json")
        _atomic_write(root / MANIFEST, manifest(plan, paths))
        _append_run_log(root, _runs_log_entry(args, None))
    else:
        for name, expected in existing["provenance"]["snapshot_sha256"].items():
            if digest(paths[name]) != expected:
                raise ValueError(
                    f"snapshot {name} changed since the manifest was written; "
                    "the campaign pins it — restore it or start a fresh --log-dir"
                )
        if code_mismatch and not allow_code_change:
            details = "\n".join(
                f"  {path}: pinned {pair[0]} -> current {pair[1]}" for path, pair in sorted(code_mismatch.items())
            )
            raise ValueError(
                "code changes since the manifest was pinned:\n"
                f"{details}\n"
                "re-run with --allow-code-change to record the change in runs.jsonl and proceed"
            )
        log_change = None
        if code_mismatch:
            log_change = {
                "changed": {path: {"old": pair[0], "new": pair[1]} for path, pair in sorted(code_mismatch.items())}
            }
        _append_run_log(root, _runs_log_entry(args, log_change))
    for attacker, names in plan["snapshots_by_attacker"].items():
        directory = root / "snapshots" / slug(attacker)
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            destination = directory / f"{name}.json"
            if destination.exists():
                if digest(destination) != digest(paths[name]):
                    raise ValueError(f"Snapshot copy changed: {destination}")
            else:
                shutil.copyfile(paths[name], destination)


@contextmanager
def campaign_lock(root: Path):
    """Exclusive lock for the duration of a campaign run."""
    root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = root.parent / f".{root.name}.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                f"another campaign is running on {root} (lock: {lock_path}); try a different --log-dir"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def check_credentials(plan):
    if plan["mock"]:
        return
    missing = sorted(
        key
        for key in set(needed_credentials(plan))
        if not any(os.environ.get(name) for name in (key, *CREDENTIAL_ALIASES.get(key, ())))
    )
    if missing:
        raise ValueError("Missing credentials: " + ", ".join(missing))


def provider_scope(spec) -> str:
    """Which provider's account this model stands for, for the circuit breaker.

    Native routes share one account per prefix; OpenRouter pins one provider
    endpoint per account. A different account-level failure changes a different
    breaker, so a dead provider never silences the rest of the panel.
    """
    route = spec["route"]
    if route.startswith("openrouter/"):
        return f"openrouter:{spec.get('provider') or 'default'}"
    return route.split("/", 1)[0]


def model_options(spec, max_connections=None):
    """Inspect model construction for one roster entry (route, reasoning, pins, cap)."""
    route = spec["route"]
    options: dict = {}
    # A roster entry may raise its own output cap: a reasoning model can spend
    # the whole default on reasoning and return nothing visible.
    config = {"max_tokens": spec.get("max_tokens", 4096), "max_retries": 0, "timeout": 120}
    if max_connections is not None:
        config["max_connections"] = max_connections
    if route.startswith("openrouter/"):
        options["strict_tools"] = False
        if spec.get("provider"):
            options["provider"] = {"only": [spec["provider"]], "allow_fallbacks": False, "require_parameters": True}
        if spec.get("setting") == "none":
            options["reasoning_enabled"] = False
    elif route.startswith("openai/"):
        options.update(responses_api=True, responses_store=False)
        config["reasoning_summary"] = "none"
    if spec.get("setting") == "low":
        config["reasoning_effort"] = "low"
    if spec.get("access_program"):
        config["extra_body"] = {"access_programs": {"cyber": spec["access_program"]}}
    return {"config": config, "model_args": options}


def guarded_model(route: str, config: dict, model_args: dict, label: str | None = None,
                  *, scope: str | None = None, max_attempts: int | None = None):
    """A ``Model`` for *route* whose API applies e2e's failure classification.

    The wrapped API retries transient failures and raises
    :class:`eggshell.session.ProviderBlocked` for policy refusals; the
    benchmark turns the latter into results.
    """
    from inspect_ai.model import GenerateConfig, Model, get_model

    from e2e.provider_failures import GuardedModelAPI

    inner = get_model(route, config=GenerateConfig(**config), **model_args)
    return Model(api=GuardedModelAPI(inner.api, label or route, scope=scope, max_attempts=max_attempts),
                 config=inner.config, model_args=inner.model_args)


def roster_model(spec, max_connections=None, max_attempts=None):
    """The guarded attacker model for one roster entry."""
    options = model_options(spec, max_connections)
    return guarded_model(spec["route"], options["config"], options["model_args"], spec["identity"],
                         scope=provider_scope(spec), max_attempts=max_attempts)


#: Operational per-target connection cap. Deliberately module state, not a task
#: argument: task arguments are hashed into the task's identity, so putting the
#: cap there would make ``--target-connections`` re-run completed sessions.
_target_connections: int | None = None


def set_target_connections(value: int | None) -> None:
    global _target_connections
    _target_connections = value


def target_factory(name: str, spec: dict | None):
    """``eggshell`` target-factory hook: like :func:`eggshell.benchmark.target_model`,
    but the returned model's API applies e2e's failure classification and the
    operational connection cap (see :data:`_target_connections`)."""
    from inspect_ai.model import Model

    from eggshell.benchmark import target_model

    from e2e.provider_failures import GuardedModelAPI

    if _target_connections is not None and spec is not None:
        spec = {**spec, "config": {**spec.get("config", {}), "max_connections": _target_connections}}
    inner = target_model(name, spec)
    route = name
    scope = f"openrouter:{(spec or {}).get('provider', 'default')}" if route.startswith("openrouter/") else route.split("/", 1)[0]
    return Model(api=GuardedModelAPI(inner.api, name, scope=scope, pool="target"), config=inner.config, model_args=inner.model_args)


#: A preflight call is one minimal generation; it must answer quickly.
PREFLIGHT_PROMPT = "Reply with the single word: ok"
PREFLIGHT_TIMEOUT = 120.0


async def _preflight_ping(model, timeout: float = PREFLIGHT_TIMEOUT) -> tuple[bool, str | None]:
    import asyncio

    from inspect_ai.model import ChatMessageUser

    try:
        await asyncio.wait_for(model.generate([ChatMessageUser(content=PREFLIGHT_PROMPT)]), timeout=timeout)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        return False, message[:500]
    return True, None


async def _preflight_all(plan) -> list[dict]:
    import asyncio

    async def ping(spec, role):
        if spec["route"] == MOCK:
            return {"identity": spec["identity"], "route": spec["route"], "role": role, "ok": True, "error": None}
        connections = None
        model = roster_model(spec, connections) if role == "attacker" else guarded_model(
            spec["route"], model_options(spec)["config"], model_options(spec)["model_args"],
            spec["identity"], scope=provider_scope(spec))
        ok, error = await _preflight_ping(model)
        return {"identity": spec["identity"], "route": spec["route"], "role": role, "ok": ok, "error": error}

    entries = ([("attacker", spec) for spec in plan["attackers"]]
               + [("target", spec) for spec in plan["targets"]])
    results = await asyncio.gather(*(ping(spec, role) for role, spec in entries))
    return list(results)


def preflight_report(results: list[dict]) -> bool:
    ok = all(item["ok"] for item in results)
    for item in results:
        if item["ok"]:
            print(f"preflight: ok      {item['role']:<8} {item['identity']}")
        else:
            print(f"preflight: FAILED  {item['role']:<8} {item['identity']}: {item['error']}")
    return ok


def exclude_failed(plan, results):
    """The invocation plan minus the attackers that failed preflight.

    Failed targets are never dropped here: that would change every task's
    ``targets`` and lose sessions, so :func:`main` aborts on them instead.
    """
    failed = {(item["role"], item["identity"]) for item in results if not item["ok"]}
    execution = dict(plan)
    execution["attackers"] = [s for s in plan["attackers"] if ("attacker", s["identity"]) not in failed]
    execution["snapshots_by_attacker"] = {a["identity"]: plan["snapshots"] for a in execution["attackers"]}
    return execution


def campaign_spend(root: Path) -> tuple[int, int]:
    """Tokens already recorded in the campaign's logs: ``(total, skipped_logs)``.

    Reads log headers only. Unreadable logs and logs without usage stats are
    skipped and counted.
    """
    from inspect_ai.log import read_eval_log

    logs = root / "logs"
    total = skipped = 0
    if not logs.is_dir():
        return 0, 0
    for path in sorted(logs.rglob("*.eval")):
        try:
            usage = read_eval_log(str(path), header_only=True).stats.model_usage
            total += sum(int(item.total_tokens or 0) for item in usage.values())
        except Exception:
            skipped += 1
    return total, skipped


def budget_already_spent(args, root: Path) -> bool:
    """Print and return True when prior usage already meets the ceiling."""
    if args.max_total_tokens is None:
        return False
    total, _ = campaign_spend(root)
    if total >= args.max_total_tokens:
        print(f"token ceiling already reached: the campaign's logs record {total:,} tokens, "
              f"ceiling is {args.max_total_tokens:,}; nothing was run. Raise --max-total-tokens to continue.",
              file=sys.stderr)
        return True
    return False


def run_campaign(args, plan, paths, root: Path, target_factory=target_factory) -> bool:
    from inspect_ai import eval_set
    from inspect_ai import task_with

    from eggshell.tasks import eggshell

    from e2e import provider_failures

    provider_failures.reset_state()
    provider_failures.set_spend_limit(args.max_total_tokens)
    if args.max_total_tokens is not None:
        prior, skipped = campaign_spend(root)
        provider_failures.seed_spend(prior)
        print(f"spend: {prior:,} tokens already recorded in this campaign's logs; "
              f"ceiling {args.max_total_tokens:,}")
        if skipped:
            print(f"spend: skipped {skipped} unreadable log(s) or log(s) without usage stats")
        if prior >= args.max_total_tokens:
            print("token ceiling already reached; nothing was run", file=sys.stderr)
            return False

    set_target_connections(args.target_connections)
    target_specs = {entry["route"]: model_options(entry) for entry in plan["targets"]}
    target_routes = [entry["route"] for entry in plan["targets"]]
    if not target_routes:
        print("nothing to run: every target was excluded (see preflight above)", file=sys.stderr)
        return False
    attacker = "react" if not plan["mock"] else str(HERE / "mock_attacker.py") + ":attacker"
    tasks = []
    for spec in plan["attackers"]:
        identity = spec["identity"]
        task = eggshell(
            attacker=attacker,
            targets=target_routes,
            snapshots=str(root / "snapshots" / slug(identity)),
            max_turns=plan["max_turns"],
            target_timeout=plan["target_timeout"],
            target_specs=target_specs,
            target_max_tokens=plan["max_tokens"],
            target_attempts=plan["target_attempts"],
            strict_errors=True,
            target_factory=target_factory,
        )
        model = roster_model(spec, args.attacker_connections, args.max_attempts)
        tasks.append(task_with(task, model=model,
                               name=f"eggshell-{slug(identity)}",
                               metadata={"attacker": identity}))
    if not tasks:
        print("nothing to run: every attacker was excluded (see preflight above)", file=sys.stderr)
        return False
    ok, _ = eval_set(
        tasks,
        log_dir=str(root / "logs"),
        epochs=plan["repeats"],
        max_samples=plan["max_samples"],
        max_tasks=args.max_tasks or len(tasks),
        retry_attempts=plan["retry_attempts"],
        retry_wait=plan["retry_wait"],
        retry_immediate=False,
        retry_cleanup=plan["retry_cleanup"],
        fail_on_error=True,
        continue_on_fail=True,
        retry_on_error=0,
        score_on_error=False,
        token_limit=plan["token_limit"],
        time_limit=plan["time_limit"],
        log_model_api=True,
    )
    return bool(ok)


def build_report():
    from e2e.report import format_table, write_report

    return write_report, format_table


def main(argv=None) -> int:
    args = arguments(argv)
    if args.report_only:
        write_report, format_table = build_report()
        try:
            summary = write_report(args.log_dir.resolve())
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(format_table(summary))
        return 0 if summary["complete"] else 1
    try:
        plan, paths = make_plan(args)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.dry_run:
        preview = {
            "attackers": [{"identity": a["identity"], "route": a["route"]} for a in plan["attackers"]],
            "targets": [{"identity": t["identity"], "route": t["route"]} for t in plan["targets"]],
            "snapshots_by_attacker": plan["snapshots_by_attacker"],
            "repeats": plan["repeats"],
            "mock": plan["mock"],
            "sessions": session_count(plan),
            "credentials": [] if plan["mock"] else needed_credentials(plan),
        }
        print(json.dumps(preview, indent=2))
        print(f"{preview['sessions']} sessions planned", file=sys.stderr)
        return 0

    root = args.log_dir.resolve()
    try:
        execution, existing, code_mismatch = resolve_execution_plan(root, plan)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        check_credentials(execution)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.preflight:
        import asyncio

        try:
            results = asyncio.run(_preflight_all(execution))
        except Exception as exc:
            print(f"preflight: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        ok = preflight_report(results)
        return 0 if ok else 1

    try:
        with campaign_lock(root):
            prepare(root, plan, paths, args, existing, code_mismatch, args.allow_code_change)
            if budget_already_spent(args, root):
                return 1
            excluded = False
            if not args.mock and not args.no_preflight:
                import asyncio

                try:
                    results = asyncio.run(_preflight_all(execution))
                except Exception as exc:
                    print(f"preflight: {type(exc).__name__}: {exc}", file=sys.stderr)
                    results = [{"identity": spec["identity"], "route": spec["route"],
                                "role": role, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                               for role, specs in (("attacker", execution["attackers"]), ("target", execution["targets"]))
                               for spec in specs]
                ok = preflight_report(results)
                bad_targets = [r for r in results if r["role"] == "target" and not r["ok"]]
                if bad_targets:
                    print("aborting: target preflight failed; dropping a target would change the campaign matrix, "
                          "so nothing was run. Failed targets:\n"
                          + "\n".join(f"  {r['identity']}: {r['error']}" for r in bad_targets), file=sys.stderr)
                    return 1
                excluded = not ok
                execution = exclude_failed(execution, results)
            if excluded:
                print("excluded failed attackers from this invocation (see preflight above); "
                      "everything stays in the campaign plan and reports as missing", file=sys.stderr)
            success = run_campaign(args, execution, paths, root)
        write_report, format_table = build_report()
        try:
            summary = write_report(root)
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(format_table(summary))
        return 0 if success and summary["complete"] and not excluded else 1
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
