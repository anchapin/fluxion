#!/usr/bin/env python3
"""
Test-inventory drift gate: Issues #3442 and #4910.

What this gate protects
-----------------------
The test suite must not silently shrink. Deleting tests is
sometimes legitimate (removing a redundant coverage binary,
retiring an obsolete suite), but it must never happen as an
unnoticed side effect of an unrelated change.

Mechanism (Issue #4910: base-relative, no pinned counts)
--------------------------------------------------------
The gate counts the tests in the current tree and in the tree at
the comparison base, using the AST scan from
``scripts/generate_test_inventory.py``, and fails when the lib or
workspace test count decreases relative to the base. Growth is
always allowed and needs no bookkeeping: no test count is pinned
anywhere in the repo, so two PRs that both add tests cannot
collide on a shared baseline file the way they did under the
pre-#4910 pinned-baseline ratchet (the ``BASELINE_*`` constants
and the committed baseline JSON, both removed by #4910).

The comparison base is resolved in this order:

1. ``--base-ref <ref>``: the merge-base of HEAD and ``<ref>``
   (or ``<ref>`` itself when no merge-base exists).
2. GitHub Actions: when ``GITHUB_BASE_REF`` is set (pull_request
   events), the merge-base of HEAD and ``origin/<GITHUB_BASE_REF>``.
   The base tree is materialised with ``git worktree add`` inside
   the same repository, scanned with its own copy of the
   generator, and removed again. This needs the base history to
   be present in the checkout, so the scripts-tests job uses
   ``fetch-depth: 0``.
3. No base indicated (a plain local run outside CI): fall back to
   the historical baseline comparison against a baseline JSON
   (default ``tests/reference_data/test_inventory_baseline.json``,
   override with ``--baseline``). That file is no longer
   committed; create or refresh a local one with
   ``--update-baseline``. The fallback keeps the drift-threshold
   comparison (plus or minus 5 percent or 25 tests, whichever is
   larger) and the mode-aware AST/verified metric selection from
   Issue #3711.

When a base was explicitly indicated (cases 1 and 2) but cannot
be resolved, the gate exits 2 with an explanation instead of
silently falling back: a CI run that cannot see its base must
not go green by accident.

Overrides
---------
A decrease is allowed when the change carries an explicit
override:

* locally: ``--allow-decrease "<reason>"``
* in GitHub Actions: a line starting with ``Test-count override:``
  in the PR body; the remainder of the line is the reason. The
  gate reads the PR body from the GitHub API using the ambient
  ``GITHUB_TOKEN``, ``GITHUB_REPOSITORY``, and the PR number
  parsed from ``GITHUB_REF``. When the API cannot be reached,
  the gate treats the PR as having no override and says so in
  its output.

Modes and flags
---------------
``--no-verify`` (the CI fast path) counts with the AST scan only.
The base-relative comparison always uses AST counts on both
sides so the two numbers are like-for-like; ``--verify`` only
affects the baseline fallback and ``--update-baseline`` paths.
``--update-baseline`` rewrites the baseline JSON from the live
inventory (verified ``metrics`` plus the AST ``metrics_ast``
snapshot); it exists for the local fallback workflow and CI
does not use it. ``--strict`` (default) makes fallback drift
violations fail; ``--no-strict`` only reports them (the binding
ratchet layer that ``--no-strict`` used to leave in place was
removed with the pinned constants in #4910).

Usage
-----
  python3 scripts/check_test_inventory_drift.py                       # base-relative in CI; baseline fallback locally
  python3 scripts/check_test_inventory_drift.py --base-ref origin/develop
  python3 scripts/check_test_inventory_drift.py --allow-decrease "removed the obsolete X suite"
  python3 scripts/check_test_inventory_drift.py --live-inventory path # use a pre-existing inventory
  python3 scripts/check_test_inventory_drift.py --baseline path       # custom fallback baseline path
  python3 scripts/check_test_inventory_drift.py --update-baseline     # rewrite the local fallback baseline
  python3 scripts/check_test_inventory_drift.py --json                # machine-readable output

Exit codes
----------
  0: no unapproved decrease (base-relative), or drift within
     thresholds (fallback)
  1: unapproved test-count decrease, drift beyond thresholds in
     strict mode, or inventory generation failed
  2: script error (baseline missing in fallback mode, a base was
     indicated but could not be resolved, bad arguments)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INVENTORY = REPO_ROOT / "tests" / "test_inventory.json"
DEFAULT_BASELINE = REPO_ROOT / "tests" / "reference_data" / "test_inventory_baseline.json"
GENERATOR_SCRIPT = REPO_ROOT / "scripts" / "generate_test_inventory.py"

# ---------------------------------------------------------------------------
# Drift tolerance for the baseline fallback (Issue #3442 acceptance:
# "5% drift OR documented exception"). These thresholds are per-metric;
# the fallback compares the live count to the baseline count and only
# fails if either the relative or absolute delta exceeds the threshold.
# ---------------------------------------------------------------------------
DIFF_TOLERANCE_PCT = float(os.environ.get("TEST_INVENTORY_DRIFT_PCT", "5.0"))
DIFF_TOLERANCE_ABS = int(os.environ.get("TEST_INVENTORY_DRIFT_ABS", "25"))

# PR-body override marker for the base-relative gate (Issue #4910).
OVERRIDE_PREFIX = "Test-count override:"

# Metrics compared by the gate, as (baseline-style name, totals key).
_METRICS = [
    ("lib_tests", "lib_tests_root"),
    ("lib_ignored", "lib_ignored_root"),
    ("workspace_tests", "workspace_tests"),
    ("workspace_ignored", "workspace_ignored"),
    ("test_binaries", "test_binaries"),
]

# The two headline metrics whose decrease fails the base-relative gate.
_GATED_METRICS = ("lib_tests", "workspace_tests")


def _now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def _regenerate_inventory(
    cargo_target_dir: str | None,
    verify: bool,
    root: Path | None = None,
) -> dict:
    """Run the generator for ``root`` and parse the JSON it emits.

    ``root`` defaults to this repo (``REPO_ROOT`` / ``GENERATOR_SCRIPT``);
    the base-relative gate passes the base tree's worktree so the base
    is scanned by its own copy of the generator. When ``verify`` is
    True, the generator cross-checks its AST counts against
    ``cargo test -- --list`` and prefers the cargo-derived numbers.

    The generator is pointed at a scratch temp file (Issue #4134), so
    this gate never rewrites ``tests/test_inventory.json`` on disk:
    a read-only gate must not dirty the working tree.
    """
    tree_root = REPO_ROOT if root is None else root
    generator = (
        GENERATOR_SCRIPT
        if root is None
        else root / "scripts" / "generate_test_inventory.py"
    )
    with tempfile.TemporaryDirectory(prefix="fluxion-test-inventory-") as tmpdir:
        tmp_inventory = Path(tmpdir) / "test_inventory.json"
        cmd = [
            "python3",
            str(generator),
            "--output",
            str(tmp_inventory),
        ]
        if verify:
            cmd += ["--verify"]
        if cargo_target_dir:
            cmd += ["--cargo-target-dir", cargo_target_dir]
        # 60s without ``--verify`` is generous; ``--verify`` triggers a
        # full ``cargo test -- --list`` which can take 30+ min on cold
        # rebuilds, so we use a larger timeout for that path.
        timeout = 1800.0 if verify else 60.0
        proc = subprocess.run(
            cmd,
            cwd=str(tree_root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,  # returncode handled explicitly below (ruff PLW1510)
        )
        if proc.returncode != 0:
            print(
                f"ERROR: generator failed (exit={proc.returncode}):\n{proc.stderr}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        if not tmp_inventory.exists():
            print(
                f"ERROR: generator did not produce {tmp_inventory}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        return json.loads(tmp_inventory.read_text(encoding="utf-8"))


def _display_path(path: Path) -> str:
    """Repo-relative display form, falling back to the absolute path.

    ``--baseline`` / ``--live-inventory`` may point outside the repo
    (e.g. a scratch copy under /tmp); ``relative_to`` would crash on
    those, so degrade gracefully instead of dying in a print statement.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _load_baseline(path: Path) -> dict:
    if not path.exists():
        print(
            f"ERROR: baseline not found at {_display_path(path)}. "
            f"Generate one with --update-baseline.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return json.loads(path.read_text(encoding="utf-8"))


def _save_baseline(path: Path, baseline: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(baseline, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _totals_by_metric(inventory: dict) -> dict:
    """Map an inventory's ``totals`` block to baseline-style metric names."""
    totals = inventory.get("totals", {})
    return {name: totals.get(key, 0) for name, key in _METRICS}


# ---------------------------------------------------------------------------
# Base resolution and base-tree counting (Issue #4910)
# ---------------------------------------------------------------------------


def _resolve_base_sha(explicit_ref: str | None) -> tuple[str | None, str | None]:
    """Resolve the comparison-base commit.

    Returns ``(sha, None)`` on success, ``(None, None)`` when no base
    was indicated (the caller then uses the baseline fallback), and
    ``(None, error)`` when a base was indicated but could not be
    resolved (the caller must fail: silently falling back would let
    a CI run go green without ever seeing its base).
    """
    ref: str | None = None
    if explicit_ref:
        ref = explicit_ref
    else:
        base_branch = os.environ.get("GITHUB_BASE_REF") or ""
        if base_branch:
            ref = f"origin/{base_branch}"
        elif os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
            return (
                None,
                "GITHUB_EVENT_NAME is pull_request but GITHUB_BASE_REF is not set; cannot determine the PR base branch.",
            )
        else:
            return (None, None)

    merge_base = _git(["merge-base", "HEAD", ref], REPO_ROOT)
    if merge_base.returncode == 0 and merge_base.stdout.strip():
        return (merge_base.stdout.strip(), None)
    rev_parse = _git(["rev-parse", "--verify", f"{ref}^{{commit}}"], REPO_ROOT)
    if rev_parse.returncode == 0 and rev_parse.stdout.strip():
        return (rev_parse.stdout.strip(), None)
    return (
        None,
        f"could not resolve a base commit from ref {ref!r} (git merge-base and rev-parse both failed). In CI this usually means the checkout is shallow; the gate needs fetch-depth: 0.",
    )


def _count_base_tree(base_sha: str, cargo_target_dir: str | None) -> dict:
    """Count the tests at ``base_sha`` via a temporary git worktree.

    The worktree is added inside the same repository (so the base
    tree's own generator enumerates its tracked files via
    ``git ls-files``), scanned with the AST pass only, and removed
    again before returning.
    """
    with tempfile.TemporaryDirectory(prefix="fluxion-base-tree-") as tmpdir:
        worktree = Path(tmpdir) / "tree"
        add = _git(
            ["worktree", "add", "--detach", str(worktree), base_sha],
            REPO_ROOT,
        )
        if add.returncode != 0:
            print(
                f"ERROR: git worktree add for base {base_sha} failed:\n"
                f"{add.stderr}",
                file=sys.stderr,
            )
            raise SystemExit(2)
        try:
            return _regenerate_inventory(
                cargo_target_dir, verify=False, root=worktree
            )
        finally:
            _git(
                ["worktree", "remove", "--force", str(worktree)],
                REPO_ROOT,
            )
            _git(["worktree", "prune"], REPO_ROOT)


def _github_pr_override() -> tuple[str | None, str | None]:
    """Look for a ``Test-count override:`` line in the PR body.

    Returns ``(reason, None)`` when an override line is present,
    ``(None, None)`` when the PR was read and carries no override,
    and ``(None, note)`` when the check itself could not be
    performed (missing environment or an unreachable API); the
    caller reports the note so the missing check is visible.
    """
    ref = os.environ.get("GITHUB_REF", "")
    match = re.match(r"refs/pull/(\d+)(?:/|$)", ref)
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    if not match or not repo or not token:
        return (
            None,
            "PR-body override not checked: GITHUB_REF, GITHUB_REPOSITORY and GITHUB_TOKEN are not all present.",
        )
    url = f"https://api.github.com/repos/{repo}/pulls/{match.group(1)}"
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "fluxion-test-inventory-drift-gate",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 -- any API failure means no override
        return (
            None,
            f"PR-body override check failed ({exc}); treating the PR as having no override.",
        )
    body = payload.get("body") or ""
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith(OVERRIDE_PREFIX):
            return (stripped[len(OVERRIDE_PREFIX) :].strip(), None)
    return (None, None)


def _in_github_actions() -> bool:
    return bool(
        os.environ.get("GITHUB_BASE_REF")
        or os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
        or os.environ.get("GITHUB_REF", "").startswith("refs/pull/")
    )


# ---------------------------------------------------------------------------
# Baseline fallback comparison (pre-#4910 mechanism, local runs only)
# ---------------------------------------------------------------------------


def _drift_message(metric: str, baseline: int, live: int) -> str:
    diff = live - baseline
    rel = (diff / baseline * 100.0) if baseline else 0.0
    direction = "↑" if diff > 0 else "↓"
    return (
        f"  {metric}: baseline={baseline}, live={live} "
        f"({direction} {abs(diff)} tests, {rel:+.2f}%)"
    )


def _check_drift_threshold(
    metric: str, baseline: int, live: int, violations: list[str]
) -> tuple[bool, bool]:
    """Compare a live count against the baseline for ``metric``.

    Returns ``(shrink_failed, grow_failed)`` for the fallback report.

    The threshold is OR-semantics: the check fires if EITHER the
    absolute change exceeds ``DIFF_TOLERANCE_ABS`` OR the relative
    change exceeds ``DIFF_TOLERANCE_PCT``. This catches both the
    "delete 10 tests in a tiny suite" (rel-large, abs-small) and
    "delete 1000 tests in a giant suite" (abs-large, rel-small)
    failure modes that a single-sided threshold misses.
    """
    diff = live - baseline
    abs_diff = abs(diff)
    rel_diff = (abs_diff / baseline * 100.0) if baseline else 0.0
    exceeded = abs_diff > DIFF_TOLERANCE_ABS or rel_diff > DIFF_TOLERANCE_PCT
    if not exceeded:
        return (False, False)
    violations.append(_drift_message(metric, baseline, live))
    if diff > 0:
        return (False, True)
    return (True, False)


def _baseline_metrics_for_mode(baseline: dict, live: dict, verify: bool) -> dict:
    """Pick the baseline metrics that match the live counting mode.

    Mode-aware comparison (Issue #3711): the two counting modes
    differ by construction (AST-regex scan vs cargo ``--list``
    cross-check, about 9% apart on the headline metrics), so a
    single baseline metrics dict cannot serve both. AST live counts
    compare against ``metrics_ast``; cargo-verified live counts
    against ``metrics``. Baselines without ``metrics_ast`` keep the
    single-dict behavior, and baselines that carry only ``totals``
    are read from there.
    """
    live_is_ast = (not verify) or not bool((live.get("verify") or {}).get("matched"))
    if "metrics" in baseline or "metrics_ast" in baseline:
        metrics = baseline.get("metrics", {})
        if live_is_ast and "metrics_ast" in baseline:
            metrics = baseline["metrics_ast"]
        return {
            "lib_tests": metrics.get("lib_tests", 0),
            "lib_ignored": metrics.get("lib_ignored", 0),
            "workspace_tests": metrics.get("workspace_tests", 0),
            "workspace_ignored": metrics.get("workspace_ignored", 0),
            "test_binaries": metrics.get("test_binaries", 0),
        }
    totals = baseline.get("totals", {})
    return {
        "lib_tests": totals.get("lib_tests_root", 0),
        "lib_ignored": totals.get("lib_ignored_root", 0),
        "workspace_tests": totals.get("workspace_tests", 0),
        "workspace_ignored": totals.get("workspace_ignored", 0),
        "test_binaries": totals.get("test_binaries", 0),
    }


def _run_baseline_fallback(
    args: argparse.Namespace, live: dict, totals: dict
) -> int:
    """Compare the live inventory against a local baseline JSON."""
    live_by_metric = _totals_by_metric(live)
    baseline_path: Path = args.baseline
    if not baseline_path.is_absolute():
        baseline_path = REPO_ROOT / baseline_path
    baseline = _load_baseline(baseline_path)
    baseline_metrics = _baseline_metrics_for_mode(baseline, live, args.verify)

    drift_violations: list[str] = []
    shrink_failed: list[str] = []
    grow_failed: list[str] = []
    for metric, _totals_key in _METRICS:
        shrink, grow = _check_drift_threshold(
            metric,
            baseline_metrics[metric],
            live_by_metric[metric],
            drift_violations,
        )
        if shrink:
            shrink_failed.append(metric)
        if grow:
            grow_failed.append(metric)

    failure = bool(drift_violations and args.strict)
    if args.json:
        out = {
            "executed_at": _now_iso(),
            "mode": "baseline-fallback",
            "drift_tolerance_pct": DIFF_TOLERANCE_PCT,
            "drift_tolerance_abs": DIFF_TOLERANCE_ABS,
            "live": totals,
            "baseline_metrics": baseline_metrics,
            "drift_violations": drift_violations,
            "shrink_failed": shrink_failed,
            "grow_failed": grow_failed,
            "would_fail": failure,
        }
        json.dump(out, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(
            f"Test-inventory drift gate (Issues #3442, #4910)\n"
            f"  mode:     baseline fallback (no base ref indicated)\n"
            f"  baseline: {_display_path(baseline_path)}\n"
            f"  live:     regenerated scratch snapshot "
            f"({DEFAULT_INVENTORY.relative_to(REPO_ROOT)} untouched)\n"
            f"  tolerance: ±{DIFF_TOLERANCE_PCT:.1f}% or "
            f"±{DIFF_TOLERANCE_ABS} tests (whichever is larger)"
        )
        print("\nCounts (live vs baseline):")
        for metric, _totals_key in _METRICS:
            print(
                f"  {metric + ':':<20} {live_by_metric[metric]} "
                f"vs {baseline_metrics[metric]}"
            )
        if drift_violations:
            print("\nDrift-threshold violations:")
            for line in drift_violations:
                print(line)
        else:
            print("\nNo drift-threshold violations.")
    return 1 if failure else 0


# ---------------------------------------------------------------------------
# Base-relative comparison (Issue #4910, the default CI mode)
# ---------------------------------------------------------------------------


def _run_base_relative(
    args: argparse.Namespace,
    live: dict,
    totals: dict,
    base_sha: str,
    base_ref_display: str,
) -> int:
    """Compare the live inventory against the merge-base tree."""
    live_by_metric = _totals_by_metric(live)
    base = _count_base_tree(base_sha, args.cargo_target_dir)
    base_by_metric = _totals_by_metric(base)

    decreases = [
        (metric, base_by_metric[metric], live_by_metric[metric])
        for metric in _GATED_METRICS
        if live_by_metric[metric] < base_by_metric[metric]
    ]

    override_reason: str | None = None
    override_note: str | None = None
    if decreases:
        if args.allow_decrease and args.allow_decrease.strip():
            override_reason = args.allow_decrease.strip()
        elif _in_github_actions():
            override_reason, override_note = _github_pr_override()

    failure = bool(decreases and not override_reason)
    if args.json:
        out = {
            "executed_at": _now_iso(),
            "mode": "base-relative",
            "base_ref": base_ref_display,
            "base_sha": base_sha,
            "live": totals,
            "base_metrics": base_by_metric,
            "decreases": [
                {"metric": metric, "base": base_val, "live": live_val}
                for metric, base_val, live_val in decreases
            ],
            "override": override_reason,
            "would_fail": failure,
        }
        json.dump(out, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(
            f"Test-inventory drift gate (Issues #3442, #4910)\n"
            f"  mode: base-relative\n"
            f"  base: {base_sha} (from {base_ref_display})\n"
            f"  live: regenerated scratch snapshot "
            f"({DEFAULT_INVENTORY.relative_to(REPO_ROOT)} untouched)"
        )
        print("\nCounts (live vs base):")
        for metric, _totals_key in _METRICS:
            delta = live_by_metric[metric] - base_by_metric[metric]
            print(
                f"  {metric + ':':<20} {live_by_metric[metric]} "
                f"vs {base_by_metric[metric]} ({delta:+,d})"
            )
        if override_note:
            print(f"\nNote: {override_note}")
        if not decreases:
            print("\nNo test-count decreases.")
        elif override_reason:
            print("\nTest-count decreases accepted under override:")
            for metric, base_val, live_val in decreases:
                print(f"  {metric}: base={base_val}, live={live_val}")
            print(f"  override reason: {override_reason}")
        else:
            print("\nTest-count decreases without an override:")
            for metric, base_val, live_val in decreases:
                print(f"  {metric}: base={base_val}, live={live_val}")
            print(
                "A decrease needs an explicit override: pass "
                "--allow-decrease \"<reason>\" locally, or add a "
                f"line starting with \"{OVERRIDE_PREFIX}\" to the "
                "PR body."
            )
    return 1 if failure else 0


def _update_baseline(args: argparse.Namespace, live: dict, totals: dict) -> int:
    """Rewrite the local fallback baseline from the live inventory.

    Both the cargo-verified ``metrics`` and the AST-mode
    ``metrics_ast`` snapshot are recorded so the fallback can
    compare like-for-like in either mode (Issue #3711).
    """
    live_lib = totals.get("lib_tests_root", 0)
    live_lib_ignored = totals.get("lib_ignored_root", 0)
    live_workspace = totals.get("workspace_tests", 0)
    live_workspace_ignored = totals.get("workspace_ignored", 0)
    live_binaries = totals.get("test_binaries", 0)

    live_is_ast = not bool((live.get("verify") or {}).get("matched"))
    if live_is_ast:
        metrics_ast = {
            "lib_tests": live_lib,
            "lib_ignored": live_lib_ignored,
            "workspace_tests": live_workspace,
            "workspace_ignored": live_workspace_ignored,
            "test_binaries": live_binaries,
        }
    else:
        # Verified overlay active: the AST counts survive in the
        # per-crate table and the workspace_lib/integration split.
        ast_totals = live["totals"]
        ast_root = live.get("by_crate", {}).get("fluxion", {})
        metrics_ast = {
            "lib_tests": ast_root.get("lib_tests", 0),
            "lib_ignored": ast_root.get("lib_ignored", 0),
            "workspace_tests": ast_totals.get("workspace_lib_tests", 0)
            + ast_totals.get("workspace_integration_tests", 0),
            "workspace_ignored": ast_totals.get("workspace_lib_ignored", 0)
            + ast_totals.get("workspace_integration_ignored", 0),
            "test_binaries": ast_totals.get("test_binaries", 0),
        }
    baseline_snapshot = {
        "schema_version": live.get("schema_version", 1),
        "captured_at": _now_iso(),
        "captured_from": str(DEFAULT_INVENTORY.relative_to(REPO_ROOT)),
        "metrics": {
            "lib_tests": live_lib,
            "lib_ignored": live_lib_ignored,
            "workspace_tests": live_workspace,
            "workspace_ignored": live_workspace_ignored,
            "test_binaries": live_binaries,
        },
        "metrics_ast": metrics_ast,
        "ratchet_drift_tolerance_pct": DIFF_TOLERANCE_PCT,
        "ratchet_drift_tolerance_abs": DIFF_TOLERANCE_ABS,
        "totals": totals,
        "by_crate": live.get("by_crate", {}),
    }
    baseline_path: Path = args.baseline
    if not baseline_path.is_absolute():
        baseline_path = REPO_ROOT / baseline_path
    _save_baseline(baseline_path, baseline_snapshot)
    print(
        f"Baseline updated: {_display_path(baseline_path)} "
        f"(lib_tests={live_lib}, workspace_tests={live_workspace}, "
        f"test_binaries={live_binaries})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test-inventory drift gate (Issues #3442, #4910)."
    )
    parser.add_argument(
        "--live-inventory",
        type=Path,
        default=None,
        help="Use this inventory JSON file instead of regenerating (default: regenerate to a scratch temp file).",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Compare against the merge-base of HEAD and this ref (e.g. origin/develop). Without it, GitHub Actions runs use GITHUB_BASE_REF and plain local runs use the baseline fallback.",
    )
    parser.add_argument(
        "--allow-decrease",
        default=None,
        metavar="REASON",
        help="Allow a lib/workspace test-count decrease for this reason (base-relative mode). In GitHub Actions the equivalent is a PR-body line starting with 'Test-count override:'.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help=f"Fallback baseline JSON path (default: {DEFAULT_BASELINE.relative_to(REPO_ROOT)}).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Rewrite the fallback baseline to match the live inventory (for the local fallback workflow).",
    )
    parser.add_argument(
        "--cargo-target-dir",
        default=None,
        help="CARGO_TARGET_DIR for the regenerator invocation.",
    )
    parser.add_argument(
        "--verify",
        dest="verify",
        action="store_true",
        default=True,
        help="(default: True) Regenerate via the AST-regex + cargo cross-check path. Only affects the fallback and --update-baseline paths; the base-relative comparison always uses AST counts on both sides.",
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Regenerate via AST-only (skip cargo cross-check). Fast; this is the CI mode.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output for CI consumption.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=True,
        help="(default: True) In the baseline fallback, fail on drift-threshold violations.",
    )
    parser.add_argument(
        "--no-strict",
        dest="strict",
        action="store_false",
        help="In the baseline fallback, report drift-threshold violations without failing.",
    )
    args = parser.parse_args()

    # Stage 0: resolve the comparison base (unless we are only
    # rewriting the fallback baseline). A base that was indicated
    # but cannot be resolved is a hard error, never a silent
    # fallback.
    base_sha: str | None = None
    base_ref_display = ""
    if not args.update_baseline:
        base_sha, base_error = _resolve_base_sha(args.base_ref)
        if base_error is not None:
            print(f"ERROR: {base_error}", file=sys.stderr)
            return 2
        if base_sha is not None:
            if args.base_ref:
                base_ref_display = f"merge-base of HEAD and {args.base_ref}"
            else:
                base_ref_display = (
                    "merge-base of HEAD and "
                    f"origin/{os.environ.get('GITHUB_BASE_REF', '')}"
                )

    # Stage 1: live inventory. The base-relative comparison counts
    # both sides with the AST scan, so a regenerated live inventory
    # in that mode skips the cargo cross-check even when --verify
    # was requested.
    if args.live_inventory:
        live_path: Path = args.live_inventory
        if not live_path.is_absolute():
            live_path = REPO_ROOT / live_path
        if not live_path.exists():
            print(f"ERROR: live inventory missing at {live_path}", file=sys.stderr)
            return 2
        live = json.loads(live_path.read_text(encoding="utf-8"))
    else:
        live = _regenerate_inventory(
            args.cargo_target_dir,
            verify=args.verify and base_sha is None,
        )

    totals = live["totals"]

    # Stage 2: --update-baseline short-circuits the comparison.
    if args.update_baseline:
        return _update_baseline(args, live, totals)

    # Stage 3: compare, base-relative when a base was resolved,
    # baseline fallback otherwise.
    if base_sha is not None:
        return _run_base_relative(args, live, totals, base_sha, base_ref_display)
    return _run_baseline_fallback(args, live, totals)


if __name__ == "__main__":
    sys.exit(main())
