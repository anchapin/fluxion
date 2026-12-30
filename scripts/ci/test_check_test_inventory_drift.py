"""
Tests for ``scripts/check_test_inventory_drift.py``: Issues #3442, #4910.

Regression guard for the test-inventory drift gate. Mirrors the
``load_script`` + ``tmp_path`` mock pattern used by
``test_check_orphan_modules.py``: the script imports ``REPO_ROOT``
and path constants at module-load time, so each test redirects
those constants (and the base-resolution / counting seams) before
invoking ``main()``.

Since Issue #4910 the gate is base-relative: it counts the live
tree and the merge-base tree and fails only on an unapproved
decrease of the lib or workspace test count. The scenarios:

1. **Clean state** -- the gate exits 0 against the real repo when
   compared against its own HEAD (base counts equal live counts).
2. **Decrease fails** -- a synthetic live inventory below the base
   inventory on lib_tests (or workspace_tests) exits 1.
3. **Growth passes** -- a live inventory above the base exits 0
   with no bookkeeping anywhere (the property #4910 exists for).
4. **Overrides** -- a decrease passes with ``--allow-decrease``
   or with a PR-body override; it still fails when the PR-body
   lookup reports it could not check.
5. **Unresolvable base is a hard error** -- exit 2, never a
   silent fallback.
6. **Baseline fallback** -- with no base indicated, the historical
   baseline-JSON comparison still applies: the drift threshold
   fires on a large delta, a within-tolerance delta passes, and
   the mode-aware AST/verified selection (Issue #3711) holds.
7. **--update-baseline rewrites the file** -- metrics and
   metrics_ast are refreshed, and no pinned ``ratchet`` block is
   written (the constants are gone).
8. **--json output shape** -- both modes emit their documented
   schema, including ``mode`` and ``would_fail``.
9. **Real git plumbing** -- base resolution and worktree counting
   run end to end against a synthetic two-commit repo.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_NAME = "check_test_inventory_drift"
SCRIPT = REPO_ROOT / "scripts" / f"{SCRIPT_NAME}.py"

_GHA_ENV_VARS = (
    "GITHUB_BASE_REF",
    "GITHUB_EVENT_NAME",
    "GITHUB_REF",
    "GITHUB_REPOSITORY",
    "GITHUB_TOKEN",
)


@pytest.fixture
def drift_gate(load_script):
    """Freshly-loaded copy of the drift gate."""
    return load_script(SCRIPT_NAME)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _inventory(lib: int, lib_ignored: int, workspace: int, workspace_ignored: int, binaries: int) -> dict:
    return {
        "schema_version": 1,
        "totals": {
            "lib_tests_root": lib,
            "lib_ignored_root": lib_ignored,
            "workspace_tests": workspace,
            "workspace_ignored": workspace_ignored,
            "test_binaries": binaries,
        },
        "by_crate": {},
    }


def _baseline(lib: int, lib_ignored: int, workspace: int, workspace_ignored: int, binaries: int) -> dict:
    return {
        "schema_version": 1,
        "metrics": {
            "lib_tests": lib,
            "lib_ignored": lib_ignored,
            "workspace_tests": workspace,
            "workspace_ignored": workspace_ignored,
            "test_binaries": binaries,
        },
    }


def _scrub_argv(monkeypatch: pytest.MonkeyPatch, *extra: str) -> None:
    """Reset ``sys.argv`` so the script's argparse doesn't see pytest's CLI."""
    monkeypatch.setattr(sys, "argv", [SCRIPT_NAME, *extra])


def _redirect_paths(
    drift_gate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inventory: dict | None = None,
    baseline: dict | None = None,
) -> tuple[Path, Path]:
    """Point the drift gate's path constants at a synthetic ``tmp_path``
    layout, fake the live regeneration, scrub the GitHub Actions
    environment, and default base resolution to "no base indicated"
    (baseline fallback). Returns ``(inventory_path, baseline_path)``.
    """
    inventory_path = tmp_path / "tests" / "test_inventory.json"
    baseline_path = tmp_path / "tests" / "reference_data" / "test_inventory_baseline.json"
    generator_script = tmp_path / "scripts" / "generate_test_inventory.py"

    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    generator_script.parent.mkdir(parents=True, exist_ok=True)

    if inventory is None:
        inventory = _inventory(100, 1, 250, 5, 10)
    if baseline is None:
        baseline = _baseline(100, 1, 250, 5, 10)
    _write_json(inventory_path, inventory)
    _write_json(baseline_path, baseline)

    monkeypatch.setattr(drift_gate, "DEFAULT_INVENTORY", inventory_path)
    monkeypatch.setattr(drift_gate, "DEFAULT_BASELINE", baseline_path)
    monkeypatch.setattr(drift_gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(drift_gate, "GENERATOR_SCRIPT", generator_script)

    for var in _GHA_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    def _fake_regenerate(cargo_target_dir, verify, root=None):
        return json.loads(inventory_path.read_text(encoding="utf-8"))

    monkeypatch.setattr(drift_gate, "_regenerate_inventory", _fake_regenerate)
    monkeypatch.setattr(
        drift_gate, "_resolve_base_sha", lambda explicit_ref: (None, None)
    )
    return inventory_path, baseline_path


def _use_base(drift_gate, monkeypatch: pytest.MonkeyPatch, base_inventory: dict) -> None:
    """Make base resolution succeed and base counting return ``base_inventory``."""
    monkeypatch.setattr(
        drift_gate, "_resolve_base_sha", lambda explicit_ref: ("a" * 40, None)
    )
    monkeypatch.setattr(
        drift_gate,
        "_count_base_tree",
        lambda base_sha, cargo_target_dir: base_inventory,
    )


# ---------------------------------------------------------------------------
# Test 1: Clean state against the real repo (base-relative vs own HEAD)
# ---------------------------------------------------------------------------


def test_script_exits_zero_on_clean_repo():
    """The drift gate exits 0 against the real repo when the base is
    the repo's own HEAD: base counts equal live counts by
    construction, so any regression in base resolution, worktree
    counting, or the comparison flips this red.
    """
    result = subprocess.run(
        ["python3", str(SCRIPT), "--no-verify", "--base-ref", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"expected exit 0 (no decrease vs own HEAD), got rc={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    assert "mode: base-relative" in result.stdout
    assert "No test-count decreases" in result.stdout


# ---------------------------------------------------------------------------
# Test 2: Base-relative decrease fails
# ---------------------------------------------------------------------------


def test_base_relative_lib_decrease_fails(drift_gate, tmp_path, monkeypatch, capsys):
    """A live lib_tests below the base count exits 1: this is the
    silent-shrink failure mode the gate exists to catch."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(70, 1, 250, 5, 10),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 1, f"expected FAIL (lib decrease), got rc={rc}\noutput:\n{out}"
    assert "lib_tests" in out
    assert "Test-count decreases without an override" in out


def test_base_relative_workspace_decrease_fails(
    drift_gate, tmp_path, monkeypatch, capsys
):
    """A workspace_tests decrease fails even when lib_tests is flat."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(100, 1, 240, 5, 10),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 1, f"expected FAIL (workspace decrease), got rc={rc}\noutput:\n{out}"
    assert "workspace_tests" in out


# ---------------------------------------------------------------------------
# Test 3: Growth passes with no bookkeeping
# ---------------------------------------------------------------------------


def test_base_relative_growth_passes(drift_gate, tmp_path, monkeypatch, capsys):
    """Growth above the base exits 0. Under the pre-#4910 ratchet
    this needed a baseline bump in the same PR; the base-relative
    gate must not ask for one."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(130, 2, 320, 6, 11),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 0, f"expected PASS (growth), got rc={rc}\noutput:\n{out}"
    assert "No test-count decreases" in out


# ---------------------------------------------------------------------------
# Test 4: Overrides
# ---------------------------------------------------------------------------


def test_decrease_allowed_with_flag_override(drift_gate, tmp_path, monkeypatch, capsys):
    """``--allow-decrease "<reason>"`` lets a decrease through and
    the reason is printed for the record."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(70, 1, 250, 5, 10),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    _scrub_argv(
        monkeypatch, "--no-verify", "--allow-decrease", "removed the obsolete suite"
    )

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 0, f"expected PASS (flag override), got rc={rc}\noutput:\n{out}"
    assert "accepted under override" in out
    assert "removed the obsolete suite" in out


def test_decrease_allowed_with_pr_body_override(
    drift_gate, tmp_path, monkeypatch, capsys
):
    """In GitHub Actions, a PR-body override found by
    ``_github_pr_override`` lets a decrease through."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(70, 1, 250, 5, 10),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
    monkeypatch.setattr(
        drift_gate, "_github_pr_override", lambda: ("cleanup approved", None)
    )
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 0, f"expected PASS (PR-body override), got rc={rc}\noutput:\n{out}"
    assert "cleanup approved" in out


def test_decrease_fails_when_pr_override_unchecked(
    drift_gate, tmp_path, monkeypatch, capsys
):
    """When the PR-body lookup reports it could not check (API
    unreachable), the gate treats the PR as having no override:
    the decrease still fails and the note is printed."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(70, 1, 250, 5, 10),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
    monkeypatch.setattr(
        drift_gate,
        "_github_pr_override",
        lambda: (
            None,
            "PR-body override check failed (boom); treating the PR as having no override.",
        ),
    )
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 1, f"expected FAIL (override unchecked), got rc={rc}\noutput:\n{out}"
    assert "PR-body override check failed" in out


# ---------------------------------------------------------------------------
# Test 5: Unresolvable base is a hard error
# ---------------------------------------------------------------------------


def test_unresolvable_base_is_hard_error(drift_gate, tmp_path, monkeypatch, capsys):
    """A base that was indicated but cannot be resolved exits 2
    instead of silently falling back to the baseline comparison."""
    _redirect_paths(drift_gate, tmp_path, monkeypatch)
    monkeypatch.setattr(
        drift_gate,
        "_resolve_base_sha",
        lambda explicit_ref: (None, "could not resolve a base commit"),
    )
    _scrub_argv(monkeypatch, "--no-verify", "--base-ref", "origin/develop")

    rc = drift_gate.main()
    err = capsys.readouterr().err

    assert rc == 2, f"expected exit 2 (unresolvable base), got rc={rc}"
    assert "could not resolve a base commit" in err


# ---------------------------------------------------------------------------
# Test 6: Baseline fallback (no base indicated)
# ---------------------------------------------------------------------------


def test_fallback_drift_threshold_fires(drift_gate, tmp_path, monkeypatch, capsys):
    """Fallback mode: a live lib_tests 30 below the baseline (beyond
    both the 5% and the 25-test tolerances) trips the drift
    threshold, exit 1."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(70, 1, 250, 5, 10),
        baseline=_baseline(100, 1, 250, 5, 10),
    )
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 1, f"expected FAIL (drift threshold), got rc={rc}\noutput:\n{out}"
    assert "baseline fallback" in out
    assert "Drift-threshold violations" in out
    assert "lib_tests" in out


def test_fallback_within_tolerance_passes(drift_gate, tmp_path, monkeypatch, capsys):
    """Fallback mode: a small shrink inside both tolerances passes.
    (The fallback is the local-only path; the binding no-decrease
    rule lives in the base-relative mode.)"""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(96, 1, 250, 5, 10),
        baseline=_baseline(100, 1, 250, 5, 10),
    )
    _scrub_argv(monkeypatch, "--no-verify")

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 0, f"expected PASS (within tolerance), got rc={rc}\noutput:\n{out}"
    assert "No drift-threshold violations" in out


def test_fallback_mode_aware_baseline_selection(
    drift_gate, tmp_path, monkeypatch, capsys
):
    """Fallback mode keeps the Issue #3711 like-for-like selection:
    AST live counts compare against ``metrics_ast``; verified live
    counts compare against ``metrics``; a mismatched pairing against
    a legacy single-dict baseline still fails."""
    baseline = {
        "schema_version": 1,
        "metrics": {
            "lib_tests": 3774,
            "lib_ignored": 6,
            "workspace_tests": 7859,
            "workspace_ignored": 133,
            "test_binaries": 10,
        },
        "metrics_ast": {
            "lib_tests": 4107,
            "lib_ignored": 9,
            "workspace_tests": 8534,
            "workspace_ignored": 119,
            "test_binaries": 10,
        },
    }
    ast_inventory = _inventory(4107, 9, 8534, 119, 10)
    verified_inventory = _inventory(3774, 6, 7859, 133, 10)
    verified_inventory["verify"] = {
        "matched": True,
        "lib_tests": 3774,
        "lib_ignored": 6,
        "workspace_tests": 7859,
        "workspace_ignored": 133,
    }
    inventory_path, baseline_path = _redirect_paths(
        drift_gate, tmp_path, monkeypatch, inventory=ast_inventory, baseline=baseline
    )

    # 1) AST live counts must compare against ``metrics_ast``.
    _scrub_argv(monkeypatch, "--no-verify")
    rc = drift_gate.main()
    assert rc == 0, "AST live counts must compare against metrics_ast"

    # 2) Verified live counts must compare against ``metrics``.
    inventory_path.write_text(json.dumps(verified_inventory), encoding="utf-8")
    _scrub_argv(monkeypatch)
    rc = drift_gate.main()
    assert rc == 0, "verified live counts must compare against metrics"

    # 3) Cross-mode comparison still fails: AST live counts against
    #    a metrics-only baseline trip the drift threshold.
    stripped_baseline = {k: v for k, v in baseline.items() if k != "metrics_ast"}
    baseline_path.write_text(json.dumps(stripped_baseline), encoding="utf-8")
    inventory_path.write_text(json.dumps(ast_inventory), encoding="utf-8")
    _scrub_argv(monkeypatch, "--no-verify")
    rc = drift_gate.main()
    assert rc == 1, "legacy single-dict baselines must keep prior behavior"
    assert "Drift-threshold violations" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Test 7: --update-baseline rewrites the file (new shape, no ratchet)
# ---------------------------------------------------------------------------


def test_update_baseline_rewrites_file(drift_gate, tmp_path, monkeypatch):
    """The ``--update-baseline`` path rewrites the local fallback
    baseline to match the live inventory, with a new ``captured_at``
    timestamp and NO ``ratchet`` block: the pinned constants the
    block used to mirror no longer exist (Issue #4910)."""
    _inventory_path, baseline_path = _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(99, 2, 198, 3, 7),
        baseline=_baseline(100, 1, 200, 5, 10),
    )
    monkeypatch.setattr(sys, "argv", [SCRIPT_NAME, "--update-baseline", "--no-verify"])

    rc = drift_gate.main()
    assert rc == 0, "expected --update-baseline to exit 0"

    assert baseline_path.exists(), "expected baseline file to be written"
    updated = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert updated["metrics"]["lib_tests"] == 99
    assert updated["metrics"]["lib_ignored"] == 2
    assert updated["metrics"]["workspace_tests"] == 198
    assert updated["metrics"]["workspace_ignored"] == 3
    assert updated["metrics"]["test_binaries"] == 7
    assert "captured_at" in updated
    assert "ratchet" not in updated


def test_update_baseline_records_ast_metrics_from_verified_inventory(
    drift_gate, tmp_path, monkeypatch
):
    """``--update-baseline`` on a cargo-verified inventory records
    BOTH the verified ``metrics`` and the AST-derived
    ``metrics_ast`` snapshot (Issue #3711), so the ``--no-verify``
    fallback stays like-for-like."""
    inventory = {
        "schema_version": 1,
        "totals": {
            "lib_tests_root": 3774,
            "lib_ignored_root": 6,
            "workspace_tests": 7859,
            "workspace_ignored": 133,
            "test_binaries": 309,
            "workspace_lib_tests": 5202,
            "workspace_lib_ignored": 21,
            "workspace_integration_tests": 3332,
            "workspace_integration_ignored": 98,
        },
        "by_crate": {
            "fluxion": {"lib_tests": 4107, "lib_ignored": 9, "test_binaries": 295}
        },
        "verify": {"matched": True},
    }
    inventory_path, baseline_path = _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=inventory,
        baseline=_baseline(4314, 9, 8683, 121, 309),
    )
    monkeypatch.setattr(sys, "argv", [SCRIPT_NAME, "--update-baseline"])

    rc = drift_gate.main()
    assert rc == 0, "expected --update-baseline to exit 0"

    updated = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert updated["metrics"]["workspace_ignored"] == 133
    assert updated["metrics_ast"]["workspace_ignored"] == 119
    assert updated["metrics_ast"]["workspace_tests"] == 8534
    assert updated["metrics_ast"]["lib_tests"] == 4107
    assert updated["metrics_ast"]["lib_ignored"] == 9
    assert updated["metrics_ast"]["test_binaries"] == 309
    assert "ratchet" not in updated
    assert inventory_path.exists()


# ---------------------------------------------------------------------------
# Test 8: --json output shape in both modes
# ---------------------------------------------------------------------------


def test_json_output_shape_base_relative(drift_gate, tmp_path, monkeypatch, capsys):
    """Base-relative JSON mode emits ``mode``, ``base_sha``,
    ``decreases`` and ``would_fail``."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(100, 1, 250, 5, 10),
    )
    _use_base(drift_gate, monkeypatch, _inventory(100, 1, 250, 5, 10))
    monkeypatch.setattr(sys, "argv", [SCRIPT_NAME, "--no-verify", "--json"])

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 0
    payload = json.loads(out)
    assert payload["mode"] == "base-relative"
    assert payload["base_sha"] == "a" * 40
    assert payload["base_metrics"]["lib_tests"] == 100
    assert payload["decreases"] == []
    assert payload["override"] is None
    assert payload["would_fail"] is False


def test_json_output_shape_fallback(drift_gate, tmp_path, monkeypatch, capsys):
    """Fallback JSON mode emits ``mode``, ``drift_violations`` and
    ``would_fail``."""
    _redirect_paths(
        drift_gate,
        tmp_path,
        monkeypatch,
        inventory=_inventory(100, 1, 250, 5, 10),
        baseline=_baseline(100, 1, 250, 5, 10),
    )
    monkeypatch.setattr(sys, "argv", [SCRIPT_NAME, "--no-verify", "--json"])

    rc = drift_gate.main()
    out = capsys.readouterr().out

    assert rc == 0
    payload = json.loads(out)
    assert payload["mode"] == "baseline-fallback"
    assert payload["drift_violations"] == []
    assert payload["baseline_metrics"]["lib_tests"] == 100
    assert payload["would_fail"] is False


# ---------------------------------------------------------------------------
# Test 9: Real git plumbing (base resolution + worktree counting)
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr}"
    return proc.stdout


@pytest.mark.skipif(
    not os.environ.get("PATH") or subprocess.run(
        ["git", "--version"], capture_output=True, check=False
    ).returncode != 0,
    reason="git is required for this test",
)
def test_real_git_base_resolution_and_worktree_counting(
    drift_gate, tmp_path, monkeypatch, capsys
):
    """End to end against a synthetic two-commit repo: HEAD removes
    one ``#[test]`` relative to HEAD~1. The real ``_resolve_base_sha``
    and ``_count_base_tree`` (real ``git worktree add``) must drive
    the gate to FAIL, and to PASS once ``--allow-decrease`` is given.

    Only the generator itself is faked (a ``#[test]`` counter keyed
    by tree root), because the synthetic repo has no Rust workspace
    for the real generator to scan.
    """
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "drift-test")
    (repo / "src" / "lib.rs").write_text(
        "#[test]\nfn a() {}\n#[test]\nfn b() {}\n#[test]\nfn c() {}\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "three tests")
    (repo / "src" / "lib.rs").write_text(
        "#[test]\nfn a() {}\n#[test]\nfn b() {}\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "remove one test")

    monkeypatch.setattr(drift_gate, "REPO_ROOT", repo)
    # The argparse help strings render the default paths relative to
    # REPO_ROOT, so they must live under the synthetic repo too.
    monkeypatch.setattr(
        drift_gate, "DEFAULT_INVENTORY", repo / "tests" / "test_inventory.json"
    )
    monkeypatch.setattr(
        drift_gate,
        "DEFAULT_BASELINE",
        repo / "tests" / "reference_data" / "test_inventory_baseline.json",
    )
    for var in _GHA_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    def _counting_regenerate(cargo_target_dir, verify, root=None):
        tree = root if root is not None else repo
        count = 0
        for rs_file in tree.rglob("*.rs"):
            count += rs_file.read_text(encoding="utf-8").count("#[test]")
        return _inventory(count, 0, count, 0, 1)

    monkeypatch.setattr(drift_gate, "_regenerate_inventory", _counting_regenerate)

    _scrub_argv(monkeypatch, "--no-verify", "--base-ref", "HEAD~1")
    rc = drift_gate.main()
    out = capsys.readouterr().out
    assert rc == 1, f"expected FAIL (3 base vs 2 live), got rc={rc}\noutput:\n{out}"
    assert "lib_tests: base=3, live=2" in out

    _scrub_argv(
        monkeypatch,
        "--no-verify",
        "--base-ref",
        "HEAD~1",
        "--allow-decrease",
        "intentional removal",
    )
    rc = drift_gate.main()
    out = capsys.readouterr().out
    assert rc == 0, f"expected PASS (override), got rc={rc}\noutput:\n{out}"
    assert "intentional removal" in out

    # The temporary base worktree must have been removed again.
    worktrees = _git(repo, "worktree", "list", "--porcelain")
    assert worktrees.count("worktree ") == 1
