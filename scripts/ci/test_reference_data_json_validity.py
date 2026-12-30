"""Strict-JSON validity guard for the committed EnergyPlus reference data.

Issue #4927: ``refdata/energyplus_reference/610_reference.json`` shipped with
a stray ``( `` token inside the ``hourly.cooling_energy`` array (line 56765,
element 4196), which made the whole file invalid JSON.  Every strict parser
(the stdlib ``json`` module, ``serde_json``, ``jq``) rejected the file, so the
Case-610 hourly series were unreadable.

Nothing in this repository regenerates the files under
``refdata/energyplus_reference/`` from an EnergyPlus run -- they are
committed artifacts, and ``scripts/regenerate_refdata_annual_kwh.py`` is the
documented regeneration procedure for their ``annual`` block -- so this
module is the guard that keeps them parseable and self-consistent:

* ``test_committed_reference_json_files_parse`` parses **every** committed
  reference JSON file with the strict stdlib parser.  This is the regression
  Issue #4927 needs: the pre-fix ``610_reference.json`` fails it.
* ``test_hourly_series_keep_expected_length`` pins the hourly series lengths
  (52 560 entries -- the ASHRAE 140 hourly series the issue quotes) so a
  truncated or padded array is caught as well.
* ``test_case_610_matches_aggregate_reference`` cross-checks the per-case file
  against the clean twin stored in ``all_cases_reference.json``.
* ``test_stray_token_corruption_is_detected`` replays the exact pre-fix
  corruption on a scratch copy and asserts the guard reports it, so the guard
  cannot pass vacuously.
* ``test_annual_kwh_matches_hourly_joule_series`` (Issue #4926) pins the
  unit contract of the ``annual`` block: ``annual.heating_kwh`` and
  ``annual.cooling_kwh`` must equal ``sum(hourly series) / 3.6e6`` -- the
  hourly series are joules, so the annual figures must be kWh.  The shipped
  files held kilojoules (``sum / 1000``) under a ``_kwh`` field name, which
  overstated the EnergyPlus reference by 3.6x for every consumer that
  trusted the name.

The tests live under ``scripts/ci/`` because that is this repository's home
for repository-data validation: the ``scripts-test-suite`` CI gate
(``.github/ci-gates.yaml`` -> ``scripts/run_scripts_tests.py``) already runs
``pytest scripts/`` on every build, so the guard needs no workflow change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: The stray token Issue #4927 removed from ``610_reference.json`` (the
#: pre-fix line 56765 of the ``hourly.cooling_energy`` array).
STRAY_TOKEN_LINE = "   (  0.0,"
CLEAN_TOKEN_LINE = "      0.0,"

#: One ASHRAE 140 hourly series in these files spans 52 560 entries.
EXPECTED_SERIES_LENGTH = 52_560

#: The series every non-free-float case populates.
CORE_SERIES = ("heating_energy", "cooling_energy", "hours")

#: Joules per kilowatt-hour (Issue #4926).  The hourly series of these files
#: are joules, so the annual kWh figures are ``sum(joules) / 3_600_000``.
JOULES_PER_KWH = 3_600_000.0

#: The ``annual`` fields and the hourly series each one is derived from.
ANNUAL_FIELDS = (
    ("heating_kwh", "heating_energy"),
    ("cooling_kwh", "cooling_energy"),
)

#: Tolerance of the annual-vs-hourly comparison (Issue #4926).  The guard
#: compares values that are written from the very same float sum, so the
#: deviation is a rounding artefact only: 1e-9 relative (about 4e-6 kWh for
#: a 4 000 kWh case) with a 1e-6 kWh absolute floor for the zero cases.
ANNUAL_TOLERANCE_REL = 1e-9
ANNUAL_TOLERANCE_ABS = 1e-6

#: The reference files that must exist.  A missing file would make the parse
#: guard pass vacuously, so the inventory is pinned explicitly.
EXPECTED_FILES = (
    "600FF_reference.json",
    "600_reference.json",
    "610_reference.json",
    "620_reference.json",
    "630_reference.json",
    "640_reference.json",
    "650_reference.json",
    "900FF_reference.json",
    "900_reference.json",
    "910_reference.json",
    "920_reference.json",
    "930_reference.json",
    "940_reference.json",
    "950_reference.json",
    "all_cases_reference.json",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reference_dir(repo_root: Path) -> Path:
    """Return the committed EnergyPlus reference directory."""
    return repo_root / "refdata" / "energyplus_reference"


def _reference_files(repo_root: Path) -> list[Path]:
    """Return every committed reference JSON file, sorted by name."""
    return sorted(_reference_dir(repo_root).glob("*.json"))


def _parse_errors(paths: list[Path]) -> list[str]:
    """Return one message per file the strict JSON parser rejects.

    ``json.load`` is the reference strict parser: it accepts the whole file
    or raises (``JSONDecodeError`` is a ``ValueError``).  This mirrors what
    ``serde_json`` does on the Rust side of the repository.
    """
    errors: list[str] = []
    for path in paths:
        try:
            with path.open(encoding="utf-8") as handle:
                json.load(handle)
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
    return errors


def _case_payloads(path: Path) -> dict[str, dict]:
    """Return ``{case_id: payload}`` for a per-case file or the aggregate file."""
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if "case_id" in data:
        # Per-case file: {"case_id": ..., "hourly": {...}, "annual": {...}}
        return {data["case_id"]: data}
    # Aggregate file: {"600": {...}, "610": {...}, ...}
    return {payload["case_id"]: payload for payload in data.values()}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_reference_file_inventory_is_complete(repo_root: Path) -> None:
    """Every expected reference file is committed (no vacuous parse pass)."""
    names = {path.name for path in _reference_files(repo_root)}
    missing = sorted(set(EXPECTED_FILES) - names)
    assert not missing, f"missing reference files: {missing}"


def test_committed_reference_json_files_parse(repo_root: Path) -> None:
    """Issue #4927: every committed reference JSON file must parse strictly.

    The pre-fix ``610_reference.json`` fails this test with
    ``JSONDecodeError: Expecting value: line 56765 column 4``.
    """
    files = _reference_files(repo_root)
    assert files, "no reference JSON files found under refdata/energyplus_reference/"
    errors = _parse_errors(files)
    assert not errors, (
        "invalid JSON under refdata/energyplus_reference/:\n" + "\n".join(errors)
    )


def test_hourly_series_keep_expected_length(repo_root: Path) -> None:
    """The three core hourly series stay aligned and full-year sized."""
    problems: list[str] = []
    for path in _reference_files(repo_root):
        for case_id, payload in _case_payloads(path).items():
            hourly = payload.get("hourly", {})
            lengths = {name: len(hourly.get(name, [])) for name in CORE_SERIES}
            if len(set(lengths.values())) != 1:
                problems.append(
                    f"{path.name}:{case_id}: core series lengths differ: {lengths}"
                )
                continue
            common = next(iter(lengths.values()))
            if not case_id.endswith("FF") and common != EXPECTED_SERIES_LENGTH:
                problems.append(
                    f"{path.name}:{case_id}: core series length {common} "
                    f"!= {EXPECTED_SERIES_LENGTH}"
                )
    assert not problems, "\n".join(problems)


def test_case_610_hourly_series_are_complete(repo_root: Path) -> None:
    """Issue #4927: the repaired file keeps its 52 560-entry hourly series."""
    path = _reference_dir(repo_root) / "610_reference.json"
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    hourly = payload["hourly"]
    for name in CORE_SERIES:
        assert len(hourly[name]) == EXPECTED_SERIES_LENGTH, name


def test_case_610_matches_aggregate_reference(repo_root: Path) -> None:
    """The aggregate file holds the clean twin of the repaired case-610 data.

    ``all_cases_reference.json`` shipped without the stray token, so it is
    the ground truth for the per-case file: the repair must restore exactly
    the same series and annual totals.
    """
    per_case_path = _reference_dir(repo_root) / "610_reference.json"
    aggregate_path = _reference_dir(repo_root) / "all_cases_reference.json"
    with per_case_path.open(encoding="utf-8") as handle:
        per_case = json.load(handle)
    with aggregate_path.open(encoding="utf-8") as handle:
        aggregate = json.load(handle)
    assert aggregate["610"]["hourly"] == per_case["hourly"]
    assert aggregate["610"]["annual"] == per_case["annual"]


def test_annual_kwh_matches_hourly_joule_series(repo_root: Path) -> None:
    """Issue #4926: the ``annual`` block holds kWh, not kilojoules.

    The hourly series of these files are joules, so the annual totals are
    ``sum(hourly series) / 3.6e6`` kWh.  The shipped files carried
    ``sum(hourly series) / 1000`` -- kilojoules -- under a ``_kwh`` field
    name, overstating the EnergyPlus reference by 3.6x for every consumer
    that trusts the name (Case 600 heating read 15 569 079 "kWh" instead of
    4 324.744 kWh).

    Every committed case file is checked, including the aggregate file
    ``all_cases_reference.json``, which carries the same fields for all 14
    cases.  ``scripts/regenerate_refdata_annual_kwh.py`` is the procedure
    that produces the corrected values.
    """
    files = _reference_files(repo_root)
    assert files, "no reference JSON files found under refdata/energyplus_reference/"

    problems: list[str] = []
    for path in files:
        for case_id, payload in _case_payloads(path).items():
            hourly = payload.get("hourly", {})
            annual = payload.get("annual", {})
            for field, series_name in ANNUAL_FIELDS:
                expected = sum(hourly.get(series_name, [])) / JOULES_PER_KWH
                actual = annual.get(field)
                if actual is None:
                    problems.append(f"{path.name}:{case_id}: missing 'annual.{field}'")
                    continue
                tolerance = max(
                    ANNUAL_TOLERANCE_ABS, ANNUAL_TOLERANCE_REL * abs(expected)
                )
                if abs(float(actual) - expected) > tolerance:
                    problems.append(
                        f"{path.name}:{case_id}: 'annual.{field}' = {actual!r} "
                        f"!= sum(hourly.{series_name}) / 3.6e6 = {expected!r} "
                        f"(tolerance {tolerance:g} kWh)"
                    )
    assert not problems, "\n".join(problems)


def test_stray_token_corruption_is_detected(repo_root: Path, tmp_path: Path) -> None:
    """Replay the pre-fix corruption and assert the guard reports it.

    The scratch copy is byte-identical to the committed file except for the
    one stray token, so a regression that re-introduces the token fails this
    test even if the committed file is repaired again.
    """
    source = _reference_dir(repo_root) / "610_reference.json"
    text = source.read_text(encoding="utf-8")
    assert STRAY_TOKEN_LINE not in text, "stray token still present in committed file"
    assert CLEAN_TOKEN_LINE in text, "clean series line not found in committed file"

    corrupted = text.replace(CLEAN_TOKEN_LINE, STRAY_TOKEN_LINE, 1)
    assert corrupted != text, "failed to plant the stray token"
    target = tmp_path / "610_reference.json"
    target.write_text(corrupted, encoding="utf-8")

    errors = _parse_errors([target])
    assert errors, "the guard failed to report the pre-fix corruption"
    assert "JSONDecodeError" in errors[0], errors[0]


@pytest.mark.parametrize("filename", EXPECTED_FILES)
def test_each_reference_file_parses_individually(
    repo_root: Path, filename: str
) -> None:
    """Each reference file parses on its own, so one bad file cannot hide."""
    path = _reference_dir(repo_root) / filename
    assert path.is_file(), f"{filename} is missing"
    errors = _parse_errors([path])
    assert not errors, "\n".join(errors)
