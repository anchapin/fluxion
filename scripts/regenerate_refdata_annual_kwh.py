#!/usr/bin/env python3
"""Recompute the ``annual`` block of the committed EnergyPlus reference data.

Issue #4926
-----------
The ``annual/heating_kwh`` and ``annual/cooling_kwh`` fields of
``refdata/energyplus_reference/*.json`` did not hold kWh.  They held
**kilojoules**: the shipped value was ``sum(hourly.heating_energy) / 1000``
(the hourly series is in joules, so dividing by 1000 yields kJ), while the
field name and the ASHRAE 140 comparison it feeds claim kWh.  Every consumer
that trusts the field name therefore overstates the EnergyPlus reference by
3.6x (1 kWh = 3.6 kJ).

Sanity check on the shipped numbers::

    600_reference.json  annual/heating_kwh = 15 569 079.086712012  (kJ)
                        sum(hourly.heating_energy) / 3.6e6 = 4 324.744 kWh
    620_reference.json  annual/heating_kwh = 16 137 969.849833405  (kJ)
                        sum(hourly.heating_energy) / 3.6e6 = 4 482.769 kWh

The corrected Case-620 heating figure (4.48 MWh) matches the published
EnergyPlus ASHRAE 140 result, which confirms the diagnosis: the *hourly*
series is the trustworthy input and the *annual* fields were mis-scaled.

Why this script exists
----------------------
Nothing else in the repository regenerates the files under
``refdata/energyplus_reference/`` -- the upstream EnergyPlus runs are not
reproducible here -- so this script is the documented regeneration
procedure: it derives every ``annual`` field from the committed hourly
series in the very same file, using the correct unit conversion, so the
/1000 (kJ) mistake cannot be reintroduced by re-running it.

The rewrite is *textual*: only the numbers inside the ``"annual"`` block are
replaced, so every other byte of the (multi-megabyte) reference files --
including their indentation -- is preserved exactly.

Usage::

    python3 scripts/regenerate_refdata_annual_kwh.py            # rewrite in place
    python3 scripts/regenerate_refdata_annual_kwh.py --check    # verify only
    python3 scripts/regenerate_refdata_annual_kwh.py --reference-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterator

#: Joules per kilowatt-hour.  The hourly series are joules, so the annual
#: kWh figure is ``sum(joules) / JOULES_PER_KWH``.
JOULES_PER_KWH = 3_600_000.0

#: The ``annual`` fields this script maintains, mapped to their hourly source.
ANNUAL_FIELDS = {
    "heating_kwh": "heating_energy",
    "cooling_kwh": "cooling_energy",
}

#: Repository root (the parent of ``scripts/``).
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Default location of the committed reference data.
DEFAULT_REFERENCE_DIR = REPO_ROOT / "refdata" / "energyplus_reference"

#: Matches ``"heating_kwh": 123.0`` (any JSON number literal).
_NUMBER_PATTERN = r'(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'


def annual_kwh_for_case(payload: dict[str, Any]) -> dict[str, float]:
    """Return the correct annual kWh values for one case payload.

    ``annual_kwh = sum(hourly joule series) / 3.6e6``.  A case without an
    hourly series (the free-float cases) has an annual total of zero.
    """
    hourly = payload.get("hourly", {}) or {}
    annual: dict[str, float] = {}
    for field, series_name in ANNUAL_FIELDS.items():
        series = hourly.get(series_name) or []
        annual[field] = sum(series) / JOULES_PER_KWH
    return annual


def _iter_case_payloads(data: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(case_id, payload)`` for a per-case file or the aggregate file.

    The aggregate file ``all_cases_reference.json`` maps case ids to payloads;
    the per-case files carry a single payload with a ``case_id`` field.
    """
    if isinstance(data, dict) and "case_id" in data:
        yield str(data["case_id"]), data
        return
    for case_id, payload in data.items():
        yield str(case_id), payload


def _replace_field_values(text: str, field: str, values: list[float]) -> str:
    """Replace the ``field`` numbers in ``text`` with ``values``, in order.

    Only the numeric literal after ``"<field>":`` is rewritten; the rest of
    the document (indentation, key order, the 52 560-entry hourly arrays)
    stays byte-for-byte identical.
    """
    pattern = re.compile(rf'("{re.escape(field)}":\s*){_NUMBER_PATTERN}')
    remaining = list(values)

    def _replace(match: re.Match[str]) -> str:
        if not remaining:
            raise ValueError(f"more '{field}' entries in the file than cases")
        value = remaining.pop(0)
        return f"{match.group(1)}{value!r}"

    new_text, count = pattern.subn(_replace, text)
    if remaining:
        raise ValueError(
            f"fewer '{field}' entries in the file than cases "
            f"({len(remaining)} case(s) unplaced)"
        )
    if count != len(values):
        raise ValueError(f"replaced {count} '{field}' entries, expected {len(values)}")
    return new_text


def regenerate_file(path: Path) -> bool:
    """Rewrite one reference file; return ``True`` when it changed.

    The ``annual`` block is recomputed from the file's own hourly series.
    """
    original_text = path.read_text(encoding="utf-8")
    data = json.loads(original_text)

    case_ids: list[str] = []
    expected: dict[str, list[float]] = {field: [] for field in ANNUAL_FIELDS}
    for case_id, payload in _iter_case_payloads(data):
        case_ids.append(case_id)
        annual = annual_kwh_for_case(payload)
        for field in ANNUAL_FIELDS:
            expected[field].append(annual[field])

    new_text = original_text
    for field in ANNUAL_FIELDS:
        new_text = _replace_field_values(new_text, field, expected[field])

    if new_text == original_text:
        return False

    # Write through a sibling temp file so a failure cannot truncate the
    # committed artifact.
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(new_text, encoding="utf-8")
    os.replace(tmp_path, path)
    return True


def check_file(path: Path) -> list[str]:
    """Return one message per annual field that is not the correct kWh value."""
    data = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for case_id, payload in _iter_case_payloads(data):
        annual = payload.get("annual", {}) or {}
        expected = annual_kwh_for_case(payload)
        for field in ANNUAL_FIELDS:
            actual = annual.get(field)
            wanted = expected[field]
            if actual is None:
                problems.append(f"{path.name}:{case_id}: missing 'annual.{field}'")
                continue
            if abs(float(actual) - wanted) > max(1e-6, 1e-9 * abs(wanted)):
                problems.append(
                    f"{path.name}:{case_id}: 'annual.{field}' = {actual!r} "
                    f"but sum(hourly)/3.6e6 = {wanted!r}"
                )
    return problems


def reference_files(reference_dir: Path) -> list[Path]:
    """Return every committed reference JSON file, sorted by name."""
    return sorted(reference_dir.glob("*.json"))


def main(argv: list[str] | None = None) -> int:
    """Entry point: rewrite (or check) the committed reference data."""
    parser = argparse.ArgumentParser(
        description=(
            "Recompute the annual kWh fields of the committed EnergyPlus "
            "reference data from their hourly joule series (Issue #4926)."
        )
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REFERENCE_DIR,
        help=(
            "directory holding the committed reference JSON files "
            f"(default: {DEFAULT_REFERENCE_DIR})"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report the files that need correction without rewriting them",
    )
    args = parser.parse_args(argv)

    reference_dir: Path = args.reference_dir
    if not reference_dir.is_dir():
        print(f"reference directory not found: {reference_dir}", file=sys.stderr)
        return 2

    files = reference_files(reference_dir)
    if not files:
        print(f"no reference JSON files under {reference_dir}", file=sys.stderr)
        return 2

    if args.check:
        problems: list[str] = []
        for path in files:
            problems.extend(check_file(path))
        if problems:
            print("annual kWh fields out of date (Issue #4926):")
            for problem in problems:
                print(f"  {problem}")
            return 1
        print(
            f"OK: {len(files)} reference file(s) carry annual kWh values "
            "equal to sum(hourly)/3.6e6"
        )
        return 0

    changed: list[str] = []
    for path in files:
        if regenerate_file(path):
            changed.append(path.name)
    if changed:
        print(f"regenerated {len(changed)} reference file(s):")
        for name in changed:
            print(f"  {name}")
    else:
        print(f"all {len(files)} reference file(s) already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
