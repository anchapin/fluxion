# BIMCraft external-author IFC fixture corpus

Issue #4875, Phase 1. This corpus pins IFC4 files written by an
external author (BIMCraft) against Fluxion's IFC importer, so the
importer findings from Phase 0 (#4876, #4877, #4878, #4879, #4880)
land as visible golden diffs when they are fixed.

Fluxion's other IFC fixtures (`../sample.ifc`, `../residential.ifc`,
`../commercial.ifc`) are self-authored, and the #2309 lossless-field
contract is exercised as writer-to-reader round trips. A shared blind
spot in Fluxion's own writer and reader passes every round-trip test.
These files exist to break that symmetry: they are the first
externally authored IFC files scored against the importer.

## Provenance

- Author tool: BIMCraft `bimcraft-cli` 0.12.0 (official release
  binary, verified against the release SHA256SUMS).
- Source pin: IPedrax/BIMCraft at commit
  `f902289cc037272254b51b834d9f81f97192520b` (2026-11-26).
  Repository: https://github.com/IPedrax/BIMCraft
  License of the tool: MIT OR Apache-2.0. The sample house is
  BIMCraft's own built-in sample.
- Validation: all three exports pass IfcOpenShell 0.9.0 validation
  with zero errors (verified in Phase 0 of #4875).
- Project length unit in all three files: millimetre. That is the
  common real-world case, and the case Fluxion's self-authored
  fixtures (metre-authored) never exercise; see #4876.
- SHA-256 of the committed fixtures:
  - `house.ifc`: `bdfeaeb9841a063fcdaa7e5bbd7d36d1eaa549d145806673f12b01f4d1b8bff8`
  - `variantA.ifc`: `1672aad719e3a46f097952d1a0b8efe71ad07909fa9fe73c3cf2aa051106b82a`
  - `variantB.ifc`: `dca942d75604ff139ae52dfde1a370ed20edc5cd41f69a8284965c0640f0dbfb`

## Fixtures

| File | What it is |
|---|---|
| `house.ifc` | The built-in BIMCraft sample house, unmodified. 10.0 x 7.0 m plan, 2 storeys, 4 spaces (Living, Kitchen, Bedroom, Study, all on Level 1), 7 walls, 1 slab, 1 roof, 4 doors, 5 windows, all openings hosted. Exterior walls share a 4-layer set (Brick 100 / Insulation 50 / Concrete block 140 / Plaster 10, mm). Interior walls, slab and roof carry no layer-set material association. |
| `variantA.ifc` | Sample house plus one `move` command: the interior divider wall at x = 6000 mm moved by [+500, 0] mm. Gross areas become Living 26.0, Kitchen 19.5, Bedroom 12.25, Study 12.25 m2. |
| `variantB.ifc` | Sample house plus one `move` command: the interior wall at y = 4000 mm (west side) moved by [0, -500] mm. Gross areas become Living 21.0, Kitchen 21.0, Bedroom 14.0, Study 14.0 m2. |

## Golden records

Each fixture has a `<name>.golden.json` with two clearly separated
layers:

- `ground_truth`: the correct values for the building, verified in
  Phase 0 against the BIMCraft model itself (areas cross-checked in
  the IFC `Qto_SpaceBaseQuantities`).
- `current_importer_output`: what `import_ifc` produces today,
  pinned as a regression record. This layer is NOT a spec. Every
  value that disagrees with `ground_truth` is annotated in the JSON
  with the issue tracking its fix:

  | Known-wrong pin | Issue |
  |---|---|
  | Layer thicknesses are raw file values (mm) treated as metres, 1000x too large | #4876 |
  | Zone areas hardcoded to 24.0 m2 each; total 96.0 instead of 70.0; `number_of_floors` equals the zone count | #4877 |
  | Windows and doors parsed but absent from the schema; a default window spec appears on the roof and floor constructions | #4878 |
  | Roof and floor constructions silently substituted with `SurfaceConstruction::default()`; one shared wall construction for exterior and interior walls; `interzone` null | #4879 |
  | Zone names are `IfcSpace.Name` (room numbers "1".."4"); human names in `LongName` are not read | #4880 |

The integration tests in `tests/all_tests/ifc_import_tests.rs`
(`bimcraft_*`) assert (a) parser-level counts equal `ground_truth`,
and (b) mapper output equals `current_importer_output`. When a fix
for one of the issues above lands, test (b) fails, and the golden
layer is updated in the same PR as the fix. That diff is the visible
record of the behaviour change.

## Regeneration recipe

With the pinned BIMCraft release binary (v0.12.0):

```bash
CLI=/path/to/bimcraft-cli   # bimcraft-cli 0.12.0

# Base sample house
$CLI run --sample --save house.bimc --save house.ifc

# Variant A: move the interior divider wall (element id 100011 in the
# sample) by [+500, 0] mm
$CLI run house.bimc --cmd 'move {"ids": [100011], "by": [500, 0]}' \
    --save variantA.bimc --save variantA.ifc

# Variant B: move the west interior wall (element id 100012) by
# [0, -500] mm
$CLI run house.bimc --cmd 'move {"ids": [100012], "by": [0, -500]}' \
    --save variantB.bimc --save variantB.ifc
```

Element ids are those of the built-in sample at the pinned version.
After regenerating, re-verify the SHA-256 sums above (a different
BIMCraft version will produce different files; if the pin is ever
moved, update this README, the hashes, and the golden ground truth
together), and re-validate with IfcOpenShell before updating any
golden record.
