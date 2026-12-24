# Phase 0 Spike Report: Thermal Graphs Audit (Issue #4901)

> **Summary 1/7:** Phase 0 audit of current `develop` for the two-layer thermal-graph model in pointer issue #4900 (canonical physical graph compiled to a computational Air/Surface/Mass graph).
> **Summary 2/7:** Verdict: **Monitor**. The canonical physical graph layer is genuinely missing, but the computational layer already exists in substance, including a typed topology graph used for introspection export and lint.
> **Summary 3/7:** The #4695 premise holds for the default build: production conduction is lumped RC (5R1C default, 9R4C for high-mass), with finite-difference and CTF paths opt-in only.
> **Summary 4/7:** No canonical input type stores boundary conditions or matched-surface adjacency as data; adjacency is discarded at import, derived geometrically for case specs, or reduced to a dense solver matrix.
> **Summary 5/7:** No matched-surface or non-manifold validation exists at the input layer; graph validation exists only on the derived topology export (including an inter-zone reciprocity rule).
> **Summary 6/7:** The topology graph is an introspection export, not a solver path: nothing in the solver consumes it, and its only builder is the ASHRAE 140 `CaseSpec` bridge.
> **Summary 7/7:** Docs-only change: no production code, physics, schema, or tests touched. The doc-inventory regeneration this file requires is noted in section 8, per the spike brief.

- Issue: #4901 (Phase 0 investigation spike), pointer: #4900
- Branch: `spike/4901-thermal-graph-phase0`
- Base: `origin/develop` at `c075762ef10f05399819519a2e3a3c18ce6a75b1`
- Method: static, read-only source audit. No cargo build or test suite was run; every load-bearing claim below cites a file and symbol on the audited base. A mid-audit correction is recorded in section 7: an early pass missed the topology subsystem (Issues #3963 to #3966), and sections 4 and 5 reflect the corrected, complete picture.

## 1. Verdict

**Monitor**, per the pre-registered rules in #4901.

- Not Go: no concrete consumer (importer, validator, or ML feature builder) was found that is measurably worse off today because the canonical physical graph is missing. The one graph-shaped consumer that exists, the topology introspection export, is already served by a purpose-built bridge from `CaseSpec`.
- Not No-go: the layer-1 gap is real and structural. The canonical schema cannot represent a boundary condition or a matched surface at all, importers throw adjacency away, and matched-surface correctness is validated nowhere at the input layer. If a consumer appears (an importer that must preserve matched surfaces, or an ML feature builder over building topology), the gap becomes load-bearing immediately.

Revisit triggers are listed in section 6.

## 2. Premise check: #4695 (production conduction is lumped RC, not finite-difference)

The premise **holds for the default build**, with three qualifications.

Evidence:

- The default thermal selector is `ZoneSolverKind::FiveROneC` in the default build (`src/sim/thermal_selector.rs`, `ThermalSelector::default()`; ADR-0017 posture also documented in the repo `AGENTS.md`: explicit legacy `FiveROneC` default with the feature off, `Gauge` with `--features gauge-solver` on, and an explicit `Gauge` selector without the feature panics loudly rather than falling through).
- High-mass specs auto-promote from 5R1C to 9R4C inside assembly (`src/sim/thermal_model_core/mod.rs:2780`, "Auto-promote HighMass construction from 5R1C to 9R4C for accuracy").
- Finite-difference and CTF conduction are opt-in: `ConductionBackend` (see `src/sim/thermal_model_data/conduction_backend.rs` and the dispatch state in `src/sim/thermal_model_physics/dispatch_state.rs`) defaults to disabled, FD is wired only through `enable_fd(...)` and CTF only through `enable_ctf(...)`; nothing in the default assembly path calls either.
- `MultiNodeSolver` (`src/physics/multi_node_solver/mod.rs:3`) describes itself as a "Multi-node thermal network solver using backward Euler finite difference". That is finite difference in **time** (the integration scheme), not a spatial FD mesh; the spatial model is a lumped node network. The wording is a naming trap, not a counterexample.
- Per-surface FD does exist in the feature-gated gauge path (`PerSurfaceConductionSolver`, `fluxion-core/src/per_surface_conduction.rs`), and the gauge solver is the ADR-0017 DAE-path prototype. Neither is the default build.

## 3. Layer 1 audit: the canonical physical graph (zones, boundaries, surfaces)

### 3.1 How the physical model is represented today

The canonical input schema is `src/api/schema.rs`:

- `ZoneGeometry` (`src/api/schema.rs:192`): aggregate scalars only (floor area, volume, height, total wall/window/door areas, orientation, infiltration). No per-surface list, no adjacency.
- `SurfaceSpec` (`src/api/schema.rs:374`): `name`, `kind` (`SurfaceKind`), `area_m2`, `u_value`, optional construction reference. **There is no boundary-condition field and no adjacent-zone or adjacent-surface field.** A surface in the canonical schema cannot say what is on its other side.
- `ConstructionSet` (`src/api/schema.rs:487`): constructions keyed by kind (`exterior_wall`, `roof`, `floor`, `window`, ...), plus one aggregate `interzone: Option<Construction>` scalar bucket for everything between zones. Inter-zone construction is a category, not a per-surface relation.

Boundary conditions are conventions and providers, not graph vertices:

- Outside: implied by surface kind. The IDF exporter derives the boundary string from the kind at export time (`src/io/idf/export.rs:1467`, mapping kinds to `"Outdoors"` / `"Ground"`), which proves the information is reconstructed from convention rather than stored.
- Ground: a temperature provider, not a node. `GroundTemperature` is a trait in `src/sim/boundary.rs:86` with implementations such as `ConstantGroundTemperature` and `SinusoidalGroundTemperature`. In the topology bridge (section 4), ground appears only as attributes on an exterior surface node (`ground_coupled`, `ground_temperature_c`; `src/validation/topology_bridge.rs:253`).

### 3.2 Adjacency: discarded, derived, or matricized, never stored as edges

- **IDF import discards it.** The EnergyPlus `BuildingSurface:Detailed` object carries an outside-boundary-condition field and an outside-boundary-condition object (the matched surface name). Fluxion's IDF types do not model that field at all, and the converter returns an empty surface list: `src/io/idf/convert.rs:467`, `surfaces: Vec::new()`. Matched-surface information present in the source file is dropped on the floor.
- **Other importers carry it as inert strings.** OpenStudio types have `Surface::outside_boundary_condition: String` and `Space::surfaces` (`src/interop/osm/types.rs:69` and `:137`); gbXML has `Surface::surface_type` and `adjacent_space_id: Vec<String>` (`src/interop/gbxml/types.rs:111` and `:124`). These fields are parsed and re-exported but never become typed edges in a canonical model, and the schema path (section 3.1) does not consume them.
- **Case specs derive it geometrically.** ASHRAE case specs store zone positions (`ZoneOrigin`, `fluxion-core/src/ashrae_cases.rs:1307`) and compute shared areas from box overlap at runtime: `exterior_wall_areas_by_zone` (`:1357`) and `partition_wall_area_by_zone` (`:1422`). Adjacency exists only as derived areas for known box geometries.
- **The solver form is a dense matrix.** `MultiZoneAirflowNetwork::from_adjacency_pairs` (`src/sim/multi_zone_network.rs:315`) takes `(from, to, flow)` pairs and immediately reduces them to a dense `Vec<Vec<f64>>` conductance matrix (`conductance_matrix`, `:328`). The graph exists for one function call, then becomes linear algebra.
- **One typed coupling list exists in a feature-gated path.** `ZoneCoupling { from_zone, to_zone, conductance }` in a `Vec<ZoneCoupling>` (`src/physics/gauge_zone_solver.rs:105`), consumed by `GaugeZoneSolver::with_couplings` (`:176`). This is the closest thing to a stored edge list in production code, and it is zone-level, scalar-conductance only, and behind the `gauge-solver` feature.

### 3.3 Validation of adjacency

There is **no matched-surface validation and no non-manifold check anywhere in the workspace** (full-workspace grep for matched-surface and non-manifold terminology: zero hits). Nothing checks that two zones claiming a shared surface agree on area, construction, or orientation, because at the canonical layer there is no shared-surface claim to check. Graph-level validation does exist, but one layer down, on the derived topology export; see section 4.3.

## 4. Layer 2 audit: the computational graph (Air / Surface / Mass)

### 4.1 There is no physical-to-computational compile step feeding the solver

Model assembly is inline, in two parallel paths:

- `ThermalModel::from_spec_with_selector` (`src/sim/thermal_model_core/mod.rs:806`) builds solver state directly from the case spec.
- `build_model_from_schema` (`src/api/server/simulate.rs:239`) builds a `ThermalModel` from the canonical schema and **synthesizes exactly four cardinal `WallSurface`s per zone from the aggregate areas** (`:272` and `:283`). The schema's own `SurfaceSpec` list does not drive assembly on this path; surfaces are reconstructed from scalars.

The computational layer itself exists in substance:

- `FiveR1CSolver` (`src/physics/five_r1c_solver.rs:38`): the 5R1C lumped network, air node plus mass node per zone.
- `MultiNodeSolver` with `MultiNodeThermalMass` / `ThermalMassNode` (`src/physics/multi_node_solver/mod.rs`, `fluxion-core/src/multi_node.rs:49` and `:13`): per-surface and per-layer RC nodes for the 9R4C and multi-node paths.
- `PerSurfaceConductionSolver` (`fluxion-core/src/per_surface_conduction.rs`) has literal `SurfaceNode` (`:435`) and `MassNode` (`:204`) types, in the feature-gated gauge path.

So Air, Surface, and Mass nodes exist as solver-internal state, assembled inline per solver. What does not exist is a compile step that produces them from a physical graph, or any shared graph type the solvers consume.

### 4.2 A typed topology graph does exist: for introspection, not solving

`src/topology.rs` (Issue #3963) defines a real graph type:

- `TopologyGraph { metadata, nodes: Vec<TopologyNode>, edges: Vec<TopologyEdge> }` (`src/topology.rs:229`), with `TopologyNodeKind` (`:33`: `ZoneAir`, `ExteriorSurface`, `InteriorSurface`, `WallLayer`, `Window`, `InternalMass`, `OutdoorAmbient`, `InternalGain`, `HvacTerminal`, `HvacSystem`) and `TopologyEdgeKind` (`:81`: conduction, exterior/interior convection, longwave, direct/diffuse solar, air exchange, gain split, HVAC couplings), edges carrying conductance (W/K) and bidirectional flags.
- The mapping to Jabi's computational layer is close: `ZoneAir` is the Air node, `InternalMass` is documented as the "5R1C `T_m` analogue" (the Mass node), the surface kinds are the Surface nodes, and `OutdoorAmbient` makes Outside a true vertex. Ground has no node kind; it is an attribute on exterior surfaces (section 3.1).
- Export: deterministic, schema-versioned JSON (`TOPOLOGY_SCHEMA_VERSION`, `TopologyGraph::to_json_string`), a JSON Schema at `schemas/topology_v1.schema.json`, a CLI (`fluxion topology export|lint`, `src/cli/topology.rs`), and committed Mermaid/SVG diagrams under `docs/architecture/topology/` guarded by `scripts/check_topology_drift.py`. This is a graph export in every practical sense, though not DOT/GraphML.
- Construction: the `ToTopologyGraph` trait (`src/topology.rs:243`) has exactly one production implementation, the ASHRAE 140 `CaseSpec` bridge (`src/validation/topology_bridge.rs:733`). The bridge header states the posture plainly: "this is an introspection export, not a solver path". No `ThermalModel`, schema, or solver type implements the trait, and nothing under `src/sim`, `src/physics`, or `src/api` consumes a `TopologyGraph` other than the lint module. The compile direction is model-to-graph for diagnostics; the solver never reads the graph back.
- The only other graph type in the workspace is unrelated in scope: `UrbanGraph` on petgraph in `fluxion-city/src/lib.rs:1297` (city-scale buildings and districts). petgraph is already a workspace dependency through `fluxion-city/Cargo.toml:19`. The topology graph itself is hand-rolled `Vec`s, not petgraph.

### 4.3 Graph validation exists at the topology layer

- `TopologyGraph::validate` (`src/topology.rs:301`): unique ids (also enforced by `finalize`), edge endpoints resolve, zone references resolve, fractions in [0, 1], conductances and capacitances finite and positive.
- `src/sim/topology_lint.rs` (Issue #3964): ten rules over the graph, including `E001_ORPHAN_NODE`, `E002_DANGLING_BOUNDARY` (exterior surface coupled to neither ambient nor ground), `E004_RECIPROCAL_MISMATCH` (inter-zone coupling without a matching reciprocal edge within conductance parity tolerance), and `E008_HVAC_DISCONNECTED`.

`E004` is a genuine matched-coupling check, but it runs on the derived topology of a case spec, not on user-supplied geometry. The input-layer gap in section 3.3 stands.

## 5. Mapping table: Jabi's two layers vs. current develop

| Jabi layer / element | Status | Evidence |
|---|---|---|
| Canonical physical graph as an input type | **Missing** | Canonical input is aggregate schema structs, `src/api/schema.rs:192` (`ZoneGeometry`), `:374` (`SurfaceSpec`), `:487` (`ConstructionSet`) |
| Zone vertices | Exists under a different name | `ZoneGeometry` aggregates; `CaseSpec` zones in `fluxion-core/src/ashrae_cases.rs` |
| Surface vertices with identity | Partial | `SurfaceSpec` has name/kind/area but no boundary or adjacency fields (`src/api/schema.rs:374`); solver synthesizes 4 cardinal surfaces per zone from aggregates (`src/api/server/simulate.rs:272`) |
| Boundary vertex: Outside | Exists in the topology layer only | `TopologyNodeKind::OutdoorAmbient` (`src/topology.rs:33`); in the schema it is a convention derived from kind (`src/io/idf/export.rs:1467`) |
| Boundary vertex: Ground | **Missing as a vertex** | Attribute in the topology bridge (`src/validation/topology_bridge.rs:253`); temperature provider trait in the solver (`src/sim/boundary.rs:86`) |
| Matched-surface edges between zones | **Missing** | IDF import drops them (`src/io/idf/convert.rs:467`); OSM/gbXML carry them as inert strings (`src/interop/osm/types.rs:69`, `src/interop/gbxml/types.rs:124`) |
| Adjacency derived from geometry | Exists under a different name | Box-overlap derivation, `fluxion-core/src/ashrae_cases.rs:1357` and `:1422` |
| Adjacency as solver input | Exists, reduced immediately | Pair list to dense matrix, `src/sim/multi_zone_network.rs:315`; typed `ZoneCoupling` list in the gauge path, `src/physics/gauge_zone_solver.rs:105` |
| Matched-surface / non-manifold validation (input layer) | **Missing** | Zero hits workspace-wide; nothing to validate against (section 3.3) |
| Compile step, physical to computational, feeding the solver | **Missing** | Assembly is inline: `src/sim/thermal_model_core/mod.rs:806`, `src/api/server/simulate.rs:239` |
| Computational graph type (Air/Surface/Mass) | Exists under a different name, export-only | `TopologyGraph`, `TopologyNodeKind::ZoneAir` / surface kinds / `InternalMass`, `src/topology.rs:33` and `:229` |
| Air / Surface / Mass solver nodes | Exists as solver-internal state | `FiveR1CSolver` (`src/physics/five_r1c_solver.rs:38`), `MultiNodeThermalMass` (`fluxion-core/src/multi_node.rs:49`), `SurfaceNode`/`MassNode` (`fluxion-core/src/per_surface_conduction.rs:435`, `:204`) |
| Graph validation (derived layer) | Exists | `TopologyGraph::validate` (`src/topology.rs:301`); lint rules incl. `E004_RECIPROCAL_MISMATCH` (`src/sim/topology_lint.rs`) |
| Graph export | Exists | Deterministic JSON + JSON Schema + Mermaid/SVG diagrams (section 4.2) |
| Graph traversal / query API | Partial | Lint walks nodes/edges directly; no general traversal API, no petgraph in the main crate |

Net: layer 2 (computational) exists in substance twice over, as solver-internal networks and as an exportable topology graph. Layer 1 (canonical physical graph) is the genuine gap, and the bridge between the layers runs in the diagnostic direction only.

## 6. Cost / benefit estimate for a graph-native input path (audit evidence only)

Costs, grounded in what the audit found:

- **Schema and importer work is the bulk.** A canonical physical graph needs boundary and adjacency fields the schema does not have (section 3.1), plus importer changes to stop discarding them (IDF first, section 3.2). Every importer and the REST schema path would need a compat story for aggregate-only inputs, since `build_model_from_schema` currently synthesizes surfaces from scalars.
- **A second assembly path to keep honest.** Assembly already exists in two inline forms (spec path and schema path, section 4.1). A graph compile step is a third unless it replaces one, and the topology drift gate shows the repo's standard: derived graph artifacts are byte-drift-gated, so a solver-facing graph would carry real maintenance weight.
- **Validation semantics to design.** `E004`-style reciprocity exists for derived case topologies; porting matched-surface checks to arbitrary user geometry (tolerances, partial overlaps, non-manifold cases) is new design work, not a copy.

Benefits, grounded likewise:

- **A ready-made interchange shape.** `TopologyGraph` and its JSON Schema already define nodes, edges, conductances, and validation for the computational layer. A graph-native input would not start from zero; it would extend an existing, drift-gated artifact from export-only to input-capable, or mirror it at the physical layer.
- **Matched-surface correctness becomes checkable.** Today it is uncheckable in principle (section 3.3). Any future importer that preserves matched surfaces (IDF/OSM round-tripping) needs somewhere for that data to live.
- **ML consumers get a stable substrate.** The repo already grows graph-shaped consumers at other scales (`UrbanGraph` in `fluxion-city`); a canonical building graph is the missing middle scale.

Weighing: the benefit side is entirely prospective. No current consumer is blocked, and the export-side need is already met by the `CaseSpec` bridge. The cost side is immediate and touches schema, importers, and assembly. That asymmetry is exactly the Monitor case in the pre-registered rules.

Revisit triggers (any one reopens the Go question):

1. An importer or exporter requirement to round-trip matched surfaces (IDF or OSM) without loss.
2. A concrete ML or surrogate feature builder that needs building topology as input.
3. A multi-zone correctness bug traced to derived or discarded adjacency.
4. The gauge/DAE migration (#3979 to #3984) wanting a graph-structured assembly target.

## 7. Method note and mid-audit correction

This audit's first pass searched for graph terminology (graph types, DOT/GraphML export, matched-surface language) and concluded no graph existed in the main crate. That was wrong: the topology subsystem (Issues #3963 to #3966) names the concept "topology", not "graph", in its CLI and file names, and only a read of the repo `AGENTS.md` topology paragraph surfaced it. Sections 4.2, 4.3, and 5 incorporate the corrected findings, and the verdict was re-derived after the correction (it did not change: the topology graph strengthens the "computational layer exists" side, and its export-only, CaseSpec-only posture confirms the layer-1 gap rather than closing it). The correction is recorded here because the near-miss is itself evidence about discoverability of the existing graph work.

## 8. Scope, checks, and repo hygiene notes

- Deliverable is this one file. No production code, physics, schema, or test files were changed.
- No cargo build or test run was performed (read-only audit per the spike brief; static evidence is the deliverable). The test-inventory drift check was not run: a docs-only addition does not change test counts, so `tests/test_inventory.json` needs no regeneration.
- Per repo docs hygiene (`AGENTS.md`, Documentation and Repository Hygiene): every `docs/**/*.md` file needs the 7-line summary block at lines 2 to 8 (included above), and adding a docs file requires regenerating `docs/doc-inventory.md` with `python3 scripts/generate_doc_inventory.py`. Per the spike brief, the inventory file itself was **not** modified in this PR; the regeneration is a one-command follow-up for whoever merges, and the docs-hygiene gate may flag this PR until it is done. The topology drift gate is unaffected (no topology artifacts changed).
