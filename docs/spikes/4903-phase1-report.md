# Phase 1 Spike Report: Thermal Graph Compiler Test (Issue #4903)

> **Summary 1/7:** Phase 1 test spike for issue #4903: a prototype compiler turns the CaseSpec bridge `TopologyGraph` into a solvable RC network, and a backward-Euler nodal solver runs it for ASHRAE 140 Case 600 and a synthetic two-zone case.
> **Summary 2/7:** Verdict: **Monitor**. The pre-registered Go bar (annual loads within 1 percent, hourly temperature RMSE within 0.5 K) is not met by either compiler variant, and the No-go triggers are not met either: every divergence is explained below and the compiler is cheap and faster than the production run.
> **Summary 3/7:** The graph as shipped cannot be solved as-is: the `InternalMass` node carries no capacitance, its longwave edges carry no conductance, and the window-to-air link carries no conductance. The compiler eliminates or merges those constructs under stated rules.
> **Summary 4/7:** The bridge's layer-chain conduction edges understate multi-layer wall resistance (only one layer's half resistance on layer-to-layer edges). Correcting them from node attributes cuts the graph opaque UA from 85.30 to 47.52 W/K and makes the two-zone partition conductance match `CommonWall::conductance()` exactly (7.9782 W/K).
> **Summary 5/7:** Case 600 annual loads, graph vs the production from-spec path: as-shipped compiler heating +22.5 percent, cooling -1.9 percent, RMSE 1.39 K; corrected compiler heating -19.4 percent, cooling +16.7 percent, RMSE 1.58 K. Neither variant clears the Go bar.
> **Summary 6/7:** Two-zone capability is real but not new: the graph path and the production CaseSpec path both solve inter-zone coupling through a shared partition (zone B warming 0.14 K graph, 0.56 K production, same forcing). The gain exists only against the API schema path, which cannot represent adjacency at all.
> **Summary 7/7:** Prototype and report only: one new test-harness file, no production code, physics, schema, tolerance, or baseline changes. Re-running the harness after fixing the two bridge defects named in section 8 is the cheapest next measurement.

- Issue: #4903 (Phase 1 test spike), pointer: #4900, Phase 0: #4901 (report PR #4902)
- Branch: `spike/4903-thermal-graph-phase1`
- Base: `origin/develop` at `c075762ef10f05399819519a2e3a3c18ce6a75b1`
- Deliverable code: `tests/spike_4903_thermal_graph.rs` (integration-test harness, prototype only)
- Method: all numbers below come from real runs of that harness on this VM (`cargo test --profile ci --test spike_4903_thermal_graph`). Raw machine-readable output was produced by the harness itself (it writes a JSON results object and prints it).

## 1. Verdict

**Monitor**, with a disclosure: the pre-registered rules in #4903 have a gap, and this result falls into it.

- **Go is excluded on measured numbers.** Neither compiler variant is within 1 percent on annual loads against the production from-spec path, and neither is within 0.5 K hourly temperature RMSE (section 5). The two-zone capability condition and the overhead condition are met (sections 6 and 7), but Go requires all of them.
- **No-go triggers are not met.** No-go requires unexplained divergence on Case 600, or high compiler cost with no capability gain. Every Case 600 divergence found is itemized and quantified in section 5.3, the compiler runs in about 0.26 ms with an annual run about 2.8x faster than the production from-spec run, and a capability gain does exist against the API schema path (section 6.3).
- **Monitor's own letter is only partly met.** Its stated case is "equivalence holds, but the two-zone benefit is representable through existing paths". The second half is exactly what section 6 shows. The first half does not hold at the pre-registered bars. Monitor is the verdict by elimination, and the actionable content is not "wait": it is the two bridge defects in section 8, after which this same harness can be re-run to see whether the bars clear.

## 2. What was built

A prototype compiler and solver in one spike harness file, `tests/spike_4903_thermal_graph.rs`:

- `compile` / `compile_corrected`: `TopologyGraph` to a conductance network (unknown nodes, capacitances, conductive edges, boundary couplings), under the rules in section 3. The corrected variant (`compile_corrected`) is the same compiler with one rule changed (section 5.3, item 1).
- A backward-Euler nodal solver: the system matrix (capacitance/dt plus the conductance Laplacian) is LU-factored once per run; HVAC is ideal control on the zone air node, solved exactly through a precomputed unit-response column against the setpoints carried on the graph's HVAC terminal node (20 C heating, 27 C cooling for Case 600).
- Measurement runs: Case 600 annual (8,760 hourly steps, Denver TMY weather, the same `calculate_hourly_solar` call and parameters as `Case600Model::simulate_year`), a 720-hour steady-state self-check, and the two-zone case (section 6), each compared against production runs executed in the same harness.

No production code path was touched, added to, or worked around. Nothing in the prototype required a production change, so the stop-and-report rule for coupled arms was not triggered.

## 3. Compiler rules, and what the graph could not carry

Case 600 graph: 35 nodes, 58 edges. The compiler produced 29 unknowns, used 28 conductive edges between unknowns plus 8 boundary couplings, and had to special-case the following, each counted by the compiler:

1. **The `InternalMass` node is unsolvable as exported (1 node eliminated).** It carries no capacitance (`capacitance_j_per_k: null`, deliberate in the bridge: runtime capacitance is computed inside the solvers) and its six `LongwaveRadiation` edges carry no conductance. There is nothing to solve. Compiler rule: eliminate the node, drop its longwave edges (6 dropped), and reroute the radiative share of internal gains (the gain node's split edge aimed at the mass node) to the zone's interior surfaces, area weighted.
2. **The window-to-air link carries no conductance (1 link merged).** The bridge puts the glazing conductance on the outdoor leg and emits a zero-conductance `Conduction` link from window to zone air. Compiler rule: merge the window node into the zone air node through that link.
3. **Ground is a boundary attribute, not a node** (as Phase 0 found). Compiler rule: an `ExteriorSurface` node with the `ground_coupled` attribute is a Dirichlet boundary at its `ground_temperature_c` (9.4 C for Case 600); its conduction edge to the first floor layer becomes a boundary coupling.
4. **Solar magnitude is not in the graph.** The graph carries distribution fractions only. Compiler rule: the transmitted solar power comes from the same `calculate_hourly_solar` call the production Case 600 model makes; the graph supplies only the distribution, via its `ShortwaveSolarDirect` fractions from the window to interior surfaces, normalized to sum to 1.
5. Two further edges were set aside as non-thermal: the HVAC sensible link (HVAC is handled by the ideal-control rule) and the merged window link itself.

Graph totals for Case 600 after compilation: total capacitance 3,184,731 J/K (air node plus wall layers; the mass node contributes nothing, per rule 1), window conductance 26.40 W/K, infiltration conductance 17.99 W/K (0.414 ACH, matching the spec).

**Steady-state self-check (compiler validation).** With constant -10 C ambient, no gains or solar, HVAC off, 720 hours, the compiled network's air temperature converges to -8.6957 C. The analytic value from the compiled series UAs and boundary couplings is -8.6957 C. Difference: 0.00000 K. The compiler and solver are internally exact; every divergence below is in the input data or in model-form differences, not in the solver.

## 4. Case 600 structural comparison

Per-surface series UA (W/K) from the graph, computed by walking each surface chain (exterior film, layer edges, interior film) over the compiled named edges:

| Surface | Graph, as shipped | Graph, corrected (section 5.3.1) | Boundary |
|---|---|---|---|
| Wall north (21.6 m2) | 19.60 | (in total) | ambient |
| Wall east (16.2 m2) | 14.70 | (in total) | ambient |
| Wall south, net of window (9.6 m2) | 8.71 | (in total) | ambient |
| Wall west (16.2 m2) | 14.70 | (in total) | ambient |
| Roof (48 m2) | 27.59 | (in total) | ambient |
| **Opaque total to ambient** | **85.30** | **47.52** | |
| Floor (48 m2) | 9.35 | 9.19 | ground |

Production assembled conductances (W/K, read from the built models in the harness):

| Quantity | `Case600Model` (validator wrapper) | Production from-spec (`ThermalModel::from_spec_with_selector`) | Graph (as shipped / corrected) |
|---|---|---|---|
| Opaque envelope UA (5R1C series reduction of h_tr_em, h_tr_ms, h_tr_is) | 12.27 | 36.93 | 85.30 / 47.52 |
| Window conductance (h_tr_w) | 36.00 | 36.00 | 26.40 |
| Ventilation (h_ve) | 17.88 | 17.97 | 17.99 |
| Floor to ground (h_tr_floor) | 9.09 | 8.82 | 9.35 / 9.19 |
| Zone capacitance (J/K) | 7,200,000 | 2,162,443 | 3,184,731 |

Node and edge counts: graph 35 nodes / 58 edges, 29 solver unknowns. The production 5R1C network is 2 nodes per zone (air and mass) with 6 conductances. The graph compiler's network is per-surface and per-layer, which is the structural difference behind the dynamic differences in section 5.

## 5. Case 600 annual results

Forcing identical across paths: Denver TMY hourly dry-bulb, transmitted solar from the same solar call, 200 W continuous internal gains, setpoints 20/27 C. Production references: the from-spec path driven through `set_loads` plus `step_physics` in the harness (primary reference, it is the production assembly), and `Case600Model::simulate_year` (the legacy validator wrapper, secondary).

| Path | Heating (MWh) | Cooling (MWh) |
|---|---|---|
| Graph, as shipped (variant A) | 8.558 | 7.496 |
| Graph, corrected edges (variant B) | 5.629 | 8.920 |
| Production from-spec | 6.986 | 7.643 |
| Production `Case600Model` wrapper | 1.561 | 9.755 |

Differences against the production from-spec path:

| Variant | Heating diff | Cooling diff | Hourly temp RMSE | Max abs delta |
|---|---|---|---|---|
| A (as shipped) | +22.50% | -1.93% | 1.393 K | 6.14 K |
| B (corrected) | -19.42% | +16.70% | 1.579 K | 7.00 K |

Against the `Case600Model` wrapper, variant A is +448.3% heating and -23.2% cooling (RMSE 2.664 K), variant B RMSE 2.395 K. The wrapper and the from-spec path disagree with each other by more than either graph variant disagrees with the from-spec path (heating 1.561 vs 6.986 MWh): the two production assemblies are not interchangeable references, which is why the from-spec path is primary here. This internal disagreement is a finding in its own right, recorded here because any future equivalence test has to pick its reference deliberately.

### 5.3 Every difference, explained

1. **Bridge layer-chain resistance defect (largest single item, quantified).** In `push_surface_chain` (`src/validation/topology_bridge.rs`), the edge between layer node j-1 and layer node j carries only layer j's half resistance, and the edge into the interior film repeats the last layer's half resistance. The center-to-center resistance between adjacent layer nodes should be the sum of the two half resistances. For the 3-layer Case 600 wall the shipped chain totals R0/2 + R1/2 + R2 (plus films) instead of R0 + R1 + R2 (plus films): about 0.86 m2K/W of the wall's 1.96 m2K/W is missing. Variant B recomputes layer-to-layer conductances from the layer node attributes (thickness, conductivity, area are all in the graph) as 2/(r_i + r_j): 11 edges corrected on Case 600, opaque UA 85.30 to 47.52 W/K. The graph's node attributes carry enough information to recover the correct values; its edge values, as shipped, do not.
2. **Window conductance.** The bridge uses `u_value + frame_u_value` = 2.2 W/m2K (26.40 W/K for 12 m2) and ignores the spec's `window_u_value_override` of 3.0 W/m2K that both production paths honor (36.00 W/K). Difference: -9.60 W/K on the graph side, partly offsetting item 1 in variant A and adding to the heating gap in variant B.
3. **Capacitance definition.** The graph total (3.185 MJ/K) is air plus wall-layer capacitance only, because the mass node carries none (section 3, rule 1). The from-spec assembly computes 2.162 MJ/K; the wrapper uses a flat 150 kJ/m2K rule (7.200 MJ/K). Three different definitions, three different dynamics; this is a modeling difference, not an error in any single one, and it moves hourly temperatures even where annual UA agrees.
4. **Ground boundary.** Graph and spec use 9.4 C; the wrapper's documented constant is 10 C. Floor UA agrees closely across all paths (8.82 to 9.35 W/K), so this item is small.
5. **Gain and solar distribution (residual, not separately quantified).** The graph distributes transmitted solar onto interior surfaces by its own fractions and splits internal gains 60 percent convective / 40 percent radiative per the gain node attributes, with the radiative share rerouted per rule 1. The production 5R1C path lumps gains through `set_loads` and splits them internally, including its 0.965 solar retransmission factor. The remaining RMSE after items 1 to 4 (max delta at the full 7 K setpoint band width, i.e. hours where one path heats at 20 C while the other sits at 27 C or free-floats) is attributed to this distribution difference plus item 3; it is labeled residual rather than explained to zero, and it is the main reason neither variant approaches the 0.5 K RMSE bar even where annual totals are closest (variant A cooling, -1.93%).

No divergence found is unexplained in the sense of the pre-registered rules: each item above names a mechanism, a location, and where possible a magnitude. Item 5 is a bounded residual, disclosed as such.

## 6. Two-zone capability case

Synthetic spec built in the harness from the Case 600 spec: two identical zones, zone B windowless and gainless, one `CommonWall` between them (the shared 6 m wall at full height, 16.20 m2, Case 600 wall construction), ground-coupled floors, Outside and Ground boundaries. This is the Jabi diagram case from #4900. Forcing: constant -5 C ambient, no solar, 200 W gains in zone A only, HVAC off, 720 hourly steps; means are over the last 7 days.

Graph: 72 nodes, 108 edges, 63 unknowns.

### 6.1 Partition conductance

| Source | Partition conductance (W/K) |
|---|---|
| Graph, as shipped | 13.8061 |
| Graph, corrected edges (24 edges corrected) | 7.9782 |
| `CommonWall::conductance()` (production spec API) | 7.9782 |

The corrected graph compiler reproduces the production spec API's partition conductance to the fourth decimal. The as-shipped value is inflated 73 percent by the same chain defect as section 5.3.1 (the common-wall chain in `push_common_wall` has the same half-resistance pattern).

### 6.2 Solved coupling, graph vs production

| Run | Zone A mean (C) | Zone B mean (C) | Zone B warming from partition (K) | Inter-zone flow, mean (W) |
|---|---|---|---|---|
| Graph A, with partition | -2.740 | -3.787 | 0.123 | 7.84 |
| Graph A, no partition (control) | | -3.910 | | |
| Graph B, with partition | -1.856 | -3.222 | 0.140 | 3.97 |
| Graph B, no partition (control) | | -3.363 | | |
| Production from-spec, with partition | -2.562 | -3.436 | 0.563 | n/a (engine does not expose it) |
| Production from-spec, no partition | | -3.999 | | |

Both paths solve the coupling: zone B, which has no gains of its own, sits measurably warmer with the partition than without it, in the graph network and in the production engine alike. The magnitudes differ (0.12 to 0.14 K graph vs 0.56 K production) because the surrounding envelopes differ by the section 5 items (graph zones keep full exterior exposure on all walls; the production assembly applies its own partition-area derivation from the spec, and its per-zone conductances are the section 4 values). The mechanism, sign, and existence agree; the magnitude gap is the same explained envelope gap as Case 600, not a coupling failure.

### 6.3 Can the production schema path represent this case directly?

Against the API schema path, no. Evidence (Phase 0, re-verified on this base): `SurfaceSpec` (`src/api/schema.rs:374`) has no boundary-condition or adjacency field, `ConstructionSet` (`src/api/schema.rs:487`) carries one aggregate `interzone` bucket rather than per-surface relations, and `build_model_from_schema` (`src/api/server/simulate.rs:239`) synthesizes four cardinal walls per zone from aggregate areas. There is nowhere in that path to state that zone A's wall is zone B's wall.

Against the CaseSpec path, yes, and it already does: `CaseSpec.common_walls` is an explicit per-wall adjacency list, and the production assembly consumes it (`src/sim/thermal_model_core/mod.rs`, the inter-zone coupling step over `spec.common_walls`), as the production run in section 6.2 demonstrates. So the graph path's capability gain is real only against the schema path. Against the spec path it is, at most, a validation and representation gain (the graph makes the coupling a checkable object, with lint rules such as reciprocal mismatch), not a new capability.

## 7. Cost

Medians of 3 runs, `ci` profile, this VM (shared CPU; treat ratios, not absolutes, as the signal):

| Measurement | Time |
|---|---|
| Bridge graph build plus compile (Case 600) | 0.26 ms |
| Graph annual run (8,760 steps, 29 unknowns) | 0.066 s |
| Production from-spec annual run (identical precomputed forcing) | 0.188 s |
| Production `Case600Model::simulate_year` (includes its own hourly solar calculation, so not a like-for-like timing) | 0.165 s |

The graph path is about 2.8x faster than the production from-spec run on identical forcing, and compilation is negligible. The pre-registered overhead condition (under 2x slower) passes with room. Compiler complexity is one harness file; nothing about the cost side argues against the graph approach.

## 8. Recommendations

1. **Fix the bridge chain edges** in `push_surface_chain` and `push_common_wall` (`src/validation/topology_bridge.rs`): layer-to-layer conduction edges should carry the center-to-center resistance (sum of adjacent half resistances). This is a defect in an export artifact by its own documented convention (the bridge header claims the series sum reproduces the assembly conductance; for multi-layer assemblies it does not), independent of this spike's verdict. It also means every committed topology export's layer-chain conductances are understated for multi-layer constructions.
2. **Honor `window_u_value_override` in the bridge** (or document why the export intentionally differs from both solver paths).
3. **Re-run this harness after items 1 and 2.** The harness is the re-run vehicle: if a corrected bridge clears the 1 percent / 0.5 K bars against the from-spec path, the Go question reopens on evidence. Until then, no graph-to-solver design proposal.
4. Decide the mass-node question before any solver-facing use of the graph: either the bridge exports a capacitance and longwave conductances for `InternalMass`, or a solver-facing graph profile documents the elimination rule used here. As shipped, the graph is an audit artifact, not a solvable network, and any consumer will have to invent the same rules this spike did.

## 9. Scope, checks, and hygiene

- Files added by this spike: `tests/spike_4903_thermal_graph.rs` (prototype harness) and this report. No production code, physics, schema, tolerance, baseline, or existing test files were changed.
- Checks run: the spike harness itself (1 test, passed, all measurements above); existing lib tests filtered to the touched areas: `cargo test --profile ci -p fluxion --lib topology` (58 passed) and `--lib case_600` (28 passed). The full workspace suite was not run; the change is additive (one new test target plus one docs file), and the harness plus the two filtered subsets are the relevant coverage. Stated plainly: full-suite green is not claimed.
- Repo hygiene follow-ups if this PR is ever merged (not done here, per spike scope): regenerate `docs/doc-inventory.md` (`python3 scripts/generate_doc_inventory.py`) for this report, and regenerate the test inventory (`python3 scripts/generate_test_inventory.py --verify`) for the new test target, with the baseline updates those gates require.
- Negative results are reported as measured: the Go bar failed, the as-shipped graph overstates envelope conductance, and the two production references disagree with each other. None of that is argued away above.
