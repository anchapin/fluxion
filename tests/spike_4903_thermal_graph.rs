//! Spike #4903 Phase 1 harness: compile a `TopologyGraph` into an RC network
//! and measure equivalence (ASHRAE 140 Case 600) and two-zone capability.
//!
//! PROTOTYPE ONLY. This file is the spike deliverable; it changes no
//! production code path. It reads the topology graph produced by the existing
//! CaseSpec bridge (`fluxion::validation::topology_bridge`), compiles it with
//! the documented rules below, solves it with a backward-Euler nodal solver,
//! and compares against the production Case 600 path.
//!
//! Compiler rules (every rule is forced by something the graph does or does
//! not carry; each is counted in the compile stats and reported):
//! 1. `OutdoorAmbient` is a Dirichlet boundary at the outdoor dry-bulb.
//! 2. An `ExteriorSurface` node with the `ground_coupled` attribute is a
//!    Dirichlet boundary at its `ground_temperature_c` attribute.
//! 3. A `Window` node is merged into its zone air node through the
//!    zero-conductance `Conduction` link the bridge emits (the conductance
//!    lives on the outdoor leg, per the bridge's own comment).
//! 4. `InternalMass` nodes are eliminated. They carry no capacitance and
//!    their `LongwaveRadiation` edges carry no conductance, so there is
//!    nothing to solve; radiative gain-split power aimed at the mass node is
//!    rerouted to the zone's interior surfaces, area weighted. Dropped edges
//!    are counted (surface longwave edges have no conductance; common-wall
//!    longwave edges carry a conductance but still terminate at the
//!    capacitance-less mass node, so they are dropped by the same rule).
//! 5. Conductive edges (`Conduction`, `ConvectionExterior`,
//!    `ConvectionInterior`, `AirExchange`) with a conductance become
//!    Laplacian couplings or boundary couplings.
//! 6. Solar power magnitude comes from the same `calculate_hourly_solar`
//!    call the production Case 600 model makes; the graph only supplies the
//!    distribution, via its `ShortwaveSolarDirect` fractions from the window
//!    node to interior surfaces, normalized to sum to 1.
//! 7. HVAC is ideal control on the zone air node: after the free solve, if
//!    the air temperature is outside the setpoint band carried on the
//!    graph's HVAC terminal node, the exact power that lands it on the band
//!    edge is applied (the system is linear, so this is one extra solve
//!    against a precomputed unit-response column).

use std::collections::BTreeMap;
use std::time::Instant;

use fluxion::physics::cta::VectorField;
use fluxion::sim::engine::ThermalModel;
use fluxion::sim::solar::{calculate_hourly_solar, WindowProperties};
use fluxion::sim::thermal_selector::ThermalSelector;
use fluxion::topology::{TopologyEdgeKind, TopologyGraph, TopologyNodeKind};
use fluxion::validation::ashrae140::Case600Model;
use fluxion::validation::ashrae_140_cases::{ASHRAE140Case, CaseSpec, CommonWall, Orientation};
use fluxion::validation::topology_bridge::case_topology_graph;
use fluxion::weather::denver::DenverTmyWeather;
use fluxion::weather::WeatherSource;

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Boundary {
    Ambient,
    Ground(f64),
}

#[derive(Debug, Default, Clone)]
struct CompileStats {
    nodes_in: usize,
    edges_in: usize,
    unknowns: usize,
    conductive_edges_used: usize,
    boundary_couplings: usize,
    merged_window_links: usize,
    eliminated_mass_nodes: usize,
    dropped_longwave_no_conductance: usize,
    dropped_longwave_to_mass: usize,
    dropped_other: usize,
}

#[derive(Debug, Clone)]
struct Compiled {
    names: Vec<String>,
    cap: Vec<f64>,
    /// Conductive edges between unknowns: (i, j, G).
    edges: Vec<(usize, usize, f64)>,
    /// Boundary couplings: (node, G, boundary).
    bounds: Vec<(usize, f64, Boundary)>,
    /// Every conductive edge with resolved endpoint ids (for UA walks).
    named_edges: Vec<(String, String, f64)>,
    /// Zone air node id -> unknown index.
    air: BTreeMap<String, usize>,
    /// Solar distribution over unknowns (interior surfaces), normalized.
    solar_dist: Vec<(usize, f64)>,
    /// Per gain node: (air idx, convective fraction, radiative targets).
    gains: Vec<(usize, f64, Vec<(usize, f64)>)>,
    /// HVAC setpoints per zone air id: (heating, cooling).
    hvac: BTreeMap<String, (f64, f64)>,
    stats: CompileStats,
}

fn compile(graph: &TopologyGraph) -> Compiled {
    compile_inner(graph, false).0
}

/// Variant B: identical to `compile`, except layer-to-layer `Conduction`
/// edges are recomputed from the layer node attributes as the
/// center-to-center resistance (r_i + r_j) / 2. The bridge as shipped emits
/// only the downstream layer's half resistance on those edges (see the
/// report), so variant B tests whether the graph's node attributes carry
/// enough information for a compiler to recover the correct series
/// resistance. Returns the compiled network and the number of corrected
/// edges.
fn compile_corrected(graph: &TopologyGraph) -> (Compiled, usize) {
    compile_inner(graph, true)
}

fn compile_inner(graph: &TopologyGraph, correct_layer_edges: bool) -> (Compiled, usize) {
    let mut stats = CompileStats {
        nodes_in: graph.nodes.len(),
        edges_in: graph.edges.len(),
        ..Default::default()
    };
    let node_by_id: BTreeMap<&str, &fluxion::topology::TopologyNode> =
        graph.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

    // Rule 3: window merge map.
    let mut merge: BTreeMap<String, String> = BTreeMap::new();
    for e in &graph.edges {
        if e.coupling_type == TopologyEdgeKind::Conduction && e.conductance_w_per_k.is_none() {
            let (a, b) = (&e.source_id, &e.target_id);
            let (win, air) = if node_by_id[a.as_str()].kind == TopologyNodeKind::Window {
                (a, b)
            } else if node_by_id[b.as_str()].kind == TopologyNodeKind::Window {
                (b, a)
            } else {
                continue;
            };
            if node_by_id[air.as_str()].kind == TopologyNodeKind::ZoneAir {
                merge.insert(win.clone(), air.clone());
                stats.merged_window_links += 1;
            }
        }
    }
    let resolve = |id: &str| -> String { merge.get(id).cloned().unwrap_or_else(|| id.to_string()) };

    // Ground Dirichlet nodes (rule 2).
    let mut ground_temp: BTreeMap<String, f64> = BTreeMap::new();
    for n in &graph.nodes {
        if n.kind == TopologyNodeKind::ExteriorSurface {
            if let (Some(_), Some(t)) = (
                n.attributes.get("ground_coupled"),
                n.attributes.get("ground_temperature_c"),
            ) {
                ground_temp.insert(n.id.clone(), *t);
            }
        }
    }

    // Unknown set.
    let mut index: BTreeMap<String, usize> = BTreeMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut cap: Vec<f64> = Vec::new();
    for n in &graph.nodes {
        let keep = matches!(
            n.kind,
            TopologyNodeKind::ZoneAir
                | TopologyNodeKind::ExteriorSurface
                | TopologyNodeKind::InteriorSurface
                | TopologyNodeKind::WallLayer
        ) && !ground_temp.contains_key(&n.id);
        if n.kind == TopologyNodeKind::InternalMass {
            stats.eliminated_mass_nodes += 1;
        }
        if keep {
            index.insert(n.id.clone(), names.len());
            names.push(n.id.clone());
            cap.push(n.capacitance_j_per_k.unwrap_or(0.0));
        }
    }
    stats.unknowns = names.len();

    let mut air: BTreeMap<String, usize> = BTreeMap::new();
    for n in &graph.nodes {
        if n.kind == TopologyNodeKind::ZoneAir {
            air.insert(n.id.clone(), index[&n.id]);
        }
    }

    // HVAC setpoints from terminal nodes.
    let mut hvac: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for n in &graph.nodes {
        if n.kind == TopologyNodeKind::HvacTerminal {
            if let (Some(z), Some(h), Some(c)) = (
                &n.zone_id,
                n.attributes.get("heating_setpoint_c"),
                n.attributes.get("cooling_setpoint_c"),
            ) {
                hvac.insert(z.clone(), (*h, *c));
            }
        }
    }

    // Radiative reroute targets per zone: interior surfaces, area weighted.
    let rad_targets = |zone_air_id: &str| -> Vec<(usize, f64)> {
        let mut v: Vec<(usize, f64)> = graph
            .nodes
            .iter()
            .filter(|n| {
                n.kind == TopologyNodeKind::InteriorSurface
                    && n.zone_id.as_deref() == Some(zone_air_id)
            })
            .filter_map(|n| index.get(&n.id).map(|&i| (i, n.area_m2.unwrap_or(0.0))))
            .collect();
        let total: f64 = v.iter().map(|x| x.1).sum();
        if total > 0.0 {
            for x in v.iter_mut() {
                x.1 /= total;
            }
        }
        v
    };

    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut bounds: Vec<(usize, f64, Boundary)> = Vec::new();
    let mut named_edges: Vec<(String, String, f64)> = Vec::new();
    let mut corrected_edges = 0usize;
    // Total resistance (K/W) of a wall-layer node from its attributes.
    let layer_r = |id: &str| -> Option<f64> {
        let n = node_by_id.get(id)?;
        if n.kind != TopologyNodeKind::WallLayer {
            return None;
        }
        let d = n.attributes.get("thickness_m")?;
        let k = n.attributes.get("conductivity_w_per_mk")?;
        let a = n.area_m2?;
        Some(d / (k * a))
    };
    let mut solar_direct: BTreeMap<usize, f64> = BTreeMap::new();
    let mut gains: Vec<(usize, f64, Vec<(usize, f64)>)> = Vec::new();

    for e in &graph.edges {
        let src = resolve(&e.source_id);
        let dst = resolve(&e.target_id);
        match e.coupling_type {
            TopologyEdgeKind::InternalGainSplit => {
                // Source is the gain node; total load is read from its node
                // attributes by the caller through the gains table keyed on
                // the target air node. Here we only record split structure:
                // handled below from node data, so just note the fraction.
                let _ = (src, dst, e.fraction);
            }
            TopologyEdgeKind::ShortwaveSolarDirect => {
                if node_by_id[e.source_id.as_str()].kind == TopologyNodeKind::Window {
                    if let (Some(f), Some(&i)) = (e.fraction, index.get(&dst)) {
                        *solar_direct.entry(i).or_insert(0.0) += f;
                    }
                }
            }
            TopologyEdgeKind::ShortwaveSolarDiffuse => {}
            TopologyEdgeKind::LongwaveRadiation => {
                if e.conductance_w_per_k.is_none() {
                    stats.dropped_longwave_no_conductance += 1;
                } else {
                    stats.dropped_longwave_to_mass += 1;
                }
            }
            TopologyEdgeKind::Conduction
            | TopologyEdgeKind::ConvectionExterior
            | TopologyEdgeKind::ConvectionInterior
            | TopologyEdgeKind::AirExchange => {
                let Some(mut g) = e.conductance_w_per_k else {
                    // The window merge link (rule 3) or a pure topology link.
                    stats.dropped_other += 1;
                    continue;
                };
                if correct_layer_edges && e.coupling_type == TopologyEdgeKind::Conduction {
                    if let (Some(ri), Some(rj)) = (layer_r(&src), layer_r(&dst)) {
                        let g_corr = 2.0 / (ri + rj);
                        if (g_corr - g).abs() > 1e-9 {
                            corrected_edges += 1;
                        }
                        g = g_corr;
                    }
                }
                named_edges.push((src.clone(), dst.clone(), g));
                let si = index.get(&src);
                let di = index.get(&dst);
                match (si, di) {
                    (Some(&i), Some(&j)) => {
                        edges.push((i, j, g));
                        stats.conductive_edges_used += 1;
                    }
                    (Some(&i), None) => {
                        if dst == "ambient" {
                            bounds.push((i, g, Boundary::Ambient));
                            stats.boundary_couplings += 1;
                        } else if let Some(&t) = ground_temp.get(&dst) {
                            bounds.push((i, g, Boundary::Ground(t)));
                            stats.boundary_couplings += 1;
                        } else {
                            stats.dropped_other += 1;
                        }
                    }
                    (None, Some(&j)) => {
                        if src == "ambient" {
                            bounds.push((j, g, Boundary::Ambient));
                            stats.boundary_couplings += 1;
                        } else if let Some(&t) = ground_temp.get(&src) {
                            bounds.push((j, g, Boundary::Ground(t)));
                            stats.boundary_couplings += 1;
                        } else {
                            stats.dropped_other += 1;
                        }
                    }
                    (None, None) => {
                        stats.dropped_other += 1;
                    }
                }
            }
            _ => {
                stats.dropped_other += 1;
            }
        }
    }

    // Gain splits from node data (convective to air, radiative rerouted).
    for n in &graph.nodes {
        if n.kind == TopologyNodeKind::InternalGain {
            if let Some(z) = &n.zone_id {
                if let Some(&ai) = air.get(z) {
                    let conv = n
                        .attributes
                        .get("convective_fraction")
                        .copied()
                        .unwrap_or(0.0);
                    gains.push((ai, conv, rad_targets(z)));
                }
            }
        }
    }

    // Normalize solar distribution.
    let solar_sum: f64 = solar_direct.values().sum();
    let mut solar_dist: Vec<(usize, f64)> = Vec::new();
    if solar_sum > 0.0 {
        for (i, f) in &solar_direct {
            solar_dist.push((*i, f / solar_sum));
        }
    }

    (
        Compiled {
            names,
            cap,
            edges,
            bounds,
            named_edges,
            air,
            solar_dist,
            gains,
            hvac,
            stats,
        },
        corrected_edges,
    )
}

// ---------------------------------------------------------------------------
// Nodal solver (backward Euler, LU factored once for a fixed dt)
// ---------------------------------------------------------------------------

struct Solver {
    n: usize,
    lu: Vec<Vec<f64>>,
    perm: Vec<usize>,
    /// Unit-response columns per air node: A^-1 e_air.
    air_response: BTreeMap<usize, Vec<f64>>,
}

impl Solver {
    fn new(net: &Compiled, dt: f64) -> Self {
        let n = net.names.len();
        let mut a = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            a[i][i] += net.cap[i] / dt;
        }
        for &(i, j, g) in &net.edges {
            a[i][i] += g;
            a[j][j] += g;
            a[i][j] -= g;
            a[j][i] -= g;
        }
        for &(i, g, _) in &net.bounds {
            a[i][i] += g;
        }
        // LU with partial pivoting.
        let mut lu = a;
        let mut perm: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut piv = k;
            for i in k + 1..n {
                if lu[i][k].abs() > lu[piv][k].abs() {
                    piv = i;
                }
            }
            if piv != k {
                lu.swap(piv, k);
                perm.swap(piv, k);
            }
            let d = lu[k][k];
            assert!(d.abs() > 0.0, "singular network matrix at {k}");
            for i in k + 1..n {
                lu[i][k] /= d;
                let f = lu[i][k];
                if f != 0.0 {
                    for j in k + 1..n {
                        lu[i][j] -= f * lu[k][j];
                    }
                }
            }
        }
        let mut solver = Solver {
            n,
            lu,
            perm,
            air_response: BTreeMap::new(),
        };
        for &ai in net.air.values() {
            let mut e = vec![0.0f64; n];
            e[ai] = 1.0;
            let x = solver.solve(&e);
            solver.air_response.insert(ai, x);
        }
        solver
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for i in 1..n {
            for j in 0..i {
                x[i] -= self.lu[i][j] * x[j];
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                x[i] -= self.lu[i][j] * x[j];
            }
            x[i] /= self.lu[i][i];
        }
        x
    }
}

struct RunOut {
    air_temps: Vec<Vec<f64>>, // per step, per zone (sorted by air id)
    heating_wh: Vec<f64>,
    cooling_wh: Vec<f64>,
    node_temps: Vec<Vec<f64>>, // full state per step (only when requested)
}

/// Run the compiled network. `forcing[step] = (ambient_c, solar_w, gains_w)`
/// where gains are per-zone total internal gains in watts (same order as the
/// graph's gain nodes). HVAC ideal control applies when `hvac_on`.
#[allow(clippy::too_many_arguments)]
fn run_network(
    net: &Compiled,
    solver: &Solver,
    dt: f64,
    forcing: &[(f64, f64, Vec<f64>)],
    hvac_on: bool,
    keep_nodes: bool,
) -> RunOut {
    let n = net.names.len();
    let zone_ids: Vec<String> = net.air.keys().cloned().collect();
    let nz = zone_ids.len();
    let mut temps = vec![20.0f64; n];
    let mut out = RunOut {
        air_temps: Vec::with_capacity(forcing.len()),
        heating_wh: vec![0.0; nz],
        cooling_wh: vec![0.0; nz],
        node_temps: Vec::new(),
    };
    for (ambient, solar_w, gains_w) in forcing {
        let mut rhs = vec![0.0f64; n];
        for i in 0..n {
            rhs[i] = net.cap[i] / dt * temps[i];
        }
        for &(i, g, b) in &net.bounds {
            let tb = match b {
                Boundary::Ambient => *ambient,
                Boundary::Ground(t) => t,
            };
            rhs[i] += g * tb;
        }
        // Internal gains: convective share to air, radiative rerouted to
        // interior surfaces (compiler rule 4).
        for (gi, &(ai, conv, ref rad)) in net.gains.iter().enumerate() {
            let w = gains_w.get(gi).copied().unwrap_or(0.0);
            rhs[ai] += conv * w;
            let rad_w = (1.0 - conv) * w;
            for &(i, f) in rad {
                rhs[i] += f * rad_w;
            }
        }
        // Solar: distributed over interior surfaces per graph fractions.
        for &(i, f) in &net.solar_dist {
            rhs[i] += f * solar_w;
        }
        let mut t = solver.solve(&rhs);
        if hvac_on {
            for (zi, zid) in zone_ids.iter().enumerate() {
                let ai = net.air[zid];
                if let Some(&(hsp, csp)) = net.hvac.get(zid) {
                    let resp = solver.air_response[&ai][ai];
                    let ta = t[ai];
                    if ta > csp {
                        let q = (csp - ta) / resp; // negative: cooling
                        for i in 0..n {
                            t[i] += q * solver.air_response[&ai][i];
                        }
                        out.cooling_wh[zi] += -q * dt / 3600.0;
                    } else if ta < hsp {
                        let q = (hsp - ta) / resp; // positive: heating
                        for i in 0..n {
                            t[i] += q * solver.air_response[&ai][i];
                        }
                        out.heating_wh[zi] += q * dt / 3600.0;
                    }
                }
            }
        }
        temps = t;
        out.air_temps
            .push(zone_ids.iter().map(|z| temps[net.air[z]]).collect());
        if keep_nodes {
            out.node_temps.push(temps.clone());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Structural helpers
// ---------------------------------------------------------------------------

/// Series UA for one surface chain: walk boundary -> ext -> layers -> int ->
/// air over the named conductive edges and sum resistances. Returns
/// (key, ua_w_per_k, boundary label).
fn surface_uas(net: &Compiled) -> Vec<(String, f64, String)> {
    // adjacency over named edges
    let mut adj: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    for (a, b, g) in &net.named_edges {
        adj.entry(a.clone()).or_default().push((b.clone(), *g));
        adj.entry(b.clone()).or_default().push((a.clone(), *g));
    }
    let mut out = Vec::new();
    for name in &net.names {
        if !name.ends_with(":int") {
            continue;
        }
        // chain prefix: everything before ":int"
        let prefix = name.trim_end_matches(":int").to_string();
        let ext = format!("{prefix}:ext");
        // path: boundary/ext ... -> int -> air. Resistances from ext to int
        // plus the interior film edge int->air, plus exterior film if the
        // ext node has an ambient edge.
        let mut r_total = 0.0f64;
        let mut boundary_label = "ground".to_string();
        // exterior film (ambient -> ext), absent for ground-coupled floors
        if let Some(es) = adj.get(&ext) {
            for (to, g) in es {
                if to == "ambient" {
                    r_total += 1.0 / g;
                    boundary_label = "ambient".to_string();
                }
            }
        }
        // ext -> layer-0 -> ... -> int: collect layer nodes for this prefix
        let mut layers: Vec<String> = net
            .names
            .iter()
            .filter(|nm| nm.starts_with(&format!("{prefix}:layer-")))
            .cloned()
            .collect();
        layers.sort();
        let mut chain: Vec<String> = vec![ext.clone()];
        chain.extend(layers.iter().cloned());
        chain.push(name.clone());
        let mut ok = true;
        for w in chain.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            match adj.get(a).and_then(|es| es.iter().find(|(to, _)| to == b)) {
                Some((_, g)) => r_total += 1.0 / g,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        // interior film int -> air
        if let Some(es) = adj.get(name) {
            for (to, g) in es {
                if to.ends_with(":air") {
                    r_total += 1.0 / g;
                }
            }
        }
        if ok && r_total > 0.0 {
            out.push((prefix, 1.0 / r_total, boundary_label));
        }
    }
    out
}

/// Effective steady conductance between two air nodes through the compiled
/// network with every other coupling removed: solve the subnetwork formed by
/// the named path airA -> intA -> layers -> intB -> airB in series.
fn partition_series_g(net: &Compiled, surf_prefix: &str) -> Option<f64> {
    let mut adj: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    for (a, b, g) in &net.named_edges {
        adj.entry(a.clone()).or_default().push((b.clone(), *g));
        adj.entry(b.clone()).or_default().push((a.clone(), *g));
    }
    let int_a = format!("zone-0:{surf_prefix}:int");
    let int_b = format!("zone-1:{surf_prefix}:int");
    let mut r = 0.0f64;
    // film A: air -> int_a
    let g_film = |from: &str, to: &str| -> Option<f64> {
        adj.get(from)
            .and_then(|es| es.iter().find(|(t, _)| t == to).map(|(_, g)| *g))
    };
    r += 1.0 / g_film("zone-0:air", &int_a)?;
    // layers between int_a and int_b
    let mut layers: Vec<String> = net
        .names
        .iter()
        .filter(|nm| nm.starts_with(&format!("{surf_prefix}:layer-")))
        .cloned()
        .collect();
    layers.sort();
    let mut chain: Vec<String> = vec![int_a.clone()];
    chain.extend(layers.iter().cloned());
    chain.push(int_b.clone());
    for w in chain.windows(2) {
        r += 1.0 / g_film(&w[0], &w[1])?;
    }
    r += 1.0 / g_film(&int_b, "zone-1:air")?;
    Some(1.0 / r)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// The spike measurement test
// ---------------------------------------------------------------------------

#[test]
fn spike_4903_measurements() {
    let out_path = std::env::var("SPIKE4903_OUT")
        .unwrap_or_else(|_| "/tmp/spike4903_results.json".to_string());
    let mut j: Vec<String> = Vec::new(); // JSON fragments
    let push = |j: &mut Vec<String>, s: String| j.push(s);

    // ----- Case 600 graph -----
    let spec600 = ASHRAE140Case::Case600.spec();
    let ctx =
        fluxion::topology::TopologyContext::new("ASHRAE 140 Case 600", "ashrae-140-registry:600");
    let t0 = Instant::now();
    let graph600 = case_topology_graph(&spec600, &ctx);
    let net600 = compile(&graph600);
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    push(
        &mut j,
        format!(
            "\"case600_graph\": {{\"nodes\": {}, \"edges\": {}, \"unknowns\": {}, \"conductive_edges_used\": {}, \"boundary_couplings\": {}, \"merged_window_links\": {}, \"eliminated_mass_nodes\": {}, \"dropped_longwave_no_conductance\": {}, \"dropped_longwave_to_mass\": {}, \"dropped_other\": {}, \"compile_ms\": {:.3}}}",
            net600.stats.nodes_in,
            net600.stats.edges_in,
            net600.stats.unknowns,
            net600.stats.conductive_edges_used,
            net600.stats.boundary_couplings,
            net600.stats.merged_window_links,
            net600.stats.eliminated_mass_nodes,
            net600.stats.dropped_longwave_no_conductance,
            net600.stats.dropped_longwave_to_mass,
            net600.stats.dropped_other,
            compile_ms
        ),
    );

    // Structural: per-surface UAs from the graph.
    let uas = surface_uas(&net600);
    let ua_amb: f64 = uas
        .iter()
        .filter(|(_, _, b)| b == "ambient")
        .map(|(_, u, _)| u)
        .sum();
    let ua_gnd: f64 = uas
        .iter()
        .filter(|(_, _, b)| b == "ground")
        .map(|(_, u, _)| u)
        .sum();
    let ua_list: Vec<String> = uas
        .iter()
        .map(|(k, u, b)| format!("\"{k}\": [{u:.4}, \"{b}\"]"))
        .collect();
    push(
        &mut j,
        format!(
            "\"case600_graph_uas\": {{{}}}, \"graph_ua_ambient_opaque\": {:.4}, \"graph_ua_ground\": {:.4}",
            ua_list.join(", "),
            ua_amb,
            ua_gnd
        ),
    );
    // Window conductance straight from the graph's window conduction edge.
    let g_window: f64 = graph600
        .edges
        .iter()
        .filter(|e| {
            e.coupling_type == TopologyEdgeKind::Conduction
                && (e.source_id.contains("window") || e.target_id.contains("window"))
        })
        .filter_map(|e| e.conductance_w_per_k)
        .sum();
    push(&mut j, format!("\"graph_window_g\": {:.4}", g_window));
    let graph_cap_total: f64 = net600.cap.iter().sum();
    push(
        &mut j,
        format!(
            "\"graph_total_capacitance_j_per_k\": {:.1}",
            graph_cap_total
        ),
    );

    // ----- Production structural fields -----
    let prod600 = Case600Model::new();
    let c = &prod600.model.conduction;
    let prod_fields = format!(
        "\"production_case600model\": {{\"h_tr_em\": {:.4}, \"h_tr_ms\": {:.4}, \"h_tr_is\": {:.4}, \"h_tr_w\": {:.4}, \"h_ve\": {:.4}, \"h_tr_floor\": {:.4}, \"thermal_capacitance\": {:.1}}}",
        c.h_tr_em.as_ref()[0],
        c.h_tr_ms.as_ref()[0],
        c.h_tr_is.as_ref()[0],
        c.h_tr_w.as_ref()[0],
        c.h_ve.as_ref()[0],
        c.h_tr_floor.as_ref()[0],
        prod600.model.mass.thermal_capacitance.as_ref()[0],
    );
    push(&mut j, prod_fields);
    let spec_model =
        ThermalModel::<VectorField>::from_spec_with_selector(&spec600, &ThermalSelector::default())
            .expect("from_spec case 600");
    let c2 = &spec_model.conduction;
    push(
        &mut j,
        format!(
            "\"production_from_spec600\": {{\"h_tr_em\": {:.4}, \"h_tr_ms\": {:.4}, \"h_tr_is\": {:.4}, \"h_tr_w\": {:.4}, \"h_ve\": {:.4}, \"h_tr_floor\": {:.4}, \"thermal_capacitance\": {:.1}}}",
            c2.h_tr_em.as_ref()[0],
            c2.h_tr_ms.as_ref()[0],
            c2.h_tr_is.as_ref()[0],
            c2.h_tr_w.as_ref()[0],
            c2.h_ve.as_ref()[0],
            c2.h_tr_floor.as_ref()[0],
            spec_model.mass.thermal_capacitance.as_ref()[0],
        ),
    );

    // ----- Annual forcing (identical to Case600Model::simulate_year) -----
    let weather = DenverTmyWeather::new();
    let window = WindowProperties::double_clear(12.0);
    let mut forcing: Vec<(f64, f64, Vec<f64>)> = Vec::with_capacity(8760);
    for step in 0..8760usize {
        let wd = weather.get_hourly_data(step).unwrap();
        let day_of_year = step / 24 + 1;
        let hour_of_day = step % 24;
        let (_, _, solar) = calculate_hourly_solar(
            39.7392,
            -104.9903,
            2024,
            (day_of_year as u32) / 30 + 1,
            day_of_year as u32,
            hour_of_day as f64 + 0.5,
            wd.dni,
            wd.dhi,
            &window,
            None,
            None,
            &[],
            Orientation::South,
            Some(0.2),
            None,
            1.0,
        );
        forcing.push((wd.dry_bulb_temp, solar.total_gain_w, vec![200.0]));
    }

    // Graph annual runs (timed, 3 reps).
    let solver600 = Solver::new(&net600, 3600.0);
    let mut graph_times = Vec::new();
    let mut graph_run = None;
    for _ in 0..3 {
        let t = Instant::now();
        let r = run_network(&net600, &solver600, 3600.0, &forcing, true, false);
        graph_times.push(t.elapsed().as_secs_f64());
        graph_run = Some(r);
    }
    let graph_run = graph_run.unwrap();
    let graph_heat_mwh = graph_run.heating_wh[0] / 1.0e6;
    let graph_cool_mwh = graph_run.cooling_wh[0] / 1.0e6;

    // Production annual runs (timed, 3 reps).
    let mut prod_times = Vec::new();
    let mut prod_run = None;
    for _ in 0..3 {
        let t = Instant::now();
        let mut m = Case600Model::new();
        let r = m.simulate_year();
        prod_times.push(t.elapsed().as_secs_f64());
        prod_run = Some(r);
    }
    let prod_run = prod_run.unwrap();

    // Temperature comparison.
    let gt: Vec<f64> = graph_run.air_temps.iter().map(|v| v[0]).collect();
    let pt = &prod_run.hourly_temperatures;
    let mut se = 0.0f64;
    let mut maxd = 0.0f64;
    for i in 0..8760 {
        let d = gt[i] - pt[i];
        se += d * d;
        maxd = maxd.max(d.abs());
    }
    let rmse = (se / 8760.0).sqrt();
    push(
        &mut j,
        format!(
            "\"case600_annual\": {{\"graph_heating_mwh\": {:.4}, \"graph_cooling_mwh\": {:.4}, \"prod_heating_mwh\": {:.4}, \"prod_cooling_mwh\": {:.4}, \"heating_diff_pct\": {:.3}, \"cooling_diff_pct\": {:.3}, \"temp_rmse_k\": {:.4}, \"temp_max_abs_delta_k\": {:.4}, \"graph_run_s_median\": {:.3}, \"prod_run_s_median\": {:.3}, \"graph_run_s_all\": [{}], \"prod_run_s_all\": [{}]}}",
            graph_heat_mwh,
            graph_cool_mwh,
            prod_run.annual_heating_mwh,
            prod_run.annual_cooling_mwh,
            100.0 * (graph_heat_mwh - prod_run.annual_heating_mwh) / prod_run.annual_heating_mwh,
            100.0 * (graph_cool_mwh - prod_run.annual_cooling_mwh) / prod_run.annual_cooling_mwh,
            rmse,
            maxd,
            median(graph_times.clone()),
            median(prod_times.clone()),
            fmt_arr(&graph_times),
            fmt_arr(&prod_times),
        ),
    );

    // ----- Variant B: corrected layer-to-layer conductances -----
    let (net600b, n_corr) = compile_corrected(&graph600);
    let uas_b = surface_uas(&net600b);
    let ua_amb_b: f64 = uas_b
        .iter()
        .filter(|(_, _, b)| b == "ambient")
        .map(|(_, u, _)| u)
        .sum();
    let ua_gnd_b: f64 = uas_b
        .iter()
        .filter(|(_, _, b)| b == "ground")
        .map(|(_, u, _)| u)
        .sum();
    let solver600b = Solver::new(&net600b, 3600.0);
    let run_b = run_network(&net600b, &solver600b, 3600.0, &forcing, true, false);
    let b_heat = run_b.heating_wh[0] / 1.0e6;
    let b_cool = run_b.cooling_wh[0] / 1.0e6;
    let bt: Vec<f64> = run_b.air_temps.iter().map(|v| v[0]).collect();
    let mut se_b = 0.0f64;
    let mut maxd_b = 0.0f64;
    for i in 0..8760 {
        let d = bt[i] - pt[i];
        se_b += d * d;
        maxd_b = maxd_b.max(d.abs());
    }
    push(
        &mut j,
        format!(
            "\"case600_variant_b\": {{\"corrected_edges\": {}, \"ua_ambient_opaque\": {:.4}, \"ua_ground\": {:.4}, \"heating_mwh\": {:.4}, \"cooling_mwh\": {:.4}, \"temp_rmse_k_vs_case600model\": {:.4}, \"temp_max_abs_delta_k\": {:.4}}}",
            n_corr,
            ua_amb_b,
            ua_gnd_b,
            b_heat,
            b_cool,
            (se_b / 8760.0).sqrt(),
            maxd_b
        ),
    );

    // ----- Production from_spec annual run (primary production reference) --
    // Same forcing as Case600Model::simulate_year: total gains (internal +
    // transmitted solar) as W/m2 of floor area through set_loads, outdoor
    // dry-bulb per hour, HVAC energy returned by step_physics (kWh, positive
    // = heating).
    let mut fs_times = Vec::new();
    let mut fs_heat = 0.0f64;
    let mut fs_cool = 0.0f64;
    let mut fs_temps: Vec<f64> = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        let mut m = ThermalModel::<VectorField>::from_spec_with_selector(
            &spec600,
            &ThermalSelector::default(),
        )
        .expect("from_spec case 600 annual");
        let mut heat_j = 0.0f64;
        let mut cool_j = 0.0f64;
        let mut temps = Vec::with_capacity(8760);
        for (step, (amb, solar_w, gains)) in forcing.iter().enumerate() {
            let total_w = gains[0] + solar_w;
            m.set_loads(&[total_w / 48.0]);
            let kwh = m.step_physics(step, *amb, 3600.0);
            if kwh > 0.0 {
                heat_j += kwh * 3.6e6;
            } else {
                cool_j += (-kwh) * 3.6e6;
            }
            temps.push(m.get_temperatures()[0]);
        }
        fs_times.push(t.elapsed().as_secs_f64());
        fs_heat = heat_j / 3.6e9;
        fs_cool = cool_j / 3.6e9;
        fs_temps = temps;
    }
    let cmp = |graph: &[f64]| -> (f64, f64) {
        let mut se = 0.0f64;
        let mut mx = 0.0f64;
        for i in 0..8760 {
            let d = graph[i] - fs_temps[i];
            se += d * d;
            mx = mx.max(d.abs());
        }
        ((se / 8760.0).sqrt(), mx)
    };
    let (rmse_a_fs, max_a_fs) = cmp(&gt);
    let (rmse_b_fs, max_b_fs) = cmp(&bt);
    push(
        &mut j,
        format!(
            "\"case600_from_spec_annual\": {{\"heating_mwh\": {:.4}, \"cooling_mwh\": {:.4}, \"run_s_median\": {:.3}, \"variant_a_heating_diff_pct\": {:.3}, \"variant_a_cooling_diff_pct\": {:.3}, \"variant_a_temp_rmse_k\": {:.4}, \"variant_a_temp_max_abs_delta_k\": {:.4}, \"variant_b_heating_diff_pct\": {:.3}, \"variant_b_cooling_diff_pct\": {:.3}, \"variant_b_temp_rmse_k\": {:.4}, \"variant_b_temp_max_abs_delta_k\": {:.4}}}",
            fs_heat,
            fs_cool,
            median(fs_times),
            100.0 * (graph_heat_mwh - fs_heat) / fs_heat,
            100.0 * (graph_cool_mwh - fs_cool) / fs_cool,
            rmse_a_fs,
            max_a_fs,
            100.0 * (b_heat - fs_heat) / fs_heat,
            100.0 * (b_cool - fs_cool) / fs_cool,
            rmse_b_fs,
            max_b_fs
        ),
    );

    // ----- Graph steady-state self-check (validates the compiler) -----
    // Constant ambient -10 C, no gains or solar, HVAC off, 720 h. The air
    // temperature must converge to the UA-weighted boundary average.
    let ss_forcing: Vec<(f64, f64, Vec<f64>)> = (0..720).map(|_| (-10.0, 0.0, vec![0.0])).collect();
    let ss = run_network(&net600, &solver600, 3600.0, &ss_forcing, false, false);
    let ss_graph = ss.air_temps[719][0];
    // Analytic: flows through opaque-to-ambient UA, window G, infiltration
    // (boundary couplings on the air node), and floor UA to ground.
    // Direct ambient couplings on the air node itself: the merged window
    // conductance plus infiltration. (Other ambient boundary couplings sit
    // on exterior film nodes and are already inside the series UAs.)
    let air_idx = net600.air["zone-0:air"];
    let g_air_ambient: f64 = net600
        .bounds
        .iter()
        .filter(|(i, _, b)| *i == air_idx && matches!(b, Boundary::Ambient))
        .map(|(_, g, _)| g)
        .sum();
    let t_analytic =
        (ua_amb * -10.0 + g_air_ambient * -10.0 + ua_gnd * 9.4) / (ua_amb + g_air_ambient + ua_gnd);
    push(
        &mut j,
        format!(
            "\"case600_steady_state\": {{\"graph_air_c\": {:.4}, \"analytic_air_c\": {:.4}, \"abs_diff_k\": {:.5}, \"air_node_ambient_boundary_g\": {:.4}}}",
            ss_graph,
            t_analytic,
            (ss_graph - t_analytic).abs(),
            g_air_ambient
        ),
    );

    // ----- Two-zone capability case -----
    let mut spec2 = spec600.clone();
    spec2.case_id = "SPIKE4903-2Z".to_string();
    spec2.num_zones = 2;
    spec2.geometry = vec![spec600.geometry[0].clone(), spec600.geometry[0].clone()];
    spec2.windows = vec![spec600.windows[0].clone(), Vec::new()];
    spec2.internal_loads = vec![spec600.internal_loads[0].clone(), None];
    spec2.hvac = vec![spec600.hvac[0].clone(), spec600.hvac[0].clone()];
    let partition_area = 6.0 * 2.7; // the shared 6 m wall, full height
    spec2.common_walls = vec![CommonWall::new(
        0,
        1,
        partition_area,
        spec600.construction.wall.clone(),
    )];
    let ctx2 = fluxion::topology::TopologyContext::new("spike two-zone", "spike-4903");
    let graph2 = case_topology_graph(&spec2, &ctx2);
    let net2 = compile(&graph2);
    let g_part = partition_series_g(&net2, "common-wall");
    let cw = &spec2.common_walls[0];
    push(
        &mut j,
        format!(
            "\"twozone_graph\": {{\"nodes\": {}, \"edges\": {}, \"unknowns\": {}, \"partition_series_g_w_per_k\": {:.4}, \"commonwall_conductance_api_w_per_k\": {:.4}, \"partition_area_m2\": {:.2}}}",
            net2.stats.nodes_in,
            net2.stats.edges_in,
            net2.stats.unknowns,
            g_part.unwrap_or(f64::NAN),
            cw.conductance(),
            partition_area,
        ),
    );

    // Two-zone graph run: constant -5 C ambient, zone A gains only, no
    // solar, HVAC off, 30 days. With and without the partition.
    let solver2 = Solver::new(&net2, 3600.0);
    let f2: Vec<(f64, f64, Vec<f64>)> = (0..720).map(|_| (-5.0, 0.0, vec![200.0])).collect();
    let r2 = run_network(&net2, &solver2, 3600.0, &f2, false, true);
    let int_a_idx = net2
        .names
        .iter()
        .position(|n| n == "zone-0:common-wall:int")
        .unwrap();
    let g_film_a = net2
        .named_edges
        .iter()
        .find(|(a, b, _)| a == "zone-0:air" && b == "zone-0:common-wall:int")
        .map(|(_, _, g)| *g)
        .unwrap();
    let mut flow_sum = 0.0f64;
    let tail = 168; // last 7 days
    for s in 720 - tail..720 {
        let ta = r2.node_temps[s][net2.air["zone-0:air"]];
        let ti = r2.node_temps[s][int_a_idx];
        flow_sum += g_film_a * (ta - ti);
    }
    let flow_mean = flow_sum / tail as f64;
    let tb_with: f64 = r2.air_temps[720 - tail..].iter().map(|v| v[1]).sum::<f64>() / tail as f64;
    let ta_with: f64 = r2.air_temps[720 - tail..].iter().map(|v| v[0]).sum::<f64>() / tail as f64;

    // Control: same spec, no common wall.
    let mut spec2b = spec2.clone();
    spec2b.common_walls = Vec::new();
    let graph2b = case_topology_graph(&spec2b, &ctx2);
    let net2b = compile(&graph2b);
    let solver2b = Solver::new(&net2b, 3600.0);
    let r2b = run_network(&net2b, &solver2b, 3600.0, &f2, false, false);
    let tb_without: f64 = r2b.air_temps[720 - tail..]
        .iter()
        .map(|v| v[1])
        .sum::<f64>()
        / tail as f64;
    push(
        &mut j,
        format!(
            "\"twozone_graph_run\": {{\"zone_a_mean_c_last7d\": {:.3}, \"zone_b_mean_c_with_partition\": {:.3}, \"zone_b_mean_c_without_partition\": {:.3}, \"zone_b_warming_k\": {:.3}, \"interzone_flow_mean_w_last7d\": {:.2}}}",
            ta_with,
            tb_with,
            tb_without,
            tb_with - tb_without,
            flow_mean
        ),
    );

    // Two-zone variant B (corrected layer-to-layer conductances).
    let (net2c, n_corr2) = compile_corrected(&graph2);
    let g_part_b = partition_series_g(&net2c, "common-wall");
    let solver2c = Solver::new(&net2c, 3600.0);
    let r2c = run_network(&net2c, &solver2c, 3600.0, &f2, false, true);
    let int_a_idx_c = net2c
        .names
        .iter()
        .position(|n| n == "zone-0:common-wall:int")
        .unwrap();
    let g_film_a_c = net2c
        .named_edges
        .iter()
        .find(|(a, b, _)| a == "zone-0:air" && b == "zone-0:common-wall:int")
        .map(|(_, _, g)| *g)
        .unwrap();
    let mut flow_sum_c = 0.0f64;
    for s in 720 - tail..720 {
        let ta = r2c.node_temps[s][net2c.air["zone-0:air"]];
        let ti = r2c.node_temps[s][int_a_idx_c];
        flow_sum_c += g_film_a_c * (ta - ti);
    }
    // Corrected no-partition control, so variant B warming is a clean pair.
    let (net2d, _) = compile_corrected(&graph2b);
    let solver2d = Solver::new(&net2d, 3600.0);
    let r2d = run_network(&net2d, &solver2d, 3600.0, &f2, false, false);
    let tb_without_c: f64 = r2d.air_temps[720 - tail..]
        .iter()
        .map(|v| v[1])
        .sum::<f64>()
        / tail as f64;
    let tb_with_c: f64 = r2c.air_temps[720 - tail..]
        .iter()
        .map(|v| v[1])
        .sum::<f64>()
        / tail as f64;
    let ta_with_c: f64 = r2c.air_temps[720 - tail..]
        .iter()
        .map(|v| v[0])
        .sum::<f64>()
        / tail as f64;
    push(
        &mut j,
        format!(
            "\"twozone_graph_variant_b\": {{\"corrected_edges\": {}, \"partition_series_g_w_per_k\": {:.4}, \"zone_a_mean_c_last7d\": {:.3}, \"zone_b_mean_c_with_partition\": {:.3}, \"zone_b_mean_c_without_partition_corrected\": {:.3}, \"zone_b_warming_k\": {:.3}, \"interzone_flow_mean_w_last7d\": {:.2}}}",
            n_corr2,
            g_part_b.unwrap_or(f64::NAN),
            ta_with_c,
            tb_with_c,
            tb_without_c,
            tb_with_c - tb_without_c,
            flow_sum_c / tail as f64
        ),
    );

    // Production two-zone run on the same spec (from_spec path), same
    // forcing as far as the engine API allows: constant outdoor -5 C,
    // loads 200 W in zone A only (W/m2 of floor area), setpoints widened
    // so HVAC never fires, no solar gains set.
    let prod_twozone = |spec: &CaseSpec| -> Option<Vec<f64>> {
        let spec = spec.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut m = ThermalModel::<VectorField>::from_spec_with_selector(
                &spec,
                &ThermalSelector::default(),
            )
            .expect("from_spec two-zone");
            m.setpoints.heating_setpoint = -60.0;
            m.setpoints.cooling_setpoint = 120.0;
            m.setpoints.heating_setpoints = VectorField::from_scalar(-60.0, 2);
            m.setpoints.cooling_setpoints = VectorField::from_scalar(120.0, 2);
            let mut last = Vec::new();
            for step in 0..720usize {
                m.set_loads(&[200.0 / 48.0, 0.0]);
                m.step_physics(step, -5.0, 3600.0);
                if step >= 720 - 168 {
                    last.push(m.get_temperatures());
                }
            }
            let na = last.len() as f64;
            vec![
                last.iter().map(|t| t[0]).sum::<f64>() / na,
                last.iter().map(|t| t[1]).sum::<f64>() / na,
            ]
        }));
        r.ok()
    };
    let p_with = prod_twozone(&spec2);
    let p_without = prod_twozone(&spec2b);
    match (p_with, p_without) {
        (Some(w), Some(wo)) => push(
            &mut j,
            format!(
                "\"twozone_production_from_spec\": {{\"ran\": true, \"zone_a_mean_c\": {:.3}, \"zone_b_mean_c_with_partition\": {:.3}, \"zone_b_mean_c_without_partition\": {:.3}, \"zone_b_warming_k\": {:.3}}}",
                w[0], w[1], wo[1], w[1] - wo[1]
            ),
        ),
        _ => push(
            &mut j,
            "\"twozone_production_from_spec\": {\"ran\": false}".to_string(),
        ),
    }

    let json = format!("{{\n{}\n}}", j.join(",\n"));
    std::fs::write(&out_path, &json).unwrap();
    println!("{json}");
}
