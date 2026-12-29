// Copyright 2026 Fluxion. All rights reserved.
// SPDX-License-Identifier: MIT

//! Maps an [`IfcModel`] onto a Fluxion [`SimulationSchemaV1`].
//!
//! # Mapping rules (issue #1343)
//!
//! | IFC entity                                  | SimulationSchema target                   |
//! |---------------------------------------------|-------------------------------------------|
//! | `IfcSpace`                                  | [`ZoneGeometry`] (default 24 m² floor area if footprint can't be resolved) |
//! | `IfcWall` (envelope)                        | [`ConstructionSet::wall`] — the first wall with a material association that is not labelled as an interior partition |
//! | `IfcWall` (interior partition, or no material association) | [`ConstructionSet::interzone`] — never the envelope construction (issue #4879) |
//! | `IfcSlab` (`.FLOOR.`) / `IfcRoof`           | [`ConstructionSet::floor`] / [`ConstructionSet::roof`] |
//! | `IfcMaterialLayer` via `IfcMaterialLayerSetUsage` → `IfcMaterialLayerSet` → `IfcRelAssociatesMaterial` | Material layers of the matching [`SurfaceConstruction`] (one layer per `IfcMaterialLayer`) |
//! | *(no material association in the file)*     | placeholder construction, flagged [`SurfaceConstruction::is_placeholder`] (issue #4879) |
//!
//! # Out of scope
//!
//! - Per-wall geometry (vertices, openings, etc.). The per-surface
//!   conduction solver reads its own geometry from the IFC file at
//!   simulation time. The scaffold only needs to populate *envelope
//!   counts* and *material layering*.
//! - Windows and doors are **parsed and counted**, but they are not
//!   represented in the schema geometry: the import drops them. The
//!   [`SchemaMetadata`] description produced by [`IfcToSchema::convert`]
//!   reports how many `IfcWindow` / `IfcDoor` entities were parsed so
//!   the loss is explicit instead of silent (issue #4878).
//! - Per-wall glazing records (a [`SurfaceConstruction::window`] entry
//!   per wall carrying the openings of that wall) are deferred to the
//!   per-wall glazing design (issue #4875 / PR #4881).
//! - HVAC and property sets — see issue #1343 scope.
//!
//! # Floor area resolution (issue #4877)
//!
//! A zone's floor area is resolved in this order:
//!
//! 1. **Declared quantity** — the space's `Qto_SpaceBaseQuantities`
//!    (reached through `IfcRelDefinesByProperties` →
//!    `IfcElementQuantity` → `IfcQuantityArea`). `GrossFloorArea` is
//!    preferred over `NetFloorArea`: gross area includes internal
//!    partitions and circulation, so it is the closer match for the
//!    footprint a thermal zone actually occupies, while net area
//!    excludes them. Quantity values carry their own area unit
//!    context, so they are **never** scaled by the file's length-unit
//!    factor (that factor applies to lengths, not to the declared
//!    area measures).
//! 2. **Footprint geometry** — the extruded `IfcRectangleProfileDef`
//!    footprint of `IfcSpace.Representation`, decoded by
//!    [`super::geometry::extract_space_floor_area`] (metres, after the
//!    file's length unit is applied).
//! 3. **Fallback** — the *labelled* 24 m² default
//!    ([`super::geometry::FALLBACK_ZONE_FLOOR_AREA_M2`]), used only when
//!    the file declares neither a quantity nor a decodable footprint.
//!    It is never presented as a measurement: the import metadata
//!    description reports how many zones fell back to it.
//!
//! # Storey handling (issue #4877)
//!
//! `SimulationSchemaV1` carries no per-zone storey field, so the
//! storey assignment resolved from `IfcRelAggregates` /
//! `IfcRelContainedInSpatialStructure` is **dropped** — and reported
//! as dropped in the import metadata description. The storey *count*
//! survives: `geometry.number_of_floors` is the number of
//! `IfcBuildingStorey` entities in the source model (1 when the file
//! declares none) — never the zone count.
//!
//! # Construction provenance and interior walls (issue #4879)
//!
//! Two importer behaviours are made explicit instead of silent:
//!
//! - **Placeholder constructions.** When a wall / roof / floor has no
//!   material association in the file, the mapper substitutes a
//!   placeholder assembly. The placeholder is flagged
//!   [`SurfaceConstruction::is_placeholder`] and named
//!   `"<Surface> (placeholder - no material association in file)"`, so a
//!   downstream consumer can tell a placeholder apart from file data.
//! - **Interior walls.** The envelope construction is built from the
//!   first wall that carries a material association and is not labelled
//!   as an interior partition. Walls labelled as partitions and walls
//!   with no material association are represented by
//!   [`ConstructionSet::interzone`] — from file data when the file
//!   provides it, otherwise from a flagged placeholder. They never
//!   inherit the envelope construction. The import metadata records how
//!   many walls were affected and which limitation applies.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::api::schema::{
    ConstructionSet, Geometry, ScheduleSet, SchemaMetadata, SimulationOutput, SimulationSchemaV1,
    SurfaceConstruction, WeatherData, ZoneGeometry,
};
use crate::interop::gbxml::{export_gbxml, import_gbxml};
use crate::sim::construction::ConstructionLayer;

use super::error::IfcError;
use super::geometry::{resolve_space_floor_area, FloorAreaSource, FALLBACK_ZONE_FLOOR_AREA_M2};
use super::parser::{IfcModel, IfcSpace, MaterialLayerSpec};

/// Default zone height when no per-space extrusion height is available.
const DEFAULT_ZONE_HEIGHT_M: f64 = 2.7;

/// Builder for converting IFC4 models into Fluxion schemas.
///
/// Idiomatic usage is via [`import_ifc`] / [`IfcParser::from_path`], but
/// constructing a builder directly is supported for unit tests.
#[derive(Debug, Default)]
pub struct IfcToSchema;

impl IfcToSchema {
    /// Construct a new mapper.
    pub fn new() -> Self {
        Self
    }

    /// Convert an [`IfcModel`] into a [`SimulationSchemaV1`].
    ///
    /// Validates that:
    /// - The schema version is `'IFC4'` (already enforced by the parser).
    /// - There is at least one `IfcSpace` (an IFC file without spaces is
    ///   not a building model).
    ///
    /// Material resolution:
    /// - For each wall/slab/roof, walk the matching `IfcRelAssociatesMaterial`
    ///   → `IfcMaterialLayerSetUsage` → `IfcMaterialLayerSet` → list of
    ///   `IfcMaterialLayer` → list of `IfcMaterial` names.
    /// - Build a [`ConstructionLayer`] for each `IfcMaterialLayer` using
    ///   the material name and the recorded thickness. Default
    ///   conductivity / density / specific heat are used since the
    ///   scaffold does not consume property sets.
    /// - A surface with no material association yields a placeholder
    ///   construction flagged [`SurfaceConstruction::is_placeholder`]
    ///   (issue #4879); walls without material data are represented by
    ///   [`ConstructionSet::interzone`] and never inherit the envelope
    ///   construction.
    pub fn convert(&self, model: &IfcModel) -> Result<SimulationSchemaV1, IfcError> {
        if model.spaces.is_empty() {
            return Err(IfcError::conversion_error(
                "no IfcSpace entities found — cannot build a thermal model",
            ));
        }

        // Zone floor areas are resolved per space (issue #4877): declared
        // `Qto_SpaceBaseQuantities` first, footprint geometry second, the
        // labelled 24 m² fallback last.
        let mut zones: Vec<ZoneGeometry> = Vec::with_capacity(model.spaces.len());
        let mut area_sources: HashMap<FloorAreaSource, usize> = HashMap::new();
        for space in &model.spaces {
            let (zone, source) = build_zone_geometry(model, space);
            *area_sources.entry(source).or_insert(0) += 1;
            zones.push(zone);
        }
        let geometry = build_geometry(zones, number_of_floors(model));

        let wall_constructions = resolve_wall_constructions(model);
        let roof_construction = resolve_roof_construction(model);
        let floor_construction = resolve_floor_construction(model);

        // Issue #4879 — record the provenance of the imported
        // constructions in the import metadata so a consumer can tell a
        // placeholder from file data even without reading the flag.
        let mut description = format!(
            "Imported from IFC4 STEP file. {} wall(s), {} slab(s), {} roof(s), {} space(s). \
             {} window(s) and {} door(s) parsed; openings are not represented in the schema \
             geometry and are dropped on import (issue #4878).",
            model.walls.len(),
            model.slabs.len(),
            model.roofs.len(),
            model.spaces.len(),
            model.windows.len(),
            model.doors.len()
        );
        let placeholder_count = [
            wall_constructions.exterior.is_placeholder,
            roof_construction.is_placeholder,
            floor_construction.is_placeholder,
            wall_constructions
                .interzone
                .as_ref()
                .is_some_and(|c| c.is_placeholder),
        ]
        .iter()
        .filter(|flag| **flag)
        .count();
        if placeholder_count > 0 {
            description.push_str(&format!(
                " {placeholder_count} construction(s) are placeholder defaults because the file carried no material association for them; they are flagged `is_placeholder`."
            ));
        }
        if wall_constructions.interior_walls > 0 {
            description.push_str(&format!(
                " {} wall(s) are labelled as interior partitions and are mapped to the interzone construction.",
                wall_constructions.interior_walls
            ));
        }
        if wall_constructions.unassociated_walls > 0 {
            match wall_constructions.interzone.as_ref() {
                Some(c) if c.is_placeholder => {
                    description.push_str(&format!(
                        " {} wall(s) had no material association; they are represented by the interzone construction, which is a placeholder because the file carries no layer data for them. The file does not say whether those walls are interior, so this is an approximation.",
                        wall_constructions.unassociated_walls
                    ));
                }
                Some(_) => {
                    description.push_str(&format!(
                        " {} wall(s) had no material association; they are represented by the interzone construction built from the file's interior partition data instead of the envelope construction.",
                        wall_constructions.unassociated_walls
                    ));
                }
                None => {
                    description.push_str(&format!(
                        " {} wall(s) had no material association and no wall carried material data, so no envelope/interior split could be made.",
                        wall_constructions.unassociated_walls
                    ));
                }
            }
        }

        // Issue #4877 — record how the zone floor areas were resolved
        // and what happened to the per-zone storey assignment, so a
        // fallback area is never presented as a measurement and the
        // dropped assignment never disappears silently.
        description.push_str(&format!(" {}", describe_area_sources(&area_sources)));
        description.push_str(&describe_storey_handling(model));

        let constructions = ConstructionSet {
            wall: wall_constructions.exterior,
            roof: roof_construction,
            floor: floor_construction,
            interzone: wall_constructions.interzone,
        };

        let metadata = SchemaMetadata {
            name: "IFC4 STEP Import".to_string(),
            description,
            author: None,
            created_at: Some(chrono::Utc::now().format("%Y-%m-%d").to_string()),
            schema_version: crate::api::schema::SchemaVersion::V1,
        };

        Ok(SimulationSchemaV1 {
            version: crate::api::schema::SchemaVersion::V1,
            metadata,
            geometry,
            constructions,
            schedules: ScheduleSet::default(),
            weather: WeatherData::TmyLocation {
                location: "Denver, CO".to_string(),
            },
            controls: crate::api::schema::ControlSet::default(),
            output: SimulationOutput::default(),
        })
    }
}

/// Convenience wrapper: read an IFC4 STEP file and convert it.
///
/// Performs the full pipeline — [`IfcParser::from_path`] → mapper.
pub fn import_ifc(path: impl AsRef<Path>) -> Result<SimulationSchemaV1, IfcError> {
    import_ifc_with_limits(path, &fluxion_core::parser_limits::ParserLimits::default())
}

/// Convenience wrapper with explicit [`ParserLimits`] (issue #2527).
pub fn import_ifc_with_limits(
    path: impl AsRef<Path>,
    limits: &fluxion_core::parser_limits::ParserLimits,
) -> Result<SimulationSchemaV1, IfcError> {
    let path = path.as_ref();
    let model = super::parser::IfcParser::from_path_with_limits(path, limits)?;
    IfcToSchema::new().convert(&model)
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Build the [`ZoneGeometry`] for one `IfcSpace`.
///
/// The floor area is resolved by [`resolve_space_floor_area`] (declared
/// `Qto_SpaceBaseQuantities` → footprint geometry → labelled 24 m²
/// fallback); the returned [`FloorAreaSource`] is reported in the import
/// metadata description so a fallback is never presented as a measured
/// area.
fn build_zone_geometry(model: &IfcModel, space: &IfcSpace) -> (ZoneGeometry, FloorAreaSource) {
    let (floor_area, source) = resolve_space_floor_area(model, space);
    // Per-space extrusion heights are not decoded by the mapper yet
    // (issue #1121), so the default zone height is kept and the volume
    // follows the resolved floor area.
    let height = DEFAULT_ZONE_HEIGHT_M;
    let zone = ZoneGeometry {
        // Issue #4880 — prefer the human-readable `IfcSpace.LongName`;
        // fall back to `IfcSpace.Name` (the room number) when absent.
        name: space.display_name().to_string(),
        floor_area,
        volume: floor_area * height,
        height,
    };
    (zone, source)
}

/// Number of floors of the imported model.
///
/// This is the count of `IfcBuildingStorey` entities in the source file
/// (issue #4877) — *not* the zone count. Files that declare no storey
/// fall back to 1 (a single-storey model).
fn number_of_floors(model: &IfcModel) -> usize {
    model.storeys.len().max(1)
}

fn build_geometry(zones: Vec<ZoneGeometry>, number_of_floors: usize) -> Geometry {
    let total_floor_area: f64 = zones.iter().map(|z| z.floor_area).sum();
    let total_volume: f64 = zones.iter().map(|z| z.volume).sum();
    let floor_height = if total_floor_area > 0.0 {
        total_volume / total_floor_area
    } else {
        DEFAULT_ZONE_HEIGHT_M
    };
    Geometry {
        zones,
        total_floor_area,
        total_volume,
        number_of_floors,
        floor_height,
        surfaces: Vec::new(),
    }
}

/// Describe how the zone floor areas were resolved (issue #4877).
///
/// The counts make the 24 m² fallback identifiable: a zone that fell
/// back is counted here, never silently presented as a measured area.
fn describe_area_sources(sources: &HashMap<FloorAreaSource, usize>) -> String {
    let count = |source: FloorAreaSource| sources.get(&source).copied().unwrap_or(0);
    format!(
        "Zone floor areas: {} from Qto_SpaceBaseQuantities (GrossFloorArea), \
         {} from Qto_SpaceBaseQuantities (NetFloorArea), {} from footprint geometry, \
         {} from the {FALLBACK_ZONE_FLOOR_AREA_M2} m² fallback \
         (no declared quantity and no decodable footprint).",
        count(FloorAreaSource::GrossFloorAreaQuantity),
        count(FloorAreaSource::NetFloorAreaQuantity),
        count(FloorAreaSource::Footprint),
        count(FloorAreaSource::Fallback),
    )
}

/// Describe what happened to the per-zone storey assignment (issue #4877).
///
/// `SimulationSchemaV1` has no per-zone storey field, so the assignment
/// is dropped — this sentence reports that explicitly instead of
/// letting it disappear silently.
fn describe_storey_handling(model: &IfcModel) -> String {
    let storey_count = model.storeys.len();
    let assigned = resolve_storey_assignment(model);
    let spaces_with_storey = model
        .spaces
        .iter()
        .filter(|space| assigned.contains_key(&space.id))
        .count();
    if storey_count == 0 {
        return " Storey: the source model declares no IfcBuildingStorey; \
             number_of_floors = 1 (single-storey fallback). \
             Per-zone storey assignment was dropped (SimulationSchemaV1 carries no storey field)."
            .to_string();
    }
    format!(
        " Storey: {spaces_with_storey} of {} space(s) are assigned to {storey_count} \
         IfcBuildingStorey level(s) in the source model; the per-zone storey assignment \
         was dropped (SimulationSchemaV1 carries no storey field). \
         number_of_floors = {storey_count} (IfcBuildingStorey count).",
        model.spaces.len(),
    )
}

/// Resolve which storey each space belongs to (issue #4877).
///
/// Walks `IfcRelAggregates` (storey → spaces) and
/// `IfcRelContainedInSpatialStructure` (storey → spaces) and returns a
/// map from space id to storey name.
fn resolve_storey_assignment(model: &IfcModel) -> HashMap<u64, String> {
    let storey_names: HashMap<u64, &str> = model
        .storeys
        .iter()
        .map(|storey| (storey.id, storey.name.as_str()))
        .collect();
    let mut assignment: HashMap<u64, String> = HashMap::new();
    for entity in model.entities.values() {
        let (relating_id, related_ids) = match entity.name.as_str() {
            // IfcRelAggregates(GlobalId, OwnerHistory, Name, Description,
            //                   RelatingObject, RelatedObjects)
            "IFCRELAGGREGATES" => (
                super::parser::extract_nth_ref(&entity.args, 4),
                super::parser::extract_nth_ref_list(&entity.args, 5),
            ),
            // IfcRelContainedInSpatialStructure(GlobalId, OwnerHistory,
            //                   Name, Description, RelatedElements,
            //                   RelatingStructure)
            "IFCRELCONTAINEDINSPATIALSTRUCTURE" => (
                super::parser::extract_nth_ref(&entity.args, 5),
                super::parser::extract_nth_ref_list(&entity.args, 4),
            ),
            _ => continue,
        };
        let (Some(relating_id), Some(related_ids)) = (relating_id, related_ids) else {
            continue;
        };
        let Some(storey_name) = storey_names.get(&relating_id) else {
            continue;
        };
        for space_id in related_ids {
            assignment
                .entry(space_id)
                .or_insert_with(|| (*storey_name).to_string());
        }
    }
    assignment
}

/// Wall construction resolution result (issue #4879).
///
/// The envelope construction and the interior construction are kept
/// apart so that walls without material data never inherit the
/// envelope assembly.
#[derive(Debug, Clone)]
struct WallConstructions {
    /// Construction for the building envelope (exterior) walls.
    exterior: SurfaceConstruction,
    /// Construction for the interior walls — the partitions the file
    /// distinguishes from the envelope. `None` when the file makes no
    /// such distinction (every wall carries the same kind of data).
    interzone: Option<SurfaceConstruction>,
    /// Number of walls that carried no material association.
    unassociated_walls: usize,
    /// Number of walls whose label marks an interior partition.
    interior_walls: usize,
}

/// Resolve the wall constructions of a model (issue #4879).
///
/// The walls are split into
///
/// * the **envelope** — the first wall that carries a material
///   association and is not labelled as an interior partition, and
/// * the **interior group** — walls labelled as partitions plus walls
///   with no material association at all.
///
/// The interior group never inherits the envelope construction: it gets
/// its own [`ConstructionSet::interzone`] construction, built from file
/// data when the file provides it and from a flagged placeholder
/// otherwise. When the file makes no distinction (no partition label and
/// no mix of associated and unassociated walls) the interior group is
/// empty and `interzone` stays `None`.
fn resolve_wall_constructions(model: &IfcModel) -> WallConstructions {
    let mut envelope: Option<SurfaceConstruction> = None;
    let mut interior_from_file: Option<SurfaceConstruction> = None;
    let mut walls_with_data = 0usize;
    let mut unassociated_walls = 0usize;
    let mut interior_walls = 0usize;

    for wall in &model.walls {
        // An association that resolves to zero layers carries no usable
        // data either, so it is treated like a missing association.
        let construction = resolve_construction_for_product(model, wall.id, "Wall")
            .filter(|c| !c.layers.is_empty());
        let labelled_interior = is_interior_wall_label(&wall.name);
        match construction {
            Some(construction) => {
                walls_with_data += 1;
                if labelled_interior {
                    interior_walls += 1;
                    if interior_from_file.is_none() {
                        interior_from_file = Some(construction);
                    }
                } else if envelope.is_none() {
                    envelope = Some(construction);
                }
            }
            None => {
                unassociated_walls += 1;
                if labelled_interior {
                    interior_walls += 1;
                }
            }
        }
    }

    // The envelope falls back to a flagged placeholder when the file
    // carries no layer data for it.
    let exterior = envelope.unwrap_or_else(|| placeholder_construction("Wall"));

    // The interior group exists when the file distinguishes it: either a
    // wall is labelled as a partition, or some walls carry material data
    // while others do not.
    let interior_group = interior_walls > 0 || (unassociated_walls > 0 && walls_with_data > 0);
    let interzone = if interior_group {
        Some(interior_from_file.unwrap_or_else(|| placeholder_construction("Interior Wall")))
    } else {
        None
    };

    WallConstructions {
        exterior,
        interzone,
        unassociated_walls,
        interior_walls,
    }
}

/// Does the wall label mark an interior partition?
///
/// The IFC scaffold decodes `IfcWall.Name` but not `IfcWallType` (the
/// parser keeps every non-typed entity generically), so the label is the
/// only signal available for telling an interior partition from an
/// envelope wall. Matching is done on label tokens so that names such
/// as `"CurtainWall-GF-South"` stay on the envelope side.
fn is_interior_wall_label(name: &str) -> bool {
    const INTERIOR_TOKENS: [&str; 4] = ["interior", "internal", "partition", "party"];
    name.split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(|token| token.to_ascii_lowercase())
        .any(|token| INTERIOR_TOKENS.contains(&token.as_str()))
}

/// Build a clearly-marked placeholder construction (issue #4879).
///
/// The layers are the schema's generic default assembly, kept so the
/// imported model stays runnable; the [`SurfaceConstruction::is_placeholder`]
/// flag and the explicit name tell consumers that no layer data came
/// from the file.
fn placeholder_construction(label: &str) -> SurfaceConstruction {
    SurfaceConstruction {
        name: format!("{label} (placeholder - no material association in file)"),
        layers: SurfaceConstruction::default().layers,
        window: None,
        is_placeholder: true,
    }
}

/// Resolve the roof [`SurfaceConstruction`] from the first roof that
/// carries a material association.
///
/// When no roof carries one, a flagged placeholder is returned instead of
/// a silent default (issue #4879).
///
/// Issue #4878 — the roof never carries glazing: the default
/// construction would otherwise claim the default window spec
/// (12 m², U 1.5, SHGC 0.3) on a surface that cannot host it.
fn resolve_roof_construction(model: &IfcModel) -> SurfaceConstruction {
    for roof in &model.roofs {
        if let Some(c) = resolve_construction_for_product(model, roof.id, "Roof")
            .filter(|c| !c.layers.is_empty())
        {
            return without_window_spec(c);
        }
    }
    placeholder_construction("Roof")
}

/// Resolve the floor [`SurfaceConstruction`] from the first slab of
/// type `.FLOOR.` that carries a material association.
///
/// When no slab carries one, a flagged placeholder is returned instead of
/// a silent default (issue #4879).
///
/// Issue #4878 — like the roof, the floor never carries glazing: the
/// default construction would otherwise claim the default window spec
/// (12 m², U 1.5, SHGC 0.3) on a surface that cannot host it.
fn resolve_floor_construction(model: &IfcModel) -> SurfaceConstruction {
    for slab in &model.slabs {
        // The scaffold treats every slab as a floor candidate. If a
        // model explicitly tags a slab as `.ROOF.`, skip it.
        if slab.predefined_type == ".ROOF." {
            continue;
        }
        if let Some(c) = resolve_construction_for_product(model, slab.id, "Slab")
            .filter(|c| !c.layers.is_empty())
        {
            return without_window_spec(c);
        }
    }
    placeholder_construction("Floor")
}

/// Issue #4878 — clear the glazing spec of a construction on the IFC
/// import path.
///
/// [`SurfaceConstruction::default`] carries a default window (12 m²,
/// U 1.5, SHGC 0.3). A roof or a floor that fell back to that
/// default would advertise glazing it does not have, so the spec is
/// dropped here (material-derived constructions already carry
/// `window: None` from `resolve_construction_for_product`, and the
/// placeholder fallback already carries `window: None` too).
/// The wall construction is intentionally left untouched (per-wall
/// glazing records are deferred to issue #4875 / PR #4881).
fn without_window_spec(mut construction: SurfaceConstruction) -> SurfaceConstruction {
    construction.window = None;
    construction
}

/// Resolve a single product's [`SurfaceConstruction`] by walking the
/// material association chain:
///
/// `IfcRelAssociatesMaterial.RelatedObjects`
///   → `IfcMaterialLayerSetUsage`
///   → `IfcMaterialLayerSet`
///   → `[IfcMaterialLayer]`
///   → `IfcMaterial`
fn resolve_construction_for_product(
    model: &IfcModel,
    product_id: u64,
    fallback_name: &str,
) -> Option<SurfaceConstruction> {
    let association = model
        .material_associations
        .iter()
        .find(|a| a.related_object_ids.contains(&product_id))?;
    let usage_id = association.material_id;
    let layer_set_id = *model.layer_set_usage_targets.get(&usage_id)?;
    let layer_set = model.layer_sets.iter().find(|ls| ls.id == layer_set_id)?;
    let layers = collect_material_layers(model, &layer_set.layer_ids);
    let name = match layers.len() {
        0 => format!("{fallback_name} (empty)"),
        1 => format!("{fallback_name}-1Layer"),
        n => format!("{fallback_name}-{n}Layer"),
    };
    Some(SurfaceConstruction {
        name,
        layers,
        window: None,
        // Issue #4879 — the layers come from the file, so this
        // construction is not a substituted placeholder.
        is_placeholder: false,
    })
}

/// Collect [`ConstructionLayer`]s from a list of `IfcMaterialLayer`
/// ids. Layers missing from the model are silently skipped so a
/// partially-defined material chain still produces a usable (if
/// thinner) construction.
fn collect_material_layers(model: &IfcModel, layer_ids: &[u64]) -> Vec<ConstructionLayer> {
    let lookup: std::collections::HashMap<u64, &MaterialLayerSpec> =
        model.material_layers.iter().map(|l| (l.id, l)).collect();

    layer_ids
        .iter()
        .filter_map(|id| lookup.get(id).copied())
        .map(|layer| {
            let material_name = model
                .materials
                .get(&layer.material_id)
                .cloned()
                .unwrap_or_else(|| format!("Material#{}", layer.material_id));
            // The MVP scaffold does not decode property sets for
            // conductivity/density/specific heat; use conservative
            // defaults that bracket typical building materials.
            let (conductivity, density, specific_heat) = defaults_for(&material_name);
            ConstructionLayer::new(
                material_name,
                conductivity,
                density,
                specific_heat,
                layer.thickness.max(0.001),
            )
        })
        .collect()
}

/// Conservative default thermal properties for the MVP. The real
/// importer should consume `IfcMaterial` properties (or Psets); this
/// function is a placeholder that picks sensible defaults per material
/// category so the converted schema is at least numerically runnable.
fn defaults_for(material_name: &str) -> (f64, f64, f64) {
    let n = material_name.to_ascii_lowercase();
    if n.contains("concrete") {
        (1.4, 2300.0, 880.0)
    } else if n.contains("insul") || n.contains("foam") {
        (0.04, 30.0, 840.0)
    } else if n.contains("gypsum") || n.contains("plaster") {
        (0.21, 950.0, 840.0)
    } else if n.contains("wood") {
        (0.14, 500.0, 1600.0)
    } else if n.contains("steel") {
        (50.0, 7850.0, 490.0)
    } else {
        (0.5, 1000.0, 900.0)
    }
}

/// Round-trip helper used by the acceptance-criteria test:
///
/// IFC → SimulationSchema → gbXML → re-import → SimulationSchema.
///
/// The two schemas must agree on zone count and total floor area
/// within 0.5 %.
///
/// This lives in `mapping.rs` (and is re-exported via `mod.rs`) so
/// integration tests can call it without depending on the gbXML
/// writer directly.
pub fn round_trip_via_gbxml(schema: &SimulationSchemaV1) -> Result<SimulationSchemaV1, IfcError> {
    // The gbXML writer is the canonical conversion from SimulationSchema
    // to a textual format. We render to a string buffer (via a temp
    // path) and re-import.
    // Use unique temp file to avoid parallel test collisions
    let tmp = std::env::temp_dir().join(format!(
        "fluxion_ifc_roundtrip_{}_{}.gbxml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    export_gbxml(schema, &tmp)
        .map_err(|e| IfcError::conversion_error(format!("gbXML export failed: {e}")))?;
    let rt_schema = import_gbxml(&tmp)
        .map_err(|e| IfcError::conversion_error(format!("gbXML re-import failed: {e}")))?;
    let _ = fs::remove_file(&tmp);
    Ok(rt_schema)
}

/// Round-trip helper for IFC: IFC → SimulationSchema → IFC → re-import.
///
/// The two schemas must agree on zone count and total floor area
/// within 0.5 %, and material layers must be preserved.
///
/// This lives in `mapping.rs` (and is re-exported via `mod.rs`) so
/// integration tests can call it without depending on the IFC
/// writer directly.
pub fn round_trip_via_ifc(schema: &SimulationSchemaV1) -> Result<SimulationSchemaV1, IfcError> {
    // Export to IFC format and re-import
    // Use unique temp file to avoid parallel test collisions
    let tmp = std::env::temp_dir().join(format!(
        "fluxion_ifc_roundtrip_{}_{}.ifc",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    super::writer::export_ifc(schema, &tmp)
        .map_err(|e| IfcError::conversion_error(format!("IFC export failed: {e}")))?;
    let rt_schema = import_ifc(&tmp)
        .map_err(|e| IfcError::conversion_error(format!("IFC re-import failed: {e}")))?;
    let _ = fs::remove_file(&tmp);
    Ok(rt_schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interop::ifc::parser::IfcParser;
    use crate::interop::ifc::parser::{
        IfcModel, IfcRoof, IfcSlab, IfcWall, LayerSet, LayerSetUsage, MaterialAssociation,
        MaterialLayerSpec,
    };

    const SAMPLE: &str = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSPACE('0Sp4cGu1D0000000000',#2,'Zone1','Zone 1',$,$,$,$,.ELEMENT.,.INTERNAL.,$);
#10=IFCMATERIAL('Concrete',$,'concrete');
#11=IFCMATERIAL('Insulation',$,'insulation');
#20=IFCWALL('0W4llGu1D00000000000',#2,'Wall-N','Wall',$,$,$,$,.NOTDEFINED.);
#21=IFCSLAB('0Sl4bGu1D000000000000',#2,'Slab','Floor',$,$,$,$,.FLOOR.);
#22=IFCROOF('0R00fGu1D0000000000000',#2,'Roof','Roof',$,$,$,$,.NOTDEFINED.);
#30=IFCMATERIALLAYER(#10,0.100,$,'ConcreteLayer',$,$,$);
#31=IFCMATERIALLAYER(#11,0.050,$,'InsulationLayer',$,$,$);
#32=IFCMATERIALLAYER(#10,0.200,$,'SlabConcrete',$,$,$);
#33=IFCMATERIALLAYER(#11,0.100,$,'RoofInsulation',$,$,$);
#40=IFCMATERIALLAYERSET((#30,#31),'WallLayers',$);
#41=IFCMATERIALLAYERSET((#32),'SlabLayers',$);
#42=IFCMATERIALLAYERSET((#33),'RoofLayers',$);
#50=IFCMATERIALLAYERSETUSAGE(#40,.AXIS2.,.POSITIVE.,-0.075,$);
#51=IFCMATERIALLAYERSETUSAGE(#41,.AXIS3.,.POSITIVE.,0.,$);
#52=IFCMATERIALLAYERSETUSAGE(#42,.AXIS3.,.POSITIVE.,0.,$);
#60=IFCRELASSOCIATESMATERIAL('0R3lWGu1D0000000000',#2,$,$,(#20),#50);
#61=IFCRELASSOCIATESMATERIAL('0R3lSGu1D0000000000',#2,$,$,(#21),#51);
#62=IFCRELASSOCIATESMATERIAL('0R3lRGu1D0000000000',#2,$,$,(#22),#52);
ENDSEC;
END-ISO-10303-21;
";

    #[test]
    fn converts_minimal_ifc_to_schema() {
        let model = IfcParser::from_str(SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert_eq!(schema.geometry.zones.len(), 1);
        assert_eq!(schema.geometry.zones[0].name, "Zone1");
        assert!(schema.geometry.total_floor_area > 0.0);
    }

    #[test]
    fn zone_count_matches_ifc_space_count() {
        let model = IfcParser::from_str(SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert_eq!(
            schema.geometry.zones.len(),
            model.spaces.len(),
            "one zone per IfcSpace"
        );
    }

    #[test]
    fn material_layers_become_construction_layers() {
        let model = IfcParser::from_str(SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        // Wall construction has 2 layers (concrete + insulation).
        assert_eq!(schema.constructions.wall.layers.len(), 2);
        // Slab construction has 1 layer (concrete, 0.2 m).
        assert_eq!(schema.constructions.floor.layers.len(), 1);
        assert!((schema.constructions.floor.layers[0].thickness - 0.200).abs() < 1e-9);
        // Roof construction has 1 layer (insulation, 0.1 m).
        assert_eq!(schema.constructions.roof.layers.len(), 1);
        assert!((schema.constructions.roof.layers[0].thickness - 0.100).abs() < 1e-9);
    }

    #[test]
    fn zone_display_name_prefers_space_long_name() {
        // Issue #4880: the zone display name prefers `IfcSpace.LongName`
        // ('Living') while `IfcSpace.Name` ('1') stays on the space.
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSPACE('0Sp4cGu1D0000000000',#2,'1',$,$,$,$,'Living',.ELEMENT.,.INTERNAL.,$,$);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert_eq!(schema.geometry.zones.len(), 1);
        assert_eq!(schema.geometry.zones[0].name, "Living");
        assert_eq!(model.spaces[0].name, "1");
        assert_eq!(model.spaces[0].long_name.as_deref(), Some("Living"));
    }

    #[test]
    fn zone_display_name_falls_back_to_space_name_without_long_name() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSPACE('0Sp4cGu1D0000000000',#2,'1',$,$,$,$,$,.ELEMENT.,.INTERNAL.,$,$);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert_eq!(schema.geometry.zones.len(), 1);
        assert_eq!(schema.geometry.zones[0].name, "1");
        assert_eq!(model.spaces[0].long_name, None);
    }

    #[test]
    fn rejects_model_with_no_spaces() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        let err = IfcToSchema::new().convert(&model).expect_err("rejects");
        assert!(matches!(err, IfcError::Conversion(_)));
    }

    // -----------------------------------------------------------------
    // Issue #4879 — placeholder provenance and interior walls.
    // -----------------------------------------------------------------

    /// One-space model with an associated envelope wall (`Wall-North`,
    /// one concrete layer) and a second wall (`Wall-Partition`) that
    /// carries **no** material association.
    fn model_with_unassociated_wall() -> IfcModel {
        let mut model = IfcModel::default();
        model.spaces.push(IfcSpace {
            id: 1,
            global_id: "0Sp4cGu1D0000000000".to_string(),
            name: "Zone1".to_string(),
            long_name: None,
            line: 1,
        });
        model.walls.push(IfcWall::new(
            10,
            "0W4llGu1D00000000000".to_string(),
            "Wall-North".to_string(),
            2,
        ));
        model.walls.push(IfcWall::new(
            11,
            "0W4llGu1D00000000001".to_string(),
            "Wall-Partition".to_string(),
            3,
        ));
        model.materials.insert(20, "Concrete".to_string());
        model.material_layers.push(MaterialLayerSpec {
            id: 30,
            material_id: 20,
            thickness: 0.200,
            category: String::new(),
            line: 4,
        });
        model.layer_sets.push(LayerSet {
            id: 40,
            layer_ids: vec![30],
        });
        model.layer_set_usages.push(LayerSetUsage {
            id: 50,
            layer_set_id: 40,
        });
        model.layer_set_usage_targets.insert(50, 40);
        model.material_associations.push(MaterialAssociation {
            id: 60,
            related_object_ids: vec![10],
            material_id: 50,
            line: 5,
        });
        model
    }

    #[test]
    fn wall_without_material_association_does_not_inherit_the_exterior_construction() {
        let model = model_with_unassociated_wall();
        let schema = IfcToSchema::new().convert(&model).expect("converts");

        // The envelope keeps the file data of the associated wall.
        assert!(
            !schema.constructions.wall.is_placeholder,
            "the envelope wall has file data and must not be flagged"
        );
        assert_eq!(schema.constructions.wall.layers.len(), 1);
        assert_eq!(schema.constructions.wall.layers[0].name, "Concrete");

        // The wall without a material association is represented by the
        // interzone construction — never by the envelope construction.
        let interzone = schema
            .constructions
            .interzone
            .as_ref()
            .expect("unassociated wall must be represented by the interzone construction");
        assert!(
            interzone.is_placeholder,
            "no layer data in the file -> the interzone construction is a flagged placeholder"
        );
        assert_ne!(
            interzone.layers, schema.constructions.wall.layers,
            "the unassociated wall must not reuse the exterior construction"
        );
        assert!(
            schema
                .metadata
                .description
                .contains("no material association"),
            "the import metadata must record the limitation: {}",
            schema.metadata.description
        );
    }

    #[test]
    fn slab_and_roof_without_association_produce_marked_placeholders() {
        let mut model = model_with_unassociated_wall();
        model.slabs.push(IfcSlab {
            id: 21,
            global_id: "0Sl4bGu1D000000000000".to_string(),
            name: "Slab".to_string(),
            predefined_type: ".FLOOR.".to_string(),
            line: 6,
        });
        model.roofs.push(IfcRoof {
            id: 22,
            global_id: "0R00fGu1D0000000000000".to_string(),
            name: "Roof".to_string(),
            predefined_type: ".NOTDEFINED.".to_string(),
            line: 7,
        });

        let schema = IfcToSchema::new().convert(&model).expect("converts");

        assert!(
            schema.constructions.floor.is_placeholder,
            "a slab with no material association must yield a flagged placeholder"
        );
        assert!(
            schema.constructions.roof.is_placeholder,
            "a roof with no material association must yield a flagged placeholder"
        );
        assert!(schema.constructions.floor.name.contains("placeholder"));
        assert!(schema.constructions.roof.name.contains("placeholder"));
        assert!(
            !schema.constructions.wall.is_placeholder,
            "the wall construction still comes from the file"
        );
        assert!(
            schema.metadata.description.contains("placeholder"),
            "the import metadata must record the substitution: {}",
            schema.metadata.description
        );
    }

    #[test]
    fn interior_partition_with_own_material_becomes_the_interzone_construction() {
        let mut model = model_with_unassociated_wall();
        // Give the partition its own layer set and associate it.
        model.materials.insert(21, "Gypsum".to_string());
        model.material_layers.push(MaterialLayerSpec {
            id: 31,
            material_id: 21,
            thickness: 0.012,
            category: String::new(),
            line: 8,
        });
        model.layer_sets.push(LayerSet {
            id: 41,
            layer_ids: vec![31],
        });
        model.layer_set_usages.push(LayerSetUsage {
            id: 51,
            layer_set_id: 41,
        });
        model.layer_set_usage_targets.insert(51, 41);
        model.material_associations.push(MaterialAssociation {
            id: 61,
            related_object_ids: vec![11],
            material_id: 51,
            line: 9,
        });

        let schema = IfcToSchema::new().convert(&model).expect("converts");

        let interzone = schema
            .constructions
            .interzone
            .as_ref()
            .expect("the partition must be represented by the interzone construction");
        assert!(
            !interzone.is_placeholder,
            "the partition has file data and must not be flagged"
        );
        assert_eq!(interzone.layers.len(), 1);
        assert_eq!(interzone.layers[0].name, "Gypsum");
        // The envelope keeps the exterior wall's own data.
        assert_eq!(schema.constructions.wall.layers[0].name, "Concrete");
    }

    #[test]
    fn partition_only_model_leaves_the_envelope_as_a_marked_placeholder() {
        let mut model = model_with_unassociated_wall();
        // Drop the envelope wall and associate the partition instead.
        model.walls.retain(|wall| wall.name == "Wall-Partition");
        model.material_associations[0].related_object_ids = vec![11];

        let schema = IfcToSchema::new().convert(&model).expect("converts");

        assert!(
            schema.constructions.wall.is_placeholder,
            "no envelope wall data in the file -> flagged placeholder"
        );
        let interzone = schema
            .constructions
            .interzone
            .as_ref()
            .expect("the partition must be represented by the interzone construction");
        assert!(!interzone.is_placeholder);
        assert_eq!(interzone.layers[0].name, "Concrete");
    }

    #[test]
    fn placeholder_flag_survives_a_serde_round_trip() {
        let model = model_with_unassociated_wall();
        let schema = IfcToSchema::new().convert(&model).expect("converts");

        let json = serde_json::to_string(&schema).expect("serialises");
        assert!(
            json.contains("\"is_placeholder\":true"),
            "the provenance flag must reach the wire format: {json}"
        );
        let back: SimulationSchemaV1 = serde_json::from_str(&json).expect("deserialises");
        assert!(back.constructions.floor.is_placeholder);
        assert!(back.constructions.roof.is_placeholder);
    }

    #[test]
    fn file_constructions_keep_the_pre_4879_wire_shape() {
        let model = IfcParser::from_str(SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");

        let json = serde_json::to_string(&schema).expect("serialises");
        assert!(
            !json.contains("is_placeholder"),
            "constructions that come from the file must not change the wire shape: {json}"
        );
    }
    // -----------------------------------------------------------------
    // Issue #4877 — floor areas and storey counts.
    // -----------------------------------------------------------------

    /// Two `IfcBuildingStorey` levels and three spaces. SpaceA declares
    /// a `GrossFloorArea` of 12.5 m², SpaceB declares only a
    /// `NetFloorArea` of 8.25 m², SpaceC declares neither a quantity
    /// nor a footprint polygon (so it falls back to the labelled 24 m²
    /// default).
    const QUANTITY_SAMPLE: &str = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPERSON('unknown','unknown',$,$,$,$,$,$);
#2=IFCORGANIZATION($,'Fluxion',$,$,$);
#3=IFCPERSONANDORGANIZATION(#1,#2,$);
#4=IFCAPPLICATION(#2,'0.0','fluxion','fluxion');
#5=IFCOWNERHISTORY(#3,#4,.READWRITE.,.ADDED.,1735689600,$,$,1735689600);
#10=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#11=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);
#12=IFCUNITASSIGNMENT((#10,#11));
#13=IFCGEOMETRICREPRESENTATIONCONTEXT('3D','Model',3,1.0E-05,$,$,$);
#14=IFCPROJECT('0Pr0jGu1D000000000000',#5,'TestProject',$,$,$,$,(#13),#12);
#20=IFCBUILDING('0Bu1ldGu1D000000000000',#5,'Building',$,$,$,$,$,.ELEMENT.,$,$,$);
#21=IFCBUILDINGSTOREY('0St0r0Gu1D000000000000',#5,'GroundFloor',$,$,$,$,$,.ELEMENT.,0.);
#22=IFCBUILDINGSTOREY('0St0r1Gu1D000000000000',#5,'FirstFloor',$,$,$,$,$,.ELEMENT.,3.);
#30=IFCSPACE('0Sp0AcGu1D0000000000000',#5,'SpaceA',$,$,$,$,$,.ELEMENT.,.INTERNAL.,$);
#31=IFCSPACE('0Sp0BcGu1D0000000000000',#5,'SpaceB',$,$,$,$,$,.ELEMENT.,.INTERNAL.,$);
#32=IFCSPACE('0Sp0CcGu1D0000000000000',#5,'SpaceC',$,$,$,$,$,.ELEMENT.,.INTERNAL.,$);
#33=IFCRELAGGREGATES('0R3l0Gu1D00000000000000',#5,$,$,#21,(#30,#31));
#34=IFCRELAGGREGATES('0R3l1Gu1D00000000000000',#5,$,$,#22,(#32));
#40=IFCQUANTITYAREA('GrossFloorArea',$,#11,12.5,$);
#41=IFCQUANTITYAREA('NetFloorArea',$,#11,8.25,$);
#42=IFCELEMENTQUANTITY('0Qt0Gu1D00000000000000',#5,'Qto_SpaceBaseQuantities',$,'BaseQuantities',(#40));
#43=IFCELEMENTQUANTITY('0Qt1Gu1D00000000000000',#5,'Qto_SpaceBaseQuantities',$,'BaseQuantities',(#41));
#44=IFCRELDEFINESBYPROPERTIES('0R3lP0Gu1D000000000000',#5,$,$,(#30),#42);
#45=IFCRELDEFINESBYPROPERTIES('0R3lP1Gu1D000000000000',#5,$,$,(#31),#43);
ENDSEC;
END-ISO-10303-21;
";

    /// One space whose footprint is a 5 m × 3 m rectangle (15 m²) and
    /// which declares no quantity at all.
    const FOOTPRINT_SAMPLE: &str = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPERSON('unknown','unknown',$,$,$,$,$,$);
#2=IFCORGANIZATION($,'Fluxion',$,$,$);
#3=IFCPERSONANDORGANIZATION(#1,#2,$);
#4=IFCAPPLICATION(#2,'0.0','fluxion','fluxion');
#5=IFCOWNERHISTORY(#3,#4,.READWRITE.,.ADDED.,1735689600,$,$,1735689600);
#10=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#11=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);
#12=IFCUNITASSIGNMENT((#10,#11));
#13=IFCGEOMETRICREPRESENTATIONCONTEXT('3D','Model',3,1.0E-05,$,$,$);
#14=IFCPROJECT('0Pr0jGu1D000000000000',#5,'TestProject',$,$,$,$,(#13),#12);
#30=IFCSPACE('0Sp0Fu1D00000000000000',#5,'SpaceF',$,$,$,#40,$,.ELEMENT.,.INTERNAL.,$);
#40=IFCPRODUCTDEFINITIONSHAPE($,'Zone geometry',(#41));
#41=IFCSHAPEREPRESENTATION(#13,'Body','AdvancedBody',(),(#42));
#42=IFCEXTRUDEDAREASOLID(#43,$,3.0,0.);
#43=IFCRECTANGLEPROFILEDEF(.AREA.,$,5.0,3.0,0.);
ENDSEC;
END-ISO-10303-21;
";

    #[test]
    fn declared_space_quantities_give_distinct_zone_areas() {
        let model = IfcParser::from_str(QUANTITY_SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        let areas: Vec<f64> = schema.geometry.zones.iter().map(|z| z.floor_area).collect();
        assert_eq!(areas.len(), 3, "one zone per IfcSpace");
        assert!(
            (areas[0] - 12.5).abs() < 1e-9,
            "GrossFloorArea must be used verbatim, got {areas:?}"
        );
        assert!(
            (areas[1] - 8.25).abs() < 1e-9,
            "NetFloorArea is used when no gross area is declared, got {areas:?}"
        );
        assert!(
            (areas[2] - 24.0).abs() < 1e-9,
            "a space with neither quantity nor geometry falls back to the labelled 24 m² default, got {areas:?}"
        );
        assert!(
            !areas.iter().all(|area| (*area - 24.0).abs() < 1e-9),
            "zone areas must not all be the 24 m² default, got {areas:?}"
        );
        assert!(
            (schema.geometry.total_floor_area - (12.5 + 8.25 + 24.0)).abs() < 1e-9,
            "total floor area must be the sum of the resolved zone areas"
        );
    }

    #[test]
    fn footprint_geometry_is_used_when_no_quantity_is_declared() {
        let model = IfcParser::from_str(FOOTPRINT_SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert_eq!(schema.geometry.zones.len(), 1);
        let area = schema.geometry.zones[0].floor_area;
        assert!(
            (area - 15.0).abs() < 1e-9,
            "the 5 m × 3 m footprint must win over the 24 m² fallback, got {area}"
        );
    }

    #[test]
    fn number_of_floors_counts_ifcbuildingstorey_entities() {
        let model = IfcParser::from_str(QUANTITY_SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert_eq!(model.storeys.len(), 2);
        assert_eq!(schema.geometry.zones.len(), 3);
        assert_eq!(
            schema.geometry.number_of_floors, 2,
            "number_of_floors must be the IfcBuildingStorey count (2), not the zone count (3)"
        );
    }

    #[test]
    fn number_of_floors_falls_back_to_one_when_no_storey_is_declared() {
        let model = IfcParser::from_str(SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        assert!(
            model.storeys.is_empty(),
            "SAMPLE declares no IfcBuildingStorey"
        );
        assert_eq!(schema.geometry.number_of_floors, 1);
    }

    #[test]
    fn metadata_reports_area_sources_and_dropped_storey() {
        let model = IfcParser::from_str(QUANTITY_SAMPLE).expect("parses");
        let schema = IfcToSchema::new().convert(&model).expect("converts");
        let description = schema.metadata.description.to_lowercase();
        assert!(
            description.contains("qto_spacebasequantities"),
            "the description must name the quantity source: {}",
            schema.metadata.description
        );
        assert!(
            description.contains("fallback"),
            "the description must identify the fallback: {}",
            schema.metadata.description
        );
        assert!(
            description.contains("storey") && description.contains("dropped"),
            "the description must report the dropped storey assignment: {}",
            schema.metadata.description
        );
    }
}
