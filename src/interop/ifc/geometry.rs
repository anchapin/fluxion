// Copyright 2026 Fluxion. All rights reserved.
// SPDX-License-Identifier: MIT

//! Geometry extraction for IFC4 STEP files (issue #1612).
//!
//! Extracts spatial structure (building → storey → space → elements)
//! and zone geometry from IFC4 STEP physical files. Produces
//! [`ZoneGeometry`] records mapped from [`IfcSpace`] entities,
//! with surface area and zone assignment derived from
//! [`IfcRelContainedInSpatialStructure`] containment relationships.
//!
//! # Architecture
//!
//! The [`IfcGeometryParser`] takes an [`super::parser::IfcModel`] (already
//! parsed from STEP format) and enriches it with:
//! - Building and storey entity records ([`super::parser::IfcBuilding`],
//!   [`super::parser::IfcBuildingStorey`]) added to the model.
//! - Zone-to-building-element containment map for surface geometry
//!   assignment.
//! - Per-space floor area (from footprint extraction) and zone geometry
//!   records ready for [`super::mapping::IfcToSchema`].
//!
//! # IFC4 entities consumed
//!
//! | Entity | Role |
//! |--------|------|
//! | [`IfcBuilding`](super::parser::IfcBuilding) | Building name/identity |
//! | [`IfcBuildingStorey`](super::parser::IfcBuildingStorey) | Floor level identity |
//! | [`IfcSpace`](super::parser::IfcSpace) | Zone — one zone per space |
//! | `IfcRelContainedInSpatialStructure` | Zone element assignment |
//! | `IfcRelAggregates` | Storey → space hierarchy (via containment) |
//!
//! # Out of scope
//!
//! - Full extruded-body geometry decoding (vertices, normals). Follow-up
//!   issue #1121.
//! - Window and door geometry. Follow-up issue #1121.
//! - HVAC and flow elements. Deferred.

use std::collections::{HashMap, HashSet};

use crate::api::schema::ZoneGeometry;
use crate::interop::ifc::parser::{
    IfcBuilding, IfcBuildingStorey, IfcModel, IfcSpace, QuantityArea,
};

/// Fallback floor area (m²) used when a space declares neither a
/// `Qto_SpaceBaseQuantities` area nor a decodable footprint polygon.
///
/// This is a **fallback, not a measurement**: it matches the 6 m × 4 m
/// footprint of the shipped sample fixture (24 m²). Spaces that hit this
/// path are counted and reported as fallbacks in the import metadata
/// description (issue #4877) so they are never silently presented as
/// measured areas.
pub(crate) const FALLBACK_ZONE_FLOOR_AREA_M2: f64 = 24.0;
const DEFAULT_ZONE_HEIGHT_M: f64 = 2.7;

/// Where a zone's floor area came from (issue #4877).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FloorAreaSource {
    /// `Qto_SpaceBaseQuantities` → `IfcQuantityArea` named `GrossFloorArea`.
    GrossFloorAreaQuantity,
    /// `Qto_SpaceBaseQuantities` → `IfcQuantityArea` named `NetFloorArea`.
    NetFloorAreaQuantity,
    /// Footprint polygon decoded from `IfcSpace.Representation`.
    Footprint,
    /// Neither a declared quantity nor a decodable footprint — the
    /// labelled 24 m² fallback.
    Fallback,
}

/// Resolve the floor area of one space (issue #4877).
///
/// Resolution order:
/// 1. the space's declared `Qto_SpaceBaseQuantities`
///    (`GrossFloorArea` preferred over `NetFloorArea`),
/// 2. the footprint polygon of `IfcSpace.Representation`,
/// 3. the labelled 24 m² [`FALLBACK_ZONE_FLOOR_AREA_M2`] fallback.
///
/// The returned [`FloorAreaSource`] identifies which of the three was
/// used, so callers can report fallbacks as fallbacks.
pub(crate) fn resolve_space_floor_area(
    model: &IfcModel,
    space: &IfcSpace,
) -> (f64, FloorAreaSource) {
    if let Some((area, source)) = resolve_quantity_floor_area(model, space) {
        return (area, source);
    }
    if let Some(area) = extract_space_floor_area(model, space).filter(|area| *area > 0.0) {
        return (area, FloorAreaSource::Footprint);
    }
    (FALLBACK_ZONE_FLOOR_AREA_M2, FloorAreaSource::Fallback)
}

/// Resolve the floor area declared in the space's quantity set.
///
/// IFC4 carries the space base quantities in `Qto_SpaceBaseQuantities`,
/// an `IfcElementQuantity` attached to the space through
/// `IfcRelDefinesByProperties`:
///
/// ```text
/// IfcSpace → IfcRelDefinesByProperties → IfcElementQuantity
///          → [IfcQuantityArea]
/// ```
///
/// Some exporters wrap the quantity set in an `IfcPropertySet`; that
/// indirection is followed as well.
///
/// The quantity value is an `IfcAreaMeasure`: it carries its own area
/// unit context and is therefore taken as declared — the file's *length*
/// unit factor is deliberately **not** applied to it (that factor scales
/// lengths, and the IFC4 default area unit is the square metre).
fn resolve_quantity_floor_area(
    model: &IfcModel,
    space: &IfcSpace,
) -> Option<(f64, FloorAreaSource)> {
    let areas = quantity_areas_for_space(model, space);
    // Gross before net: the gross area covers the whole zone footprint
    // (including internal partitions and circulation), so it is the
    // closer match for the area a thermal zone occupies; the net area
    // excludes them and is only used when no gross area is declared.
    if let Some(gross) = areas
        .iter()
        .find(|area| area.name.eq_ignore_ascii_case("GrossFloorArea"))
    {
        if gross.area_value > 0.0 {
            return Some((gross.area_value, FloorAreaSource::GrossFloorAreaQuantity));
        }
    }
    if let Some(net) = areas
        .iter()
        .find(|area| area.name.eq_ignore_ascii_case("NetFloorArea"))
    {
        if net.area_value > 0.0 {
            return Some((net.area_value, FloorAreaSource::NetFloorAreaQuantity));
        }
    }
    None
}

/// Collect every `IfcQuantityArea` attached to a space through its
/// property / quantity sets.
fn quantity_areas_for_space<'a>(model: &'a IfcModel, space: &IfcSpace) -> Vec<&'a QuantityArea> {
    let mut quantity_set_ids: Vec<u64> = Vec::new();
    for relation in &model.property_relations {
        if !relation.related_object_ids.contains(&space.id) {
            continue;
        }
        let definition_id = relation.relating_property_definition_id;
        // Direct: the relationship points at the `IfcElementQuantity`.
        if model
            .element_quantities
            .iter()
            .any(|quantity_set| quantity_set.id == definition_id)
        {
            quantity_set_ids.push(definition_id);
        }
        // Indirect: the relationship points at an `IfcPropertySet` that
        // carries the quantity set.
        if let Some(property_set) = model
            .property_sets
            .iter()
            .find(|set| set.id == definition_id)
        {
            for member_id in &property_set.has_property_ids {
                if model
                    .element_quantities
                    .iter()
                    .any(|quantity_set| quantity_set.id == *member_id)
                {
                    quantity_set_ids.push(*member_id);
                }
            }
        }
    }

    let mut areas: Vec<&QuantityArea> = Vec::new();
    for set_id in quantity_set_ids {
        let Some(quantity_set) = model.element_quantities.iter().find(|set| set.id == set_id)
        else {
            continue;
        };
        for quantity_id in &quantity_set.quantity_ids {
            if let Some(area) = model
                .quantity_areas
                .iter()
                .find(|area| area.id == *quantity_id)
            {
                areas.push(area);
            }
        }
    }
    areas
}

/// Parses IFC4 STEP geometry entities and extracts zone geometry.
///
/// Entry point is [`IfcGeometryParser::parse_model`] which consumes an
/// [`IfcModel`] and returns a [`ParsedGeometry`] containing per-zone
/// geometry and zone element assignments.
#[derive(Debug, Clone)]
pub struct IfcGeometryParser;

impl IfcGeometryParser {
    /// Parse an [`IfcModel`] and extract zone geometry.
    ///
    /// For each [`IfcSpace`] in the model, produces a [`ZoneGeometry`]
    /// record. The floor area is resolved from the space's declared
    /// `Qto_SpaceBaseQuantities` first, then from the footprint
    /// polygon, and only then falls back to the labelled
    /// [`FALLBACK_ZONE_FLOOR_AREA_M2`] (24 m²) default (issue #4877).
    ///
    /// Zone element assignment is derived from
    /// `IfcRelContainedInSpatialStructure` entities that reference the
    /// space, mapped to surface categories (wall/slab/roof) via the
    /// entity type name of each contained element.
    pub fn parse_model(model: &IfcModel) -> ParsedGeometry {
        let space_zone_map = build_space_zone_map(model);
        let zones = build_zones(model, &space_zone_map);
        let zone_elements = build_zone_elements(model, &space_zone_map);

        ParsedGeometry {
            zones,
            zone_elements,
            buildings: model.buildings.clone(),
            storeys: model.storeys.clone(),
        }
    }
}

/// Result of geometry parsing: zone list and zone element assignments.
#[derive(Debug, Clone)]
pub struct ParsedGeometry {
    /// Zone geometry records, one per [`IfcSpace`].
    pub zones: Vec<ZoneGeometry>,
    /// Map from space id → set of element ids contained in that space.
    pub zone_elements: HashMap<u64, HashSet<u64>>,
    /// Buildings in the model.
    pub buildings: Vec<IfcBuilding>,
    /// Storeys in the model.
    pub storeys: Vec<IfcBuildingStorey>,
}

/// Build a map from space id → space name for zone naming.
fn build_space_zone_map(model: &IfcModel) -> HashMap<u64, &IfcSpace> {
    model.spaces.iter().map(|s| (s.id, s)).collect()
}

/// Build zone geometry records from spaces.
fn build_zones(model: &IfcModel, _space_map: &HashMap<u64, &IfcSpace>) -> Vec<ZoneGeometry> {
    model
        .spaces
        .iter()
        .map(|space| {
            // Declared `Qto_SpaceBaseQuantities` first, footprint
            // geometry second, labelled 24 m² fallback last (issue
            // #4877).
            let (floor_area, _source) = resolve_space_floor_area(model, space);
            let height = extract_space_height(model, space).unwrap_or(DEFAULT_ZONE_HEIGHT_M);
            let volume = floor_area * height;
            ZoneGeometry {
                // Issue #4880 — prefer the human-readable
                // `IfcSpace.LongName`; fall back to `IfcSpace.Name`.
                name: space.display_name().to_string(),
                floor_area,
                volume,
                height,
            }
        })
        .collect()
}

/// Extract floor area from IfcSpace.Representation chain.
///
/// Follows: IfcSpace → IfcProductDefinitionShape → IfcShapeRepresentation
/// → IfcExtrudedAreaSolid → IfcRectangleProfileDef
///
/// Returns None if geometry cannot be decoded.
pub(crate) fn extract_space_floor_area(model: &IfcModel, space: &IfcSpace) -> Option<f64> {
    let space_entity = model.entities.get(&space.id)?;
    let repr_ref = extract_nth_ref(&space_entity.args, 6)?;

    let repr_entity = model.entities.get(&repr_ref)?;
    if repr_entity.name != "IFCPRODUCTDEFINITIONSHAPE" {
        return None;
    }

    let shape_refs = extract_nth_ref_list(&repr_entity.args, 2)?;
    if shape_refs.is_empty() {
        return None;
    }

    let shape_entity = model.entities.get(&shape_refs[0])?;
    if shape_entity.name != "IFCSHAPEREPRESENTATION" {
        return None;
    }

    let item_refs = extract_nth_ref_list(&shape_entity.args, 4)?;
    if item_refs.is_empty() {
        return None;
    }

    let extruded_entity = model.entities.get(&item_refs[0])?;
    if extruded_entity.name != "IFCEXTRUDEDAREASOLID" {
        return None;
    }

    let swept_area_ref = extract_nth_ref(&extruded_entity.args, 0)?;

    let profile_entity = model.entities.get(&swept_area_ref)?;
    if profile_entity.name != "IFCRECTANGLEPROFILEDEF" {
        return None;
    }

    let x_dim = extract_nth_real(&profile_entity.args, 2)?;
    let y_dim = extract_nth_real(&profile_entity.args, 3)?;

    // Profile dimensions are lengths in the file's declared length
    // unit; the area is in square metres (issue #4876).
    let factor = length_unit_factor(model);
    let area = (x_dim * factor) * (y_dim * factor);
    if area > 0.0 {
        Some(area)
    } else {
        None
    }
}

/// Extract zone height from IfcSpace.Representation chain.
///
/// Follows: IfcSpace → IfcProductDefinitionShape → IfcShapeRepresentation
/// → IfcExtrudedAreaSolid (Depth field = height)
///
/// Returns None if geometry cannot be decoded.
fn extract_space_height(model: &IfcModel, space: &IfcSpace) -> Option<f64> {
    let space_entity = model.entities.get(&space.id)?;
    let repr_ref = extract_nth_ref(&space_entity.args, 6)?;

    let repr_entity = model.entities.get(&repr_ref)?;
    if repr_entity.name != "IFCPRODUCTDEFINITIONSHAPE" {
        return None;
    }

    let shape_refs = extract_nth_ref_list(&repr_entity.args, 2)?;
    if shape_refs.is_empty() {
        return None;
    }

    let shape_entity = model.entities.get(&shape_refs[0])?;
    if shape_entity.name != "IFCSHAPEREPRESENTATION" {
        return None;
    }

    let item_refs = extract_nth_ref_list(&shape_entity.args, 4)?;
    if item_refs.is_empty() {
        return None;
    }

    let extruded_entity = model.entities.get(&item_refs[0])?;
    if extruded_entity.name != "IFCEXTRUDEDAREASOLID" {
        return None;
    }

    let depth = extract_nth_real(&extruded_entity.args, 2)?;
    // Extrusion depth is a length in the file's declared length unit;
    // the zone height is in metres (issue #4876).
    let depth_m = depth * length_unit_factor(model);
    Some(depth_m).filter(|&v| v > 0.0)
}

/// The model's length-unit conversion factor, guarding against a
/// hand-built model carrying the zero default.
fn length_unit_factor(model: &IfcModel) -> f64 {
    if model.length_unit_factor > 0.0 {
        model.length_unit_factor
    } else {
        1.0
    }
}

/// Build a map from space id → set of contained element ids.
///
/// `IfcRelContainedInSpatialStructure` has `RelatingStructure` pointing
/// to a space and `RelatedElements` listing all building elements (walls,
/// slabs, roofs, etc.) contained in that space.
fn build_zone_elements(
    model: &IfcModel,
    _space_map: &HashMap<u64, &IfcSpace>,
) -> HashMap<u64, HashSet<u64>> {
    let mut zone_elements: HashMap<u64, HashSet<u64>> = HashMap::new();

    for entity in model.entities.values() {
        if entity.name == "IFCRELCONTAINEDINSPATIALSTRUCTURE" {
            if let Some((space_ref, element_refs)) = parse_contained_in_spatial(&entity.args) {
                zone_elements
                    .entry(space_ref)
                    .or_default()
                    .extend(element_refs);
            }
        }
    }

    zone_elements
}

/// Parse `IfcRelContainedInSpatialStructure` args.
///
/// Format: `(GlobalId, OwnerHistory, Name, Description, RelatedElements, RelatingStructure)`
/// where `RelatedElements` is a list of element refs and `RelatingStructure`
/// is a single ref to the IfcSpace.
fn parse_contained_in_spatial(args: &str) -> Option<(u64, Vec<u64>)> {
    let element_refs = extract_nth_ref_list(args, 4)?;
    let space_ref = extract_nth_ref(args, 5)?;
    Some((space_ref, element_refs))
}

fn extract_nth_ref(args: &str, n: usize) -> Option<u64> {
    let bytes = args.as_bytes();
    let mut i = 0;
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut arg_idx: usize = 0;
    let mut start: usize = 0;

    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_string = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'\'' => {
                in_string = true;
                i += 1;
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b',' if depth == 0 => {
                if arg_idx == n {
                    let s = args[start..i].trim();
                    return parse_ref(s);
                }
                arg_idx += 1;
                i += 1;
                while i < bytes.len() && (bytes[i] as char).is_whitespace() {
                    i += 1;
                }
                start = i;
            }
            _ => i += 1,
        }
    }
    if arg_idx == n {
        let s = args[start..].trim();
        parse_ref(s)
    } else {
        None
    }
}

fn parse_ref(s: &str) -> Option<u64> {
    let s = s.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'#') {
        return None;
    }
    s[1..].parse().ok()
}

fn extract_nth_ref_list(args: &str, n: usize) -> Option<Vec<u64>> {
    let arg = extract_nth_arg_raw(args, n)?;
    let s = arg.trim();
    if !s.starts_with('(') || !s.ends_with(')') {
        return None;
    }
    let inner = &s[1..s.len() - 1];
    let mut out = Vec::new();
    for piece in inner.split(',') {
        let piece = piece.trim();
        if let Some(id) = parse_ref(piece) {
            out.push(id);
        }
    }
    Some(out)
}

fn extract_nth_real(args: &str, n: usize) -> Option<f64> {
    let arg = extract_nth_arg_raw(args, n)?;
    let s = arg.trim();
    if s == "$" || s == "*" {
        return None;
    }
    s.parse::<f64>().ok()
}

fn extract_nth_arg_raw(args: &str, n: usize) -> Option<String> {
    let bytes = args.as_bytes();
    let mut i = 0;
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut arg_idx: usize = 0;
    let mut start: usize = 0;

    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_string = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'\'' => {
                in_string = true;
                i += 1;
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b',' if depth == 0 => {
                if arg_idx == n {
                    return Some(args[start..i].trim().to_string());
                }
                arg_idx += 1;
                i += 1;
                while i < bytes.len() && (bytes[i] as char).is_whitespace() {
                    i += 1;
                }
                start = i;
            }
            _ => i += 1,
        }
    }
    if arg_idx == n && start <= i {
        Some(args[start..i].trim().to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interop::ifc::parser::IfcParser;

    #[test]
    fn parses_building_and_storey_from_sample() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ifc/sample.ifc"),
        )
        .unwrap();
        let model = IfcParser::from_str(&src).expect("parses");
        let geometry = IfcGeometryParser::parse_model(&model);

        assert!(!geometry.buildings.is_empty(), "should have a building");
        assert!(
            !geometry.storeys.is_empty(),
            "should have at least one storey"
        );
        assert_eq!(
            geometry.zones.len(),
            model.spaces.len(),
            "one zone per space"
        );
    }

    #[test]
    fn zones_have_valid_floor_area() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ifc/sample.ifc"),
        )
        .unwrap();
        let model = IfcParser::from_str(&src).expect("parses");
        let geometry = IfcGeometryParser::parse_model(&model);

        for zone in &geometry.zones {
            assert!(zone.floor_area > 0.0, "floor area must be positive");
            assert!(zone.volume > 0.0, "volume must be positive");
            assert!(zone.height > 0.0, "height must be positive");
        }
    }

    #[test]
    fn zone_elements_derived_from_contained_in_spatial() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ifc/sample.ifc"),
        )
        .unwrap();
        let model = IfcParser::from_str(&src).expect("parses");
        let geometry = IfcGeometryParser::parse_model(&model);

        if let Some(space_id) = model.spaces.first().map(|s| s.id) {
            let elements = geometry.zone_elements.get(&space_id);
            assert!(
                elements.is_some() && !elements.unwrap().is_empty(),
                "space {space_id} should have contained elements"
            );
        }
    }

    #[test]
    fn zone_names_match_space_names() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ifc/sample.ifc"),
        )
        .unwrap();
        let model = IfcParser::from_str(&src).expect("parses");
        let geometry = IfcGeometryParser::parse_model(&model);

        for (i, space) in model.spaces.iter().enumerate() {
            // Issue #4880 — the display name is the LongName when present,
            // otherwise the space name.
            assert_eq!(
                geometry.zones[i].name,
                space.display_name(),
                "zone name must match the space display name"
            );
        }
    }

    #[test]
    fn zone_names_prefer_space_long_name() {
        // Issue #4880 — the geometry path names zones with the
        // human-readable `IfcSpace.LongName` when present.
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
        let model = IfcParser::from_str(&src).expect("parses");
        let geometry = IfcGeometryParser::parse_model(&model);
        assert_eq!(geometry.zones.len(), 1);
        assert_eq!(geometry.zones[0].name, "Living");
        assert_eq!(model.spaces[0].name, "1");
    }

    #[test]
    fn zone_names_fall_back_to_space_name_without_long_name() {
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
        let model = IfcParser::from_str(&src).expect("parses");
        let geometry = IfcGeometryParser::parse_model(&model);
        assert_eq!(geometry.zones.len(), 1);
        assert_eq!(geometry.zones[0].name, "1");
        assert_eq!(model.spaces[0].long_name, None);
    }
}
