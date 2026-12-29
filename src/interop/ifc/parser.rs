// Copyright 2026 Fluxion. All rights reserved.
// SPDX-License-Identifier: MIT

//! Typed parser for the four IFC4 entities required by issue #1343.
//!
//! Consumes the [`RawEntity`] stream produced by
//! [`super::step_lexer::tokenize`] and decodes
//! `IFCWALL`, `IFCSLAB`, `IFCROOF`, and `IFCSPACE` into typed structs.
//! All other entities are stored as raw [`GenericEntity`] records keyed
//! by id so the mapper can resolve cross-references (e.g.
//! `IfcRelAssociatesMaterial.RelatedObjects` → walls).
//!
//! # Field decoding
//!
//! Per IFC4 ADD2 (see
//! <https://standards.buildingsmart.org/IFC/RELEASE/IFC4/ADD2_TC1/HTML/>):
//!
//! | Entity | Relevant fields (after `GlobalId`, `OwnerHistory`) |
//! |--------|----------------------------------------------------|
//! | [`IfcWall`]/[`IfcSlab`]/[`IfcRoof`] | `Name`, `ObjectPlacement`, `Representation`, `Tag` |
//! | [`IfcSpace`] | `Name`, `ObjectPlacement`, `Representation`, `LongName`, `InteriorOrExteriorSpace` |
//!
//! For the MVP scaffold we only need the `Name` (for `ZoneGeometry.name`)
//! and the id (for cross-reference resolution). Geometry is left to the
//! per-surface solver and not consumed here.
//!
//! # Out of scope (issue #1343)
//!
//! - IfcWindow / IfcDoor — follow-up.
//! - Property sets (Pset_*) and material lists — minimal handling only.
//! - Full EXPRESS parsing — we only decode the subset of fields the
//!   mapper needs.

use std::collections::HashMap;

use super::error::IfcError;
use super::step_lexer::RawEntity;

/// A typed `IFCWALL` entity.
///
/// `name` is the third positional field of the IFC entity (`Name`),
/// post-`GlobalId` and `OwnerHistory`. It corresponds to the user-facing
/// wall label (e.g. `"Wall-North"`).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcWall {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    pub line: usize,
}

impl IfcWall {
    pub fn new(id: u64, global_id: String, name: String, line: usize) -> Self {
        Self {
            id,
            global_id,
            name,
            line,
        }
    }
}

/// A typed `IFCSLAB` entity (floor/roof/landing/etc).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcSlab {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    /// `PredefinedType` (`.FLOOR.`, `.ROOF.`, `.LANDING.`, …) — captured
    /// verbatim with the leading/trailing dots so the mapper can keep the
    /// slab vs. floor distinction without inventing enum values.
    pub predefined_type: String,
    pub line: usize,
}

/// A typed `IFCBUILDING` entity (building).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcBuilding {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    pub line: usize,
}

/// A typed `IFCBUILDINGSTOREY` entity (floor level).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcBuildingStorey {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    pub line: usize,
}

/// A typed `IFCROOF` entity.
#[derive(Debug, Clone, PartialEq)]
pub struct IfcRoof {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    pub predefined_type: String,
    pub line: usize,
}

/// A typed `IFCSPACE` entity (thermal zone).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcSpace {
    pub id: u64,
    pub global_id: String,
    /// `IfcSpace.Name` — the short name (typically the room number,
    /// e.g. `'1'`). Kept verbatim; never overwritten by [`Self::long_name`].
    pub name: String,
    /// `IfcSpace.LongName` — the human-readable zone name (issue #4880).
    ///
    /// `None` when the file carries no long name (`$`) or an empty
    /// string. The zone *display* name prefers this value and falls
    /// back to [`Self::name`] — see [`Self::display_name`].
    pub long_name: Option<String>,
    pub line: usize,
}

impl IfcSpace {
    /// Display name for the zone (issue #4880).
    ///
    /// Prefers [`Self::long_name`] when it is present and non-empty,
    /// otherwise falls back to [`Self::name`] (the room number).
    pub fn display_name(&self) -> &str {
        match self.long_name.as_deref() {
            Some(long_name) if !long_name.trim().is_empty() => long_name,
            _ => &self.name,
        }
    }
}

/// A typed `IFCWINDOW` entity (window opening in a wall).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcWindow {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    pub line: usize,
}

/// A typed `IFCDOOR` entity (door opening in a wall).
#[derive(Debug, Clone, PartialEq)]
pub struct IfcDoor {
    pub id: u64,
    pub global_id: String,
    pub name: String,
    pub line: usize,
}

/// A single material-layer record (`IFCMATERIALLAYER`).
///
/// `thickness` is in metres; `material_id` is the STEP id of the
/// matching `IFCMATERIAL`. The raw `category` field is preserved so
/// callers can group layers by material category (`.CONCRETE.` etc).
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialLayerSpec {
    pub id: u64,
    pub material_id: u64,
    pub thickness: f64,
    pub category: String,
    pub line: usize,
}

/// A material association (`IFCRELASSOCIATESMATERIAL`).
///
/// Maps each `related_object_id` (wall / slab / roof / space) to its
/// material assignment. The matching [`MaterialLayerSpec`]s are looked
/// up via the `layer_set_usage_id` chain at mapping time.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialAssociation {
    pub id: u64,
    pub related_object_ids: Vec<u64>,
    pub material_id: u64,
    pub line: usize,
}

/// A generic entity record used for every non-MVP entity.
///
/// The `args` field preserves the raw arg body produced by the lexer so
/// downstream tools can re-decode it. `name` is the upper-case IFC
/// class name (e.g. `IFCRELAGGREGATES`).
#[derive(Debug, Clone, PartialEq)]
pub struct GenericEntity {
    pub id: u64,
    pub name: String,
    pub args: String,
    pub line: usize,
}

/// A decoded `IFCRELDEFINESBYPROPERTIES` relationship (issue #4877).
///
/// Links objects (typically `IfcSpace`) to the property set or
/// quantity set that carries their data.
#[derive(Debug, Clone, PartialEq)]
pub struct RelDefinesByProperties {
    pub id: u64,
    /// Objects the property / quantity set is attached to.
    pub related_object_ids: Vec<u64>,
    /// The `IfcPropertySetDefinition` the relationship points at — an
    /// `IfcElementQuantity` (e.g. `Qto_SpaceBaseQuantities`) or an
    /// `IfcPropertySet` that wraps one.
    pub relating_property_definition_id: u64,
    pub line: usize,
}

/// A decoded `IFCELEMENTQUANTITY` (a quantity set, issue #4877).
///
/// `name` is the quantity-set name — `Qto_SpaceBaseQuantities` for the
/// IFC4 space base quantities.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementQuantity {
    pub id: u64,
    pub name: String,
    /// STEP ids of the `IfcQuantity*` records carried by this set.
    pub quantity_ids: Vec<u64>,
    pub line: usize,
}

/// A decoded `IFCQUANTITYAREA` (an area quantity value, issue #4877).
///
/// `area_value` is the declared `IfcAreaMeasure`. It carries its own
/// area unit context, so it is stored as declared and is never scaled
/// by the file's length-unit factor.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantityArea {
    pub id: u64,
    /// Quantity name — `GrossFloorArea` / `NetFloorArea` for the space
    /// base quantities.
    pub name: String,
    pub area_value: f64,
    pub line: usize,
}

/// A decoded `IFCPROPERTYSET` (issue #4877).
#[derive(Debug, Clone, PartialEq)]
pub struct PropertySet {
    pub id: u64,
    pub name: String,
    /// STEP ids of the properties / quantity sets carried by this set.
    pub has_property_ids: Vec<u64>,
    pub line: usize,
}

/// Decoded IFC4 model.
///
/// Holds the typed records for the four MVP entities and a generic
/// entity map keyed by id for resolving cross-references. The mapper in
/// [`super::mapping`] walks these structures to build a
/// [`crate::api::schema::SimulationSchemaV1`].
#[derive(Debug, Clone)]
pub struct IfcModel {
    /// Schema identifier from `FILE_SCHEMA(('IFC4'))` — the parser
    /// currently accepts only `'IFC4'`. Set to `None` if the file did
    /// not declare a schema (we still attempt to decode entities).
    pub schema: Option<String>,

    /// All buildings discovered in the file.
    pub buildings: Vec<IfcBuilding>,
    /// All building storeys discovered in the file.
    pub storeys: Vec<IfcBuildingStorey>,
    /// All walls discovered in the file.
    pub walls: Vec<IfcWall>,
    /// All slabs discovered in the file.
    pub slabs: Vec<IfcSlab>,
    /// All roofs discovered in the file.
    pub roofs: Vec<IfcRoof>,
    /// All spaces (thermal zones) discovered in the file.
    pub spaces: Vec<IfcSpace>,
    /// All windows discovered in the file.
    pub windows: Vec<IfcWindow>,
    /// All doors discovered in the file.
    pub doors: Vec<IfcDoor>,

    /// All material associations (`IFCRELASSOCIATESMATERIAL`).
    pub material_associations: Vec<MaterialAssociation>,

    /// Material layer set usages (`IFCMATERIALLAYERSETUSAGE`).
    ///
    /// `layer_set_id` points to the parent `IFCMATERIALLAYERSET`.
    /// `layers` is the chain of material layer ids captured by name.
    /// The mapper later resolves each layer to its
    /// [`MaterialLayerSpec`].
    pub layer_set_usages: Vec<LayerSetUsage>,
    /// Material layer sets (`IFCMATERIALLAYERSET`) — list of layer ids.
    pub layer_sets: Vec<LayerSet>,
    /// Material layers (`IFCMATERIALLAYER`).
    pub material_layers: Vec<MaterialLayerSpec>,
    /// Material associations to layer-set-usages (transitive target).
    pub layer_set_usage_targets: HashMap<u64, u64>,

    /// Materials (`IFCMATERIAL`) keyed by id.
    pub materials: HashMap<u64, String>,

    /// Property / quantity relationships (`IFCRELDEFINESBYPROPERTIES`,
    /// issue #4877).
    pub property_relations: Vec<RelDefinesByProperties>,
    /// Element quantity sets (`IFCELEMENTQUANTITY`, issue #4877) —
    /// e.g. `Qto_SpaceBaseQuantities`.
    pub element_quantities: Vec<ElementQuantity>,
    /// Area quantities (`IFCQUANTITYAREA`, issue #4877).
    pub quantity_areas: Vec<QuantityArea>,
    /// Property sets (`IFCPROPERTYSET`, issue #4877).
    pub property_sets: Vec<PropertySet>,

    /// Conversion factor from the file's declared length unit to
    /// metres (issue #4876): 0.001 for a millimetre-authored file,
    /// 1.0 for a metre-authored file or when the file declares no
    /// length unit. Every raw length read from the file (material
    /// layer thicknesses in this module, profile dimensions and
    /// extrusion depths in [`super::geometry`]) is multiplied by this
    /// factor at parse/extraction time, so all lengths stored on the
    /// model are in metres.
    pub length_unit_factor: f64,

    /// Every other entity, keyed by id.
    pub entities: HashMap<u64, GenericEntity>,
}

impl Default for IfcModel {
    fn default() -> Self {
        Self {
            schema: None,
            buildings: Vec::new(),
            storeys: Vec::new(),
            walls: Vec::new(),
            slabs: Vec::new(),
            roofs: Vec::new(),
            spaces: Vec::new(),
            windows: Vec::new(),
            doors: Vec::new(),
            material_associations: Vec::new(),
            layer_set_usages: Vec::new(),
            layer_sets: Vec::new(),
            material_layers: Vec::new(),
            layer_set_usage_targets: HashMap::new(),
            materials: HashMap::new(),
            property_relations: Vec::new(),
            element_quantities: Vec::new(),
            quantity_areas: Vec::new(),
            property_sets: Vec::new(),
            // No declared unit means IFC lengths are taken as metres,
            // matching the pre-#4876 behaviour for unit-less files.
            length_unit_factor: 1.0,
            entities: HashMap::new(),
        }
    }
}

/// `IFCMATERIALLAYERSETUSAGE` decoded minimally — just enough to walk
/// the chain: `usage → layer_set → [layer, layer, ...] → material`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSetUsage {
    pub id: u64,
    pub layer_set_id: u64,
}

/// `IFCMATERIALLAYERSET` decoded minimally — list of layer ids.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSet {
    pub id: u64,
    pub layer_ids: Vec<u64>,
}

/// Entry point for parsing IFC4 STEP physical files.
///
/// Mirrors the `IdfParser` API surface (issue #1341) so the rest of the
/// crate can call `IfcParser::from_str(...)` / `from_path(...)` uniformly.
pub struct IfcParser;

impl IfcParser {
    /// Parse an in-memory IFC4 STEP document.
    ///
    /// Performs the full two-stage pipeline: lex → decode. Errors from
    /// either stage bubble up as [`IfcError::Parse`] with the offending
    /// line number.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(source: &str) -> Result<IfcModel, IfcError> {
        Self::from_str_with_limits(
            source,
            &fluxion_core::parser_limits::ParserLimits::default(),
        )
    }

    /// Parse with explicit [`ParserLimits`] (issue #2527).
    pub fn from_str_with_limits(
        source: &str,
        limits: &fluxion_core::parser_limits::ParserLimits,
    ) -> Result<IfcModel, IfcError> {
        let (schema, raw) = super::step_lexer::tokenize_with_schema_and_limits(source, limits)?;
        if let Some(ref s) = schema {
            if s != "IFC4" {
                return Err(IfcError::UnsupportedSchema(s.clone()));
            }
        }
        let mut model = IfcModel::default();
        model.schema = schema;
        // Units are resolved before classification: the project unit
        // assignment can appear anywhere in the DATA section relative
        // to the entities whose lengths it scales (issue #4876).
        model.length_unit_factor = compute_length_unit_factor(&raw);
        for entity in raw {
            Self::classify(entity, &mut model)?;
        }
        Ok(model)
    }

    /// Parse an IFC4 STEP document from a filesystem path.
    pub fn from_path(path: &std::path::Path) -> Result<IfcModel, IfcError> {
        Self::from_path_with_limits(path, &fluxion_core::parser_limits::ParserLimits::default())
    }

    /// Parse an IFC4 STEP document from a filesystem path with explicit
    /// [`ParserLimits`] (issue #2527). The on-disk size is checked before
    /// the file is read.
    pub fn from_path_with_limits(
        path: &std::path::Path,
        limits: &fluxion_core::parser_limits::ParserLimits,
    ) -> Result<IfcModel, IfcError> {
        let file_len = std::fs::metadata(path).map_err(IfcError::from)?.len() as usize;
        limits.check_file_bytes(file_len)?;
        let content = std::fs::read_to_string(path)?;
        Self::from_str_with_limits(&content, limits)
    }

    /// Dispatch one raw entity into the appropriate typed bucket.
    fn classify(entity: RawEntity, model: &mut IfcModel) -> Result<(), IfcError> {
        match entity.name.as_str() {
            "IFCWALL" | "IFCWALLSTANDARDCASE" => {
                let (global_id, name) = parse_root_like(&entity)?;
                model
                    .walls
                    .push(IfcWall::new(entity.id, global_id, name, entity.line));
            }
            "IFCSLAB" => {
                let (global_id, name) = parse_root_like(&entity)?;
                // IFC4 ADD2 §IfcSlab: `PredefinedType` is the 9th
                // 1-indexed attribute (0-indexed 8), after the inherited
                // chain `IfcRoot(GlobalId, OwnerHistory, Name, Description)
                // → IfcObject(ObjectType) → IfcProduct(ObjectPlacement,
                // Representation) → IfcElement(Tag) → IfcSlab(PredefinedType)`.
                let predefined_type =
                    extract_enum(&entity.args, 8).unwrap_or_else(|| ".NOTDEFINED.".to_string());
                model.slabs.push(IfcSlab {
                    id: entity.id,
                    global_id,
                    name,
                    predefined_type,
                    line: entity.line,
                });
            }
            "IFCBUILDING" => {
                let (global_id, name) = parse_root_like(&entity)?;
                model.buildings.push(IfcBuilding {
                    id: entity.id,
                    global_id,
                    name,
                    line: entity.line,
                });
            }
            "IFCBUILDINGSTOREY" => {
                let (global_id, name) = parse_root_like(&entity)?;
                model.storeys.push(IfcBuildingStorey {
                    id: entity.id,
                    global_id,
                    name,
                    line: entity.line,
                });
            }
            "IFCROOF" => {
                let (global_id, name) = parse_root_like(&entity)?;
                // Same chain as IfcSlab — see comment above.
                let predefined_type =
                    extract_enum(&entity.args, 8).unwrap_or_else(|| ".NOTDEFINED.".to_string());
                model.roofs.push(IfcRoof {
                    id: entity.id,
                    global_id,
                    name,
                    predefined_type,
                    line: entity.line,
                });
            }
            "IFCSPACE" => {
                let (global_id, name) = parse_root_like(&entity)?;
                model.spaces.push(IfcSpace {
                    id: entity.id,
                    global_id,
                    name,
                    long_name: extract_space_long_name(&entity.args),
                    line: entity.line,
                });
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name.clone(),
                        args: entity.args.clone(),
                        line: entity.line,
                    },
                );
            }
            "IFCWINDOW" => {
                let (global_id, name) = parse_root_like(&entity)?;
                model.windows.push(IfcWindow {
                    id: entity.id,
                    global_id,
                    name,
                    line: entity.line,
                });
            }
            "IFCDOOR" => {
                let (global_id, name) = parse_root_like(&entity)?;
                model.doors.push(IfcDoor {
                    id: entity.id,
                    global_id,
                    name,
                    line: entity.line,
                });
            }
            "IFCMATERIAL" => {
                // IFCMATERIAL(Name, Description, Category).
                let name = extract_nth_quoted(&entity.args, 0).unwrap_or_default();
                model.materials.insert(entity.id, name);
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name,
                        args: entity.args,
                        line: entity.line,
                    },
                );
            }
            "IFCMATERIALLAYER" => {
                // IFCMATERIALLAYER(Material, LayerThickness, isVentilated,
                //                   Name, Description, Category, Priority).
                let material_id = extract_nth_ref(&entity.args, 0).ok_or_else(|| {
                    IfcError::parse_error(entity.line, "IFCMATERIALLAYER missing material ref")
                })?;
                let raw_thickness = extract_nth_real(&entity.args, 1).ok_or_else(|| {
                    IfcError::parse_error(entity.line, "IFCMATERIALLAYER missing LayerThickness")
                })?;
                // LayerThickness is an IfcLengthMeasure in the file's
                // declared length unit; store metres (issue #4876).
                let thickness = raw_thickness * model.length_unit_factor;
                let category = extract_nth_quoted(&entity.args, 5).unwrap_or_default();
                model.material_layers.push(MaterialLayerSpec {
                    id: entity.id,
                    material_id,
                    thickness,
                    category,
                    line: entity.line,
                });
            }
            "IFCMATERIALLAYERSET" => {
                // IFCMATERIALLAYERSET(Layers, LayerSetName, Description).
                let layer_ids = extract_nth_ref_list(&entity.args, 0).unwrap_or_default();
                model.layer_sets.push(LayerSet {
                    id: entity.id,
                    layer_ids,
                });
            }
            "IFCMATERIALLAYERSETUSAGE" => {
                // IFCMATERIALLAYERSETUSAGE(ForLayerSet, LayerSetDirection,
                //                           DirectionSense, OffsetFromReferenceLine,
                //                           ReferenceExtent).
                let layer_set_id = extract_nth_ref(&entity.args, 0).ok_or_else(|| {
                    IfcError::parse_error(
                        entity.line,
                        "IFCMATERIALLAYERSETUSAGE missing layer set ref",
                    )
                })?;
                model.layer_set_usages.push(LayerSetUsage {
                    id: entity.id,
                    layer_set_id,
                });
                model
                    .layer_set_usage_targets
                    .insert(entity.id, layer_set_id);
            }
            "IFCRELASSOCIATESMATERIAL" => {
                // IFCRELASSOCIATESMATERIAL(GlobalId, OwnerHistory, Name,
                //                          Description, RelatedObjects, RelatingMaterial).
                let related_object_ids = extract_nth_ref_list(&entity.args, 4).unwrap_or_default();
                let material_id = extract_nth_ref(&entity.args, 5).ok_or_else(|| {
                    IfcError::parse_error(
                        entity.line,
                        "IFCRELASSOCIATESMATERIAL missing RelatingMaterial",
                    )
                })?;
                model.material_associations.push(MaterialAssociation {
                    id: entity.id,
                    related_object_ids,
                    material_id,
                    line: entity.line,
                });
            }
            "IFCRELDEFINESBYPROPERTIES" => {
                // IFCRELDEFINESBYPROPERTIES(GlobalId, OwnerHistory, Name,
                //   Description, RelatedObjects, RelatingPropertyDefinition).
                let related_object_ids = extract_nth_ref_list(&entity.args, 4).unwrap_or_default();
                let relating_property_definition_id =
                    extract_nth_ref(&entity.args, 5).unwrap_or_default();
                model.property_relations.push(RelDefinesByProperties {
                    id: entity.id,
                    related_object_ids,
                    relating_property_definition_id,
                    line: entity.line,
                });
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name,
                        args: entity.args,
                        line: entity.line,
                    },
                );
            }
            "IFCELEMENTQUANTITY" => {
                // IFCELEMENTQUANTITY(GlobalId, OwnerHistory, Name,
                //   Description, MethodOfMeasurement, Quantities).
                let name = extract_nth_quoted(&entity.args, 2).unwrap_or_default();
                let quantity_ids = extract_nth_ref_list(&entity.args, 5).unwrap_or_default();
                model.element_quantities.push(ElementQuantity {
                    id: entity.id,
                    name,
                    quantity_ids,
                    line: entity.line,
                });
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name,
                        args: entity.args,
                        line: entity.line,
                    },
                );
            }
            "IFCQUANTITYAREA" => {
                // IFCQUANTITYAREA(Name, Description, Unit, AreaValue, Formula).
                let name = extract_nth_quoted(&entity.args, 0).unwrap_or_default();
                let area_value = extract_nth_real(&entity.args, 3).unwrap_or_default();
                model.quantity_areas.push(QuantityArea {
                    id: entity.id,
                    name,
                    area_value,
                    line: entity.line,
                });
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name,
                        args: entity.args,
                        line: entity.line,
                    },
                );
            }
            "IFCPROPERTYSET" => {
                // IFCPROPERTYSET(GlobalId, OwnerHistory, Name, Description,
                //   HasProperties).
                let name = extract_nth_quoted(&entity.args, 2).unwrap_or_default();
                let has_property_ids = extract_nth_ref_list(&entity.args, 4).unwrap_or_default();
                model.property_sets.push(PropertySet {
                    id: entity.id,
                    name,
                    has_property_ids,
                    line: entity.line,
                });
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name,
                        args: entity.args,
                        line: entity.line,
                    },
                );
            }
            _ => {
                // Capture every other entity for cross-reference lookup
                // (e.g. IfcRelContainedInSpatialStructure, IfcRelAggregates).
                model.entities.insert(
                    entity.id,
                    GenericEntity {
                        id: entity.id,
                        name: entity.name,
                        args: entity.args,
                        line: entity.line,
                    },
                );
            }
        }
        Ok(())
    }
}

/// Decode the first two fields of an `IfcRoot`-derived entity
/// (`GlobalId`, `OwnerHistory`) and return `(GlobalId, Name)`.
///
/// For IFC4 `IfcWall` / `IfcSlab` / `IfcRoof` / `IfcSpace` the field
/// layout is:
///
/// ```text
/// GlobalId          : IfcGloballyUniqueId  (single-quoted string)
/// OwnerHistory      : IfcOwnerHistory      (#ref)
/// Name              : IfcLabel             (single-quoted string | $)
/// ...remaining IFC fields...
/// ```
///
/// We only need the first and third; the remaining fields (placement,
/// representation, predefined type, etc.) are decoded separately.
fn parse_root_like(entity: &RawEntity) -> Result<(String, String), IfcError> {
    let global_id = extract_nth_quoted(&entity.args, 0).ok_or_else(|| {
        IfcError::parse_error(entity.line, format!("{} missing GlobalId", entity.name))
    })?;
    let name = extract_nth_quoted(&entity.args, 2).unwrap_or_default();
    Ok((global_id, name))
}

/// 0-based index of `IfcSpace.LongName` in the IFC4 attribute chain
/// (issue #4880).
///
/// IFC4 `IfcSpace` inherits `LongName` from `IfcSpatialElement`, which
/// sits directly after `IfcProduct`'s `Representation`:
///
/// ```text
/// 0 GlobalId            4 ObjectType       8 CompositionType
/// 1 OwnerHistory        5 ObjectPlacement  9 InteriorOrExteriorSpace
/// 2 Name                6 Representation   10 PredefinedType
/// 3 Description         7 LongName         11 ElevationWithFlooring
/// ```
const IFCSPACE_LONG_NAME_ARG_INDEX: usize = 7;

/// 0-based index of `IfcSpace.LongName` in the IFC2X3-style attribute
/// chain, where `InteriorOrExteriorSpace` occupies slot 7 and
/// `LongName` follows in slot 8.
///
/// Only consulted when slot 7 does not carry a label, so IFC4 files
/// (whose slot 8 is the `CompositionType` enum) are unaffected.
const IFCSPACE_LONG_NAME_ARG_INDEX_LEGACY: usize = 8;

/// Extract `IfcSpace.LongName` from a raw IFC4 argument list
/// (issue #4880).
///
/// Returns `None` when the file carries no long name (`$`), when the
/// slot holds a non-label value (an enum such as `.ELEMENT.`), or when
/// the label is empty / whitespace-only.
fn extract_space_long_name(args: &str) -> Option<String> {
    let candidate = extract_nth_quoted(args, IFCSPACE_LONG_NAME_ARG_INDEX)
        .or_else(|| extract_nth_quoted(args, IFCSPACE_LONG_NAME_ARG_INDEX_LEGACY))?;
    let trimmed = candidate.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Resolve the file's declared length unit to a metres conversion
/// factor (issue #4876).
///
/// Follows `IfcProject.UnitsInContext` → `IfcUnitAssignment.Units`
/// and picks the first entry that is a length unit. When the file has
/// no project or no unit assignment, any `IfcSIUnit` /
/// `IfcConversionBasedUnit` length unit in the file is used. Files
/// that declare no length unit keep the historical behaviour: lengths
/// are taken as metres (factor 1.0).
fn compute_length_unit_factor(raw: &[RawEntity]) -> f64 {
    let by_id: HashMap<u64, &RawEntity> = raw.iter().map(|e| (e.id, e)).collect();

    let mut candidates: Vec<u64> = Vec::new();
    if let Some(project) = raw.iter().find(|e| e.name == "IFCPROJECT") {
        // IfcProject: (GlobalId, OwnerHistory, Name, Description,
        // ObjectType, LongName, Phase, RepresentationContexts,
        // UnitsInContext) — UnitsInContext is argument 8.
        if let Some(assignment_id) = extract_nth_ref(&project.args, 8) {
            if let Some(assignment) = by_id.get(&assignment_id) {
                if assignment.name == "IFCUNITASSIGNMENT" {
                    if let Some(ids) = extract_nth_ref_list(&assignment.args, 0) {
                        candidates = ids;
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        candidates = raw
            .iter()
            .filter(|e| e.name == "IFCSIUNIT" || e.name == "IFCCONVERSIONBASEDUNIT")
            .map(|e| e.id)
            .collect();
    }

    for id in candidates {
        if let Some(entity) = by_id.get(&id) {
            if let Some(factor) = length_factor_of_unit(entity, &by_id, 0) {
                if factor > 0.0 && factor.is_finite() {
                    return factor;
                }
            }
        }
    }
    1.0
}

/// Metres-per-unit factor for one unit entity, or `None` when the
/// entity is not a length unit this parser can resolve.
///
/// - `IFCSIUNIT(Dimensions, UnitType, Prefix, Name)`: only
///   `.LENGTHUNIT.` / `.METRE.` resolves, scaled by the SI prefix.
/// - `IFCCONVERSIONBASEDUNIT(Dimensions, Name, UnitType,
///   ConversionFactor)`: the factor is the referenced
///   `IfcMeasureWithUnit` value times the scale of its own unit
///   component (e.g. inch = 25.4 × the millimetre SI unit = 0.0254 m).
fn length_factor_of_unit(
    entity: &RawEntity,
    by_id: &HashMap<u64, &RawEntity>,
    depth: usize,
) -> Option<f64> {
    if depth > 4 {
        return None;
    }
    match entity.name.as_str() {
        "IFCSIUNIT" => {
            let unit_type = extract_nth_enum(&entity.args, 1)?;
            if unit_type != ".LENGTHUNIT." {
                return None;
            }
            let name = extract_nth_enum(&entity.args, 3)?;
            if name != ".METRE." {
                return None;
            }
            let prefix = extract_nth_enum(&entity.args, 2);
            Some(si_prefix_factor(prefix.as_deref()))
        }
        "IFCCONVERSIONBASEDUNIT" => {
            let unit_type = extract_nth_enum(&entity.args, 2)?;
            if unit_type != ".LENGTHUNIT." {
                return None;
            }
            let measure_id = extract_nth_ref(&entity.args, 3)?;
            let measure = by_id.get(&measure_id)?;
            if measure.name != "IFCMEASUREWITHUNIT" {
                return None;
            }
            // IfcMeasureWithUnit(ValueComponent, UnitComponent).
            let value_arg = extract_nth_arg(&measure.args, 0)?;
            let value = extract_measure_value(&value_arg)?;
            let component_factor = extract_nth_ref(&measure.args, 1)
                .and_then(|id| by_id.get(&id))
                .and_then(|unit| length_factor_of_unit(unit, by_id, depth + 1))
                .unwrap_or(1.0);
            Some(value * component_factor)
        }
        _ => None,
    }
}

/// Scale of an SI prefix enum (`.MILLI.` → 0.001); a missing prefix
/// (`$`) is the base unit itself.
fn si_prefix_factor(prefix: Option<&str>) -> f64 {
    match prefix {
        Some(".EXA.") => 1e18,
        Some(".PETA.") => 1e15,
        Some(".TERA.") => 1e12,
        Some(".GIGA.") => 1e9,
        Some(".MEGA.") => 1e6,
        Some(".KILO.") => 1e3,
        Some(".HECTO.") => 1e2,
        Some(".DECA.") => 1e1,
        Some(".DECI.") => 1e-1,
        Some(".CENTI.") => 1e-2,
        Some(".MILLI.") => 1e-3,
        Some(".MICRO.") => 1e-6,
        Some(".NANO.") => 1e-9,
        Some(".PICO.") => 1e-12,
        Some(".FEMTO.") => 1e-15,
        Some(".ATTO.") => 1e-18,
        _ => 1.0,
    }
}

/// Numeric value inside a typed measure argument such as
/// `IFCLENGTHMEASURE(25.4)`; a bare real is accepted as-is.
fn extract_measure_value(arg: &str) -> Option<f64> {
    let s = arg.trim();
    if let Some(open) = s.find('(') {
        let close = s.rfind(')')?;
        if close <= open {
            return None;
        }
        s[open + 1..close].trim().parse::<f64>().ok()
    } else {
        s.parse::<f64>().ok()
    }
}

/// Extract the n-th argument (0-indexed) from a comma-separated arg
/// body, respecting parentheses, single quotes, and enums.
fn extract_nth_arg(args: &str, n: usize) -> Option<String> {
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
        return Some(args[start..i].trim().to_string());
    }
    None
}

fn extract_nth_quoted(args: &str, n: usize) -> Option<String> {
    let arg = extract_nth_arg(args, n)?;
    let s = arg.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') || bytes.last() != Some(&b'\'') {
        return None;
    }
    let inner = &s[1..s.len() - 1];
    Some(inner.replace("''", "'"))
}

fn extract_nth_enum(args: &str, n: usize) -> Option<String> {
    let arg = extract_nth_arg(args, n)?;
    let s = arg.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'.') || bytes.last() != Some(&b'.') {
        return None;
    }
    Some(s.to_string())
}

fn extract_enum(args: &str, n: usize) -> Option<String> {
    extract_nth_enum(args, n)
}

/// Extract the n-th argument of an entity body as an entity reference.
///
/// `pub(crate)` so the mapper can walk relationship entities that are
/// kept in the generic entity map (issue #4877).
pub(crate) fn extract_nth_ref(args: &str, n: usize) -> Option<u64> {
    let arg = extract_nth_arg(args, n)?;
    let s = arg.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'#') {
        return None;
    }
    s[1..].parse().ok()
}

/// Extract the n-th argument of an entity body as a list of entity
/// references.
///
/// `pub(crate)` so the mapper can walk relationship entities that are
/// kept in the generic entity map (issue #4877).
pub(crate) fn extract_nth_ref_list(args: &str, n: usize) -> Option<Vec<u64>> {
    let arg = extract_nth_arg(args, n)?;
    let s = arg.trim();
    if !s.starts_with('(') || !s.ends_with(')') {
        return None;
    }
    let inner = &s[1..s.len() - 1];
    let mut out = Vec::new();
    for piece in inner.split(',') {
        let piece = piece.trim();
        if let Some(rest) = piece.strip_prefix('#') {
            if let Ok(id) = rest.parse::<u64>() {
                out.push(id);
            }
        }
    }
    Some(out)
}

fn extract_nth_real(args: &str, n: usize) -> Option<f64> {
    let arg = extract_nth_arg(args, n)?;
    let s = arg.trim();
    if s == "$" || s == "*" {
        return None;
    }
    s.parse::<f64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_ifc4_document() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCWALL('0W4llGu1D00000000000',#2,'Wall-1','Description',$,$,$,$,.NOTDEFINED.);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        assert_eq!(model.schema.as_deref(), Some("IFC4"));
        assert_eq!(model.walls.len(), 1);
        assert_eq!(model.walls[0].name, "Wall-1");
        assert_eq!(model.walls[0].global_id, "0W4llGu1D00000000000");
    }

    #[test]
    fn classifies_wall_standard_case_as_wall() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCWALLSTANDARDCASE('0W4llGu1D00000000000',#2,'Wall-Std',$,$,$,$,$,.NOTDEFINED.);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        assert_eq!(model.walls.len(), 1);
        assert_eq!(model.walls[0].name, "Wall-Std");
    }

    #[test]
    fn parses_slab_with_predefined_type() {
        // IFC4 ADD2 IfcSlab inherits through IfcRoot → IfcObjectDefinition
        // → IfcObject → IfcProduct → IfcElement → IfcBuildingElement →
        // IfcSlab, giving 9 total 0-indexed fields:
        //   0=GlobalId, 1=OwnerHistory, 2=Name, 3=Description,
        //   4=ObjectType, 5=ObjectPlacement, 6=Representation,
        //   7=Tag, 8=PredefinedType.
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSLAB('0Sl4bGu1D000000000000',#2,'Slab','Slab desc','FloorType',$,$,$,.FLOOR.);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        assert_eq!(model.slabs.len(), 1);
        assert_eq!(model.slabs[0].name, "Slab");
        assert_eq!(model.slabs[0].predefined_type, ".FLOOR.");
    }

    #[test]
    fn parses_space_long_name_and_keeps_room_number() {
        // Issue #4880: IFC4 `IfcSpace` inherits `LongName` from
        // `IfcSpatialElement`, which sits directly after
        // `IfcProduct.Representation` (slot 7):
        //   0=GlobalId, 1=OwnerHistory, 2=Name, 3=Description,
        //   4=ObjectType, 5=ObjectPlacement, 6=Representation,
        //   7=LongName, 8=CompositionType, 9=InteriorOrExteriorSpace,
        //   10=PredefinedType, 11=ElevationWithFlooring.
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
        assert_eq!(model.spaces.len(), 1);
        let space = &model.spaces[0];
        // The room number stays available on the parsed space ...
        assert_eq!(space.name, "1");
        // ... and the human-readable long name is captured separately.
        assert_eq!(space.long_name.as_deref(), Some("Living"));
        assert_eq!(space.display_name(), "Living");
    }

    #[test]
    fn space_without_long_name_falls_back_to_name() {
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
        assert_eq!(model.spaces.len(), 1);
        let space = &model.spaces[0];
        assert_eq!(space.long_name, None);
        assert_eq!(space.name, "1");
        assert_eq!(space.display_name(), "1");
    }

    #[test]
    fn space_with_empty_long_name_falls_back_to_name() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSPACE('0Sp4cGu1D0000000000',#2,'1',$,$,$,$,'  ',.ELEMENT.,.INTERNAL.,$,$);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        let space = &model.spaces[0];
        assert_eq!(space.long_name, None);
        assert_eq!(space.display_name(), "1");
    }

    #[test]
    fn parses_space_and_material_chain() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSPACE('0Sp4cGu1D0000000000',#2,'Zone1',$,$,$,$,.ELEMENT.,.INTERNAL.,$);
#10=IFCMATERIAL('Concrete',$,'concrete');
#11=IFCMATERIALLAYER(#10,0.200,$,'SlabConcrete',$,$,$);
#12=IFCMATERIALLAYERSET((#11),'SlabLayers',$);
#13=IFCMATERIALLAYERSETUSAGE(#12,.AXIS3.,.POSITIVE.,0.,$);
#14=IFCRELASSOCIATESMATERIAL('0R3lGu1D0000000000',#2,$,$,(#1),#13);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        assert_eq!(model.spaces.len(), 1);
        assert_eq!(model.spaces[0].name, "Zone1");
        assert_eq!(model.material_layers.len(), 1);
        assert_eq!(model.material_layers[0].thickness, 0.200);
        assert_eq!(model.material_layers[0].material_id, 10);
        assert_eq!(model.layer_sets.len(), 1);
        assert_eq!(model.layer_sets[0].layer_ids, vec![11]);
        assert_eq!(model.layer_set_usages.len(), 1);
        assert_eq!(model.material_associations.len(), 1);
        assert_eq!(model.material_associations[0].related_object_ids, vec![1]);
    }

    #[test]
    fn converts_millimetre_layer_thickness_to_metres() {
        // Issue #4876: a millimetre-authored file (the common real-world
        // case) must not import a 200 mm layer as a 200 m layer.
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#15=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);
#16=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);
#18=IFCUNITASSIGNMENT((#15,#16));
#20=IFCPROJECT('0Pr0jGu1D000000000000',#2,'Project',$,$,$,$,(#19),#18);
#10=IFCMATERIAL('Brick',$,'brick');
#11=IFCMATERIALLAYER(#10,200.,$,'BrickLayer',$,$,$);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        assert_eq!(model.length_unit_factor, 0.001);
        assert_eq!(model.material_layers.len(), 1);
        assert!((model.material_layers[0].thickness - 0.200).abs() < 1e-12);
    }

    #[test]
    fn converts_inch_conversion_based_unit_to_metres() {
        // Issue #4876: imperial files declare the length unit as an
        // IfcConversionBasedUnit (1 inch = 25.4 mm exactly).
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#14=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);
#15=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);
#16=IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(25.4),#15);
#17=IFCCONVERSIONBASEDUNIT(#14,'inch',.LENGTHUNIT.,#16);
#18=IFCUNITASSIGNMENT((#17));
#20=IFCPROJECT('0Pr0jGu1D000000000000',#2,'Project',$,$,$,$,(#19),#18);
#10=IFCMATERIAL('Plywood',$,'wood');
#11=IFCMATERIALLAYER(#10,4.,$,'PlywoodLayer',$,$,$);
ENDSEC;
END-ISO-10303-21;
";
        let model = IfcParser::from_str(src).expect("parses");
        assert!((model.length_unit_factor - 0.0254).abs() < 1e-12);
        assert_eq!(model.material_layers.len(), 1);
        assert!((model.material_layers[0].thickness - 0.1016).abs() < 1e-9);
    }

    #[test]
    fn rejects_non_ifc4_schema() {
        let src = "\
ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC2X3'));
ENDSEC;
DATA;
ENDSEC;
END-ISO-10303-21;
";
        let err = IfcParser::from_str(src).expect_err("rejects IFC2X3");
        assert!(matches!(err, IfcError::UnsupportedSchema(_)));
    }

    #[test]
    fn extract_nth_quoted_handles_doubled_quote() {
        let args = "'It''s ok',$,.NOTDEFINED.";
        let v = extract_nth_quoted(args, 0).expect("first arg is quoted");
        assert_eq!(v, "It's ok");
        assert_eq!(extract_nth_quoted(args, 1), None);
        assert_eq!(extract_nth_enum(args, 2).as_deref(), Some(".NOTDEFINED."));
    }
}
