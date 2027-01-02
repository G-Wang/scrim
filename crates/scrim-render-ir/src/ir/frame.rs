//! Core frame container (`Frame`), validated frame cache (`PreparedFrame`), and screen-space projection (`ProjectedInstance`).

use super::assets::{
    bounded_lightmap_uvs, bounded_skin_influences, bounded_skin_palettes, bounded_textures,
    budget_byte_size,
};
use super::helpers::{aabb_finite, mat4_finite, vec4_finite};
use super::lights::bounded_area_lights;
use super::post_fx::bounded_local_fog_volumes;
use super::prepared_mesh::bounded_prepared_meshes;
use super::{
    AreaLight, Camera, DirectionalLight, Environment, Instance, LightmapUvData, LocalFogVolume,
    MAX_AREA_LIGHTS, MAX_CUSTOM_MESHES, MAX_FRAME_LIGHTMAP_UV_BYTES,
    MAX_FRAME_SKIN_INFLUENCE_BYTES, MAX_FRAME_SKIN_MATRICES, MAX_FRAME_TEXTURE_BYTES,
    MAX_FRAME_TEXTURES, MAX_INSTANCES, MAX_LOCAL_FOG_VOLUMES, MAX_POINT_LIGHTS,
    MAX_REGISTERED_TEXTURE_BYTES, MAX_SHADOWED_POINT_LIGHTS, MAX_SKIN_PALETTES,
    MAX_TEXTURE_BUDGET_LARGEST_KEYS, MAX_TEXTURE_BUDGET_MISSING_KEYS, MAX_TEXTURES,
    MAX_UV_MAGNITUDE, OccludedHighlightConfig, PlanarReflectionConfig, PointLight, PostFxConfig,
    PreparedMesh, Primitive, ReflectionProbeConfig, SkinInfluenceData, SkinPaletteData,
    SurfaceFieldConfig, TextureBudget, TextureBudgetEntry, TextureColorSpace, TextureData,
    render_err,
};
use crate::mesh::skin::PosedBoundsTelemetry;
use crate::mesh::{Aabb, MeshData, primitive_local_aabb};
use crate::surface_shader::{
    MAX_FRAME_SURFACE_SHADERS, MAX_REGISTERED_SURFACE_SHADER_BYTES, MAX_SURFACE_SHADERS,
    SurfaceShaderBudget, SurfaceShaderData,
};
use scrim_core::glam::{Vec3, Vec4};
use scrim_core::{Error, Sim, Value};
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Complete, immutable, strongly-typed 3D Render IR for a single simulation frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub tick: u64,
    pub elapsed_s: f64,
    pub camera: Camera,
    pub environment: Environment,
    pub sun: DirectionalLight,
    pub point_lights: Vec<PointLight>,
    pub custom_meshes: BTreeMap<String, MeshData>,
    /// Opt-in validated, immutable [`PreparedMesh`] registry for zero-copy, zero-rehash
    /// static custom geometry shared across frames (`Primitive::Custom(name)` resolves
    /// against both `custom_meshes` and `prepared_meshes`; duplicate keys are rejected).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_prepared_meshes"
    )]
    pub prepared_meshes: BTreeMap<String, PreparedMesh>,
    /// Optional per-vertex [`SkinInfluence`](crate::mesh::skin::SkinInfluence) streams keyed by custom mesh name.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_skin_influences"
    )]
    pub skin_influences: BTreeMap<String, SkinInfluenceData>,
    /// Optional per-vertex UV1 lightmap coordinate streams keyed by custom mesh name.
    ///
    /// When present for a `Primitive::Custom(name)` mesh whose material binds
    /// `lightmap_texture`, lightmap sampling reads UV1 instead of vertex UV0 before
    /// applying `Material::lightmap_uv_scale` and `Material::lightmap_uv_offset`.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_lightmap_uvs"
    )]
    pub lightmap_uvs: BTreeMap<String, LightmapUvData>,
    /// Optional validated column-major joint matrix palettes keyed by stable numeric ID.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_skin_palettes"
    )]
    pub skin_palettes: BTreeMap<u64, SkinPaletteData>,
    /// Decoded, shareable images, ordered by the caller's stable key.
    #[serde(default, deserialize_with = "bounded_textures")]
    pub textures: BTreeMap<u64, TextureData>,
    pub instances: Vec<Instance>,
    /// Opt-in linear HDR + depth post-processing pipeline settings.
    #[serde(default, skip_serializing_if = "PostFxConfig::is_default")]
    pub post_fx: PostFxConfig,
    /// Optional silhouette visible only behind an opaque blocker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occluded_highlight: Option<OccludedHighlightConfig>,
    /// Opt-in horizontal planar reflection plane (`y = plane_y`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planar_reflection: Option<PlanarReflectionConfig>,
    /// Opt-in analytical world-space HDR local fog volumes (capped at [`MAX_LOCAL_FOG_VOLUMES`]).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_local_fog_volumes"
    )]
    pub local_fog_volumes: Vec<LocalFogVolume>,
    /// Opt-in rectangular LTC area lights (capped at [`MAX_AREA_LIGHTS`]).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_area_lights"
    )]
    pub area_lights: Vec<AreaLight>,
    /// Opt-in bounded WGSL `eval_surface` surface shader snippets keyed by stable
    /// numeric ID (registered catalog capped at [`MAX_SURFACE_SHADERS`] entries and
    /// [`MAX_REGISTERED_SURFACE_SHADER_BYTES`]; distinct keys actively referenced by
    /// [`Frame::instances`] are capped at [`MAX_FRAME_SURFACE_SHADERS`]).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_surface_shaders"
    )]
    pub surface_shaders: BTreeMap<u64, SurfaceShaderData>,
    /// Opt-in stateless baked 2D octahedral HDR reflection probe for local specular IBL
    /// with optional box-projected parallax correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflection_probe: Option<ReflectionProbeConfig>,
    /// Opt-in world-space linear RGBA simulation field projected into
    /// `SurfaceInput.field` for all `eval_surface` hooks independently of per-mesh UVs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_field: Option<SurfaceFieldConfig>,
}

fn bounded_surface_shaders<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<u64, SurfaceShaderData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<u64, SurfaceShaderData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique surface shader keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut shaders = BTreeMap::new();
            let mut remaining_bytes = MAX_REGISTERED_SURFACE_SHADER_BYTES;
            while let Some(key) = map.next_key::<u64>()? {
                if shaders.len() == MAX_SURFACE_SHADERS {
                    return Err(serde::de::Error::custom(format!(
                        "surface_shaders exceed MAX_SURFACE_SHADERS ({MAX_SURFACE_SHADERS})"
                    )));
                }
                if shaders.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate surface_shaders key {key}"
                    )));
                }
                let shader = map.next_value::<SurfaceShaderData>()?;
                remaining_bytes = remaining_bytes.checked_sub(shader.byte_size()).ok_or_else(|| {
                    serde::de::Error::custom(format!(
                        "surface_shaders exceed MAX_REGISTERED_SURFACE_SHADER_BYTES ({MAX_REGISTERED_SURFACE_SHADER_BYTES})"
                    ))
                })?;
                shaders.insert(key, shader);
            }
            Ok(shaders)
        }
    }
    d.deserialize_map(Registry)
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            tick: 0,
            elapsed_s: 0.0,
            camera: Camera::default(),
            environment: Environment::default(),
            sun: DirectionalLight::default(),
            point_lights: Vec::new(),
            custom_meshes: BTreeMap::new(),
            prepared_meshes: BTreeMap::new(),
            skin_influences: BTreeMap::new(),
            lightmap_uvs: BTreeMap::new(),
            skin_palettes: BTreeMap::new(),
            textures: BTreeMap::new(),
            instances: Vec::new(),
            post_fx: PostFxConfig::default(),
            occluded_highlight: None,
            planar_reflection: None,
            local_fog_volumes: Vec::new(),
            area_lights: Vec::new(),
            surface_shaders: BTreeMap::new(),
            reflection_probe: None,
            surface_field: None,
        }
    }
}

/// Projected screen-space summary of one [`Instance`] for agent inspection and visual invariants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectedInstance {
    pub id: u64,
    pub label: String,
    pub world_aabb: Aabb,
    pub on_screen: bool,
    pub clipped: bool,
    /// Minimum WebGPU NDC depth in `[0.0, 1.0]` when in front of the camera, or `-1.0` when completely behind the near plane.
    pub depth_min: f32,
    /// Maximum WebGPU NDC depth in `[0.0, 1.0]` when in front of the camera, or `-1.0` when completely behind the near plane.
    pub depth_max: f32,
    /// Clamped viewport rectangle `[x0, y0, x1, y1]` in pixels (when `on_screen` is true).
    pub screen_bbox: Option<[f32; 4]>,
    /// Percentage (`0.0..=100.0`) of viewport pixels covered by `screen_bbox`.
    pub coverage_pct: f32,
}

/// Maximum number of sorted sample names returned in [`CustomMeshBudget::missing_names`]
/// and [`CustomMeshBudget::duplicate_names`].
pub const MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES: usize = 16;

/// Read-only CPU budget summary of registered vs. referenced custom meshes and parallel
/// vertex streams (`skin_influences`, `lightmap_uvs`) on a [`Frame`].
///
/// Computed on demand by [`Frame::custom_mesh_budget`] (safe even on unvalidated, duplicate-key,
/// missing-key, or over-cap frames) without mutating the frame or affecting [`Frame::ir_hash`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomMeshBudget {
    /// Entries currently registered in [`Frame::custom_meshes`].
    pub registered_raw: usize,
    /// Entries currently registered in [`Frame::prepared_meshes`].
    pub registered_prepared: usize,
    /// Combined registered custom mesh entries (`registered_raw + registered_prepared`).
    pub registered_total: usize,
    /// Maximum combined registered custom mesh entries allowed ([`MAX_CUSTOM_MESHES`]).
    pub max_registered: usize,
    /// Distinct registered custom mesh names referenced by at least one [`Instance`]
    /// (`Primitive::Custom(name)`).
    pub referenced: usize,
    /// Entries in [`Frame::custom_meshes`] not referenced by any [`Instance`].
    pub unused_raw: usize,
    /// Entries in [`Frame::prepared_meshes`] not referenced by any [`Instance`].
    pub unused_prepared: usize,
    /// Total unused custom mesh map entries (`unused_raw + unused_prepared`).
    pub unused_total: usize,
    /// Total distinct custom mesh names referenced by [`Frame::instances`] that are absent
    /// from both [`Frame::custom_meshes`] and [`Frame::prepared_meshes`].
    pub missing_count: usize,
    /// Sorted ascending sample of missing referenced custom mesh names
    /// (capped at [`MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES`]).
    pub missing_names: Vec<String>,
    /// Total distinct custom mesh names registered in BOTH [`Frame::custom_meshes`] and
    /// [`Frame::prepared_meshes`].
    pub duplicate_count: usize,
    /// Sorted ascending sample of duplicate custom mesh names
    /// (capped at [`MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES`]).
    pub duplicate_names: Vec<String>,
    /// Total entries currently registered in [`Frame::skin_influences`].
    pub skin_influence_count: usize,
    /// Entries in [`Frame::skin_influences`] whose mesh name is not referenced by any [`Instance`].
    pub unused_skin_influence_count: usize,
    /// Entries in [`Frame::skin_influences`] with no matching [`Frame::custom_meshes`] or
    /// [`Frame::prepared_meshes`] entry.
    pub orphan_skin_influence_count: usize,
    /// Total entries currently registered in [`Frame::lightmap_uvs`].
    pub lightmap_uv_count: usize,
    /// Entries in [`Frame::lightmap_uvs`] whose mesh name is not referenced by any [`Instance`].
    pub unused_lightmap_uv_count: usize,
    /// Entries in [`Frame::lightmap_uvs`] with no matching [`Frame::custom_meshes`] or
    /// [`Frame::prepared_meshes`] entry.
    pub orphan_lightmap_uv_count: usize,
}

impl CustomMeshBudget {
    /// Remaining combined custom mesh registration slots (`max_registered.saturating_sub(registered_total)`).
    #[inline]
    #[must_use]
    pub fn remaining_registered(&self) -> usize {
        self.max_registered.saturating_sub(self.registered_total)
    }

    /// Combined registered custom mesh entries over `max_registered` (`0` if within limit).
    #[inline]
    #[must_use]
    pub fn over_registered(&self) -> usize {
        self.registered_total.saturating_sub(self.max_registered)
    }

    /// `true` when `missing_count > missing_names.len()`.
    #[inline]
    #[must_use]
    pub fn missing_truncated(&self) -> bool {
        self.missing_count > self.missing_names.len()
    }

    /// `true` when `duplicate_count > duplicate_names.len()`.
    #[inline]
    #[must_use]
    pub fn duplicate_truncated(&self) -> bool {
        self.duplicate_count > self.duplicate_names.len()
    }

    /// `true` when combined mesh count, parallel stream counts, duplicate keys, missing
    /// referenced names, and orphan stream checks are all within valid [`Frame::validate`]
    /// custom-mesh registry bounds.
    ///
    /// Note: per-mesh vertex/index validity, non-empty key names, vertex-count matching, and
    /// stream byte caps are still checked by [`Frame::validate`].
    #[inline]
    #[must_use]
    pub fn is_within_limits(&self) -> bool {
        self.registered_raw
            .checked_add(self.registered_prepared)
            .is_some_and(|sum| sum == self.registered_total && sum <= self.max_registered)
            && self.skin_influence_count <= self.max_registered
            && self.lightmap_uv_count <= self.max_registered
            && self.missing_count == 0
            && self.missing_names.is_empty()
            && self.duplicate_count == 0
            && self.duplicate_names.is_empty()
            && self.orphan_skin_influence_count == 0
            && self.orphan_lightmap_uv_count == 0
    }
}

/// Counts of unused entries removed by [`Frame::retain_referenced_custom_meshes`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomMeshTrim {
    /// Entries removed from [`Frame::custom_meshes`].
    pub custom_meshes: usize,
    /// Entries removed from [`Frame::prepared_meshes`].
    pub prepared_meshes: usize,
    /// Entries removed from [`Frame::skin_influences`].
    pub skin_influences: usize,
    /// Entries removed from [`Frame::lightmap_uvs`].
    pub lightmap_uvs: usize,
}

impl CustomMeshTrim {
    /// Total geometry entries removed (`custom_meshes + prepared_meshes`).
    #[inline]
    #[must_use]
    pub const fn meshes_removed(&self) -> usize {
        self.custom_meshes.saturating_add(self.prepared_meshes)
    }

    /// Total entries removed across geometry maps and parallel vertex streams.
    #[inline]
    #[must_use]
    pub const fn total_removed(&self) -> usize {
        self.custom_meshes
            .saturating_add(self.prepared_meshes)
            .saturating_add(self.skin_influences)
            .saturating_add(self.lightmap_uvs)
    }

    /// Returns `true` when no entries were removed from any map.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.custom_meshes == 0
            && self.prepared_meshes == 0
            && self.skin_influences == 0
            && self.lightmap_uvs == 0
    }
}

pub(super) type CustomBounds<'a> = BTreeMap<(&'a str, Option<u64>), Aabb>;
type CustomMeshHashes<'a> = BTreeMap<&'a str, std::sync::OnceLock<[u64; 2]>>;
type OwnedCustomBounds = BTreeMap<String, BTreeMap<Option<u64>, Aabb>>;
type OwnedCustomMeshHashes = BTreeMap<String, std::sync::OnceLock<[u64; 2]>>;

#[derive(Debug)]
pub(super) enum PreparedBounds<'a> {
    Owned(CustomBounds<'a>),
    Borrowed(&'a OwnedCustomBounds),
}

impl PreparedBounds<'_> {
    #[inline]
    fn get(&self, name: &str, palette: Option<u64>) -> Option<Aabb> {
        match self {
            Self::Owned(map) => map.get(&(name, palette)).copied(),
            Self::Borrowed(map) => map.get(name)?.get(&palette).copied(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Owned(map) => map.len(),
            Self::Borrowed(map) => map.values().map(BTreeMap::len).sum(),
        }
    }
}

#[derive(Debug)]
enum PreparedMeshHashes<'a> {
    Owned(CustomMeshHashes<'a>),
    Borrowed(&'a OwnedCustomMeshHashes),
}

impl PreparedMeshHashes<'_> {
    #[inline]
    fn get(&self, name: &str) -> Option<&std::sync::OnceLock<[u64; 2]>> {
        match self {
            Self::Owned(map) => map.get(name),
            Self::Borrowed(map) => map.get(name),
        }
    }
}

/// Maximum total CPU workers (calling thread plus scoped helper threads) accepted by
/// [`PreparedFrame::prepare_with_workers`] and [`OwnedPreparedFrame::prepare_with_workers`].
pub const MAX_PREPARE_WORKERS: usize = 64;

/// Minimum cumulative bind vertices across `>= 2` distinct `(mesh, palette)` skin pairs
/// required before [`PreparedFrame::prepare_with_workers`] spawns scoped worker threads.
/// Smaller frames stay on the zero-thread serial fast path.
pub const MIN_PARALLEL_SKIN_VERTICES: u64 = 32_768;

/// Deterministic CPU skinning validation counters captured during [`PreparedFrame::prepare`]
/// or [`PreparedFrame::prepare_with_workers`].
///
/// Useful for scaling regression gates and frame-preparation telemetry without mutating
/// [`Frame`] or affecting [`Frame::ir_hash`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedSkinStats {
    /// Distinct `(mesh, palette)` pairs validated and bounded during preparation.
    pub distinct_posed_pairs: u64,
    /// Total skinned instances referencing a validated `(mesh, palette)` pair.
    pub skinned_instances: u64,
    /// Total bind vertices walked across all distinct `(mesh, palette)` pairs.
    pub posed_vertices_walked: u64,
    /// Distinct consecutive influence blends evaluated (lower when adjacent vertices share weights).
    pub influence_blends_computed: u64,
    /// Vertices that fell back from the analytical normal certificate to exact 3× cofactor checks.
    pub normal_cofactor_fallbacks: u64,
}

/// One validated, immutable frame and the local bounds of every referenced
/// custom mesh in each pose. Share it across inspection, projection, hashing
/// and rendering. Drop it before changing any part of the source frame.
/// There is no cross-frame cache and no lookup by instance ID.
///
/// ```
/// use scrim_render_ir::{Frame, PreparedFrame};
/// let frame = Frame::default();
/// let prepared = PreparedFrame::prepare(&frame)?;
/// let inspect = prepared.to_inspect_json(640, 360)?;
/// assert_eq!(inspect["ir_hash"], prepared.ir_hash());
/// # Ok::<(), scrim_core::Error>(())
/// ```
#[derive(Debug)]
pub struct PreparedFrame<'a> {
    frame: &'a Frame,
    pub(super) custom_bounds: PreparedBounds<'a>,
    custom_mesh_hashes: PreparedMeshHashes<'a>,
    skin_stats: PreparedSkinStats,
}

impl<'a> PreparedFrame<'a> {
    /// Validate and collect local bounds once per distinct mesh/palette pair (serial path).
    pub fn prepare(frame: &'a Frame) -> Result<Self, Error> {
        Self::prepare_with_workers(frame, 1)
    }

    /// Opt-in variant of [`Self::prepare`] that evaluates independent deduplicated
    /// `(mesh, palette)` skin pairs across up to `max_workers` CPU workers (clamped to
    /// `1..=MAX_PREPARE_WORKERS`, counting the calling thread).
    ///
    /// Preserves the zero-thread serial fast path when `max_workers <= 1`, when at most one
    /// distinct skinned pair is referenced, when cumulative bind vertices across distinct
    /// skinned pairs are below [`MIN_PARALLEL_SKIN_VERTICES`], or on `wasm` targets.
    ///
    /// Produces bit-identical local/world AABBs, [`PreparedSkinStats`], canonical `ir_hash`,
    /// and exact frame-order validation error selection compared to [`Self::prepare`].
    pub fn prepare_with_workers(frame: &'a Frame, max_workers: usize) -> Result<Self, Error> {
        let (custom_bounds, custom_mesh_hashes, skin_stats) =
            frame.validate_and_collect_with_workers(true, max_workers)?;
        Ok(Self {
            frame,
            custom_bounds: PreparedBounds::Owned(custom_bounds),
            custom_mesh_hashes: PreparedMeshHashes::Owned(custom_mesh_hashes),
            skin_stats,
        })
    }

    /// The exact frame used for preparation.
    pub fn frame(&self) -> &'a Frame {
        self.frame
    }

    /// Deterministic CPU skinning validation counters recorded during [`Self::prepare`]
    /// or [`Self::prepare_with_workers`].
    #[inline]
    pub fn skin_stats(&self) -> PreparedSkinStats {
        self.skin_stats
    }

    /// Canonical Render IR digest. Reuses validation, including skin checks.
    pub fn ir_hash(&self) -> String {
        self.frame.ir_hash_validated()
    }

    /// Returns `(content_hash, bytes_hashed_now)` for a custom or prepared mesh.
    ///
    /// `bytes_hashed_now` is `0` for [`PreparedMesh`] entries (hashed once at construction)
    /// and for repeat lookups of raw `Frame::custom_meshes` on the same [`PreparedFrame`].
    #[doc(hidden)]
    pub fn custom_mesh_hash(&self, name: &str) -> Option<([u64; 2], u64)> {
        if let Some(pm) = self.frame.prepared_meshes.get(name) {
            return Some((pm.content_hash(), 0));
        }
        let cell = self.custom_mesh_hashes.get(name)?;
        let mut hashed_bytes = 0u64;
        let hash = *cell.get_or_init(|| {
            let mesh = &self.frame.custom_meshes[name];
            hashed_bytes = mesh.raw_byte_size();
            mesh.content_hash()
        });
        Some((hash, hashed_bytes))
    }

    /// World bounds of the entire scene, or the standard empty-scene box.
    pub fn scene_aabb(&self) -> Result<Aabb, Error> {
        self.instances_aabb(&self.frame.instances)
    }

    #[doc(hidden)]
    pub fn instances_aabb(&self, instances: &[Instance]) -> Result<Aabb, Error> {
        Ok(self
            .bounds_for(instances, |_| true)?
            .unwrap_or_else(empty_scene_bounds))
    }

    #[doc(hidden)]
    pub fn bounds_for(
        &self,
        instances: &[Instance],
        include: impl Fn(&Instance) -> bool,
    ) -> Result<Option<Aabb>, Error> {
        union_bounds(instances, include, |index, inst| {
            self.instance_world_aabb(index, inst)
        })
    }

    /// Accept an instance from the source frame or its ordered multiview subset.
    #[doc(hidden)]
    pub fn instance_world_aabb(&self, index: usize, inst: &Instance) -> Result<Aabb, Error> {
        let Primitive::Custom(name) = &inst.mesh else {
            return self.frame.instance_world_aabb(inst);
        };
        custom_world_bounds(index, inst, self.local(index, name, inst.skin_palette)?)
    }

    fn local(&self, index: usize, name: &str, palette: Option<u64>) -> Result<Aabb, Error> {
        self.custom_bounds.get(name, palette).ok_or_else(|| {
            render_err(format!(
                "instance {index} has no prepared bounds for {name:?}"
            ))
        })
    }

    /// Inspect projected geometry without revalidating or reskinning the frame.
    pub fn to_inspect_json(&self, width: u32, height: u32) -> Result<Value, Error> {
        let projected = self.project_instances(width, height)?;
        Ok(self
            .frame
            .inspect_projected(width, height, &self.ir_hash(), &projected))
    }
}

/// Owned, validated, `Send + Sync` equivalent of [`PreparedFrame`].
///
/// Validates a [`Frame`] and collects custom/skinned local bounds once so the
/// prepared payload can cross a thread boundary by value under
/// `#![forbid(unsafe_code)]` (for example, overlapping CPU frame preparation
/// with GPU command encoding in `scrim-platform`), borrow a zero-allocation
/// [`PreparedFrame`] view via [`Self::as_prepared`], and later reclaim the
/// underlying [`Frame`] via [`Self::into_frame`] for slot buffer reuse
/// ([`Frame::clear_for_reuse`]).
#[derive(Debug)]
pub struct OwnedPreparedFrame {
    frame: Frame,
    custom_bounds: OwnedCustomBounds,
    custom_mesh_hashes: OwnedCustomMeshHashes,
    skin_stats: PreparedSkinStats,
}

impl OwnedPreparedFrame {
    /// Validates `frame` and collects local bounds once per distinct mesh/palette pair (serial path).
    pub fn prepare(frame: Frame) -> Result<Self, Error> {
        Self::prepare_or_return_with_workers(frame, 1).map_err(|(_, err)| err)
    }

    /// Opt-in variant of [`Self::prepare`] using up to `max_workers` CPU workers (clamped to
    /// `1..=MAX_PREPARE_WORKERS`) for independent deduplicated skin pairs, matching
    /// [`PreparedFrame::prepare_with_workers`] bit-for-bit.
    pub fn prepare_with_workers(frame: Frame, max_workers: usize) -> Result<Self, Error> {
        Self::prepare_or_return_with_workers(frame, max_workers).map_err(|(_, err)| err)
    }

    /// Like [`Self::prepare`], returning the original `frame` alongside any
    /// validation [`Error`] so callers reusing a fixed pool of [`Frame`] buffers
    /// never lose their slot capacity on invalid input.
    #[allow(clippy::result_large_err)]
    pub fn prepare_or_return(frame: Frame) -> Result<Self, (Frame, Error)> {
        Self::prepare_or_return_with_workers(frame, 1)
    }

    /// Like [`Self::prepare_with_workers`], returning the original `frame` alongside any
    /// validation [`Error`] so callers reusing a fixed pool of [`Frame`] buffers
    /// never lose their slot capacity on invalid input.
    #[allow(clippy::result_large_err)]
    pub fn prepare_or_return_with_workers(
        frame: Frame,
        max_workers: usize,
    ) -> Result<Self, (Frame, Error)> {
        let prepared_parts = match frame.validate_and_collect_with_workers(true, max_workers) {
            Ok((bounds, hashes, skin_stats)) => {
                let mut owned_bounds = OwnedCustomBounds::new();
                for ((name, palette), aabb) in bounds {
                    owned_bounds
                        .entry(name.to_owned())
                        .or_default()
                        .insert(palette, aabb);
                }
                let mut owned_hashes = OwnedCustomMeshHashes::new();
                for (name, cell) in hashes {
                    owned_hashes.insert(name.to_owned(), cell);
                }
                Ok((owned_bounds, owned_hashes, skin_stats))
            }
            Err(err) => Err(err),
        };
        match prepared_parts {
            Ok((custom_bounds, custom_mesh_hashes, skin_stats)) => Ok(Self {
                frame,
                custom_bounds,
                custom_mesh_hashes,
                skin_stats,
            }),
            Err(err) => Err((frame, err)),
        }
    }

    /// Borrows a zero-allocation [`PreparedFrame`] view over this owned prepared frame.
    #[inline]
    pub fn as_prepared(&self) -> PreparedFrame<'_> {
        PreparedFrame {
            frame: &self.frame,
            custom_bounds: PreparedBounds::Borrowed(&self.custom_bounds),
            custom_mesh_hashes: PreparedMeshHashes::Borrowed(&self.custom_mesh_hashes),
            skin_stats: self.skin_stats,
        }
    }

    /// Returns a read-only reference to the validated [`Frame`].
    #[inline]
    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Deterministic CPU skinning validation counters recorded during [`Self::prepare`].
    #[inline]
    pub fn skin_stats(&self) -> PreparedSkinStats {
        self.skin_stats
    }

    /// Canonical Render IR digest (identical to [`PreparedFrame::ir_hash`]).
    pub fn ir_hash(&self) -> String {
        self.frame.ir_hash_validated()
    }

    /// Inspect projected geometry without revalidating or reskinning the frame.
    pub fn to_inspect_json(&self, width: u32, height: u32) -> Result<Value, Error> {
        self.as_prepared().to_inspect_json(width, height)
    }

    /// Unwraps and returns the underlying [`Frame`] so its allocations can be
    /// cleared via [`Frame::clear_for_reuse`] and reused for a subsequent frame.
    #[inline]
    pub fn into_frame(self) -> Frame {
        self.frame
    }
}

fn empty_scene_bounds() -> Aabb {
    Aabb {
        min: Vec3::splat(-5.0),
        max: Vec3::splat(5.0),
    }
}

fn projected_world_bounds(inst: &Instance, local: Aabb) -> Result<Aabb, Error> {
    let wb = inst.world_aabb(local);
    if !aabb_finite(wb) {
        return Err(render_err(format!(
            "instance {:?} (id={}): world_aabb overflowed to non-finite coordinates",
            inst.label, inst.id
        )));
    }
    Ok(wb)
}

fn custom_world_bounds(index: usize, inst: &Instance, local: Aabb) -> Result<Aabb, Error> {
    let b = inst.world_aabb(local);
    if !aabb_finite(b) {
        return Err(render_err(format!(
            "instance {index} (id {}, label {:?}) has non-finite bounds",
            inst.id, inst.label
        )));
    }
    Ok(b)
}

fn union_bounds<'a>(
    instances: &'a [Instance],
    include: impl Fn(&Instance) -> bool,
    mut world: impl FnMut(usize, &'a Instance) -> Result<Aabb, Error>,
) -> Result<Option<Aabb>, Error> {
    let mut bounds = None::<Aabb>;
    for (index, inst) in instances.iter().enumerate().filter(|(_, i)| include(i)) {
        let b = world(index, inst)?;
        bounds = Some(bounds.map_or(b, |a| a.union(b)));
    }
    Ok(bounds)
}

impl Frame {
    /// Creates a new [`Frame`] populated with `sim`'s current tick and elapsed
    /// game seconds (`sim.tick()`, `sim.try_elapsed()?`) and default camera,
    /// environment, and directional sunlight.
    pub fn from_sim(sim: &Sim) -> Result<Self, Error> {
        Ok(Self {
            tick: sim.tick(),
            elapsed_s: sim.try_elapsed()?,
            ..Self::default()
        })
    }

    /// Resets this [`Frame`] via [`Self::clear_for_reuse`] (retaining allocated
    /// `Vec` capacities) and populates [`Self::tick`] and [`Self::elapsed_s`]
    /// from `sim` (`sim.tick()`, `sim.try_elapsed()?`).
    pub fn reset_from_sim(&mut self, sim: &Sim) -> Result<(), Error> {
        let elapsed_s = sim.try_elapsed()?;
        self.clear_for_reuse();
        self.tick = sim.tick();
        self.elapsed_s = elapsed_s;
        Ok(())
    }

    /// Resets every field to [`Frame::default()`] while retaining allocated `Vec`
    /// capacities (`instances`, `point_lights`, `local_fog_volumes`, `area_lights`)
    /// for zero-allocation steady-state slot reuse in multi-buffered pipelines.
    pub fn clear_for_reuse(&mut self) {
        let Self {
            tick,
            elapsed_s,
            camera,
            environment,
            sun,
            point_lights,
            custom_meshes,
            prepared_meshes,
            skin_influences,
            lightmap_uvs,
            skin_palettes,
            textures,
            instances,
            post_fx,
            occluded_highlight,
            planar_reflection,
            local_fog_volumes,
            area_lights,
            surface_shaders,
            reflection_probe,
            surface_field,
        } = self;
        *tick = 0;
        *elapsed_s = 0.0;
        *camera = Camera::default();
        *environment = Environment::default();
        *sun = DirectionalLight::default();
        point_lights.clear();
        custom_meshes.clear();
        prepared_meshes.clear();
        skin_influences.clear();
        lightmap_uvs.clear();
        skin_palettes.clear();
        textures.clear();
        instances.clear();
        *post_fx = PostFxConfig::default();
        *occluded_highlight = None;
        *planar_reflection = None;
        local_fog_volumes.clear();
        area_lights.clear();
        surface_shaders.clear();
        *reflection_probe = None;
        *surface_field = None;
    }

    /// Looks up a custom mesh by key in either [`Frame::custom_meshes`] or [`Frame::prepared_meshes`].
    #[inline]
    pub fn custom_mesh(&self, name: &str) -> Option<&MeshData> {
        self.custom_meshes
            .get(name)
            .or_else(|| self.prepared_meshes.get(name).map(PreparedMesh::mesh))
    }

    /// Returns `true` if `name` is registered in either [`Frame::custom_meshes`] or [`Frame::prepared_meshes`].
    #[inline]
    pub fn has_custom_mesh(&self, name: &str) -> bool {
        self.custom_meshes.contains_key(name) || self.prepared_meshes.contains_key(name)
    }

    /// Computes a read-only CPU summary of registered vs. referenced [`SurfaceShaderData`]
    /// entries on this frame (including sorted unreferenced and missing keys).
    ///
    /// Safe to call before [`Frame::validate`] — including on over-budget or unvalidated
    /// frames — so callers reusing a persistent shader catalog can inspect remaining
    /// headroom (`MAX_SURFACE_SHADERS`, `MAX_REGISTERED_SURFACE_SHADER_BYTES`,
    /// `MAX_FRAME_SURFACE_SHADERS`) without mutating the frame or affecting
    /// [`Frame::ir_hash`].
    #[must_use]
    pub fn surface_shader_budget(&self) -> SurfaceShaderBudget {
        let mut referenced = BTreeSet::new();
        let mut missing = BTreeSet::new();
        for inst in &self.instances {
            if let Some(key) = inst.material.surface_shader {
                if self.surface_shaders.contains_key(&key) {
                    referenced.insert(key);
                } else {
                    missing.insert(key);
                }
            }
        }
        let mut registered_bytes = 0usize;
        let mut unreferenced_keys = Vec::new();
        for (&key, shader) in &self.surface_shaders {
            registered_bytes = registered_bytes.saturating_add(shader.byte_size());
            if !referenced.contains(&key) {
                unreferenced_keys.push(key);
            }
        }
        SurfaceShaderBudget {
            registered: self.surface_shaders.len(),
            max_registered: MAX_SURFACE_SHADERS,
            registered_bytes,
            max_registered_bytes: MAX_REGISTERED_SURFACE_SHADER_BYTES,
            referenced: referenced.len(),
            max_referenced: MAX_FRAME_SURFACE_SHADERS,
            unreferenced_keys,
            missing_keys: missing.into_iter().collect(),
        }
    }

    /// Computes a read-only CPU summary of registered vs. distinct referenced [`TextureData`]
    /// entries across all eight texture slot sources (`sun.light_filter`, `surface_field`, and
    /// all six `Material` texture slots), plus bounded missing-key telemetry and the top
    /// [`MAX_TEXTURE_BUDGET_LARGEST_KEYS`] largest referenced textures sorted deterministically
    /// by `(bytes DESC, key ASC)`.
    ///
    /// Safe to call before [`Frame::validate`] — including on unvalidated, missing-key,
    /// wrong-color-space, or over-budget frames — without mutating the frame or affecting
    /// [`Frame::ir_hash`].
    #[must_use]
    pub fn texture_budget(&self) -> TextureBudget {
        let mut referenced = BTreeSet::new();
        let mut missing = BTreeSet::new();
        let mut record_key = |key: u64| {
            if self.textures.contains_key(&key) {
                referenced.insert(key);
            } else {
                missing.insert(key);
            }
        };
        if let Some(filter) = self.sun.light_filter {
            record_key(filter.texture);
        }
        if let Some(field) = self.surface_field {
            record_key(field.texture);
        }
        for inst in &self.instances {
            for key in inst.material.texture_keys().into_iter().flatten() {
                record_key(key);
            }
        }

        let mut registered_bytes = 0u64;
        for tex in self.textures.values() {
            registered_bytes = registered_bytes.saturating_add(budget_byte_size(tex) as u64);
        }

        let mut referenced_bytes = 0u64;
        let mut largest_referenced = Vec::with_capacity(MAX_TEXTURE_BUDGET_LARGEST_KEYS + 1);
        for &key in &referenced {
            if let Some(tex) = self.textures.get(&key) {
                let bytes = budget_byte_size(tex) as u64;
                referenced_bytes = referenced_bytes.saturating_add(bytes);
                let entry = TextureBudgetEntry {
                    key,
                    width: tex.width(),
                    height: tex.height(),
                    color_space: tex.color_space(),
                    bytes,
                };
                let pos = largest_referenced.partition_point(|e: &TextureBudgetEntry| {
                    e.bytes > entry.bytes || (e.bytes == entry.bytes && e.key < entry.key)
                });
                if pos < MAX_TEXTURE_BUDGET_LARGEST_KEYS {
                    largest_referenced.insert(pos, entry);
                    if largest_referenced.len() > MAX_TEXTURE_BUDGET_LARGEST_KEYS {
                        largest_referenced.pop();
                    }
                }
            }
        }

        let missing_count = missing.len();
        let missing_keys = missing
            .into_iter()
            .take(MAX_TEXTURE_BUDGET_MISSING_KEYS)
            .collect();

        TextureBudget {
            registered_count: self.textures.len(),
            max_registered_count: MAX_TEXTURES,
            registered_bytes,
            max_registered_bytes: MAX_REGISTERED_TEXTURE_BYTES as u64,
            referenced_count: referenced.len(),
            max_frame_count: MAX_FRAME_TEXTURES,
            referenced_bytes,
            max_frame_bytes: MAX_FRAME_TEXTURE_BYTES as u64,
            missing_count,
            missing_keys,
            largest_referenced,
        }
    }

    /// Explicitly removes entries from [`Frame::surface_shaders`] that are not referenced by
    /// any [`Instance`](super::Instance)'s `material.surface_shader`, returning the number
    /// of removed keys.
    ///
    /// # Explicit Opt-In Contract
    ///
    /// - Neither [`Frame::validate`], [`PreparedFrame::prepare`], [`Frame::ir_hash`], nor
    ///   rendering ever prunes [`Frame::surface_shaders`] silently.
    /// - Because [`Frame::ir_hash`] hashes the full registered [`Frame::surface_shaders`]
    ///   map, removing one or more unreferenced keys intentionally changes [`Frame::ir_hash`]
    ///   so the trimmed frame's digest and serialized payload depend only on active hooks.
    /// - Callers that reuse a single [`Frame`] across ticks, clips, or room transitions
    ///   must restore any pruned keys from their persistent catalog before subsequent
    ///   extractions that reference them (`SurfaceShaderData::clone` is an `Arc` refcount
    ///   bump with zero WGSL string copy), or keep up to [`MAX_SURFACE_SHADERS`] hooks
    ///   registered in place without pruning.
    pub fn retain_referenced_surface_shaders(&mut self) -> usize {
        if self.surface_shaders.is_empty() {
            return 0;
        }
        let mut referenced = BTreeSet::new();
        for inst in &self.instances {
            if let Some(key) = inst.material.surface_shader
                && self.surface_shaders.contains_key(&key)
            {
                referenced.insert(key);
            }
        }
        let before = self.surface_shaders.len();
        if referenced.len() == before {
            return 0;
        }
        if referenced.is_empty() {
            self.surface_shaders.clear();
            return before;
        }
        self.surface_shaders
            .retain(|key, _| referenced.contains(key));
        before - self.surface_shaders.len()
    }

    /// Computes a read-only CPU summary of registered vs. referenced custom meshes
    /// ([`Frame::custom_meshes`], [`Frame::prepared_meshes`]) and parallel mesh-keyed vertex
    /// streams ([`Frame::skin_influences`], [`Frame::lightmap_uvs`]).
    ///
    /// Safe to call before [`Frame::validate`] — including on over-cap, duplicate-key,
    /// missing-key, or orphan-stream frames — without mutating the frame or affecting
    /// [`Frame::ir_hash`]. Every `Instance` in [`Frame::instances`] (including offscreen shadow
    /// casters and secondary views) contributes its `Primitive::Custom(name)` reference.
    #[must_use]
    pub fn custom_mesh_budget(&self) -> CustomMeshBudget {
        let mut referenced_registered: BTreeSet<&str> = BTreeSet::new();
        let mut missing: BTreeSet<&str> = BTreeSet::new();
        for inst in &self.instances {
            if let Primitive::Custom(name) = &inst.mesh {
                if self.has_custom_mesh(name) {
                    referenced_registered.insert(name.as_str());
                } else {
                    missing.insert(name.as_str());
                }
            }
        }

        let mut unused_raw = 0usize;
        let mut duplicate_count = 0usize;
        let mut duplicate_names = Vec::new();
        for name in self.custom_meshes.keys() {
            if !referenced_registered.contains(name.as_str()) {
                unused_raw += 1;
            }
            if self.prepared_meshes.contains_key(name) {
                duplicate_count += 1;
                if duplicate_names.len() < MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES {
                    duplicate_names.push(name.clone());
                }
            }
        }
        let unused_prepared = self
            .prepared_meshes
            .keys()
            .filter(|name| !referenced_registered.contains(name.as_str()))
            .count();

        let mut unused_skin_influence_count = 0usize;
        let mut orphan_skin_influence_count = 0usize;
        for name in self.skin_influences.keys() {
            let k = name.as_str();
            if !referenced_registered.contains(k) && !missing.contains(k) {
                unused_skin_influence_count += 1;
            }
            if !self.has_custom_mesh(k) {
                orphan_skin_influence_count += 1;
            }
        }

        let mut unused_lightmap_uv_count = 0usize;
        let mut orphan_lightmap_uv_count = 0usize;
        for name in self.lightmap_uvs.keys() {
            let k = name.as_str();
            if !referenced_registered.contains(k) && !missing.contains(k) {
                unused_lightmap_uv_count += 1;
            }
            if !self.has_custom_mesh(k) {
                orphan_lightmap_uv_count += 1;
            }
        }

        let missing_count = missing.len();
        let missing_names = missing
            .into_iter()
            .take(MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES)
            .map(str::to_owned)
            .collect();

        let registered_raw = self.custom_meshes.len();
        let registered_prepared = self.prepared_meshes.len();
        CustomMeshBudget {
            registered_raw,
            registered_prepared,
            registered_total: registered_raw.saturating_add(registered_prepared),
            max_registered: MAX_CUSTOM_MESHES,
            referenced: referenced_registered.len(),
            unused_raw,
            unused_prepared,
            unused_total: unused_raw.saturating_add(unused_prepared),
            missing_count,
            missing_names,
            duplicate_count,
            duplicate_names,
            skin_influence_count: self.skin_influences.len(),
            unused_skin_influence_count,
            orphan_skin_influence_count,
            lightmap_uv_count: self.lightmap_uvs.len(),
            unused_lightmap_uv_count,
            orphan_lightmap_uv_count,
        }
    }

    /// Explicitly removes entries from [`Frame::custom_meshes`], [`Frame::prepared_meshes`],
    /// [`Frame::skin_influences`], and [`Frame::lightmap_uvs`] whose mesh name is not referenced
    /// by any [`Instance`] (`Primitive::Custom(name)`) in [`Frame::instances`], returning exact
    /// per-map removal counts.
    ///
    /// # Explicit Opt-In Contract
    ///
    /// - Neither [`Frame::validate`], [`PreparedFrame::prepare`], [`Frame::ir_hash`], nor
    ///   rendering ever trims custom meshes or parallel vertex streams silently.
    /// - Retains every `Primitive::Custom(name)` across all [`Frame::instances`] (including
    ///   offscreen shadow casters and instances visible only in secondary/reflection views) and
    ///   preserves kept [`PreparedMesh`] `Arc` storage in-place without cloning or rehashing.
    /// - Missing referenced names and ambiguous duplicate referenced names (registered in both
    ///   `custom_meshes` and `prepared_meshes`) are never masked silently; [`Frame::validate`]
    ///   continues to reject them explicitly.
    /// - Because [`Frame::ir_hash`] hashes registered custom meshes and streams, trimming one or
    ///   more entries intentionally changes [`Frame::ir_hash`] so the trimmed frame matches manual
    ///   pruning bit-for-bit. A second call on an already-trimmed frame is a no-op
    ///   (`CustomMeshTrim::default()`).
    /// - Callers reusing a persistent geometry catalog across ticks or room transitions should
    ///   re-insert required [`PreparedMesh`] handles (`PreparedMesh::clone` is an `Arc` refcount
    ///   bump) from their catalog on subsequent extractions.
    pub fn retain_referenced_custom_meshes(&mut self) -> CustomMeshTrim {
        let Self {
            custom_meshes,
            prepared_meshes,
            skin_influences,
            lightmap_uvs,
            instances,
            ..
        } = self;
        if custom_meshes.is_empty()
            && prepared_meshes.is_empty()
            && skin_influences.is_empty()
            && lightmap_uvs.is_empty()
        {
            return CustomMeshTrim::default();
        }
        let mut referenced: BTreeSet<&str> = BTreeSet::new();
        for inst in instances.iter() {
            if let Primitive::Custom(name) = &inst.mesh {
                referenced.insert(name.as_str());
            }
        }
        CustomMeshTrim {
            custom_meshes: retain_by_mesh_names(custom_meshes, &referenced),
            prepared_meshes: retain_by_mesh_names(prepared_meshes, &referenced),
            skin_influences: retain_by_mesh_names(skin_influences, &referenced),
            lightmap_uvs: retain_by_mesh_names(lightmap_uvs, &referenced),
        }
    }

    fn summarize_surface_shader_budget(&self) -> SurfaceShaderBudgetSummary {
        let mut referenced = BTreeSet::new();
        let mut missing = BTreeSet::new();
        for inst in &self.instances {
            if let Some(key) = inst.material.surface_shader {
                if self.surface_shaders.contains_key(&key) {
                    referenced.insert(key);
                } else {
                    missing.insert(key);
                }
            }
        }
        let mut registered_bytes = 0usize;
        let mut unreferenced_count = 0usize;
        let mut unreferenced_sample = Vec::with_capacity(MAX_BUDGET_KEY_SAMPLE);
        for (&key, shader) in &self.surface_shaders {
            registered_bytes = registered_bytes.saturating_add(shader.byte_size());
            if !referenced.contains(&key) {
                unreferenced_count += 1;
                if unreferenced_sample.len() < MAX_BUDGET_KEY_SAMPLE {
                    unreferenced_sample.push(key);
                }
            }
        }
        let missing_count = missing.len();
        let missing_sample = missing.into_iter().take(MAX_BUDGET_KEY_SAMPLE).collect();
        SurfaceShaderBudgetSummary {
            registered: self.surface_shaders.len(),
            registered_bytes,
            referenced: referenced.len(),
            unreferenced_count,
            unreferenced_sample,
            missing_count,
            missing_sample,
        }
    }

    /// Validates every camera, light, environment, custom mesh, skin registry, and instance field.
    pub fn validate(&self) -> Result<(), Error> {
        self.validate_and_collect_with_workers(false, 1).map(drop)
    }

    // Validation alone need not walk unskinned vertices a second time.
    fn validate_and_collect_with_workers(
        &self,
        collect_static: bool,
        max_workers: usize,
    ) -> Result<(CustomBounds<'_>, CustomMeshHashes<'_>, PreparedSkinStats), Error> {
        if !self.elapsed_s.is_finite() || self.elapsed_s < 0.0 {
            return Err(render_err(format!(
                "frame.elapsed_s = {} must be finite and >= 0.0",
                self.elapsed_s
            )));
        }
        self.camera.validate()?;
        self.environment.validate()?;
        self.sun.validate()?;
        self.post_fx.validate()?;
        if let Some(highlight) = &self.occluded_highlight {
            highlight.validate()?;
        }
        if self.environment.transparent_background && self.post_fx.hdr_pipeline {
            return Err(render_err(
                "environment.transparent_background cannot be combined with post_fx.hdr_pipeline",
            ));
        }
        if let Some(refl) = self.planar_reflection {
            refl.validate()?;
        }
        if let Some(probe) = &self.reflection_probe {
            probe.validate()?;
        }
        if let Some(field) = self.surface_field {
            field.validate()?;
        }
        if self.local_fog_volumes.len() > MAX_LOCAL_FOG_VOLUMES {
            return Err(render_err(format!(
                "frame has {} local fog volumes (maximum is {MAX_LOCAL_FOG_VOLUMES})",
                self.local_fog_volumes.len()
            )));
        }
        for (i, vol) in self.local_fog_volumes.iter().enumerate() {
            vol.validate(i)?;
        }
        if self.area_lights.len() > MAX_AREA_LIGHTS {
            return Err(render_err(format!(
                "frame has {} area lights (maximum is {MAX_AREA_LIGHTS})",
                self.area_lights.len()
            )));
        }
        for (i, al) in self.area_lights.iter().enumerate() {
            al.validate(i)?;
        }
        if self.point_lights.len() > MAX_POINT_LIGHTS {
            return Err(render_err(format!(
                "frame has {} point lights (maximum is {MAX_POINT_LIGHTS})",
                self.point_lights.len()
            )));
        }
        let mut shadowed_points = 0usize;
        for (i, pl) in self.point_lights.iter().enumerate() {
            pl.validate(i)?;
            if pl.casts_shadow {
                shadowed_points += 1;
            }
        }
        if shadowed_points > MAX_SHADOWED_POINT_LIGHTS {
            return Err(render_err(format!(
                "frame has {shadowed_points} shadowed point lights (maximum is {MAX_SHADOWED_POINT_LIGHTS})"
            )));
        }
        let total_custom_meshes = self
            .custom_meshes
            .len()
            .saturating_add(self.prepared_meshes.len());
        if total_custom_meshes > MAX_CUSTOM_MESHES {
            let budget = self.custom_mesh_budget();
            return Err(render_err(format_registered_custom_mesh_count_error(
                &budget,
            )));
        }
        let mut custom_mesh_hashes = CustomMeshHashes::new();
        for (name, mesh) in &self.custom_meshes {
            if name.trim().is_empty() {
                return Err(render_err("custom_meshes key must not be empty"));
            }
            mesh.validate(&format!("custom_meshes[{name:?}]"))?;
            if collect_static {
                custom_mesh_hashes.insert(name.as_str(), std::sync::OnceLock::new());
            }
        }
        for name in self.prepared_meshes.keys() {
            if name.trim().is_empty() {
                return Err(render_err("prepared_meshes key must not be empty"));
            }
            if self.custom_meshes.contains_key(name) {
                return Err(render_err(format!(
                    "duplicate custom mesh key {name:?} in both Frame::custom_meshes and Frame::prepared_meshes"
                )));
            }
        }
        if self.skin_palettes.len() > MAX_SKIN_PALETTES {
            return Err(render_err(format!(
                "frame has {} skin palettes (maximum is {MAX_SKIN_PALETTES})",
                self.skin_palettes.len()
            )));
        }
        let mut total_skin_mats = 0usize;
        for pal in self.skin_palettes.values() {
            // `SkinPaletteData` validates finiteness, affine bottom rows, and positive
            // determinants once at construction; only frame-wide matrix budget checks remain.
            total_skin_mats = total_skin_mats
                .checked_add(pal.bone_count())
                .ok_or_else(|| render_err("skin_palettes matrix count overflow"))?;
            if total_skin_mats > MAX_FRAME_SKIN_MATRICES {
                return Err(render_err(format!(
                    "frame skin_palettes contain {total_skin_mats} matrices (maximum is {MAX_FRAME_SKIN_MATRICES})"
                )));
            }
        }
        if self.skin_influences.len() > MAX_CUSTOM_MESHES {
            let budget = self.custom_mesh_budget();
            let orphan_sample = collect_orphan_stream_sample(&self.skin_influences, self);
            return Err(render_err(format_registered_stream_count_error(
                "skin influence streams",
                budget.skin_influence_count,
                budget.unused_skin_influence_count,
                budget.orphan_skin_influence_count,
                &orphan_sample,
            )));
        }
        let mut remaining_skin_bytes = MAX_FRAME_SKIN_INFLUENCE_BYTES;
        for (name, inf) in &self.skin_influences {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!(
                    "skin_influences[{name:?}] has no matching custom_meshes or prepared_meshes entry"
                ))
            })?;
            // `SkinInfluenceData` validates count, joint bounds (< MAX_SKIN_BONES), and
            // normalized weights once at construction.
            if inf.len() != mesh.vertices.len() {
                return Err(render_err(format!(
                    "skin_influences[{name:?}] length {} does not match custom mesh {name:?} vertex count {}",
                    inf.len(),
                    mesh.vertices.len()
                )));
            }
            remaining_skin_bytes = remaining_skin_bytes
                .checked_sub(inf.byte_size())
                .ok_or_else(|| {
                    render_err(format!(
                        "registered skin_influences exceed {MAX_FRAME_SKIN_INFLUENCE_BYTES} bytes"
                    ))
                })?;
        }
        if self.lightmap_uvs.len() > MAX_CUSTOM_MESHES {
            let budget = self.custom_mesh_budget();
            let orphan_sample = collect_orphan_stream_sample(&self.lightmap_uvs, self);
            return Err(render_err(format_registered_stream_count_error(
                "lightmap UV streams",
                budget.lightmap_uv_count,
                budget.unused_lightmap_uv_count,
                budget.orphan_lightmap_uv_count,
                &orphan_sample,
            )));
        }
        let mut remaining_lightmap_bytes = MAX_FRAME_LIGHTMAP_UV_BYTES;
        for (name, lm) in &self.lightmap_uvs {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!(
                    "lightmap_uvs[{name:?}] has no matching custom_meshes or prepared_meshes entry"
                ))
            })?;
            if lm.len() != mesh.vertices.len() {
                return Err(render_err(format!(
                    "lightmap_uvs[{name:?}] length {} does not match custom mesh {name:?} vertex count {}",
                    lm.len(),
                    mesh.vertices.len()
                )));
            }
            remaining_lightmap_bytes = remaining_lightmap_bytes
                .checked_sub(lm.byte_size())
                .ok_or_else(|| {
                    render_err(format!(
                        "registered lightmap_uvs exceed {MAX_FRAME_LIGHTMAP_UV_BYTES} bytes"
                    ))
                })?;
        }
        if self.instances.len() > MAX_INSTANCES {
            return Err(render_err(format!(
                "frame has {} instances (maximum is {MAX_INSTANCES})",
                self.instances.len()
            )));
        }
        if self.surface_shaders.len() > MAX_SURFACE_SHADERS {
            let summary = self.summarize_surface_shader_budget();
            return Err(render_err(format_registered_surface_shader_count_error(
                &summary,
            )));
        }
        let mut remaining_shader_bytes = MAX_REGISTERED_SURFACE_SHADER_BYTES;
        for shader in self.surface_shaders.values() {
            let Some(next) = remaining_shader_bytes.checked_sub(shader.byte_size()) else {
                let summary = self.summarize_surface_shader_budget();
                return Err(render_err(format_registered_surface_shader_bytes_error(
                    &summary,
                )));
            };
            remaining_shader_bytes = next;
        }
        if self.textures.len() > MAX_TEXTURES {
            let budget = self.texture_budget();
            return Err(render_err(format_registered_texture_count_error(&budget)));
        }
        let mut remaining = MAX_REGISTERED_TEXTURE_BYTES;
        let mut registered_overflow = false;
        for tex in self.textures.values() {
            TextureData::check_size(tex.width(), tex.height(), tex.byte_size())?;
            match remaining.checked_sub(budget_byte_size(tex)) {
                Some(next) => remaining = next,
                None => registered_overflow = true,
            }
        }
        if registered_overflow {
            let budget = self.texture_budget();
            return Err(render_err(format_registered_texture_bytes_error(&budget)));
        }
        let mut sampled_meshes = BTreeSet::new();
        let mut bounds = CustomBounds::new();
        let mut skin_stats = PreparedSkinStats::default();
        let mut used = BTreeSet::new();
        let mut used_surface_shaders = BTreeSet::new();
        let mut bytes = 0usize;
        if let Some(filter) = self.sun.light_filter {
            let tex = self.textures.get(&filter.texture).ok_or_else(|| {
                render_err(format!(
                    "sun.light_filter references missing texture key {}",
                    filter.texture
                ))
            })?;
            if used.insert(filter.texture) {
                bytes = bytes.saturating_add(budget_byte_size(tex));
                if used.len() > MAX_FRAME_TEXTURES || bytes > MAX_FRAME_TEXTURE_BYTES {
                    let budget = self.texture_budget();
                    return Err(render_err(format_frame_texture_budget_error(&budget)));
                }
            }
        }
        if let Some(field) = self.surface_field {
            let tex = self.textures.get(&field.texture).ok_or_else(|| {
                render_err(format!(
                    "surface_field references missing texture key {}",
                    field.texture
                ))
            })?;
            if tex.color_space() != TextureColorSpace::Linear {
                return Err(render_err(format!(
                    "surface_field texture key {} must use TextureColorSpace::Linear (found {:?}); simulation field channels are linear data",
                    field.texture,
                    tex.color_space()
                )));
            }
            if used.insert(field.texture) {
                bytes = bytes.saturating_add(budget_byte_size(tex));
                if used.len() > MAX_FRAME_TEXTURES || bytes > MAX_FRAME_TEXTURE_BYTES {
                    let budget = self.texture_budget();
                    return Err(render_err(format_frame_texture_budget_error(&budget)));
                }
            }
        }
        let effective_workers = effective_prepare_workers(max_workers);
        let defer_skin = effective_workers > 1;
        let mut seen_skin_pairs: BTreeSet<(&str, u64)> = BTreeSet::new();
        let mut skin_jobs: Vec<SkinJob<'_>> = Vec::new();
        let mut total_skin_vertices = 0u64;

        let early_err = (|| -> Result<(), Error> {
            for (i, inst) in self.instances.iter().enumerate() {
                inst.validate_with_lookup(i, |name| self.has_custom_mesh(name))?;
                if let Some(pkey) = inst.skin_palette {
                    let Primitive::Custom(name) = &inst.mesh else {
                        return Err(render_err(format!(
                            "instances[{i}] ({}) sets skin_palette={pkey} on non-custom primitive",
                            inst.label
                        )));
                    };
                    let pal = self.skin_palettes.get(&pkey).ok_or_else(|| {
                        render_err(format!(
                            "instances[{i}] ({}) references missing skin_palette key {pkey}",
                            inst.label
                        ))
                    })?;
                    let inf = self.skin_influences.get(name).ok_or_else(|| {
                        render_err(format!(
                            "instances[{i}] ({}) uses skin_palette={pkey} on custom mesh {name:?} without matching skin_influences",
                            inst.label
                        ))
                    })?;
                    skin_stats.skinned_instances += 1;
                    if defer_skin {
                        if seen_skin_pairs.insert((name.as_str(), pkey)) {
                            let (mesh, normal_range) = self.resolve_custom_mesh_for_skin(name);
                            total_skin_vertices =
                                total_skin_vertices.saturating_add(mesh.vertices.len() as u64);
                            skin_jobs.push(SkinJob {
                                instance_index: i,
                                label: inst.label.as_str(),
                                name: name.as_str(),
                                pkey,
                                mesh,
                                normal_range,
                                pal,
                                inf,
                            });
                        }
                    } else if let std::collections::btree_map::Entry::Vacant(entry) =
                        bounds.entry((name.as_str(), Some(pkey)))
                    {
                        let (mesh, normal_range) = self.resolve_custom_mesh_for_skin(name);
                        // Every custom_meshes entry passed `mesh.validate(...)` above and every
                        // prepared_meshes entry passed `MeshData::validate` at construction.
                        let job = SkinJob {
                            instance_index: i,
                            label: inst.label.as_str(),
                            name: name.as_str(),
                            pkey,
                            mesh,
                            normal_range,
                            pal,
                            inf,
                        };
                        let (local, telemetry) = run_single_skin_job(&job)?;
                        skin_stats.distinct_posed_pairs += 1;
                        skin_stats.posed_vertices_walked += telemetry.vertices_walked;
                        skin_stats.influence_blends_computed += telemetry.influence_blends;
                        skin_stats.normal_cofactor_fallbacks += telemetry.cofactor_fallbacks;
                        entry.insert(local);
                    }
                } else if collect_static
                    && let Primitive::Custom(name) = &inst.mesh
                    && let std::collections::btree_map::Entry::Vacant(entry) =
                        bounds.entry((name.as_str(), None))
                {
                    let local = if let Some(pm) = self.prepared_meshes.get(name) {
                        pm.local_aabb()
                    } else {
                        self.custom_meshes[name].local_aabb()?
                    };
                    entry.insert(local);
                }
                if let Some(shader_key) = inst.material.surface_shader {
                    if !self.surface_shaders.contains_key(&shader_key) {
                        return Err(render_err(format!(
                            "instances[{i}].material.surface_shader references missing surface_shaders key {shader_key}"
                        )));
                    }
                    if used_surface_shaders.insert(shader_key)
                        && used_surface_shaders.len() > MAX_FRAME_SURFACE_SHADERS
                    {
                        let summary = self.summarize_surface_shader_budget();
                        return Err(render_err(format_referenced_surface_shader_count_error(
                            &summary,
                        )));
                    }
                }
                // Check UV0-sampled custom meshes (base UV textures, surface-shader, or lightmap fallback without UV1), once per mesh.
                if let Primitive::Custom(name) = &inst.mesh
                    && (inst.material.has_uv_texture()
                        || inst.material.surface_shader.is_some()
                        || (inst.material.lightmap_texture.is_some()
                            && !self.lightmap_uvs.contains_key(name.as_str())))
                    && sampled_meshes.insert(name)
                {
                    let uv_out_of_bounds = if let Some(pm) = self.prepared_meshes.get(name) {
                        !pm.uv_in_bounds()
                    } else {
                        self.custom_meshes[name]
                            .vertices
                            .iter()
                            .any(|v| v.uv.iter().any(|c| c.abs() > MAX_UV_MAGNITUDE))
                    };
                    if uv_out_of_bounds {
                        return Err(render_err(format!(
                            "instances[{i}] samples custom mesh {name:?} with UV magnitude above {MAX_UV_MAGNITUDE}"
                        )));
                    }
                }
                if !inst.material.has_any_texture() {
                    continue;
                }
                let [k_base, k_normal, k_mr, k_emissive, k_micro, k_lightmap] =
                    inst.material.texture_keys();
                let slots = [
                    ("base_color_texture", k_base, TextureColorSpace::Srgb),
                    ("normal_texture", k_normal, TextureColorSpace::Linear),
                    (
                        "metallic_roughness_texture",
                        k_mr,
                        TextureColorSpace::Linear,
                    ),
                    ("emissive_texture", k_emissive, TextureColorSpace::Srgb),
                    ("micro_detail_texture", k_micro, TextureColorSpace::Linear),
                    ("lightmap_texture", k_lightmap, TextureColorSpace::Linear),
                ];
                for (slot_name, opt_key, expected_space) in slots {
                    let Some(key) = opt_key else {
                        continue;
                    };
                    let tex = self.textures.get(&key).ok_or_else(|| {
                        render_err(format!(
                            "instances[{i}].material.{slot_name} references missing texture key {key}"
                        ))
                    })?;
                    if tex.color_space() != expected_space {
                        return Err(render_err(format!(
                            "instances[{i}].material.{slot_name} expects {expected_space:?} texture, but textures[{key}] is {:?}",
                            tex.color_space()
                        )));
                    }
                    if used.insert(key) {
                        bytes = bytes.saturating_add(budget_byte_size(tex));
                        if used.len() > MAX_FRAME_TEXTURES || bytes > MAX_FRAME_TEXTURE_BYTES {
                            let budget = self.texture_budget();
                            return Err(render_err(format_frame_texture_budget_error(&budget)));
                        }
                    }
                }
            }
            Ok(())
        })()
        .err();

        if !skin_jobs.is_empty() {
            evaluate_skin_jobs(
                &skin_jobs,
                total_skin_vertices,
                effective_workers,
                &mut bounds,
                &mut skin_stats,
            )?;
        }
        if let Some(err) = early_err {
            return Err(err);
        }
        Ok((bounds, custom_mesh_hashes, skin_stats))
    }

    #[inline]
    fn resolve_custom_mesh_for_skin<'a>(
        &'a self,
        name: &str,
    ) -> (&'a MeshData, Option<(f32, f32)>) {
        if let Some(pm) = self.prepared_meshes.get(name) {
            (pm.mesh(), Some(pm.normal_len_sq_range()))
        } else {
            (
                self.custom_meshes
                    .get(name)
                    .expect("validated custom mesh exists"),
                None,
            )
        }
    }

    fn custom_local_aabb(
        &self,
        name: &str,
        skin_palette: Option<u64>,
        label: &str,
    ) -> Result<Aabb, Error> {
        if let Some(pkey) = skin_palette {
            let (mesh, bind_vertices_validated, normal_range) =
                if let Some(mesh) = self.custom_meshes.get(name) {
                    // Direct `instance_world_aabb` / `scene_aabb` queries may inspect an unvalidated
                    // `Frame::custom_meshes` entry, so keep full per-vertex bind validation on it.
                    (mesh, false, None)
                } else if let Some(pm) = self.prepared_meshes.get(name) {
                    (pm.mesh(), true, Some(pm.normal_len_sq_range()))
                } else {
                    return Err(render_err(format!(
                        "instance {label:?}: unknown custom mesh {name:?}"
                    )));
                };
            let pal = self.skin_palettes.get(&pkey).ok_or_else(|| {
                render_err(format!(
                    "instance {label:?}: missing skin_palette key {pkey}"
                ))
            })?;
            let inf = self.skin_influences.get(name).ok_or_else(|| {
                render_err(format!(
                    "instance {label:?}: custom mesh {name:?} has no matching skin_influences"
                ))
            })?;
            inf.posed_bounds(mesh, pal, bind_vertices_validated, normal_range)
                .map(|(aabb, _)| aabb)
        } else if let Some(pm) = self.prepared_meshes.get(name) {
            Ok(pm.local_aabb())
        } else {
            let mesh = self.custom_meshes.get(name).ok_or_else(|| {
                render_err(format!("instance {label:?}: unknown custom mesh {name:?}"))
            })?;
            mesh.local_aabb()
        }
    }

    /// Computes the world-space AABB for `inst`, looking up custom meshes and applying
    /// bound skinning palettes if present.
    pub fn instance_world_aabb(&self, inst: &Instance) -> Result<Aabb, Error> {
        match &inst.mesh {
            Primitive::Custom(name) => {
                let local = self.custom_local_aabb(name, inst.skin_palette, &inst.label)?;
                projected_world_bounds(inst, local)
            }
            Primitive::Billboard { half_extents: h } => {
                if let Some(pkey) = inst.skin_palette {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): skin_palette={pkey} is only supported on custom meshes",
                        inst.label, inst.id
                    )));
                }
                let r_xz = h.x * inst.scale.x.abs();
                let hy = h.y * inst.scale.y.abs();
                let half = Vec3::new(r_xz, hy, r_xz);
                let wb = Aabb {
                    min: inst.position - half,
                    max: inst.position + half,
                };
                if !r_xz.is_finite() || !hy.is_finite() || !aabb_finite(wb) {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): world_aabb overflowed to non-finite coordinates",
                        inst.label, inst.id
                    )));
                }
                Ok(wb)
            }
            other => {
                if let Some(pkey) = inst.skin_palette {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): skin_palette={pkey} is only supported on custom meshes",
                        inst.label, inst.id
                    )));
                }
                let local = primitive_local_aabb(other)
                    .expect("non-custom primitive always has local AABB");
                projected_world_bounds(inst, local)
            }
        }
    }

    /// Computes the union world-space AABB across all instances (or a default unit box if empty).
    pub fn scene_aabb(&self) -> Result<Aabb, Error> {
        // Retain the standalone geometry query: no unrelated camera,
        // material or environment validation is required to get bounds.
        let mut cache = CustomBounds::new();
        let bounds = union_bounds(
            &self.instances,
            |_| true,
            |index, inst| {
                let Primitive::Custom(key) = &inst.mesh else {
                    return self.instance_world_aabb(inst);
                };
                let local = match cache.entry((key.as_str(), inst.skin_palette)) {
                    std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        *e.insert(self.custom_local_aabb(key, inst.skin_palette, &inst.label)?)
                    }
                };
                custom_world_bounds(index, inst, local)
            },
        )?;
        Ok(bounds.unwrap_or_else(empty_scene_bounds))
    }

    /// Projects every instance in this frame into screen-space pixel coordinates
    /// for viewport `(width, height)`.
    pub fn project_instances(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<ProjectedInstance>, Error> {
        PreparedFrame::prepare(self)?.project_instances(width, height)
    }
}

impl PreparedFrame<'_> {
    /// Project each instance using the validated camera and stored pose bounds.
    pub fn project_instances(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<ProjectedInstance>, Error> {
        if width == 0 || height == 0 {
            return Err(render_err(format!(
                "viewport dimensions must be > 0, got {width}x{height}"
            )));
        }
        let vp = self.frame.camera.view_projection(width, height);
        if !mat4_finite(vp) {
            return Err(render_err(
                "camera view-projection matrix overflowed to non-finite values",
            ));
        }
        let wf = width as f32;
        let hf = height as f32;
        let area = wf * hf;
        let w_eps = self.frame.camera.near * 0.5;

        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];

        let mut out = Vec::with_capacity(self.frame.instances.len());
        for (index, inst) in self.frame.instances.iter().enumerate() {
            let world_aabb = match &inst.mesh {
                Primitive::Custom(name) => {
                    projected_world_bounds(inst, self.local(index, name, inst.skin_palette)?)?
                }
                _ => self.frame.instance_world_aabb(inst)?,
            };
            let corners = world_aabb.corners();
            let mut clip_corners = [Vec4::ZERO; 8];
            let mut all_in_frustum = true;

            for (dst, c) in clip_corners.iter_mut().zip(corners) {
                let clip = vp * Vec4::new(c.x, c.y, c.z, 1.0);
                if !vec4_finite(clip) {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): projected clip coordinate is non-finite",
                        inst.label, inst.id
                    )));
                }
                *dst = clip;
                // Positive NaN-safe frustum membership test.
                if !(clip.w >= self.frame.camera.near
                    && clip.z >= 0.0
                    && clip.z <= clip.w
                    && clip.x.abs() <= clip.w
                    && clip.y.abs() <= clip.w)
                {
                    all_in_frustum = false;
                }
            }

            let mut any_in_front = false;
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut depth_min = f32::INFINITY;
            let mut depth_max = f32::NEG_INFINITY;

            let mut accumulate = |clip: Vec4| {
                if clip.w >= w_eps {
                    let ndc_x = clip.x / clip.w;
                    let ndc_y = clip.y / clip.w;
                    let ndc_z = clip.z / clip.w;
                    if ndc_x.is_finite() && ndc_y.is_finite() && ndc_z.is_finite() {
                        any_in_front = true;
                        let px = (ndc_x * 0.5 + 0.5) * wf;
                        let py = (0.5 - ndc_y * 0.5) * hf;
                        min_x = dmath::min(min_x, px);
                        max_x = dmath::max(max_x, px);
                        min_y = dmath::min(min_y, py);
                        max_y = dmath::max(max_y, py);
                        depth_min = dmath::min(depth_min, ndc_z);
                        depth_max = dmath::max(depth_max, ndc_z);
                    }
                }
            };

            for &c in &clip_corners {
                if c.z >= 0.0 && c.w >= w_eps {
                    accumulate(c);
                }
            }
            // Clip edges crossing the near plane (`clip.z == 0.0`) so large surfaces
            // extending behind the camera still cover the foreground viewport accurately.
            // Analytically, `clip.z == 0.0` implies `view_z == -near` => `clip.w == near`,
            // eliminating catastrophic cancellation on huge world extents.
            for (i, j) in EDGES {
                let a = clip_corners[i];
                let b = clip_corners[j];
                let a_in = a.z >= 0.0 && a.w >= w_eps;
                let b_in = b.z >= 0.0 && b.w >= w_eps;
                if a_in != b_in {
                    let denom = a.z - b.z;
                    if denom.abs() > 0.0 && denom.is_finite() {
                        let t = dmath::clamp(a.z / denom, 0.0, 1.0);
                        let p = Vec4::new(
                            a.x + (b.x - a.x) * t,
                            a.y + (b.y - a.y) * t,
                            0.0,
                            self.frame.camera.near,
                        );
                        accumulate(p);
                    }
                }
            }

            let (on_screen, screen_bbox, coverage_pct) =
                if any_in_front && depth_max >= 0.0 && depth_min <= 1.0 {
                    let cx0 = dmath::clamp(min_x, 0.0, wf);
                    let cy0 = dmath::clamp(min_y, 0.0, hf);
                    let cx1 = dmath::clamp(max_x, 0.0, wf);
                    let cy1 = dmath::clamp(max_y, 0.0, hf);
                    let bw = dmath::max(0.0, cx1 - cx0);
                    let bh = dmath::max(0.0, cy1 - cy0);
                    let visible = bw > 0.0 && bh > 0.0;
                    let cov = if visible {
                        (bw * bh / area) * 100.0
                    } else {
                        0.0
                    };
                    (visible, visible.then_some([cx0, cy0, cx1, cy1]), cov)
                } else {
                    (false, None, 0.0)
                };

            out.push(ProjectedInstance {
                id: inst.id,
                label: inst.label.clone(),
                world_aabb,
                on_screen,
                clipped: on_screen && !all_in_frustum,
                depth_min: if depth_min.is_finite() {
                    depth_min
                } else {
                    -1.0
                },
                depth_max: if depth_max.is_finite() {
                    depth_max
                } else {
                    -1.0
                },
                screen_bbox,
                coverage_pct,
            });
        }
        Ok(out)
    }
}

const MAX_BUDGET_KEY_SAMPLE: usize = 8;

struct SurfaceShaderBudgetSummary {
    registered: usize,
    registered_bytes: usize,
    referenced: usize,
    unreferenced_count: usize,
    unreferenced_sample: Vec<u64>,
    missing_count: usize,
    missing_sample: Vec<u64>,
}

fn format_key_sample(sample: &[u64], total: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("[");
    for (idx, key) in sample.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{key}");
    }
    if total > sample.len() {
        let _ = write!(out, ", ... (+{} more)", total - sample.len());
    }
    out.push(']');
    out
}

fn append_surface_shader_key_samples(msg: &mut String, summary: &SurfaceShaderBudgetSummary) {
    use std::fmt::Write as _;
    if summary.unreferenced_count > 0 {
        let _ = write!(
            msg,
            ", unreferenced keys: {}",
            format_key_sample(&summary.unreferenced_sample, summary.unreferenced_count)
        );
    }
    if summary.missing_count > 0 {
        let _ = write!(
            msg,
            ", missing keys: {}",
            format_key_sample(&summary.missing_sample, summary.missing_count)
        );
    }
}

fn format_registered_surface_shader_count_error(summary: &SurfaceShaderBudgetSummary) -> String {
    let mut msg = format!(
        "frame has {} registered surface shaders (maximum is {MAX_SURFACE_SHADERS}; referenced {}/{MAX_FRAME_SURFACE_SHADERS}, unreferenced {}",
        summary.registered, summary.referenced, summary.unreferenced_count
    );
    append_surface_shader_key_samples(&mut msg, summary);
    msg.push(')');
    if summary.unreferenced_count > 0 {
        msg.push_str(
            "; call Frame::retain_referenced_surface_shaders() (opt-in; changes ir_hash and trims unused entries) or remove unused keys before validation",
        );
    }
    msg
}

fn format_registered_surface_shader_bytes_error(summary: &SurfaceShaderBudgetSummary) -> String {
    let mut msg = format!(
        "frame registered surface shaders total {} bytes (maximum is {MAX_REGISTERED_SURFACE_SHADER_BYTES}; {}/{MAX_SURFACE_SHADERS} registered, referenced {}/{MAX_FRAME_SURFACE_SHADERS}, unreferenced {}",
        summary.registered_bytes,
        summary.registered,
        summary.referenced,
        summary.unreferenced_count
    );
    append_surface_shader_key_samples(&mut msg, summary);
    msg.push(')');
    if summary.unreferenced_count > 0 {
        msg.push_str(
            "; call Frame::retain_referenced_surface_shaders() (opt-in; changes ir_hash and trims unused entries) or remove unused keys before validation",
        );
    }
    msg
}

fn format_referenced_surface_shader_count_error(summary: &SurfaceShaderBudgetSummary) -> String {
    let mut msg = format!(
        "frame references {} distinct surface shaders (maximum is {MAX_FRAME_SURFACE_SHADERS}; {}/{MAX_SURFACE_SHADERS} registered, unreferenced {}",
        summary.referenced, summary.registered, summary.unreferenced_count
    );
    append_surface_shader_key_samples(&mut msg, summary);
    msg.push_str("); share parameterized hooks via Material::surface_params to stay within budget");
    msg
}

fn format_texture_entry_sample(entries: &[TextureBudgetEntry], total: usize) -> String {
    use std::fmt::Write as _;
    let shown = entries.len().min(MAX_BUDGET_KEY_SAMPLE);
    let mut out = String::from("[");
    for (idx, entry) in entries.iter().take(shown).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{} ({} B)", entry.key, entry.bytes);
    }
    if total > shown {
        let _ = write!(out, ", ... (+{} more)", total - shown);
    }
    out.push(']');
    out
}

fn append_texture_budget_samples(msg: &mut String, budget: &TextureBudget) {
    use std::fmt::Write as _;
    if !budget.largest_referenced.is_empty() {
        let _ = write!(
            msg,
            "; largest referenced keys: {}",
            format_texture_entry_sample(&budget.largest_referenced, budget.referenced_count)
        );
    }
    if budget.missing_count > 0 {
        let shown = budget.missing_keys.len().min(MAX_BUDGET_KEY_SAMPLE);
        let _ = write!(
            msg,
            "; missing referenced keys: {}",
            format_key_sample(&budget.missing_keys[..shown], budget.missing_count)
        );
    }
}

fn plural_textures(n: usize) -> &'static str {
    if n == 1 { "texture" } else { "textures" }
}

fn format_registered_texture_count_error(budget: &TextureBudget) -> String {
    use std::fmt::Write as _;
    let mut msg = format!(
        "frame has {} registered textures ({} bytes, over count limit by {} {}",
        budget.registered_count,
        budget.registered_bytes,
        budget.over_registered_count(),
        plural_textures(budget.over_registered_count())
    );
    if budget.over_registered_bytes() > 0 {
        let _ = write!(
            msg,
            ", over byte limit by {} bytes",
            budget.over_registered_bytes()
        );
    }
    let _ = write!(
        msg,
        "); maximum is {MAX_TEXTURES} textures ({MAX_REGISTERED_TEXTURE_BYTES} bytes); referenced {}/{MAX_FRAME_TEXTURES} distinct textures ({}/{MAX_FRAME_TEXTURE_BYTES} bytes)",
        budget.referenced_count, budget.referenced_bytes
    );
    append_texture_budget_samples(&mut msg, budget);
    msg
}

fn format_registered_texture_bytes_error(budget: &TextureBudget) -> String {
    let mut msg = format!(
        "registered texture bytes total {} (over byte limit by {} bytes, maximum is {MAX_REGISTERED_TEXTURE_BYTES} bytes; {}/{MAX_TEXTURES} registered, referenced {}/{MAX_FRAME_TEXTURES} distinct textures ({}/{MAX_FRAME_TEXTURE_BYTES} bytes))",
        budget.registered_bytes,
        budget.over_registered_bytes(),
        budget.registered_count,
        budget.referenced_count,
        budget.referenced_bytes
    );
    append_texture_budget_samples(&mut msg, budget);
    msg
}

fn format_frame_texture_budget_error(budget: &TextureBudget) -> String {
    use std::fmt::Write as _;
    let mut msg = format!(
        "frame references {} distinct textures ({} bytes",
        budget.referenced_count, budget.referenced_bytes
    );
    if budget.over_frame_count() > 0 {
        let _ = write!(
            msg,
            ", over count limit by {} {}",
            budget.over_frame_count(),
            plural_textures(budget.over_frame_count())
        );
    }
    if budget.over_budget_bytes() > 0 {
        let _ = write!(
            msg,
            ", over byte limit by {} bytes",
            budget.over_budget_bytes()
        );
    }
    let _ = write!(
        msg,
        "), maximum {MAX_FRAME_TEXTURES} textures ({MAX_FRAME_TEXTURE_BYTES} bytes); registered {}/{MAX_TEXTURES} textures ({}/{MAX_REGISTERED_TEXTURE_BYTES} bytes)",
        budget.registered_count, budget.registered_bytes
    );
    append_texture_budget_samples(&mut msg, budget);
    msg
}

fn retain_by_mesh_names<V>(map: &mut BTreeMap<String, V>, referenced: &BTreeSet<&str>) -> usize {
    let before = map.len();
    if before == 0 {
        return 0;
    }
    if referenced.is_empty() {
        map.clear();
        return before;
    }
    map.retain(|name, _| referenced.contains(name.as_str()));
    before - map.len()
}

fn collect_orphan_stream_sample<V>(map: &BTreeMap<String, V>, frame: &Frame) -> Vec<String> {
    let mut sample = Vec::with_capacity(MAX_BUDGET_KEY_SAMPLE);
    for name in map.keys() {
        if !frame.has_custom_mesh(name) {
            sample.push(name.clone());
            if sample.len() == MAX_BUDGET_KEY_SAMPLE {
                break;
            }
        }
    }
    sample
}

pub(super) fn format_name_sample(sample: &[String], total: usize) -> String {
    use std::fmt::Write as _;
    let shown = sample.len().min(MAX_BUDGET_KEY_SAMPLE);
    let mut out = String::from("[");
    for (idx, name) in sample.iter().take(shown).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{name:?}");
    }
    if total > shown {
        if shown > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "... (+{} more)", total - shown);
    }
    out.push(']');
    out
}

fn format_registered_custom_mesh_count_error(budget: &CustomMeshBudget) -> String {
    use std::fmt::Write as _;
    let max_reg = budget.max_registered;
    let mut msg = format!(
        "frame has {} custom meshes (maximum is {max_reg}; {} raw, {} prepared, {} referenced, {} unused",
        budget.registered_total,
        budget.registered_raw,
        budget.registered_prepared,
        budget.referenced,
        budget.unused_total
    );
    if budget.duplicate_count > 0 {
        let _ = write!(
            msg,
            ", {} duplicate: {}",
            budget.duplicate_count,
            format_name_sample(&budget.duplicate_names, budget.duplicate_count)
        );
    }
    if budget.missing_count > 0 {
        let _ = write!(
            msg,
            ", {} missing: {}",
            budget.missing_count,
            format_name_sample(&budget.missing_names, budget.missing_count)
        );
    }
    msg.push(')');
    let remaining_after_trim = budget.registered_total.saturating_sub(budget.unused_total);
    // By inclusion-exclusion over `custom_meshes` and `prepared_meshes`, `remaining_after_trim - referenced`
    // is the exact count of referenced duplicate keys that trimming will keep.
    let remaining_duplicates = remaining_after_trim.saturating_sub(budget.referenced);
    if budget.unused_total > 0 && remaining_after_trim > max_reg {
        msg.push_str(
            "; call Frame::retain_referenced_custom_meshes() (opt-in; trims unused raw/prepared meshes, skin_influences, and lightmap_uvs, and changes ir_hash)",
        );
        if budget.referenced > max_reg && remaining_duplicates > 0 {
            let _ = write!(
                msg,
                " AND resolve {remaining_duplicates} referenced duplicate custom_meshes/prepared_meshes keys AND merge static geometry or stream meshes (still {} referenced > {max_reg}, {remaining_after_trim} would remain)",
                budget.referenced
            );
        } else if budget.referenced > max_reg {
            let _ = write!(
                msg,
                " AND merge static geometry or stream meshes (still {} referenced > {max_reg})",
                budget.referenced
            );
        } else {
            let _ = write!(
                msg,
                " AND resolve {remaining_duplicates} referenced duplicate custom_meshes/prepared_meshes keys ({remaining_after_trim} would remain > {max_reg})"
            );
        }
    } else if budget.unused_total > 0 {
        msg.push_str(
            "; call Frame::retain_referenced_custom_meshes() (opt-in; trims unused raw/prepared meshes, skin_influences, and lightmap_uvs, and changes ir_hash) or remove unused entries before validation",
        );
    } else if budget.duplicate_count > 0 && budget.referenced > max_reg {
        let _ = write!(
            msg,
            "; resolve duplicate custom_meshes/prepared_meshes keys AND merge static geometry or stream meshes (still {} referenced > {max_reg})",
            budget.referenced
        );
    } else if budget.duplicate_count > 0 {
        msg.push_str(
            "; resolve duplicate custom_meshes/prepared_meshes keys and stay within MAX_CUSTOM_MESHES",
        );
    } else {
        msg.push_str(
            "; all registered custom meshes are referenced by instances — merge static geometry or stream meshes within MAX_CUSTOM_MESHES",
        );
    }
    msg
}

fn format_registered_stream_count_error(
    kind: &str,
    registered: usize,
    unused: usize,
    orphan: usize,
    orphan_sample: &[String],
) -> String {
    use std::fmt::Write as _;
    let mut msg =
        format!("frame has {registered} {kind} (maximum is {MAX_CUSTOM_MESHES}; {unused} unused");
    if orphan > 0 {
        let _ = write!(
            msg,
            ", {orphan} orphan: {}",
            format_name_sample(orphan_sample, orphan)
        );
    }
    msg.push(')');
    let remaining_after_trim = registered.saturating_sub(unused);
    if unused > 0 && remaining_after_trim > MAX_CUSTOM_MESHES {
        let _ = write!(
            msg,
            "; call Frame::retain_referenced_custom_meshes() (opt-in; trims unused meshes and parallel vertex streams, and changes ir_hash) AND remove remaining orphan stream entries or merge/replace custom meshes within MAX_CUSTOM_MESHES ({remaining_after_trim} would remain)"
        );
    } else if unused > 0 {
        msg.push_str(
            "; call Frame::retain_referenced_custom_meshes() (opt-in; trims unused meshes and parallel vertex streams, and changes ir_hash) or remove unused entries before validation",
        );
    } else {
        msg.push_str(
            "; remove orphan stream entries (or merge/replace custom meshes so total meshes and streams stay within MAX_CUSTOM_MESHES)",
        );
    }
    msg
}

#[inline]
pub(super) fn effective_prepare_workers(max_workers: usize) -> usize {
    #[cfg(target_family = "wasm")]
    {
        let _ = max_workers;
        1
    }
    #[cfg(not(target_family = "wasm"))]
    {
        max_workers.clamp(1, MAX_PREPARE_WORKERS)
    }
}

struct SkinJob<'a> {
    instance_index: usize,
    label: &'a str,
    name: &'a str,
    pkey: u64,
    mesh: &'a MeshData,
    normal_range: Option<(f32, f32)>,
    pal: &'a SkinPaletteData,
    inf: &'a SkinInfluenceData,
}

#[inline]
fn run_single_skin_job(job: &SkinJob<'_>) -> Result<(Aabb, PosedBoundsTelemetry), Error> {
    job.inf
        .posed_bounds(job.mesh, job.pal, true, job.normal_range)
        .map_err(|e| {
            render_err(format!(
                "instances[{}] ({}) skinning validation failed: {}",
                job.instance_index, job.label, e.message
            ))
        })
}

fn evaluate_skin_jobs<'a>(
    skin_jobs: &[SkinJob<'a>],
    total_skin_vertices: u64,
    effective_workers: usize,
    bounds: &mut CustomBounds<'a>,
    skin_stats: &mut PreparedSkinStats,
) -> Result<(), Error> {
    let run_parallel = effective_workers > 1
        && skin_jobs.len() > 1
        && total_skin_vertices >= MIN_PARALLEL_SKIN_VERTICES;

    if !run_parallel {
        for job in skin_jobs {
            let (local, telemetry) = run_single_skin_job(job)?;
            skin_stats.distinct_posed_pairs += 1;
            skin_stats.posed_vertices_walked += telemetry.vertices_walked;
            skin_stats.influence_blends_computed += telemetry.influence_blends;
            skin_stats.normal_cofactor_fallbacks += telemetry.cofactor_fallbacks;
            bounds.insert((job.name, Some(job.pkey)), local);
        }
        return Ok(());
    }

    #[cfg(target_family = "wasm")]
    {
        for job in skin_jobs {
            let (local, telemetry) = run_single_skin_job(job)?;
            skin_stats.distinct_posed_pairs += 1;
            skin_stats.posed_vertices_walked += telemetry.vertices_walked;
            skin_stats.influence_blends_computed += telemetry.influence_blends;
            skin_stats.normal_cofactor_fallbacks += telemetry.cofactor_fallbacks;
            bounds.insert((job.name, Some(job.pkey)), local);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let worker_count = effective_workers.min(skin_jobs.len());
        let next_job = AtomicUsize::new(0);
        let first_err_job = AtomicUsize::new(usize::MAX);

        let run_worker = || {
            let mut local = Vec::new();
            loop {
                let idx = next_job.fetch_add(1, Ordering::Relaxed);
                if idx >= skin_jobs.len() || idx >= first_err_job.load(Ordering::Acquire) {
                    break;
                }
                let res = run_single_skin_job(&skin_jobs[idx]);
                if res.is_err() {
                    first_err_job.fetch_min(idx, Ordering::AcqRel);
                }
                local.push((idx, res));
            }
            local
        };

        let batches = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count.saturating_sub(1));
            for _ in 1..worker_count {
                match std::thread::Builder::new().spawn_scoped(scope, run_worker) {
                    Ok(handle) => handles.push(handle),
                    Err(_) => break,
                }
            }
            let mut out = Vec::with_capacity(handles.len() + 1);
            out.push(run_worker());
            for handle in handles {
                match handle.join() {
                    Ok(local) => out.push(local),
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
            out
        });

        let mut ordered: Vec<Option<Result<(Aabb, PosedBoundsTelemetry), Error>>> =
            (0..skin_jobs.len()).map(|_| None).collect();
        for batch in batches {
            for (idx, res) in batch {
                ordered[idx] = Some(res);
            }
        }

        // Reduce strictly in frame order `0..skin_jobs.len()`. Because `next_job` assigns
        // each index monotonically to exactly one worker and `first_err_job` only ever holds
        // an index whose job failed, the minimum failing index `j*` (and every job `< j*`)
        // is guaranteed to have been evaluated before any worker skips it.
        for (idx, slot) in ordered.into_iter().enumerate() {
            let (local, telemetry) = match slot {
                Some(Ok(ok)) => ok,
                Some(Err(err)) => return Err(err),
                None => unreachable!(
                    "skin job {idx} preceding any failing job must have been evaluated"
                ),
            };
            let job = &skin_jobs[idx];
            skin_stats.distinct_posed_pairs += 1;
            skin_stats.posed_vertices_walked += telemetry.vertices_walked;
            skin_stats.influence_blends_computed += telemetry.influence_blends;
            skin_stats.normal_cofactor_fallbacks += telemetry.cofactor_fallbacks;
            bounds.insert((job.name, Some(job.pkey)), local);
        }
        Ok(())
    }
}
