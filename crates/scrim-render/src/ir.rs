//! Clean, strongly-typed Rust Render IR (`Frame`, `Camera`, `Environment`,
//! `DirectionalLight`, `PointLight`, `Material`, `Primitive`, `Instance`).
//!
//! Replaces stringly-typed JSON scene trees with explicit, validated Rust
//! structures. JSON is produced strictly on demand via [`Frame::to_inspect_json`]
//! for agent diagnostics — never mutated as live frame state.
//!
//! [`Frame::ir_hash`] computes a bit-exact cross-architecture (`x86_64 == arm64`)
//! FNV-1a digest of the validated Render IR, proving the `sim -> view`
//! extraction boundary is deterministic before any GPU draw call runs.

use crate::mesh::skin::{MAX_SKIN_BONES, validate_skin_influences, validate_skin_palette};
use crate::mesh::{Aabb, MeshData, primitive_local_aabb};
use crate::surface_shader::{MAX_SURFACE_SHADERS, SurfaceShaderData};
use scrim_core::glam::{Vec3, Vec4};
use scrim_core::{Error, Sim, Value};
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum point lights supported per frame.
pub const MAX_POINT_LIGHTS: usize = 8;
/// Maximum shadow-casting point lights supported per frame (`6 × 4` cube atlas).
pub const MAX_SHADOWED_POINT_LIGHTS: usize = 4;
/// Maximum rectangular LTC area lights supported per frame.
pub const MAX_AREA_LIGHTS: usize = 8;
/// Maximum analytical local fog volumes supported per HDR frame.
pub const MAX_LOCAL_FOG_VOLUMES: usize = 8;
/// Maximum shadow-map raymarch steps allowed for directional sun shafts.
pub const MAX_SUN_SHAFT_STEPS: u32 = 32;
/// Maximum draw instances accepted per frame.
pub const MAX_INSTANCES: usize = 65_536;
/// Maximum custom meshes registered per frame.
pub const MAX_CUSTOM_MESHES: usize = 1_024;
/// Maximum tessellation segments/rings/subdivisions for procedural primitives.
pub const MAX_PRIMITIVE_DETAIL: u16 = 256;
/// Maximum distinct skin palettes registered in a single frame.
pub const MAX_SKIN_PALETTES: usize = 256;
/// Maximum total joint matrices across all skin palettes in a single frame (1 MiB raw).
pub const MAX_FRAME_SKIN_MATRICES: usize = 16_384;
/// Maximum total skin influence stream bytes registered across all custom meshes in a frame (64 MiB).
pub const MAX_FRAME_SKIN_INFLUENCE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum total independent lightmap UV stream bytes registered across all custom meshes in a frame (32 MiB).
pub const MAX_FRAME_LIGHTMAP_UV_BYTES: usize = 32 * 1024 * 1024;

/// Constructs a prescriptive `E-RENDER` error.
#[inline]
pub fn render_err(msg: impl Into<String>) -> Error {
    Error::new("E-RENDER", msg)
}

/// Pure read-only extraction function from immutable [`Sim`] state to a typed [`Frame`].
///
/// Taking `&Sim` guarantees rendering can never mutate simulation state or
/// perturb `Sim::hash()`.
pub type ExtractFn = fn(&Sim) -> Result<Frame, Error>;

/// Trait for stateful or closure-based read-only `sim -> Frame` extractors.
pub trait SceneExtractor: Send + Sync {
    fn extract(&self, sim: &Sim) -> Result<Frame, Error>;
}

impl<F> SceneExtractor for F
where
    F: Fn(&Sim) -> Result<Frame, Error> + Send + Sync,
{
    fn extract(&self, sim: &Sim) -> Result<Frame, Error> {
        (self)(sim)
    }
}

mod assets;
mod camera;
mod hash;
mod helpers;
mod inspect;
mod lights;
mod material;
mod post_fx;
mod prepared_mesh;
mod scene;

use self::assets::{
    bounded_lightmap_uvs, bounded_skin_influences, bounded_skin_palettes, bounded_textures,
};
use self::helpers::{aabb_finite, mat4_finite, vec4_finite};
use self::lights::bounded_area_lights;
use self::post_fx::bounded_local_fog_volumes;
use self::prepared_mesh::bounded_prepared_meshes;

pub use self::assets::{
    LightmapUvData, MAX_FRAME_TEXTURE_BYTES, MAX_FRAME_TEXTURES, MAX_REGISTERED_TEXTURE_BYTES,
    MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION, MAX_TEXTURES, MAX_UV_MAGNITUDE, SkinInfluenceData,
    SkinPaletteData, TextureColorSpace, TextureData,
};
pub use self::camera::{Camera, Environment};
pub use self::lights::{AreaLight, DirectionalLight, DirectionalShadowBias, PointLight};
pub use self::material::{ContactShadingConfig, Material, srgb_to_linear_channel};
pub use self::post_fx::{
    BloomConfig, ContactAoConfig, DofConfig, LocalFogVolume, MAX_PLANAR_REFLECTION_FILTER_MIPS,
    OccludedHighlightConfig, OutlineConfig, PlanarReflectionConfig, PostFxConfig, SpatialAaConfig,
    SsgiConfig, SunShaftsConfig, TonemapMode,
};
pub use self::prepared_mesh::PreparedMesh;
pub use self::scene::{DiffuseIrradianceL1, Instance, Primitive};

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
    /// numeric ID (capped at [`MAX_SURFACE_SHADERS`]).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_surface_shaders"
    )]
    pub surface_shaders: BTreeMap<u64, SurfaceShaderData>,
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

type CustomBounds<'a> = BTreeMap<(&'a str, Option<u64>), Aabb>;
type CustomMeshHashes<'a> = BTreeMap<&'a str, std::sync::OnceLock<[u64; 2]>>;

/// One validated, immutable frame and the local bounds of every referenced
/// custom mesh in each pose. Share it across inspection, projection, hashing
/// and rendering. Drop it before changing any part of the source frame.
/// There is no cross-frame cache and no lookup by instance ID.
///
/// ```
/// use scrim_render::{Frame, PreparedFrame};
/// let frame = Frame::default();
/// let prepared = PreparedFrame::prepare(&frame)?;
/// let inspect = prepared.to_inspect_json(640, 360)?;
/// assert_eq!(inspect["ir_hash"], prepared.ir_hash());
/// # Ok::<(), scrim_core::Error>(())
/// ```
#[derive(Debug)]
pub struct PreparedFrame<'a> {
    frame: &'a Frame,
    custom_bounds: CustomBounds<'a>,
    custom_mesh_hashes: CustomMeshHashes<'a>,
}

impl<'a> PreparedFrame<'a> {
    /// Validate and collect local bounds once per distinct mesh/palette pair.
    pub fn prepare(frame: &'a Frame) -> Result<Self, Error> {
        let (custom_bounds, custom_mesh_hashes) = frame.validate_and_collect(true)?;
        Ok(Self {
            frame,
            custom_bounds,
            custom_mesh_hashes,
        })
    }

    /// The exact frame used for preparation.
    pub fn frame(&self) -> &'a Frame {
        self.frame
    }

    /// Canonical Render IR digest. Reuses validation, including skin checks.
    pub fn ir_hash(&self) -> String {
        self.frame.ir_hash_validated()
    }

    /// Returns `(content_hash, bytes_hashed_now)` for a custom or prepared mesh.
    ///
    /// `bytes_hashed_now` is `0` for [`PreparedMesh`] entries (hashed once at construction)
    /// and for repeat lookups of raw `Frame::custom_meshes` on the same [`PreparedFrame`].
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn custom_mesh_hash(&self, name: &str) -> Option<([u64; 2], u64)> {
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

    pub(crate) fn instances_aabb(&self, instances: &[Instance]) -> Result<Aabb, Error> {
        Ok(self
            .bounds_for(instances, |_| true)?
            .unwrap_or_else(empty_scene_bounds))
    }

    pub(crate) fn bounds_for(
        &self,
        instances: &[Instance],
        include: impl Fn(&Instance) -> bool,
    ) -> Result<Option<Aabb>, Error> {
        union_bounds(instances, include, |index, inst| {
            self.instance_world_aabb(index, inst)
        })
    }

    /// Accept an instance from the source frame or its ordered multiview subset.
    pub(crate) fn instance_world_aabb(&self, index: usize, inst: &Instance) -> Result<Aabb, Error> {
        let Primitive::Custom(name) = &inst.mesh else {
            return self.frame.instance_world_aabb(inst);
        };
        custom_world_bounds(index, inst, self.local(index, name, inst.skin_palette)?)
    }

    fn local(&self, index: usize, name: &str, palette: Option<u64>) -> Result<Aabb, Error> {
        self.custom_bounds
            .get(&(name, palette))
            .copied()
            .ok_or_else(|| {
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

    /// Validates every camera, light, environment, custom mesh, skin registry, and instance field.
    pub fn validate(&self) -> Result<(), Error> {
        self.validate_and_collect(false).map(drop)
    }

    // Validation alone need not walk unskinned vertices a second time.
    fn validate_and_collect(
        &self,
        collect_static: bool,
    ) -> Result<(CustomBounds<'_>, CustomMeshHashes<'_>), Error> {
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
            return Err(render_err(format!(
                "frame has {total_custom_meshes} custom meshes (maximum is {MAX_CUSTOM_MESHES})"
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
        for (&key, pal) in &self.skin_palettes {
            validate_skin_palette(pal.matrices())
                .map_err(|e| render_err(format!("skin_palettes[{key}]: {}", e.message)))?;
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
            return Err(render_err(format!(
                "frame has {} skin influence streams (maximum is {MAX_CUSTOM_MESHES})",
                self.skin_influences.len()
            )));
        }
        let mut remaining_skin_bytes = MAX_FRAME_SKIN_INFLUENCE_BYTES;
        for (name, inf) in &self.skin_influences {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!(
                    "skin_influences[{name:?}] has no matching custom_meshes or prepared_meshes entry"
                ))
            })?;
            validate_skin_influences(inf.influences(), MAX_SKIN_BONES)
                .map_err(|e| render_err(format!("skin_influences[{name:?}]: {}", e.message)))?;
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
            return Err(render_err(format!(
                "frame has {} lightmap UV streams (maximum is {MAX_CUSTOM_MESHES})",
                self.lightmap_uvs.len()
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
            return Err(render_err(format!(
                "frame has {} surface shaders (maximum is {MAX_SURFACE_SHADERS})",
                self.surface_shaders.len()
            )));
        }
        if self.textures.len() > MAX_TEXTURES {
            return Err(render_err(format!(
                "frame has {} textures (maximum is {MAX_TEXTURES})",
                self.textures.len()
            )));
        }
        let mut remaining = MAX_REGISTERED_TEXTURE_BYTES;
        for tex in self.textures.values() {
            TextureData::check_size(tex.width(), tex.height(), tex.byte_size())?;
            remaining = remaining.checked_sub(tex.byte_size()).ok_or_else(|| {
                render_err(format!(
                    "registered texture bytes exceed {MAX_REGISTERED_TEXTURE_BYTES}"
                ))
            })?;
        }
        let mut sampled_meshes = std::collections::BTreeSet::new();
        let mut bounds = CustomBounds::new();
        let mut used = std::collections::BTreeSet::new();
        let mut bytes = 0;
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
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    bounds.entry((name.as_str(), Some(pkey)))
                {
                    let mesh = self
                        .custom_mesh(name)
                        .expect("validated custom mesh exists");
                    let local = inf.posed_bounds(mesh, pal).map_err(|e| {
                        render_err(format!(
                            "instances[{i}] ({}) skinning validation failed: {}",
                            inst.label, e.message
                        ))
                    })?;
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
            if let Some(shader_key) = inst.material.surface_shader
                && !self.surface_shaders.contains_key(&shader_key)
            {
                return Err(render_err(format!(
                    "instances[{i}].material.surface_shader references missing surface_shaders key {shader_key}"
                )));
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
            let slots = [
                (
                    "base_color_texture",
                    inst.material.base_color_texture,
                    TextureColorSpace::Srgb,
                ),
                (
                    "normal_texture",
                    inst.material.normal_texture,
                    TextureColorSpace::Linear,
                ),
                (
                    "metallic_roughness_texture",
                    inst.material.metallic_roughness_texture,
                    TextureColorSpace::Linear,
                ),
                (
                    "emissive_texture",
                    inst.material.emissive_texture,
                    TextureColorSpace::Srgb,
                ),
                (
                    "micro_detail_texture",
                    inst.material.micro_detail_texture,
                    TextureColorSpace::Linear,
                ),
                (
                    "lightmap_texture",
                    inst.material.lightmap_texture,
                    TextureColorSpace::Linear,
                ),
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
                    bytes += tex.byte_size();
                    if used.len() > MAX_FRAME_TEXTURES || bytes > MAX_FRAME_TEXTURE_BYTES {
                        return Err(render_err(format!(
                            "frame references {} textures ({bytes} bytes), maximum {MAX_FRAME_TEXTURES} textures ({MAX_FRAME_TEXTURE_BYTES} bytes)",
                            used.len()
                        )));
                    }
                }
            }
        }
        Ok((bounds, custom_mesh_hashes))
    }

    fn custom_local_aabb(
        &self,
        name: &str,
        skin_palette: Option<u64>,
        label: &str,
    ) -> Result<Aabb, Error> {
        if let Some(pkey) = skin_palette {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!("instance {label:?}: unknown custom mesh {name:?}"))
            })?;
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
            inf.posed_bounds(mesh, pal)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_sun_bounds_are_optional_inspectable_and_hashed() {
        let mut f = Frame::default();
        let automatic = f.ir_hash().unwrap();
        let legacy = serde_json::to_value(&f).unwrap();
        assert!(legacy["sun"].get("shadow_bounds").is_none());
        let old: Frame = serde_json::from_value(legacy).unwrap();
        assert_eq!(old.sun.shadow_bounds, None);
        assert_eq!(old.ir_hash().unwrap(), automatic);
        let bounds = Aabb {
            min: Vec3::new(-5.0, -1.0, -5.0),
            max: Vec3::new(11.0, 4.0, 5.0),
        };
        f.sun = f.sun.with_shadow_bounds(bounds);
        let fixed = f.ir_hash().unwrap();
        assert_ne!(fixed, automatic);
        let mut signed = f.clone();
        signed.sun.shadow_bounds.as_mut().unwrap().min.y = -0.;
        let neg = PreparedFrame::prepare(&signed).unwrap().ir_hash();
        signed.sun.shadow_bounds.as_mut().unwrap().min.y = 0.;
        assert_eq!(neg, signed.ir_hash().unwrap());
        let json = f.to_inspect_json(320, 200).unwrap();
        assert_eq!(
            json["sun"]["shadow_bounds"],
            serde_json::to_value(bounds).unwrap()
        );
        let stored: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
        assert_eq!(stored.sun.shadow_bounds, Some(bounds));
        assert_eq!(stored.ir_hash().unwrap(), fixed);
        for axis in 0..3 {
            for min in [false, true] {
                let mut moved = bounds;
                if min {
                    moved.min[axis] -= 0.25;
                } else {
                    moved.max[axis] += 0.25;
                }
                f.sun.shadow_bounds = Some(moved);
                assert_ne!(f.ir_hash().unwrap(), fixed);
            }
        }
        f.sun.shadow_bounds = None;
        assert_eq!(f.ir_hash().unwrap(), automatic);
    }

    #[test]
    fn invalid_fixed_sun_bounds_fail_in_ir_even_if_shadows_are_off() {
        let mut f = Frame::default();
        f.sun.casts_shadow = false;
        for axis in 0..3 {
            for (lo, hi) in [
                (f32::NAN, 1.0),
                (0.0, f32::NAN),
                (f32::NEG_INFINITY, 1.0),
                (0.0, f32::INFINITY),
                (1.0, 0.0),
                (-0.0, 0.0),
                (f32::MAX * 0.75, f32::MAX),
                (-f32::MAX, f32::MAX),
                (-1.0e20, 1.0e20),
            ] {
                let mut bounds = Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::ONE,
                };
                bounds.min[axis] = lo;
                bounds.max[axis] = hi;
                f.sun.shadow_bounds = Some(bounds);
                let error = f.validate().unwrap_err();
                assert_eq!(error.code, "E-RENDER");
                assert!(error.message.contains("sun.shadow_bounds"));
                assert!(f.ir_hash().is_err());
            }
        }
    }

    #[test]
    fn sun_shadow_bias_hash_serde_and_validation_rules() {
        let mut f = Frame::default();
        let baseline = f.ir_hash().unwrap();
        let baseline_json = serde_json::to_string(&f).unwrap();
        assert!(
            !baseline_json.contains("shadow_bias"),
            "default frame JSON must omit shadow_bias"
        );

        let texel = DirectionalShadowBias::texel_default();
        f.sun = f.sun.with_shadow_bias(texel);
        let h_texel = f.ir_hash().unwrap();
        assert_ne!(h_texel, baseline);

        // Round-trip JSON + inspect JSON exposure.
        let decoded: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
        assert_eq!(decoded.sun.shadow_bias, Some(texel));
        assert_eq!(decoded.ir_hash().unwrap(), h_texel);
        let inspect = f.to_inspect_json(320, 200).unwrap();
        assert_eq!(
            inspect["sun"]["shadow_bias"],
            serde_json::to_value(texel).unwrap()
        );

        // Fixed mode hashes distinctly from TexelScaled even for identical floats, and -0.0 canonicalizes.
        let mut a = Frame::default();
        a.sun.shadow_bias = Some(DirectionalShadowBias::texel_scaled(-0.0, 0.0));
        let mut b = Frame::default();
        b.sun.shadow_bias = Some(DirectionalShadowBias::texel_scaled(0.0, -0.0));
        assert_eq!(a.ir_hash().unwrap(), b.ir_hash().unwrap());
        let mut c = Frame::default();
        c.sun.shadow_bias = Some(DirectionalShadowBias::fixed(0.0, 0.0));
        assert_ne!(a.ir_hash().unwrap(), c.ir_hash().unwrap());

        // Resetting back to None restores exact baseline hash.
        f.sun.shadow_bias = None;
        assert_eq!(f.ir_hash().unwrap(), baseline);

        // Reject invalid bias parameters even when casts_shadow == false.
        let invalid_cases = [
            DirectionalShadowBias::texel_scaled(-0.1, 1.0),
            DirectionalShadowBias::texel_scaled(16.1, 1.0),
            DirectionalShadowBias::texel_scaled(f32::NAN, 1.0),
            DirectionalShadowBias::texel_scaled(1.0, -0.01),
            DirectionalShadowBias::texel_scaled(1.0, 16.5),
            DirectionalShadowBias::texel_scaled(1.0, f32::INFINITY),
            DirectionalShadowBias::fixed(-0.001, 0.001),
            DirectionalShadowBias::fixed(10.5, 0.001),
            DirectionalShadowBias::fixed(f32::NAN, 0.001),
            DirectionalShadowBias::fixed(0.01, -0.0001),
            DirectionalShadowBias::fixed(0.01, 0.11),
            DirectionalShadowBias::fixed(0.01, f32::INFINITY),
        ];
        let mut bad = Frame::default();
        bad.sun.casts_shadow = false;
        for (idx, bias) in invalid_cases.into_iter().enumerate() {
            bad.sun.shadow_bias = Some(bias);
            let err = bad
                .validate()
                .expect_err(&format!("invalid shadow_bias case {idx} must fail"));
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("sun.shadow_bias"), "{err}");
            assert!(bad.ir_hash().is_err());
        }
    }

    #[test]
    fn prepared_bounds_handle_unused_meshes_and_world_overflow() {
        let mut frame = Frame::default();
        frame
            .custom_meshes
            .insert("box".into(), crate::mesh::build_cube(Vec3::splat(2.)));
        let empty = PreparedFrame::prepare(&frame).unwrap();
        assert!(empty.custom_bounds.is_empty());
        assert_eq!(empty.scene_aabb().unwrap(), frame.scene_aabb().unwrap());
        assert_eq!(
            empty.to_inspect_json(100, 100).unwrap()["ir_hash"],
            empty.ir_hash()
        );
        let mut inst = Instance::new(
            1,
            "wide",
            Primitive::Custom("box".into()),
            Vec3::ZERO,
            Material::default(),
        );
        inst.scale.x = f32::MAX;
        frame.instances.push(inst);
        let wide = PreparedFrame::prepare(&frame).unwrap();
        assert_eq!(wide.custom_bounds.len(), 1);
        assert!(wide.scene_aabb().is_err());
        let overflow = frame
            .instance_world_aabb(&frame.instances[0])
            .unwrap_err()
            .message;
        assert!(overflow.contains("world_aabb overflowed"));
        assert_eq!(
            wide.project_instances(100, 100).unwrap_err().message,
            overflow
        );
        assert_eq!(
            wide.to_inspect_json(100, 100).unwrap_err().message,
            overflow
        );
        assert!(frame.scene_aabb().is_err());
        // The geometry-only query keeps its original validation surface.
        frame.instances[0].scale = Vec3::ONE;
        frame.camera.eye = frame.camera.target;
        assert!(PreparedFrame::prepare(&frame).is_err());
        assert!(frame.scene_aabb().is_ok());
    }

    #[test]
    fn srgb_to_linear_handles_boundaries_neg_zero_and_invalid_inputs() {
        assert_eq!(srgb_to_linear_channel(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(srgb_to_linear_channel(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(srgb_to_linear_channel(1.0), 1.0);

        // IEC 61966-2-1 linear/power piecewise continuity around 0.04045.
        let lo = srgb_to_linear_channel(0.04045);
        let hi = srgb_to_linear_channel(0.04046);
        assert!((lo - (0.04045 / 12.92)).abs() < 1e-7);
        assert!(hi > lo && (hi - lo) < 1e-4, "lo={lo} hi={hi}");

        // Invalid values pass through unchanged so Material::validate rejects them.
        assert_eq!(srgb_to_linear_channel(-0.01), -0.01);
        assert_eq!(srgb_to_linear_channel(1.01), 1.01);
        assert!(srgb_to_linear_channel(f32::NAN).is_nan());
        assert!(srgb_to_linear_channel(f32::from_bits(0x7f80_0001)).is_nan());
        assert_eq!(srgb_to_linear_channel(f32::INFINITY), f32::INFINITY);
        assert_eq!(srgb_to_linear_channel(f32::NEG_INFINITY), f32::NEG_INFINITY);

        // Bit-exact repeatability.
        assert_eq!(
            Material::matte_srgb(0.92, 0.34, 0.14, 0.38),
            Material::matte_srgb(0.92, 0.34, 0.14, 0.38)
        );
        assert_eq!(
            Material::metal_srgb(0.80, 0.85, 0.92, 0.22),
            Material::metal_srgb(0.80, 0.85, 0.92, 0.22)
        );
    }

    #[test]
    fn transparent_background_ir_serde_hash_inspect_and_hdr_rejection() {
        let default_env = Environment::default();
        assert!(!default_env.transparent_background);
        let json_default = serde_json::to_value(&default_env).unwrap();
        assert!(json_default.get("transparent_background").is_none());

        let legacy: Environment = serde_json::from_str(
            r#"{"sky_top":[0.1,0.2,0.3],"sky_horizon":[0.4,0.5,0.6],"ground_color":[0.1,0.1,0.1],"ambient_intensity":0.3,"fog_color":[0.2,0.2,0.2],"fog_density":0.01}"#,
        )
        .unwrap();
        assert!(!legacy.transparent_background);

        let f_opaque = Frame::default();
        let mut f_trans = Frame::default();
        f_trans.environment = f_trans.environment.with_transparent_background(true);
        assert_ne!(f_opaque.ir_hash().unwrap(), f_trans.ir_hash().unwrap());
        assert_eq!(
            f_opaque.to_inspect_json(64, 64).unwrap()["environment"]["transparent_background"],
            false
        );
        assert_eq!(
            f_trans.to_inspect_json(64, 64).unwrap()["environment"]["transparent_background"],
            true
        );

        let mut f_invalid = f_trans;
        f_invalid.post_fx.hdr_pipeline = true;
        let err = f_invalid.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("transparent_background"));
        assert_eq!(f_invalid.ir_hash().unwrap_err().code, "E-RENDER");
    }
}

#[cfg(test)]
mod highlight_ir_tests {
    use super::*;
    use crate::mesh::skin::SkinInfluence;
    use scrim_core::glam::Mat4;
    use serde_json::json;

    fn cue() -> OccludedHighlightConfig {
        OccludedHighlightConfig {
            ids: vec![4, 5],
            color: [0.1, 0.4, 0.9],
            opacity: 0.6,
            depth_threshold: 0.01,
        }
    }

    #[test]
    fn highlight_is_opt_in_inspectable_and_hashed_only_when_present() {
        let mut frame = Frame::default();
        let original = frame.ir_hash().unwrap();
        assert!(
            frame
                .to_inspect_json(90, 75)
                .unwrap()
                .get("occluded_highlight")
                .is_none()
        );
        let json = serde_json::to_value(&frame).unwrap();
        assert!(json.get("occluded_highlight").is_none());
        let old: Frame = serde_json::from_value(json).unwrap();
        assert_eq!(old.occluded_highlight, None);
        assert_eq!(old.ir_hash().unwrap(), original);
        frame.occluded_highlight = Some(cue());
        let hash = frame.ir_hash().unwrap();
        assert_ne!(hash, original);
        let copy: Frame = serde_json::from_slice(&serde_json::to_vec(&frame).unwrap()).unwrap();
        assert_eq!(copy, frame);
        assert_eq!(
            copy.to_inspect_json(90, 75).unwrap()["occluded_highlight"],
            serde_json::to_value(cue()).unwrap()
        );
        for c in [
            OccludedHighlightConfig {
                ids: vec![5],
                ..cue()
            },
            OccludedHighlightConfig {
                color: [0.1, 0.5, 0.9],
                ..cue()
            },
            OccludedHighlightConfig {
                opacity: 0.7,
                ..cue()
            },
            OccludedHighlightConfig {
                depth_threshold: 0.0,
                ..cue()
            },
        ] {
            frame.occluded_highlight = Some(c);
            assert_ne!(frame.ir_hash().unwrap(), hash);
        }
        let zero = frame.ir_hash().unwrap();
        frame.occluded_highlight.as_mut().unwrap().depth_threshold = -0.;
        assert_eq!(frame.ir_hash().unwrap(), zero);
        frame.occluded_highlight = None;
        assert_eq!(frame.ir_hash().unwrap(), original);
    }

    #[test]
    fn highlight_rejects_invalid_values_even_on_an_empty_frame() {
        let mut f = Frame {
            occluded_highlight: Some(OccludedHighlightConfig {
                ids: (0..64).collect(),
                ..cue()
            }),
            ..Frame::default()
        };
        f.validate().unwrap();
        for ids in [vec![], vec![2, 1, 2], (0..65).collect()] {
            f.occluded_highlight = Some(OccludedHighlightConfig { ids, ..cue() });
            assert_eq!(PreparedFrame::prepare(&f).err().unwrap().code, "E-RENDER");
        }
        assert!(serde_json::from_slice::<Frame>(&serde_json::to_vec(&f).unwrap()).is_err());
        for n in [-0.01, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.01] {
            for c in [
                OccludedHighlightConfig {
                    color: [1., n, 0.],
                    ..cue()
                },
                OccludedHighlightConfig {
                    opacity: n,
                    ..cue()
                },
            ] {
                f.occluded_highlight = Some(c);
                assert_eq!(f.validate().unwrap_err().code, "E-RENDER");
            }
            f.occluded_highlight = Some(OccludedHighlightConfig {
                depth_threshold: n,
                ..cue()
            });
            assert_eq!(f.ir_hash().is_ok(), n.is_finite() && n >= 0.);
        }
    }

    #[test]
    fn prepared_mesh_and_prepared_frame_hash_caching_contract() {
        use crate::mesh::build_cube;

        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PreparedFrame<'_>>();
        assert_send_sync::<PreparedMesh>();

        // 1. PreparedMesh::new rejects invalid meshes with E-RENDER.
        let empty = MeshData {
            vertices: vec![],
            indices: vec![],
        };
        assert_eq!(PreparedMesh::new(empty).unwrap_err().code, "E-RENDER");

        let mut bad_idx = build_cube(Vec3::splat(0.5));
        bad_idx.indices[0] = 9999;
        assert_eq!(PreparedMesh::new(bad_idx).unwrap_err().code, "E-RENDER");

        let mut zero_norm = build_cube(Vec3::splat(0.5));
        zero_norm.vertices[0].normal = [0.0, 0.0, 0.0];
        assert_eq!(PreparedMesh::new(zero_norm).unwrap_err().code, "E-RENDER");

        // 2. Accessors, PartialEq (-0.0 vs +0.0), content_hash vs ir_content_hash, and Arc sharing.
        let cube = build_cube(Vec3::splat(0.5));
        let pm1 = PreparedMesh::new(cube.clone()).unwrap();
        let pm2 = PreparedMesh::new(cube.clone()).unwrap();
        assert_eq!(pm1, pm1.clone());
        assert_eq!(pm1, pm2);
        assert_eq!(pm1.vertex_count(), cube.vertices.len());
        assert_eq!(pm1.index_count(), cube.indices.len());
        assert_eq!(pm1.byte_size(), cube.raw_byte_size());
        assert_eq!(pm1.local_aabb(), cube.local_aabb().unwrap());
        assert_eq!(pm1.content_hash(), cube.content_hash());

        let mut neg_zero_cube = cube.clone();
        neg_zero_cube.vertices[0].position[0] = -0.0;
        let mut pos_zero_cube = cube.clone();
        pos_zero_cube.vertices[0].position[0] = 0.0;
        let pm_neg = PreparedMesh::new(neg_zero_cube).unwrap();
        let pm_pos = PreparedMesh::new(pos_zero_cube).unwrap();
        // PartialEq and ir_content_hash follow canonical IEEE-754 equality (-0.0 == +0.0),
        // while raw GPU content_hash distinguishes exact vertex bytes.
        assert_eq!(pm_neg, pm_pos);
        assert_eq!(pm_neg.ir_content_hash(), pm_pos.ir_content_hash());
        assert_ne!(pm_neg.content_hash(), pm_pos.content_hash());

        // 3. Serde round-trip omits hashes/bounds, rejects forged fields and invalid meshes.
        let pm_json = serde_json::to_string(&pm1).unwrap();
        assert!(!pm_json.contains("content_hash"));
        assert!(!pm_json.contains("local_aabb"));
        let pm_rt: PreparedMesh = serde_json::from_str(&pm_json).unwrap();
        assert_eq!(pm_rt, pm1);
        assert_eq!(pm_rt.content_hash(), pm1.content_hash());

        let forged = format!(r#"{{"content_hash":[0,0],{}"#, &pm_json[1..]);
        assert!(serde_json::from_str::<PreparedMesh>(&forged).is_err());

        // Duplicate JSON keys in Frame::prepared_meshes are rejected at deserialize time.
        let dup_json = format!(r#"{{"a":{pm_json},"a":{pm_json}}}"#);
        let frame_json: Value = serde_json::to_value(Frame::default()).unwrap();
        assert!(frame_json.get("prepared_meshes").is_none());
        let dup_frame_str = format!(
            r#"{{"prepared_meshes":{dup_json},{}"#,
            &serde_json::to_string(&frame_json).unwrap()[1..]
        );
        assert!(serde_json::from_str::<Frame>(&dup_frame_str).is_err());

        // 4. Frame validation: duplicate key across custom_meshes & prepared_meshes, empty key,
        //    combined MAX_CUSTOM_MESHES cap, and O(1) UV magnitude check.
        let mut f = Frame::default();
        let baseline_hash = f.ir_hash().unwrap();
        f.custom_meshes.insert("dup".into(), cube.clone());
        f.prepared_meshes.insert("dup".into(), pm1.clone());
        assert_eq!(f.validate().unwrap_err().code, "E-RENDER");

        let mut f_empty_key = Frame::default();
        f_empty_key
            .prepared_meshes
            .insert("   ".into(), pm1.clone());
        assert_eq!(f_empty_key.validate().unwrap_err().code, "E-RENDER");

        let mut f_cap = Frame::default();
        for i in 0..MAX_CUSTOM_MESHES {
            f_cap.prepared_meshes.insert(format!("p{i}"), pm1.clone());
        }
        f_cap.custom_meshes.insert("overflow".into(), cube.clone());
        assert_eq!(f_cap.validate().unwrap_err().code, "E-RENDER");

        // O(1) UV bounds rejection on textured PreparedMesh.
        let mut bad_uv_mesh = cube.clone();
        bad_uv_mesh.vertices[0].uv[0] = MAX_UV_MAGNITUDE + 1.0;
        let bad_uv_pm = PreparedMesh::new(bad_uv_mesh).unwrap();
        let mut f_uv = Frame::default();
        f_uv.textures.insert(
            1,
            TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap(),
        );
        f_uv.prepared_meshes.insert("bad_uv".into(), bad_uv_pm);
        f_uv.instances.push(Instance::new(
            1,
            "bad_uv",
            Primitive::Custom("bad_uv".into()),
            Vec3::ZERO,
            Material {
                base_color_texture: Some(1),
                ..Material::default()
            },
        ));
        assert_eq!(f_uv.validate().unwrap_err().code, "E-RENDER");

        // 5. Gated ir_hash & combined inspect custom_mesh_count + canonical -0.0 == +0.0.
        assert_eq!(Frame::default().ir_hash().unwrap(), baseline_hash);
        let mut f_pm_neg = Frame::default();
        f_pm_neg.prepared_meshes.insert("room".into(), pm_neg);
        f_pm_neg.instances.push(Instance::new(
            1,
            "room",
            Primitive::Custom("room".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        let mut f_pm_pos = f_pm_neg.clone();
        f_pm_pos.prepared_meshes.insert("room".into(), pm_pos);
        let h_neg = f_pm_neg.ir_hash().unwrap();
        let h_pos = f_pm_pos.ir_hash().unwrap();
        assert_eq!(h_neg, h_pos);
        assert_ne!(h_neg, baseline_hash);

        let inspect = f_pm_neg.to_inspect_json(64, 64).unwrap();
        assert_eq!(inspect["custom_mesh_count"], json!(1));
        assert_eq!(inspect["ir_hash"], json!(h_neg));

        // 6. PreparedFrame lazy hash caching: first raw lookup hashes exact bytes, repeat hashes 0;
        //    PreparedMesh lookup hashes 0 on the very first call; skinned raw mesh caches too.
        let mut f_mix = Frame::default();
        f_mix.custom_meshes.insert("raw".into(), cube.clone());
        f_mix.custom_meshes.insert("sk".into(), cube.clone());
        f_mix.prepared_meshes.insert("prep".into(), pm1.clone());
        f_mix.skin_influences.insert(
            "sk".into(),
            SkinInfluenceData::new(vec![SkinInfluence::rigid(0); cube.vertices.len()]).unwrap(),
        );
        f_mix.skin_palettes.insert(
            1,
            SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
        );
        f_mix.instances.push(Instance::new(
            1,
            "raw",
            Primitive::Custom("raw".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        f_mix.instances.push(
            Instance::new(
                2,
                "sk",
                Primitive::Custom("sk".into()),
                Vec3::X,
                Material::default(),
            )
            .with_skin_palette(1),
        );
        f_mix.instances.push(Instance::new(
            3,
            "prep",
            Primitive::Custom("prep".into()),
            Vec3::NEG_X,
            Material::default(),
        ));
        let pf = PreparedFrame::prepare(&f_mix).unwrap();
        assert_eq!(pf.custom_mesh_hash("prep"), Some((pm1.content_hash(), 0)));
        assert_eq!(
            pf.custom_mesh_hash("raw"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(pf.custom_mesh_hash("raw"), Some((cube.content_hash(), 0)));
        assert_eq!(
            pf.custom_mesh_hash("sk"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(pf.custom_mesh_hash("sk"), Some((cube.content_hash(), 0)));
    }
}
