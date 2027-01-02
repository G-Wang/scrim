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

use scrim_core::{Error, Sim};

/// Maximum point lights supported per frame (at most [`MAX_SHADOWED_POINT_LIGHTS`] may cast shadows).
pub const MAX_POINT_LIGHTS: usize = 32;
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
mod frame;
mod hash;
mod helpers;
mod inspect;
mod lights;
mod material;
mod post_fx;
mod prepared_mesh;
mod reflection_probe;
mod scene;
mod surface_field;
#[cfg(test)]
mod tests;

pub use self::assets::{
    LightmapUvData, MAX_FRAME_TEXTURE_BYTES, MAX_FRAME_TEXTURES, MAX_REGISTERED_TEXTURE_BYTES,
    MAX_TEXTURE_BUDGET_LARGEST_KEYS, MAX_TEXTURE_BUDGET_MISSING_KEYS, MAX_TEXTURE_BYTES,
    MAX_TEXTURE_DIMENSION, MAX_TEXTURES, MAX_UV_MAGNITUDE, SkinInfluenceData, SkinPaletteData,
    TextureBudget, TextureBudgetEntry, TextureColorSpace, TextureData,
};
pub use self::camera::{Camera, Environment};
pub use self::frame::{
    CustomMeshBudget, CustomMeshTrim, Frame, MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES,
    MAX_PREPARE_WORKERS, MIN_PARALLEL_SKIN_VERTICES, OwnedPreparedFrame, PreparedFrame,
    PreparedSkinStats, ProjectedInstance,
};
pub use self::lights::{
    AreaLight, DirectionalLight, DirectionalLightFilter, DirectionalLightFilterProjection,
    DirectionalShadowBias, DirectionalShadowCascadeConfig, MIN_LIGHT_FILTER_AREA,
    MIN_LIGHT_FILTER_COS, PointLight,
};
pub use self::material::{
    ContactShadingConfig, MAX_TRANSMISSION_ATTENUATION_DISTANCE, MAX_TRANSMISSION_IOR,
    MAX_TRANSMISSION_THICKNESS, MIN_TRANSMISSION_ATTENUATION_DISTANCE, Material,
    TransmissionConfig, srgb_to_linear_channel,
};
pub use self::post_fx::{
    BloomConfig, ContactAoConfig, DofConfig, LocalFogVolume, MAX_PLANAR_REFLECTION_FILTER_MIPS,
    OccludedHighlightConfig, OutlineConfig, PlanarReflectionConfig, PostFxConfig, SpatialAaConfig,
    SsgiConfig, SunShaftsConfig, TonemapMode,
};
pub use self::prepared_mesh::PreparedMesh;
pub use self::reflection_probe::{
    CUBE_FACE_BASES, MAX_REFLECTION_PROBE_BYTES, MAX_REFLECTION_PROBE_FACE_SIZE,
    MAX_REFLECTION_PROBE_INTENSITY, MAX_REFLECTION_PROBE_MIPS, MAX_REFLECTION_PROBE_SIZE,
    MIN_REFLECTION_PROBE_FACE_SIZE, MIN_REFLECTION_PROBE_MIP_SIZE, MIN_REFLECTION_PROBE_SIZE,
    ReflectionProbeBakeSpec, ReflectionProbeConfig, ReflectionProbeData, cube_face_cameras,
    f16_bits_to_f32, f32_to_f16_nonneg_bits, octahedral_decode, octahedral_encode,
    octahedral_wrap_texel,
};
pub use self::scene::{DiffuseIrradianceL1, Instance, Primitive};
pub use self::surface_field::{MIN_SURFACE_FIELD_AREA, SurfaceFieldConfig, SurfaceFieldProjection};
