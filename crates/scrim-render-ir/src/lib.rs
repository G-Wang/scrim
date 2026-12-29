//! CPU-only, `wasm32`-clean typed Rust Render IR, deterministic procedural & lofted meshes,
//! CPU linear/DQS skinning, and WGSL surface-shader snippet preflight validation for Scrim.
//!
//! `scrim-render-ir` intentionally has **zero** GPU (`wgpu`/`naga`), windowing, PNG codec, or
//! CLI dependencies so asset importers (`scrim-gltf`), companion kits (`scrim-kit`), WASM
//! viewers, and headless simulation tools can construct, validate, project, inspect, and
//! cross-architecture hash [`Frame`]s without compiling `wgpu`.
//!
//! All public symbols in this crate are re-exported identically from `scrim-render`.

#![forbid(unsafe_code)]

pub mod ir;
pub mod mesh;
pub mod surface_shader;

pub use ir::{
    AreaLight, BloomConfig, Camera, ContactAoConfig, ContactShadingConfig, DiffuseIrradianceL1,
    DirectionalLight, DirectionalShadowBias, DirectionalShadowCascadeConfig, DofConfig,
    Environment, ExtractFn, Frame, Instance, LightmapUvData, LocalFogVolume, MAX_AREA_LIGHTS,
    MAX_CUSTOM_MESHES, MAX_FRAME_LIGHTMAP_UV_BYTES, MAX_FRAME_SKIN_INFLUENCE_BYTES,
    MAX_FRAME_SKIN_MATRICES, MAX_FRAME_TEXTURE_BYTES, MAX_FRAME_TEXTURES, MAX_INSTANCES,
    MAX_LOCAL_FOG_VOLUMES, MAX_PLANAR_REFLECTION_FILTER_MIPS, MAX_POINT_LIGHTS,
    MAX_PRIMITIVE_DETAIL, MAX_REGISTERED_TEXTURE_BYTES, MAX_SHADOWED_POINT_LIGHTS,
    MAX_SKIN_PALETTES, MAX_SUN_SHAFT_STEPS, MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION, MAX_TEXTURES,
    MAX_UV_MAGNITUDE, Material, OccludedHighlightConfig, OutlineConfig, PlanarReflectionConfig,
    PointLight, PostFxConfig, PreparedFrame, PreparedMesh, PreparedSkinStats, Primitive,
    ProjectedInstance, SceneExtractor, SkinInfluenceData, SkinPaletteData, SpatialAaConfig,
    SsgiConfig, SunShaftsConfig, TextureColorSpace, TextureData, TonemapMode, render_err,
    srgb_to_linear_channel,
};
pub use mesh::{
    Aabb, CapsuleCreasePair, LoftOptions, LoftProvenance, LoftSection, LoftVMode, LoftVertexRole,
    LoftVertexSource, MAX_INDICES_PER_MESH, MAX_SKIN_BONES, MAX_TIER_A_CREASE_PAIRS,
    MAX_TIER_A_MUSCLES, MAX_TIER_A_SOFT_PADS, MAX_VERTICES_PER_MESH, MeshData,
    MuscleBellyDeformSpec, SkinInfluence, SoftPadDeformSpec, TierADeformParams, Vertex,
    build_billboard_quad, build_capsule, build_cube, build_cylinder, build_loft,
    build_loft_with_provenance, build_plane, build_sphere, compress_best_four, generate_primitive,
    primitive_local_aabb, skin_vertices_dqs_into, skin_vertices_into, validate_skin_influences,
    validate_skin_palette,
};
pub use surface_shader::{
    MAX_SURFACE_SHADER_BYTES, MAX_SURFACE_SHADERS, SurfaceDiagnosticSpan,
    SurfaceDiagnosticSpanRole, SurfaceShaderData, parse_surface_diagnostic_spans,
};
