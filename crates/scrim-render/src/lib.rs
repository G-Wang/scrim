//! Headless, agent-first 3D PBR rendering, Render IR, procedural geometry,
//! contact sheets, and visual frame invariants for **Scrim**.
//!
//! # Architecture
//!
//! - [`ir`]: Strongly-typed Rust Render IR (`Frame`, `Camera`, `Environment`,
//!   `DirectionalLight`, `PointLight`, `Material`, `Primitive`, `Instance`),
//!   read-only `Sim -> Frame` extraction (`ExtractFn` / `SceneExtractor`),
//!   cross-architecture bit-exact [`Frame::ir_hash`], and on-demand JSON
//!   inspection ([`Frame::to_inspect_json`]).
//! - [`mesh`]: Deterministic procedural 3D meshes (`Cube`, `Sphere`, `Cylinder`,
//!   `Capsule`, `Plane`) computed via `scrim-math::dmath` so vertices and AABBs
//!   match bit-for-bit across `x86_64` and `arm64`. Use [`build_loft`] to skin
//!   matching profile rings with optional creases and flat caps.
//! - `renderer` (enabled by default feature `gpu`): Offscreen and host-target
//!   `wgpu` PBR + 3x3 PCF shadow + sky/fog renderer with zero window/display
//!   server requirements and zero process-wide mutable globals. A host with
//!   its own device uses `Renderer::from_device` and `Renderer::render_to_view`
//!   for direct presentation. It supplies the default surface texture view and
//!   physical pixel size each frame, skips minimized (zero-sized) windows,
//!   and presents afterwards. `Renderer::render` remains a synchronous capture.
//! - [`image`]: Tightly-packed RGBA8 [`RenderedImage`], pure-Rust PNG I/O,
//!   [`ImageMetrics`], [`ImageDiff`], diff heatmaps, and labeled [`contact_sheet`]
//!   composition with a built-in 5x7 ASCII bitmap font.
//! - [`multiview`]: Resolve a selection and its cameras on the CPU, then use
//!   `MultiviewCapture` (feature `gpu`) for a synchronized sheet with
//!   per-tile IR and pixel hashes. Each sample borrows one shared frame.
//! - [`invariants`]: Machine-checkable [`VisualCheck`] suite (`NotBlank`,
//!   `MotionDetected`, `SubjectVisible`, `Grounded`, `NoAabbOverlap`) that fails
//!   loudly on 0 samples or 0 matched entities.
//!
//! # PBR textures and alpha-cutout shadows
//!
//! Decode files in the game. Create a [`TextureData`] once from tightly-packed
//! RGBA8 pixels — [`TextureData::from_rgba_srgb`] for color maps (`base_color_texture`,
//! `emissive_texture`) or [`TextureData::from_rgba_linear`] for data maps
//! (`normal_texture`, `metallic_roughness_texture`) — and clone it into
//! [`Frame::textures`] by a stable numeric key. Cloning shares pixels. The
//! renderer binds only referenced keys and replaces an upload when dimensions,
//! color space, mipmap flag, or pixel content change.
//!
//! ```
//! use scrim_render::{Frame, Material, TextureData};
//! let mut frame = Frame::default();
//! frame.textures.insert(42,TextureData::from_rgba_srgb(1,1,[176,131,97,255]).unwrap());
//! let wood=Material::matte(1.,1.,1.,0.7).with_base_color_texture(42, [3.,1.], [0.;2]);
//! ```
//!
//! Channel conventions follow glTF 2.0:
//! - `base_color_texture` (sRGB): RGB multiplies linear `albedo`, alpha multiplies opacity.
//! - `normal_texture` (Linear): tangent-space RGB (`+X` right / `+∇U`, `+Y` up / `-∇V`, `+Z` out) scaled by `normal_scale`.
//! - `metallic_roughness_texture` (Linear): `G` multiplies `roughness`, `B` multiplies `metallic`.
//! - `emissive_texture` (sRGB): RGB multiplies linear `emissive` (set non-zero `emissive` to glow).
//! - `alpha_cutoff: Some(c)`: alpha-tested (`alpha < c` discarded) opaque pass + cutout shadow pass; overrides alpha blending.
//!
//! Without `alpha_cutoff`, even a single non-opaque pixel in `base_color_texture`
//! routes the instance through sorted blending without shadow casting or depth writes.
//! Sampling is bilinear (or isotropic trilinear when a [`TextureData`] opts in via
//! [`TextureData::with_mips`]`(true)`) with repeat addressing. When `with_mips(true)`
//! is enabled, the renderer deterministically generates a full CPU mip chain down to
//! `1×1` using an exact NPOT polyphase separable box filter (premultiplied linear light
//! for `Srgb`, per-channel independent for `Linear`), budgets full
//! [`TextureData::resident_byte_size`] against [`MAX_REGISTERED_TEXTURE_BYTES`] /
//! [`MAX_FRAME_TEXTURE_BYTES`], and filters implicit-derivative material slots
//! (`base_color`, `normal`, `metallic_roughness`, `emissive`, plus cutout shadow /
//! occluded-highlight `base_color`); explicit-LOD `0.0` slots (`micro_detail`,
//! `lightmap`, `sun.light_filter`, `surface_field`) remain mip-0-only (enabling
//! `with_mips(true)` on them or on unreferenced textures still charges full
//! `resident_byte_size()` and uploads the full chain when referenced), anisotropy stays
//! isotropic (`1×`), and alpha-coverage preservation for `alpha_cutoff` cutouts and
//! Toksvig/renormalized normal mips are not performed. The first row maps to V=0,
//! which runs along the *bottom* of a cube side. To stand an upright image
//! there use scale `[1., -1.]`, offset `[0., 1.]`. The scale and offset apply
//! before wrapping. Each component and each textured input UV is bounded by
//! [`MAX_UV_MAGNITUDE`].
//!
//! Existing constructors and serialized frames default to neutral fallbacks,
//! unchanged UVs and an empty registry. When migrating exhaustive `Frame` or
//! `Material` literals, add `..Default::default()` or spell out the new fields.
//!
//! # Highlight an actor behind a blocker
//!
//! ```
//! use scrim_render::{Frame, OccludedHighlightConfig};
//! let mut frame = Frame::default();
//! frame.occluded_highlight = Some(OccludedHighlightConfig {
//!     ids: vec![7], color: [0.9, 0.55, 0.1], opacity: 0.35, depth_threshold: 0.02,
//! });
//! frame.validate()?;
//! # Ok::<(), scrim_core::Error>(())
//! ```
//!
//! Selection happens after multiview isolation. Repeated IDs select every
//! part. The nearest selected opaque or cutout surface is tinted only when
//! an opaque blocker is closer by more than the threshold, in view metres.
//! This preserves visible parts of the selected group. Blended surfaces do
//! not participate in either depth test. The cue composites after post-FX.
//! No match, zero opacity and `None` skip both passes. Depth targets and
//! pipelines are created on demand and kept for reuse. One extra 32-bit
//! depth target holds the selection. SDR upgrades its existing scene depth
//! to a sampleable target on first use.
//!
//! # Opt-in linear HDR & post-FX (`Frame::post_fx`)
//!
//! With post-FX and occluded highlights disabled, the renderer executes its
//! zero-overhead single-pass path with zero extra VRAM or passes. Setting
//! `frame.post_fx.hdr_pipeline = true` (check `Renderer::hdr_supported()`) lazily
//! allocates a linear `Rgba16Float` scene color target and sampleable `Depth32Float`
//! depth target shared identically across `render()`, `render_to_view()`, and
//! `MultiviewCapture` (with zero raised WebGPU `required_limits`), unlocking:
//! - Multi-level Jimenez 13-tap / 3×3 tent bloom (`BloomConfig`: `threshold`, `soft_knee`, `intensity`, `mip_levels 1..=5`, `spread`),
//! - Post-pass reconstructed Euclidean `depth_fog` (excluding the sky dome),
//! - Depth-discontinuity silhouette outlines (`OutlineConfig`), and
//! - `exposure` + selectable tone mapping (`TonemapMode::{Aces, Reinhard, AgX}`) with single sRGB encoding.
//!
//! # Opt-in bounded surface shaders (`Frame::surface_shaders`)
//!
//! For rapid procedural material iteration without shipping shader bloat or exposing raw
//! `wgpu` pipelines, register up to [`MAX_SURFACE_SHADERS`] bounded WGSL snippets
//! (each up to [`MAX_SURFACE_SHADER_BYTES`], aggregate up to [`MAX_REGISTERED_SURFACE_SHADER_BYTES`])
//! in [`Frame::surface_shaders`] via [`SurfaceShaderData::new`] and attach up to
//! [`MAX_FRAME_SURFACE_SHADERS`] distinct referenced hooks per frame with
//! [`Material::with_surface_shader`] (keeping `Material: Copy` and instanced draw coalescing
//! across distinct `surface_params`). Inspect live capacity anytime via
//! [`Frame::surface_shader_budget`] (`SurfaceShaderBudget`) and explicitly trim unreferenced
//! keys before serialization or hashing via [`Frame::retain_referenced_surface_shaders`]
//! (never pruned silently):
//!
//! ```
//! use scrim_render::{Frame, Material, SurfaceShaderData};
//! let mut frame = Frame::default();
//! frame.surface_shaders.insert(
//!     1,
//!     SurfaceShaderData::new(
//!         "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { \
//!             var out = surface_output_from_input(in); \
//!             let s = step(0.5, fract(in.uv.x * in.params[0].x)); \
//!             out.albedo = mix(in.base_albedo, vec3<f32>(0.9, 0.2, 0.1), s); \
//!             return out; \
//!         }",
//!     )?,
//! );
//! let mat = Material::matte(0.2, 0.3, 0.4, 0.5)
//!     .with_surface_shader(1, [[8.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
//! assert_eq!(mat.surface_shader, Some(1));
//! # Ok::<(), scrim_core::Error>(())
//! ```
//!
//! Snippets implement a single pure `fn eval_surface(in: SurfaceInput) -> SurfaceOutput`
//! (plus optional private pure helpers) evaluated before any `discard` so screen-space
//! derivatives (`fwidth`, `dpdx`, `dpdy`) work cleanly under strict WGSL uniformity.
//! Outputs are sanitized (`albedo`, `roughness`, `metallic`, `emissive`, `normal_offset`,
//! `alpha`) and fed back into Scrim's full PBR lighting, shadows, LTC area lights, planar
//! reflections, skinning, billboards, and HDR post-FX pipeline. `eval_surface` runs in the
//! main color pass, planar-reflection pass, `Renderer::bake_reflection_probe`, and
//! `Renderer::pick_visible_instance*` (`fs_pick`, opaque/alpha-cutout only); directional/point
//! shadow maps and occluded-highlight silhouettes test `alpha_cutoff` against base
//! `albedo[3] * base_color_texture.a` (set `cast_shadow = false` for procedural dissolve
//! effects). Unreferenced registered entries incur zero WGSL compilation or pipeline overhead;
//! call `Renderer::warm_passes` (or `warm_passes_for_size` / `*_prepared`) before frame 0 to
//! pre-build built-in HDR/post-FX, refraction, planar-reflection, shadow-atlas, skinning, SDR
//! `transparent_background`, and `occluded_highlight` pipelines/targets, and pair
//! with `Renderer::warm_surface_shaders` (or `warm_surface_shaders_prepared`) to
//! pre-compile custom `SurfaceShader` variants. Inspect live per-frame setup and
//! compile activity via `FrameRenderStats::{pass_setup, surface_shader_module_misses,
//! surface_shader_pipeline_misses}`, `Renderer::last_surface_shader_misses()` (exact missed
//! `(shader_key, shader_hash, target, blend, skinned, reflection_cw, sample_count,
//! module_compiled)` variants bounded to `MAX_SURFACE_SHADER_MISS_DIAGNOSTICS`), and
//! `CpuTimingBreakdown::{pass_setup_ms, surface_shader_compile_ms, pass_setup_breakdown}`.
//! Frames with empty `surface_shaders` preserve `Frame::ir_hash` bit-for-bit.

#![forbid(unsafe_code)]

pub mod backend;
#[cfg(feature = "cli")]
pub mod cli;
pub mod image;
pub mod invariants;
pub mod ltc_lut;
pub mod multiview;
#[cfg(feature = "gpu")]
pub mod renderer;
pub mod sss_lut;

pub use scrim_render_ir::{ir, mesh, surface_shader};

#[cfg(feature = "cli")]
#[doc(hidden)]
pub use scrim as __scrim;

pub use backend::{FrameRenderer, RendererBackendKind};
#[cfg(all(feature = "cli", feature = "gpu"))]
pub use cli::run_clip;
#[cfg(feature = "cli")]
pub use cli::{parse_visual_check, run_img_diff, run_inspect};
pub use image::{
    ContactTile, DiffRegion, ImageDiff, ImageMetrics, MAX_DECODE_BYTES, MAX_IMAGE_DIMENSION,
    MAX_PNG_FILE_BYTES, RenderedImage, contact_sheet, contact_sheet_dimensions,
};
pub use invariants::{
    FrameSample, VisualCheck, VisualCheckResult, all_passed, evaluate_clip_checks,
    evaluate_frame_checks,
};
pub use ir::{
    AreaLight, BloomConfig, CUBE_FACE_BASES, Camera, ContactAoConfig, ContactShadingConfig,
    CustomMeshBudget, CustomMeshTrim, DiffuseIrradianceL1, DirectionalLight,
    DirectionalLightFilter, DirectionalLightFilterProjection, DirectionalShadowBias,
    DirectionalShadowCascadeConfig, DofConfig, Environment, ExtractFn, Frame, Instance,
    LightmapUvData, LocalFogVolume, MAX_AREA_LIGHTS, MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES,
    MAX_CUSTOM_MESHES, MAX_FRAME_LIGHTMAP_UV_BYTES, MAX_FRAME_SKIN_INFLUENCE_BYTES,
    MAX_FRAME_SKIN_MATRICES, MAX_FRAME_TEXTURE_BYTES, MAX_FRAME_TEXTURES, MAX_INSTANCES,
    MAX_LOCAL_FOG_VOLUMES, MAX_PLANAR_REFLECTION_FILTER_MIPS, MAX_POINT_LIGHTS,
    MAX_PREPARE_WORKERS, MAX_PRIMITIVE_DETAIL, MAX_REFLECTION_PROBE_BYTES,
    MAX_REFLECTION_PROBE_FACE_SIZE, MAX_REFLECTION_PROBE_INTENSITY, MAX_REFLECTION_PROBE_MIPS,
    MAX_REFLECTION_PROBE_SIZE, MAX_REGISTERED_TEXTURE_BYTES, MAX_SHADOWED_POINT_LIGHTS,
    MAX_SKIN_PALETTES, MAX_SUN_SHAFT_STEPS, MAX_TEXTURE_BUDGET_LARGEST_KEYS,
    MAX_TEXTURE_BUDGET_MISSING_KEYS, MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION, MAX_TEXTURES,
    MAX_TRANSMISSION_ATTENUATION_DISTANCE, MAX_TRANSMISSION_IOR, MAX_TRANSMISSION_THICKNESS,
    MAX_UV_MAGNITUDE, MIN_LIGHT_FILTER_AREA, MIN_LIGHT_FILTER_COS, MIN_PARALLEL_SKIN_VERTICES,
    MIN_REFLECTION_PROBE_FACE_SIZE, MIN_REFLECTION_PROBE_MIP_SIZE, MIN_REFLECTION_PROBE_SIZE,
    MIN_SURFACE_FIELD_AREA, MIN_TRANSMISSION_ATTENUATION_DISTANCE, Material,
    OccludedHighlightConfig, OutlineConfig, OwnedPreparedFrame, PlanarReflectionConfig, PointLight,
    PostFxConfig, PreparedFrame, PreparedMesh, PreparedSkinStats, Primitive, ProjectedInstance,
    ReflectionProbeBakeSpec, ReflectionProbeConfig, ReflectionProbeData, SceneExtractor,
    SkinInfluenceData, SkinPaletteData, SpatialAaConfig, SsgiConfig, SunShaftsConfig,
    SurfaceFieldConfig, SurfaceFieldProjection, TextureBudget, TextureBudgetEntry,
    TextureColorSpace, TextureData, TonemapMode, TransmissionConfig, cube_face_cameras,
    f16_bits_to_f32, f32_to_f16_nonneg_bits, octahedral_decode, octahedral_encode,
    octahedral_wrap_texel, render_err, srgb_to_linear_channel,
};
pub use ltc_lut::{
    LTC_LUT_BAND_HEIGHT, LTC_LUT_BYTES, LTC_LUT_HEIGHT, LTC_LUT_WIDTH, build_ltc_lut_rgba16f,
    eval_ltc_params, eval_ltc_uv, ltc_lut_hash,
};
pub use mesh::{
    Aabb, CapsuleCreasePair, LoftCapMode, LoftOptions, LoftProvenance, LoftSection, LoftVMode,
    LoftVertexRole, LoftVertexSource, MAX_EAR_CLIP_RING_POINTS, MAX_INDICES_PER_MESH,
    MAX_SKIN_BONES, MAX_TIER_A_CREASE_PAIRS, MAX_TIER_A_MUSCLES, MAX_TIER_A_SOFT_PADS,
    MAX_VERTICES_PER_MESH, MeshData, MuscleBellyDeformSpec, SkinInfluence, SoftPadDeformSpec,
    TierADeformParams, Vertex, build_billboard_quad, build_capsule, build_cube, build_cylinder,
    build_loft, build_loft_with_provenance, build_plane, build_sphere, compress_best_four,
    generate_primitive, primitive_local_aabb, skin_vertices_dqs_into, skin_vertices_into,
    validate_skin_influences, validate_skin_palette,
};
pub use multiview::{
    InstanceSelection, MAX_CLIP_BUFFER_BYTES, MAX_CLIP_FRAMES, MultiviewConfig, ResolvedViews,
    ViewCamera, ViewSpec,
};
#[cfg(feature = "gpu")]
pub use multiview::{MultiviewCapture, MultiviewOutput, ViewMetadata};
#[cfg(feature = "gpu")]
pub use renderer::{
    AdapterSummary, BackendPref, BuiltInPassSetupCounts, BuiltInPassSetupTimings,
    CpuTimingBreakdown, FramePacer, FrameRenderStats, FrameRenderingTelemetry, FrameTimingReport,
    GpuPassTiming, GpuTimingReport, GpuTimingStatus, MAX_CACHED_CUSTOM_MESHES,
    MAX_CACHED_PRIMITIVES, MAX_CACHED_TEXTURES, MAX_CUSTOM_MESH_CACHE_BYTES,
    MAX_CUSTOM_MESH_FRAME_BYTES, MAX_DIMENSION, MAX_IN_FLIGHT_FRAMES,
    MAX_SURFACE_SHADER_CACHE_MODULES, MAX_SURFACE_SHADER_CACHE_PIPELINES,
    MAX_SURFACE_SHADER_MISS_DIAGNOSTICS, MAX_TEXTURE_CACHE_BYTES, MIN_SHADOW_SIZE, PassWarmStats,
    PixelHit, RenderConfig, Renderer, SunShadowSplitDiagnostics, SurfaceShaderBlend,
    SurfaceShaderMissReport, SurfaceShaderPipelineMiss, SurfaceShaderTarget,
    SurfaceShaderWarmStats, ViewRenderStats, ViewShadowDiagnostics,
};
pub use sss_lut::{
    SSS_LUT_BYTES, SSS_LUT_HEIGHT, SSS_LUT_WIDTH, build_sss_lut_rgba16f, eval_sss_delta,
    f32_to_f16_bits, sss_lut_hash,
};
pub use surface_shader::{
    MAX_FRAME_SURFACE_SHADERS, MAX_REGISTERED_SURFACE_SHADER_BYTES, MAX_SURFACE_SHADER_BYTES,
    MAX_SURFACE_SHADERS, SurfaceDiagnosticSpan, SurfaceDiagnosticSpanRole, SurfaceShaderBudget,
    SurfaceShaderData, parse_surface_diagnostic_spans,
};
