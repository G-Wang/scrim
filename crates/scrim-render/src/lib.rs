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
//!   match bit-for-bit across `x86_64` and `arm64`.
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
//! - [`invariants`]: Machine-checkable [`VisualCheck`] suite (`NotBlank`,
//!   `MotionDetected`, `SubjectVisible`, `Grounded`, `NoAabbOverlap`) that fails
//!   loudly on 0 samples or 0 matched entities.

#![forbid(unsafe_code)]

#[cfg(feature = "cli")]
pub mod cli;
pub mod image;
pub mod invariants;
pub mod ir;
pub mod mesh;
#[cfg(feature = "gpu")]
pub mod renderer;

#[cfg(feature = "cli")]
#[doc(hidden)]
pub use scrim as __scrim;

#[cfg(all(feature = "cli", feature = "gpu"))]
pub use cli::run_clip;
#[cfg(feature = "cli")]
pub use cli::{
    MAX_CLIP_BUFFER_BYTES, MAX_CLIP_FRAMES, parse_visual_check, run_img_diff, run_inspect,
};
pub use image::{
    ContactTile, ImageDiff, ImageMetrics, MAX_DECODE_BYTES, MAX_IMAGE_DIMENSION,
    MAX_PNG_FILE_BYTES, RenderedImage, contact_sheet, contact_sheet_dimensions,
};
pub use invariants::{
    FrameSample, VisualCheck, VisualCheckResult, all_passed, evaluate_clip_checks,
    evaluate_frame_checks,
};
pub use ir::{
    Camera, DirectionalLight, Environment, ExtractFn, Frame, Instance, MAX_CUSTOM_MESHES,
    MAX_INSTANCES, MAX_POINT_LIGHTS, MAX_PRIMITIVE_DETAIL, Material, PointLight, Primitive,
    ProjectedInstance, SceneExtractor, render_err, srgb_to_linear_channel,
};
pub use mesh::{
    Aabb, MAX_INDICES_PER_MESH, MAX_VERTICES_PER_MESH, MeshData, Vertex, build_capsule, build_cube,
    build_cylinder, build_plane, build_sphere, generate_primitive, primitive_local_aabb,
};
#[cfg(feature = "gpu")]
pub use renderer::{
    AdapterSummary, BackendPref, MAX_CACHED_PRIMITIVES, MAX_CUSTOM_MESH_FRAME_BYTES, MAX_DIMENSION,
    MIN_SHADOW_SIZE, RenderConfig, Renderer,
};
