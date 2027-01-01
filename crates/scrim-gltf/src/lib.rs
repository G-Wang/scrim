//! Clean-room, `#![forbid(unsafe_code)]`, `wasm32`-clean glTF 2.0 / GLB importer
//! for **Scrim**.
//!
//! # Features & Decoupling
//! - `render` (enabled by default): imports static/skinned `scrim_render_ir::MeshData`,
//!   `scrim_render_ir::SkinInfluenceData` (compressing 5–8 bone influences via
//!   `scrim_render_ir::compress_best_four`), PBR `scrim_render_ir::Material`s, and
//!   bounded PNG `scrim_render_ir::TextureData` via CPU-only `scrim-render-ir`
//!   (re-exported identically from `scrim-render`, with zero GPU/window deps).
//! - `jpeg` (opt-in, implies `render`): adds clean-room, pure-scalar integer ITU-T T.81
//!   `image/jpeg` decoding (8-bit Baseline `SOF0`, Extended Sequential `SOF1`, and
//!   Progressive `SOF2`; 1-channel Grayscale and 3-channel YCbCr/Adobe RGB) with pre-allocation
//!   dimension/byte bounds and bit-exact `x86_64 == arm64 == wasm32` determinism.
//! - `anim` (enabled by default): imports topologically sorted `scrim_anim::Skeleton`s
//!   preserving validated glTF `inverseBindMatrices` and converts `LINEAR`, `STEP`, and
//!   `CUBICSPLINE` animation channels into deterministic `scrim_anim::AnimClip`s.
//! - Narrow `KHR_mesh_quantization` support: enforces glTF 2.0 §3.8
//!   `extensionsRequired ⊆ extensionsUsed` and unconditional core attribute validation across
//!   all feature sets, accepting `"KHR_mesh_quantization"` strictly when listed in both
//!   `extensionsUsed` and `extensionsRequired` and every quantized attribute in the asset is
//!   a `TANGENT` stream (`VEC4`, `normalized = true`, `BYTE (5120)` or `SHORT (5122)`) on
//!   otherwise unquantized core geometry (validating 4-byte alignment, vertex count, finite
//!   XYZ, and exact ±1.0 handedness `w` and logging a bounded [`GltfAsset::warnings`] entry).
//! - Neither `scrim-anim` nor `scrim-render-ir` / `scrim-render` depends on `scrim-gltf` or on each other.
//! - All validation, container, URI, codec, and DoS failures return prescriptive
//!   `E-ASSET` errors.

#![forbid(unsafe_code)]

mod accessor;
#[cfg(feature = "anim")]
mod anim;
mod container;
#[cfg(feature = "render")]
mod geometry;
#[cfg(feature = "jpeg")]
mod jpeg;
mod node_dag;
mod quantization;
mod schema;

use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use scrim_core::Error;

use crate::container::{parse_glb, resolve_buffers};
use crate::node_dag::{build_nodes, build_skins};
use crate::schema::GltfRoot;

/// Maximum glTF/GLB container or total buffer payload size (64 MiB).
pub const MAX_GLTF_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum `buffers[]` entries in a glTF asset.
pub const MAX_BUFFERS: usize = 64;
/// Maximum `bufferViews[]` entries in a glTF asset.
pub const MAX_BUFFER_VIEWS: usize = 4_096;
/// Maximum `accessors[]` entries in a glTF asset.
pub const MAX_ACCESSORS: usize = 8_192;
/// Maximum `meshes[]` entries in a glTF asset.
pub const MAX_MESHES: usize = 1_024;
/// Maximum total mesh primitives across a glTF asset.
pub const MAX_PRIMITIVES: usize = 4_096;
/// Maximum vertices per primitive (matches `scrim-render`).
pub const MAX_VERTICES: usize = 1_000_000;
/// Maximum triangle indices per primitive (matches `scrim-render`).
pub const MAX_INDICES: usize = 3_000_000;
/// Maximum `nodes[]` entries in a glTF asset.
pub const MAX_NODES: usize = 4_096;
/// Maximum hierarchy depth of the node DAG.
pub const MAX_NODE_DEPTH: usize = 128;
/// Maximum `skins[]` entries in a glTF asset.
pub const MAX_SKINS: usize = 64;
/// Maximum joints/bones per skin (matches `scrim-anim` & `scrim-render`).
pub const MAX_JOINTS: usize = 256;
/// Maximum `animations[]` entries in a glTF asset.
pub const MAX_ANIMATIONS: usize = 256;
/// Maximum input keyframes per animation channel (matches `scrim-anim`).
pub const MAX_KEYFRAMES: usize = 8_192;
/// Maximum total decoded keyframes across all animations and channels in a single glTF asset
/// (~20 MiB worst-case retained `Keyframe<Quat>` storage, preventing aliased-sampler OOM across clips).
pub const MAX_TOTAL_ANIM_KEYFRAMES: usize = 1_048_576;
/// Maximum textures / images per glTF asset (matches `scrim-render`).
pub const MAX_TEXTURES: usize = 256;
/// Maximum width or height of any decoded image (PNG, or JPEG with the `jpeg` feature; matches `scrim-render`).
pub const MAX_IMAGE_DIM: u32 = 4_096;
/// Maximum total decompressed RGBA8 image bytes (64 MiB).
pub const MAX_DECOMPRESSED_IMAGE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum diagnostic warnings retained in [`GltfAsset::warnings`] before a truncation sentinel.
pub(crate) const MAX_WARNINGS: usize = 256;

/// Appends a bounded diagnostic warning to `warnings` (capped at [`MAX_WARNINGS`]).
pub(crate) fn push_warning(warnings: &mut Vec<String>, msg: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(msg);
    } else if warnings.len() == MAX_WARNINGS {
        warnings.push(format!(
            "additional import warnings truncated at MAX_WARNINGS={MAX_WARNINGS}"
        ));
    }
}

/// Constructs a prescriptive `E-ASSET` error.
#[inline]
pub fn asset_err(msg: impl Into<String>) -> Error {
    Error::new("E-ASSET", msg)
}

/// Import options & DoS limits for [`load_glb_bytes`] / [`load_gltf_bytes`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GltfImportConfig {
    /// Maximum total input / buffer byte budget (`1..=MAX_GLTF_BYTES`).
    pub max_bytes: u64,
    /// Deterministic resampling rate (`Hz`) for `CUBICSPLINE` animation intervals (`[1.0, 240.0]`).
    pub cubic_resample_hz: f32,
    /// When `false` (default), rejects materials referencing `texCoord != 0` with `E-ASSET`.
    pub allow_nonzero_texcoord: bool,
    /// Maximum decoded image dimension (`1..=MAX_IMAGE_DIM`).
    pub max_image_dim: u32,
}

impl Default for GltfImportConfig {
    fn default() -> Self {
        Self {
            max_bytes: MAX_GLTF_BYTES,
            cubic_resample_hz: 60.0,
            allow_nonzero_texcoord: false,
            max_image_dim: MAX_IMAGE_DIM,
        }
    }
}

impl GltfImportConfig {
    fn validate(&self) -> Result<(), Error> {
        if self.max_bytes == 0 || self.max_bytes > MAX_GLTF_BYTES {
            return Err(asset_err(format!(
                "GltfImportConfig::max_bytes = {} must be in 1..={MAX_GLTF_BYTES}",
                self.max_bytes
            )));
        }
        if !self.cubic_resample_hz.is_finite()
            || self.cubic_resample_hz < 1.0
            || self.cubic_resample_hz > 240.0
        {
            return Err(asset_err(format!(
                "GltfImportConfig::cubic_resample_hz = {} must be finite in [1.0, 240.0]",
                self.cubic_resample_hz
            )));
        }
        if self.max_image_dim == 0 || self.max_image_dim > MAX_IMAGE_DIM {
            return Err(asset_err(format!(
                "GltfImportConfig::max_image_dim = {} must be in 1..={MAX_IMAGE_DIM}",
                self.max_image_dim
            )));
        }
        Ok(())
    }
}

/// Validated scene-graph node extracted from a glTF 2.0 document.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfNodeInfo {
    pub node_index: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub translation: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub scale: [f32; 3],
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

/// Topologically ordered skeletal skin extracted from glTF 2.0 `skins[]`.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfSkinAsset {
    pub skin_index: usize,
    pub name: String,
    /// glTF node indices ordered strictly topologically (`parent < child`).
    pub joint_nodes: Vec<usize>,
    /// Remaps raw glTF `skin.joints[j]` index to topological bone index (`0..joint_nodes.len()`).
    pub gltf_joint_to_bone: Vec<u16>,
    /// Validated column-major 4×4 inverse bind matrices in topological bone order.
    pub inverse_bind_mats: Vec<[f32; 16]>,
    #[cfg(feature = "anim")]
    pub skeleton: scrim_anim::Skeleton,
}

/// Extracted mesh primitive ready for `scrim_render_ir::Frame` / `scrim_render::Frame`.
#[cfg(feature = "render")]
#[derive(Clone, Debug, PartialEq)]
pub struct GltfPrimitiveAsset {
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub name: String,
    pub mesh: scrim_render_ir::MeshData,
    pub material_index: Option<usize>,
    pub material: scrim_render_ir::Material,
    pub skin_index: Option<usize>,
    pub skin_influences: Option<scrim_render_ir::SkinInfluenceData>,
    /// `true` when vertex joint indices were remapped into topological `GltfSkinAsset` order.
    pub raw_joints_remapped: bool,
}

/// Complete deterministically imported glTF 2.0 / GLB asset.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAsset {
    pub nodes: Vec<GltfNodeInfo>,
    pub default_scene_roots: Vec<usize>,
    pub skins: Vec<GltfSkinAsset>,
    #[cfg(feature = "render")]
    pub materials: Vec<scrim_render_ir::Material>,
    #[cfg(feature = "render")]
    pub textures: BTreeMap<u64, scrim_render_ir::TextureData>,
    #[cfg(feature = "render")]
    pub primitives: Vec<GltfPrimitiveAsset>,
    #[cfg(feature = "anim")]
    pub clips: Vec<scrim_anim::AnimClip>,
    pub warnings: Vec<String>,
}

fn import_parsed(
    json_bytes: &[u8],
    glb_bin: Option<&[u8]>,
    external: &BTreeMap<String, Vec<u8>>,
    config: &GltfImportConfig,
) -> Result<GltfAsset, Error> {
    config.validate()?;
    if (json_bytes.len() as u64) > config.max_bytes {
        return Err(asset_err(format!(
            "glTF JSON size {} exceeds max_bytes={}",
            json_bytes.len(),
            config.max_bytes
        )));
    }
    let doc: GltfRoot = serde_json::from_slice(json_bytes)
        .map_err(|e| asset_err(format!("glTF JSON parse failed: {e}")))?;
    doc.validate_header_and_limits()?;
    import_doc(doc, json_bytes.len() as u64, glb_bin, external, config)
}

fn import_doc(
    doc: GltfRoot,
    json_byte_len: u64,
    glb_bin: Option<&[u8]>,
    external: &BTreeMap<String, Vec<u8>>,
    config: &GltfImportConfig,
) -> Result<GltfAsset, Error> {
    let remaining_after_json = config.max_bytes.saturating_sub(json_byte_len);
    let (buffers, buffer_bytes) = resolve_buffers(&doc, glb_bin, external, remaining_after_json)?;
    #[cfg(feature = "render")]
    let remaining_after_buffers = remaining_after_json.saturating_sub(buffer_bytes);
    #[cfg(not(feature = "render"))]
    let _ = buffer_bytes;

    let mut warnings = Vec::new();
    quantization::validate_mesh_quantization(&doc, &buffers, &mut warnings)?;

    let nodes = build_nodes(&doc)?;
    for (si, scene) in doc.scenes.iter().enumerate() {
        let mut seen = std::collections::BTreeSet::new();
        for &root_node in &scene.nodes {
            if !seen.insert(root_node) {
                return Err(asset_err(format!(
                    "glTF scenes[{si}] lists duplicate root node {root_node}"
                )));
            }
            if nodes[root_node].parent.is_some() {
                return Err(asset_err(format!(
                    "glTF scenes[{si}] lists non-root node {root_node} (already a child of node {:?})",
                    nodes[root_node].parent
                )));
            }
        }
    }
    let skins = build_skins(&doc, &buffers, &nodes)?;

    let default_scene_roots = match doc.scene {
        Some(sc) => doc.scenes[sc].nodes.clone(),
        None if !doc.scenes.is_empty() => doc.scenes[0].nodes.clone(),
        None => nodes
            .iter()
            .filter(|n| n.parent.is_none())
            .map(|n| n.node_index)
            .collect(),
    };

    #[cfg(feature = "render")]
    let (materials, textures, primitives) = geometry::build_geometry_and_materials(
        &doc,
        &buffers,
        external,
        &nodes,
        &skins,
        config,
        remaining_after_buffers,
    )?;

    #[cfg(feature = "anim")]
    let clips = anim::build_animations(&doc, &buffers, &nodes, config, &mut warnings)?;

    Ok(GltfAsset {
        nodes,
        default_scene_roots,
        skins,
        #[cfg(feature = "render")]
        materials,
        #[cfg(feature = "render")]
        textures,
        #[cfg(feature = "render")]
        primitives,
        #[cfg(feature = "anim")]
        clips,
        warnings,
    })
}

/// Imports a self-contained binary glTF 2.0 (`.glb`) payload from memory (`wasm32`-clean).
pub fn load_glb_bytes(bytes: &[u8], config: &GltfImportConfig) -> Result<GltfAsset, Error> {
    config.validate()?;
    let chunks = parse_glb(bytes, config.max_bytes)?;
    let empty = BTreeMap::new();
    import_parsed(chunks.json, chunks.bin, &empty, config)
}

/// Imports a JSON glTF 2.0 (`.gltf`) payload from memory along with caller-provided
/// external buffer/image URI payloads (`wasm32`-clean).
pub fn load_gltf_bytes(
    json_bytes: &[u8],
    external_buffers: &BTreeMap<String, Vec<u8>>,
    config: &GltfImportConfig,
) -> Result<GltfAsset, Error> {
    import_parsed(json_bytes, None, external_buffers, config)
}

/// Loads a `.glb` file from disk with bounded reads and symlink rejection.
#[cfg(not(target_family = "wasm"))]
pub fn load_glb_file(path: &Path, config: &GltfImportConfig) -> Result<GltfAsset, Error> {
    config.validate()?;
    let bytes = container::read_file_bounded_no_symlink(path, config.max_bytes)?;
    load_glb_bytes(&bytes, config)
}

/// Loads a `.gltf` JSON file and any referenced relative external `.bin`/`.png` files
/// confined strictly within the `.gltf` file's parent directory (rejecting symlinks and
/// `..` / absolute path traversals).
#[cfg(not(target_family = "wasm"))]
pub fn load_gltf_file(path: &Path, config: &GltfImportConfig) -> Result<GltfAsset, Error> {
    use std::collections::BTreeSet;
    use std::fs;

    config.validate()?;
    let json_bytes = container::read_file_bounded_no_symlink(path, config.max_bytes)?;
    let doc: GltfRoot = serde_json::from_slice(&json_bytes)
        .map_err(|e| asset_err(format!("glTF JSON parse failed: {e}")))?;
    doc.validate_header_and_limits()?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base_canon = fs::canonicalize(parent).map_err(|e| {
        asset_err(format!(
            "failed to canonicalize asset base directory `{}`: {e}",
            parent.display()
        ))
    })?;

    let mut needed_uris = BTreeSet::new();
    for buf in &doc.buffers {
        if let Some(ref uri) = buf.uri
            && !uri.starts_with("data:")
        {
            needed_uris.insert(uri.clone());
        }
    }
    for img in &doc.images {
        if let Some(ref uri) = img.uri
            && !uri.starts_with("data:")
        {
            needed_uris.insert(uri.clone());
        }
    }

    let mut external = BTreeMap::new();
    let mut total_ext = json_bytes.len() as u64;
    for uri in needed_uris {
        let remaining = config.max_bytes.saturating_sub(total_ext);
        if remaining == 0 {
            return Err(asset_err(format!(
                "loading external resource `{uri}` would exceed max_bytes={}",
                config.max_bytes
            )));
        }
        let data = container::load_external_uri_confined(&base_canon, &uri, remaining)?;
        total_ext = total_ext
            .checked_add(data.len() as u64)
            .ok_or_else(|| asset_err("external resource byte total overflow"))?;
        if total_ext > config.max_bytes {
            return Err(asset_err(format!(
                "total glTF external asset size ({total_ext}) exceeds max_bytes={}",
                config.max_bytes
            )));
        }
        external.insert(uri, data);
    }

    import_doc(doc, json_bytes.len() as u64, None, &external, config)
}
