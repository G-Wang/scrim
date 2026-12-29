//! Minimal clean-room glTF 2.0 JSON schema structures and DoS-bounded validation.

// Schema fields are always deserialized for full glTF 2.0 validation even when
// optional `anim` or `render` conversion features are disabled.
#![allow(dead_code)]

use std::collections::BTreeMap;

use scrim_core::Error;
use serde::Deserialize;

use crate::{
    MAX_ACCESSORS, MAX_ANIMATIONS, MAX_BUFFER_VIEWS, MAX_BUFFERS, MAX_JOINTS, MAX_MESHES,
    MAX_NODES, MAX_PRIMITIVES, MAX_SKINS, MAX_TEXTURES, asset_err,
};

pub(crate) const KHR_MESH_QUANTIZATION: &str = "KHR_mesh_quantization";

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GltfRoot {
    pub asset: AssetDoc,
    #[serde(default)]
    pub extensions_used: Vec<String>,
    #[serde(default)]
    pub extensions_required: Vec<String>,
    #[serde(default)]
    pub scene: Option<usize>,
    #[serde(default)]
    pub scenes: Vec<SceneDoc>,
    #[serde(default)]
    pub nodes: Vec<NodeDoc>,
    #[serde(default)]
    pub buffers: Vec<BufferDoc>,
    #[serde(default)]
    pub buffer_views: Vec<BufferViewDoc>,
    #[serde(default)]
    pub accessors: Vec<AccessorDoc>,
    #[serde(default)]
    pub meshes: Vec<MeshDoc>,
    #[serde(default)]
    pub materials: Vec<MaterialDoc>,
    #[serde(default)]
    pub textures: Vec<TextureDoc>,
    #[serde(default)]
    pub images: Vec<ImageDoc>,
    #[serde(default)]
    pub skins: Vec<SkinDoc>,
    #[serde(default)]
    pub animations: Vec<AnimationDoc>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AssetDoc {
    pub version: String,
    #[serde(default)]
    pub min_version: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SceneDoc {
    #[serde(default)]
    pub nodes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NodeDoc {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub children: Vec<usize>,
    #[serde(default)]
    pub matrix: Option<[f32; 16]>,
    #[serde(default)]
    pub translation: Option<[f32; 3]>,
    #[serde(default)]
    pub rotation: Option<[f32; 4]>,
    #[serde(default)]
    pub scale: Option<[f32; 3]>,
    #[serde(default)]
    pub mesh: Option<usize>,
    #[serde(default)]
    pub skin: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BufferDoc {
    #[serde(default)]
    pub uri: Option<String>,
    pub byte_length: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BufferViewDoc {
    pub buffer: usize,
    #[serde(default)]
    pub byte_offset: usize,
    pub byte_length: usize,
    #[serde(default)]
    pub byte_stride: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AccessorDoc {
    #[serde(default)]
    pub buffer_view: Option<usize>,
    #[serde(default)]
    pub byte_offset: usize,
    pub component_type: u32,
    #[serde(default)]
    pub normalized: bool,
    pub count: usize,
    #[serde(rename = "type")]
    pub accessor_type: String,
    #[serde(default)]
    pub sparse: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct MeshDoc {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub primitives: Vec<PrimitiveDoc>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PrimitiveDoc {
    #[serde(default)]
    pub attributes: BTreeMap<String, usize>,
    #[serde(default)]
    pub indices: Option<usize>,
    #[serde(default)]
    pub material: Option<usize>,
    #[serde(default)]
    pub mode: Option<u32>,
    #[serde(default)]
    pub targets: Vec<BTreeMap<String, usize>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct MaterialDoc {
    #[serde(default)]
    pub pbr_metallic_roughness: Option<PbrMetallicRoughnessDoc>,
    #[serde(default)]
    pub normal_texture: Option<NormalTextureInfoDoc>,
    #[serde(default)]
    pub emissive_texture: Option<TextureInfoDoc>,
    #[serde(default)]
    pub emissive_factor: Option<[f32; 3]>,
    #[serde(default)]
    pub alpha_mode: Option<String>,
    #[serde(default)]
    pub alpha_cutoff: Option<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PbrMetallicRoughnessDoc {
    #[serde(default)]
    pub base_color_factor: Option<[f32; 4]>,
    #[serde(default)]
    pub base_color_texture: Option<TextureInfoDoc>,
    #[serde(default)]
    pub metallic_factor: Option<f32>,
    #[serde(default)]
    pub roughness_factor: Option<f32>,
    #[serde(default)]
    pub metallic_roughness_texture: Option<TextureInfoDoc>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct TextureInfoDoc {
    pub index: usize,
    #[serde(default)]
    pub tex_coord: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NormalTextureInfoDoc {
    pub index: usize,
    #[serde(default)]
    pub tex_coord: usize,
    #[serde(default)]
    pub scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct TextureDoc {
    #[serde(default)]
    pub source: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ImageDoc {
    #[serde(default)]
    pub uri: Option<String>,
    #[serde(default)]
    pub mime_type: Option<String>,
    #[serde(default)]
    pub buffer_view: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SkinDoc {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub inverse_bind_matrices: Option<usize>,
    #[serde(default)]
    pub skeleton: Option<usize>,
    #[serde(default)]
    pub joints: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnimationDoc {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub channels: Vec<AnimationChannelDoc>,
    #[serde(default)]
    pub samplers: Vec<AnimationSamplerDoc>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnimationChannelDoc {
    pub sampler: usize,
    pub target: AnimationTargetDoc,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnimationTargetDoc {
    #[serde(default)]
    pub node: Option<usize>,
    pub path: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnimationSamplerDoc {
    pub input: usize,
    #[serde(default)]
    pub interpolation: Option<String>,
    pub output: usize,
}

impl GltfRoot {
    /// Validates glTF version, unsupported required extensions, and top-level DoS caps.
    pub(crate) fn validate_header_and_limits(&self) -> Result<(), Error> {
        if self.asset.version != "2.0" {
            return Err(asset_err(format!(
                "unsupported glTF asset.version `{}` (only \"2.0\" is supported)",
                self.asset.version
            )));
        }
        if let Some(ref min_v) = self.asset.min_version
            && min_v != "2.0"
        {
            return Err(asset_err(format!(
                "unsupported glTF asset.minVersion `{min_v}` (only \"2.0\" is supported)"
            )));
        }
        const MAX_EXTENSIONS: usize = 64;
        if self.extensions_used.len() > MAX_EXTENSIONS {
            return Err(asset_err(format!(
                "glTF extensionsUsed count {} exceeds maximum {MAX_EXTENSIONS}",
                self.extensions_used.len()
            )));
        }
        if self.extensions_required.len() > MAX_EXTENSIONS {
            return Err(asset_err(format!(
                "glTF extensionsRequired count {} exceeds maximum {MAX_EXTENSIONS}",
                self.extensions_required.len()
            )));
        }
        let unsupported_required: Vec<&str> = self
            .extensions_required
            .iter()
            .map(String::as_str)
            .filter(|ext| *ext != KHR_MESH_QUANTIZATION)
            .collect();
        if !unsupported_required.is_empty() {
            return Err(asset_err(format!(
                "unsupported glTF extensionsRequired: {unsupported_required:?} (only `{KHR_MESH_QUANTIZATION}` for quantized `TANGENT` on unquantized geometry is supported)"
            )));
        }
        let mut used_set = std::collections::BTreeSet::new();
        for ext in &self.extensions_used {
            if ext.is_empty() {
                return Err(asset_err(
                    "glTF extensionsUsed must not contain empty extension names",
                ));
            }
            if !used_set.insert(ext.as_str()) {
                return Err(asset_err(format!(
                    "glTF extensionsUsed contains duplicate entry `{ext}`"
                )));
            }
        }
        let mut req_set = std::collections::BTreeSet::new();
        for ext in &self.extensions_required {
            if !req_set.insert(ext.as_str()) {
                return Err(asset_err(format!(
                    "glTF extensionsRequired contains duplicate entry `{ext}`"
                )));
            }
            if !used_set.contains(ext.as_str()) {
                return Err(asset_err(format!(
                    "glTF extensionsRequired entry `{ext}` must also be listed in extensionsUsed (glTF 2.0 §3.8)"
                )));
            }
        }
        if self.buffers.len() > MAX_BUFFERS {
            return Err(asset_err(format!(
                "glTF buffer count {} exceeds MAX_BUFFERS={MAX_BUFFERS}",
                self.buffers.len()
            )));
        }
        if self.buffer_views.len() > MAX_BUFFER_VIEWS {
            return Err(asset_err(format!(
                "glTF bufferView count {} exceeds MAX_BUFFER_VIEWS={MAX_BUFFER_VIEWS}",
                self.buffer_views.len()
            )));
        }
        if self.accessors.len() > MAX_ACCESSORS {
            return Err(asset_err(format!(
                "glTF accessor count {} exceeds MAX_ACCESSORS={MAX_ACCESSORS}",
                self.accessors.len()
            )));
        }
        if self.nodes.len() > MAX_NODES {
            return Err(asset_err(format!(
                "glTF node count {} exceeds MAX_NODES={MAX_NODES}",
                self.nodes.len()
            )));
        }
        if self.meshes.len() > MAX_MESHES {
            return Err(asset_err(format!(
                "glTF mesh count {} exceeds MAX_MESHES={MAX_MESHES}",
                self.meshes.len()
            )));
        }
        let total_prims: usize = self.meshes.iter().map(|m| m.primitives.len()).sum();
        if total_prims > MAX_PRIMITIVES {
            return Err(asset_err(format!(
                "glTF primitive count {total_prims} exceeds MAX_PRIMITIVES={MAX_PRIMITIVES}"
            )));
        }
        const MAX_MORPH_TARGETS: usize = 4_096;
        let total_targets: usize = self
            .meshes
            .iter()
            .flat_map(|m| m.primitives.iter())
            .map(|p| p.targets.len())
            .sum();
        if total_targets > MAX_MORPH_TARGETS {
            return Err(asset_err(format!(
                "glTF morph target count {total_targets} exceeds maximum {MAX_MORPH_TARGETS}"
            )));
        }
        if self.textures.len() > MAX_TEXTURES || self.images.len() > MAX_TEXTURES {
            return Err(asset_err(format!(
                "glTF texture/image count ({}/{}) exceeds MAX_TEXTURES={MAX_TEXTURES}",
                self.textures.len(),
                self.images.len()
            )));
        }
        if self.skins.len() > MAX_SKINS {
            return Err(asset_err(format!(
                "glTF skin count {} exceeds MAX_SKINS={MAX_SKINS}",
                self.skins.len()
            )));
        }
        for (si, skin) in self.skins.iter().enumerate() {
            if skin.joints.is_empty() || skin.joints.len() > MAX_JOINTS {
                return Err(asset_err(format!(
                    "glTF skin[{si}] joint count {} must be in 1..={MAX_JOINTS}",
                    skin.joints.len()
                )));
            }
        }
        const MAX_SCENES: usize = 64;
        const MAX_MATERIALS: usize = 1_024;
        const MAX_ANIM_CHANNELS: usize = 4_096;
        const MAX_ANIM_SAMPLERS: usize = 4_096;
        if self.scenes.len() > MAX_SCENES {
            return Err(asset_err(format!(
                "glTF scene count {} exceeds maximum {MAX_SCENES}",
                self.scenes.len()
            )));
        }
        if self.materials.len() > MAX_MATERIALS {
            return Err(asset_err(format!(
                "glTF material count {} exceeds maximum {MAX_MATERIALS}",
                self.materials.len()
            )));
        }
        if self.animations.len() > MAX_ANIMATIONS {
            return Err(asset_err(format!(
                "glTF animation count {} exceeds MAX_ANIMATIONS={MAX_ANIMATIONS}",
                self.animations.len()
            )));
        }
        for (ai, anim) in self.animations.iter().enumerate() {
            if anim.channels.len() > MAX_ANIM_CHANNELS {
                return Err(asset_err(format!(
                    "glTF animation[{ai}] channel count {} exceeds maximum {MAX_ANIM_CHANNELS}",
                    anim.channels.len()
                )));
            }
            if anim.samplers.len() > MAX_ANIM_SAMPLERS {
                return Err(asset_err(format!(
                    "glTF animation[{ai}] sampler count {} exceeds maximum {MAX_ANIM_SAMPLERS}",
                    anim.samplers.len()
                )));
            }
        }
        if let Some(sc) = self.scene
            && sc >= self.scenes.len()
        {
            return Err(asset_err(format!(
                "glTF default scene index {sc} out of bounds for {} scenes",
                self.scenes.len()
            )));
        }
        for (si, scene) in self.scenes.iter().enumerate() {
            for &root_node in &scene.nodes {
                if root_node >= self.nodes.len() {
                    return Err(asset_err(format!(
                        "glTF scenes[{si}] root node {root_node} out of bounds for {} nodes",
                        self.nodes.len()
                    )));
                }
            }
        }
        Ok(())
    }
}
