//! Registered frame asset streams: RGBA8 textures, skinning palettes/influences, and lightmap UVs.

use super::{
    MAX_CUSTOM_MESHES, MAX_FRAME_LIGHTMAP_UV_BYTES, MAX_FRAME_SKIN_INFLUENCE_BYTES,
    MAX_FRAME_SKIN_MATRICES, MAX_SKIN_PALETTES, render_err,
};
use crate::mesh::skin::{
    MAX_SKIN_BONES, PosedBoundsTelemetry, SkinInfluence, validate_and_bounds_skinned_prevalidated,
    validate_skin_influences, validate_skin_palette,
};
use crate::mesh::{Aabb, MAX_VERTICES_PER_MESH, MeshData};
use scrim_core::Error;
use scrim_math::hash::Fnv1a64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Per-image limits for tightly packed RGBA8 data (`Srgb` or `Linear`).
pub const MAX_TEXTURE_DIMENSION: u32 = 4096;
/// 64 MiB, including the linear alpha channel.
pub const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum registered images, including those unused by this view.
pub const MAX_TEXTURES: usize = 256;
/// Logical resident byte cap across all registered keys (using `resident_byte_size()`,
/// including generated mip levels), even shared or unused images.
pub const MAX_REGISTERED_TEXTURE_BYTES: usize = 256 * 1024 * 1024;
/// Absolute limit on a texture scale, offset or sampled source UV. This leaves
/// headroom for interpolation, affine transforms and the sampler's derivatives.
pub const MAX_UV_MAGNITUDE: f32 = 1_048_576.;
/// Maximum distinct texture keys referenced across `sun.light_filter`, `surface_field`,
/// and all six `Material` texture slots in one frame.
pub const MAX_FRAME_TEXTURES: usize = 128;
/// Maximum total resident bytes (`resident_byte_size()`, including generated mip levels)
/// of distinct images used by one frame.
pub const MAX_FRAME_TEXTURE_BYTES: usize = 128 * 1024 * 1024;
/// Maximum number of largest referenced textures returned by [`TextureBudget::largest_referenced`].
pub const MAX_TEXTURE_BUDGET_LARGEST_KEYS: usize = 16;
/// Maximum number of missing referenced texture keys returned by [`TextureBudget::missing_keys`].
pub const MAX_TEXTURE_BUDGET_MISSING_KEYS: usize = 16;

/// Color-space interpretation for RGBA8 pixels stored in [`TextureData`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureColorSpace {
    /// sRGB RGB with straight linear alpha (`base_color_texture`, `emissive_texture`).
    #[default]
    Srgb,
    /// Linear RGBA data without gamma decoding (`normal_texture`, `metallic_roughness_texture`).
    Linear,
}

/// Single distinct referenced texture entry inside [`TextureBudget::largest_referenced`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureBudgetEntry {
    /// Numeric key in [`crate::Frame::textures`].
    pub key: u64,
    /// Base image width in texels.
    pub width: u32,
    /// Base image height in texels.
    pub height: u32,
    /// Color-space interpretation (`srgb` or `linear`).
    pub color_space: TextureColorSpace,
    /// Budgeted byte footprint for this texture (`TextureData::resident_byte_size() as u64`,
    /// which equals `byte_size()` when `generate_mips` is `false` and includes all mip levels
    /// when `true`).
    pub bytes: u64,
}

/// Read-only CPU budget summary of registered vs. distinct referenced [`TextureData`]
/// entries on a [`crate::Frame`].
///
/// Computed on demand by [`crate::Frame::texture_budget`] (safe even on unvalidated or
/// over-budget frames) without mutating the frame or affecting [`crate::Frame::ir_hash`].
/// Byte totals use `u64` so cross-architecture (`wasm32 == x86_64 == arm64`) counts and
/// JSON round-trips remain exact even when cloned `Arc`-backed textures exceed 4 GiB.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureBudget {
    /// Total distinct texture keys currently registered in `Frame::textures`.
    pub registered_count: usize,
    /// Maximum registered texture keys allowed (`MAX_TEXTURES`).
    pub max_registered_count: usize,
    /// Aggregate budgeted bytes across all registered textures (saturating `u64`).
    pub registered_bytes: u64,
    /// Maximum aggregate registered texture bytes allowed (`MAX_REGISTERED_TEXTURE_BYTES as u64`).
    pub max_registered_bytes: u64,
    /// Distinct registered texture keys referenced across `sun.light_filter`,
    /// `surface_field`, and all six `Material` texture slots.
    pub referenced_count: usize,
    /// Maximum distinct referenced texture keys allowed per frame (`MAX_FRAME_TEXTURES`).
    pub max_frame_count: usize,
    /// Aggregate budgeted bytes across all distinct referenced registered textures (saturating `u64`).
    pub referenced_bytes: u64,
    /// Maximum aggregate distinct referenced texture bytes allowed per frame (`MAX_FRAME_TEXTURE_BYTES as u64`).
    pub max_frame_bytes: u64,
    /// Total distinct texture keys referenced by the frame that are absent from `Frame::textures`.
    pub missing_count: usize,
    /// Sorted ascending sample of missing referenced texture keys (capped at `MAX_TEXTURE_BUDGET_MISSING_KEYS`).
    pub missing_keys: Vec<u64>,
    /// Largest distinct referenced registered textures sorted by `(bytes DESC, key ASC)`,
    /// capped at `MAX_TEXTURE_BUDGET_LARGEST_KEYS`.
    pub largest_referenced: Vec<TextureBudgetEntry>,
}

impl TextureBudget {
    /// Bytes by which distinct referenced textures exceed `max_frame_bytes` (`0` if within limit).
    #[inline]
    #[must_use]
    pub fn over_budget_bytes(&self) -> u64 {
        self.referenced_bytes.saturating_sub(self.max_frame_bytes)
    }

    /// Bytes by which registered textures exceed `max_registered_bytes` (`0` if within limit).
    #[inline]
    #[must_use]
    pub fn over_registered_bytes(&self) -> u64 {
        self.registered_bytes
            .saturating_sub(self.max_registered_bytes)
    }

    /// Distinct referenced texture keys over `max_frame_count` (`0` if within limit).
    #[inline]
    #[must_use]
    pub fn over_frame_count(&self) -> usize {
        self.referenced_count.saturating_sub(self.max_frame_count)
    }

    /// Registered texture keys over `max_registered_count` (`0` if within limit).
    #[inline]
    #[must_use]
    pub fn over_registered_count(&self) -> usize {
        self.registered_count
            .saturating_sub(self.max_registered_count)
    }

    /// Remaining registered texture key slots (`max_registered_count.saturating_sub(registered_count)`).
    #[inline]
    #[must_use]
    pub fn remaining_registered_count(&self) -> usize {
        self.max_registered_count
            .saturating_sub(self.registered_count)
    }

    /// Remaining registered texture bytes (`max_registered_bytes.saturating_sub(registered_bytes)`).
    #[inline]
    #[must_use]
    pub fn remaining_registered_bytes(&self) -> u64 {
        self.max_registered_bytes
            .saturating_sub(self.registered_bytes)
    }

    /// Remaining distinct per-frame referenced texture slots (`max_frame_count.saturating_sub(referenced_count)`).
    #[inline]
    #[must_use]
    pub fn remaining_frame_count(&self) -> usize {
        self.max_frame_count.saturating_sub(self.referenced_count)
    }

    /// Remaining distinct per-frame referenced texture bytes (`max_frame_bytes.saturating_sub(referenced_bytes)`).
    #[inline]
    #[must_use]
    pub fn remaining_frame_bytes(&self) -> u64 {
        self.max_frame_bytes.saturating_sub(self.referenced_bytes)
    }

    /// `true` when `referenced_count > largest_referenced.len()`.
    #[inline]
    #[must_use]
    pub fn largest_truncated(&self) -> bool {
        self.referenced_count > self.largest_referenced.len()
    }

    /// `true` when `missing_count > missing_keys.len()`.
    #[inline]
    #[must_use]
    pub fn missing_truncated(&self) -> bool {
        self.missing_count > self.missing_keys.len()
    }

    /// `true` when registered count/bytes, referenced count/bytes, and missing-key
    /// checks are all within valid `Frame::validate()` texture budget bounds.
    #[inline]
    #[must_use]
    pub fn is_within_limits(&self) -> bool {
        self.registered_count <= self.max_registered_count
            && self.registered_bytes <= self.max_registered_bytes
            && self.referenced_count <= self.max_frame_count
            && self.referenced_bytes <= self.max_frame_bytes
            && self.missing_count == 0
            && self.missing_keys.is_empty()
    }
}

/// Single internal byte-accounting seam shared by `Frame::texture_budget()`,
/// `Frame::validate_and_collect()`, and `bounded_textures` deserialization.
#[inline]
pub(crate) fn budget_byte_size(tex: &TextureData) -> usize {
    tex.resident_byte_size()
}

/// Immutable pixels, left-to-right and top-to-bottom, UV (0,0) at the top left.
/// The game is responsible for decoding. Color maps use [`TextureColorSpace::Srgb`]
/// (sRGB RGB + straight linear alpha) and data maps use [`TextureColorSpace::Linear`].
/// Cloning shares storage. Neither validation nor hashing a frame scans the pixels.
///
/// By default (`generate_mips == false`), textures upload mip 0 only. Call
/// [`Self::with_mips`]`(true)` to opt in to deterministic CPU mipmap generation
/// (full chain down to `1×1` via an exact NPOT polyphase separable box filter)
/// and isotropic (`1×`) trilinear filtering when minified on implicit-derivative
/// material slots (`base_color`, `normal`, `metallic_roughness`, `emissive`, plus
/// cutout shadow / occluded-highlight `base_color`); explicit-LOD `0.0` slots
/// (`micro_detail`, `lightmap`, `sun.light_filter`, `surface_field`) remain mip-0-only
/// (though enabling `with_mips(true)` on them or on unreferenced textures still budgets
/// full `resident_byte_size()` and uploads the full chain when referenced). Alpha-coverage
/// preservation for `alpha_cutoff` cutouts and Toksvig/renormalized normal mips are not performed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureData {
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    rgba: std::sync::Arc<[u8]>,
    content_hash: [u64; 2],
    has_alpha: bool,
    generate_mips: bool,
}

impl TextureData {
    /// Creates an sRGB color texture (base color, emissive) from tightly packed RGBA8 pixels.
    pub fn from_rgba_srgb(
        width: u32,
        height: u32,
        rgba: impl AsRef<[u8]> + Into<std::sync::Arc<[u8]>>,
    ) -> Result<Self, Error> {
        Self::from_rgba_with_space(width, height, rgba, TextureColorSpace::Srgb)
    }

    /// Creates a linear data texture (normal map, metallic-roughness map) from tightly packed RGBA8 pixels.
    pub fn from_rgba_linear(
        width: u32,
        height: u32,
        rgba: impl AsRef<[u8]> + Into<std::sync::Arc<[u8]>>,
    ) -> Result<Self, Error> {
        Self::from_rgba_with_space(width, height, rgba, TextureColorSpace::Linear)
    }

    fn from_rgba_with_space(
        width: u32,
        height: u32,
        rgba: impl AsRef<[u8]> + Into<std::sync::Arc<[u8]>>,
        color_space: TextureColorSpace,
    ) -> Result<Self, Error> {
        // Reject invalid borrowed lengths before allocating an owned copy.
        // A custom Into implementation can differ, so check the stored bytes too.
        Self::check_size(width, height, rgba.as_ref().len())?;
        let rgba = rgba.into();
        Self::check_size(width, height, rgba.len())?;
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x8422_2325_cbf2_9ce4);
        a.write_bytes(&rgba);
        b.write_bytes(&rgba);
        let has_alpha = rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 255);
        Ok(Self {
            width,
            height,
            color_space,
            rgba,
            has_alpha,
            content_hash: [a.finish(), b.finish()],
            generate_mips: false,
        })
    }

    pub(super) fn check_size(w: u32, h: u32, len: usize) -> Result<(), Error> {
        if !(1..=MAX_TEXTURE_DIMENSION).contains(&w) || !(1..=MAX_TEXTURE_DIMENSION).contains(&h) {
            return Err(render_err(format!(
                "texture dimensions {w}x{h} must each be in 1..={MAX_TEXTURE_DIMENSION}"
            )));
        }
        let bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4));
        if bytes != Some(len) || len > MAX_TEXTURE_BYTES {
            return Err(render_err(format!(
                "texture {w}x{h} requires {} tightly packed RGBA bytes, got {len}",
                u64::from(w) * u64::from(h) * 4
            )));
        }
        Ok(())
    }

    /// Enables or disables deterministic CPU mipmap generation for this texture (default `false`).
    ///
    /// When enabled, the renderer allocates a full mip chain down to `1×1` (`mip_level_count()`
    /// levels) via an exact NPOT polyphase separable box filter (premultiplied linear light for
    /// `Srgb`; per-channel independent for `Linear`), budgets the full [`Self::resident_byte_size`]
    /// against [`MAX_REGISTERED_TEXTURE_BYTES`] and [`MAX_FRAME_TEXTURE_BYTES`], and applies
    /// isotropic (`1×`) trilinear filtering on implicit-derivative material slots (`base_color`,
    /// `normal`, `metallic_roughness`, `emissive`, plus cutout shadow / occluded-highlight
    /// `base_color`). Explicit-LOD `0.0` slots (`micro_detail`, `lightmap`, `sun.light_filter`,
    /// `surface_field`) remain mip-0-only (enabling `with_mips(true)` on them or on unreferenced
    /// textures still charges full `resident_byte_size()` and uploads the full chain when
    /// referenced), and alpha-coverage preservation for `alpha_cutoff` cutouts and
    /// Toksvig/renormalized normal mips are not performed.
    #[inline]
    #[must_use]
    pub fn with_mips(mut self, enabled: bool) -> Self {
        self.generate_mips = enabled;
        self
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn color_space(&self) -> TextureColorSpace {
        self.color_space
    }
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
    /// Mip-0 RGBA8 byte size (`width * height * 4`).
    pub fn byte_size(&self) -> usize {
        self.rgba.len()
    }
    /// Whether this texture opts in to full mipmap generation (`false` by default).
    #[inline]
    pub fn generate_mips(&self) -> bool {
        self.generate_mips
    }
    /// Number of mip levels allocated for this texture (`1` when `generate_mips` is `false`,
    /// otherwise `floor(log2(max(width, height))) + 1`).
    #[inline]
    pub fn mip_level_count(&self) -> u32 {
        if !self.generate_mips {
            return 1;
        }
        u32::BITS - self.width.max(self.height).leading_zeros()
    }
    /// Total GPU-resident RGBA8 byte footprint across all mip levels (`byte_size()` when
    /// `generate_mips` is `false`, or the exact sum of `w_l * h_l * 4` down to `1×1` when `true`).
    pub fn resident_byte_size(&self) -> usize {
        if !self.generate_mips {
            return self.byte_size();
        }
        let mut w = self.width as usize;
        let mut h = self.height as usize;
        let mut total = 0usize;
        for _ in 0..self.mip_level_count() {
            total += w * h * 4;
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        total
    }
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }
    /// Two FNV-1a lanes over the pixel bytes. Dimensions, color space, and `generate_mips`
    /// are separate cache inputs.
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for TextureData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let field_count = 3
            + usize::from(self.color_space != TextureColorSpace::Srgb)
            + usize::from(self.generate_mips);
        let mut fields = s.serialize_struct("TextureData", field_count)?;
        fields.serialize_field("width", &self.width)?;
        fields.serialize_field("height", &self.height)?;
        fields.serialize_field("rgba", self.rgba())?;
        if self.color_space != TextureColorSpace::Srgb {
            fields.serialize_field("color_space", &self.color_space)?;
        }
        if self.generate_mips {
            fields.serialize_field("generate_mips", &self.generate_mips)?;
        }
        fields.end()
    }
}

impl<'de> Deserialize<'de> for TextureData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "TextureData", deny_unknown_fields)]
        struct Pixels {
            width: u32,
            height: u32,
            #[serde(deserialize_with = "bounded_rgba")]
            rgba: Vec<u8>,
            #[serde(default)]
            color_space: TextureColorSpace,
            #[serde(default)]
            generate_mips: bool,
        }
        let p = Pixels::deserialize(d)?;
        Self::from_rgba_with_space(p.width, p.height, p.rgba, p.color_space)
            .map(|tex| tex.with_mips(p.generate_mips))
            .map_err(serde::de::Error::custom)
    }
}

// A caller can provide JSON directly. Do not allocate an arbitrary BTreeMap
// before validation, or silently replace a duplicate key with its last value.
pub(super) fn bounded_textures<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<u64, TextureData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<u64, TextureData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique texture keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut images = BTreeMap::new();
            let mut remaining = MAX_REGISTERED_TEXTURE_BYTES;
            while let Some(key) = map.next_key::<u64>()? {
                if images.len() == MAX_TEXTURES {
                    return Err(serde::de::Error::custom("textures exceed MAX_TEXTURES"));
                }
                if images.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate texture key {key}"
                    )));
                }
                let image = map.next_value::<TextureData>()?;
                remaining = remaining
                    .checked_sub(budget_byte_size(&image))
                    .ok_or_else(|| {
                        serde::de::Error::custom("textures exceed MAX_REGISTERED_TEXTURE_BYTES")
                    })?;
                images.insert(key, image);
            }
            Ok(images)
        }
    }
    d.deserialize_map(Registry)
}

// Enforce the byte limit even for an untrusted sequence without a size hint.
fn bounded_rgba<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    struct Bytes;
    impl<'de> serde::de::Visitor<'de> for Bytes {
        type Value = Vec<u8>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("tightly packed RGBA8 pixels")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut bytes = Vec::new();
            while let Some(b) = seq.next_element()? {
                if bytes.len() == MAX_TEXTURE_BYTES {
                    return Err(serde::de::Error::custom(
                        "RGBA8 texture exceeds MAX_TEXTURE_BYTES",
                    ));
                }
                bytes.push(b);
            }
            Ok(bytes)
        }
    }
    d.deserialize_seq(Bytes)
}

/// Immutable, validated column-major skinning matrix palette (`1..=MAX_SKIN_BONES`).
///
/// Cloning shares storage (`Arc`). Neither `Frame::ir_hash` nor repeated frame builds
/// re-scan the matrices once constructed.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinPaletteData {
    matrices: std::sync::Arc<[[f32; 16]]>,
    content_hash: [u64; 2],
}

impl SkinPaletteData {
    /// Validates and stores a column-major joint matrix palette (`model * inv_bind`).
    pub fn new(
        matrices: impl AsRef<[[f32; 16]]> + Into<std::sync::Arc<[[f32; 16]]>>,
    ) -> Result<Self, Error> {
        validate_skin_palette(matrices.as_ref())?;
        let matrices = matrices.into();
        validate_skin_palette(&matrices)?;
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x9e37_79b9_7f4a_7c15);
        a.write_u64(matrices.len() as u64);
        b.write_u64(matrices.len() as u64);
        for mat in matrices.iter() {
            for &v in mat {
                a.write_f32(v);
                b.write_f32(v);
            }
        }
        Ok(Self {
            matrices,
            content_hash: [a.finish(), b.finish()],
        })
    }

    /// Column-major 4×4 skinning matrices (`model * inv_bind`).
    #[inline]
    pub fn matrices(&self) -> &[[f32; 16]] {
        &self.matrices
    }

    /// Number of bones (`1..=MAX_SKIN_BONES`).
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.matrices.len()
    }

    /// Tightly packed byte size (`bone_count * 64`).
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.matrices.len() * 64
    }

    /// Two FNV-1a lanes over canonicalized matrix float values.
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for SkinPaletteData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("SkinPaletteData", 1)?;
        fields.serialize_field("matrices", self.matrices())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for SkinPaletteData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SkinPaletteData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_skin_matrices")]
            matrices: Vec<[f32; 16]>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.matrices).map_err(serde::de::Error::custom)
    }
}

fn bounded_skin_matrices<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<[f32; 16]>, D::Error> {
    struct Mats;
    impl<'de> serde::de::Visitor<'de> for Mats {
        type Value = Vec<[f32; 16]>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of column-major 4x4 skin matrices")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(m) = seq.next_element::<[f32; 16]>()? {
                if out.len() == MAX_SKIN_BONES {
                    return Err(serde::de::Error::custom(
                        "skin palette exceeds MAX_SKIN_BONES",
                    ));
                }
                out.push(m);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Mats)
}

pub(super) fn bounded_skin_palettes<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<u64, SkinPaletteData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<u64, SkinPaletteData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique skin palette keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut palettes = BTreeMap::new();
            let mut remaining = MAX_FRAME_SKIN_MATRICES;
            while let Some(key) = map.next_key::<u64>()? {
                if palettes.len() == MAX_SKIN_PALETTES {
                    return Err(serde::de::Error::custom(
                        "skin_palettes exceed MAX_SKIN_PALETTES",
                    ));
                }
                if palettes.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate skin palette key {key}"
                    )));
                }
                let palette = map.next_value::<SkinPaletteData>()?;
                remaining = remaining.checked_sub(palette.bone_count()).ok_or_else(|| {
                    serde::de::Error::custom("skin_palettes exceed MAX_FRAME_SKIN_MATRICES")
                })?;
                palettes.insert(key, palette);
            }
            Ok(palettes)
        }
    }
    d.deserialize_map(Registry)
}

// Test-only, scoped to one influence stream (and its clones). Counting
// across a whole operation catches accidental revalidation by consumers.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Default, Clone)]
struct BoundsWalks(std::sync::Arc<std::sync::atomic::AtomicUsize>);

#[cfg(any(test, feature = "test-support"))]
impl PartialEq for BoundsWalks {
    fn eq(&self, _: &Self) -> bool {
        true // Observations are never part of value equality.
    }
}

/// Immutable, validated per-vertex [`SkinInfluence`] stream paired with a custom mesh key.
///
/// Cloning shares storage (`Arc`). Neither `Frame::ir_hash` nor repeated frame builds
/// re-scan the influences once constructed.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinInfluenceData {
    #[cfg(any(test, feature = "test-support"))]
    walks: BoundsWalks,
    influences: std::sync::Arc<[SkinInfluence]>,
    max_referenced_joint: u16,
    content_hash: [u64; 2],
}

impl SkinInfluenceData {
    /// Validates and stores a per-vertex [`SkinInfluence`] stream (joints `< MAX_SKIN_BONES`,
    /// weights finite, nonnegative, summing to `1.0 ± 1e-3`).
    pub fn new(
        influences: impl AsRef<[SkinInfluence]> + Into<std::sync::Arc<[SkinInfluence]>>,
    ) -> Result<Self, Error> {
        validate_skin_influences(influences.as_ref(), MAX_SKIN_BONES)?;
        let influences = influences.into();
        validate_skin_influences(&influences, MAX_SKIN_BONES)?;
        let byte_size = influences
            .len()
            .checked_mul(std::mem::size_of::<SkinInfluence>())
            .ok_or_else(|| render_err("skin influence stream byte size overflow"))?;
        if byte_size > MAX_FRAME_SKIN_INFLUENCE_BYTES {
            return Err(render_err(format!(
                "skin influence stream ({byte_size} bytes) exceeds {MAX_FRAME_SKIN_INFLUENCE_BYTES}"
            )));
        }
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x517c_c1b7_2722_0a95);
        a.write_u64(influences.len() as u64);
        b.write_u64(influences.len() as u64);
        let mut max_referenced_joint = 0u16;
        for inf in influences.iter() {
            for &j in &inf.joints {
                if j > max_referenced_joint {
                    max_referenced_joint = j;
                }
                a.write_u32(u32::from(j));
                b.write_u32(u32::from(j));
            }
            for &w in &inf.weights {
                a.write_f32(w);
                b.write_f32(w);
            }
        }
        Ok(Self {
            #[cfg(any(test, feature = "test-support"))]
            walks: BoundsWalks::default(),
            influences,
            max_referenced_joint,
            content_hash: [a.finish(), b.finish()],
        })
    }

    pub(super) fn posed_bounds(
        &self,
        mesh: &MeshData,
        palette: &SkinPaletteData,
        bind_vertices_validated: bool,
        normal_len_sq_range: Option<(f32, f32)>,
    ) -> Result<(Aabb, PosedBoundsTelemetry), Error> {
        #[cfg(any(test, feature = "test-support"))]
        self.walks
            .0
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        validate_and_bounds_skinned_prevalidated(
            &mesh.vertices,
            self.influences(),
            self.max_referenced_joint,
            palette.matrices(),
            bind_vertices_validated,
            normal_len_sq_range,
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn count_walks<T>(&self, count: &mut usize, f: impl FnOnce() -> T) -> T {
        use std::sync::atomic::Ordering::Relaxed;
        let before = self.walks.0.load(Relaxed);
        let result = f();
        *count += self.walks.0.load(Relaxed) - before;
        result
    }

    /// Validated per-vertex skin influences.
    #[inline]
    pub fn influences(&self) -> &[SkinInfluence] {
        &self.influences
    }

    /// Highest joint index referenced across all four influence lanes in this stream.
    #[inline]
    pub fn max_referenced_joint(&self) -> u16 {
        self.max_referenced_joint
    }

    /// Number of vertices in this influence stream.
    #[inline]
    pub fn len(&self) -> usize {
        self.influences.len()
    }

    /// Returns `true` if empty (always `false` for validated streams).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.influences.is_empty()
    }

    /// Tightly packed byte size (`len * 24`).
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.influences.len() * std::mem::size_of::<SkinInfluence>()
    }

    /// Two FNV-1a lanes over canonicalized joint indices and weights.
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for SkinInfluenceData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("SkinInfluenceData", 1)?;
        fields.serialize_field("influences", self.influences())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for SkinInfluenceData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SkinInfluenceData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_skin_influence_vec")]
            influences: Vec<SkinInfluence>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.influences).map_err(serde::de::Error::custom)
    }
}

fn bounded_skin_influence_vec<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<SkinInfluence>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<SkinInfluence>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of SkinInfluence entries")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let max_len = MAX_VERTICES_PER_MESH
                .min(MAX_FRAME_SKIN_INFLUENCE_BYTES / std::mem::size_of::<SkinInfluence>());
            let mut out = Vec::new();
            while let Some(inf) = seq.next_element::<SkinInfluence>()? {
                if out.len() == max_len {
                    return Err(serde::de::Error::custom(
                        "skin influence stream exceeds MAX_VERTICES_PER_MESH or byte cap",
                    ));
                }
                out.push(inf);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

pub(super) fn bounded_skin_influences<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, SkinInfluenceData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<String, SkinInfluenceData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique custom mesh skin influence streams")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut streams = BTreeMap::new();
            let mut remaining = MAX_FRAME_SKIN_INFLUENCE_BYTES;
            while let Some(key) = map.next_key::<String>()? {
                if streams.len() == MAX_CUSTOM_MESHES {
                    return Err(serde::de::Error::custom(
                        "skin_influences exceed MAX_CUSTOM_MESHES",
                    ));
                }
                if streams.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate skin_influences key {key:?}"
                    )));
                }
                let data = map.next_value::<SkinInfluenceData>()?;
                remaining = remaining.checked_sub(data.byte_size()).ok_or_else(|| {
                    serde::de::Error::custom(
                        "skin_influences exceed MAX_FRAME_SKIN_INFLUENCE_BYTES",
                    )
                })?;
                streams.insert(key, data);
            }
            Ok(streams)
        }
    }
    d.deserialize_map(Registry)
}

/// Immutable, validated per-vertex independent lightmap UV stream (`UV1`) paired with a custom mesh key.
///
/// Cloning shares storage (`Arc`). Neither `Frame::ir_hash` nor repeated frame builds
/// re-scan the UVs once constructed.
#[derive(Clone, Debug, PartialEq)]
pub struct LightmapUvData {
    uvs: std::sync::Arc<[[f32; 2]]>,
    content_hash: [u64; 2],
}

impl LightmapUvData {
    /// Validates and stores a per-vertex lightmap UV stream (non-empty, `<= MAX_VERTICES_PER_MESH`,
    /// byte size `<= MAX_FRAME_LIGHTMAP_UV_BYTES`, finite coordinates with `|u|, |v| <= MAX_UV_MAGNITUDE`).
    /// Canonicalizes `-0.0 -> +0.0` for bit-exact hashing and GPU uploads.
    pub fn new(uvs: impl AsRef<[[f32; 2]]>) -> Result<Self, Error> {
        let slice = uvs.as_ref();
        if slice.is_empty() {
            return Err(render_err("lightmap UV stream must not be empty"));
        }
        if slice.len() > MAX_VERTICES_PER_MESH {
            return Err(render_err(format!(
                "lightmap UV stream length {} exceeds MAX_VERTICES_PER_MESH ({MAX_VERTICES_PER_MESH})",
                slice.len()
            )));
        }
        let byte_size = slice
            .len()
            .checked_mul(std::mem::size_of::<[f32; 2]>())
            .ok_or_else(|| render_err("lightmap UV stream byte size overflow"))?;
        if byte_size > MAX_FRAME_LIGHTMAP_UV_BYTES {
            return Err(render_err(format!(
                "lightmap UV stream ({byte_size} bytes) exceeds {MAX_FRAME_LIGHTMAP_UV_BYTES}"
            )));
        }
        let mut canonical = Vec::with_capacity(slice.len());
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x9e37_79b9_7f4a_7c15);
        a.write_u64(slice.len() as u64);
        b.write_u64(slice.len() as u64);
        for (i, &[u, v]) in slice.iter().enumerate() {
            if !u.is_finite()
                || !v.is_finite()
                || u.abs() > MAX_UV_MAGNITUDE
                || v.abs() > MAX_UV_MAGNITUDE
            {
                return Err(render_err(format!(
                    "lightmap_uvs[{i}] = [{u}, {v}] must be finite with magnitude <= {MAX_UV_MAGNITUDE}"
                )));
            }
            let cu = if u == 0.0 { 0.0 } else { u };
            let cv = if v == 0.0 { 0.0 } else { v };
            canonical.push([cu, cv]);
            a.write_f32(cu);
            a.write_f32(cv);
            b.write_f32(cu);
            b.write_f32(cv);
        }
        Ok(Self {
            uvs: std::sync::Arc::from(canonical),
            content_hash: [a.finish(), b.finish()],
        })
    }

    #[inline]
    pub fn uvs(&self) -> &[[f32; 2]] {
        &self.uvs
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.uvs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.uvs.is_empty()
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.uvs.len() * std::mem::size_of::<[f32; 2]>()
    }

    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for LightmapUvData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("LightmapUvData", 1)?;
        fields.serialize_field("uvs", self.uvs())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for LightmapUvData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "LightmapUvData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_lightmap_uv_vec")]
            uvs: Vec<[f32; 2]>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.uvs).map_err(serde::de::Error::custom)
    }
}

fn bounded_lightmap_uv_vec<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<[f32; 2]>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<[f32; 2]>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of per-vertex lightmap UV pairs")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(uv) = seq.next_element::<[f32; 2]>()? {
                if out.len() == MAX_VERTICES_PER_MESH {
                    return Err(serde::de::Error::custom(
                        "lightmap UV stream exceeds MAX_VERTICES_PER_MESH",
                    ));
                }
                out.push(uv);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

pub(super) fn bounded_lightmap_uvs<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, LightmapUvData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<String, LightmapUvData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique custom mesh lightmap UV streams")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut streams = BTreeMap::new();
            let mut remaining = MAX_FRAME_LIGHTMAP_UV_BYTES;
            while let Some(key) = map.next_key::<String>()? {
                if streams.len() == MAX_CUSTOM_MESHES {
                    return Err(serde::de::Error::custom(
                        "lightmap_uvs exceed MAX_CUSTOM_MESHES",
                    ));
                }
                if streams.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate lightmap_uvs key {key:?}"
                    )));
                }
                let data = map.next_value::<LightmapUvData>()?;
                remaining = remaining.checked_sub(data.byte_size()).ok_or_else(|| {
                    serde::de::Error::custom("lightmap_uvs exceed MAX_FRAME_LIGHTMAP_UV_BYTES")
                })?;
                streams.insert(key, data);
            }
            Ok(streams)
        }
    }
    d.deserialize_map(Registry)
}
