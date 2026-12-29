//! Deterministic procedural 3D mesh generation and local AABB computation.
//!
//! Every vertex coordinate and normal is computed using [`scrim_math::dmath`]
//! so generated vertex/index buffers are bit-identical across `x86_64` and
//! `arm64`, with right-handed counter-clockwise front faces.

use crate::ir::{Primitive, render_err};
use bytemuck::{Pod, Zeroable};
use scrim_core::Error;
use scrim_core::glam::{Vec2, Vec3};
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

mod loft;
pub use loft::{
    LoftCapMode, LoftOptions, LoftProvenance, LoftSection, LoftVMode, LoftVertexRole,
    LoftVertexSource, MAX_EAR_CLIP_RING_POINTS, build_loft, build_loft_with_provenance,
};
pub mod skin;
pub use skin::{
    CapsuleCreasePair, MAX_SKIN_BONES, MAX_TIER_A_CREASE_PAIRS, MAX_TIER_A_MUSCLES,
    MAX_TIER_A_SOFT_PADS, MuscleBellyDeformSpec, SkinInfluence, SoftPadDeformSpec,
    TierADeformParams, compress_best_four, skin_vertices_dqs_into, skin_vertices_into,
    validate_skin_influences, validate_skin_palette,
};

/// Maximum vertices accepted in a single custom or generated mesh.
pub const MAX_VERTICES_PER_MESH: usize = 1_000_000;
/// Maximum indices accepted in a single custom or generated mesh.
pub const MAX_INDICES_PER_MESH: usize = 3_000_000;

/// Single interleaved 3D mesh vertex uploaded directly to GPU vertex buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl Vertex {
    /// Constructs a vertex with canonicalized `-0.0 -> +0.0` components.
    #[inline]
    pub fn new(pos: [f32; 3], norm: [f32; 3], uv: [f32; 2]) -> Self {
        Self {
            position: [c0(pos[0]), c0(pos[1]), c0(pos[2])],
            normal: [c0(norm[0]), c0(norm[1]), c0(norm[2])],
            uv: [c0(uv[0]), c0(uv[1])],
        }
    }
}

#[inline]
fn c0(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Serde `[x, y]` helper for `glam::Vec2` without requiring `glam/serde`.
pub(crate) mod serde_vec2 {
    use scrim_core::glam::Vec2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec2, s: S) -> Result<S::Ok, S::Error> {
        v.to_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec2, D::Error> {
        let a = <[f32; 2]>::deserialize(d)?;
        Ok(Vec2::from_array(a))
    }
}

/// Serde `[x, y, z]` helper for `glam::Vec3` without requiring `glam/serde`.
pub(crate) mod serde_vec3 {
    use scrim_core::glam::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        v.to_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        let a = <[f32; 3]>::deserialize(d)?;
        Ok(Vec3::from_array(a))
    }
}

/// Serde `[x, y, z, w]` helper for `glam::Quat` without requiring `glam/serde`.
pub(crate) mod serde_quat {
    use scrim_core::glam::Quat;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(q: &Quat, s: S) -> Result<S::Ok, S::Error> {
        q.to_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Quat, D::Error> {
        let a = <[f32; 4]>::deserialize(d)?;
        Ok(Quat::from_array(a))
    }
}

/// Axis-aligned bounding box in local or world space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    #[serde(with = "serde_vec3")]
    pub min: Vec3,
    #[serde(with = "serde_vec3")]
    pub max: Vec3,
}

impl Aabb {
    /// Use the same arithmetic for shadow validation and projection, including
    /// overflow in intermediate sums, differences or the squared length.
    #[doc(hidden)]
    pub fn center_and_half_diagonal(self) -> Option<(Vec3, f32)> {
        let center = (self.min + self.max) * 0.5;
        let half_diag = ((self.max - self.min) * 0.5).length();
        (center.is_finite() && half_diag.is_finite()).then_some((center, half_diag))
    }

    /// Returns the 8 corner points of this bounding box in deterministic order.
    pub fn corners(&self) -> [Vec3; 8] {
        [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ]
    }

    /// Computes the union of two AABBs using deterministic min/max.
    pub fn union(self, other: Self) -> Self {
        Self {
            min: Vec3::new(
                dmath::min(self.min.x, other.min.x),
                dmath::min(self.min.y, other.min.y),
                dmath::min(self.min.z, other.min.z),
            ),
            max: Vec3::new(
                dmath::max(self.max.x, other.max.x),
                dmath::max(self.max.y, other.max.y),
                dmath::max(self.max.z, other.max.z),
            ),
        }
    }

    /// Returns true if two AABBs overlap strictly beyond `margin` on all 3 axes.
    ///
    /// Computes exact per-axis overlap `min(a.max, b.max) - max(a.min, b.min) > max(margin, 0.0)`.
    /// Returns `false` if `margin` or any AABB coordinate is non-finite.
    pub fn overlaps_with_margin(self, other: Self, margin: f32) -> bool {
        if !margin.is_finite()
            || !self.min.x.is_finite()
            || !self.min.y.is_finite()
            || !self.min.z.is_finite()
            || !self.max.x.is_finite()
            || !self.max.y.is_finite()
            || !self.max.z.is_finite()
            || !other.min.x.is_finite()
            || !other.min.y.is_finite()
            || !other.min.z.is_finite()
            || !other.max.x.is_finite()
            || !other.max.y.is_finite()
            || !other.max.z.is_finite()
        {
            return false;
        }
        let eps = dmath::max(margin, 0.0);
        let ox = dmath::min(self.max.x, other.max.x) - dmath::max(self.min.x, other.min.x);
        let oy = dmath::min(self.max.y, other.max.y) - dmath::max(self.min.y, other.min.y);
        let oz = dmath::min(self.max.z, other.max.z) - dmath::max(self.min.z, other.min.z);
        ox > eps && oy > eps && oz > eps
    }
}

/// Validated indexed triangle mesh (right-handed CCW winding).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl MeshData {
    /// Validates vertex/index bounds, finiteness, and triangle multiples.
    pub fn validate(&self, label: &str) -> Result<(), Error> {
        if self.vertices.is_empty() {
            return Err(render_err(format!("{label}: mesh has 0 vertices")));
        }
        if self.vertices.len() > MAX_VERTICES_PER_MESH {
            return Err(render_err(format!(
                "{label}: mesh vertex count {} exceeds limit {MAX_VERTICES_PER_MESH}",
                self.vertices.len()
            )));
        }
        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return Err(render_err(format!(
                "{label}: mesh index count {} must be a positive multiple of 3",
                self.indices.len()
            )));
        }
        if self.indices.len() > MAX_INDICES_PER_MESH {
            return Err(render_err(format!(
                "{label}: mesh index count {} exceeds limit {MAX_INDICES_PER_MESH}",
                self.indices.len()
            )));
        }
        for (i, v) in self.vertices.iter().enumerate() {
            if !v.position.iter().all(|x| x.is_finite())
                || !v.normal.iter().all(|x| x.is_finite())
                || !v.uv.iter().all(|x| x.is_finite())
            {
                return Err(render_err(format!(
                    "{label}: vertex[{i}] contains non-finite component"
                )));
            }
            let n_len_sq =
                v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2];
            if !n_len_sq.is_finite() || n_len_sq <= 1e-12 {
                return Err(render_err(format!(
                    "{label}: vertex[{i}] has zero-length or overflowing normal"
                )));
            }
        }
        let vlen = self.vertices.len() as u32;
        for (i, &idx) in self.indices.iter().enumerate() {
            if idx >= vlen {
                return Err(render_err(format!(
                    "{label}: index[{i}] = {idx} out of bounds for {} vertices",
                    self.vertices.len()
                )));
            }
        }
        Ok(())
    }

    /// Computes the exact local-space AABB of this mesh deterministically.
    pub fn local_aabb(&self) -> Result<Aabb, Error> {
        let Some(first) = self.vertices.first() else {
            return Err(render_err("cannot compute AABB of empty mesh"));
        };
        if !first.position.iter().all(|x| x.is_finite()) {
            return Err(render_err("mesh vertex[0] has non-finite position"));
        }
        let mut min = Vec3::from_array(first.position);
        let mut max = min;
        for (i, v) in self.vertices.iter().enumerate().skip(1) {
            if !v.position.iter().all(|x| x.is_finite()) {
                return Err(render_err(format!(
                    "mesh vertex[{i}] has non-finite position"
                )));
            }
            min.x = dmath::min(min.x, v.position[0]);
            min.y = dmath::min(min.y, v.position[1]);
            min.z = dmath::min(min.z, v.position[2]);
            max.x = dmath::max(max.x, v.position[0]);
            max.y = dmath::max(max.y, v.position[1]);
            max.z = dmath::max(max.z, v.position[2]);
        }
        Ok(Aabb { min, max })
    }

    /// Raw GPU vertex + index buffer byte size (`vertices * size_of::<Vertex>() + indices * 4`).
    #[doc(hidden)]
    #[inline]
    pub fn raw_byte_size(&self) -> u64 {
        (self.vertices.len() as u64)
            .saturating_mul(std::mem::size_of::<Vertex>() as u64)
            .saturating_add(
                (self.indices.len() as u64).saturating_mul(std::mem::size_of::<u32>() as u64),
            )
    }

    /// Computes a deterministic 128-bit content hash (two independent seeded FNV-1a streams)
    /// over raw vertex and index bytes plus element counts for GPU cache invalidation.
    #[doc(hidden)]
    pub fn content_hash(&self) -> [u64; 2] {
        use scrim_math::hash::Fnv1a64;

        let v_bytes: &[u8] = bytemuck::cast_slice(&self.vertices);
        let i_bytes: &[u8] = bytemuck::cast_slice(&self.indices);

        let mut a = Fnv1a64::new();
        a.write_str("scrim-custom-mesh-a-v1");
        a.write_u64(self.vertices.len() as u64);
        a.write_u64(self.indices.len() as u64);
        a.write_bytes(v_bytes);
        a.write_bytes(i_bytes);

        let mut b = Fnv1a64::new();
        b.write_str("scrim-custom-mesh-b-v1");
        b.write_u64(self.indices.len() as u64);
        b.write_u64(self.vertices.len() as u64);
        b.write_bytes(i_bytes);
        b.write_bytes(v_bytes);

        [a.finish(), b.finish()]
    }

    /// Computes a canonical, endian-independent (`-0.0 -> +0.0`) 128-bit digest for
    /// cross-architecture `Frame::ir_hash()` stability.
    pub(crate) fn ir_content_hash(&self) -> [u64; 2] {
        use scrim_math::hash::Fnv1a64;

        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x517c_c1b7_2722_0a95);
        a.write_str("scrim-prepared-mesh-ir-a-v1");
        b.write_str("scrim-prepared-mesh-ir-b-v1");
        a.write_u64(self.vertices.len() as u64);
        b.write_u64(self.vertices.len() as u64);
        for v in &self.vertices {
            for &c in v.position.iter().chain(v.normal.iter()).chain(v.uv.iter()) {
                a.write_f32(c);
                b.write_f32(c);
            }
        }
        a.write_u64(self.indices.len() as u64);
        b.write_u64(self.indices.len() as u64);
        for &idx in &self.indices {
            a.write_u32(idx);
            b.write_u32(idx);
        }
        [a.finish(), b.finish()]
    }
}

/// Generates deterministic local geometry for any non-custom [`Primitive`].
pub fn generate_primitive(prim: &Primitive) -> Result<MeshData, Error> {
    match prim {
        Primitive::Cube { half_extents } => Ok(build_cube(*half_extents)),
        Primitive::Sphere {
            radius,
            segments,
            rings,
        } => Ok(build_sphere(*radius, *segments, *rings)),
        Primitive::Cylinder {
            radius,
            half_height,
            segments,
        } => Ok(build_cylinder(*radius, *half_height, *segments)),
        Primitive::Capsule {
            radius,
            half_height,
            segments,
            rings,
        } => Ok(build_capsule(*radius, *half_height, *segments, *rings)),
        Primitive::Plane {
            half_extents,
            subdivisions,
        } => Ok(build_plane(*half_extents, *subdivisions)),
        Primitive::Billboard { .. } => Ok(build_billboard_quad()),
        Primitive::Custom(name) => Err(render_err(format!(
            "cannot procedurally generate Primitive::Custom({name:?}); look up in Frame::custom_meshes"
        ))),
    }
}

/// Computes the exact local-space AABB for a non-custom [`Primitive`] in O(1).
pub fn primitive_local_aabb(prim: &Primitive) -> Option<Aabb> {
    match *prim {
        Primitive::Cube { half_extents: h } => Some(Aabb { min: -h, max: h }),
        Primitive::Sphere { radius: r, .. } => Some(Aabb {
            min: Vec3::splat(-r),
            max: Vec3::splat(r),
        }),
        Primitive::Cylinder {
            radius: r,
            half_height: hh,
            ..
        } => Some(Aabb {
            min: Vec3::new(-r, -hh, -r),
            max: Vec3::new(r, hh, r),
        }),
        Primitive::Capsule {
            radius: r,
            half_height: hh,
            ..
        } => Some(Aabb {
            min: Vec3::new(-r, -(hh + r), -r),
            max: Vec3::new(r, hh + r, r),
        }),
        Primitive::Plane {
            half_extents: h, ..
        } => Some(Aabb {
            min: Vec3::new(-h.x, 0.0, -h.y),
            max: Vec3::new(h.x, 0.0, h.y),
        }),
        Primitive::Billboard { half_extents: h } => Some(Aabb {
            min: Vec3::new(-h.x, -h.y, -h.x),
            max: Vec3::new(h.x, h.y, h.x),
        }),
        Primitive::Custom(_) => None,
    }
}

fn push_quad(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    n: [f32; 3],
) {
    let base = verts.len() as u32;
    verts.push(Vertex::new(p0, n, [0.0, 0.0]));
    verts.push(Vertex::new(p1, n, [1.0, 0.0]));
    verts.push(Vertex::new(p2, n, [1.0, 1.0]));
    verts.push(Vertex::new(p3, n, [0.0, 1.0]));
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Shared unit XY quad (`[-1, +1] x [-1, +1]`, `+Z` normal, CCW) used by all
/// [`Primitive::Billboard`] instances so different card sizes batch into one draw call.
///
/// Follows the same UV convention as [`build_cube`] side faces (`V = 0` bottom, `V = 1` top;
/// use `uv_scale = [1.0, -1.0], uv_offset = [0.0, 1.0]` for upright top-down PNG textures).
pub fn build_billboard_quad() -> MeshData {
    let mut verts = Vec::with_capacity(4);
    let mut indices = Vec::with_capacity(6);
    push_quad(
        &mut verts,
        &mut indices,
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    );
    MeshData {
        vertices: verts,
        indices,
    }
}

/// Watertight 24-vertex box centered at origin with extents `[-h, +h]`.
pub fn build_cube(h: Vec3) -> MeshData {
    let (x, y, z) = (h.x, h.y, h.z);
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    // +Z front (CCW when viewed from +Z)
    push_quad(
        &mut verts,
        &mut indices,
        [-x, -y, z],
        [x, -y, z],
        [x, y, z],
        [-x, y, z],
        [0.0, 0.0, 1.0],
    );
    // -Z back
    push_quad(
        &mut verts,
        &mut indices,
        [x, -y, -z],
        [-x, -y, -z],
        [-x, y, -z],
        [x, y, -z],
        [0.0, 0.0, -1.0],
    );
    // +X right
    push_quad(
        &mut verts,
        &mut indices,
        [x, -y, z],
        [x, -y, -z],
        [x, y, -z],
        [x, y, z],
        [1.0, 0.0, 0.0],
    );
    // -X left
    push_quad(
        &mut verts,
        &mut indices,
        [-x, -y, -z],
        [-x, -y, z],
        [-x, y, z],
        [-x, y, -z],
        [-1.0, 0.0, 0.0],
    );
    // +Y top
    push_quad(
        &mut verts,
        &mut indices,
        [-x, y, z],
        [x, y, z],
        [x, y, -z],
        [-x, y, -z],
        [0.0, 1.0, 0.0],
    );
    // -Y bottom
    push_quad(
        &mut verts,
        &mut indices,
        [-x, -y, -z],
        [x, -y, -z],
        [x, -y, z],
        [-x, -y, z],
        [0.0, -1.0, 0.0],
    );

    MeshData {
        vertices: verts,
        indices,
    }
}

/// UV sphere centered at origin (`y = +radius` top pole to `y = -radius` bottom pole).
///
/// Tessellation counts are clamped to `3..=MAX_PRIMITIVE_DETAIL` / `2..=MAX_PRIMITIVE_DETAIL`.
pub fn build_sphere(radius: f32, segments: u16, rings: u16) -> MeshData {
    let seg = u32::from(segments.clamp(3, crate::ir::MAX_PRIMITIVE_DETAIL));
    let rng = u32::from(rings.clamp(2, crate::ir::MAX_PRIMITIVE_DETAIL));
    let mut verts = Vec::with_capacity(((rng as usize) + 1) * ((seg as usize) + 1));
    let mut indices = Vec::with_capacity((rng as usize) * (seg as usize) * 6);

    for r in 0..=rng {
        let v = r as f32 / rng as f32;
        let phi = v * PI;
        let (sin_p, cos_p) = dmath::sin_cos(phi);
        for s in 0..=seg {
            let u = s as f32 / seg as f32;
            let theta = u * 2.0 * PI;
            let (sin_t, cos_t) = dmath::sin_cos(theta);
            let nx = sin_p * cos_t;
            let ny = cos_p;
            let nz = sin_p * sin_t;
            verts.push(Vertex::new(
                [nx * radius, ny * radius, nz * radius],
                [nx, ny, nz],
                [u, v],
            ));
        }
    }

    let stride = seg + 1;
    for r in 0..rng {
        for s in 0..seg {
            let a = r * stride + s;
            let b = a + 1;
            let c = (r + 1) * stride + s;
            let d = c + 1;
            // CCW outward when viewed from outside (+X/+Z with theta increasing +X -> +Z -> -X -> -Z):
            // Note theta = 0 is +X, theta = pi/2 is +Z; tangent dP/dtheta = (-sin_t, 0, cos_t) = +Z at theta=0,
            // tangent dP/dphi = (cos_p*cos_t, -sin_p, cos_p*sin_t) = -Y at equator.
            // (+Z) x (-Y) = +X (outward!), so (a, b, d) and (a, d, c) are CCW outward!
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    MeshData {
        vertices: verts,
        indices,
    }
}

/// Capped right cylinder aligned along Y (`y ∈ [-half_height, +half_height]`).
///
/// `segments` is clamped to `3..=MAX_PRIMITIVE_DETAIL`.
pub fn build_cylinder(radius: f32, half_height: f32, segments: u16) -> MeshData {
    let seg = u32::from(segments.clamp(3, crate::ir::MAX_PRIMITIVE_DETAIL));
    let mut verts = Vec::with_capacity(((seg as usize) + 1) * 4 + 2);
    let mut indices = Vec::with_capacity((seg as usize) * 12);

    // Side wall (top ring + bottom ring)
    let side_base = verts.len() as u32;
    for s in 0..=seg {
        let u = s as f32 / seg as f32;
        let theta = u * 2.0 * PI;
        let (sin_t, cos_t) = dmath::sin_cos(theta);
        let nx = cos_t;
        let nz = sin_t;
        verts.push(Vertex::new(
            [nx * radius, half_height, nz * radius],
            [nx, 0.0, nz],
            [u, 0.0],
        ));
        verts.push(Vertex::new(
            [nx * radius, -half_height, nz * radius],
            [nx, 0.0, nz],
            [u, 1.0],
        ));
    }
    for s in 0..seg {
        let t0 = side_base + s * 2;
        let b0 = t0 + 1;
        let t1 = t0 + 2;
        let b1 = t0 + 3;
        indices.extend_from_slice(&[t0, t1, b1, t0, b1, b0]);
    }

    // Top cap (+Y normal; CCW looking down from +Y means angle DECREASING: +X -> -Z -> -X -> +Z)
    let top_center = verts.len() as u32;
    verts.push(Vertex::new(
        [0.0, half_height, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5],
    ));
    let top_ring = verts.len() as u32;
    for s in 0..=seg {
        let u = s as f32 / seg as f32;
        let theta = u * 2.0 * PI;
        let (sin_t, cos_t) = dmath::sin_cos(theta);
        verts.push(Vertex::new(
            [cos_t * radius, half_height, sin_t * radius],
            [0.0, 1.0, 0.0],
            [0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t],
        ));
    }
    for s in 0..seg {
        indices.extend_from_slice(&[top_center, top_ring + s + 1, top_ring + s]);
    }

    // Bottom cap (-Y normal; CCW looking up from -Y means angle INCREASING)
    let bot_center = verts.len() as u32;
    verts.push(Vertex::new(
        [0.0, -half_height, 0.0],
        [0.0, -1.0, 0.0],
        [0.5, 0.5],
    ));
    let bot_ring = verts.len() as u32;
    for s in 0..=seg {
        let u = s as f32 / seg as f32;
        let theta = u * 2.0 * PI;
        let (sin_t, cos_t) = dmath::sin_cos(theta);
        verts.push(Vertex::new(
            [cos_t * radius, -half_height, sin_t * radius],
            [0.0, -1.0, 0.0],
            [0.5 + 0.5 * cos_t, 0.5 - 0.5 * sin_t],
        ));
    }
    for s in 0..seg {
        indices.extend_from_slice(&[bot_center, bot_ring + s, bot_ring + s + 1]);
    }

    MeshData {
        vertices: verts,
        indices,
    }
}

/// Vertical capsule centered at origin (total height `2 * (half_height + radius)`).
///
/// Tessellation counts are clamped to `3..=MAX_PRIMITIVE_DETAIL` / `2..=MAX_PRIMITIVE_DETAIL`.
pub fn build_capsule(radius: f32, half_height: f32, segments: u16, hemi_rings: u16) -> MeshData {
    let seg = u32::from(segments.clamp(3, crate::ir::MAX_PRIMITIVE_DETAIL));
    let hr = u32::from(hemi_rings.clamp(2, crate::ir::MAX_PRIMITIVE_DETAIL));
    // Rows: top hemisphere (0..=hr, y offset +half_height) + bottom hemisphere (0..=hr, y offset -half_height)
    let mut ring_specs: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(2 * (hr as usize) + 2);
    for r in 0..=hr {
        let t = r as f32 / hr as f32;
        let phi = t * (PI * 0.5);
        let (sin_p, cos_p) = dmath::sin_cos(phi);
        ring_specs.push((sin_p * radius, half_height + cos_p * radius, sin_p, cos_p));
    }
    for r in 0..=hr {
        let t = r as f32 / hr as f32;
        let phi = PI * 0.5 + t * (PI * 0.5);
        let (sin_p, cos_p) = dmath::sin_cos(phi);
        ring_specs.push((sin_p * radius, -half_height + cos_p * radius, sin_p, cos_p));
    }

    let total_rows = ring_specs.len() as u32;
    let mut verts = Vec::with_capacity((total_rows as usize) * ((seg as usize) + 1));
    let mut indices = Vec::with_capacity(((total_rows as usize) - 1) * (seg as usize) * 6);

    for (row_idx, &(rad, y, n_rad, ny)) in ring_specs.iter().enumerate() {
        let v = row_idx as f32 / (total_rows - 1) as f32;
        for s in 0..=seg {
            let u = s as f32 / seg as f32;
            let theta = u * 2.0 * PI;
            let (sin_t, cos_t) = dmath::sin_cos(theta);
            verts.push(Vertex::new(
                [rad * cos_t, y, rad * sin_t],
                [n_rad * cos_t, ny, n_rad * sin_t],
                [u, v],
            ));
        }
    }

    let stride = seg + 1;
    for r in 0..(total_rows - 1) {
        for s in 0..seg {
            let a = r * stride + s;
            let b = a + 1;
            let c = (r + 1) * stride + s;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    MeshData {
        vertices: verts,
        indices,
    }
}

/// Horizontal ground plane in XZ at `y = 0`, normal `+Y`, extents `[-half_extents, +half_extents]`.
///
/// `subdivisions` is clamped to `1..=MAX_PRIMITIVE_DETAIL`.
pub fn build_plane(half_extents: Vec2, subdivisions: u16) -> MeshData {
    let sub = u32::from(subdivisions.clamp(1, crate::ir::MAX_PRIMITIVE_DETAIL));
    let cols = sub + 1;
    let mut verts = Vec::with_capacity((cols as usize) * (cols as usize));
    let mut indices = Vec::with_capacity((sub as usize) * (sub as usize) * 6);

    for iz in 0..=sub {
        let tz = iz as f32 / sub as f32;
        let z = -half_extents.y + tz * (2.0 * half_extents.y);
        for ix in 0..=sub {
            let tx = ix as f32 / sub as f32;
            let x = -half_extents.x + tx * (2.0 * half_extents.x);
            verts.push(Vertex::new([x, 0.0, z], [0.0, 1.0, 0.0], [tx, tz]));
        }
    }

    for iz in 0..sub {
        for ix in 0..sub {
            let a = iz * cols + ix; // (-x, -z)
            let b = a + 1; // (+x, -z)
            let c = (iz + 1) * cols + ix; // (-x, +z)
            let d = c + 1; // (+x, +z)
            // CCW when viewed from +Y: a -> c -> d and a -> d -> b
            indices.extend_from_slice(&[a, c, d, a, d, b]);
        }
    }

    MeshData {
        vertices: verts,
        indices,
    }
}
