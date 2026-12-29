//! Immutable, pre-validated `Arc`-backed custom triangle meshes (`PreparedMesh`).

use super::{MAX_CUSTOM_MESHES, MAX_UV_MAGNITUDE};
use crate::mesh::{Aabb, MAX_INDICES_PER_MESH, MAX_VERTICES_PER_MESH, MeshData, Vertex};
use scrim_core::Error;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug)]
struct PreparedMeshInner {
    mesh: MeshData,
    content_hash: [u64; 2],
    ir_content_hash: [u64; 2],
    local_aabb: Aabb,
    uv_in_bounds: bool,
    min_normal_len_sq: f32,
    max_normal_len_sq: f32,
    raw_bytes: u64,
}

/// Validated, immutable, cheaply cloneable (`Arc`-backed) custom triangle mesh.
///
/// Precomputes mesh validation, local AABB, UV range check, and 128-bit content digests
/// once at construction so reusing static geometry across ticks in [`Frame::prepared_meshes`](super::Frame::prepared_meshes)
/// avoids both `Vec` cloning and per-frame CPU rehashing during GPU cache staging.
#[derive(Clone, Debug)]
pub struct PreparedMesh {
    inner: std::sync::Arc<PreparedMeshInner>,
}

impl PreparedMesh {
    /// Validates `mesh` and caches its local AABB, UV range check, normal-length bounds, and content hashes once.
    pub fn new(mesh: MeshData) -> Result<Self, Error> {
        mesh.validate("prepared_mesh")?;
        let local_aabb = mesh.local_aabb()?;
        let mut uv_in_bounds = true;
        let mut min_normal_len_sq = f32::INFINITY;
        let mut max_normal_len_sq = 0.0_f32;
        for v in &mesh.vertices {
            if uv_in_bounds && v.uv.iter().any(|c| c.abs() > MAX_UV_MAGNITUDE) {
                uv_in_bounds = false;
            }
            let n2 =
                (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1]) + v.normal[2] * v.normal[2];
            if n2 < min_normal_len_sq {
                min_normal_len_sq = n2;
            }
            if n2 > max_normal_len_sq {
                max_normal_len_sq = n2;
            }
        }
        let content_hash = mesh.content_hash();
        let ir_content_hash = mesh.ir_content_hash();
        let raw_bytes = mesh.raw_byte_size();
        Ok(Self {
            inner: std::sync::Arc::new(PreparedMeshInner {
                mesh,
                content_hash,
                ir_content_hash,
                local_aabb,
                uv_in_bounds,
                min_normal_len_sq,
                max_normal_len_sq,
                raw_bytes,
            }),
        })
    }

    /// Underlying validated [`MeshData`].
    #[inline]
    pub fn mesh(&self) -> &MeshData {
        &self.inner.mesh
    }

    /// Deterministic 128-bit content hash over raw vertex/index bytes and counts
    /// (matches `CustomMeshCache` invalidation verbatim).
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.inner.content_hash
    }

    /// Precomputed local-space bounding box of this mesh.
    #[inline]
    pub fn local_aabb(&self) -> Aabb {
        self.inner.local_aabb
    }

    /// Raw GPU vertex + index buffer byte size.
    #[inline]
    pub fn byte_size(&self) -> u64 {
        self.inner.raw_bytes
    }

    /// Number of vertices in this mesh.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.inner.mesh.vertices.len()
    }

    /// Number of triangle indices in this mesh.
    #[inline]
    pub fn index_count(&self) -> usize {
        self.inner.mesh.indices.len()
    }

    #[inline]
    pub(crate) fn uv_in_bounds(&self) -> bool {
        self.inner.uv_in_bounds
    }

    #[inline]
    pub(crate) fn normal_len_sq_range(&self) -> (f32, f32) {
        (self.inner.min_normal_len_sq, self.inner.max_normal_len_sq)
    }

    #[inline]
    pub(crate) fn ir_content_hash(&self) -> [u64; 2] {
        self.inner.ir_content_hash
    }
}

impl PartialEq for PreparedMesh {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.inner, &other.inner)
            || (self.inner.ir_content_hash == other.inner.ir_content_hash
                && self.inner.mesh == other.inner.mesh)
    }
}

impl Serialize for PreparedMesh {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.mesh().serialize(s)
    }
}

impl<'de> Deserialize<'de> for PreparedMesh {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MeshData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_mesh_vertices")]
            vertices: Vec<Vertex>,
            #[serde(deserialize_with = "bounded_mesh_indices")]
            indices: Vec<u32>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(MeshData {
            vertices: raw.vertices,
            indices: raw.indices,
        })
        .map_err(serde::de::Error::custom)
    }
}

fn bounded_mesh_vertices<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vertex>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<Vertex>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of mesh Vertex entries")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(v) = seq.next_element::<Vertex>()? {
                if out.len() == MAX_VERTICES_PER_MESH {
                    return Err(serde::de::Error::custom(format!(
                        "prepared mesh vertex count exceeds MAX_VERTICES_PER_MESH ({MAX_VERTICES_PER_MESH})"
                    )));
                }
                out.push(v);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

fn bounded_mesh_indices<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<u32>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of mesh u32 triangle indices")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(idx) = seq.next_element::<u32>()? {
                if out.len() == MAX_INDICES_PER_MESH {
                    return Err(serde::de::Error::custom(format!(
                        "prepared mesh index count exceeds MAX_INDICES_PER_MESH ({MAX_INDICES_PER_MESH})"
                    )));
                }
                out.push(idx);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

pub(super) fn bounded_prepared_meshes<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, PreparedMesh>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<String, PreparedMesh>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique prepared mesh names")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut meshes = BTreeMap::new();
            while let Some(key) = map.next_key::<String>()? {
                if meshes.len() == MAX_CUSTOM_MESHES {
                    return Err(serde::de::Error::custom(format!(
                        "prepared_meshes exceed MAX_CUSTOM_MESHES ({MAX_CUSTOM_MESHES})"
                    )));
                }
                if meshes.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate prepared_meshes key {key:?}"
                    )));
                }
                let mesh = map.next_value::<PreparedMesh>()?;
                meshes.insert(key, mesh);
            }
            Ok(meshes)
        }
    }
    d.deserialize_map(Registry)
}
