//! Renderer-owned, byte-bounded deterministic LRU cache for custom GPU meshes
//! (`vb`, `ib`, optional `skin_vb`, and optional `lm_vb`) with split geometry,
//! skin-influence, and lightmap-UV content hashing plus atomic staging/commit semantics.

use super::{
    GpuMesh, MAX_CUSTOM_MESH_FRAME_BYTES, upload_lightmap_uv_vb, upload_mesh, upload_skin_vb,
};
use crate::ir::{MAX_CUSTOM_MESHES, PreparedFrame, render_err};
use scrim_core::Error;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum distinct custom mesh keys resident on one [`super::Renderer`].
pub const MAX_CACHED_CUSTOM_MESHES: usize = MAX_CUSTOM_MESHES;
/// Maximum resident GPU vertex/index/skin-influence/lightmap-UV bytes for cached custom meshes (`128 MiB`).
pub const MAX_CUSTOM_MESH_CACHE_BYTES: u64 = MAX_CUSTOM_MESH_FRAME_BYTES;

struct CachedCustomMesh {
    mesh_hash: [u64; 2],
    vertex_count: usize,
    index_count: usize,
    skin_hash: Option<[u64; 2]>,
    lightmap_uv_hash: Option<[u64; 2]>,
    gpu: GpuMesh,
    /// Resident GPU bytes (`vb + ib + skin_vb + lm_vb`).
    bytes: u64,
    /// Portion of `bytes` attributable to `gpu.skin_vb` (`0` if unskinned).
    skin_bytes: u64,
    /// Portion of `bytes` attributable to `gpu.lm_vb` (`0` if no lightmap UV1 buffer).
    lightmap_uv_bytes: u64,
    last_used: u64,
}

struct StagedFullMesh {
    mesh_hash: [u64; 2],
    vertex_count: usize,
    index_count: usize,
    skin_hash: Option<[u64; 2]>,
    lightmap_uv_hash: Option<[u64; 2]>,
    gpu: GpuMesh,
    bytes: u64,
    skin_bytes: u64,
    lightmap_uv_bytes: u64,
}

struct StagedStreamUpgrade {
    skin: Option<([u64; 2], wgpu::Buffer, u64)>,
    lightmap: Option<([u64; 2], wgpu::Buffer, u64)>,
}

/// Fallible staging output built against an immutable `&CustomMeshCache`.
///
/// Dropping without calling [`CustomMeshCache::commit`] leaves the cache
/// completely untouched (preserving prior entries and LRU ordering on error).
pub(super) struct CustomMeshStage {
    referenced: BTreeSet<String>,
    referenced_skinned: BTreeSet<String>,
    referenced_lightmap: BTreeSet<String>,
    pub(super) hits: usize,
    pub(super) misses: usize,
    pub(super) rehash_bytes: u64,
    staged_full: BTreeMap<String, StagedFullMesh>,
    staged_stream_upgrades: BTreeMap<String, StagedStreamUpgrade>,
}

pub(super) struct CustomMeshCache {
    entries: BTreeMap<String, CachedCustomMesh>,
    bytes: u64,
    seq: u64,
    max_bytes: u64,
    max_entries: usize,
}

impl CustomMeshCache {
    pub(super) fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            bytes: 0,
            seq: 0,
            max_bytes: MAX_CUSTOM_MESH_CACHE_BYTES,
            max_entries: MAX_CACHED_CUSTOM_MESHES,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    #[inline]
    pub(super) fn get(&self, name: &str) -> Option<&GpuMesh> {
        self.entries.get(name).map(|e| &e.gpu)
    }

    #[cfg(test)]
    pub(super) fn set_limits(&mut self, max_bytes: u64, max_entries: usize) {
        self.max_bytes = max_bytes;
        self.max_entries = max_entries;
    }

    /// Validates per-frame custom mesh budgets and uploads ONLY cache misses
    /// (or auxiliary skin-influence / lightmap-UV1 stream upgrades) into a local
    /// staging struct without mutating the resident cache.
    pub(super) fn stage(
        &self,
        device: &wgpu::Device,
        prepared: &PreparedFrame<'_>,
        referenced_custom: &BTreeSet<&str>,
        referenced_skinned_custom: &BTreeSet<&str>,
        referenced_lightmap_custom: &BTreeSet<&str>,
    ) -> Result<CustomMeshStage, Error> {
        if referenced_custom.len() > self.max_entries {
            return Err(render_err(format!(
                "referenced custom mesh count ({}) exceeds cache limit {}",
                referenced_custom.len(),
                self.max_entries
            )));
        }

        let frame = prepared.frame();
        let mut custom_bytes_total = 0u64;
        for &name in referenced_custom {
            let mesh = frame
                .custom_mesh(name)
                .ok_or_else(|| render_err(format!("referenced custom mesh {name:?} missing")))?;
            let skin_bytes = if referenced_skinned_custom.contains(name) {
                let inf = frame.skin_influences.get(name).ok_or_else(|| {
                    render_err(format!(
                        "referenced skinned custom mesh {name:?} missing skin_influences"
                    ))
                })?;
                inf.byte_size() as u64
            } else {
                0
            };
            let lm_bytes = if referenced_lightmap_custom.contains(name) {
                let lm = frame.lightmap_uvs.get(name).ok_or_else(|| {
                    render_err(format!(
                        "referenced lightmapped custom mesh {name:?} missing lightmap_uvs"
                    ))
                })?;
                lm.byte_size() as u64
            } else {
                0
            };
            let mesh_bytes = mesh
                .raw_byte_size()
                .saturating_add(skin_bytes)
                .saturating_add(lm_bytes);
            custom_bytes_total = custom_bytes_total.saturating_add(mesh_bytes);
            if custom_bytes_total > self.max_bytes {
                return Err(render_err(format!(
                    "referenced custom meshes ({custom_bytes_total} bytes) exceed per-frame budget {} bytes",
                    self.max_bytes
                )));
            }
        }

        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut rehash_bytes = 0u64;
        let mut staged_full = BTreeMap::new();
        let mut staged_stream_upgrades = BTreeMap::new();

        for &name in referenced_custom {
            let mesh = frame
                .custom_mesh(name)
                .ok_or_else(|| render_err(format!("referenced custom mesh {name:?} missing")))?;
            let req_skin = if referenced_skinned_custom.contains(name) {
                Some(&frame.skin_influences[name])
            } else {
                None
            };
            let req_lm = if referenced_lightmap_custom.contains(name) {
                Some(&frame.lightmap_uvs[name])
            } else {
                None
            };
            let (mhash, hashed_bytes) = prepared
                .custom_mesh_hash(name)
                .unwrap_or_else(|| (mesh.content_hash(), mesh.raw_byte_size()));
            rehash_bytes = rehash_bytes.saturating_add(hashed_bytes);
            let shash = req_skin.map(|inf| inf.content_hash());
            let lm_hash = req_lm.map(|lm| lm.content_hash());
            let base_bytes = mesh.raw_byte_size();
            let skin_bytes = req_skin.map_or(0, |inf| inf.byte_size() as u64);
            let lm_bytes = req_lm.map_or(0, |lm| lm.byte_size() as u64);

            if let Some(cached) = self.entries.get(name)
                && cached.mesh_hash == mhash
                && cached.vertex_count == mesh.vertices.len()
                && cached.index_count == mesh.indices.len()
            {
                let need_skin = req_skin.is_some() && cached.skin_hash != shash;
                let need_lm = req_lm.is_some() && cached.lightmap_uv_hash != lm_hash;
                if !need_skin && !need_lm {
                    hits += 1;
                    continue;
                }
                // Geometry matches; upload only changed auxiliary vertex streams in place.
                let skin_upg = if need_skin {
                    let inf = req_skin.expect("req_skin checked Some");
                    let skin_vb =
                        upload_skin_vb(device, name, mesh.vertices.len(), inf.influences())?;
                    Some((shash.expect("shash checked Some"), skin_vb, skin_bytes))
                } else {
                    None
                };
                let lm_upg = if need_lm {
                    let lm = req_lm.expect("req_lm checked Some");
                    let lm_vb = upload_lightmap_uv_vb(device, name, mesh.vertices.len(), lm.uvs())?;
                    Some((lm_hash.expect("lm_hash checked Some"), lm_vb, lm_bytes))
                } else {
                    None
                };
                misses += 1;
                staged_stream_upgrades.insert(
                    name.to_string(),
                    StagedStreamUpgrade {
                        skin: skin_upg,
                        lightmap: lm_upg,
                    },
                );
                continue;
            }

            let gpu = upload_mesh(
                device,
                name,
                mesh,
                req_skin.map(|inf| inf.influences()),
                req_lm.map(|lm| lm.uvs()),
            )?;
            misses += 1;
            staged_full.insert(
                name.to_string(),
                StagedFullMesh {
                    mesh_hash: mhash,
                    vertex_count: mesh.vertices.len(),
                    index_count: mesh.indices.len(),
                    skin_hash: shash,
                    lightmap_uv_hash: lm_hash,
                    gpu,
                    bytes: base_bytes
                        .saturating_add(skin_bytes)
                        .saturating_add(lm_bytes),
                    skin_bytes,
                    lightmap_uv_bytes: lm_bytes,
                },
            );
        }

        Ok(CustomMeshStage {
            referenced: referenced_custom.iter().map(|&s| s.to_string()).collect(),
            referenced_skinned: referenced_skinned_custom
                .iter()
                .map(|&s| s.to_string())
                .collect(),
            referenced_lightmap: referenced_lightmap_custom
                .iter()
                .map(|&s| s.to_string())
                .collect(),
            hits,
            misses,
            rehash_bytes,
            staged_full,
            staged_stream_upgrades,
        })
    }

    /// Atomically commits a staged working set after all fallible frame checks pass,
    /// evicting cold entries in strict deterministic `(last_used, key)` LRU order.
    pub(super) fn commit(&mut self, stage: CustomMeshStage) {
        if stage.referenced.is_empty() {
            return;
        }
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;

        // 1. Remove entries being replaced by a full geometry miss so their old
        //    bytes do not double-count against the budget.
        for key in stage.staged_full.keys() {
            if let Some(old) = self.entries.remove(key) {
                self.bytes -= old.bytes;
            }
        }

        // 2. Apply auxiliary stream upgrades (`skin_vb` / `lm_vb`) to live entries in place.
        for (key, upg) in stage.staged_stream_upgrades {
            if let Some(entry) = self.entries.get_mut(&key) {
                let mut next_bytes = entry.bytes;
                if let Some((skin_hash, skin_vb, skin_bytes)) = upg.skin {
                    next_bytes = next_bytes
                        .saturating_sub(entry.skin_bytes)
                        .saturating_add(skin_bytes);
                    entry.gpu.skin_vb = Some(skin_vb);
                    entry.skin_hash = Some(skin_hash);
                    entry.skin_bytes = skin_bytes;
                }
                if let Some((lm_hash, lm_vb, lm_bytes)) = upg.lightmap {
                    next_bytes = next_bytes
                        .saturating_sub(entry.lightmap_uv_bytes)
                        .saturating_add(lm_bytes);
                    entry.gpu.lm_vb = Some(lm_vb);
                    entry.lightmap_uv_hash = Some(lm_hash);
                    entry.lightmap_uv_bytes = lm_bytes;
                }
                self.bytes = self
                    .bytes
                    .saturating_sub(entry.bytes)
                    .saturating_add(next_bytes);
                entry.bytes = next_bytes;
                entry.last_used = seq;
            }
        }

        // 3. Touch all pure hits so they cannot be evicted as cold entries.
        for key in &stage.referenced {
            if let Some(entry) = self.entries.get_mut(key) {
                entry.last_used = seq;
            }
        }

        let staged_bytes: u64 = stage.staged_full.values().map(|s| s.bytes).sum();
        let mut projected_count = self.entries.len() + stage.staged_full.len();
        let mut projected_bytes = self.bytes.saturating_add(staged_bytes);

        // 4. Evict cold entries deterministically by `(last_used, key)` in O(N log N).
        if projected_count > self.max_entries || projected_bytes > self.max_bytes {
            let mut victims: Vec<(u64, String)> = self
                .entries
                .iter()
                .filter(|(k, _)| !stage.referenced.contains(k.as_str()))
                .map(|(k, e)| (e.last_used, k.clone()))
                .collect();
            victims.sort_unstable();
            for (_, victim_key) in victims {
                if projected_count <= self.max_entries && projected_bytes <= self.max_bytes {
                    break;
                }
                if let Some(removed) = self.entries.remove(&victim_key) {
                    self.bytes -= removed.bytes;
                    projected_bytes -= removed.bytes;
                    projected_count -= 1;
                }
            }
        }

        // 5. If live hits still carry old unused `skin_vb` or `lm_vb` buffers that push
        //    projected bytes over budget, strip those unused streams deterministically.
        if projected_bytes > self.max_bytes {
            let strip_skin_keys: Vec<String> = self
                .entries
                .iter()
                .filter(|(k, e)| e.skin_bytes > 0 && !stage.referenced_skinned.contains(k.as_str()))
                .map(|(k, _)| k.clone())
                .collect();
            for key in strip_skin_keys {
                if projected_bytes <= self.max_bytes {
                    break;
                }
                if let Some(entry) = self.entries.get_mut(&key) {
                    let freed = entry.skin_bytes;
                    entry.gpu.skin_vb = None;
                    entry.skin_hash = None;
                    entry.bytes -= freed;
                    entry.skin_bytes = 0;
                    self.bytes -= freed;
                    projected_bytes -= freed;
                }
            }
        }
        if projected_bytes > self.max_bytes {
            let strip_lm_keys: Vec<String> = self
                .entries
                .iter()
                .filter(|(k, e)| {
                    e.lightmap_uv_bytes > 0 && !stage.referenced_lightmap.contains(k.as_str())
                })
                .map(|(k, _)| k.clone())
                .collect();
            for key in strip_lm_keys {
                if projected_bytes <= self.max_bytes {
                    break;
                }
                if let Some(entry) = self.entries.get_mut(&key) {
                    let freed = entry.lightmap_uv_bytes;
                    entry.gpu.lm_vb = None;
                    entry.lightmap_uv_hash = None;
                    entry.bytes -= freed;
                    entry.lightmap_uv_bytes = 0;
                    self.bytes -= freed;
                    projected_bytes -= freed;
                }
            }
        }

        // 6. Insert all newly staged full meshes.
        for (key, staged) in stage.staged_full {
            self.bytes += staged.bytes;
            self.entries.insert(
                key,
                CachedCustomMesh {
                    mesh_hash: staged.mesh_hash,
                    vertex_count: staged.vertex_count,
                    index_count: staged.index_count,
                    skin_hash: staged.skin_hash,
                    lightmap_uv_hash: staged.lightmap_uv_hash,
                    gpu: staged.gpu,
                    bytes: staged.bytes,
                    skin_bytes: staged.skin_bytes,
                    lightmap_uv_bytes: staged.lightmap_uv_bytes,
                    last_used: seq,
                },
            );
        }

        debug_assert_eq!(
            self.bytes,
            self.entries.values().map(|e| e.bytes).sum::<u64>()
        );
        debug_assert!(self.entries.len() <= self.max_entries);
        debug_assert!(self.bytes <= self.max_bytes);
    }
}
