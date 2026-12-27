//! Node DAG validation, pure-`f64` TRS / matrix decomposition, deterministic name
//! disambiguation, topological skin ordering, and explicit glTF inverse bind matrix
//! validation (`scrim-gltf::node_dag`).

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::bits::canonical_f32;
use scrim_math::dmath::max_f64;

use crate::accessor::read_mat4_f32;
use crate::schema::GltfRoot;
use crate::{GltfNodeInfo, GltfSkinAsset, MAX_JOINTS, MAX_NODE_DEPTH, asset_err};

const MAX_NAME_BYTES: usize = 128;
const MAX_NODE_COORD: f64 = 1.0e4;
/// Minimum positive per-axis scale (`1e-3`), guaranteeing `det >= 1e-9 >> 1e-12`
/// so TRS nodes, `matrix`-encoded nodes, fallback IBMs, `Skeleton::new_with_inverse_bind_mats`,
/// and `scrim-render` skin palettes agree cleanly at the boundary.
const MIN_NODE_SCALE: f64 = 1.0e-3;
const MAX_NODE_SCALE: f64 = 1.0e3;

#[inline]
fn c0(x: f32) -> f32 {
    canonical_f32(x)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Truncates `s` to at most `max_bytes` UTF-8 bytes without splitting a scalar value.
pub(crate) fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Deterministically produces a unique `1..=128`-byte UTF-8 name.
pub(crate) fn disambiguate_name(
    raw: Option<&str>,
    prefix: &str,
    index: usize,
    used: &mut BTreeSet<String>,
) -> String {
    let base = match raw.map(str::trim) {
        Some(s) if !s.is_empty() => truncate_utf8(s, MAX_NAME_BYTES).to_string(),
        _ => format!("{prefix}_{index}"),
    };
    if used.insert(base.clone()) {
        return base;
    }
    let suffix = format!("__{index}");
    let head = truncate_utf8(&base, MAX_NAME_BYTES.saturating_sub(suffix.len()));
    let mut cand = format!("{head}{suffix}");
    let mut extra = 0usize;
    while !used.insert(cand.clone()) {
        extra += 1;
        let sfx = format!("__{index}_{extra}");
        let h = truncate_utf8(&base, MAX_NAME_BYTES.saturating_sub(sfx.len()));
        cand = format!("{h}{sfx}");
    }
    cand
}

/// Extracts unit quaternion `[x, y, z, w]` from proper rotation matrix columns `[c0, c1, c2]`
/// via Shepperd's method in pure `f64` (zero trig calls, canonical `w >= 0` hemisphere).
fn mat3_cols_to_quat_xyzw(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> [f64; 4] {
    let (m00, m10, m20) = (c0[0], c0[1], c0[2]);
    let (m01, m11, m21) = (c1[0], c1[1], c1[2]);
    let (m02, m12, m22) = (c2[0], c2[1], c2[2]);
    let tr = (m00 + m11) + m22;

    let raw = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 >= m11 && m00 >= m22 {
        let s = ((1.0 + m00) - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 >= m22 {
        let s = ((1.0 + m11) - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = ((1.0 + m22) - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };

    let l = ((raw[0] * raw[0] + raw[1] * raw[1]) + (raw[2] * raw[2] + raw[3] * raw[3])).sqrt();
    let inv = if l > 0.0 { 1.0 / l } else { 1.0 };
    let mut q = [raw[0] * inv, raw[1] * inv, raw[2] * inv, raw[3] * inv];
    if q[3] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    q
}

type LocalTrsTuple = ([f32; 3], [f32; 4], [f32; 3]);

/// Decomposes a column-major 4×4 glTF node matrix into `(translation, rotation_xyzw, scale)`,
/// rejecting non-affine matrices, reflections/negative scales, and shear (`|dot(u_i, u_j)| > 1e-4`).
fn decompose_matrix_trs(m: [f32; 16], node_idx: usize) -> Result<LocalTrsTuple, Error> {
    if m.iter().any(|x| !x.is_finite()) {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] matrix contains non-finite entries"
        )));
    }
    if m[3].abs() > 1e-4 || m[7].abs() > 1e-4 || m[11].abs() > 1e-4 || (m[15] - 1.0).abs() > 1e-4 {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] matrix must be affine with bottom row [0, 0, 0, 1]"
        )));
    }
    let t = [m[12] as f64, m[13] as f64, m[14] as f64];
    if t.iter().any(|&v| v.abs() > MAX_NODE_COORD) {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] matrix translation exceeds +/-{MAX_NODE_COORD}"
        )));
    }

    let col0 = [m[0] as f64, m[1] as f64, m[2] as f64];
    let col1 = [m[4] as f64, m[5] as f64, m[6] as f64];
    let col2 = [m[8] as f64, m[9] as f64, m[10] as f64];

    let det = dot3(col0, cross3(col1, col2));
    if !det.is_finite() || det <= 1.0e-12 {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] matrix has non-positive or degenerate determinant {det} (reflections/negative scales are unsupported)"
        )));
    }

    let s0 = dot3(col0, col0).sqrt();
    let s1 = dot3(col1, col1).sqrt();
    let s2 = dot3(col2, col2).sqrt();
    for (axis, sv) in [s0, s1, s2].into_iter().enumerate() {
        if !(MIN_NODE_SCALE..=MAX_NODE_SCALE).contains(&sv) {
            return Err(asset_err(format!(
                "glTF node[{node_idx}] matrix scale[{axis}] = {sv} outside [{MIN_NODE_SCALE}, {MAX_NODE_SCALE}]"
            )));
        }
    }

    let u0 = [col0[0] / s0, col0[1] / s0, col0[2] / s0];
    let u1 = [col1[0] / s1, col1[1] / s1, col1[2] / s1];
    let u2 = [col2[0] / s2, col2[1] / s2, col2[2] / s2];
    let max_shear = max_f64(
        dot3(u0, u1).abs(),
        max_f64(dot3(u0, u2).abs(), dot3(u1, u2).abs()),
    );
    if max_shear > 1.0e-4 {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] matrix contains shear (max |dot| = {max_shear:.6} > 1e-4)"
        )));
    }

    // Re-orthonormalize u2 = u0 x u1 for clean Shepperd extraction.
    let u2_orth = cross3(u0, u1);
    let q = mat3_cols_to_quat_xyzw(u0, u1, u2_orth);
    Ok((
        [c0(t[0] as f32), c0(t[1] as f32), c0(t[2] as f32)],
        [
            c0(q[0] as f32),
            c0(q[1] as f32),
            c0(q[2] as f32),
            c0(q[3] as f32),
        ],
        [c0(s0 as f32), c0(s1 as f32), c0(s2 as f32)],
    ))
}

fn validate_trs_fields(
    t: [f32; 3],
    r: [f32; 4],
    s: [f32; 3],
    node_idx: usize,
) -> Result<LocalTrsTuple, Error> {
    for &v in &t {
        if !v.is_finite() || (v as f64).abs() > MAX_NODE_COORD {
            return Err(asset_err(format!(
                "glTF node[{node_idx}] translation {t:?} must be finite within +/-{MAX_NODE_COORD}"
            )));
        }
    }
    for &v in &s {
        if !v.is_finite() || !(MIN_NODE_SCALE..=MAX_NODE_SCALE).contains(&(v as f64)) {
            return Err(asset_err(format!(
                "glTF node[{node_idx}] scale {s:?} must be finite within [{MIN_NODE_SCALE}, {MAX_NODE_SCALE}]"
            )));
        }
    }
    if r.iter().any(|x| !x.is_finite()) {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] rotation {r:?} must be finite"
        )));
    }
    let l2 = ((r[0] as f64) * (r[0] as f64) + (r[1] as f64) * (r[1] as f64))
        + ((r[2] as f64) * (r[2] as f64) + (r[3] as f64) * (r[3] as f64));
    if l2 <= 1.0e-12 {
        return Err(asset_err(format!(
            "glTF node[{node_idx}] rotation quaternion has zero length"
        )));
    }
    let inv = 1.0 / l2.sqrt();
    let mut q = [
        (r[0] as f64) * inv,
        (r[1] as f64) * inv,
        (r[2] as f64) * inv,
        (r[3] as f64) * inv,
    ];
    if q[3] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    Ok((
        [c0(t[0]), c0(t[1]), c0(t[2])],
        [
            c0(q[0] as f32),
            c0(q[1] as f32),
            c0(q[2] as f32),
            c0(q[3] as f32),
        ],
        [c0(s[0]), c0(s[1]), c0(s[2])],
    ))
}

/// Validates and builds the full node table (acyclic DAG, depth <= `MAX_NODE_DEPTH`,
/// unique disambiguated names, validated local TRS).
pub(crate) fn build_nodes(doc: &GltfRoot) -> Result<Vec<GltfNodeInfo>, Error> {
    let n = doc.nodes.len();
    let mut parents: Vec<Option<usize>> = vec![None; n];

    for (ni, node) in doc.nodes.iter().enumerate() {
        if let Some(m) = node.mesh
            && m >= doc.meshes.len()
        {
            return Err(asset_err(format!(
                "glTF node[{ni}] mesh {m} out of bounds for {} meshes",
                doc.meshes.len()
            )));
        }
        if let Some(s) = node.skin
            && s >= doc.skins.len()
        {
            return Err(asset_err(format!(
                "glTF node[{ni}] skin {s} out of bounds for {} skins",
                doc.skins.len()
            )));
        }
        for &child in &node.children {
            if child >= n {
                return Err(asset_err(format!(
                    "glTF node[{ni}] child {child} out of bounds for {n} nodes"
                )));
            }
            if child == ni {
                return Err(asset_err(format!("glTF node[{ni}] is a child of itself")));
            }
            if parents[child].is_some() {
                return Err(asset_err(format!(
                    "glTF node[{child}] has multiple parents (not a tree/forest)"
                )));
            }
            parents[child] = Some(ni);
        }
    }

    // Cycle & max-depth check walking parent chains (strictly O(N * MAX_NODE_DEPTH)).
    for ni in 0..n {
        let mut cur = parents[ni];
        let mut depth = 0usize;
        while let Some(p) = cur {
            depth += 1;
            if depth > MAX_NODE_DEPTH {
                return Err(asset_err(format!(
                    "glTF node hierarchy cycle or depth > MAX_NODE_DEPTH={MAX_NODE_DEPTH} at node[{ni}]"
                )));
            }
            if p == ni {
                return Err(asset_err(format!(
                    "glTF node hierarchy contains cycle involving node[{ni}]"
                )));
            }
            cur = parents[p];
        }
    }

    let mut used_names = BTreeSet::new();
    let mut out = Vec::with_capacity(n);
    for (ni, node) in doc.nodes.iter().enumerate() {
        if node.matrix.is_some()
            && (node.translation.is_some() || node.rotation.is_some() || node.scale.is_some())
        {
            return Err(asset_err(format!(
                "glTF node[{ni}] specifies both `matrix` and TRS properties (disallowed by glTF 2.0 §3.7.2.1)"
            )));
        }
        let (translation, rotation_xyzw, scale) = match node.matrix {
            Some(m) => decompose_matrix_trs(m, ni)?,
            None => validate_trs_fields(
                node.translation.unwrap_or([0.0, 0.0, 0.0]),
                node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]),
                node.scale.unwrap_or([1.0, 1.0, 1.0]),
                ni,
            )?,
        };
        let name = disambiguate_name(node.name.as_deref(), "node", ni, &mut used_names);
        out.push(GltfNodeInfo {
            node_index: ni,
            name,
            parent: parents[ni],
            children: node.children.clone(),
            translation,
            rotation_xyzw,
            scale,
            mesh: node.mesh,
            skin: node.skin,
        });
    }
    Ok(out)
}

/// Column-major 4×4 TRS matrix in `f64`.
fn trs_to_mat4_f64(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> [[f64; 4]; 4] {
    let (x, y, z, w) = (q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    let (sx, sy, sz) = (s[0] as f64, s[1] as f64, s[2] as f64);

    [
        [
            (1.0 - 2.0 * (yy + zz)) * sx,
            (2.0 * (xy + wz)) * sx,
            (2.0 * (xz - wy)) * sx,
            0.0,
        ],
        [
            (2.0 * (xy - wz)) * sy,
            (1.0 - 2.0 * (xx + zz)) * sy,
            (2.0 * (yz + wx)) * sy,
            0.0,
        ],
        [
            (2.0 * (xz + wy)) * sz,
            (2.0 * (yz - wx)) * sz,
            (1.0 - 2.0 * (xx + yy)) * sz,
            0.0,
        ],
        [t[0] as f64, t[1] as f64, t[2] as f64, 1.0],
    ]
}

fn mat4_mul_f64(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0_f64; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                (a[0][r] * b[c][0] + a[1][r] * b[c][1]) + (a[2][r] * b[c][2] + a[3][r] * b[c][3]);
        }
    }
    out
}

/// Exact inverse of an affine column-major 4×4 matrix in `f64`, returned as canonical `[f32; 16]`.
fn invert_affine_mat4_f64(m: [[f64; 4]; 4]) -> Result<[f32; 16], Error> {
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    let t = [m[3][0], m[3][1], m[3][2]];

    let cof0 = cross3(c1, c2);
    let cof1 = cross3(c2, c0);
    let cof2 = cross3(c0, c1);
    let det = dot3(c0, cof0);
    if !det.is_finite() || det <= 1.0e-12 {
        return Err(asset_err(format!(
            "bind matrix is singular or non-positive (det = {det})"
        )));
    }
    let inv_d = 1.0 / det;
    // R^{-1} columns:
    let r0 = [cof0[0] * inv_d, cof1[0] * inv_d, cof2[0] * inv_d];
    let r1 = [cof0[1] * inv_d, cof1[1] * inv_d, cof2[1] * inv_d];
    let r2 = [cof0[2] * inv_d, cof1[2] * inv_d, cof2[2] * inv_d];
    let it = [
        -((r0[0] * t[0] + r1[0] * t[1]) + r2[0] * t[2]),
        -((r0[1] * t[0] + r1[1] * t[1]) + r2[1] * t[2]),
        -((r0[2] * t[0] + r1[2] * t[1]) + r2[2] * t[2]),
    ];

    let out = [
        c0_f(r0[0]),
        c0_f(r0[1]),
        c0_f(r0[2]),
        0.0,
        c0_f(r1[0]),
        c0_f(r1[1]),
        c0_f(r1[2]),
        0.0,
        c0_f(r2[0]),
        c0_f(r2[1]),
        c0_f(r2[2]),
        0.0,
        c0_f(it[0]),
        c0_f(it[1]),
        c0_f(it[2]),
        1.0,
    ];
    if out.iter().any(|x| !x.is_finite()) {
        return Err(asset_err("computed inverse bind matrix is non-finite"));
    }
    Ok(out)
}

#[inline]
fn c0_f(x: f64) -> f32 {
    canonical_f32(x as f32)
}

fn validate_ibm(m: [f32; 16], skin_idx: usize, joint_idx: usize) -> Result<[f32; 16], Error> {
    if m.iter().any(|x| !x.is_finite()) {
        return Err(asset_err(format!(
            "glTF skin[{skin_idx}] inverseBindMatrices[{joint_idx}] contains non-finite entries"
        )));
    }
    if m[3].abs() > 1e-4 || m[7].abs() > 1e-4 || m[11].abs() > 1e-4 || (m[15] - 1.0).abs() > 1e-4 {
        return Err(asset_err(format!(
            "glTF skin[{skin_idx}] inverseBindMatrices[{joint_idx}] must be affine with bottom row [0, 0, 0, 1]"
        )));
    }
    let c0v = [m[0] as f64, m[1] as f64, m[2] as f64];
    let c1v = [m[4] as f64, m[5] as f64, m[6] as f64];
    let c2v = [m[8] as f64, m[9] as f64, m[10] as f64];
    let det = dot3(c0v, cross3(c1v, c2v));
    if !det.is_finite() || det <= 1.0e-12 {
        return Err(asset_err(format!(
            "glTF skin[{skin_idx}] inverseBindMatrices[{joint_idx}] has non-positive or degenerate determinant {det}"
        )));
    }
    let mut clean = [0.0_f32; 16];
    for (dst, &src) in clean.iter_mut().zip(m.iter()) {
        *dst = c0(src);
    }
    clean[3] = 0.0;
    clean[7] = 0.0;
    clean[11] = 0.0;
    clean[15] = 1.0;
    Ok(clean)
}

/// Builds topologically ordered [`GltfSkinAsset`]s (including `scrim_anim::Skeleton`
/// when `feature = "anim"` is enabled) with deterministic joint-to-bone remapping.
pub(crate) fn build_skins(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    nodes: &[GltfNodeInfo],
) -> Result<Vec<GltfSkinAsset>, Error> {
    let mut used_skin_names = BTreeSet::new();
    let mut skins_out = Vec::with_capacity(doc.skins.len());

    for (si, skin) in doc.skins.iter().enumerate() {
        let skin_name = disambiguate_name(skin.name.as_deref(), "skin", si, &mut used_skin_names);

        // Validate skin.skeleton if specified.
        if let Some(skel_root) = skin.skeleton
            && skel_root >= nodes.len()
        {
            return Err(asset_err(format!(
                "glTF skin[{si}] skeleton root node {skel_root} out of bounds for {} nodes",
                nodes.len()
            )));
        }

        // Validate unique in-bounds joint node indices.
        let mut raw_joint_set = BTreeSet::new();
        for (ji, &node_idx) in skin.joints.iter().enumerate() {
            if node_idx >= nodes.len() {
                return Err(asset_err(format!(
                    "glTF skin[{si}] joints[{ji}] = {node_idx} out of bounds for {} nodes",
                    nodes.len()
                )));
            }
            if !raw_joint_set.insert(node_idx) {
                return Err(asset_err(format!(
                    "glTF skin[{si}] contains duplicate joint node {node_idx}"
                )));
            }
        }

        // Read optional explicit inverseBindMatrices in glTF joint order.
        let raw_ibms: Option<Vec<[f32; 16]>> = match skin.inverse_bind_matrices {
            Some(acc_idx) => {
                let mats = read_mat4_f32(doc, buffers, acc_idx, MAX_JOINTS)?;
                if mats.len() != skin.joints.len() {
                    return Err(asset_err(format!(
                        "glTF skin[{si}] inverseBindMatrices count {} != joints count {}",
                        mats.len(),
                        skin.joints.len()
                    )));
                }
                let mut clean = Vec::with_capacity(mats.len());
                for (ji, m) in mats.into_iter().enumerate() {
                    clean.push(validate_ibm(m, si, ji)?);
                }
                Some(clean)
            }
            None => None,
        };

        // Include any intermediate ancestor nodes between `skin.skeleton` (when an
        // ancestor of a joint) and `skin.joints`, AND always preserve intermediate
        // ancestors connecting any two joints in `skin.joints`.
        let mut included = raw_joint_set.clone();
        if let Some(root) = skin.skeleton {
            for &j_node in &skin.joints {
                let mut chain = Vec::new();
                let mut cur = nodes[j_node].parent;
                let mut reached_root = j_node == root;
                while let Some(p) = cur {
                    chain.push(p);
                    if p == root {
                        reached_root = true;
                        break;
                    }
                    cur = nodes[p].parent;
                }
                if reached_root {
                    for anc in chain {
                        included.insert(anc);
                    }
                }
            }
        }
        for &j_node in &skin.joints {
            let mut chain = Vec::new();
            let mut cur = nodes[j_node].parent;
            while let Some(p) = cur {
                if raw_joint_set.contains(&p) || included.contains(&p) {
                    for anc in &chain {
                        included.insert(*anc);
                    }
                    break;
                }
                chain.push(p);
                cur = nodes[p].parent;
            }
        }

        if included.len() > MAX_JOINTS {
            return Err(asset_err(format!(
                "glTF skin[{si}] topological bone count {} (with intermediate ancestors) exceeds MAX_JOINTS={MAX_JOINTS}",
                included.len()
            )));
        }

        // Deterministic Kahn topological sort with ascending glTF node index tie-breaking.
        let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();
        let mut children_in_skin: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &ni in &included {
            let p_in = nodes[ni].parent.filter(|p| included.contains(p));
            in_deg.insert(ni, usize::from(p_in.is_some()));
            if let Some(p) = p_in {
                children_in_skin.entry(p).or_default().push(ni);
            }
        }
        let mut ready: BTreeSet<usize> = in_deg
            .iter()
            .filter_map(|(&ni, &deg)| (deg == 0).then_some(ni))
            .collect();
        let mut topo_nodes = Vec::with_capacity(included.len());
        while let Some(ni) = ready.pop_first() {
            topo_nodes.push(ni);
            if let Some(kids) = children_in_skin.get(&ni) {
                for &k in kids {
                    ready.insert(k);
                }
            }
        }
        debug_assert_eq!(topo_nodes.len(), included.len());

        let mut node_to_bone: BTreeMap<usize, u16> = BTreeMap::new();
        for (bi, &ni) in topo_nodes.iter().enumerate() {
            node_to_bone.insert(ni, bi as u16);
        }

        // Map raw glTF joint index -> topological bone index.
        let mut raw_node_to_ibm: BTreeMap<usize, [f32; 16]> = BTreeMap::new();
        let mut gltf_joint_to_bone = Vec::with_capacity(skin.joints.len());
        for (ji, &ni) in skin.joints.iter().enumerate() {
            let bone_idx = *node_to_bone
                .get(&ni)
                .ok_or_else(|| asset_err("internal skin topological mapping error"))?;
            gltf_joint_to_bone.push(bone_idx);
            if let Some(ref ibms) = raw_ibms {
                raw_node_to_ibm.insert(ni, ibms[ji]);
            }
        }

        // Compute model-space bind matrices in topological order for fallback IBMs.
        let mut model_mats: Vec<[[f64; 4]; 4]> = Vec::with_capacity(topo_nodes.len());
        let mut inverse_bind_mats: Vec<[f32; 16]> = Vec::with_capacity(topo_nodes.len());
        for &ni in &topo_nodes {
            let info = &nodes[ni];
            let local_m = trs_to_mat4_f64(info.translation, info.rotation_xyzw, info.scale);
            let model_m = match info.parent.and_then(|p| node_to_bone.get(&p).copied()) {
                Some(p_bone) => mat4_mul_f64(model_mats[p_bone as usize], local_m),
                None => local_m,
            };
            model_mats.push(model_m);
            let ibm = match raw_node_to_ibm.get(&ni) {
                Some(&m) => m,
                None => invert_affine_mat4_f64(model_m)?,
            };
            inverse_bind_mats.push(ibm);
        }

        #[cfg(feature = "anim")]
        let skeleton = {
            use scrim_anim::{Bone, Skeleton, Trs};
            use scrim_math::glam::{Quat, Vec3};

            let mut bones = Vec::with_capacity(topo_nodes.len());
            for &ni in &topo_nodes {
                let info = &nodes[ni];
                let parent_bone = info.parent.and_then(|p| node_to_bone.get(&p).copied());
                let trs = Trs {
                    translation: Vec3::from_array(info.translation),
                    rotation: Quat::from_array(info.rotation_xyzw),
                    scale: Vec3::from_array(info.scale),
                };
                bones.push(Bone::new(info.name.clone(), parent_bone, trs));
            }
            Skeleton::new_with_inverse_bind_mats(
                skin_name.clone(),
                bones,
                inverse_bind_mats.clone(),
            )
            .map_err(|e| asset_err(format!("glTF skin[{si}] skeleton build failed: {e}")))?
        };

        skins_out.push(GltfSkinAsset {
            skin_index: si,
            name: skin_name,
            joint_nodes: topo_nodes,
            gltf_joint_to_bone,
            inverse_bind_mats,
            #[cfg(feature = "anim")]
            skeleton,
        });
    }

    Ok(skins_out)
}
