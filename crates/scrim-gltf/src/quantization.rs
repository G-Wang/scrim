//! Unconditional vertex-attribute and narrow `KHR_mesh_quantization` validation
//! for `scrim-gltf`.
//!
//! `scrim-render::MeshData` carries no vertex tangent stream (the PBR fragment shader
//! reconstructs the cotangent frame per fragment from surface normals and UVs), so
//! real-world 3D generators that quantize only `TANGENT` (`BYTE`/`SHORT` normalized `VEC4`)
//! on otherwise unquantized geometry can be imported safely once `"KHR_mesh_quantization"`
//! is declared in both `extensionsUsed` and `extensionsRequired`, the `TANGENT` accessor is
//! strictly validated, and a bounded warning is recorded in [`crate::GltfAsset::warnings`].
//!
//! Any quantized or non-core non-`TANGENT` attribute (`POSITION`, `NORMAL`, `TEXCOORD_*`,
//! `COLOR_*`, `JOINTS_0`/`JOINTS_1`, `WEIGHTS_0`/`WEIGHTS_1`, unknown non-`_` semantics, or
//! morph target deltas) as well as unsupported extra skinning influence sets (`JOINTS_2+`,
//! `WEIGHTS_2+`) fails loudly with an actionable `E-ASSET` diagnostic across all Cargo feature
//! combinations (whether or not `render` is enabled).

use scrim_core::Error;

use crate::accessor::{
    COMP_F32, COMP_I8, COMP_I16, COMP_U8, COMP_U16, COMP_U32, ValidatedTangentCache,
    validate_position_accessor_layout, validate_quantized_tangent_accessor,
};
use crate::schema::{AccessorDoc, GltfRoot, KHR_MESH_QUANTIZATION};
use crate::{asset_err, push_warning};

fn component_type_name(ct: u32) -> &'static str {
    match ct {
        COMP_I8 => "BYTE",
        COMP_U8 => "UNSIGNED_BYTE",
        COMP_I16 => "SHORT",
        COMP_U16 => "UNSIGNED_SHORT",
        COMP_U32 => "UNSIGNED_INT",
        COMP_F32 => "FLOAT",
        _ => "UNKNOWN",
    }
}

fn is_indexed_semantic(attr: &str, prefix: &str) -> bool {
    let Some(suffix) = attr.strip_prefix(prefix) else {
        return false;
    };
    suffix == "0"
        || (!suffix.is_empty()
            && !suffix.starts_with('0')
            && suffix.bytes().all(|b| b.is_ascii_digit()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttrLayoutKind {
    Core,
    QuantizedTangent,
    UnsupportedSkinSet,
    Unsupported,
}

fn classify_primitive_attribute(attr: &str, acc: &AccessorDoc) -> AttrLayoutKind {
    if attr.starts_with('_') {
        // Application-specific custom attributes (`_*`, glTF 2.0 §3.7.2.1) are outside
        // `KHR_mesh_quantization` and ignored by Scrim.
        return AttrLayoutKind::Core;
    }
    match attr {
        "POSITION" | "NORMAL" => {
            if acc.accessor_type == "VEC3" && acc.component_type == COMP_F32 && !acc.normalized {
                AttrLayoutKind::Core
            } else {
                AttrLayoutKind::Unsupported
            }
        }
        "TANGENT" => {
            if acc.accessor_type == "VEC4" && acc.component_type == COMP_F32 && !acc.normalized {
                AttrLayoutKind::Core
            } else if acc.accessor_type == "VEC4"
                && acc.normalized
                && matches!(acc.component_type, COMP_I8 | COMP_I16)
            {
                AttrLayoutKind::QuantizedTangent
            } else {
                AttrLayoutKind::Unsupported
            }
        }
        _ if is_indexed_semantic(attr, "TEXCOORD_") => {
            if acc.accessor_type == "VEC2"
                && matches!(
                    (acc.component_type, acc.normalized),
                    (COMP_F32, false) | (COMP_U8, true) | (COMP_U16, true)
                )
            {
                AttrLayoutKind::Core
            } else {
                AttrLayoutKind::Unsupported
            }
        }
        _ if is_indexed_semantic(attr, "COLOR_") => {
            if matches!(acc.accessor_type.as_str(), "VEC3" | "VEC4")
                && matches!(
                    (acc.component_type, acc.normalized),
                    (COMP_F32, false) | (COMP_U8, true) | (COMP_U16, true)
                )
            {
                AttrLayoutKind::Core
            } else {
                AttrLayoutKind::Unsupported
            }
        }
        "JOINTS_0" | "JOINTS_1" => {
            if acc.accessor_type == "VEC4"
                && !acc.normalized
                && matches!(acc.component_type, COMP_U8 | COMP_U16)
            {
                AttrLayoutKind::Core
            } else {
                AttrLayoutKind::Unsupported
            }
        }
        "WEIGHTS_0" | "WEIGHTS_1" => {
            if acc.accessor_type == "VEC4"
                && matches!(
                    (acc.component_type, acc.normalized),
                    (COMP_F32, false) | (COMP_U8, true) | (COMP_U16, true)
                )
            {
                AttrLayoutKind::Core
            } else {
                AttrLayoutKind::Unsupported
            }
        }
        _ if is_indexed_semantic(attr, "JOINTS_") || is_indexed_semantic(attr, "WEIGHTS_") => {
            AttrLayoutKind::UnsupportedSkinSet
        }
        _ => AttrLayoutKind::Unsupported,
    }
}

fn recook_hint_for_attribute(attr: &str) -> &'static str {
    match attr {
        "POSITION" => {
            "recook/dequantize `POSITION` to unnormalized `VEC3` `FLOAT (5126)` (baking any node quantization scale/TRS)"
        }
        "NORMAL" => "recook/dequantize `NORMAL` to unnormalized `VEC3` `FLOAT (5126)`",
        "TANGENT" => {
            "use normalized `VEC4` `BYTE (5120)` / `SHORT (5122)` or core unnormalized `VEC4` `FLOAT (5126)`"
        }
        _ if is_indexed_semantic(attr, "TEXCOORD_") => {
            "recook `TEXCOORD_*` to `VEC2` `FLOAT (5126)` or normalized `UNSIGNED_BYTE (5121)` / `UNSIGNED_SHORT (5123)`"
        }
        _ if is_indexed_semantic(attr, "COLOR_") => {
            "recook `COLOR_*` to `VEC3`/`VEC4` `FLOAT (5126)` or normalized `UNSIGNED_BYTE (5121)` / `UNSIGNED_SHORT (5123)`"
        }
        "JOINTS_0" | "JOINTS_1" => {
            "recook `JOINTS_0`/`JOINTS_1` to unnormalized `VEC4` `UNSIGNED_BYTE (5121)` / `UNSIGNED_SHORT (5123)`"
        }
        "WEIGHTS_0" | "WEIGHTS_1" => {
            "recook `WEIGHTS_0`/`WEIGHTS_1` to `VEC4` `FLOAT (5126)` or normalized `UNSIGNED_BYTE (5121)` / `UNSIGNED_SHORT (5123)`"
        }
        _ if is_indexed_semantic(attr, "JOINTS_") || is_indexed_semantic(attr, "WEIGHTS_") => {
            "recook/limit skinning weights to at most 8 influences per vertex (`JOINTS_0`/`WEIGHTS_0` and `JOINTS_1`/`WEIGHTS_1`)"
        }
        _ => "recook the asset to core glTF 2.0 unquantized vertex attributes",
    }
}

fn lookup_accessor<'a>(
    doc: &'a GltfRoot,
    acc_idx: usize,
    context: &str,
) -> Result<&'a AccessorDoc, Error> {
    doc.accessors.get(acc_idx).ok_or_else(|| {
        asset_err(format!(
            "{context} accessor index {acc_idx} out of bounds for {} accessors",
            doc.accessors.len()
        ))
    })
}

/// Validates primitive vertex attributes, morph targets, and narrow `KHR_mesh_quantization`
/// quantized `TANGENT` streams across all meshes.
///
/// Runs unconditionally (regardless of `render`/`anim` feature flags) so quantized or
/// non-core attributes and unsupported `JOINTS_2+`/`WEIGHTS_2+` influence sets are always
/// diagnosed consistently and never silently bypassed.
pub(crate) fn validate_mesh_quantization(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    // Note: `schema.rs::validate_header_and_limits` already enforces `extensionsRequired ⊆ extensionsUsed`.
    let requires_quantization = doc
        .extensions_required
        .iter()
        .any(|ext| ext == KHR_MESH_QUANTIZATION);
    let uses_quantization = doc
        .extensions_used
        .iter()
        .any(|ext| ext == KHR_MESH_QUANTIZATION);
    let declares_quantization = requires_quantization || uses_quantization;

    let mut tangent_cache = ValidatedTangentCache::default();

    for (mi, mesh_doc) in doc.meshes.iter().enumerate() {
        for (pi, prim) in mesh_doc.primitives.iter().enumerate() {
            let prim_label = format!("glTF mesh[{mi}].primitives[{pi}]");

            // Pass 1: unconditionally classify all non-TANGENT attributes in deterministic
            // `BTreeMap` key order, rejecting any quantized/non-core layout or unsupported
            // `JOINTS_2+`/`WEIGHTS_2+` skinning set before tangent decoding.
            for (attr_name, &acc_idx) in &prim.attributes {
                if attr_name == "TANGENT" {
                    continue;
                }
                let ctx = format!("{prim_label} attribute `{attr_name}`");
                let acc = lookup_accessor(doc, acc_idx, &ctx)?;
                match classify_primitive_attribute(attr_name, acc) {
                    AttrLayoutKind::Core => {}
                    AttrLayoutKind::UnsupportedSkinSet => {
                        return Err(asset_err(format!(
                            "{prim_label} uses unsupported skinning influence set `{attr_name}` (type=`{}`, componentType={} ({}), normalized={}) — Scrim supports at most 2 influence sets (`JOINTS_0`/`WEIGHTS_0` and `JOINTS_1`/`WEIGHTS_1`, up to 8 influences compressed to best 4); {}",
                            acc.accessor_type,
                            component_type_name(acc.component_type),
                            acc.component_type,
                            acc.normalized,
                            recook_hint_for_attribute(attr_name),
                        )));
                    }
                    AttrLayoutKind::Unsupported | AttrLayoutKind::QuantizedTangent => {
                        let ext_clause = if declares_quantization {
                            format!(
                                "under `{KHR_MESH_QUANTIZATION}`; only quantized `TANGENT` on unquantized geometry is supported"
                            )
                        } else {
                            format!("without declaring `{KHR_MESH_QUANTIZATION}`")
                        };
                        return Err(asset_err(format!(
                            "{prim_label} uses unsupported quantized/non-core attribute `{attr_name}` (type=`{}`, componentType={} ({}), normalized={}) {ext_clause} — {}",
                            acc.accessor_type,
                            component_type_name(acc.component_type),
                            acc.component_type,
                            acc.normalized,
                            recook_hint_for_attribute(attr_name),
                        )));
                    }
                }
            }

            // Pass 1b: unconditionally validate morph target accessor bounds and core semantics
            // (`POSITION`, `NORMAL`, `TANGENT` as unnormalized `VEC3` `FLOAT (5126)`).
            for (ti, target) in prim.targets.iter().enumerate() {
                for (attr_name, &acc_idx) in target {
                    let ctx = format!("{prim_label}.targets[{ti}] attribute `{attr_name}`");
                    let acc = lookup_accessor(doc, acc_idx, &ctx)?;
                    if attr_name.starts_with('_') {
                        continue;
                    }
                    if !matches!(attr_name.as_str(), "POSITION" | "NORMAL" | "TANGENT") {
                        return Err(asset_err(format!(
                            "{prim_label}.targets[{ti}] uses unsupported morph target semantic `{attr_name}` (expected `POSITION`, `NORMAL`, or `TANGENT`)"
                        )));
                    }
                    let is_core_target = acc.accessor_type == "VEC3"
                        && acc.component_type == COMP_F32
                        && !acc.normalized;
                    if !is_core_target {
                        let ext_clause = if declares_quantization {
                            format!("under `{KHR_MESH_QUANTIZATION}`")
                        } else {
                            format!("without declaring `{KHR_MESH_QUANTIZATION}`")
                        };
                        return Err(asset_err(format!(
                            "{prim_label}.targets[{ti}] uses unsupported quantized/non-core morph target attribute `{attr_name}` (type=`{}`, componentType={} ({}), normalized={}) {ext_clause}; recook morph target deltas to unnormalized `VEC3` `FLOAT (5126)`",
                            acc.accessor_type,
                            component_type_name(acc.component_type),
                            acc.component_type,
                            acc.normalized,
                        )));
                    }
                }
            }

            // Pass 2: inspect `TANGENT` if present.
            let Some(&tan_idx) = prim.attributes.get("TANGENT") else {
                continue;
            };
            let tan_ctx = format!("{prim_label} attribute `TANGENT`");
            let tan_acc = lookup_accessor(doc, tan_idx, &tan_ctx)?;
            match classify_primitive_attribute("TANGENT", tan_acc) {
                AttrLayoutKind::Core => {
                    // Core unnormalized `VEC4` `FLOAT (5126)` tangent; no quantization used.
                }
                AttrLayoutKind::Unsupported | AttrLayoutKind::UnsupportedSkinSet => {
                    let ext_clause = if declares_quantization {
                        format!("under `{KHR_MESH_QUANTIZATION}`")
                    } else {
                        format!("without declaring `{KHR_MESH_QUANTIZATION}`")
                    };
                    return Err(asset_err(format!(
                        "{prim_label} uses unsupported `TANGENT` layout (type=`{}`, componentType={} ({}), normalized={}) {ext_clause}; {}",
                        tan_acc.accessor_type,
                        component_type_name(tan_acc.component_type),
                        tan_acc.component_type,
                        tan_acc.normalized,
                        recook_hint_for_attribute("TANGENT"),
                    )));
                }
                AttrLayoutKind::QuantizedTangent => {
                    if !requires_quantization {
                        let reason = if uses_quantization {
                            format!(
                                "lists `{KHR_MESH_QUANTIZATION}` in `extensionsUsed` but omits it from `extensionsRequired` (required by `KHR_mesh_quantization`)"
                            )
                        } else {
                            format!("without declaring `{KHR_MESH_QUANTIZATION}`")
                        };
                        return Err(asset_err(format!(
                            "{prim_label} attribute `TANGENT` uses quantized layout (type=`{}`, componentType={} ({}), normalized={}) {reason}",
                            tan_acc.accessor_type,
                            component_type_name(tan_acc.component_type),
                            tan_acc.component_type,
                            tan_acc.normalized,
                        )));
                    }

                    let pos_idx = *prim.attributes.get("POSITION").ok_or_else(|| {
                        asset_err(format!(
                            "{prim_label} is missing required POSITION attribute"
                        ))
                    })?;
                    let pos_count = validate_position_accessor_layout(doc, buffers, pos_idx)?;
                    let tan_count = validate_quantized_tangent_accessor(
                        doc,
                        buffers,
                        tan_idx,
                        &prim_label,
                        &mut tangent_cache,
                    )?;
                    if tan_count != pos_count {
                        return Err(asset_err(format!(
                            "{prim_label} quantized TANGENT count {tan_count} != POSITION count {pos_count}"
                        )));
                    }
                    push_warning(
                        warnings,
                        format!(
                            "mesh[{mi}].primitives[{pi}] authored quantized TANGENT ({} ({}), normalized=true, {tan_count} vertices) under `{KHR_MESH_QUANTIZATION}` was validated and discarded because scrim-render reconstructs cotangent frames per fragment from surface normals and UVs",
                            component_type_name(tan_acc.component_type),
                            tan_acc.component_type,
                        ),
                    );
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use crate::{GltfImportConfig, load_gltf_bytes};

    fn make_base_gltf_with_tangent(
        ext_used: &[&str],
        ext_req: &[&str],
        pos_comp: u32,
        tan_comp: u32,
        tan_norm: bool,
        tan_offset: usize,
        tan_bytes: &[u8],
    ) -> (Vec<u8>, BTreeMap<String, Vec<u8>>) {
        let mut bin = Vec::new();
        // 3 float3 positions = 36 bytes (offset 0, 4-byte aligned).
        for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        // Pad to requested tangent bufferView byteOffset.
        while bin.len() < 36 + tan_offset {
            bin.push(0);
        }
        let tan_bv_offset = bin.len();
        bin.extend_from_slice(tan_bytes);

        let doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ext_used,
            "extensionsRequired": ext_req,
            "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": tan_bv_offset, "byteLength": tan_bytes.len() }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": pos_comp, "count": 3, "type": "VEC3" },
                {
                    "bufferView": 1,
                    "componentType": tan_comp,
                    "normalized": tan_norm,
                    "count": 3,
                    "type": "VEC4"
                }
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "TANGENT": 1
                    }
                }]
            }]
        });
        let mut ext = BTreeMap::new();
        ext.insert("data.bin".to_string(), bin);
        (serde_json::to_vec(&doc).unwrap(), ext)
    }

    #[test]
    fn quantization_validator_runs_under_all_feature_sets() {
        let cfg = GltfImportConfig::default();

        // Valid normalized I8 TANGENT on unquantized geometry passes with explicit warning.
        let good_i8: [u8; 12] = [127, 0, 0, 127, 0, 127, 0, 0x81, 0, 0, 127, 0x80];
        let (json_ok, ext_ok) = make_base_gltf_with_tangent(
            &["KHR_mesh_quantization"],
            &["KHR_mesh_quantization"],
            5126,
            5120,
            true,
            0,
            &good_i8,
        );
        let asset = load_gltf_bytes(&json_ok, &ext_ok, &cfg)
            .expect("valid quantized I8 TANGENT must succeed even without render/anim features");
        assert_eq!(asset.warnings.len(), 1);
        assert!(asset.warnings[0].contains("quantized TANGENT"));
        assert!(asset.warnings[0].contains("BYTE (5120)"));
        assert!(asset.warnings[0].contains("discarded"));

        // Quantized POSITION fails loudly with attribute-level diagnostic even without render.
        let (json_qpos, ext_qpos) = make_base_gltf_with_tangent(
            &["KHR_mesh_quantization"],
            &["KHR_mesh_quantization"],
            5122,
            5120,
            true,
            0,
            &good_i8,
        );
        let err = load_gltf_bytes(&json_qpos, &ext_qpos, &cfg)
            .expect_err("quantized POSITION must fail loudly");
        assert_eq!(err.code, "E-ASSET");
        assert!(
            err.message.contains("mesh[0].primitives[0]")
                && err.message.contains("POSITION")
                && err.message.contains("5122"),
            "unexpected error message: {}",
            err.message
        );

        // Undeclared quantized POSITION (no extensionsUsed/extensionsRequired) ALSO fails even without render.
        let (json_undec_qpos, ext_undec_qpos) =
            make_base_gltf_with_tangent(&[], &[], 5122, 5126, false, 0, &[0u8; 48]);
        let err = load_gltf_bytes(&json_undec_qpos, &ext_undec_qpos, &cfg)
            .expect_err("undeclared quantized POSITION must fail even under --no-default-features");
        assert_eq!(err.code, "E-ASSET");
        assert!(err.message.contains("POSITION"));

        // `extensionsUsed`-only (missing `extensionsRequired`) rejects quantized TANGENT.
        let (json_used_only, ext_used_only) = make_base_gltf_with_tangent(
            &["KHR_mesh_quantization"],
            &[],
            5126,
            5120,
            true,
            0,
            &good_i8,
        );
        let err = load_gltf_bytes(&json_used_only, &ext_used_only, &cfg)
            .expect_err("extensionsUsed-only quantized TANGENT must fail");
        assert_eq!(err.code, "E-ASSET");
        assert!(err.message.contains("extensionsRequired"));

        // `extensionsRequired` without `extensionsUsed` violates glTF 2.0 §3.8.
        let (json_req_only, ext_req_only) = make_base_gltf_with_tangent(
            &[],
            &["KHR_mesh_quantization"],
            5126,
            5120,
            true,
            0,
            &good_i8,
        );
        let err = load_gltf_bytes(&json_req_only, &ext_req_only, &cfg)
            .expect_err("extensionsRequired without extensionsUsed must fail");
        assert_eq!(err.code, "E-ASSET");
        assert!(err.message.contains("extensionsUsed"));

        // POSITION missing bufferView fails even without `render` feature when paired with quantized TANGENT.
        let mut ext_nobv = BTreeMap::new();
        ext_nobv.insert("data.bin".to_string(), good_i8.to_vec());
        let doc_nobv = serde_json::to_vec(&json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "buffers": [{ "uri": "data.bin", "byteLength": good_i8.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": good_i8.len() }],
            "accessors": [
                { "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 0, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC4" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TANGENT": 1 } }] }]
        }))
        .unwrap();
        let err = load_gltf_bytes(&doc_nobv, &ext_nobv, &cfg)
            .expect_err("POSITION without bufferView must fail even under --no-default-features");
        assert_eq!(err.code, "E-ASSET");
        assert!(err.message.contains("bufferView"));

        // Misaligned bufferView byteOffset (+2) fails loudly under KHR_mesh_quantization.
        let (json_misaligned, ext_misaligned) = make_base_gltf_with_tangent(
            &["KHR_mesh_quantization"],
            &["KHR_mesh_quantization"],
            5126,
            5120,
            true,
            2,
            &good_i8,
        );
        let err = load_gltf_bytes(&json_misaligned, &ext_misaligned, &cfg)
            .expect_err("misaligned quantized TANGENT must fail");
        assert_eq!(err.code, "E-ASSET");
        assert!(
            err.message.contains("4-byte aligned"),
            "unexpected error message: {}",
            err.message
        );
    }

    #[test]
    fn staggered_overlapping_tangent_accessors_stay_linear_time() {
        // Adversarial DoS regression test (P1-1): 1,024 distinct staggered overlapping
        // quantized BYTE TANGENT accessors over a single 16,384-vertex bufferView.
        // Without merged-run skipping, this would trigger >16M vertex decodes; with
        // merged runs, every element is validated once and the test finishes in milliseconds.
        let n_verts: usize = 16_384;
        let n_prims: usize = 1_024;
        let mut bin = Vec::with_capacity(n_verts * 16);
        for i in 0..n_verts {
            let x = (i % 64) as f32;
            let y = (i / 64) as f32;
            bin.extend_from_slice(&x.to_le_bytes());
            bin.extend_from_slice(&y.to_le_bytes());
            bin.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        let tan_bv_offset = bin.len();
        for _ in 0..n_verts {
            bin.extend_from_slice(&[127u8, 0, 0, 127]);
        }

        let mut accessors = Vec::with_capacity(n_prims * 2);
        let mut primitives = Vec::with_capacity(n_prims);
        for i in 0..n_prims {
            let count = n_verts - i;
            let pos_idx = accessors.len();
            accessors.push(json!({
                "bufferView": 0,
                "byteOffset": i * 12,
                "componentType": 5126,
                "count": count,
                "type": "VEC3"
            }));
            let tan_idx = accessors.len();
            accessors.push(json!({
                "bufferView": 1,
                "byteOffset": i * 4,
                "componentType": 5120,
                "normalized": true,
                "count": count,
                "type": "VEC4"
            }));
            // Non-indexed triangle count must be a multiple of 3 for render builds;
            // keep count aligned to 3 so this test passes under both default and no-default-features.
            let tri_count = (count / 3) * 3;
            accessors[pos_idx]["count"] = json!(tri_count);
            accessors[tan_idx]["count"] = json!(tri_count);
            primitives.push(json!({
                "attributes": { "POSITION": pos_idx, "TANGENT": tan_idx }
            }));
        }

        let doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": n_verts * 12 },
                { "buffer": 0, "byteOffset": tan_bv_offset, "byteLength": n_verts * 4 }
            ],
            "accessors": accessors,
            "meshes": [{ "primitives": primitives }]
        });
        let mut ext = BTreeMap::new();
        ext.insert("data.bin".to_string(), bin);

        // Run under `validate_mesh_quantization` directly AND via `load_gltf_bytes` on a
        // smaller subset (or full `load_gltf_bytes` when `render` is off); here we test
        // `validate_mesh_quantization` directly with 1,024 staggered accessors of ~16k verts
        // (would be ~16M vertex checks without merged-run skipping) to keep `render` builds fast too.
        let parsed: crate::schema::GltfRoot = serde_json::from_value(doc).unwrap();
        parsed.validate_header_and_limits().unwrap();
        let mut warnings = Vec::new();
        let buffers = vec![ext.remove("data.bin").unwrap()];
        super::validate_mesh_quantization(&parsed, &buffers, &mut warnings)
            .expect("staggered overlapping valid quantized TANGENT accessors must succeed");
        assert_eq!(warnings.len(), 257);
    }

    #[test]
    fn extra_skin_influence_sets_reject_under_all_feature_sets() {
        let cfg = GltfImportConfig::default();
        let mut bin = Vec::new();
        for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let joints_off = bin.len();
        bin.extend_from_slice(&[0u8; 12]);
        let weights_off = bin.len();
        for f in [
            1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let mut ext = BTreeMap::new();
        ext.insert("data.bin".to_string(), bin.clone());

        // Unsupported skinning influence sets (`JOINTS_2+`, `WEIGHTS_2+`) fail loudly with
        // actionable 8-influence diagnostics both with and without `KHR_mesh_quantization`,
        // regardless of whether `render`/`anim` features are enabled.
        for (attr, acc_idx) in [
            ("JOINTS_2", 1usize),
            ("WEIGHTS_2", 2usize),
            ("JOINTS_10", 1usize),
            ("WEIGHTS_3", 2usize),
        ] {
            for (ext_used, ext_req) in [
                (vec![], vec![]),
                (vec!["KHR_mesh_quantization"], vec!["KHR_mesh_quantization"]),
            ] {
                let doc = serde_json::to_vec(&json!({
                    "asset": { "version": "2.0" },
                    "extensionsUsed": ext_used,
                    "extensionsRequired": ext_req,
                    "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
                    "bufferViews": [
                        { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                        { "buffer": 0, "byteOffset": joints_off, "byteLength": 12 },
                        { "buffer": 0, "byteOffset": weights_off, "byteLength": 48 }
                    ],
                    "accessors": [
                        { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                        { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" },
                        { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" }
                    ],
                    "meshes": [{
                        "primitives": [{
                            "attributes": { "POSITION": 0, attr: acc_idx }
                        }]
                    }]
                }))
                .unwrap();
                let err = load_gltf_bytes(&doc, &ext, &cfg)
                    .expect_err("JOINTS_2+/WEIGHTS_2+ must fail under all feature sets");
                assert_eq!(err.code, "E-ASSET");
                assert!(
                    err.message.contains(attr)
                        && err.message.contains("unsupported skinning influence set")
                        && err.message.contains("JOINTS_0")
                        && err.message.contains("8 influences"),
                    "unexpected error for {attr}: {}",
                    err.message
                );
            }
        }

        // Malformed leading-zero / empty-suffix semantics (`JOINTS_00`, `JOINTS_02`, `WEIGHTS_02`,
        // `JOINTS_`, `WEIGHTS_`) hit the non-core attribute error, not `UnsupportedSkinSet`.
        for bad_attr in [
            "JOINTS_00",
            "JOINTS_02",
            "WEIGHTS_02",
            "JOINTS_",
            "WEIGHTS_",
        ] {
            let doc_bad = serde_json::to_vec(&json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                    { "buffer": 0, "byteOffset": joints_off, "byteLength": 12 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, bad_attr: 1 } }] }]
            }))
            .unwrap();
            let err = load_gltf_bytes(&doc_bad, &ext, &cfg)
                .expect_err("malformed JOINTS/WEIGHTS semantic must fail loudly");
            assert_eq!(err.code, "E-ASSET");
            assert!(
                err.message.contains(bad_attr) && err.message.contains("quantized/non-core"),
                "unexpected error for {bad_attr}: {}",
                err.message
            );
        }

        // Quantized/non-core layouts on `JOINTS_2`/`WEIGHTS_2` still report `UnsupportedSkinSet`.
        for (attr, comp, norm) in [("JOINTS_2", 5121u32, true), ("WEIGHTS_2", 5120u32, true)] {
            let doc_q2 = serde_json::to_vec(&json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                    { "buffer": 0, "byteOffset": joints_off, "byteLength": 12 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 1, "componentType": comp, "normalized": norm, "count": 3, "type": "VEC4" }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, attr: 1 } }] }]
            }))
            .unwrap();
            let err = load_gltf_bytes(&doc_q2, &ext, &cfg)
                .expect_err("quantized JOINTS_2/WEIGHTS_2 must fail as UnsupportedSkinSet");
            assert_eq!(err.code, "E-ASSET");
            assert!(
                err.message.contains(attr)
                    && err.message.contains("unsupported skinning influence set"),
                "unexpected error for quantized {attr}: {}",
                err.message
            );
        }

        // Application-specific `_JOINTS_2` / `_WEIGHTS_2` custom attributes (glTF 2.0 §3.7.2.1) stay accepted.
        for custom_attr in ["_JOINTS_2", "_WEIGHTS_2"] {
            let doc_custom = serde_json::to_vec(&json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                    { "buffer": 0, "byteOffset": joints_off, "byteLength": 12 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, custom_attr: 1 } }] }]
            }))
            .unwrap();
            load_gltf_bytes(&doc_custom, &ext, &cfg)
                .expect("application-specific custom attribute must remain allowed");
        }

        // Invalid `JOINTS_0`/`JOINTS_1`/`WEIGHTS_0`/`WEIGHTS_1` layouts fail with narrowed recook
        // hints under all feature sets.
        for (attr, comp, norm, hint_needle) in [
            ("JOINTS_0", 5121u32, true, "JOINTS_0`/`JOINTS_1"),
            ("JOINTS_1", 5121u32, true, "JOINTS_0`/`JOINTS_1"),
            ("WEIGHTS_0", 5120u32, true, "WEIGHTS_0`/`WEIGHTS_1"),
            ("WEIGHTS_1", 5120u32, true, "WEIGHTS_0`/`WEIGHTS_1"),
        ] {
            let doc_bad1 = serde_json::to_vec(&json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                    { "buffer": 0, "byteOffset": joints_off, "byteLength": 12 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 1, "componentType": comp, "normalized": norm, "count": 3, "type": "VEC4" }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, attr: 1 } }] }]
            }))
            .unwrap();
            let err = load_gltf_bytes(&doc_bad1, &ext, &cfg)
                .expect_err("invalid JOINTS_1/WEIGHTS_1 layout must fail loudly");
            assert_eq!(err.code, "E-ASSET");
            assert!(
                err.message.contains(attr) && err.message.contains(hint_needle),
                "unexpected error for invalid {attr}: {}",
                err.message
            );
        }

        // Valid `JOINTS_0`/`WEIGHTS_0` + `JOINTS_1`/`WEIGHTS_1` pass `validate_mesh_quantization`
        // cleanly under all feature sets (tested directly so `--features render` doesn't require skin binding).
        let doc_ok_sets = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "data.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": joints_off, "byteLength": 12 },
                { "buffer": 0, "byteOffset": weights_off, "byteLength": 48 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" }
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "JOINTS_0": 1,
                        "WEIGHTS_0": 2,
                        "JOINTS_1": 1,
                        "WEIGHTS_1": 2
                    }
                }]
            }]
        });
        let parsed: crate::schema::GltfRoot = serde_json::from_value(doc_ok_sets).unwrap();
        parsed.validate_header_and_limits().unwrap();
        let mut warnings = Vec::new();
        super::validate_mesh_quantization(&parsed, &[bin], &mut warnings).expect(
            "valid JOINTS_0/WEIGHTS_0 + JOINTS_1/WEIGHTS_1 must pass quantization validation",
        );
        assert!(warnings.is_empty());
    }
}
