#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Cursor;

use scrim_anim::{LocalPose, ModelPose, SkinPalette};
use scrim_gltf::{
    GltfImportConfig, load_glb_bytes, load_glb_file, load_gltf_bytes, load_gltf_file,
};
use scrim_math::glam::Vec3;
use scrim_math::spatial::quat_from_rotation_y;
use scrim_render_ir::{
    Frame, Instance, Primitive, SkinPaletteData, TierADeformParams, Vertex, skin_vertices_dqs_into,
    skin_vertices_into,
};
use serde_json::{Value, json};

/// Builds a valid minimal RGBA8 PNG in memory using workspace `png 0.18`.
fn make_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(Cursor::new(&mut out), width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(rgba).expect("png data");
    }
    out
}

/// Packs a JSON value and binary buffer into a spec-compliant 4-byte-aligned GLB 2.0 byte vector.
fn build_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(doc).expect("serialize gltf json");
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0);
    }
    let has_bin = !bin_padded.is_empty();
    let total_len = 12 + 8 + json_bytes.len() + if has_bin { 8 + bin_padded.len() } else { 0 };
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    if has_bin {
        out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        out.extend_from_slice(&bin_padded);
    }
    out
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn append_aligned(bin: &mut Vec<u8>, data: &[u8]) -> (usize, usize) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let offset = bin.len();
    bin.extend_from_slice(data);
    (offset, data.len())
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn static_multi_material_pbr_png_interleaved_and_missing_normal_roundtrip() {
    let mut bin = Vec::new();

    // Interleaved vertex buffer (stride = 20 bytes: 12B f32 POSITION + 4B u16x2 norm UV + 4B pad).
    // 3 vertices forming a CCW +Z triangle with omitted NORMAL.
    let mut interleaved = Vec::new();
    let tri_pos = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let tri_uv_u16 = [[0u16, 0u16], [65535u16, 0u16], [0u16, 65535u16]];
    for i in 0..3 {
        for c in tri_pos[i] {
            interleaved.extend_from_slice(&c.to_le_bytes());
        }
        interleaved.extend_from_slice(&tri_uv_u16[i][0].to_le_bytes());
        interleaved.extend_from_slice(&tri_uv_u16[i][1].to_le_bytes());
        interleaved.extend_from_slice(&[0u8; 4]); // padding to 20-byte stride
    }
    let (v_off, v_len) = append_aligned(&mut bin, &interleaved);

    // 2x2 PNG with translucent alpha (a = 128) used by BOTH OPAQUE and BLEND materials!
    let bc_png = make_png_rgba(
        2,
        2,
        &[
            200, 120, 80, 128, 210, 130, 90, 128, 190, 110, 70, 255, 220, 140, 100, 128,
        ],
    );
    let (bc_off, bc_len) = append_aligned(&mut bin, &bc_png);
    // 2x2 flat normal map PNG (128, 128, 255, 255).
    let n_png = make_png_rgba(2, 2, &[128, 128, 255, 255].repeat(4));
    let (n_off, n_len) = append_aligned(&mut bin, &n_png);
    // 2x2 metallicRoughness PNG (R=0, G=180 roughness, B=64 metallic, A=255).
    let mr_png = make_png_rgba(2, 2, &[0, 180, 64, 255].repeat(4));
    let (mr_off, mr_len) = append_aligned(&mut bin, &mr_png);

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "StaticMesh", "mesh": 0 }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": v_off, "byteLength": v_len, "byteStride": 20 },
            { "buffer": 0, "byteOffset": bc_off, "byteLength": bc_len },
            { "buffer": 0, "byteOffset": n_off, "byteLength": n_len },
            { "buffer": 0, "byteOffset": mr_off, "byteLength": mr_len }
        ],
        "accessors": [
            { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 12, "componentType": 5123, "normalized": true, "count": 3, "type": "VEC2" }
        ],
        "images": [
            { "bufferView": 1, "mimeType": "image/png" },
            { "bufferView": 2, "mimeType": "image/png" },
            { "bufferView": 3, "mimeType": "image/png" }
        ],
        "textures": [
            { "source": 0 },
            { "source": 1 },
            { "source": 2 }
        ],
        "materials": [
            {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.7, 0.6, 0.5],
                    "baseColorTexture": { "index": 0 },
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.65,
                    "metallicRoughnessTexture": { "index": 2 }
                },
                "normalTexture": { "index": 1, "scale": 1.25 },
                "emissiveTexture": { "index": 0 },
                "emissiveFactor": [0.2, 0.4, 0.6]
            },
            {
                "alphaMode": "MASK",
                "alphaCutoff": 0.35,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 0.9],
                    "baseColorTexture": { "index": 0 }
                }
            },
            {
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.9, 0.9, 0.6],
                    "baseColorTexture": { "index": 0 }
                }
            }
        ],
        "meshes": [{
            "name": "tri_set",
            "primitives": [
                { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "material": 0 },
                { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "material": 1 },
                { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "material": 2 }
            ]
        }]
    });

    let glb = build_glb(&doc, &bin);
    let asset = load_glb_bytes(&glb, &GltfImportConfig::default()).expect("load static PBR GLB");
    assert_eq!(asset.primitives.len(), 3);
    assert_eq!(asset.materials.len(), 3);

    // Omitted NORMAL auto-generated cleanly to +Z, non-indexed indices = [0, 1, 2], normalized UVs exact.
    let p0 = &asset.primitives[0];
    assert_eq!(p0.mesh.indices, vec![0, 1, 2]);
    for v in &p0.mesh.vertices {
        assert_eq!(v.normal, [0.0, 0.0, 1.0]);
    }
    assert_eq!(p0.mesh.vertices[1].uv, [1.0, 0.0]);
    assert_eq!(p0.mesh.vertices[2].uv, [0.0, 1.0]);

    // OPAQUE material forces albedo alpha = 1.0 and strips baseColorTexture alpha to 255,
    // while BLEND material preserves alpha = 128 on its distinct texture key!
    let m_opaque = asset.materials[0];
    let m_mask = asset.materials[1];
    let m_blend = asset.materials[2];
    assert_eq!(m_opaque.albedo[3], 1.0);
    assert_eq!(m_opaque.alpha_cutoff, None);
    assert_eq!(m_opaque.normal_scale, 1.25);
    assert_eq!(m_mask.alpha_cutoff, Some(0.35));
    assert_eq!(m_blend.albedo[3], 0.6);

    let key_opaque = m_opaque.base_color_texture.unwrap();
    let key_blend = m_blend.base_color_texture.unwrap();
    assert_ne!(key_opaque, key_blend);
    assert!(
        asset.textures[&key_opaque]
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255),
        "OPAQUE baseColorTexture must strip alpha to 255"
    );
    assert_eq!(
        asset.textures[&key_blend].rgba()[3],
        128,
        "BLEND baseColorTexture must preserve alpha=128"
    );
    assert_eq!(
        asset.textures[&m_opaque.normal_texture.unwrap()].color_space(),
        scrim_render_ir::TextureColorSpace::Linear
    );
    assert_eq!(
        asset.textures[&m_opaque.metallic_roughness_texture.unwrap()].color_space(),
        scrim_render_ir::TextureColorSpace::Linear
    );

    // Round-trip directly into scrim_render_ir::Frame (re-exported identically as scrim_render::Frame)!
    let mut frame = Frame {
        textures: asset.textures.clone(),
        ..Frame::default()
    };
    for (idx, prim) in asset.primitives.iter().enumerate() {
        frame
            .custom_meshes
            .insert(prim.name.clone(), prim.mesh.clone());
        frame.instances.push(Instance::new(
            (idx + 1) as u64,
            prim.name.clone(),
            Primitive::Custom(prim.name.clone()),
            Vec3::new(idx as f32 * 2.0, 0.0, 0.0),
            prim.material,
        ));
    }
    frame.validate().expect("imported Frame validates cleanly");
    assert!(!frame.ir_hash().unwrap().is_empty());
}

#[test]
fn skinned_8_influence_nontopo_dag_explicit_ibm_and_all_three_anim_interpolations() {
    let mut bin = Vec::new();

    // 6-bone chain stored in REVERSE (non-topological!) node order:
    // node 0 = leaf (parent node 1), node 1 = mid (matrix-encoded, parent node 2),
    // node 2 = root, nodes 3/4/5 = sibling branches off root (with duplicate & empty names!).
    // Each bone translated +0.2 along +Y relative to its parent.
    let positions = f32s_to_bytes(&[-0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.5, 0.0]);
    let (pos_off, pos_len) = append_aligned(&mut bin, &positions);
    let normals = f32s_to_bytes(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let (nrm_off, nrm_len) = append_aligned(&mut bin, &normals);
    let indices: Vec<u8> = [0u16, 1, 2]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let (idx_off, idx_len) = append_aligned(&mut bin, &indices);

    // 8-influence skinning per vertex (JOINTS_0/WEIGHTS_0 + JOINTS_1/WEIGHTS_1):
    // Raw glTF skin.joints = [0, 1, 2, 3, 4, 5] (non-topological order!).
    // Weights across 6 joints (normalized u8): [60, 50, 45, 40, 30, 20, 0, 0] -> sum=245;
    // compress_best_four must keep top 4 joints (0, 1, 2, 3) and remap them to topological bone IDs!
    let j0: Vec<u8> = [0u8, 1, 2, 3].repeat(3);
    let (j0_off, j0_len) = append_aligned(&mut bin, &j0);
    let w0: Vec<u8> = [60u8, 50, 45, 40].repeat(3);
    let (w0_off, w0_len) = append_aligned(&mut bin, &w0);
    let j1: Vec<u8> = [4u8, 5, 0, 0].repeat(3);
    let (j1_off, j1_len) = append_aligned(&mut bin, &j1);
    let w1: Vec<u8> = [30u8, 20, 0, 0].repeat(3);
    let (w1_off, w1_len) = append_aligned(&mut bin, &w1);

    // Explicit non-identity inverseBindMatrices for the 6 raw glTF joints:
    // Give joint 2 (root, which becomes topological bone 0) a recognizable explicit X-offset -0.15
    // so we prove Skeleton::new_with_inverse_bind_mats preserved glTF's explicit IBM!
    let mut ibms_f32 = Vec::new();
    for j in 0..6 {
        let tx = if j == 2 {
            -0.15_f32
        } else {
            -0.05 * (j as f32)
        };
        ibms_f32.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
            tx, 0.0, 0.0, 1.0, // col 3
        ]);
    }
    let ibm_bytes = f32s_to_bytes(&ibms_f32);
    let (ibm_off, ibm_len) = append_aligned(&mut bin, &ibm_bytes);

    // Animation timestamps: [0.0, 0.5, 1.0].
    let times_bytes = f32s_to_bytes(&[0.0, 0.5, 1.0]);
    let (t_off, t_len) = append_aligned(&mut bin, &times_bytes);

    // 1. STEP translation on node 2 (root): (0,0,0) -> (0,1,0) -> (0,2,0).
    let step_tr = f32s_to_bytes(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0]);
    let (st_off, st_len) = append_aligned(&mut bin, &step_tr);

    // 2. LINEAR rotation on node 1 crossing the w = 0 seam with intentional sign flip:
    //    -170 deg -> -q(+170 deg) -> +170 deg (dot4 < 0 if hemisphere not enforced!).
    let q_a = quat_from_rotation_y((-170.0_f32).to_radians());
    let q_b = quat_from_rotation_y((170.0_f32).to_radians());
    let lin_rot = f32s_to_bytes(&[
        q_a.x, q_a.y, q_a.z, q_a.w, // t=0.0
        -q_b.x, -q_b.y, -q_b.z, -q_b.w, // t=0.5 (flipped sign!)
        q_b.x, q_b.y, q_b.z, q_b.w, // t=1.0
    ]);
    let (lr_off, lr_len) = append_aligned(&mut bin, &lin_rot);

    // 3. CUBICSPLINE translation on node 0: (in_tangent, value, out_tangent) * 3 keys.
    //    Interval [0, 0.5]: v0=(0,0,0), b0=(2,0,0), a1=(2,0,0), v1=(1,0,0) -> exact linear x(t) = 2t!
    //    Interval [0.5, 1.0]: v1=(1,0,0), b1=(0,0,0), a2=(0,0,0), v2=(2,0,0) -> smoothstep 1 + (3s^2 - 2s^3).
    let cubic_tr = f32s_to_bytes(&[
        // key 0: in, val, out
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, // key 1: in, val, out
        2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // key 2: in, val, out
        0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    let (ct_off, ct_len) = append_aligned(&mut bin, &cubic_tr);

    // Node 1 uses a pure translation+rotation 4x4 matrix (translation (0, 0.2, 0)).
    let mat_node1 = [
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        0.0, 0.2, 0.0, 1.0, // col 3
    ];

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [2, 6] }],
        "nodes": [
            { "name": "dup", "translation": [0.0, 0.2, 0.0] },                       // 0: child of 1
            { "name": "dup", "matrix": mat_node1, "children": [0] },                 // 1: child of 2 (duplicate name!)
            { "name": "root", "translation": [0.0, 0.0, 0.0], "children": [1, 3, 4, 5] }, // 2: true root!
            { "name": "", "translation": [0.1, 0.1, 0.0] },                          // 3: empty name!
            { "name": "branch_a", "translation": [-0.1, 0.1, 0.0] },                 // 4
            { "name": "branch_b", "translation": [0.0, 0.1, 0.1] },                  // 5
            { "name": "SkinnedMesh", "mesh": 0, "skin": 0 }                          // 6
        ],
        "skins": [{
            "name": "Rig6",
            "skeleton": 2,
            "joints": [0, 1, 2, 3, 4, 5],
            "inverseBindMatrices": 7
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len },
            { "buffer": 0, "byteOffset": j0_off, "byteLength": j0_len },
            { "buffer": 0, "byteOffset": w0_off, "byteLength": w0_len },
            { "buffer": 0, "byteOffset": j1_off, "byteLength": j1_len },
            { "buffer": 0, "byteOffset": w1_off, "byteLength": w1_len },
            { "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len },
            { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
            { "buffer": 0, "byteOffset": st_off, "byteLength": st_len },
            { "buffer": 0, "byteOffset": lr_off, "byteLength": lr_len },
            { "buffer": 0, "byteOffset": ct_off, "byteLength": ct_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC4" },
            { "bufferView": 5, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 6, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC4" },
            { "bufferView": 7, "componentType": 5126, "count": 6, "type": "MAT4" },
            { "bufferView": 8, "componentType": 5126, "count": 3, "type": "SCALAR" },
            { "bufferView": 9, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 10, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 11, "componentType": 5126, "count": 9, "type": "VEC3" }
        ],
        "meshes": [{
            "name": "hand_skin",
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "JOINTS_0": 3,
                    "WEIGHTS_0": 4,
                    "JOINTS_1": 5,
                    "WEIGHTS_1": 6
                },
                "indices": 2
            }]
        }],
        "animations": [{
            "name": "TestClip",
            "samplers": [
                { "input": 8, "interpolation": "STEP", "output": 9 },
                { "input": 8, "interpolation": "LINEAR", "output": 10 },
                { "input": 8, "interpolation": "CUBICSPLINE", "output": 11 }
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 2, "path": "translation" } },
                { "sampler": 1, "target": { "node": 1, "path": "rotation" } },
                { "sampler": 2, "target": { "node": 0, "path": "translation" } }
            ]
        }]
    });

    let glb = build_glb(&doc, &bin);
    let asset = load_glb_bytes(&glb, &GltfImportConfig::default()).expect("load skinned GLB");

    assert_eq!(asset.skins.len(), 1);
    let skin = &asset.skins[0];
    assert_eq!(skin.skeleton.bone_count(), 6);

    // Strict topological order: root (node 2) must be bone 0!
    assert_eq!(skin.joint_nodes[0], 2);
    assert_eq!(skin.gltf_joint_to_bone[2], 0);
    for (bi, bone) in skin.skeleton.bones().iter().enumerate() {
        if let Some(p) = bone.parent {
            assert!(
                (p as usize) < bi,
                "skeleton bone[{bi}] parent {p} not topological"
            );
        }
    }
    // Duplicate and empty node names disambiguated uniquely.
    assert_eq!(asset.nodes[0].name, "dup");
    assert_eq!(asset.nodes[1].name, "dup__1");
    assert_eq!(asset.nodes[3].name, "node_3");

    // Explicit IBM for node 2 (now bone 0) preserved verbatim (`tx == -0.15`).
    assert!((skin.skeleton.inv_bind_mats()[0][12] - (-0.15)).abs() < 1e-6);

    // 8-influence compression -> 4 lanes summing to 1.0, remapped to topological bone indices.
    let prim = &asset.primitives[0];
    assert_eq!(prim.skin_index, Some(0));
    assert!(prim.raw_joints_remapped);
    let infs = prim.skin_influences.as_ref().expect("skin influences");
    assert_eq!(infs.influences().len(), 3);
    for inf in infs.influences() {
        let sum: f32 = inf.weights.iter().sum();
        assert!((sum - 1.0).abs() <= 1e-5, "weights sum={sum}");
        for &j in &inf.joints {
            assert!((j as usize) < skin.skeleton.bone_count());
        }
    }

    // Animation sampling: STEP hold, LINEAR hemisphere continuity, and CUBICSPLINE Hermite accuracy!
    assert_eq!(asset.clips.len(), 1);
    let clip = &asset.clips[0];
    let bone_root = skin.skeleton.bone_index("root").unwrap();
    let bone_mid = skin.skeleton.bone_index("dup__1").unwrap();
    let bone_leaf = skin.skeleton.bone_index("dup").unwrap();

    let mut local = LocalPose::default();
    // At t = 0.25:
    // - STEP root holds (0, 0, 0)
    // - LINEAR rotation across -170 deg -> -q(+170 deg) takes the 20 deg short arc through 180 deg!
    // - CUBICSPLINE leaf is exactly (0.5, 0, 0) (since x(t) = 2t on [0, 0.5])
    clip.sample_into(&skin.skeleton, 0.25, false, &mut local);
    assert!(
        (local.bones[bone_root].translation - Vec3::ZERO).length() < 1e-5,
        "STEP track must hold initial value at t=0.25, got {:?}",
        local.bones[bone_root].translation
    );
    let mid_x = scrim_math::spatial::quat_rotate_vec3(local.bones[bone_mid].rotation, Vec3::X);
    assert!(
        (mid_x - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-4,
        "LINEAR rotation across -170/+170 deg seam must take 180 deg short arc, got {mid_x:?}"
    );
    assert!(
        (local.bones[bone_leaf].translation.x - 0.5).abs() < 1e-3,
        "CUBICSPLINE leaf x(0.25) expected 0.5, got {}",
        local.bones[bone_leaf].translation.x
    );
    // At t = 0.75:
    // - STEP root holds (0, 1, 0)
    // - CUBICSPLINE leaf at s = 0.5 of smoothstep [1 -> 2] equals 1.5!
    clip.sample_into(&skin.skeleton, 0.75, false, &mut local);
    assert!(
        (local.bones[bone_root].translation - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5,
        "STEP track must hold second value at t=0.75, got {:?}",
        local.bones[bone_root].translation
    );
    assert!(
        (local.bones[bone_leaf].translation.x - 1.5).abs() < 1e-3,
        "CUBICSPLINE leaf x(0.75) expected 1.5, got {}",
        local.bones[bone_leaf].translation.x
    );
    assert!(scrim_math::spatial::is_normalized4(
        local.bones[bone_mid].rotation
    ));

    // End-to-end eval_model_pose -> eval_skin_palette -> LBS & DQS skinning & Frame::validate!
    let mut model = ModelPose::default();
    let mut palette = SkinPalette::default();
    skin.skeleton.eval_model_pose(&local, &mut model);
    skin.skeleton.eval_skin_palette(&model, &mut palette);

    let mut out_lbs = vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2]); 3];
    skin_vertices_into(
        &prim.mesh.vertices,
        infs.influences(),
        &palette.matrices,
        &mut out_lbs,
    )
    .expect("LBS skinning on imported GLB");

    let mut out_dqs = out_lbs.clone();
    skin_vertices_dqs_into(
        &prim.mesh.vertices,
        infs.influences(),
        &palette.matrices,
        &TierADeformParams::default(),
        &mut out_dqs,
    )
    .expect("DQS skinning on imported GLB");

    let mut frame = Frame::default();
    frame
        .custom_meshes
        .insert(prim.name.clone(), prim.mesh.clone());
    frame
        .skin_influences
        .insert(prim.name.clone(), infs.clone());
    frame
        .skin_palettes
        .insert(1, SkinPaletteData::new(palette.matrices.clone()).unwrap());
    frame.instances.push(
        Instance::new(
            1,
            "imported_rig",
            Primitive::Custom(prim.name.clone()),
            Vec3::ZERO,
            prim.material,
        )
        .with_skin_palette(1),
    );
    frame.validate().expect("skinned imported Frame validates");
}

#[test]
fn data_uri_base64_file_loaders_and_traversal_symlink_negatives() {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let positions = f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let png_bytes = make_png_rgba(1, 1, &[255, 128, 64, 255]);

    // 1. Embedded data: base64 URIs in load_gltf_bytes.
    let data_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{
            "uri": format!("data:application/octet-stream;base64,{}", encode_base64(&positions)),
            "byteLength": positions.len()
        }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": positions.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "images": [{ "uri": format!("data:image/png;base64,{}", encode_base64(&png_bytes)) }],
        "textures": [{ "source": 0 }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }]
    });
    let empty_ext = BTreeMap::new();
    let from_data_uri = load_gltf_bytes(
        &serde_json::to_vec(&data_doc).unwrap(),
        &empty_ext,
        &GltfImportConfig::default(),
    )
    .expect("load data URI glTF");
    assert_eq!(from_data_uri.primitives.len(), 1);
    assert_eq!(from_data_uri.textures.len(), 1);

    // 2. Native file loaders (load_gltf_file & load_glb_file) + parity + traversal/symlink rejection.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("scrim-gltf-test-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();

    fs::write(dir.join("mesh.bin"), &positions).unwrap();
    fs::write(dir.join("tex.png"), &png_bytes).unwrap();
    let file_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "mesh.bin", "byteLength": positions.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": positions.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "images": [{ "uri": "tex.png" }],
        "textures": [{ "source": 0 }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }]
    });
    let gltf_path = dir.join("scene.gltf");
    fs::write(&gltf_path, serde_json::to_vec(&file_doc).unwrap()).unwrap();
    let from_file =
        load_gltf_file(&gltf_path, &GltfImportConfig::default()).expect("load_gltf_file");
    assert_eq!(from_file, from_data_uri);

    // Also round-trip via load_glb_file.
    let mut bin = positions.clone();
    let (p_off, p_len) = append_aligned(&mut bin, &png_bytes);
    let glb_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": positions.len() },
            { "buffer": 0, "byteOffset": p_off, "byteLength": p_len }
        ],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "images": [{ "bufferView": 1, "mimeType": "image/png" }],
        "textures": [{ "source": 0 }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }]
    });
    let glb_path = dir.join("scene.glb");
    fs::write(&glb_path, build_glb(&glb_doc, &bin)).unwrap();
    let from_glb_file =
        load_glb_file(&glb_path, &GltfImportConfig::default()).expect("load_glb_file");
    assert_eq!(from_glb_file, from_data_uri);

    // Path traversal URIs rejected with E-ASSET.
    for bad_uri in [
        "../secret.bin",
        "/etc/passwd",
        "sub\\mesh.bin",
        "http://example.com/a.bin",
    ] {
        let bad_doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": bad_uri, "byteLength": 4 }]
        });
        let p = dir.join("bad.gltf");
        fs::write(&p, serde_json::to_vec(&bad_doc).unwrap()).unwrap();
        let err = load_gltf_file(&p, &GltfImportConfig::default()).unwrap_err();
        assert_eq!(
            err.code, "E-ASSET",
            "bad_uri `{bad_uri}` must fail with E-ASSET"
        );
    }

    // Unix symlink rejection on both entry file and external buffer.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_glb = dir.join("link.glb");
        symlink(&glb_path, &sym_glb).unwrap();
        let err = load_glb_file(&sym_glb, &GltfImportConfig::default()).unwrap_err();
        assert_eq!(err.code, "E-ASSET");

        let sym_bin = dir.join("link.bin");
        symlink(dir.join("mesh.bin"), &sym_bin).unwrap();
        let sym_doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "link.bin", "byteLength": positions.len() }]
        });
        let sym_gltf = dir.join("sym.gltf");
        fs::write(&sym_gltf, serde_json::to_vec(&sym_doc).unwrap()).unwrap();
        let err2 = load_gltf_file(&sym_gltf, &GltfImportConfig::default()).unwrap_err();
        assert_eq!(err2.code, "E-ASSET");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adversarial_container_schema_codec_dag_and_dos_negatives() {
    let assert_asset_err = |res: Result<_, scrim_core::Error>, label: &str| {
        let err = res.expect_err(&format!("{label} should fail"));
        assert_eq!(err.code, "E-ASSET", "{label} wrong code: {err:?}");
    };
    let cfg = GltfImportConfig::default();

    // 1. Container errors: short, bad magic, bad version, length mismatch, non-JSON first chunk.
    assert_asset_err(load_glb_bytes(&[0u8; 8], &cfg), "short GLB");
    let mut good_glb = build_glb(&json!({"asset": {"version": "2.0"}}), &[]);
    let mut bad_magic = good_glb.clone();
    bad_magic[0] = b'X';
    assert_asset_err(load_glb_bytes(&bad_magic, &cfg), "bad GLB magic");

    let mut bad_ver = good_glb.clone();
    bad_ver[4] = 1;
    assert_asset_err(load_glb_bytes(&bad_ver, &cfg), "GLB version 1");

    let mut bad_len = good_glb.clone();
    bad_len.push(0);
    assert_asset_err(load_glb_bytes(&bad_len, &cfg), "GLB length mismatch");

    let mut non_json_first = good_glb.clone();
    non_json_first[16..20].copy_from_slice(&0x004E_4942u32.to_le_bytes());
    assert_asset_err(load_glb_bytes(&non_json_first, &cfg), "BIN chunk first");

    // Unknown trailing chunk is safely skipped per glTF 2.0 §4.4.2!
    let mut with_extra = good_glb.clone();
    with_extra.extend_from_slice(&4u32.to_le_bytes());
    with_extra.extend_from_slice(&0x5859_5A57u32.to_le_bytes()); // custom "WZYX"
    with_extra.extend_from_slice(&[1, 2, 3, 4]);
    let new_len = with_extra.len() as u32;
    with_extra[8..12].copy_from_slice(&new_len.to_le_bytes());
    load_glb_bytes(&with_extra, &cfg).expect("unknown non-first GLB chunk must be skipped");
    let _ = &mut good_glb;

    // 2. Schema & extension rejections.
    let empty = BTreeMap::new();
    assert_asset_err(
        load_gltf_bytes(br#"{"asset":{"version":"1.0"}}"#, &empty, &cfg),
        "glTF 1.0",
    );
    assert_asset_err(
        load_gltf_bytes(
            br#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"]}"#,
            &empty,
            &cfg,
        ),
        "unsupported extensionsRequired",
    );

    // 3. Sparse accessor & non-TRIANGLES mode rejected.
    let positions = f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let sparse_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": positions.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": positions.len() }],
        "accessors": [{
            "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "sparse": { "count": 1 }
        }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&sparse_doc, &positions), &cfg),
        "sparse accessor",
    );

    let strip_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": positions.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": positions.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 5 }] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&strip_doc, &positions), &cfg),
        "TRIANGLE_STRIP mode",
    );

    // 4. Cyclic node DAG, shear matrix, negative-scale/reflection matrix, matrix+TRS conflict.
    let cycle_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "children": [1] }, { "children": [0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&cycle_doc, &[]), &cfg),
        "cyclic node DAG",
    );

    let shear_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "matrix": [1.0, 0.0, 0.0, 0.0,  0.2, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&shear_doc, &[]), &cfg),
        "sheared node matrix",
    );

    let reflect_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "matrix": [-1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&reflect_doc, &[]), &cfg),
        "reflection matrix",
    );

    let both_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "matrix": [1.0,0.0,0.0,0.0, 0.0,1.0,0.0,0.0, 0.0,0.0,1.0,0.0, 0.0,0.0,0.0,1.0], "translation": [1.0, 0.0, 0.0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&both_doc, &[]), &cfg),
        "matrix + translation conflict",
    );

    // 5. Invalid base64 (non-canonical pad bits & bad char).
    let bad_b64_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "data:application/octet-stream;base64,AB==", "byteLength": 1 }]
    });
    assert_asset_err(
        load_gltf_bytes(&serde_json::to_vec(&bad_b64_doc).unwrap(), &empty, &cfg),
        "non-zero base64 pad bits",
    );

    // 6. JPEG rejection, PNG over max_image_dim, and texCoord != 0 rejection/opt-in.
    let jpeg_bytes = [
        0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01,
    ];
    let jpeg_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": jpeg_bytes.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": jpeg_bytes.len() }],
        "images": [{ "bufferView": 0, "mimeType": "image/jpeg" }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&jpeg_doc, &jpeg_bytes), &cfg),
        "JPEG mimeType rejected",
    );

    let png4x4 = make_png_rgba(4, 4, &[255u8; 64]);
    let dim_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": png4x4.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": png4x4.len() }],
        "images": [{ "bufferView": 0, "mimeType": "image/png" }],
        "textures": [{ "source": 0 }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0, "texCoord": 1 } } }]
    });
    let dim_glb = build_glb(&dim_doc, &png4x4);
    assert_asset_err(
        load_glb_bytes(
            &dim_glb,
            &GltfImportConfig {
                max_image_dim: 2,
                ..Default::default()
            },
        ),
        "PNG exceeds max_image_dim",
    );
    assert_asset_err(
        load_glb_bytes(&dim_glb, &cfg),
        "texCoord=1 rejected by default",
    );
    load_glb_bytes(
        &dim_glb,
        &GltfImportConfig {
            allow_nonzero_texcoord: true,
            ..Default::default()
        },
    )
    .expect("texCoord=1 allowed when opted in");

    // 7. Non-monotonic animation timestamps & invalid config rejected.
    let bad_anim_bin = f32s_to_bytes(&[0.5, 0.25, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let bad_anim_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "name": "n0" }],
        "buffers": [{ "byteLength": bad_anim_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 8 },
            { "buffer": 0, "byteOffset": 8, "byteLength": 24 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" }
        ],
        "animations": [{
            "samplers": [{ "input": 0, "output": 1 }],
            "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
        }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_anim_doc, &bad_anim_bin), &cfg),
        "non-monotonic animation timestamps",
    );

    assert_asset_err(
        load_glb_bytes(
            &build_glb(&json!({"asset":{"version":"2.0"}}), &[]),
            &GltfImportConfig {
                cubic_resample_hz: 0.0,
                ..Default::default()
            },
        ),
        "invalid cubic_resample_hz",
    );
}

#[test]
fn spec_edge_cases_scene_roots_restart_index_stride_dup_meshes_and_large_step() {
    let cfg = GltfImportConfig::default();
    let assert_asset_err = |res: Result<_, scrim_core::Error>, label: &str| {
        let err = res.expect_err(&format!("{label} should fail"));
        assert_eq!(err.code, "E-ASSET", "{label} wrong code: {err:?}");
    };

    // 1. Non-root node or duplicate node in scenes[0].nodes rejected.
    let bad_scene_nonroot = json!({
        "asset": { "version": "2.0" },
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [{ "children": [1] }, {}]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_scene_nonroot, &[]), &cfg),
        "non-root node in scenes[0].nodes",
    );
    let bad_scene_dup = json!({
        "asset": { "version": "2.0" },
        "scenes": [{ "nodes": [0, 0] }],
        "nodes": [{}]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_scene_dup, &[]), &cfg),
        "duplicate node in scenes[0].nodes",
    );

    // 2. Primitive restart index (u8::MAX = 255) rejected per glTF 2.0 §3.7.2.1.
    let mut restart_bin = f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let (r_off, r_len) = append_aligned(&mut restart_bin, &[0u8, 1, 255]);
    let restart_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": restart_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": r_off, "byteLength": r_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5121, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&restart_doc, &restart_bin), &cfg),
        "u8::MAX primitive restart index",
    );

    // 3. Unaligned byteStride (stride 13 on FLOAT VEC3) and non-FLOAT POSITION rejected.
    let pos_bin = f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let bad_stride_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": pos_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": pos_bin.len(), "byteStride": 13 }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_stride_doc, &pos_bin), &cfg),
        "unaligned byteStride",
    );

    let int_pos_bin = vec![0u8; 12];
    let bad_pos_type = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": int_pos_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": int_pos_bin.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5121, "count": 3, "type": "VEC3" }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_pos_type, &int_pos_bin), &cfg),
        "non-FLOAT POSITION accessor",
    );

    // 4. Duplicate mesh names produce deterministically disambiguated unique primitive names.
    let dup_mesh_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": 36 }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "meshes": [
            { "name": "shared", "primitives": [{ "attributes": { "POSITION": 0 } }] },
            { "name": "shared", "primitives": [{ "attributes": { "POSITION": 0 } }] }
        ]
    });
    let dup_asset = load_glb_bytes(&build_glb(&dup_mesh_doc, &pos_bin[..36]), &cfg)
        .expect("duplicate mesh names disambiguated cleanly");
    assert_eq!(dup_asset.primitives.len(), 2);
    assert_ne!(dup_asset.primitives[0].name, dup_asset.primitives[1].name);

    // 5. Large-timestamp STEP animation (t = 5000.0 where f32 ULP > 1e-4) holds cleanly.
    let step_bin = f32s_to_bytes(&[
        0.0, 5000.0, // times
        0.0, 0.0, 0.0, // v0
        0.0, 10.0, 0.0, // v1
    ]);
    let step_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "name": "root" }],
        "skins": [{ "joints": [0] }],
        "buffers": [{ "byteLength": step_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 8 },
            { "buffer": 0, "byteOffset": 8, "byteLength": 24 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" }
        ],
        "animations": [{
            "samplers": [{ "input": 0, "output": 1, "interpolation": "STEP" }],
            "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
        }]
    });
    let step_asset =
        load_glb_bytes(&build_glb(&step_doc, &step_bin), &cfg).expect("large-t STEP clip");
    let mut local = LocalPose::default();
    step_asset.clips[0].sample_into(&step_asset.skins[0].skeleton, 4999.0, false, &mut local);
    assert!(
        local.bones[0].translation.y.abs() < 1e-6,
        "STEP track must still hold v0 at t=4999.0, got {:?}",
        local.bones[0].translation
    );
}

#[test]
fn pass1_anim_rotations_single_key_nonzero_start_morph_and_dups() {
    let mut bin = Vec::new();
    // Non-zero start time [0.5, 1.5]
    let (t2_off, t2_len) = append_aligned(&mut bin, &f32s_to_bytes(&[0.5, 1.5]));
    // Single-keyframe time [0.25]
    let (t1_off, t1_len) = append_aligned(&mut bin, &f32s_to_bytes(&[0.25]));
    // Morph weights time [0.0, 5000.0] (must NOT stretch clip duration!)
    let (tm_off, tm_len) = append_aligned(&mut bin, &f32s_to_bytes(&[0.0, 5000.0]));
    let (wm_off, wm_len) = append_aligned(&mut bin, &f32s_to_bytes(&[0.0, 1.0]));

    let q0 = quat_from_rotation_y(0.0);
    let q90 = quat_from_rotation_y(90.0_f32.to_radians());
    // STEP rotation [q0, q90]
    let (sr_off, sr_len) = append_aligned(
        &mut bin,
        &f32s_to_bytes(&[q0.x, q0.y, q0.z, q0.w, q90.x, q90.y, q90.z, q90.w]),
    );
    // CUBICSPLINE rotation (2 keys * 3 = 6 VEC4s)
    let (cr_off, cr_len) = append_aligned(
        &mut bin,
        &f32s_to_bytes(&[
            0.0, 0.0, 0.0, 0.0, q0.x, q0.y, q0.z, q0.w, 0.0, 0.0, 0.0, 0.0, // k0
            0.0, 0.0, 0.0, 0.0, q90.x, q90.y, q90.z, q90.w, 0.0, 0.0, 0.0, 0.0, // k1
        ]),
    );
    // Single-keyframe CUBICSPLINE translation (1 key * 3 = 3 VEC3s)
    let (ct1_off, ct1_len) = append_aligned(
        &mut bin,
        &f32s_to_bytes(&[0.0, 0.0, 0.0, 1.25, 2.5, -0.5, 0.0, 0.0, 0.0]),
    );
    // Single-keyframe CUBICSPLINE rotation (1 key * 3 = 3 VEC4s)
    let (cr1_off, cr1_len) = append_aligned(
        &mut bin,
        &f32s_to_bytes(&[
            0.0, 0.0, 0.0, 0.0, q90.x, q90.y, q90.z, q90.w, 0.0, 0.0, 0.0, 0.0,
        ]),
    );

    let doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [
            { "name": "n0", "children": [1, 2] },
            { "name": "n1" },
            { "name": "n2" }
        ],
        "skins": [
            { "name": "dup_skin", "joints": [0, 1, 2] },
            { "name": "dup_skin", "joints": [0, 1, 2] }
        ],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": t2_off, "byteLength": t2_len },
            { "buffer": 0, "byteOffset": t1_off, "byteLength": t1_len },
            { "buffer": 0, "byteOffset": tm_off, "byteLength": tm_len },
            { "buffer": 0, "byteOffset": wm_off, "byteLength": wm_len },
            { "buffer": 0, "byteOffset": sr_off, "byteLength": sr_len },
            { "buffer": 0, "byteOffset": cr_off, "byteLength": cr_len },
            { "buffer": 0, "byteOffset": ct1_off, "byteLength": ct1_len },
            { "buffer": 0, "byteOffset": cr1_off, "byteLength": cr1_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 1, "componentType": 5126, "count": 1, "type": "SCALAR" },
            { "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC4" },
            { "bufferView": 5, "componentType": 5126, "count": 6, "type": "VEC4" },
            { "bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 7, "componentType": 5126, "count": 3, "type": "VEC4" }
        ],
        "animations": [
            {
                "name": "dup_clip",
                "samplers": [
                    { "input": 0, "output": 4, "interpolation": "STEP" },
                    { "input": 0, "output": 5, "interpolation": "CUBICSPLINE" },
                    { "input": 1, "output": 6, "interpolation": "CUBICSPLINE" },
                    { "input": 1, "output": 7, "interpolation": "CUBICSPLINE" },
                    { "input": 2, "output": 3, "interpolation": "LINEAR" }
                ],
                "channels": [
                    { "sampler": 0, "target": { "node": 0, "path": "rotation" } },
                    { "sampler": 1, "target": { "node": 1, "path": "rotation" } },
                    { "sampler": 2, "target": { "node": 2, "path": "translation" } },
                    { "sampler": 3, "target": { "node": 2, "path": "rotation" } },
                    { "sampler": 4, "target": { "node": 0, "path": "weights" } }
                ]
            },
            {
                "name": "dup_clip",
                "samplers": [{ "input": 1, "output": 6, "interpolation": "CUBICSPLINE" }],
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
            }
        ]
    });

    let asset =
        load_glb_bytes(&build_glb(&doc, &bin), &GltfImportConfig::default()).expect("anim pass1");
    assert_eq!(asset.skins.len(), 2);
    assert_ne!(asset.skins[0].name, asset.skins[1].name);
    assert_eq!(asset.clips.len(), 2);
    assert_ne!(asset.clips[0].name(), asset.clips[1].name());
    assert!(
        asset.warnings.iter().any(|w| w.contains("weights")),
        "morph weights must emit warning"
    );
    // Morph channel ending at t=5000.0 must NOT inflate clip[0] duration beyond 1.5!
    assert!((asset.clips[0].duration() - 1.5).abs() < 1e-5);

    let skel = &asset.skins[0].skeleton;
    let mut local = LocalPose::default();
    asset.clips[0].sample_into(skel, 1.0, false, &mut local);
    // STEP rotation on n0 still holds q0 (identity) at t = 1.0 (< 1.5)
    assert!(
        (local.bones[0].rotation.w - 1.0).abs() < 1e-5,
        "STEP rotation must hold q0 at t=1.0, got {:?}",
        local.bones[0].rotation
    );
    // CUBICSPLINE rotation on n1 at midpoint t=1.0 is ~45 deg Y and unit normalized
    assert!(scrim_math::spatial::is_normalized4(local.bones[1].rotation));
    let q45 = quat_from_rotation_y(45.0_f32.to_radians());
    assert!((local.bones[1].rotation.y - q45.y).abs() < 1e-3);
    // Single-keyframe CUBICSPLINE translation & rotation on n2 preserved cleanly
    assert!((local.bones[2].translation - Vec3::new(1.25, 2.5, -0.5)).length() < 1e-5);
    assert!(scrim_math::spatial::is_normalized4(local.bones[2].rotation));
    assert!((local.bones[2].rotation.y - q90.y).abs() < 1e-5);
}

#[test]
fn pass1_skins_fallback_ibm_intermediate_ancestors_and_matrix_boundaries() {
    let cfg = GltfImportConfig::default();
    let assert_asset_err = |res: Result<_, scrim_core::Error>, label: &str| {
        let err = res.expect_err(&format!("{label} should fail"));
        assert_eq!(err.code, "E-ASSET", "{label} wrong code: {err:?}");
    };

    // 1. Fallback IBM (inverseBindMatrices omitted) + intermediate non-joint ancestor +
    //    non-uniform scale + 90-deg Y rotation matrix decomposition.
    // Col0 = 90degY(2,0,0) = (0,0,-2); Col1 = (0,0.5,0); Col2 = 90degY(0,0,3) = (3,0,0); T = (1,2,3)
    let non_uniform_mat = [
        0.0, 0.0, -2.0, 0.0, // c0
        0.0, 0.5, 0.0, 0.0, // c1
        3.0, 0.0, 0.0, 0.0, // c2
        1.0, 2.0, 3.0, 1.0, // c3
    ];
    let fallback_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [
            { "name": "root_joint", "children": [1], "translation": [0.0, 1.0, 0.0] },
            { "name": "helper_non_joint", "children": [2], "translation": [0.0, 0.5, 0.0] },
            { "name": "child_joint", "translation": [0.0, 0.25, 0.0] },
            { "name": "scaled_rot", "matrix": non_uniform_mat }
        ],
        "skins": [
            // skin 0 has NO skeleton root and omits inverseBindMatrices -> must pull in node 1!
            { "name": "auto_ibm", "joints": [2, 0] }
        ]
    });
    let asset = load_glb_bytes(&build_glb(&fallback_doc, &[]), &cfg).expect("fallback IBM skin");
    let skin = &asset.skins[0];
    assert_eq!(skin.joint_nodes, vec![0, 1, 2]);
    assert_eq!(skin.gltf_joint_to_bone, vec![2, 0]);
    // At bind pose, eval_skin_palette with computed fallback IBMs must yield exact Identity!
    let bind = skin.skeleton.bind_local_pose();
    let mut model = ModelPose::default();
    let mut palette = SkinPalette::default();
    skin.skeleton.eval_model_pose(&bind, &mut model);
    skin.skeleton.eval_skin_palette(&model, &mut palette);
    for (bi, m) in palette.matrices.iter().enumerate() {
        for r in 0..4 {
            for c in 0..4 {
                let want = if r == c { 1.0_f32 } else { 0.0_f32 };
                assert!(
                    (m[c * 4 + r] - want).abs() < 1e-5,
                    "fallback IBM skin[{bi}] ({r},{c}) expected {want}, got {}",
                    m[c * 4 + r]
                );
            }
        }
    }
    // Verify non-uniform scale + rotation recovery on node 3.
    let n3 = &asset.nodes[3];
    assert!((Vec3::from_array(n3.translation) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
    assert!((Vec3::from_array(n3.scale) - Vec3::new(2.0, 0.5, 3.0)).length() < 1e-5);
    let q90 = quat_from_rotation_y(90.0_f32.to_radians());
    assert!((n3.rotation_xyzw[1] - q90.y).abs() < 1e-5);
    assert!((n3.rotation_xyzw[3] - q90.w).abs() < 1e-5);

    // 2. Boundary parity between TRS, matrix, and fallback IBM:
    //    - General nodes accept MIN_NODE_SCALE = 1e-3 on BOTH TRS and matrix (det = 1e-9 > 1e-12).
    //    - Skinned joints also satisfy scrim-anim's MIN_BONE_SCALE = 0.01 on TRS, matrix, and fallback IBM.
    let ok_1e3 = json!({
        "asset": { "version": "2.0" },
        "nodes": [
            { "name": "trs_node_1e3", "scale": [1e-3, 1e-3, 1e-3] },
            { "name": "mat_node_1e3", "matrix": [1e-3,0.0,0.0,0.0, 0.0,1e-3,0.0,0.0, 0.0,0.0,1e-3,0.0, 0.0,0.0,0.0,1.0] },
            { "name": "trs_joint_ok", "scale": [0.01, 0.01, 0.01] },
            { "name": "mat_joint_ok", "matrix": [0.01,0.0,0.0,0.0, 0.0,0.01,0.0,0.0, 0.0,0.0,0.01,0.0, 0.0,0.0,0.0,1.0] }
        ],
        "skins": [{ "joints": [2, 3] }]
    });
    load_glb_bytes(&build_glb(&ok_1e3, &[]), &cfg).expect(
        "1e-3 node scale and 0.01 joint scale must succeed on TRS, matrix, and fallback IBM",
    );

    let bad_trs_1e4 = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "scale": [1e-4, 1e-4, 1e-4] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_trs_1e4, &[]), &cfg),
        "TRS scale 1e-4 rejected",
    );
    let bad_mat_1e4 = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "matrix": [1e-4,0.0,0.0,0.0, 0.0,1e-4,0.0,0.0, 0.0,0.0,1e-4,0.0, 0.0,0.0,0.0,1.0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&bad_mat_1e4, &[]), &cfg),
        "matrix scale 1e-4 rejected",
    );

    // 3. Non-affine bottom row [0,0,0,2] rejected (and NaN JSON rejected).
    let non_affine = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "matrix": [1.0,0.0,0.0,0.0, 0.0,1.0,0.0,0.0, 0.0,0.0,1.0,0.0, 0.0,0.0,0.0,2.0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&non_affine, &[]), &cfg),
        "non-affine bottom row [0,0,0,2]",
    );
    // NaN IBM in binary accessor rejected.
    let mut nan_ibm = [0.0_f32; 16];
    nan_ibm[0] = 1.0;
    nan_ibm[5] = 1.0;
    nan_ibm[10] = 1.0;
    nan_ibm[15] = 1.0;
    nan_ibm[12] = f32::NAN;
    let nan_ibm_bin = f32s_to_bytes(&nan_ibm);
    let nan_ibm_doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "name": "j0" }],
        "buffers": [{ "byteLength": nan_ibm_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": nan_ibm_bin.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 1, "type": "MAT4" }],
        "skins": [{ "joints": [0], "inverseBindMatrices": 0 }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&nan_ibm_doc, &nan_ibm_bin), &cfg),
        "NaN IBM rejected",
    );

    // 4. Node binding a skin to a mesh primitive without JOINTS_0/WEIGHTS_0 rejected (glTF 2.0 §3.7.3.1).
    let pos_bin = f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let missing_joints_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": pos_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": pos_bin.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
        "nodes": [{ "name": "j0" }, { "name": "holder", "mesh": 0, "skin": 0 }],
        "skins": [{ "joints": [0] }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&missing_joints_doc, &pos_bin), &cfg),
        "skinned mesh missing JOINTS_0/WEIGHTS_0",
    );
}

#[test]
fn pass1_security_container_base64_png_and_budget_negatives() {
    let cfg = GltfImportConfig::default();
    let empty = BTreeMap::new();
    let assert_asset_err = |res: Result<_, scrim_core::Error>, label: &str| {
        let err = res.expect_err(&format!("{label} should fail"));
        assert_eq!(err.code, "E-ASSET", "{label} wrong code: {err:?}");
    };

    // 1. RGB, Grayscale, GrayscaleAlpha, and 16-bit RGBA PNG expansion all decode cleanly.
    let encode_custom_png = |ct: png::ColorType, bd: png::BitDepth, raw: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(Cursor::new(&mut out), 1, 1);
            enc.set_color(ct);
            enc.set_depth(bd);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(raw).unwrap();
        }
        out
    };
    let png_rgb = encode_custom_png(png::ColorType::Rgb, png::BitDepth::Eight, &[10, 20, 30]);
    let png_gray = encode_custom_png(png::ColorType::Grayscale, png::BitDepth::Eight, &[77]);
    let png_ga = encode_custom_png(
        png::ColorType::GrayscaleAlpha,
        png::BitDepth::Eight,
        &[88, 128],
    );
    let png_rgba16 = encode_custom_png(
        png::ColorType::Rgba,
        png::BitDepth::Sixteen,
        &[0xAA, 0x00, 0xBB, 0x00, 0xCC, 0x00, 0xDD, 0x00],
    );
    let mut png_bin = Vec::new();
    let (o0, l0) = append_aligned(&mut png_bin, &png_rgb);
    let (o1, l1) = append_aligned(&mut png_bin, &png_gray);
    let (o2, l2) = append_aligned(&mut png_bin, &png_ga);
    let (o3, l3) = append_aligned(&mut png_bin, &png_rgba16);
    let png_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": png_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": o0, "byteLength": l0 },
            { "buffer": 0, "byteOffset": o1, "byteLength": l1 },
            { "buffer": 0, "byteOffset": o2, "byteLength": l2 },
            { "buffer": 0, "byteOffset": o3, "byteLength": l3 }
        ],
        "images": [
            { "bufferView": 0, "mimeType": "image/png" },
            { "bufferView": 1, "mimeType": "image/png" },
            { "bufferView": 2, "mimeType": "image/png" },
            { "bufferView": 3, "mimeType": "image/png" }
        ],
        "textures": [{ "source": 0 }, { "source": 1 }, { "source": 2 }, { "source": 3 }],
        "materials": [
            { "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } },
            { "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorTexture": { "index": 1 } } },
            { "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorTexture": { "index": 2 } } },
            { "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorTexture": { "index": 3 } } }
        ]
    });
    let png_asset = load_glb_bytes(&build_glb(&png_doc, &png_bin), &cfg).expect("png formats");
    assert_eq!(png_asset.textures[&1].rgba(), &[10, 20, 30, 255]);
    assert_eq!(png_asset.textures[&5].rgba(), &[77, 77, 77, 255]);
    assert_eq!(png_asset.textures[&9].rgba(), &[88, 88, 88, 128]);
    assert_eq!(png_asset.textures[&13].rgba(), &[0xAA, 0xBB, 0xCC, 0xDD]);

    // 2. Cumulative MAX_DECOMPRESSED_IMAGE_BYTES (64 MiB) rejection across 2 PNGs
    //    (two 4096x2049 solid grayscale PNGs = ~20 KiB compressed each, 67,141,632 B RGBA8 > 64 MiB).
    let mut big_png = Vec::new();
    {
        let mut enc = png::Encoder::new(Cursor::new(&mut big_png), 4096, 2049);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        let row = vec![128u8; 4096 * 2049];
        w.write_image_data(&row).unwrap();
    }
    let big_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": big_png.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": big_png.len() }],
        "images": [
            { "bufferView": 0, "mimeType": "image/png" },
            { "bufferView": 0, "mimeType": "image/png" }
        ]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&big_doc, &big_png), &cfg),
        "cumulative MAX_DECOMPRESSED_IMAGE_BYTES exceeded",
    );

    // 3. Combined JSON + data: buffer + data: image URI budget enforcement (P1 #1 Counterexample B).
    let tiny_buf = vec![0u8; 256];
    let tiny_png = make_png_rgba(1, 1, &[1, 2, 3, 255]);
    let combined_doc = serde_json::to_vec(&json!({
        "asset": { "version": "2.0" },
        "buffers": [{
            "uri": format!("data:application/octet-stream;base64,{}", encode_base64(&tiny_buf)),
            "byteLength": tiny_buf.len()
        }],
        "images": [{
            "uri": format!("data:image/png;base64,{}", encode_base64(&tiny_png))
        }]
    }))
    .unwrap();
    // JSON alone is ~560 bytes; JSON + buffer (256) + image (~70) ~= 886 bytes.
    // Set max_bytes = combined_doc.len() + 260 so JSON + buffer fits, but adding image exceeds max_bytes!
    let tight_limit = (combined_doc.len() as u64) + (tiny_buf.len() as u64) + 10;
    assert_asset_err(
        load_gltf_bytes(
            &combined_doc,
            &empty,
            &GltfImportConfig {
                max_bytes: tight_limit,
                ..cfg
            },
        ),
        "combined JSON + buffer + data URI image exceeds max_bytes",
    );

    // 4. GLB container negatives: duplicate BIN, duplicate JSON, truncated chunk header,
    //    unaligned chunk length, and payload exceeding max_bytes.
    let base_json = br#"{"asset":{"version":"2.0"}} "#; // 28 bytes (4-byte aligned)
    let make_raw_glb = |chunks: &[(&[u8], u32)]| -> Vec<u8> {
        let body: usize = chunks.iter().map(|(d, _)| 8 + d.len()).sum();
        let total = 12 + body;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        for &(data, ty) in chunks {
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    };
    let dup_bin = make_raw_glb(&[
        (base_json, 0x4E4F_534A),
        (&[0, 0, 0, 0], 0x004E_4942),
        (&[0, 0, 0, 0], 0x004E_4942),
    ]);
    assert_asset_err(load_glb_bytes(&dup_bin, &cfg), "GLB duplicate BIN");

    let dup_json = make_raw_glb(&[(base_json, 0x4E4F_534A), (base_json, 0x4E4F_534A)]);
    assert_asset_err(load_glb_bytes(&dup_json, &cfg), "GLB duplicate JSON");

    let mut trunc_chunk_hdr = make_raw_glb(&[(base_json, 0x4E4F_534A)]);
    trunc_chunk_hdr.extend_from_slice(&[0u8; 4]);
    let t_len = trunc_chunk_hdr.len() as u32;
    trunc_chunk_hdr[8..12].copy_from_slice(&t_len.to_le_bytes());
    assert_asset_err(
        load_glb_bytes(&trunc_chunk_hdr, &cfg),
        "GLB truncated chunk header",
    );

    let mut unaligned_chunk =
        make_raw_glb(&[(base_json, 0x4E4F_534A), (&[0, 0, 0, 0], 0x004E_4942)]);
    let bin_hdr_off = 12 + 8 + base_json.len();
    unaligned_chunk[bin_hdr_off..bin_hdr_off + 4].copy_from_slice(&3u32.to_le_bytes());
    assert_asset_err(
        load_glb_bytes(&unaligned_chunk, &cfg),
        "GLB unaligned chunk length",
    );

    let valid_glb = make_raw_glb(&[(base_json, 0x4E4F_534A)]);
    assert_asset_err(
        load_glb_bytes(
            &valid_glb,
            &GltfImportConfig {
                max_bytes: 16,
                ..cfg
            },
        ),
        "GLB payload exceeds max_bytes",
    );

    // 5. Strict RFC 4648 base64 negatives: embedded '=', whitespace, bad length, single-pad bad bits.
    for (bad_b64, label) in [
        ("AA=A", "embedded '='"),
        ("AA A", "whitespace"),
        ("AAA", "non-multiple-of-4 length"),
        ("AAB=", "single-pad non-zero trailing bits"),
    ] {
        let d = serde_json::to_vec(&json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": format!("data:application/octet-stream;base64,{bad_b64}"), "byteLength": 1 }]
        }))
        .unwrap();
        assert_asset_err(load_gltf_bytes(&d, &empty, &cfg), label);
    }

    // 6. Directory symlink confinement (`dir_link/mesh.bin`) rejected on Unix.
    #[cfg(unix)]
    {
        use std::fs;
        use std::os::unix::fs::symlink;
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("scrim-gltf-dirlink-{}-{nanos}", std::process::id()));
        let real_sub = root.join("real_sub");
        let asset_dir = root.join("assets");
        fs::create_dir_all(&real_sub).unwrap();
        fs::create_dir_all(&asset_dir).unwrap();
        fs::write(real_sub.join("mesh.bin"), [0u8; 12]).unwrap();
        symlink(&real_sub, asset_dir.join("dir_link")).unwrap();
        let doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "dir_link/mesh.bin", "byteLength": 12 }]
        });
        let p = asset_dir.join("scene.gltf");
        fs::write(&p, serde_json::to_vec(&doc).unwrap()).unwrap();
        assert_asset_err(
            load_gltf_file(&p, &cfg),
            "directory symlink in external resource URI",
        );
        let _ = fs::remove_dir_all(&root);
    }
}
