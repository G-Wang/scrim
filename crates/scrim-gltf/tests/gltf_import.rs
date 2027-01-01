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

/// Helper building an indexed triangle with standard unquantized FLOAT POSITION/NORMAL/TEXCOORD_0
/// and optional extra binary + JSON customization for `KHR_mesh_quantization` tests.
fn build_unquantized_tri_buffers() -> (Vec<u8>, usize, usize, usize, usize) {
    let mut bin = Vec::new();
    let pos_bytes = f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let norm_bytes = f32s_to_bytes(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let uv_bytes = f32s_to_bytes(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let idx_bytes: Vec<u8> = [0u16, 1, 2]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let (pos_off, _) = append_aligned(&mut bin, &pos_bytes);
    let (norm_off, _) = append_aligned(&mut bin, &norm_bytes);
    let (uv_off, _) = append_aligned(&mut bin, &uv_bytes);
    let (idx_off, _) = append_aligned(&mut bin, &idx_bytes);
    (bin, pos_off, norm_off, uv_off, idx_off)
}

#[test]
fn khr_mesh_quantization_quantized_tangent_positive_and_parity() {
    let cfg = GltfImportConfig::default();

    // 1. Control GLB: identical unquantized geometry without TANGENT or KHR_mesh_quantization.
    let (ctrl_bin, pos_off, norm_off, uv_off, idx_off) = build_unquantized_tri_buffers();
    let ctrl_doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": ctrl_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": 24 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{
            "name": "character",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                "indices": 3
            }]
        }]
    });
    let control = load_glb_bytes(&build_glb(&ctrl_doc, &ctrl_bin), &cfg)
        .expect("control unquantized GLB must load");
    assert!(control.warnings.is_empty());

    // 2. Normalized I8 (BYTE 5120) TANGENT with +127, -127, and -128 handedness values.
    let mut i8_bin = ctrl_bin.clone();
    let i8_tans: [i8; 12] = [127, 0, 0, 127, 0, 127, 0, -127, 0, 0, -128, -128];
    let i8_tan_bytes: Vec<u8> = i8_tans.iter().map(|&v| v as u8).collect();
    let (tan_off, tan_len) = append_aligned(&mut i8_bin, &i8_tan_bytes);
    let i8_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": i8_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": 24 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 },
            { "buffer": 0, "byteOffset": tan_off, "byteLength": tan_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 4, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC4" }
        ],
        "meshes": [{
            "name": "character",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 4 },
                "indices": 3
            }]
        }]
    });
    let loaded_i8 = load_glb_bytes(&build_glb(&i8_doc, &i8_bin), &cfg)
        .expect("normalized BYTE TANGENT with KHR_mesh_quantization must load");
    assert_eq!(
        loaded_i8.primitives, control.primitives,
        "quantized BYTE TANGENT import must produce bit-identical MeshData to tangent-stripped control"
    );
    assert_eq!(loaded_i8.warnings.len(), 1);
    assert!(
        loaded_i8.warnings[0].contains("mesh[0].primitives[0]")
            && loaded_i8.warnings[0].contains("BYTE (5120)")
            && loaded_i8.warnings[0].contains("discarded")
            && loaded_i8.warnings[0].contains("cotangent"),
        "unexpected BYTE TANGENT warning: {}",
        loaded_i8.warnings[0]
    );

    // 3. Normalized I16 (SHORT 5122) TANGENT with +32767, -32767, and -32768 handedness values.
    let mut i16_bin = ctrl_bin.clone();
    let i16_tans: [i16; 12] = [
        32767, 0, 0, 32767, 0, -32768, 0, -32767, 0, 0, 32767, -32768,
    ];
    let i16_tan_bytes: Vec<u8> = i16_tans.into_iter().flat_map(i16::to_le_bytes).collect();
    let (tan16_off, tan16_len) = append_aligned(&mut i16_bin, &i16_tan_bytes);
    let i16_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": i16_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": 24 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 },
            { "buffer": 0, "byteOffset": tan16_off, "byteLength": tan16_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 4, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC4" }
        ],
        "meshes": [{
            "name": "character",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 4 },
                "indices": 3
            }]
        }]
    });
    let loaded_i16 = load_glb_bytes(&build_glb(&i16_doc, &i16_bin), &cfg)
        .expect("normalized SHORT TANGENT with KHR_mesh_quantization must load");
    assert_eq!(loaded_i16.primitives, control.primitives);
    assert_eq!(loaded_i16.warnings.len(), 1);
    assert!(loaded_i16.warnings[0].contains("SHORT (5122)"));

    // 4. Interleaved vertex buffer with 4-byte-aligned quantized I8 TANGENT (stride=36, offset=32).
    let mut inter_bin = Vec::new();
    let pts = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let uvs = [[0.0_f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
    for i in 0..3 {
        for c in pts[i] {
            inter_bin.extend_from_slice(&c.to_le_bytes());
        }
        for c in [0.0_f32, 0.0, 1.0] {
            inter_bin.extend_from_slice(&c.to_le_bytes());
        }
        for c in uvs[i] {
            inter_bin.extend_from_slice(&c.to_le_bytes());
        }
        inter_bin.extend_from_slice(&[127u8, 0, 0, 127]);
    }
    let idx_bytes: Vec<u8> = [0u16, 1, 2]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let (inter_idx_off, _) = append_aligned(&mut inter_bin, &idx_bytes);
    let inter_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": inter_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 3 * 36, "byteStride": 36 },
            { "buffer": 0, "byteOffset": inter_idx_off, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 0, "byteOffset": 32, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC4" },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{
            "name": "character",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3 },
                "indices": 4
            }]
        }]
    });
    let loaded_inter = load_glb_bytes(&build_glb(&inter_doc, &inter_bin), &cfg)
        .expect("interleaved quantized I8 TANGENT must load");
    assert_eq!(loaded_inter.primitives, control.primitives);
    assert_eq!(loaded_inter.warnings.len(), 1);

    // 5. Core FLOAT TANGENT produces zero warnings even when KHR_mesh_quantization is declared.
    let mut f32_bin = ctrl_bin;
    let f32_tan_bytes =
        f32s_to_bytes(&[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0]);
    let (ftan_off, ftan_len) = append_aligned(&mut f32_bin, &f32_tan_bytes);
    let f32_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": f32_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": 24 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 },
            { "buffer": 0, "byteOffset": ftan_off, "byteLength": ftan_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4" }
        ],
        "meshes": [{
            "name": "character",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 4 },
                "indices": 3
            }]
        }]
    });
    let loaded_f32 = load_glb_bytes(&build_glb(&f32_doc, &f32_bin), &cfg)
        .expect("core FLOAT TANGENT must load with zero warnings");
    assert_eq!(loaded_f32.primitives, control.primitives);
    assert!(loaded_f32.warnings.is_empty());

    // 6. Warning cap & shared quantized TANGENT accessor reuse across 260 primitives.
    let prim_entry = json!({
        "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 4 },
        "indices": 3
    });
    let many_prims = vec![prim_entry; 260];
    let mut many_doc = i8_doc;
    many_doc["meshes"][0]["primitives"] = Value::Array(many_prims);
    let loaded_many = load_glb_bytes(&build_glb(&many_doc, &i8_bin), &cfg)
        .expect("260 primitives sharing quantized TANGENT must load cleanly");
    assert_eq!(loaded_many.warnings.len(), 257);
    assert!(
        loaded_many
            .warnings
            .last()
            .unwrap()
            .contains("truncated at MAX_WARNINGS=256")
    );
}

#[test]
fn khr_mesh_quantization_rejects_unsupported_attributes_and_malformed_tangents() {
    let cfg = GltfImportConfig::default();
    let assert_err_contains = |res: Result<_, scrim_core::Error>, needle: &str, label: &str| {
        let err = res.expect_err(&format!("{label} must fail"));
        assert_eq!(err.code, "E-ASSET", "{label} wrong code: {err:?}");
        assert!(
            err.message.contains(needle),
            "{label} error `{}` missing `{needle}`",
            err.message
        );
    };

    // 1. KHR_mesh_quantization paired with another unsupported required extension.
    let paired_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization", "KHR_draco_mesh_compression"],
        "extensionsRequired": ["KHR_mesh_quantization", "KHR_draco_mesh_compression"]
    });
    assert_err_contains(
        load_glb_bytes(&build_glb(&paired_doc, &[]), &cfg),
        "KHR_draco_mesh_compression",
        "paired unsupported required extension",
    );

    let (base_bin, pos_off, norm_off, uv_off, idx_off) = build_unquantized_tri_buffers();

    // 2. Quantized POSITION (SHORT 5122) fails loudly naming primitive, attribute, and componentType.
    let mut qpos_bin = base_bin.clone();
    let qpos_bytes: Vec<u8> = [0i16, 0, 0, 100, 0, 0, 0, 100, 0]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let (qpos_off, qpos_len) = append_aligned(&mut qpos_bin, &qpos_bytes);
    let qpos_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": qpos_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": qpos_off, "byteLength": qpos_len }],
        "accessors": [{ "bufferView": 0, "componentType": 5122, "count": 3, "type": "VEC3" }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    });
    assert_err_contains(
        load_glb_bytes(&build_glb(&qpos_doc, &qpos_bin), &cfg),
        "POSITION",
        "quantized SHORT POSITION",
    );

    // 3. Quantized NORMAL (normalized BYTE 5120) fails loudly naming NORMAL and 5120.
    let mut qnorm_bin = base_bin.clone();
    let (qnorm_off, qnorm_len) = append_aligned(
        &mut qnorm_bin,
        &[0u8, 0, 127, 0, 0, 0, 127, 0, 0, 0, 127, 0],
    );
    let qnorm_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": qnorm_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": qnorm_off, "byteLength": qnorm_len, "byteStride": 4 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 } }] }]
    });
    assert_err_contains(
        load_glb_bytes(&build_glb(&qnorm_doc, &qnorm_bin), &cfg),
        "NORMAL",
        "quantized BYTE NORMAL",
    );

    // 4. Quantized TEXCOORD_0 (normalized SHORT 5122) fails loudly naming TEXCOORD_0.
    let mut quv_bin = base_bin.clone();
    let (quv_off, quv_len) = append_aligned(&mut quv_bin, &[0u8; 12]);
    let quv_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": quv_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": quv_off, "byteLength": quv_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC2" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } }] }]
    });
    assert_err_contains(
        load_glb_bytes(&build_glb(&quv_doc, &quv_bin), &cfg),
        "TEXCOORD_0",
        "quantized SHORT TEXCOORD_0",
    );

    // 5. Quantized morph target delta rejected loudly naming targets[0].
    let qmorph_doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{ "byteLength": qpos_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
            { "buffer": 0, "byteOffset": qpos_off, "byteLength": qpos_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC3" }
        ],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "targets": [{ "POSITION": 1 }]
            }]
        }]
    });
    assert_err_contains(
        load_glb_bytes(&build_glb(&qmorph_doc, &qpos_bin), &cfg),
        "targets[0]",
        "quantized morph target POSITION",
    );

    // Helper for malformed TANGENT cases.
    let make_tan_glb = |ext_req: &[&str],
                        ext_used: &[&str],
                        tan_bv_offset_pad: usize,
                        tan_acc_offset: usize,
                        tan_stride: Option<usize>,
                        tan_comp: u32,
                        tan_norm: bool,
                        tan_type: &str,
                        tan_count: usize,
                        tan_bytes: &[u8],
                        sparse: bool|
     -> Vec<u8> {
        let mut bin = base_bin.clone();
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let bv_start = bin.len() + tan_bv_offset_pad;
        bin.resize(bv_start + tan_acc_offset, 0);
        bin.extend_from_slice(tan_bytes);
        let bv_len = bin.len() - bv_start;

        let mut tan_bv = json!({
            "buffer": 0,
            "byteOffset": bv_start,
            "byteLength": bv_len
        });
        if let Some(s) = tan_stride {
            tan_bv["byteStride"] = json!(s);
        }
        let mut tan_acc = json!({
            "bufferView": 4,
            "byteOffset": tan_acc_offset,
            "componentType": tan_comp,
            "normalized": tan_norm,
            "count": tan_count,
            "type": tan_type
        });
        if sparse {
            tan_acc["sparse"] = json!({ "count": 1 });
        }

        let doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ext_used,
            "extensionsRequired": ext_req,
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": norm_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": uv_off, "byteLength": 24 },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 },
                tan_bv
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" },
                tan_acc
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 4 },
                    "indices": 3
                }]
            }]
        });
        build_glb(&doc, &bin)
    };

    let good_i8 = [127u8, 0, 0, 127, 127, 0, 0, 127, 127, 0, 0, 127];
    let khr = ["KHR_mesh_quantization"];

    // 6. Non-normalized BYTE TANGENT rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5120, false, "VEC4", 3, &good_i8, false,
            ),
            &cfg,
        ),
        "TANGENT",
        "non-normalized BYTE TANGENT",
    );

    // 7. Unsigned normalized U8 TANGENT rejected (KHR_mesh_quantization requires signed BYTE/SHORT).
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5121, true, "VEC4", 3, &good_i8, false,
            ),
            &cfg,
        ),
        "TANGENT",
        "unsigned U8 TANGENT",
    );

    // 8. Wrong accessor type (VEC3) for TANGENT rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5120, true, "VEC3", 3, &good_i8, false,
            ),
            &cfg,
        ),
        "TANGENT",
        "VEC3 TANGENT",
    );

    // 9. Wrong vertex count (2 != 3) rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                None,
                5120,
                true,
                "VEC4",
                2,
                &good_i8[..8],
                false,
            ),
            &cfg,
        ),
        "count 2 != POSITION count 3",
        "wrong TANGENT count",
    );

    // 10. Misaligned bufferView.byteOffset (+2) rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 2, 0, None, 5120, true, "VEC4", 3, &good_i8, false,
            ),
            &cfg,
        ),
        "4-byte aligned",
        "misaligned bufferView byteOffset",
    );

    // 11. Misaligned accessor.byteOffset (+2) even when bv_offset (+2) sums to 4 rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 2, 2, None, 5120, true, "VEC4", 3, &good_i8, false,
            ),
            &cfg,
        ),
        "4-byte aligned",
        "misaligned bv+acc byteOffset",
    );

    // 12. Misaligned accessor.byteOffset (+2) with 4-byte-aligned bufferView rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 2, None, 5120, true, "VEC4", 3, &good_i8, false,
            ),
            &cfg,
        ),
        "4-byte aligned",
        "misaligned accessor byteOffset",
    );

    // 13. Misaligned byteStride (6) rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                Some(6),
                5120,
                true,
                "VEC4",
                3,
                &[127u8; 18],
                false,
            ),
            &cfg,
        ),
        "multiple of 4",
        "misaligned byteStride",
    );

    // 14. Sparse quantized TANGENT rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5120, true, "VEC4", 3, &good_i8, true,
            ),
            &cfg,
        ),
        "sparse",
        "sparse quantized TANGENT",
    );

    // 15. Degenerate zero XYZ tangent vector rejected.
    let zero_xyz = [127u8, 0, 0, 127, 0, 0, 0, 127, 127, 0, 0, 127];
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5120, true, "VEC4", 3, &zero_xyz, false,
            ),
            &cfg,
        ),
        "degenerate/zero-length XYZ",
        "zero XYZ quantized TANGENT",
    );

    // 16. Invalid handedness w (0 and 126 != ±1.0) rejected.
    let bad_w_zero = [127u8, 0, 0, 127, 127, 0, 0, 0, 127, 0, 0, 127];
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                None,
                5120,
                true,
                "VEC4",
                3,
                &bad_w_zero,
                false,
            ),
            &cfg,
        ),
        "handedness",
        "w=0 quantized TANGENT",
    );
    let bad_w_126 = [127u8, 0, 0, 127, 127, 0, 0, 126, 127, 0, 0, 127];
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5120, true, "VEC4", 3, &bad_w_126, false,
            ),
            &cfg,
        ),
        "handedness",
        "w=126 quantized TANGENT",
    );

    // 17. Undeclared quantized TANGENT (omitting KHR_mesh_quantization from both extensions arrays) rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(&[], &[], 0, 0, None, 5120, true, "VEC4", 3, &good_i8, false),
            &cfg,
        ),
        "without declaring `KHR_mesh_quantization`",
        "undeclared quantized TANGENT",
    );

    // 18. SHORT (5122) negative suite: non-normalized, byteStride=4 < elem_bytes=8, w=32766,
    // w=0, zero XYZ, and misaligned bufferView byteOffset.
    let i16_bytes =
        |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let good_i16 = i16_bytes(&[32767, 0, 0, 32767, 0, 32767, 0, -32767, 0, 0, 32767, -32768]);
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 0, 0, None, 5122, false, "VEC4", 3, &good_i16, false,
            ),
            &cfg,
        ),
        "TANGENT",
        "non-normalized SHORT TANGENT",
    );
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                Some(4),
                5122,
                true,
                "VEC4",
                3,
                &good_i16,
                false,
            ),
            &cfg,
        ),
        "byteStride 4 must be in 8..=255",
        "SHORT TANGENT stride < 8",
    );
    let bad_i16_w_32766 = i16_bytes(&[32767, 0, 0, 32767, 32767, 0, 0, 32766, 32767, 0, 0, 32767]);
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                None,
                5122,
                true,
                "VEC4",
                3,
                &bad_i16_w_32766,
                false,
            ),
            &cfg,
        ),
        "handedness",
        "SHORT TANGENT w=32766",
    );
    let bad_i16_w_0 = i16_bytes(&[32767, 0, 0, 32767, 32767, 0, 0, 0, 32767, 0, 0, 32767]);
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                None,
                5122,
                true,
                "VEC4",
                3,
                &bad_i16_w_0,
                false,
            ),
            &cfg,
        ),
        "handedness",
        "SHORT TANGENT w=0",
    );
    let bad_i16_zero_xyz = i16_bytes(&[32767, 0, 0, 32767, 0, 0, 0, 32767, 32767, 0, 0, 32767]);
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &khr,
                0,
                0,
                None,
                5122,
                true,
                "VEC4",
                3,
                &bad_i16_zero_xyz,
                false,
            ),
            &cfg,
        ),
        "degenerate/zero-length XYZ",
        "SHORT TANGENT zero XYZ",
    );
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr, &khr, 2, 0, None, 5122, true, "VEC4", 3, &good_i16, false,
            ),
            &cfg,
        ),
        "4-byte aligned",
        "SHORT TANGENT misaligned bv offset",
    );

    // 19. `extensionsUsed`-only and `extensionsRequired`-only declaration loopholes rejected.
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &[],
                &khr,
                0,
                0,
                None,
                5120,
                true,
                "VEC4",
                3,
                &good_i8,
                false,
            ),
            &cfg,
        ),
        "extensionsRequired",
        "extensionsUsed-only quantized TANGENT",
    );
    assert_err_contains(
        load_glb_bytes(
            &make_tan_glb(
                &khr,
                &[],
                0,
                0,
                None,
                5120,
                true,
                "VEC4",
                3,
                &good_i8,
                false,
            ),
            &cfg,
        ),
        "extensionsUsed",
        "extensionsRequired without extensionsUsed",
    );

    // 20. Duplicate, empty, and >MAX_EXTENSIONS extension lists + >MAX_MORPH_TARGETS rejected.
    for (doc, needle, label) in [
        (
            json!({ "asset": { "version": "2.0" }, "extensionsUsed": [""] }),
            "empty extension names",
            "empty extensionsUsed entry",
        ),
        (
            json!({
                "asset": { "version": "2.0" },
                "extensionsUsed": ["KHR_mesh_quantization", "KHR_mesh_quantization"]
            }),
            "duplicate entry",
            "duplicate extensionsUsed",
        ),
        (
            json!({
                "asset": { "version": "2.0" },
                "extensionsUsed": ["KHR_mesh_quantization"],
                "extensionsRequired": ["KHR_mesh_quantization", "KHR_mesh_quantization"]
            }),
            "duplicate entry",
            "duplicate extensionsRequired",
        ),
        (
            json!({
                "asset": { "version": "2.0" },
                "extensionsUsed": (0..65).map(|i| format!("EXT_{i}")).collect::<Vec<_>>()
            }),
            "extensionsUsed count 65 exceeds maximum 64",
            "MAX_EXTENSIONS overflow",
        ),
        (
            json!({
                "asset": { "version": "2.0" },
                "meshes": [{ "primitives": [{ "attributes": {}, "targets": vec![json!({}); 4097] }] }]
            }),
            "morph target count 4097 exceeds maximum 4096",
            "MAX_MORPH_TARGETS overflow",
        ),
    ] {
        assert_err_contains(load_glb_bytes(&build_glb(&doc, &[]), &cfg), needle, label);
    }

    // 21. Quantized TEXCOORD_1, COLOR_0, JOINTS_0, and WEIGHTS_0 rejected BOTH with and without KHR_mesh_quantization.
    for (attr, acc_type, comp, norm) in [
        ("TEXCOORD_1", "VEC2", 5122u32, true),
        ("COLOR_0", "VEC3", 5120u32, true),
        ("JOINTS_0", "VEC4", 5121u32, true),
        ("WEIGHTS_0", "VEC4", 5120u32, true),
    ] {
        for (ext_used, ext_req, suffix) in [
            (
                vec!["KHR_mesh_quantization"],
                vec!["KHR_mesh_quantization"],
                "declared",
            ),
            (vec![], vec![], "undeclared"),
        ] {
            let mut bin = base_bin.clone();
            let (extra_off, extra_len) = append_aligned(&mut bin, &[0u8; 48]);
            let doc = json!({
                "asset": { "version": "2.0" },
                "extensionsUsed": ext_used,
                "extensionsRequired": ext_req,
                "buffers": [{ "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
                    { "buffer": 0, "byteOffset": extra_off, "byteLength": extra_len }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 1, "componentType": comp, "normalized": norm, "count": 3, "type": acc_type }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, attr: 1 } }] }]
            });
            assert_err_contains(
                load_glb_bytes(&build_glb(&doc, &bin), &cfg),
                attr,
                &format!("quantized {attr} ({suffix})"),
            );
        }
    }

    // 22. Morph target edge cases: unknown semantic `FOO`, out-of-bounds `_CUSTOM`, and undeclared quantized target.
    for (target_obj, needle, label) in [
        (
            json!({ "FOO": 0 }),
            "unsupported morph target semantic `FOO`",
            "unknown morph semantic",
        ),
        (
            json!({ "_CUSTOM": 99 }),
            "out of bounds",
            "OOB custom morph attribute",
        ),
        (
            json!({ "POSITION": 1 }),
            "targets[0]",
            "undeclared quantized morph target",
        ),
    ] {
        let mut bin = base_bin.clone();
        let (q_off, q_len) = append_aligned(&mut bin, &[0u8; 24]);
        let doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": q_off, "byteLength": q_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC3" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "targets": [target_obj] }] }]
        });
        assert_err_contains(load_glb_bytes(&build_glb(&doc, &bin), &cfg), needle, label);
    }

    // 23. Shared quantized TANGENT accessor across two primitives where primitive 1 has 6 positions (count mismatch).
    {
        let mut bin = base_bin.clone();
        let pos6 = f32s_to_bytes(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0,
            1.0,
        ]);
        let (pos6_off, pos6_len) = append_aligned(&mut bin, &pos6);
        let (tan_off, tan_len) = append_aligned(&mut bin, &good_i8);
        let doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": pos6_off, "byteLength": pos6_len },
                { "buffer": 0, "byteOffset": tan_off, "byteLength": tan_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC4" }
            ],
            "meshes": [{
                "primitives": [
                    { "attributes": { "POSITION": 0, "TANGENT": 2 } },
                    { "attributes": { "POSITION": 1, "TANGENT": 2 } }
                ]
            }]
        });
        assert_err_contains(
            load_glb_bytes(&build_glb(&doc, &bin), &cfg),
            "mesh[0].primitives[1] quantized TANGENT count 3 != POSITION count 6",
            "shared quantized TANGENT count mismatch on primitive 1",
        );
    }

    // 24. Missing POSITION paired with quantized TANGENT, and out-of-bounds TANGENT accessor index.
    {
        let mut bin = Vec::new();
        let (tan_off, tan_len) = append_aligned(&mut bin, &good_i8);
        let no_pos_doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": tan_off, "byteLength": tan_len }],
            "accessors": [{ "bufferView": 0, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC4" }],
            "meshes": [{ "primitives": [{ "attributes": { "TANGENT": 0 } }] }]
        });
        assert_err_contains(
            load_glb_bytes(&build_glb(&no_pos_doc, &bin), &cfg),
            "missing required POSITION",
            "quantized TANGENT without POSITION",
        );

        let oob_tan_doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "meshes": [{ "primitives": [{ "attributes": { "TANGENT": 99 } }] }]
        });
        assert_err_contains(
            load_glb_bytes(&build_glb(&oob_tan_doc, &[]), &cfg),
            "out of bounds",
            "OOB TANGENT accessor index",
        );
    }
}

#[test]
fn animation_predecode_caps_and_extra_joint_sets_reject_loudly() {
    let cfg = GltfImportConfig::default();
    let assert_err_contains =
        |res: Result<scrim_gltf::GltfAsset, scrim_core::Error>, needle: &str, label: &str| {
            let err = res.expect_err(&format!("{label}: expected E-ASSET error"));
            assert_eq!(err.code, "E-ASSET", "{label}: wrong error code: {err:?}");
            assert!(
                err.message.contains(needle),
                "{label}: expected `{needle}` in `{}`",
                err.message
            );
        };

    // 1. Aliased-sampler DoS guards: 4,096 channels targeting 4,096 nodes all aliasing one
    //    8,192-keyframe times accessor and one 8,192-keyframe VEC3 accessor (~131 KiB bin,
    //    which previously retained ~512 MiB / ~1 GiB transient). Must fail fast in Pass 1
    //    pre-scan (`MAX_TOTAL_ANIM_KEYFRAMES` at 8,192 keys; `MAX_CLIP_TRACKS` at 16 keys).
    {
        let n_keys = 8_192usize;
        let mut bin = Vec::with_capacity(n_keys * 16);
        for k in 0..n_keys {
            let t = (k as f32) * 0.001;
            bin.extend_from_slice(&t.to_le_bytes());
        }
        let val_off = bin.len();
        for _ in 0..n_keys {
            for c in [0.0_f32, 0.0, 0.0] {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nodes: Vec<serde_json::Value> = (0..4_096)
            .map(|i| json!({ "name": format!("n_{i}") }))
            .collect();
        let channels: Vec<serde_json::Value> = (0..4_096)
            .map(|i| {
                json!({
                    "sampler": 0,
                    "target": { "node": i, "path": "translation" }
                })
            })
            .collect();
        let doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": n_keys * 4 },
                { "buffer": 0, "byteOffset": val_off, "byteLength": n_keys * 12 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": n_keys, "type": "SCALAR" },
                { "bufferView": 1, "componentType": 5126, "count": n_keys, "type": "VEC3" }
            ],
            "nodes": nodes,
            "animations": [{
                "name": "dos_4096_tracks",
                "samplers": [{ "input": 0, "output": 1, "interpolation": "LINEAR" }],
                "channels": channels
            }]
        });
        assert_err_contains(
            load_glb_bytes(&build_glb(&doc, &bin), &cfg),
            "MAX_TOTAL_ANIM_KEYFRAMES",
            "4096x8192 aliased animation rejected pre-decode by global keyframe budget",
        );

        // 1a-tracks: 4,096 tracks with small keyframe count (16 keys each) hits MAX_CLIP_TRACKS.
        let mut doc_small_keys = doc.clone();
        doc_small_keys["accessors"][0]["count"] = json!(16);
        doc_small_keys["accessors"][1]["count"] = json!(16);
        assert_err_contains(
            load_glb_bytes(&build_glb(&doc_small_keys, &bin), &cfg),
            "MAX_CLIP_TRACKS",
            "4096x16 aliased animation rejected pre-decode by MAX_CLIP_TRACKS",
        );

        // 1b. Cross-clip valid-structure aliased-sampler bomb (`MAX_TOTAL_ANIM_KEYFRAMES`):
        //     3 animations x 64 valid tracks x 8,192 keyframes = 1,572,864 > 1,048,576.
        //     Putting NaN at keyframe[0] proves Pass 1 rejects animation[2] channel[0] BEFORE
        //     decoding animation[0].
        let mut nan_bin = bin.clone();
        nan_bin[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let clip_64: Vec<serde_json::Value> = (0..64)
            .map(|i| json!({ "sampler": 0, "target": { "node": i, "path": "translation" } }))
            .collect();
        let anim_template = json!({
            "samplers": [{ "input": 0, "output": 1, "interpolation": "LINEAR" }],
            "channels": clip_64
        });
        let doc_total = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": nan_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": n_keys * 4 },
                { "buffer": 0, "byteOffset": val_off, "byteLength": n_keys * 12 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": n_keys, "type": "SCALAR" },
                { "bufferView": 1, "componentType": 5126, "count": n_keys, "type": "VEC3" }
            ],
            "nodes": (0..64).map(|i| json!({ "name": format!("m_{i}") })).collect::<Vec<_>>(),
            "animations": [anim_template.clone(), anim_template.clone(), anim_template]
        });
        assert_err_contains(
            load_glb_bytes(&build_glb(&doc_total, &nan_bin), &cfg),
            "animation[2] channel[0] total animation keyframe count exceeds MAX_TOTAL_ANIM_KEYFRAMES",
            "multi-clip aliased LINEAR bomb rejected in Pass 1 before animation[0] NaN decode",
        );
    }

    // 1c. Dynamic `CUBICSPLINE` resampling across TWO animations on `rotation` (`VEC4`):
    //     only 2 input keyframes per channel (400 input keys total passes Pass 1), each clip
    //     individually fits (`100 x 6,001 = 600,100 <= 1,048,576`), yet across both animations
    //     `total_decoded_keyframes` carries over (`1,200,200 > 1,048,576`) and fails cleanly
    //     in `animation[1]` with `MAX_TOTAL_ANIM_KEYFRAMES`.
    {
        let mut bin = Vec::new();
        let (t_off, t_len) = append_aligned(&mut bin, &f32s_to_bytes(&[0.0, 100.0]));
        // 6 VEC4s (in-tangent, value, out-tangent for 2 keyframes; identity quats for values).
        let q_cubic: [f32; 24] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let (q_off, q_len) = append_aligned(&mut bin, &f32s_to_bytes(&q_cubic));
        let ch_100: Vec<serde_json::Value> = (0..100)
            .map(|i| json!({ "sampler": 0, "target": { "node": i, "path": "rotation" } }))
            .collect();
        let anim_cubic = json!({
            "samplers": [{ "input": 0, "output": 1, "interpolation": "CUBICSPLINE" }],
            "channels": ch_100
        });
        let doc_cubic = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": q_off, "byteLength": q_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC4" }
            ],
            "nodes": (0..100).map(|i| json!({ "name": format!("c_{i}") })).collect::<Vec<_>>(),
            "animations": [anim_cubic.clone(), anim_cubic]
        });
        let err = load_glb_bytes(&build_glb(&doc_cubic, &bin), &cfg)
            .expect_err("cross-clip CUBICSPLINE rotation resampling must exceed global cap");
        assert_eq!(err.code, "E-ASSET");
        assert!(
            err.message.contains("animation[1]")
                && err.message.contains("MAX_TOTAL_ANIM_KEYFRAMES"),
            "unexpected cross-clip CUBICSPLINE error: {}",
            err.message
        );
    }

    // 1d. `STEP` per-track (`MAX_TRACK_KEYS`) & cross-channel (`MAX_TOTAL_ANIM_KEYFRAMES`) caps
    //     on BOTH `translation` (`VEC3`) and `rotation` (`VEC4`), plus exact `1,048,576` boundary
    //     and `remaining_total_keys == 0` / `CUBICSPLINE dt == 0.0` dynamic budget rejection.
    {
        let n = 8_192usize;
        let mut bin_spaced = Vec::with_capacity(n * 32);
        let mut bin_equal = Vec::with_capacity(n * 32);
        for k in 0..n {
            bin_spaced.extend_from_slice(&((k as f32) * 0.01).to_le_bytes());
            bin_equal.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        let vec3_off = bin_spaced.len();
        for _ in 0..n {
            for c in [0.0_f32, 0.0, 0.0] {
                bin_spaced.extend_from_slice(&c.to_le_bytes());
                bin_equal.extend_from_slice(&c.to_le_bytes());
            }
        }
        let vec4_off = bin_spaced.len();
        for _ in 0..n {
            for c in [0.0_f32, 0.0, 0.0, 1.0] {
                bin_spaced.extend_from_slice(&c.to_le_bytes());
                bin_equal.extend_from_slice(&c.to_le_bytes());
            }
        }
        for (path, out_acc, label) in [
            ("translation", 1, "8192 spaced STEP translation"),
            ("rotation", 2, "8192 spaced STEP rotation"),
        ] {
            let step_doc = json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": bin_spaced.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": n * 4 },
                    { "buffer": 0, "byteOffset": vec3_off, "byteLength": n * 12 },
                    { "buffer": 0, "byteOffset": vec4_off, "byteLength": n * 16 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": n, "type": "SCALAR" },
                    { "bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3" },
                    { "bufferView": 2, "componentType": 5126, "count": n, "type": "VEC4" }
                ],
                "nodes": [{ "name": "s0" }],
                "animations": [{
                    "samplers": [{ "input": 0, "output": out_acc, "interpolation": "STEP" }],
                    "channels": [{ "sampler": 0, "target": { "node": 0, "path": path } }]
                }]
            });
            assert_err_contains(
                load_glb_bytes(&build_glb(&step_doc, &bin_spaced), &cfg),
                "MAX_TRACK_KEYS",
                label,
            );
            let eq_asset = load_glb_bytes(&build_glb(&step_doc, &bin_equal), &cfg)
                .expect("8192 equal-timestamp STEP keys fit within MAX_TRACK_KEYS");
            if path == "translation" {
                assert_eq!(eq_asset.clips[0].tracks()[0].translations.len(), n);
            } else {
                assert_eq!(eq_asset.clips[0].tracks()[0].rotations.len(), n);
            }
        }

        // Dynamic STEP hold-key expansion hitting MAX_TOTAL_ANIM_KEYFRAMES on both VEC3 and VEC4:
        // 160 channels x 4,096 spaced keys = 655,360 input (passes Pass 1) -> 1,310,560 expanded.
        for (path, out_acc, label) in [
            ("translation", 1, "160x4096 STEP translation global budget"),
            ("rotation", 2, "160x4096 STEP rotation global budget"),
        ] {
            let ch_160: Vec<serde_json::Value> = (0..160)
                .map(|i| json!({ "sampler": 0, "target": { "node": i, "path": path } }))
                .collect();
            let doc_step_global = json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": bin_spaced.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 4_096 * 4 },
                    { "buffer": 0, "byteOffset": vec3_off, "byteLength": 4_096 * 12 },
                    { "buffer": 0, "byteOffset": vec4_off, "byteLength": 4_096 * 16 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 4_096, "type": "SCALAR" },
                    { "bufferView": 1, "componentType": 5126, "count": 4_096, "type": "VEC3" },
                    { "bufferView": 2, "componentType": 5126, "count": 4_096, "type": "VEC4" }
                ],
                "nodes": (0..160).map(|i| json!({ "name": format!("st_{i}") })).collect::<Vec<_>>(),
                "animations": [{
                    "samplers": [{ "input": 0, "output": out_acc, "interpolation": "STEP" }],
                    "channels": ch_160
                }]
            });
            assert_err_contains(
                load_glb_bytes(&build_glb(&doc_step_global, &bin_spaced), &cfg),
                "MAX_TOTAL_ANIM_KEYFRAMES",
                label,
            );
        }

        // Exact `MAX_TOTAL_ANIM_KEYFRAMES` (`1,048,576`) boundary & dynamic tail guards:
        // - 128 spaced STEP channels (4,096 -> 8,191 keys each = 1,048,448) + 1 LINEAR channel
        //   of 128 keys = exactly 1,048,576 succeeds.
        // - Appending a tail channel with `NaN` in its buffer when `in_count > remaining_total_keys`
        //   (both `remaining == 0` with 1-key CUBICSPLINE and `remaining == 1` with 2-key LINEAR)
        //   fails with `MAX_TOTAL_ANIM_KEYFRAMES`, non-vacuously proving Pass 2 rejected BEFORE
        //   decoding that tail channel's buffer.
        // - With `linear_keys = 125` (`remaining_total_keys = 3`), a 3-key spaced STEP tail
        //   (`in_count = 3 <= 3`) hits the `t_hold` dynamic guard on both `translation` and
        //   `rotation`, and a 3-key CUBICSPLINE `[0.0, 0.03, 0.03]` tail (`in_count = 3 <= 3`,
        //   2 resampled steps on `[0.0, 0.03]` reaching `len == 3`, then `dt == 0.0`) hits the
        //   `dt == 0.0` dynamic budget guard on both `translation` and `rotation`.
        let (t_nan_off, t_nan_len) =
            append_aligned(&mut bin_spaced, &f32s_to_bytes(&[f32::NAN, f32::NAN]));
        let (v_nan_off, v_nan_len) =
            append_aligned(&mut bin_spaced, &f32s_to_bytes(&[f32::NAN; 9]));
        let (t_cubic3_off, t_cubic3_len) =
            append_aligned(&mut bin_spaced, &f32s_to_bytes(&[0.0, 0.03, 0.03]));
        let (v_cubic9_off, v_cubic9_len) =
            append_aligned(&mut bin_spaced, &f32s_to_bytes(&[0.0; 27]));
        let q_cubic9: [f32; 36] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0,
        ];
        let (q_cubic9_off, q_cubic9_len) =
            append_aligned(&mut bin_spaced, &f32s_to_bytes(&q_cubic9));
        let build_exact_boundary = |linear_keys: usize, tail_channel: Option<serde_json::Value>| {
            let mut chs: Vec<serde_json::Value> = (0..128)
                .map(|i| json!({ "sampler": 0, "target": { "node": i, "path": "translation" } }))
                .collect();
            chs.push(json!({ "sampler": 1, "target": { "node": 128, "path": "translation" } }));
            if let Some(tail) = tail_channel {
                chs.push(tail);
            }
            json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": bin_spaced.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 4_096 * 4 },
                    { "buffer": 0, "byteOffset": vec3_off, "byteLength": 4_096 * 12 },
                    { "buffer": 0, "byteOffset": vec4_off, "byteLength": 4_096 * 16 },
                    { "buffer": 0, "byteOffset": t_nan_off, "byteLength": t_nan_len },
                    { "buffer": 0, "byteOffset": v_nan_off, "byteLength": v_nan_len },
                    { "buffer": 0, "byteOffset": t_cubic3_off, "byteLength": t_cubic3_len },
                    { "buffer": 0, "byteOffset": v_cubic9_off, "byteLength": v_cubic9_len },
                    { "buffer": 0, "byteOffset": q_cubic9_off, "byteLength": q_cubic9_len }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 4_096, "type": "SCALAR" },
                    { "bufferView": 1, "componentType": 5126, "count": 4_096, "type": "VEC3" },
                    { "bufferView": 0, "componentType": 5126, "count": linear_keys, "type": "SCALAR" },
                    { "bufferView": 1, "componentType": 5126, "count": linear_keys, "type": "VEC3" },
                    // 4,5: 1-key NaN CUBICSPLINE (tests remaining == 0 pre-read guard)
                    { "bufferView": 3, "componentType": 5126, "count": 1, "type": "SCALAR" },
                    { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3" },
                    // 6,7: 2-key NaN LINEAR (tests 0 < remaining < in_count pre-read guard)
                    { "bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR" },
                    { "bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3" },
                    // 8,9,10: 3-key spaced STEP (tests t_hold guard when remaining == 3)
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "SCALAR" },
                    { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
                    // 11,12,13: 3-key CUBICSPLINE [0.0, 0.03, 0.03] (tests dt == 0.0 guard when remaining == 3)
                    { "bufferView": 5, "componentType": 5126, "count": 3, "type": "SCALAR" },
                    { "bufferView": 6, "componentType": 5126, "count": 9, "type": "VEC3" },
                    { "bufferView": 7, "componentType": 5126, "count": 9, "type": "VEC4" }
                ],
                "nodes": (0..130).map(|i| json!({ "name": format!("ex_{i}") })).collect::<Vec<_>>(),
                "animations": [{
                    "samplers": [
                        { "input": 0, "output": 1, "interpolation": "STEP" },
                        { "input": 2, "output": 3, "interpolation": "LINEAR" },
                        { "input": 4, "output": 5, "interpolation": "CUBICSPLINE" },
                        { "input": 6, "output": 7, "interpolation": "LINEAR" },
                        { "input": 8, "output": 9, "interpolation": "STEP" },
                        { "input": 8, "output": 10, "interpolation": "STEP" },
                        { "input": 11, "output": 12, "interpolation": "CUBICSPLINE" },
                        { "input": 11, "output": 13, "interpolation": "CUBICSPLINE" }
                    ],
                    "channels": chs
                }]
            })
        };

        let exact_ok = load_glb_bytes(
            &build_glb(&build_exact_boundary(128, None), &bin_spaced),
            &cfg,
        )
        .expect("exact MAX_TOTAL_ANIM_KEYFRAMES (1,048,576) decoded keyframes must succeed");
        let exact_total: usize = exact_ok.clips[0]
            .tracks()
            .iter()
            .map(|t| t.translations.len())
            .sum();
        assert_eq!(exact_total, scrim_gltf::MAX_TOTAL_ANIM_KEYFRAMES);

        for (linear_keys, sampler_idx, path, label) in [
            (
                128,
                2,
                "translation",
                "remaining == 0 rejects NaN CUBICSPLINE tail before buffer read",
            ),
            (
                127,
                3,
                "translation",
                "0 < remaining < in_count rejects NaN LINEAR tail before buffer read",
            ),
            (
                125,
                4,
                "translation",
                "STEP Vec3 t_hold dynamic guard when remaining == 3",
            ),
            (
                125,
                5,
                "rotation",
                "STEP Quat t_hold dynamic guard when remaining == 3",
            ),
            (
                125,
                6,
                "translation",
                "CUBICSPLINE Vec3 dt == 0.0 dynamic guard when remaining == 3",
            ),
            (
                125,
                7,
                "rotation",
                "CUBICSPLINE Quat dt == 0.0 dynamic guard when remaining == 3",
            ),
        ] {
            assert_err_contains(
                load_glb_bytes(
                    &build_glb(
                        &build_exact_boundary(
                            linear_keys,
                            Some(
                                json!({ "sampler": sampler_idx, "target": { "node": 129, "path": path } }),
                            ),
                        ),
                        &bin_spaced,
                    ),
                    &cfg,
                ),
                "MAX_TOTAL_ANIM_KEYFRAMES",
                label,
            );
        }
    }

    // 2. Non-vacuous proof that hoisted cross-animation pre-scan runs BEFORE animation[0]
    //    channel 0 accessor decode: animation[0] ch 0 points at an invalid NaN buffer (which
    //    would error during decode), yet single-clip and multi-clip structural errors plus O(1)
    //    sampler accessor layout/count mismatches all fail first.
    {
        let mut bad_bin = Vec::new();
        bad_bin.extend_from_slice(&f32::NAN.to_le_bytes()); // scalar time[0] = NaN
        bad_bin.extend_from_slice(&0.0_f32.to_le_bytes()); // scalar time[1]
        let bad_vec_off = bad_bin.len();
        for _ in 0..8 {
            bad_bin.extend_from_slice(&f32::NAN.to_le_bytes());
        }
        let make_predecode_doc = |node_count: usize,
                                  extra_accessors: Vec<serde_json::Value>,
                                  animations: serde_json::Value| {
            let nodes: Vec<serde_json::Value> = (0..node_count)
                .map(|i| json!({ "name": format!("b_{i}") }))
                .collect();
            let mut accessors = vec![
                json!({ "bufferView": 0, "componentType": 5126, "count": 1, "type": "SCALAR" }),
                json!({ "bufferView": 1, "componentType": 5126, "count": 1, "type": "VEC3" }),
                json!({ "bufferView": 1, "componentType": 5126, "count": 1, "type": "VEC4" }),
            ];
            accessors.extend(extra_accessors);
            json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": bad_bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 8 },
                    { "buffer": 0, "byteOffset": bad_vec_off, "byteLength": 32 }
                ],
                "accessors": accessors,
                "nodes": nodes,
                "animations": animations
            })
        };

        // 2a. Multi-animation hoisted pre-scan: animation[0] has NaN on channel 0 while
        //     animation[1] exceeds MAX_CLIP_TRACKS -> animation[1]'s structural error fires first.
        let ch_257: Vec<serde_json::Value> = (0..257)
            .map(|i| json!({ "sampler": 0, "target": { "node": i, "path": "translation" } }))
            .collect();
        let doc_multi_257 = make_predecode_doc(
            257,
            vec![],
            json!([
                {
                    "samplers": [{ "input": 0, "output": 1 }],
                    "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
                },
                {
                    "samplers": [{ "input": 0, "output": 1 }],
                    "channels": ch_257
                }
            ]),
        );
        assert_err_contains(
            load_glb_bytes(&build_glb(&doc_multi_257, &bad_bin), &cfg),
            "animation[1] track count exceeds MAX_CLIP_TRACKS",
            "hoisted pre-scan catches animation[1] MAX_CLIP_TRACKS before animation[0] NaN decode",
        );

        // 2b. Duplicate translation, rotation, and scale channels with NaN on channel 0.
        for (path, out_acc) in [("translation", 1), ("rotation", 2), ("scale", 1)] {
            let doc_dup = make_predecode_doc(
                2,
                vec![],
                json!([{
                    "samplers": [{ "input": 0, "output": out_acc }],
                    "channels": [
                        { "sampler": 0, "target": { "node": 0, "path": path } },
                        { "sampler": 0, "target": { "node": 0, "path": path } }
                    ]
                }]),
            );
            assert_err_contains(
                load_glb_bytes(&build_glb(&doc_dup, &bad_bin), &cfg),
                &format!("duplicate {path} channel"),
                &format!("duplicate {path} pre-decode check precedes NaN decode"),
            );
        }

        // 2c. OOB target.node, OOB sampler, OOB weights node/sampler, unsupported target.path,
        //     and unsupported interpolation on ch 1 with NaN on ch 0.
        for (samplers, ch1, needle, label) in [
            (
                json!([{ "input": 0, "output": 1 }]),
                json!({ "sampler": 0, "target": { "node": 99, "path": "translation" } }),
                "target.node 99 out of bounds",
                "OOB target.node pre-decode",
            ),
            (
                json!([{ "input": 0, "output": 1 }]),
                json!({ "sampler": 9, "target": { "node": 1, "path": "translation" } }),
                "sampler 9 out of bounds",
                "OOB sampler pre-decode",
            ),
            (
                json!([{ "input": 0, "output": 1 }]),
                json!({ "sampler": 0, "target": { "node": 99, "path": "weights" } }),
                "target.node 99 out of bounds",
                "OOB weights target.node pre-decode",
            ),
            (
                json!([{ "input": 0, "output": 1 }]),
                json!({ "sampler": 9, "target": { "node": 1, "path": "weights" } }),
                "sampler 9 out of bounds",
                "OOB weights sampler pre-decode",
            ),
            (
                json!([{ "input": 0, "output": 1 }]),
                json!({ "sampler": 0, "target": { "node": 1, "path": "skew" } }),
                "unsupported target.path `skew`",
                "unsupported target.path pre-decode",
            ),
            (
                json!([
                    { "input": 0, "output": 1, "interpolation": "LINEAR" },
                    { "input": 0, "output": 1, "interpolation": "CATMULLROM" }
                ]),
                json!({ "sampler": 1, "target": { "node": 1, "path": "translation" } }),
                "unsupported glTF interpolation `CATMULLROM`",
                "unsupported interpolation pre-decode",
            ),
        ] {
            let doc = make_predecode_doc(
                2,
                vec![],
                json!([{
                    "samplers": samplers,
                    "channels": [
                        { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                        ch1
                    ]
                }]),
            );
            assert_err_contains(
                load_glb_bytes(&build_glb(&doc, &bad_bin), &cfg),
                needle,
                label,
            );
        }

        // 2d. O(1) sampler.input / sampler.output accessor metadata & count-ratio validation
        //     in Pass 1 pre-scan for BOTH `translation` (`VEC3`) and `rotation` (`VEC4`)
        //     (all verified with NaN on channel 0!).
        let extra_accs = vec![
            // 3: SCALAR count 2 (mismatch vs output count 1)
            json!({ "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" }),
            // 4: normalized FLOAT SCALAR (invalid per glTF 2.0 §3.6.2.2)
            json!({ "bufferView": 0, "componentType": 5126, "normalized": true, "count": 1, "type": "SCALAR" }),
            // 5: VEC2 wrong type for translation output
            json!({ "bufferView": 1, "componentType": 5126, "count": 1, "type": "VEC2" }),
            // 6: missing bufferView
            json!({ "componentType": 5126, "count": 1, "type": "VEC3" }),
            // 7: normalized FLOAT VEC4 (invalid for rotation output)
            json!({ "bufferView": 1, "componentType": 5126, "normalized": true, "count": 1, "type": "VEC4" }),
        ];
        for (path1, sampler1, needle, label) in [
            (
                "translation",
                json!({ "input": 99, "output": 1 }),
                "accessor index 99 out of bounds",
                "OOB sampler.input pre-decode",
            ),
            (
                "translation",
                json!({ "input": 0, "output": 99 }),
                "accessor index 99 out of bounds",
                "OOB sampler.output pre-decode",
            ),
            (
                "translation",
                json!({ "input": 4, "output": 1 }),
                "non-normalized componentType FLOAT",
                "normalized FLOAT SCALAR input pre-decode",
            ),
            (
                "translation",
                json!({ "input": 0, "output": 5 }),
                "expected `VEC3`",
                "wrong sampler.output type pre-decode",
            ),
            (
                "translation",
                json!({ "input": 0, "output": 6 }),
                "missing required bufferView",
                "missing bufferView output pre-decode",
            ),
            (
                "translation",
                json!({ "input": 3, "output": 1, "interpolation": "LINEAR" }),
                "LINEAR output count 1 != input count 2",
                "LINEAR count mismatch pre-decode",
            ),
            (
                "translation",
                json!({ "input": 0, "output": 1, "interpolation": "CUBICSPLINE" }),
                "CUBICSPLINE output count 1 != 3 * input count 1",
                "CUBICSPLINE count mismatch pre-decode",
            ),
            (
                "rotation",
                json!({ "input": 0, "output": 7 }),
                "VEC4 accessor[7] unsupported",
                "normalized FLOAT VEC4 rotation output pre-decode",
            ),
            (
                "rotation",
                json!({ "input": 0, "output": 1 }),
                "expected `VEC4`",
                "wrong VEC3 type for rotation output pre-decode",
            ),
            (
                "rotation",
                json!({ "input": 0, "output": 2, "interpolation": "CUBICSPLINE" }),
                "CUBICSPLINE output count 1 != 3 * input count 1",
                "CUBICSPLINE VEC4 rotation count mismatch pre-decode",
            ),
        ] {
            let doc = make_predecode_doc(
                2,
                extra_accs.clone(),
                json!([{
                    "samplers": [
                        { "input": 0, "output": 1 },
                        sampler1
                    ],
                    "channels": [
                        { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                        { "sampler": 1, "target": { "node": 1, "path": path1 } }
                    ]
                }]),
            );
            assert_err_contains(
                load_glb_bytes(&build_glb(&doc, &bad_bin), &cfg),
                needle,
                label,
            );
        }
    }

    // 3. Exact boundary: 256 valid animated nodes x all 3 paths (768 channels: T+R+S) +
    //    extra ignored `weights` channel on node 256 + omitted-target.node channel (even with
    //    OOB sampler & invalid path per glTF 2.0 §3.7.4.1) succeeds cleanly with 256 tracks
    //    and 2 expected warnings.
    {
        let mut bin = Vec::new();
        let (t_off, t_len) = append_aligned(&mut bin, &f32s_to_bytes(&[0.0, 0.5]));
        let (v_off, v_len) =
            append_aligned(&mut bin, &f32s_to_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
        let (q_off, q_len) = append_aligned(
            &mut bin,
            &f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        );
        let nodes: Vec<serde_json::Value> = (0..257)
            .map(|i| json!({ "name": format!("ok_{i}") }))
            .collect();
        let mut channels = Vec::with_capacity(256 * 3 + 2);
        for i in 0..256 {
            channels.push(json!({ "sampler": 0, "target": { "node": i, "path": "translation" } }));
            channels.push(json!({ "sampler": 1, "target": { "node": i, "path": "rotation" } }));
            channels.push(json!({ "sampler": 0, "target": { "node": i, "path": "scale" } }));
        }
        channels.push(json!({ "sampler": 0, "target": { "node": 256, "path": "weights" } }));
        channels.push(json!({ "sampler": 999, "target": { "path": "skew" } }));
        let doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": v_off, "byteLength": v_len },
                { "buffer": 0, "byteOffset": q_off, "byteLength": q_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC4" }
            ],
            "nodes": nodes,
            "animations": [{
                "name": "exact_256_trs_plus_ignored",
                "samplers": [
                    { "input": 0, "output": 1, "interpolation": "LINEAR" },
                    { "input": 0, "output": 2, "interpolation": "LINEAR" }
                ],
                "channels": channels
            }]
        });
        let asset = load_glb_bytes(&build_glb(&doc, &bin), &cfg)
            .expect("256 T+R+S tracks + weights + omitted target.node must succeed");
        assert_eq!(asset.clips.len(), 1);
        assert_eq!(asset.clips[0].tracks().len(), 256);
        assert!(
            asset.clips[0]
                .tracks()
                .iter()
                .all(|t| t.translations.len() == 2
                    && t.rotations.len() == 2
                    && t.scales.len() == 2)
        );
        assert_eq!(asset.warnings.len(), 2);
        assert!(asset.warnings[0].contains("targets morph `weights`"));
        assert!(asset.warnings[1].contains("omitted target.node"));
    }

    // 4. Extra skinning influence sets (`JOINTS_2`, `WEIGHTS_2`, `JOINTS_3`, `WEIGHTS_10`) on a
    //    skinned mesh alongside valid `JOINTS_0`/`WEIGHTS_0` + `JOINTS_1`/`WEIGHTS_1` must fail
    //    loudly with `E-ASSET` rather than silently dropping influences 9+.
    {
        let mut bin = Vec::new();
        let (pos_off, pos_len) = append_aligned(
            &mut bin,
            &f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        );
        let (j_off, j_len) = append_aligned(&mut bin, &[0u8; 12]);
        let (w_off, w_len) = append_aligned(
            &mut bin,
            &f32s_to_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        );
        let (w_zero_off, w_zero_len) = append_aligned(&mut bin, &[0u8; 48]);
        let ibm_bytes = f32s_to_bytes(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let (ibm_off, ibm_len) = append_aligned(&mut bin, &ibm_bytes);

        let build_skinned_doc = |extra_attrs: &[(&str, usize)]| {
            let mut attrs = serde_json::Map::new();
            attrs.insert("POSITION".into(), json!(0));
            attrs.insert("JOINTS_0".into(), json!(1));
            attrs.insert("WEIGHTS_0".into(), json!(2));
            attrs.insert("JOINTS_1".into(), json!(1));
            attrs.insert("WEIGHTS_1".into(), json!(3));
            for &(k, v) in extra_attrs {
                attrs.insert(k.into(), json!(v));
            }
            json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
                    { "buffer": 0, "byteOffset": j_off, "byteLength": j_len },
                    { "buffer": 0, "byteOffset": w_off, "byteLength": w_len },
                    { "buffer": 0, "byteOffset": w_zero_off, "byteLength": w_zero_len },
                    { "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                    { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" },
                    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
                    { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
                    { "bufferView": 4, "componentType": 5126, "count": 1, "type": "MAT4" }
                ],
                "nodes": [
                    { "name": "joint0" },
                    { "name": "mesh_node", "mesh": 0, "skin": 0 }
                ],
                "skins": [{ "joints": [0], "inverseBindMatrices": 4 }],
                "meshes": [{ "primitives": [{ "attributes": attrs }] }]
            })
        };

        // Control: 2 influence sets (0 and 1) succeed cleanly with populated skin_influences.
        let control_doc = build_skinned_doc(&[]);
        let control = load_glb_bytes(&build_glb(&control_doc, &bin), &cfg)
            .expect("JOINTS_0/WEIGHTS_0 + JOINTS_1/WEIGHTS_1 control must succeed");
        assert_eq!(control.primitives.len(), 1);
        assert!(control.primitives[0].skin_influences.is_some());

        // Extra sets 2+ must fail loudly with E-ASSET and actionable 8-influence hint.
        for (extra, needle) in [
            (
                &[("JOINTS_2", 1usize), ("WEIGHTS_2", 3usize)][..],
                "JOINTS_2",
            ),
            (&[("WEIGHTS_2", 3usize)][..], "WEIGHTS_2"),
            (&[("JOINTS_3", 1usize)][..], "JOINTS_3"),
            (&[("WEIGHTS_10", 3usize)][..], "WEIGHTS_10"),
        ] {
            let doc = build_skinned_doc(extra);
            let err = load_glb_bytes(&build_glb(&doc, &bin), &cfg)
                .expect_err("extra skinning influence sets must fail loudly");
            assert_eq!(err.code, "E-ASSET");
            assert!(
                err.message.contains(needle)
                    && err.message.contains("JOINTS_0")
                    && err.message.contains("8 influences"),
                "unexpected error for {needle}: {}",
                err.message
            );
        }
    }
}
