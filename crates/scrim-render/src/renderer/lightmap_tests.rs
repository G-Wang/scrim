use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, LightmapUvData, Material,
    OccludedHighlightConfig, PlanarReflectionConfig, PostFxConfig, Primitive, SkinInfluenceData,
    SkinPaletteData, TextureData, TonemapMode,
};
use crate::mesh::{MeshData, SkinInfluence, Vertex};
use crate::surface_shader::SurfaceShaderData;
use scrim_math::glam::{Mat4, Quat, Vec3};

fn make_linear_tex(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> [u8; 4]) -> TextureData {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&f(x, y));
        }
    }
    TextureData::from_rgba_linear(width, height, pixels).expect("valid linear texture")
}

fn make_srgb_tex(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> [u8; 4]) -> TextureData {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&f(x, y));
        }
    }
    TextureData::from_rgba_srgb(width, height, pixels).expect("valid srgb texture")
}

fn test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        ..RenderConfig::default()
    })
    .expect("renderer")
}

fn dark_frame() -> Frame {
    Frame {
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            fog_color: [0.0, 0.0, 0.0],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, 1.0, 0.0),
            color: [0.0, 0.0, 0.0],
            intensity: 0.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 2.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 50.0,
        },
        ..Frame::default()
    }
}

fn facing_quad_mesh(uv_scale: f32) -> MeshData {
    MeshData {
        vertices: vec![
            Vertex {
                position: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, uv_scale],
            },
            Vertex {
                position: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [uv_scale, uv_scale],
            },
            Vertex {
                position: [1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [uv_scale, 0.0],
            },
            Vertex {
                position: [-1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    }
}

fn quad_uv1(u0: f32, u1: f32) -> LightmapUvData {
    LightmapUvData::new(vec![[u0, 1.0], [u1, 1.0], [u1, 0.0], [u0, 0.0]])
        .expect("valid quad lightmap uv1")
}

fn pixel(img: &RenderedImage, x: u32, y: u32) -> [u8; 4] {
    img.pixel(x, y).expect("pixel in bounds")
}

#[test]
fn lightmap_ir_hash_is_gated_and_serde_roundtrips() {
    let base = Frame {
        instances: vec![Instance::new(
            1,
            "wall",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material::matte(0.8, 0.8, 0.8, 0.6),
        )],
        ..Frame::default()
    };
    let json_default = serde_json::to_string(&base).expect("serialize default");
    assert!(
        !json_default.contains("lightmap_texture")
            && !json_default.contains("lightmap_uv_scale")
            && !json_default.contains("lightmap_uv_offset")
            && !json_default.contains("lightmap_intensity")
            && !json_default.contains("lightmap_uvs"),
        "default lightmap fields should be omitted from JSON: {json_default}"
    );
    let h_default = base.ir_hash().expect("default hash");

    let mut with_lm = base.clone();
    with_lm
        .textures
        .insert(7, make_linear_tex(2, 2, |_, _| [255, 128, 64, 255]));
    with_lm.instances[0].material = with_lm.instances[0]
        .material
        .with_lightmap_texture(7, [0.5, 0.5], [0.25, 0.0])
        .with_lightmap_intensity(1.5);

    let h_lm = with_lm.ir_hash().expect("lightmap hash");
    assert_ne!(h_default, h_lm, "enabling lightmap must change ir_hash");

    let rt_json = serde_json::to_string(&with_lm).expect("serialize lightmap frame");
    let decoded: Frame = serde_json::from_str(&rt_json).expect("deserialize lightmap frame");
    assert_eq!(decoded, with_lm);
    assert_eq!(decoded.ir_hash().expect("decoded hash"), h_lm);

    let inspect = with_lm.to_inspect_json(64, 64).expect("inspect json");
    assert_eq!(inspect["lightmap_uv_count"], 0);
    assert_eq!(inspect["instances"][0]["lightmap_texture"], 7);
    assert_eq!(inspect["instances"][0]["lightmap_intensity"], 1.5);
}

#[test]
fn lightmap_validation_rejects_invalid_configs() {
    // Empty, non-finite, and out-of-bounds LightmapUvData rejected.
    assert!(LightmapUvData::new(vec![]).is_err());
    assert!(LightmapUvData::new(vec![[f32::NAN, 0.0]]).is_err());
    assert!(LightmapUvData::new(vec![[f32::INFINITY, 0.0]]).is_err());
    assert!(LightmapUvData::new(vec![[crate::ir::MAX_UV_MAGNITUDE + 1.0, 0.0]]).is_err());

    // Canonical -0.0 normalization.
    let neg_zero = LightmapUvData::new(vec![[-0.0, 0.5]]).expect("canonicalize -0.0");
    let pos_zero = LightmapUvData::new(vec![[0.0, 0.5]]).expect("pos zero");
    assert_eq!(neg_zero.content_hash(), pos_zero.content_hash());

    // Reject sRGB texture bound to lightmap_texture.
    let mut srgb_lm = Frame::default();
    srgb_lm
        .textures
        .insert(1, make_srgb_tex(2, 2, |_, _| [255, 255, 255, 255]));
    srgb_lm.instances.push(Instance::new(
        1,
        "bad-space",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.8, 0.8, 0.8, 0.7).with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0]),
    ));
    let err = srgb_lm.validate().unwrap_err();
    assert!(
        err.message.contains("Linear"),
        "expected Linear color space error, got: {}",
        err.message
    );

    // Reject missing lightmap texture key.
    let mut missing_tex = Frame::default();
    missing_tex.instances.push(Instance::new(
        1,
        "missing",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.8, 0.8, 0.8, 0.7).with_lightmap_texture(99, [1.0, 1.0], [0.0, 0.0]),
    ));
    assert!(missing_tex.validate().is_err());

    // Reject negative and NaN lightmap_intensity and bad UV transform.
    let mut neg_int = Frame::default();
    neg_int
        .textures
        .insert(1, make_linear_tex(2, 2, |_, _| [255, 255, 255, 255]));
    neg_int.instances.push(Instance::new(
        1,
        "neg",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.8, 0.8, 0.8, 0.7)
            .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(-0.1),
    ));
    assert!(neg_int.validate().is_err());

    let mut bad_uv = neg_int.clone();
    bad_uv.instances[0].material = bad_uv.instances[0]
        .material
        .with_lightmap_intensity(1.0)
        .with_lightmap_uv_transform([f32::NAN, 1.0], [0.0, 0.0]);
    assert!(bad_uv.validate().is_err());

    // Reject orphan lightmap_uvs and mismatched vertex count.
    let mut orphan = Frame::default();
    orphan
        .lightmap_uvs
        .insert("ghost".into(), quad_uv1(0.0, 1.0));
    assert!(orphan.validate().is_err());

    let mut mismatch = Frame::default();
    mismatch
        .custom_meshes
        .insert("quad".into(), facing_quad_mesh(1.0));
    mismatch.lightmap_uvs.insert(
        "quad".into(),
        LightmapUvData::new(vec![[0.0, 0.0], [1.0, 1.0]]).expect("2 uvs"),
    );
    assert!(mismatch.validate().is_err());

    // Out-of-bounds UV0 rejected when lightmap falls back to UV0, allowed when UV1 is provided.
    let mut oob_uv0 = Frame::default();
    oob_uv0.custom_meshes.insert(
        "big_uv0".into(),
        facing_quad_mesh(crate::ir::MAX_UV_MAGNITUDE + 1.0),
    );
    oob_uv0
        .textures
        .insert(1, make_linear_tex(2, 2, |_, _| [255, 255, 255, 255]));
    oob_uv0.instances.push(Instance::new(
        1,
        "quad",
        Primitive::Custom("big_uv0".into()),
        Vec3::ZERO,
        Material::matte(0.8, 0.8, 0.8, 0.7).with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0]),
    ));
    assert!(oob_uv0.validate().is_err());
    oob_uv0
        .lightmap_uvs
        .insert("big_uv0".into(), quad_uv1(0.0, 1.0));
    assert!(oob_uv0.validate().is_ok());
}

#[test]
fn tiled_base_texture_under_single_room_lightmap_decouples_uvs() {
    let mut renderer = test_renderer(96, 96);
    let mut frame = dark_frame();

    // 4x4 striped base-color texture (sRGB): left half bright neutral-green, right half darker green.
    frame.textures.insert(
        1,
        make_srgb_tex(4, 4, |x, _| {
            if x < 2 {
                [220, 255, 220, 255]
            } else {
                [90, 140, 90, 255]
            }
        }),
    );
    // Single room-wide lightmap (Linear): ONLY the top-left quadrant is bright warm red;
    // the remaining three quadrants are completely dark.
    frame.textures.insert(
        2,
        make_linear_tex(8, 8, |x, y| {
            if x < 4 && y < 4 {
                [255, 80, 40, 255]
            } else {
                [0, 0, 0, 255]
            }
        }),
    );

    let mat = Material::matte(1.0, 1.0, 1.0, 0.9)
        .with_base_color_texture(1, [4.0, 4.0], [0.0, 0.0])
        .with_lightmap_texture(2, [1.0, 1.0], [0.0, 0.0])
        .with_lightmap_intensity(1.5);
    frame
        .custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));
    frame.instances.push(Instance::new(
        1,
        "wall",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        mat,
    ));

    let img = renderer.render(&frame).expect("render tiled + lightmap");
    let tel = renderer.frame_rendering_telemetry(&frame);
    assert_eq!(tel.lightmaps, 1);

    // Top-left quadrant of the quad (around x=20..44, y=30) must be lit with red
    // AND show repeating stripe variation from the 4x tiled base texture.
    let mut tl_min_r = 255u8;
    let mut tl_max_r = 0u8;
    for x in 20..44 {
        let p = pixel(&img, x, 30);
        tl_min_r = tl_min_r.min(p[0]);
        tl_max_r = tl_max_r.max(p[0]);
    }
    assert!(
        tl_max_r > 120,
        "top-left quadrant must be brightly lit by lightmap (max_r={tl_max_r})"
    );
    assert!(
        tl_max_r.saturating_sub(tl_min_r) > 25,
        "4x tiled base texture must vary inside the lit quadrant (min_r={tl_min_r}, max_r={tl_max_r})"
    );

    // Top-right, bottom-left, bottom-right quadrants must stay completely dark — proving
    // the lightmap did NOT inherit base uv_scale=[4.0, 4.0].
    for (x, y) in [(68, 30), (30, 68), (68, 68)] {
        let p = pixel(&img, x, y);
        assert!(
            p[0] <= 2 && p[1] <= 2 && p[2] <= 2,
            "unlit quadrant at ({x},{y}) leaked lightmap repetition: {p:?}"
        );
    }
}

#[test]
fn custom_mesh_uv1_shared_atlas_batches_into_single_draw() {
    let mut renderer = test_renderer(128, 64);
    let mut frame = dark_frame();
    frame.camera.eye = Vec3::new(0.0, 0.0, 3.6);

    // Two-half lightmap atlas (Linear): left half red, right half blue.
    frame.textures.insert(
        10,
        make_linear_tex(8, 4, |x, _| {
            if x < 4 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            }
        }),
    );

    // Custom mesh with tiled UV0 (0..4) and normalized UV1 (0..1).
    frame
        .custom_meshes
        .insert("panel".into(), facing_quad_mesh(4.0));
    frame
        .lightmap_uvs
        .insert("panel".into(), quad_uv1(0.0, 1.0));

    let left_mat = Material::matte(0.9, 0.9, 0.9, 0.9)
        .with_lightmap_texture(10, [0.5, 1.0], [0.0, 0.0])
        .with_lightmap_intensity(1.5);
    let right_mat = Material::matte(0.9, 0.9, 0.9, 0.9)
        .with_lightmap_texture(10, [0.5, 1.0], [0.5, 0.0])
        .with_lightmap_intensity(1.5);

    frame.instances.push(Instance::new(
        1,
        "left",
        Primitive::Custom("panel".into()),
        Vec3::new(-1.1, 0.0, 0.0),
        left_mat,
    ));
    frame.instances.push(Instance::new(
        2,
        "right",
        Primitive::Custom("panel".into()),
        Vec3::new(1.1, 0.0, 0.0),
        right_mat,
    ));

    let img = renderer.render(&frame).expect("render shared atlas");
    let stats = renderer.last_render_stats().expect("stats");
    assert_eq!(
        stats.main_draws, 1,
        "shared lightmap atlas with distinct UV sub-rects must coalesce into 1 instanced draw"
    );
    assert_eq!(renderer.frame_rendering_telemetry(&frame).lightmaps, 1);

    let left_px = pixel(&img, 32, 32);
    let right_px = pixel(&img, 96, 32);
    assert!(
        left_px[0] > 120 && left_px[2] < 10,
        "left panel should sample red atlas half: {left_px:?}"
    );
    assert!(
        right_px[2] > 120 && right_px[0] < 10,
        "right panel should sample blue atlas half: {right_px:?}"
    );
}

#[test]
fn lightmap_sampler_clamps_to_edge_without_wrapping() {
    let mut renderer = test_renderer(64, 64);
    let mut frame = dark_frame();

    // Left texels bright red, right texels pure black.
    frame.textures.insert(
        1,
        make_linear_tex(8, 4, |x, _| {
            if x < 2 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 0, 255]
            }
        }),
    );
    frame
        .custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));
    frame.lightmap_uvs.insert("wall".into(), quad_uv1(0.0, 1.0));
    // Shift U into [0.5, 1.5] so u > 1.0 must clamp to black right edge instead of wrapping to red left edge.
    let mat = Material::matte(0.9, 0.9, 0.9, 0.9)
        .with_lightmap_texture(1, [1.0, 1.0], [0.5, 0.0])
        .with_lightmap_intensity(2.0);
    frame.instances.push(Instance::new(
        1,
        "wall",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        mat,
    ));

    let img = renderer.render(&frame).expect("render clamp test");
    let center = pixel(&img, 32, 32);
    let right_edge = pixel(&img, 48, 32);
    assert!(
        center[0] <= 2 && right_edge[0] <= 2,
        "lightmap overflow must clamp to black edge, not wrap to red: center={center:?} right={right_edge:?}"
    );
}

#[test]
fn lightmap_respects_pure_metal_immunity_and_zero_intensity_parity() {
    let mut renderer = test_renderer(64, 64);
    let mut frame = dark_frame();
    frame
        .textures
        .insert(1, make_linear_tex(4, 4, |_, _| [255, 255, 255, 255]));
    frame
        .custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));

    // Pure metal must receive zero diffuse lightmap contribution.
    let mut metal_mat = Material::metal(0.9, 0.9, 0.9, 0.3)
        .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
        .with_lightmap_intensity(2.0);
    metal_mat.metallic = 1.0;
    frame.instances.push(Instance::new(
        1,
        "metal",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        metal_mat,
    ));
    let metal_img = renderer.render(&frame).expect("render metal");
    let mp = pixel(&metal_img, 32, 32);
    assert_eq!(
        mp,
        [0, 0, 0, 255],
        "pure metal must not receive diffuse lightmap radiance"
    );

    // Zero intensity must be bit-exact identical to unlightmapped material.
    let mut unlit = dark_frame();
    unlit.environment.ambient_intensity = 0.25;
    unlit.environment.sky_top = [0.4, 0.5, 0.7];
    unlit.environment.sky_horizon = [0.4, 0.5, 0.7];
    unlit.environment.ground_color = [0.2, 0.2, 0.2];
    unlit
        .custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));
    unlit.instances.push(Instance::new(
        1,
        "matte",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        Material::matte(0.7, 0.6, 0.5, 0.7),
    ));
    let baseline = renderer.render(&unlit).expect("render baseline");

    let mut zero_lm = unlit.clone();
    zero_lm
        .textures
        .insert(1, make_linear_tex(4, 4, |_, _| [255, 64, 32, 255]));
    zero_lm.instances[0].material = zero_lm.instances[0]
        .material
        .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
        .with_lightmap_intensity(0.0);
    assert_eq!(renderer.frame_rendering_telemetry(&zero_lm).lightmaps, 0);
    let zero_img = renderer.render(&zero_lm).expect("render zero intensity");
    assert_eq!(
        baseline.rgba(),
        zero_img.rgba(),
        "lightmap_intensity=0.0 must be bit-exact identical to no lightmap"
    );
}

#[test]
fn lightmap_interoperates_with_surface_shader_planar_reflection_skinning_and_highlight() {
    let mut renderer = test_renderer(96, 96);

    // 1. SurfaceShader overrides red material albedo to green; white lightmap must multiply post-hook albedo.
    let mut sf = dark_frame();
    sf.textures
        .insert(1, make_linear_tex(4, 4, |_, _| [255, 255, 255, 255]));
    sf.surface_shaders.insert(
        5,
        SurfaceShaderData::new(
            r#"
            fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
                var o = surface_output_from_input(in);
                o.albedo = vec3<f32>(0.1, 0.9, 0.15);
                return o;
            }
            "#,
        )
        .expect("valid surface shader"),
    );
    sf.custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));
    sf.lightmap_uvs.insert("wall".into(), quad_uv1(0.0, 1.0));
    sf.instances.push(Instance::new(
        1,
        "hooked",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        Material::matte(0.95, 0.05, 0.05, 0.9)
            .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(1.5)
            .with_surface_shader(5, [[0.0; 4]; 4]),
    ));
    let sf_img = renderer.render(&sf).expect("render surface shader + lm");
    let sp = pixel(&sf_img, 48, 48);
    assert!(
        sp[1] > 120 && sp[1] > sp[0].saturating_add(60),
        "lightmap must multiply post-SurfaceShader green albedo: {sp:?}"
    );

    // 2. Planar reflection reflects lightmapped wall into glossy floor (HDR + AgX).
    let mut rf = dark_frame();
    rf.post_fx = PostFxConfig {
        hdr_pipeline: true,
        tonemap: TonemapMode::AgX,
        ..PostFxConfig::default()
    };
    rf.planar_reflection = Some(PlanarReflectionConfig {
        plane_y: 0.0,
        resolution_scale: 0.5,
        clip_bias: 0.002,
        distortion_scale: 0.0,
        filter_mips: 0,
    });
    rf.camera = Camera {
        eye: Vec3::new(0.0, 1.0, 3.2),
        target: Vec3::new(0.0, 0.2, 0.0),
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 50.0,
    };
    rf.textures
        .insert(2, make_linear_tex(4, 4, |_, _| [255, 60, 20, 255]));
    rf.custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));
    rf.lightmap_uvs.insert("wall".into(), quad_uv1(0.0, 1.0));
    rf.instances.push(Instance::new(
        1,
        "lit-wall",
        Primitive::Custom("wall".into()),
        Vec3::new(0.0, 1.05, -0.5),
        Material::matte(0.95, 0.95, 0.95, 0.9)
            .with_lightmap_texture(2, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(2.0),
    ));
    rf.instances.push(Instance::new(
        2,
        "floor",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material::matte(0.05, 0.05, 0.05, 0.06).with_reflection_strength(0.95),
    ));
    let rf_img = renderer.render(&rf).expect("render planar refl + lm");
    let refl_px = pixel(&rf_img, 48, 76);
    assert!(
        refl_px[0] > 60 && refl_px[0] > refl_px[2].saturating_add(30),
        "planar reflection floor must reflect warm lightmapped wall: {refl_px:?}"
    );

    // 3. Skinned custom mesh + occluded highlight with lightmap UV1 stream.
    let mut sk = dark_frame();
    sk.textures
        .insert(3, make_linear_tex(4, 4, |_, _| [40, 255, 60, 255]));
    sk.custom_meshes.insert("rig".into(), facing_quad_mesh(1.0));
    sk.lightmap_uvs.insert("rig".into(), quad_uv1(0.0, 1.0));
    sk.skin_influences.insert(
        "rig".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).expect("skin inf"),
    );
    sk.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).expect("pal"),
    );
    sk.occluded_highlight = Some(OccludedHighlightConfig {
        ids: vec![1],
        color: [1.0, 0.5, 0.0],
        opacity: 0.7,
        depth_threshold: 0.02,
    });
    sk.instances.push(
        Instance::new(
            1,
            "skinned",
            Primitive::Custom("rig".into()),
            Vec3::ZERO,
            Material::matte(0.9, 0.9, 0.9, 0.9)
                .with_lightmap_texture(3, [1.0, 1.0], [0.0, 0.0])
                .with_lightmap_intensity(1.5),
        )
        .with_skin_palette(1)
        .with_rotation(Quat::IDENTITY),
    );
    let sk_img = renderer
        .render(&sk)
        .expect("render skinned + highlight + lm");
    let sk_px = pixel(&sk_img, 48, 48);
    assert!(
        sk_px[1] > 120 && sk_px[1] > sk_px[0].saturating_add(50),
        "skinned mesh with lightmap UV1 must render green-lit: {sk_px:?}"
    );
}

#[test]
fn custom_mesh_cache_handles_lightmap_uv1_upgrade_mutation_and_removal() {
    let mut renderer = test_renderer(64, 64);
    let mut base = dark_frame();
    // Atlas: left half red, right half blue.
    base.textures.insert(
        1,
        make_linear_tex(8, 4, |x, _| {
            if x < 4 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            }
        }),
    );
    base.custom_meshes
        .insert("wall".into(), facing_quad_mesh(1.0));

    // Frame 1: no lightmap_uvs, unlightmapped -> 1 miss, 0 hits.
    let mut f1 = base.clone();
    f1.instances.push(Instance::new(
        1,
        "wall",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.9),
    ));
    let _ = renderer.render(&f1).expect("f1");
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_misses,
        1
    );
    assert_eq!(
        renderer.last_render_stats().unwrap().custom_mesh_cache_hits,
        0
    );

    // Frame 2: attach UV1 pointing to red left half -> in-place lm_vb upgrade (1 miss).
    let mut f2 = base.clone();
    f2.lightmap_uvs.insert("wall".into(), quad_uv1(0.0, 0.4));
    f2.instances.push(Instance::new(
        1,
        "wall",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.9)
            .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(1.5),
    ));
    let img2 = renderer.render(&f2).expect("f2");
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_misses,
        1
    );
    let p2 = pixel(&img2, 32, 32);
    assert!(p2[0] > 120 && p2[2] < 10, "f2 expected red UV1: {p2:?}");

    // Frame 3: identical frame -> warm cache hit (0 misses, 1 hit).
    let img3 = renderer.render(&f2).expect("f3");
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_misses,
        0
    );
    assert_eq!(
        renderer.last_render_stats().unwrap().custom_mesh_cache_hits,
        1
    );
    assert_eq!(img2.rgba(), img3.rgba());

    // Frame 4: mutate UV1 to point to blue right half -> in-place lm_vb update (1 miss).
    let mut f4 = f2.clone();
    f4.lightmap_uvs.insert("wall".into(), quad_uv1(0.6, 1.0));
    let img4 = renderer.render(&f4).expect("f4");
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_misses,
        1
    );
    let p4 = pixel(&img4, 32, 32);
    assert!(p4[2] > 120 && p4[0] < 10, "f4 expected blue UV1: {p4:?}");

    // Frame 5: remove lightmap_uvs so sampling falls back to UV0 scaled to red left half ->
    // warm hit (0 misses, 1 hit) with ZERO stale blue UV1 bleed!
    let mut f5 = base.clone();
    f5.instances.push(Instance::new(
        1,
        "wall",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.9)
            .with_lightmap_texture(1, [0.4, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(1.5),
    ));
    let img5 = renderer.render(&f5).expect("f5");
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_misses,
        0
    );
    assert_eq!(
        renderer.last_render_stats().unwrap().custom_mesh_cache_hits,
        1
    );
    let p5 = pixel(&img5, 32, 32);
    assert!(
        p5[0] > 120 && p5[2] < 10,
        "f5 must fall back to UV0 red without stale blue UV1 bleed: {p5:?}"
    );
}

#[test]
fn custom_mesh_cache_handles_simultaneous_skin_lm_upgrade_pressure_strip_and_zero_intensity_uv1() {
    let mut renderer = test_renderer(64, 64);
    let quad = facing_quad_mesh(1.0);
    let base_bytes = quad.raw_byte_size();
    let lm = quad_uv1(0.0, 0.4);
    let lm_bytes = lm.byte_size() as u64;

    // 1. Zero-intensity lightmap WITH Frame::lightmap_uvs present must skip lm_vb upload and match unlit.
    let mut f0 = dark_frame();
    f0.textures
        .insert(1, make_linear_tex(8, 4, |_, _| [255, 0, 0, 255]));
    f0.custom_meshes.insert("wall".into(), quad.clone());
    f0.lightmap_uvs.insert("wall".into(), lm.clone());
    f0.instances.push(Instance::new(
        1,
        "wall",
        Primitive::Custom("wall".into()),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.9)
            .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(0.0),
    ));
    let img0 = renderer.render(&f0).expect("f0 zero intensity with uv1");
    assert_eq!(pixel(&img0, 32, 32), [0, 0, 0, 255]);
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_bytes,
        base_bytes,
        "zero-intensity lightmap must not upload lm_vb"
    );

    // 2. Simultaneous in-place skin_vb + lm_vb upgrade on cached base geometry.
    let mut f_both = f0.clone();
    f_both.skin_influences.insert(
        "wall".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).expect("skin inf"),
    );
    f_both.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).expect("pal"),
    );
    f_both.instances[0] = f_both.instances[0]
        .clone()
        .with_skin_palette(1)
        .with_rotation(Quat::IDENTITY);
    f_both.instances[0].material = f_both.instances[0].material.with_lightmap_intensity(1.5);
    let img_both = renderer
        .render(&f_both)
        .expect("simultaneous skin+lm upgrade");
    let p_both = pixel(&img_both, 32, 32);
    assert!(
        p_both[0] > 120 && p_both[2] < 40,
        "simultaneous skin+lm upgrade must light quad red: {p_both:?}"
    );
    let skin_bytes = f_both.skin_influences["wall"].byte_size() as u64;
    assert_eq!(
        renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_bytes,
        base_bytes + skin_bytes + lm_bytes
    );

    // 3. Step-5 byte-pressure stripping of unused lm_vb when a second mesh enters the tight budget.
    let mut tight = test_renderer(64, 64);
    tight.custom_mesh_cache.set_limits(base_bytes * 2, 4);
    let mut fa = dark_frame();
    fa.textures
        .insert(1, make_linear_tex(4, 4, |_, _| [255, 0, 0, 255]));
    fa.custom_meshes.insert("a".into(), quad.clone());
    fa.lightmap_uvs.insert("a".into(), lm);
    fa.instances.push(Instance::new(
        1,
        "a",
        Primitive::Custom("a".into()),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.9)
            .with_lightmap_texture(1, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(1.5),
    ));
    let _ = tight.render(&fa).expect("cache mesh a with lm_vb");
    assert_eq!(tight.custom_mesh_cache.bytes(), base_bytes + lm_bytes);

    let mut fab = dark_frame();
    fab.custom_meshes.insert("a".into(), quad.clone());
    fab.custom_meshes.insert("b".into(), quad);
    fab.instances.push(Instance::new(
        1,
        "a",
        Primitive::Custom("a".into()),
        Vec3::new(-1.0, 0.0, 0.0),
        Material::matte(0.9, 0.9, 0.9, 0.9),
    ));
    fab.instances.push(Instance::new(
        2,
        "b",
        Primitive::Custom("b".into()),
        Vec3::new(1.0, 0.0, 0.0),
        Material::matte(0.9, 0.9, 0.9, 0.9),
    ));
    let _ = tight.render(&fab).expect("strip unused lm_vb on mesh a");
    assert_eq!(
        tight.custom_mesh_cache.bytes(),
        base_bytes * 2,
        "unused lm_vb on mesh a must be stripped deterministically under byte pressure"
    );
    assert!(tight.custom_mesh_cache.get("a").unwrap().lm_vb.is_none());
}
