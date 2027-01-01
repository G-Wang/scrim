//! Headless GPU tests for `Renderer::pick_visible_instance*` (Issue #257).

use super::*;
use crate::ir::{
    Camera, Frame, Instance, LightmapUvData, Material, PlanarReflectionConfig, PreparedFrame,
    Primitive, SkinInfluenceData, SkinPaletteData, SurfaceFieldConfig, TextureData,
    TransmissionConfig,
};
use crate::mesh::{MeshData, SkinInfluence, Vertex, build_cube};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::{Mat4, Quat, Vec2, Vec3};

fn make_pick_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .expect("initialize headless renderer for pick tests")
}

fn front_camera() -> Camera {
    Camera {
        eye: Vec3::new(0.0, 0.0, 5.0),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 100.0,
    }
}

/// Issue #257 canonical repro: a nearer box with a procedural `SurfaceShader` cutout doorway
/// in front of a rear box. When closed (`params[0].x = 0.0`), center pixel hits front box;
/// when open (`params[0].x = 1.0`), center pixel falls through the cutout to rear box;
/// background pixel returns `None`.
#[test]
fn pick_surface_shader_cutout_repro_front_rear_and_background() {
    let mut renderer = make_pick_renderer(64, 64);

    let doorway_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let open = in.params[0].x;
    if open > 0.5 && abs(in.local_pos.x) < 0.45 && abs(in.local_pos.y) < 0.45 {
        out.alpha = 0.0;
    } else {
        out.alpha = 1.0;
    }
    return out;
}
"#;
    let shader = SurfaceShaderData::new(doorway_wgsl).expect("valid doorway surface shader");

    let build_frame = |open: f32| {
        let mut frame = Frame {
            camera: front_camera(),
            ..Frame::default()
        };
        frame.surface_shaders.insert(1, shader.clone());
        let front_mat = Material::matte(0.8, 0.2, 0.2, 0.7)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(1, [[open, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        let rear_mat = Material::matte(0.2, 0.3, 0.9, 0.7);
        frame.instances.push(Instance {
            id: 10,
            label: "front_door_wall".to_string(),
            mesh: Primitive::Cube {
                half_extents: Vec3::new(0.8, 0.8, 0.1),
            },
            position: Vec3::new(0.0, 0.0, 1.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material: front_mat,
            cast_shadow: true,
            skin_palette: None,
            diffuse_irradiance: None,
        });
        frame.instances.push(Instance {
            id: 20,
            label: "rear_vault".to_string(),
            mesh: Primitive::Cube {
                half_extents: Vec3::new(0.8, 0.8, 0.1),
            },
            position: Vec3::new(0.0, 0.0, -1.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material: rear_mat,
            cast_shadow: true,
            skin_palette: None,
            diffuse_irradiance: None,
        });
        frame
    };

    let closed_frame = build_frame(0.0);
    let closed_hit = renderer
        .pick_visible_instance(&closed_frame, 32, 32)
        .expect("pick closed doorway")
        .expect("expected hit on closed front box");
    assert_eq!(closed_hit.instance_index, 0);
    assert_eq!(closed_hit.id, 10);
    assert_eq!(closed_hit.label, "front_door_wall");
    assert!(closed_hit.depth > 0.0 && closed_hit.depth < 1.0);

    // Background corner must report None.
    assert_eq!(
        renderer
            .pick_visible_instance(&closed_frame, 0, 0)
            .expect("pick background"),
        None
    );

    let open_frame = build_frame(1.0);
    let open_hit = renderer
        .pick_visible_instance(&open_frame, 32, 32)
        .expect("pick open doorway center")
        .expect("expected hit on rear box through cutout");
    assert_eq!(open_hit.instance_index, 1);
    assert_eq!(open_hit.id, 20);
    assert_eq!(open_hit.label, "rear_vault");
    assert!(
        closed_hit.depth < open_hit.depth,
        "front box depth ({}) must be strictly nearer than rear box depth ({})",
        closed_hit.depth,
        open_hit.depth
    );

    // Off-center inside the front wall border (outside |local_pos.x| < 0.45) still hits front box.
    let frame_border = renderer
        .pick_visible_instance(&open_frame, 20, 32)
        .expect("pick doorway frame border")
        .expect("expected hit on front wall border");
    assert_eq!(frame_border.instance_index, 0);
    assert_eq!(frame_border.id, 10);

    // PreparedFrame path matches byte-for-byte.
    let prepared = PreparedFrame::prepare(&open_frame).expect("prepare open frame");
    let prep_hit = renderer
        .pick_visible_instance_prepared(&prepared, 32, 32)
        .expect("pick prepared");
    assert_eq!(prep_hit, Some(open_hit));
}

/// Depth ordering must win regardless of draw order, and exact coplanar ties must match
/// main-pass `CompareFunction::Less` (first-drawn wins). Shared `Instance::id` values must
/// still be disambiguated via `instance_index` and `label`.
#[test]
fn pick_draw_order_coplanar_ties_and_shared_ids() {
    let mut renderer = make_pick_renderer(64, 64);

    // Draw order swapped: far at index 0, near at index 1 -> near still wins.
    let mut swapped = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    swapped.instances.push(Instance {
        id: 77,
        label: "far_part".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.2, 0.8, 0.2, 0.7),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    swapped.instances.push(Instance {
        id: 77,
        label: "near_part".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.8, 0.2, 0.2, 0.7),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let hit_near = renderer
        .pick_visible_instance(&swapped, 32, 32)
        .expect("pick swapped")
        .expect("expected near hit");
    assert_eq!(hit_near.instance_index, 1);
    assert_eq!(hit_near.id, 77);
    assert_eq!(hit_near.label, "near_part");

    // Exact coplanar overlap (identical transform & mesh, shared ID): first-drawn wins (`Less`).
    let mut coplanar = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    for (label, color) in [("first_coplanar", 0.9), ("second_coplanar", 0.1)] {
        coplanar.instances.push(Instance {
            id: 99,
            label: label.to_string(),
            mesh: Primitive::Cube {
                half_extents: Vec3::new(0.8, 0.8, 0.1),
            },
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material: Material::matte(color, 0.3, 0.3, 0.6),
            cast_shadow: true,
            skin_palette: None,
            diffuse_irradiance: None,
        });
    }
    let hit_tie = renderer
        .pick_visible_instance(&coplanar, 32, 32)
        .expect("pick coplanar")
        .expect("expected coplanar hit");
    assert_eq!(hit_tie.instance_index, 0);
    assert_eq!(hit_tie.id, 99);
    assert_eq!(hit_tie.label, "first_coplanar");
}

/// Alternate camera (`pick_visible_instance_at*`), odd dimensions, edge pixels, and
/// planar reflection mirror isolation (mirror returns its own instance, never reflected object).
#[test]
fn pick_alternate_camera_odd_dims_edges_and_planar_mirror_isolation() {
    let mut renderer = make_pick_renderer(64, 64);

    let mut frame = Frame {
        camera: front_camera(),
        planar_reflection: Some(PlanarReflectionConfig {
            plane_y: 0.0,
            resolution_scale: 0.5,
            clip_bias: 0.01,
            distortion_scale: 0.0,
            filter_mips: 0,
        }),
        ..Frame::default()
    };
    // Mirror floor at y = 0 with full reflection_strength.
    let mut mirror_mat = Material::matte(0.2, 0.2, 0.25, 0.05);
    mirror_mat.reflection_strength = 1.0;
    frame.instances.push(Instance {
        id: 100,
        label: "mirror_floor".to_string(),
        mesh: Primitive::Plane {
            half_extents: Vec2::new(5.0, 5.0),
            subdivisions: 1,
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: mirror_mat,
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    // Overhead cube placed directly along the reflected ray of pixel (31, 23) from mirror_cam
    // `(0, 1.5, 4.5) -> (0, 0, 0) -> reflected (0, 1.5, -4.5)` so a reflection leak would hit 200.
    frame.instances.push(Instance {
        id: 200,
        label: "overhead_beacon".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.5),
        },
        position: Vec3::new(0.0, 1.5, -4.5),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.9, 0.8, 0.1, 0.4),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    // Camera looking slightly downward at the mirror floor under the overhead beacon,
    // rendered at an odd viewport dimension (63x47).
    let mirror_cam = Camera {
        eye: Vec3::new(0.0, 1.5, 4.5),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 100.0,
    };
    let hit = renderer
        .pick_visible_instance_at(&frame, &mirror_cam, 63, 47, 31, 23)
        .expect("pick mirror at odd dims")
        .expect("expected mirror floor hit");
    assert_eq!(hit.instance_index, 0);
    assert_eq!(hit.id, 100);
    assert_eq!(hit.label, "mirror_floor");

    // Top-left (0, 0) and bottom-right (62, 46) edge pixels on odd 63x47 viewport must succeed cleanly.
    let prepared = PreparedFrame::prepare(&frame).expect("prepare mirror frame");
    let top_left = renderer
        .pick_visible_instance_at_prepared(&prepared, &mirror_cam, 63, 47, 0, 0)
        .expect("pick (0, 0)");
    assert_eq!(top_left, None, "sky at top-left must return None");
    let bottom_right = renderer
        .pick_visible_instance_at_prepared(&prepared, &mirror_cam, 63, 47, 62, 46)
        .expect("pick (62, 46)")
        .expect("floor covers bottom-right");
    assert_eq!(bottom_right.id, 100);
}

/// Tests `alpha_cutoff: None` opaque guard, blended (`alpha < 1.0`) and transmissive
/// (`transmission.is_active()`) exclusion, texture-alpha cutout, `surface_field` (`in.field`)
/// cutout, `elapsed_s` cutout, `fwidth`-driven cutout, billboard cutout, and skinned mesh cutout.
#[test]
fn pick_alpha_guard_translucent_exclusion_field_time_fwidth_billboard_and_skin() {
    let mut renderer = make_pick_renderer(64, 64);

    // 1. Opaque SurfaceShader returning alpha = 0.0 WITHOUT alpha_cutoff must NOT discard!
    let zero_alpha_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.alpha = 0.0;
    return out;
}
"#;
    let mut frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    frame
        .surface_shaders
        .insert(1, SurfaceShaderData::new(zero_alpha_wgsl).unwrap());
    frame.instances.push(Instance {
        id: 1,
        label: "opaque_no_cutoff".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.7, 0.7, 0.7, 0.6).with_surface_shader(1, [[0.0; 4]; 4]),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    frame.instances.push(Instance {
        id: 2,
        label: "rear_backdrop".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.2, 0.2, 0.8, 0.6),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let hit = renderer
        .pick_visible_instance(&frame, 32, 32)
        .expect("pick opaque no-cutoff")
        .expect("expected front opaque hit");
    assert_eq!(hit.id, 1, "alpha_cutoff: None must not discard");

    // 2. Blended (alpha < 1.0) AND transmissive (transmission.factor > 0) overlays in front
    //    must be excluded, revealing the opaque instance behind them.
    let mut trans_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    let mut blended_mat = Material::matte(1.0, 0.0, 0.0, 0.5);
    blended_mat.albedo[3] = 0.5;
    trans_frame.instances.push(Instance {
        id: 30,
        label: "blended_pane".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.05),
        },
        position: Vec3::new(0.0, 0.0, 2.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: blended_mat,
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let mut glass_mat = Material::matte(0.9, 0.95, 1.0, 0.05);
    glass_mat.transmission = TransmissionConfig {
        factor: 0.9,
        ior: 1.5,
        thickness: 0.1,
        attenuation_color: [1.0, 1.0, 1.0],
        attenuation_distance: None,
    };
    trans_frame.instances.push(Instance {
        id: 31,
        label: "transmissive_glass".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.05),
        },
        position: Vec3::new(0.0, 0.0, 1.5),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: glass_mat,
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    trans_frame.instances.push(Instance {
        id: 32,
        label: "opaque_target".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.3, 0.8, 0.3, 0.7),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let hit = renderer
        .pick_visible_instance(&trans_frame, 32, 32)
        .expect("pick behind blended & transmissive")
        .expect("expected opaque_target");
    assert_eq!(hit.instance_index, 2);
    assert_eq!(hit.id, 32);

    // 3. `surface_field` (`in.field`) + `elapsed_s` + `fwidth` cutout parity.
    let field_time_fwidth_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let fw = length(fwidth(in.world_pos));
    // Cut out when field.r > 0.5 AND elapsed_s > 1.0 AND fwidth is nonzero (2x2 quad active).
    if in.field.r > 0.5 && in.elapsed_s > 1.0 && fw > 1e-5 {
        out.alpha = 0.0;
    } else {
        out.alpha = 1.0;
    }
    return out;
}
"#;
    let mut ftf = Frame {
        camera: front_camera(),
        elapsed_s: 0.5,
        ..Frame::default()
    };
    ftf.textures.insert(
        5,
        TextureData::from_rgba_linear(1, 1, [255, 0, 0, 255]).unwrap(),
    );
    ftf.surface_field = Some(SurfaceFieldConfig {
        texture: 5,
        origin: Vec3::new(-2.0, -2.0, 0.0),
        u_axis: Vec3::new(4.0, 0.0, 0.0),
        v_axis: Vec3::new(0.0, 4.0, 0.0),
    });
    ftf.surface_shaders
        .insert(2, SurfaceShaderData::new(field_time_fwidth_wgsl).unwrap());
    ftf.instances.push(Instance {
        id: 40,
        label: "field_cutout_panel".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.8, 0.4, 0.2, 0.7)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(2, [[0.0; 4]; 4]),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    ftf.instances.push(Instance {
        id: 41,
        label: "rear_behind_field".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.2, 0.6, 0.9, 0.7),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    // At elapsed_s = 0.5, panel stays solid -> hits 40.
    let h_early = renderer
        .pick_visible_instance(&ftf, 32, 32)
        .unwrap()
        .expect("expected front panel at t=0.5");
    assert_eq!(h_early.id, 40);
    // At elapsed_s = 2.0, field.r == 1.0 and fwidth > 1e-5 -> panel discards, hits 41!
    ftf.elapsed_s = 2.0;
    let h_late = renderer
        .pick_visible_instance(&ftf, 32, 32)
        .unwrap()
        .expect("expected rear panel at t=2.0");
    assert_eq!(h_late.id, 41);
    // Updating surface_field texture in-place under same key 5 to 0.0 closes the cutout -> hits 40!
    ftf.textures.insert(
        5,
        TextureData::from_rgba_linear(1, 1, [0, 0, 0, 255]).unwrap(),
    );
    let h_closed = renderer
        .pick_visible_instance(&ftf, 32, 32)
        .unwrap()
        .expect("expected front panel when field.r = 0");
    assert_eq!(h_closed.id, 40);

    // 4. Upright billboard with texture alpha cutout (no SurfaceShader -> exercises fs_pick_base).
    let mut bb_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    bb_frame.textures.insert(
        7,
        TextureData::from_rgba_srgb(1, 1, [255, 255, 255, 0]).unwrap(),
    );
    bb_frame.instances.push(Instance {
        id: 50,
        label: "cutout_billboard".to_string(),
        mesh: Primitive::Billboard {
            half_extents: Vec2::new(0.8, 0.8),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(1.0, 1.0, 1.0, 0.5)
            .with_base_color_texture(7, [1.0, 1.0], [0.0, 0.0])
            .with_alpha_cutoff(0.5),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    bb_frame.instances.push(Instance {
        id: 51,
        label: "behind_billboard".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.5, 0.5, 0.9, 0.7),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let bb_hit_discarded = renderer
        .pick_visible_instance(&bb_frame, 32, 32)
        .unwrap()
        .expect("expected rear behind discarded billboard");
    assert_eq!(bb_hit_discarded.id, 51);
    // Make billboard opaque -> hits 50!
    bb_frame.textures.insert(
        7,
        TextureData::from_rgba_srgb(1, 1, [255, 255, 255, 255]).unwrap(),
    );
    let bb_hit_solid = renderer
        .pick_visible_instance(&bb_frame, 32, 32)
        .unwrap()
        .expect("expected solid billboard");
    assert_eq!(bb_hit_solid.id, 50);

    // 5. Skinned custom mesh shifted into view center by bone 0 transform + SurfaceShader cutout.
    let cube = build_cube(Vec3::new(0.6, 0.6, 0.1));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];
    let mut skin_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    skin_frame
        .custom_meshes
        .insert("skinned_box".to_string(), cube);
    skin_frame.skin_influences.insert(
        "skinned_box".to_string(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    // Place mesh at x = -4.0 in bind pose, shift +4.0 via bone 0 to center (x = 0).
    let shift_to_center = Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)).to_cols_array();
    skin_frame
        .skin_palettes
        .insert(9, SkinPaletteData::new(vec![shift_to_center]).unwrap());
    let skin_cutout_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.alpha = select(1.0, 0.0, in.params[0].x > 0.5);
    return out;
}
"#;
    skin_frame
        .surface_shaders
        .insert(3, SurfaceShaderData::new(skin_cutout_wgsl).unwrap());
    skin_frame.instances.push(Instance {
        id: 60,
        label: "skinned_cutout".to_string(),
        mesh: Primitive::Custom("skinned_box".to_string()),
        position: Vec3::new(-4.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.9, 0.5, 0.2, 0.5)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(3, [[0.0; 4]; 4]),
        cast_shadow: true,
        skin_palette: Some(9),
        diffuse_irradiance: None,
    });
    skin_frame.instances.push(Instance {
        id: 61,
        label: "behind_skinned".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.2, 0.9, 0.5, 0.5),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let skin_hit = renderer
        .pick_visible_instance(&skin_frame, 32, 32)
        .unwrap()
        .expect("expected skinned mesh shifted to center");
    assert_eq!(skin_hit.id, 60);
    // Cut out the skinned mesh -> falls through to rear box 61!
    skin_frame.instances[0].material.surface_params[0][0] = 1.0;
    let skin_cut = renderer
        .pick_visible_instance(&skin_frame, 32, 32)
        .unwrap()
        .expect("expected rear box behind cut-out skinned mesh");
    assert_eq!(skin_cut.id, 61);
}

/// Boundary/error validation (`E-RENDER`) and error recovery: rejected calls must not
/// corrupt subsequent valid picks.
#[test]
fn pick_validation_errors_and_recovery() {
    let mut renderer = make_pick_renderer(32, 32);
    let mut valid_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    valid_frame.instances.push(Instance {
        id: 7,
        label: "center_box".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.6),
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.8, 0.8, 0.8, 0.5),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    // Out-of-bounds pixels
    let err = renderer
        .pick_visible_instance(&valid_frame, 32, 0)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    let err = renderer
        .pick_visible_instance(&valid_frame, 0, 32)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");

    // Zero or oversized dimensions
    let cam = front_camera();
    let err = renderer
        .pick_visible_instance_at(&valid_frame, &cam, 0, 32, 0, 0)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    let err = renderer
        .pick_visible_instance_at(&valid_frame, &cam, MAX_DIMENSION + 1, 32, 0, 0)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");

    // Invalid camera (eye == target)
    let bad_cam = Camera {
        eye: Vec3::ZERO,
        target: Vec3::ZERO,
        ..front_camera()
    };
    let err = renderer
        .pick_visible_instance_at(&valid_frame, &bad_cam, 32, 32, 16, 16)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");

    // Missing surface_shaders key rejected by Frame::validate (still before PickState init!)
    let mut missing_key_frame = valid_frame.clone();
    missing_key_frame.instances[0].material = missing_key_frame.instances[0]
        .material
        .with_surface_shader(404, [[0.0; 4]; 4]);
    let err = renderer
        .pick_visible_instance(&missing_key_frame, 16, 16)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        !renderer.pick_initialized(),
        "rejected pre-staging calls must never allocate PickState"
    );

    // Invalid SurfaceShader WGSL (type error caught by Naga compilation error scope)
    let mut bad_shader_frame = valid_frame.clone();
    bad_shader_frame.surface_shaders.insert(
        99,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { \
             var out = surface_output_from_input(in); \
             out.albedo = vec2<f32>(1.0, 0.0); \
             return out; \
             }",
        )
        .expect("passes static preflight, fails Naga type check"),
    );
    bad_shader_frame.instances[0].material = bad_shader_frame.instances[0]
        .material
        .with_surface_shader(99, [[0.0; 4]; 4]);
    let err = renderer
        .pick_visible_instance(&bad_shader_frame, 16, 16)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("line 1"),
        "expected snippet-relative diagnostic, got: {}",
        err.message
    );

    // Subsequent valid pick succeeds cleanly after all rejected calls!
    let hit = renderer
        .pick_visible_instance(&valid_frame, 16, 16)
        .expect("valid pick after errors")
        .expect("expected center_box hit");
    assert_eq!(hit.id, 7);
    assert_eq!(hit.instance_index, 0);
}

/// Hard Rule 3 observer isolation test: calling `pick_visible_instance*` with novel custom meshes,
/// textures, skins, and `SurfaceShader`s must NOT mutate `Renderer::last_render_stats`,
/// `last_shadow_diagnostics`, `last_surface_shader_misses`, `last_frame_timing`, `surface_shader_cache_stats`,
/// `cached_texture_count/bytes`, `cached_custom_mesh_count/bytes`, `cached_primitive_count`,
/// `passes` counters, or subsequent `render()` pixels (bit-for-bit).
#[test]
fn pick_preserves_rule3_observer_isolation_bit_for_bit() {
    let mut renderer = make_pick_renderer(64, 64);
    renderer.set_timing_enabled(true);

    let mut base_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    base_frame.instances.push(Instance {
        id: 1,
        label: "baseline_cube".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.7),
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.7, 0.3, 0.2, 0.6),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    // Baseline render populates stats, shadow diagnostics, timing, and main primitive cache.
    let baseline_img = renderer.render(&base_frame).expect("baseline render");
    assert!(
        !renderer.pick_initialized(),
        "normal render() must never allocate PickState"
    );
    let stats_before = renderer.last_render_stats().cloned();
    let shadow_diag_before = renderer.last_shadow_diagnostics().to_vec();
    let ss_misses_before = renderer.last_surface_shader_misses().cloned();
    let timing_before = renderer.last_frame_timing().cloned();
    let ss_stats_before = renderer.surface_shader_cache_stats();
    let tex_count_before = renderer.cached_texture_count();
    let tex_bytes_before = renderer.cached_texture_bytes();
    let custom_count_before = renderer.cached_custom_mesh_count();
    let custom_bytes_before = renderer.cached_custom_mesh_bytes();
    let prim_count_before = renderer.cached_primitive_count();
    let passes_before = renderer.passes;

    // Build a novel pick frame with a fresh custom mesh, fresh texture, fresh skin, fresh
    // SurfaceShader, and fresh primitive — none of which were ever seen by `render()`.
    let mut novel = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    let custom = MeshData {
        vertices: vec![
            Vertex {
                position: [-0.8, -0.8, 0.5],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            Vertex {
                position: [0.8, -0.8, 0.5],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            Vertex {
                position: [0.0, 0.9, 0.5],
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 1.0],
            },
        ],
        indices: vec![0, 1, 2],
    };
    novel
        .custom_meshes
        .insert("pick_only_tri".to_string(), custom);
    novel.skin_influences.insert(
        "pick_only_tri".to_string(),
        SkinInfluenceData::new(vec![
            SkinInfluence {
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            3
        ])
        .unwrap(),
    );
    novel.skin_palettes.insert(
        55,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    novel
        .textures
        .insert(88, TextureData::from_rgba_srgb(2, 2, [255; 16]).unwrap());
    novel.surface_shaders.insert(
        77,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { \
             return surface_output_from_input(in); \
             }",
        )
        .unwrap(),
    );
    novel.instances.push(Instance {
        id: 500,
        label: "pick_only_skinned".to_string(),
        mesh: Primitive::Custom("pick_only_tri".to_string()),
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.5, 0.9, 0.4, 0.5)
            .with_base_color_texture(88, [1.0, 1.0], [0.0, 0.0])
            .with_alpha_cutoff(0.5)
            .with_surface_shader(77, [[0.0; 4]; 4]),
        cast_shadow: true,
        skin_palette: Some(55),
        diffuse_irradiance: None,
    });
    novel.instances.push(Instance {
        id: 501,
        label: "pick_only_sphere".to_string(),
        mesh: Primitive::Sphere {
            radius: 0.3,
            segments: 12,
            rings: 8,
        },
        position: Vec3::new(0.0, 0.0, -2.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.2, 0.2, 0.9, 0.5),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    let hit = renderer
        .pick_visible_instance(&novel, 32, 32)
        .expect("novel pick")
        .expect("expected pick_only_skinned hit");
    assert_eq!(hit.id, 500);
    assert_eq!(hit.instance_index, 0);

    // Every single Renderer observable stat, cache, and counter MUST be completely untouched.
    assert_eq!(renderer.last_render_stats().cloned(), stats_before);
    assert_eq!(
        renderer.last_shadow_diagnostics(),
        shadow_diag_before.as_slice()
    );
    assert_eq!(
        renderer.last_surface_shader_misses().cloned(),
        ss_misses_before
    );
    assert_eq!(renderer.last_frame_timing().cloned(), timing_before);
    assert_eq!(renderer.surface_shader_cache_stats(), ss_stats_before);
    assert_eq!(renderer.cached_texture_count(), tex_count_before);
    assert_eq!(renderer.cached_texture_bytes(), tex_bytes_before);
    assert_eq!(renderer.cached_custom_mesh_count(), custom_count_before);
    assert_eq!(renderer.cached_custom_mesh_bytes(), custom_bytes_before);
    assert_eq!(renderer.cached_primitive_count(), prim_count_before);
    assert_eq!(renderer.passes.mesh_uploads, passes_before.mesh_uploads);
    assert_eq!(
        renderer.passes.instance_uploads,
        passes_before.instance_uploads
    );
    assert_eq!(renderer.passes.skin_uploads, passes_before.skin_uploads);
    assert_eq!(
        renderer.passes.highlight_passes,
        passes_before.highlight_passes
    );
    assert_eq!(
        renderer.passes.msaa_depth_resolves,
        passes_before.msaa_depth_resolves
    );
    assert_eq!(renderer.passes.shadows, passes_before.shadows);
    assert_eq!(renderer.passes.shadow_draws, passes_before.shadow_draws);
    assert_eq!(renderer.passes.main_draws, passes_before.main_draws);
    assert_eq!(renderer.passes.views, passes_before.views);

    // Subsequent render of baseline_frame MUST match baseline_img bit-for-bit!
    let after_img = renderer.render(&base_frame).expect("post-pick render");
    assert_eq!(
        baseline_img.rgba(),
        after_img.rgba(),
        "pick_visible_instance must never perturb subsequent render() output"
    );
}

/// Covers 1x1 targets, target resizes, MSAA 4x frames, empty/all-translucent/frustum-culled
/// frames, verified zero-recompile warm `SurfaceShader` module reuse, `NaN`/`±Inf` `out.alpha`
/// fallback parity, and catching invalid WGSL on opaque instances even when behind the camera.
#[test]
fn pick_edge_cases_1x1_msaa4_warm_reuse_nan_alpha_and_offscreen_errors() {
    let mut renderer = make_pick_renderer(64, 64);

    // 1. Empty frame and all-translucent frame return Ok(None) without allocating PickState.
    let empty_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    assert_eq!(
        renderer.pick_visible_instance(&empty_frame, 0, 0).unwrap(),
        None
    );
    assert!(
        !renderer.pick_initialized(),
        "empty frame must leave PickState unallocated"
    );

    let mut only_trans = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    let mut m_trans = Material::matte(0.5, 0.5, 0.5, 0.5);
    m_trans.albedo[3] = 0.4;
    only_trans.instances.push(Instance {
        id: 1,
        label: "glass".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(1.0),
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: m_trans,
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    assert_eq!(
        renderer.pick_visible_instance(&only_trans, 32, 32).unwrap(),
        None
    );
    assert!(
        !renderer.pick_initialized(),
        "all-translucent frame must leave PickState unallocated"
    );

    // 2. Warm `SurfaceShader` module reuse + NaN/±Inf `out.alpha` fallback + MSAA 4x frame + 1x1 resize.
    let nan_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let mode = in.params[0].x;
    let use_inf = in.params[0].y;
    // Construct runtime quiet NaN / ±Inf via bitcast<f32> instead of `z / z` so Metal fast-math
    // cannot fold `z / z` to `1.0` when `z == 0.0` (#303) and Naga cannot const-eval the bits.
    if mode > 0.5 {
        out.alpha = 0.0;
    } else {
        let nan_bits = select(0x7fc00000u, 0xffc00001u, mode < 0.0);
        let inf_bits = select(0x7f800000u, 0xff800000u, mode < 0.0);
        out.alpha = bitcast<f32>(select(nan_bits, inf_bits, use_inf > 0.5));
    }
    return out;
}
"#;
    let mut frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    frame.post_fx.msaa_samples = 4;
    frame
        .surface_shaders
        .insert(11, SurfaceShaderData::new(nan_wgsl).unwrap());
    frame.instances.push(Instance {
        id: 80,
        label: "nan_cutout".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.9, 0.3, 0.3, 0.6)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(11, [[0.0; 4]; 4]),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    frame.instances.push(Instance {
        id: 81,
        label: "rear_behind_nan".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.8, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.2, 0.4, 0.9, 0.6),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let warm = renderer.warm_surface_shaders(&frame).expect("warm shader");
    assert_eq!(warm.compiled_modules, 1);
    let ss_stats_after_warm = renderer.surface_shader_cache_stats();

    // Canonical +qNaN (0x7fc00000u) falls back to base_alpha (1.0 >= 0.5) -> front box 80, even at 1x1!
    let cam = front_camera();
    let hit_1x1 = renderer
        .pick_visible_instance_at(&frame, &cam, 1, 1, 0, 0)
        .expect("1x1 pick")
        .expect("expected front box at 1x1");
    assert_eq!(hit_1x1.id, 80);

    // Discriminating mirror case: with base_alpha = 0.0 (< 0.5) and +qNaN (0x7fc00000u) or signed
    // non-canonical -qNaN (0xffc00001u), the finiteness guard must fall back to base_alpha (0.0 -> 81).
    // Without the guard, IEEE-754/WGSL `NaN < 0.5 == false` would falsely keep front box 80!
    frame.instances[0].material.albedo[3] = 0.0;
    let hit_nan_zero = renderer
        .pick_visible_instance(&frame, 32, 32)
        .expect("64x64 pick with base_alpha=0 and +qNaN out.alpha")
        .expect("expected rear box when +qNaN falls back to base_alpha=0");
    assert_eq!(hit_nan_zero.id, 81);
    frame.instances[0].material.surface_params[0][0] = -1.0;
    let hit_neg_nan_zero = renderer
        .pick_visible_instance(&frame, 32, 32)
        .expect("64x64 pick with base_alpha=0 and -qNaN out.alpha")
        .expect("expected rear box when -qNaN falls back to base_alpha=0");
    assert_eq!(hit_neg_nan_zero.id, 81);

    // +Inf (0x7f800000u) with base_alpha = 0.0 must fall back to base_alpha (discard -> 81, not clamp 1.0),
    // and -Inf (0xff800000u) with base_alpha = 1.0 must fall back to base_alpha (keep -> 80, not clamp 0.0).
    frame.instances[0].material.surface_params[0][0] = 0.0;
    frame.instances[0].material.surface_params[0][1] = 1.0;
    let hit_pos_inf_zero = renderer
        .pick_visible_instance(&frame, 32, 32)
        .expect("64x64 pick with base_alpha=0 and +Inf out.alpha")
        .expect("expected rear box when +Inf falls back to base_alpha=0");
    assert_eq!(hit_pos_inf_zero.id, 81);
    frame.instances[0].material.albedo[3] = 1.0;
    frame.instances[0].material.surface_params[0][0] = -1.0;
    let hit_neg_inf_one = renderer
        .pick_visible_instance(&frame, 32, 32)
        .expect("64x64 pick with base_alpha=1 and -Inf out.alpha")
        .expect("expected front box when -Inf falls back to base_alpha=1");
    assert_eq!(hit_neg_inf_one.id, 80);

    // Reset use_inf and flip mode = 1.0 (`out.alpha = 0.0`) -> discards to rear box 81.
    frame.instances[0].material.surface_params[0][1] = 0.0;
    frame.instances[0].material.surface_params[0][0] = 1.0;
    let hit_64 = renderer
        .pick_visible_instance(&frame, 32, 32)
        .expect("64x64 pick after 1x1")
        .expect("expected rear box after discard");
    assert_eq!(hit_64.id, 81);
    assert_eq!(
        renderer.surface_shader_cache_stats(),
        ss_stats_after_warm,
        "pick must reuse main module read-only without mutating main surface_shaders cache"
    );
    let (pick_mods, pick_pipes, pick_mod_compiles, pick_pipe_compiles, _) =
        renderer.pick_surface_cache_stats();
    assert_eq!(
        (pick_mods, pick_mod_compiles),
        (0, 0),
        "pick must borrow warmed ShaderModule from Renderer::surface_shaders without recompiling WGSL"
    );
    assert_eq!((pick_pipes, pick_pipe_compiles), (1, 1));

    // 3. Frustum-culled opaque instance returns Ok(None), EXCEPT an off-screen invalid WGSL
    //    must still fail deterministically with E-RENDER.
    let back_cam = Camera {
        eye: Vec3::new(0.0, 0.0, 5.0),
        target: Vec3::new(0.0, 0.0, 10.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 100.0,
    };
    assert_eq!(
        renderer
            .pick_visible_instance_at(&frame, &back_cam, 64, 64, 32, 32)
            .expect("frustum-culled valid frame"),
        None
    );

    let mut bad_offscreen = Frame {
        camera: back_cam,
        ..Frame::default()
    };
    bad_offscreen.surface_shaders.insert(
        12,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { \
             var out = surface_output_from_input(in); \
             out.roughness = vec3<f32>(1.0); \
             return out; \
             }",
        )
        .unwrap(),
    );
    bad_offscreen.instances.push(Instance {
        id: 90,
        label: "behind_camera_bad_wgsl".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.5),
        },
        position: Vec3::new(0.0, 0.0, -5.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(12, [[0.0; 4]; 4]),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let err = renderer
        .pick_visible_instance(&bad_offscreen, 32, 32)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
}

fn pixel_rgb(img: &RenderedImage, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * img.width() + x) * 4) as usize;
    let rgba = img.rgba();
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

/// Tests all 4 pixels of a single `2×2` hardware scissor quad (`(32,32)`, `(33,32)`, `(32,33)`,
/// `(33,33)`) where an asymmetric procedural cutout splits the quad across 3 distinct outcomes
/// (front red box, rear blue box, green background sky), asserting exact RGB agreement with
/// `Renderer::render(&frame)`. Catches any `(x0, y0)` readback offset or axis-flip regression.
#[test]
fn pick_odd_pixel_split_quad_and_render_rgb_agreement() {
    let mut renderer = make_pick_renderer(64, 64);

    // At z = 1.1 (d = 3.9, 64x64, fov = 45°):
    //   px = 32 -> x = +0.02524, px = 33 -> x = +0.07572 (split at x = 0.05)
    //   py = 32 -> y = -0.02524, py = 33 -> y = -0.07572
    // Front red box discards when local_pos.x > 0.05 (so x=32 is solid red, x=33 is cut out).
    // Rear blue box at z = -1.0 (front face z = -0.9, d = 5.9):
    //   py = 32 -> y = -0.03819, py = 33 -> y = -0.11457.
    // Place rear blue box covering y in [-0.075, +0.925] so (33, 32) hits blue and (33, 33) hits sky!
    let split_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.alpha = select(1.0, 0.0, in.local_pos.x > 0.05);
    return out;
}
"#;
    let mut frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    frame.environment.sky_top = [0.0, 0.9, 0.0];
    frame.environment.sky_horizon = [0.0, 0.9, 0.0];
    frame.environment.ground_color = [0.0, 0.9, 0.0];
    frame
        .surface_shaders
        .insert(1, SurfaceShaderData::new(split_wgsl).unwrap());
    frame.instances.push(Instance {
        id: 10,
        label: "front_red_split".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(1.0, 0.0, 0.0, 2.0)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(1, [[0.0; 4]; 4]),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    frame.instances.push(Instance {
        id: 20,
        label: "rear_blue_upper".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.5, 0.5, 0.1),
        },
        position: Vec3::new(0.0, 0.425, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(0.0, 0.0, 1.0, 2.0),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    let img = renderer.render(&frame).expect("render split quad");

    // (32, 32): even/even -> front red (id 10)
    let p00 = renderer.pick_visible_instance(&frame, 32, 32).unwrap();
    assert_eq!(p00.as_ref().map(|h| h.id), Some(10));
    let rgb00 = pixel_rgb(&img, 32, 32);
    assert!(
        rgb00[0] > 180 && rgb00[2] < 60,
        "expected red at (32,32), got {rgb00:?}"
    );

    // (33, 32): odd/even -> cut out -> rear blue (id 20)
    let p10 = renderer.pick_visible_instance(&frame, 33, 32).unwrap();
    assert_eq!(p10.as_ref().map(|h| h.id), Some(20));
    let rgb10 = pixel_rgb(&img, 33, 32);
    assert!(
        rgb10[2] > 180 && rgb10[0] < 60,
        "expected blue at (33,32), got {rgb10:?}"
    );

    // (32, 33): even/odd -> front red (id 10)
    let p01 = renderer.pick_visible_instance(&frame, 32, 33).unwrap();
    assert_eq!(p01.as_ref().map(|h| h.id), Some(10));
    let rgb01 = pixel_rgb(&img, 32, 33);
    assert!(
        rgb01[0] > 180 && rgb01[2] < 60,
        "expected red at (32,33), got {rgb01:?}"
    );

    // (33, 33): odd/odd -> cut out and below rear blue -> green sky (None)
    let p11 = renderer.pick_visible_instance(&frame, 33, 33).unwrap();
    assert_eq!(p11, None);
    let rgb11 = pixel_rgb(&img, 33, 33);
    assert!(
        rgb11[1] > 140 && rgb11[0] < 80 && rgb11[2] < 80,
        "expected green sky at (33,33), got {rgb11:?}"
    );
}

/// Tests `2×2` spatially varying `surface_field` projection rows + `Some -> None` reset,
/// tight `fwidth` band parity vs `Renderer::render`, `eval_surface` reading post-`normal_texture`
/// `in.world_normal` and post-`base_color_texture` `in.base_albedo`, and picking a custom mesh
/// with `lightmap_texture` + `lightmap_uvs` (`lightmap_params` zeroed safely).
#[test]
fn pick_spatially_varying_surface_field_reset_tight_fwidth_post_hook_and_lightmap() {
    let mut renderer = make_pick_renderer(64, 64);

    // Part A: 2x2 spatially varying surface_field: ONLY off-diagonal top-right texel
    // `(u > 0.5, v < 0.5)` has r = 1.0, catching both axis sign flips and `u_row`/`v_row` swaps.
    let field_tex = TextureData::from_rgba_linear(
        2,
        2,
        [
            0, 0, 0, 255, // (0,0) top-left -> r = 0.0
            255, 0, 0, 255, // (1,0) top-right -> r = 1.0
            0, 0, 0, 255, // (0,1) bottom-left -> r = 0.0
            0, 0, 0, 255, // (1,1) bottom-right -> r = 0.0
        ],
    )
    .unwrap();
    let field_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.alpha = select(1.0, 0.0, in.field.r > 0.7);
    return out;
}
"#;
    let mut sf_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    sf_frame.textures.insert(5, field_tex);
    // Maps world x in [-1, 1] -> u in [0, 1] and world y in [1, -1] -> v in [0, 1].
    sf_frame.surface_field = Some(SurfaceFieldConfig {
        texture: 5,
        origin: Vec3::new(-1.0, 1.0, 0.0),
        u_axis: Vec3::new(2.0, 0.0, 0.0),
        v_axis: Vec3::new(0.0, -2.0, 0.0),
    });
    sf_frame
        .surface_shaders
        .insert(1, SurfaceShaderData::new(field_wgsl).unwrap());
    sf_frame.instances.push(Instance {
        id: 40,
        label: "field_front".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(1.0, 0.0, 0.0, 2.0)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(1, [[0.0; 4]; 4]),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    sf_frame.instances.push(Instance {
        id: 41,
        label: "field_rear".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(0.0, 0.0, 1.0, 2.0),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    let sf_img = renderer.render(&sf_frame).expect("render surface_field");
    // Top-right (43, 21) -> world (+0.53, +0.53) -> u=0.765, v=0.235 -> field.r=1.0 -> cutout -> rear 41 (blue).
    // Other 3 quadrants (21, 21), (21, 43), (43, 43) -> field.r=0.0 -> solid -> front 40 (red).
    for (px, py, want_id, want_blue) in [
        (21, 21, 40, false),
        (43, 21, 41, true),
        (21, 43, 40, false),
        (43, 43, 40, false),
    ] {
        let hit = renderer
            .pick_visible_instance(&sf_frame, px, py)
            .unwrap()
            .expect("expected quadrant hit");
        assert_eq!(hit.id, want_id, "quadrant ({px},{py}) mismatch");
        let rgb = pixel_rgb(&sf_img, px, py);
        if want_blue {
            assert!(
                rgb[2] > 180 && rgb[0] < 60,
                "render mismatch at ({px},{py}): {rgb:?}"
            );
        } else {
            assert!(
                rgb[0] > 180 && rgb[2] < 60,
                "render mismatch at ({px},{py}): {rgb:?}"
            );
        }
    }

    // Clear surface_field (`Some -> None`): pick.shadow_bg must drop the stale field texture
    // and revert to black_linear -> (43, 21) returns front 40!
    sf_frame.surface_field = None;
    let reset_hit = renderer
        .pick_visible_instance(&sf_frame, 43, 21)
        .unwrap()
        .expect("expected front after surface_field = None");
    assert_eq!(reset_hit.id, 40);

    // Part B: Tight fwidth band parity vs Renderer::render.
    // At d = 3.9, 64x64, fov = 45°: length(fwidth(world_pos)) ≈ 0.0714.
    let fwidth_band_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let fw = length(fwidth(in.world_pos));
    out.alpha = select(1.0, 0.0, fw > 0.05 && fw < 0.10);
    return out;
}
"#;
    let mut fw_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    fw_frame
        .surface_shaders
        .insert(2, SurfaceShaderData::new(fwidth_band_wgsl).unwrap());
    fw_frame.instances.push(Instance {
        id: 42,
        label: "fwidth_front".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(1.0, 0.0, 0.0, 2.0)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(2, [[0.0; 4]; 4]),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    fw_frame.instances.push(Instance {
        id: 43,
        label: "fwidth_rear".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(0.0, 0.0, 1.0, 2.0),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let fw_near_img = renderer.render(&fw_frame).expect("render fwidth near");
    let fw_near_hit = renderer
        .pick_visible_instance(&fw_frame, 33, 33)
        .unwrap()
        .expect("expected rear through tight fwidth band");
    assert_eq!(fw_near_hit.id, 43);
    assert!(pixel_rgb(&fw_near_img, 33, 33)[2] > 180);

    // Move camera far back (z = 25 -> fw ≈ 0.44 > 0.10): cutout closes -> hits front 42!
    fw_frame.camera.eye = Vec3::new(0.0, 0.0, 25.0);
    let fw_far_img = renderer.render(&fw_frame).expect("render fwidth far");
    let fw_far_hit = renderer
        .pick_visible_instance(&fw_frame, 33, 33)
        .unwrap()
        .expect("expected front outside tight fwidth band");
    assert_eq!(fw_far_hit.id, 42);
    assert!(pixel_rgb(&fw_far_img, 33, 33)[0] > 180);

    // Part C: `eval_surface` reading post-`normal_texture` `in.world_normal` and
    // post-`base_color_texture` `in.base_albedo`, on a custom mesh carrying `lightmap_uvs`.
    let quad = build_cube(Vec3::new(1.2, 1.2, 0.1));
    let lm_uvs = vec![[0.5, 0.5]; quad.vertices.len()];
    let hook_inputs_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let tilted = in.world_normal.x > 0.4;
    let red_base = in.base_albedo.r > 0.5 && in.base_albedo.b < 0.2;
    out.alpha = select(1.0, 0.0, tilted && red_base);
    return out;
}
"#;
    let mut post_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    post_frame.custom_meshes.insert("lm_quad".to_string(), quad);
    post_frame
        .lightmap_uvs
        .insert("lm_quad".to_string(), LightmapUvData::new(lm_uvs).unwrap());
    // Tilted tangent-space normal (+X = 255, Y = 128, Z = 160 -> raw_z > 0, strong +X tilt).
    post_frame.textures.insert(
        10,
        TextureData::from_rgba_linear(1, 1, [255, 128, 160, 255]).unwrap(),
    );
    post_frame.textures.insert(
        11,
        TextureData::from_rgba_srgb(1, 1, [255, 10, 10, 255]).unwrap(),
    );
    post_frame.textures.insert(
        12,
        TextureData::from_rgba_linear(1, 1, [255, 255, 255, 255]).unwrap(),
    );
    post_frame
        .surface_shaders
        .insert(3, SurfaceShaderData::new(hook_inputs_wgsl).unwrap());
    post_frame.instances.push(Instance {
        id: 44,
        label: "normal_albedo_lm_front".to_string(),
        mesh: Primitive::Custom("lm_quad".to_string()),
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(1.0, 1.0, 1.0, 0.7)
            .with_base_color_texture(11, [1.0, 1.0], [0.0, 0.0])
            .with_normal_texture(10, 2.0)
            .with_lightmap_texture(12, [1.0, 1.0], [0.0, 0.0])
            .with_lightmap_intensity(1.0)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(3, [[0.0; 4]; 4]),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    post_frame.instances.push(Instance {
        id: 45,
        label: "rear_behind_normal".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.2, 1.2, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(0.0, 0.0, 1.0, 2.0),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    let post_img = renderer.render(&post_frame).expect("render post-hook");
    let post_hit = renderer
        .pick_visible_instance(&post_frame, 33, 33)
        .unwrap()
        .expect("expected rear 45 via perturbed normal + base_color_texture");
    assert_eq!(post_hit.id, 45);
    assert!(pixel_rgb(&post_img, 33, 33)[2] > 180);

    // Disable normal perturbation -> world_normal.x == 0.0 -> stays solid front 44!
    post_frame.instances[0].material.normal_scale = 0.0;
    let unperturbed_hit = renderer
        .pick_visible_instance(&post_frame, 33, 33)
        .unwrap()
        .expect("expected front 44 when normal_scale = 0");
    assert_eq!(unperturbed_hit.id, 44);
}

/// Tests `base_color_texture` with `with_mips(true)` mip-level parity between `fs_pick_base`
/// and `fs_main`, plus multi-instance `SurfaceShader` coalescing (`pick_run_end`) with distinct
/// per-instance `surface_params`.
#[test]
fn pick_mipped_base_color_cutout_and_instanced_surface_params_coalescing() {
    let mut renderer = make_pick_renderer(64, 64);

    // Part A: 32x32 RGBA8 texture where 1/4 texels have alpha=255 (even x, even y) and 3/4 have
    // alpha=0. Higher mips average alpha to ~0.25 < 0.5 (discarded when minified), while mip 0 at
    // texel (0, 0) center `(0.015625, 0.015625)` has bilinear alpha = 1.0 >= 0.5 (kept).
    let mut pixels = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            if x % 2 == 0 && y % 2 == 0 {
                pixels.extend_from_slice(&[255, 0, 0, 255]);
            } else {
                pixels.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let no_mip_tex = TextureData::from_rgba_srgb(32, 32, pixels.clone()).unwrap();
    let mipped_tex = TextureData::from_rgba_srgb(32, 32, pixels)
        .unwrap()
        .with_mips(true);

    // Align `uv_offset` at `uv_scale = [64, 64]` so pixel (33, 33) on the front face (`z = 1.1`,
    // `d = 3.9`, `tan(22.5°) = sqrt(2) - 1`) samples the exact center of opaque texel (0, 0).
    // That makes the minified mip test strictly non-vacuous: forcing mip 0 (`with_mips(false)`)
    // yields bilinear alpha = 1.0 -> front 70, whereas mipped sampling yields ~0.25 -> rear 71!
    let tan_half_fov = core::f32::consts::SQRT_2 - 1.0;
    let half_h = 3.9_f32 * tan_half_fov;
    let world_x = (3.0_f32 / 64.0) * half_h;
    let world_y = -(3.0_f32 / 64.0) * half_h;
    let u_face = (world_x + 1.2) / 2.4;
    let v_face = (world_y + 1.2) / 2.4;
    let texel00_center = 0.5_f32 / 32.0;
    let min_uv_offset = [
        (texel00_center - (u_face * 64.0).fract()).rem_euclid(1.0),
        (texel00_center - (v_face * 64.0).fract()).rem_euclid(1.0),
    ];

    let mut mip_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    mip_frame.textures.insert(1, mipped_tex);
    mip_frame.instances.push(Instance {
        id: 70,
        label: "mipped_front".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.2, 1.2, 0.1),
        },
        position: Vec3::new(0.0, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(1.0, 0.0, 0.0, 2.0)
            .with_base_color_texture(1, [64.0, 64.0], min_uv_offset)
            .with_alpha_cutoff(0.5),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    mip_frame.instances.push(Instance {
        id: 71,
        label: "mipped_rear".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(1.2, 1.2, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(0.0, 0.0, 1.0, 2.0),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    // 1) Heavily minified with mips: high mip averages alpha to 0.25 < 0.5 -> discarded -> rear 71!
    let min_img = renderer.render(&mip_frame).expect("render minified mips");
    let min_hit = renderer
        .pick_visible_instance(&mip_frame, 33, 33)
        .unwrap()
        .expect("expected rear 71 under minified mips");
    assert_eq!(min_hit.id, 71);
    assert!(pixel_rgb(&min_img, 33, 33)[2] > 180);

    // 2) Same exact UV and uv_scale = 64, but `with_mips(false)`: mip 0 lands squarely on opaque
    // texel (0, 0) center -> bilinear alpha = 1.0 -> solid front 70 (proves mip selection ran)!
    let mut no_mip_frame = mip_frame.clone();
    no_mip_frame.textures.insert(1, no_mip_tex);
    let no_mip_img = renderer
        .render(&no_mip_frame)
        .expect("render minified without mips");
    let no_mip_hit = renderer
        .pick_visible_instance(&no_mip_frame, 33, 33)
        .unwrap()
        .expect("expected front 70 when mips are disabled at texel (0, 0) center");
    assert_eq!(no_mip_hit.id, 70);
    assert!(pixel_rgb(&no_mip_img, 33, 33)[0] > 180);

    // 3) Heavily magnified with mips onto texel (0, 0) center: selects mip 0 -> alpha = 1.0 -> front 70!
    mip_frame.instances[0].material.uv_scale = [0.001, 0.001];
    mip_frame.instances[0].material.uv_offset = [texel00_center, texel00_center];
    let mag_img = renderer.render(&mip_frame).expect("render magnified mip 0");
    let mag_hit = renderer
        .pick_visible_instance(&mip_frame, 33, 33)
        .unwrap()
        .expect("expected front 70 under magnified mip 0");
    assert_eq!(mag_hit.id, 70);
    assert!(pixel_rgb(&mag_img, 33, 33)[0] > 180);

    // Part B: Two adjacent opaque instances sharing identical mesh, material textures, and
    // SurfaceShader (coalesced by `pick_run_end`) with distinct `surface_params[0][0]`.
    let inst_wgsl = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.alpha = select(1.0, 0.0, in.params[0].x > 0.5);
    return out;
}
"#;
    let mut batch_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    batch_frame
        .surface_shaders
        .insert(9, SurfaceShaderData::new(inst_wgsl).unwrap());
    let shared_mesh = Primitive::Cube {
        half_extents: Vec3::new(0.5, 0.8, 0.1),
    };
    batch_frame.instances.push(Instance {
        id: 101,
        label: "coalesced_solid_left".to_string(),
        mesh: shared_mesh.clone(),
        position: Vec3::new(-0.7, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(1.0, 0.0, 0.0, 2.0)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(9, [[0.0; 4]; 4]),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    batch_frame.instances.push(Instance {
        id: 102,
        label: "coalesced_cutout_right".to_string(),
        mesh: shared_mesh,
        position: Vec3::new(0.7, 0.0, 1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(1.0, 0.0, 0.0, 2.0)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(9, [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    batch_frame.instances.push(Instance {
        id: 103,
        label: "coalesced_rear".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::new(2.0, 1.5, 0.1),
        },
        position: Vec3::new(0.0, 0.0, -1.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::emissive(0.0, 0.0, 1.0, 2.0),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });

    let batch_img = renderer.render(&batch_frame).expect("render coalesced");
    // Left box center (px = 18, py = 32) -> solid left instance 0 (id 101, red).
    let left_hit = renderer
        .pick_visible_instance(&batch_frame, 18, 32)
        .unwrap()
        .expect("expected left coalesced instance");
    assert_eq!((left_hit.instance_index, left_hit.id), (0, 101));
    assert!(pixel_rgb(&batch_img, 18, 32)[0] > 180);

    // Right box center (px = 45, py = 32) -> cut out instance 1 -> rear instance 2 (id 103, blue).
    let right_hit = renderer
        .pick_visible_instance(&batch_frame, 45, 32)
        .unwrap()
        .expect("expected rear behind cut-out right coalesced instance");
    assert_eq!((right_hit.instance_index, right_hit.id), (2, 103));
    assert!(pixel_rgb(&batch_img, 45, 32)[2] > 180);
}

/// Tests `PickSurfaceCache` LRU eviction & single-frame ephemeral overflow, `Renderer::from_device`
/// on `Bgra8UnormSrgb` with tight `max_storage_buffer_binding_size == size_of::<InstanceGpu>()`,
/// and preflight rejection of all 5 newly reserved pick WGSL symbols.
#[test]
fn pick_surface_cache_lru_overflow_from_device_tight_limits_and_reserved_symbols() {
    // Part A: PickSurfaceCache LRU eviction & single-frame ephemeral overflow.
    let mut renderer = make_pick_renderer(64, 64);
    renderer.set_pick_surface_cache_caps_for_test(2, 1);

    let make_shader = |tag: u32| {
        SurfaceShaderData::new(format!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ \
             var out = surface_output_from_input(in); \
             out.roughness = 0.2 + 0.01 * f32({tag}u); \
             return out; \
             }}"
        ))
        .unwrap()
    };
    let s1 = make_shader(1);
    let s2 = make_shader(2);
    let s3 = make_shader(3);

    let single_shader_frame = |key: u64, shader: &SurfaceShaderData, id: u64| {
        let mut f = Frame {
            camera: front_camera(),
            ..Frame::default()
        };
        f.surface_shaders.insert(key, shader.clone());
        f.instances.push(Instance {
            id,
            label: format!("s{id}"),
            mesh: Primitive::Cube {
                half_extents: Vec3::splat(0.8),
            },
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material: Material::matte(0.8, 0.5, 0.3, 0.5).with_surface_shader(key, [[0.0; 4]; 4]),
            cast_shadow: false,
            skin_palette: None,
            diffuse_irradiance: None,
        });
        f
    };

    // Sequential picks S1 -> S2 -> S3: cap is 2 pipelines / 1 module.
    assert_eq!(
        renderer
            .pick_visible_instance(&single_shader_frame(1, &s1, 1), 32, 32)
            .unwrap()
            .unwrap()
            .id,
        1
    );
    assert_eq!(
        renderer
            .pick_visible_instance(&single_shader_frame(2, &s2, 2), 32, 32)
            .unwrap()
            .unwrap()
            .id,
        2
    );
    assert_eq!(
        renderer
            .pick_visible_instance(&single_shader_frame(3, &s3, 3), 32, 32)
            .unwrap()
            .unwrap()
            .id,
        3
    );
    let (mods, pipes, mod_c, pipe_c, eph) = renderer.pick_surface_cache_stats();
    assert!(mods <= 1, "module cap must be respected, got {mods}");
    assert_eq!(pipes, 2, "pipeline cap must retain 2 hottest pipelines");
    assert_eq!((mod_c, pipe_c, eph), (3, 3, 0));

    // Re-picking S2 hits resident pipeline cache (zero new compiles!).
    assert_eq!(
        renderer
            .pick_visible_instance(&single_shader_frame(2, &s2, 2), 32, 32)
            .unwrap()
            .unwrap()
            .id,
        2
    );
    let (_, _, mod_c2, pipe_c2, _) = renderer.pick_surface_cache_stats();
    assert_eq!(
        (mod_c2, pipe_c2),
        (mod_c, pipe_c),
        "hot S2 pipeline must hit without recompiling"
    );

    // Single-frame overflow: 3 distinct SurfaceShaders in one frame with max_pipelines == 2!
    let mut overflow_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    overflow_frame.surface_shaders.insert(1, s1);
    overflow_frame.surface_shaders.insert(2, s2);
    overflow_frame.surface_shaders.insert(3, s3);
    for (idx, (id, x, skey)) in [(11u64, -0.9f32, 1u64), (12, 0.0, 2), (13, 0.9, 3)]
        .into_iter()
        .enumerate()
    {
        overflow_frame.instances.push(Instance {
            id,
            label: format!("ov_{idx}"),
            mesh: Primitive::Cube {
                half_extents: Vec3::new(0.35, 0.8, 0.1),
            },
            position: Vec3::new(x, 0.0, 1.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material: Material::matte(0.6, 0.6, 0.6, 0.5).with_surface_shader(skey, [[0.0; 4]; 4]),
            cast_shadow: false,
            skin_palette: None,
            diffuse_irradiance: None,
        });
    }
    assert_eq!(
        renderer
            .pick_visible_instance(&overflow_frame, 14, 32)
            .unwrap()
            .unwrap()
            .id,
        11
    );
    assert_eq!(
        renderer
            .pick_visible_instance(&overflow_frame, 32, 32)
            .unwrap()
            .unwrap()
            .id,
        12
    );
    assert_eq!(
        renderer
            .pick_visible_instance(&overflow_frame, 50, 32)
            .unwrap()
            .unwrap()
            .id,
        13
    );
    let (ov_mods, ov_pipes, _, _, ov_eph) = renderer.pick_surface_cache_stats();
    assert!(ov_mods <= 1);
    assert!(ov_pipes <= 2);
    assert!(
        ov_eph >= 1,
        "expected ephemeral overflow pipeline fallback when 3 shaders exceed cap 2"
    );

    // Part B: Renderer::from_device on Bgra8UnormSrgb with tight 1-instance storage cap.
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(instance_desc);
    let adapter = request_adapter(&instance, BackendPref::Auto).expect("adapter");
    let tight_limits = wgpu::Limits {
        max_storage_buffer_binding_size: size_of::<InstanceGpu>() as u64,
        ..required_limits(&adapter.limits())
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("scrim-pick-tight-device"),
        required_features: wgpu::Features::empty(),
        required_limits: tight_limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("tight device");
    let summary = AdapterSummary::from(adapter.get_info());
    let cfg = RenderConfig {
        width: 32,
        height: 32,
        shadow_size: MIN_SHADOW_SIZE,
        backend: BackendPref::Auto,
    };
    let mut tight_renderer = Renderer::from_device(
        device,
        queue,
        summary,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        cfg,
    )
    .expect("from_device Bgra8UnormSrgb");

    // 1 translucent + 1 opaque fits because pick allocates storage strictly for opaque instances!
    let mut one_opaque = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    let mut trans_mat = Material::matte(1.0, 1.0, 1.0, 0.5);
    trans_mat.albedo[3] = 0.3;
    one_opaque.instances.push(Instance {
        id: 201,
        label: "translucent_first".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.9),
        },
        position: Vec3::new(0.0, 0.0, 2.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: trans_mat,
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    one_opaque.instances.push(Instance {
        id: 202,
        label: "opaque_second".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.8),
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.7, 0.3, 0.2, 0.5),
        cast_shadow: false,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let tight_hit = tight_renderer
        .pick_visible_instance(&one_opaque, 16, 16)
        .expect("1 opaque + 1 translucent must fit 1-instance storage limit")
        .expect("expected opaque_second");
    assert_eq!((tight_hit.instance_index, tight_hit.id), (1, 202));

    // 2 opaque instances exceed 1-instance storage cap -> clean E-RENDER!
    let mut two_opaque = one_opaque;
    two_opaque.instances[0].material.albedo[3] = 1.0;
    let err = tight_renderer
        .pick_visible_instance(&two_opaque, 16, 16)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(err.message.contains("max_storage_buffer_binding_size"));

    // Part C: All 5 newly reserved pick WGSL symbols are rejected at SurfaceShaderData::new preflight.
    for sym in [
        "MainSurfaceIn",
        "MainSurfaceEval",
        "eval_main_surface",
        "fs_pick_base",
        "fs_pick",
    ] {
        let snippet = format!(
            "fn {sym}() -> f32 {{ return 1.0; }}\n\
             fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ \
             return surface_output_from_input(in); }}"
        );
        let err = SurfaceShaderData::new(&snippet).unwrap_err();
        assert_eq!(
            err.code, "E-RENDER",
            "expected reserved symbol `{sym}` to be rejected"
        );
    }
}

/// Regression tests for:
/// 1) Documented SDR-only `post_fx.hdr_pipeline = true` contract (`Renderer::render` rejects the
///    frame on an SDR-only adapter, while `pick_visible_instance*` still succeeds cleanly because
///    picking renders into core WebGPU `Rg32Uint` + `Depth32Float`).
/// 2) Pure-CPU `pick_run_end` batch-splitting invariants (contiguous coalescing, culled middle
///    instance, slot gap, `is_custom`, `key`, `skin_palette`, `surface_shader`, `mat_key`).
#[test]
fn pick_accepts_hdr_pipeline_on_sdr_only_adapter_and_pick_run_end_batching() {
    use super::pick::{PickDrawItem, pick_run_end};

    // Part A: SDR-only adapter + `post_fx.hdr_pipeline = true` frame.
    let mut renderer = make_pick_renderer(64, 64);
    renderer.hdr_caps.supported = false;
    assert!(!renderer.hdr_supported());

    let mut hdr_frame = Frame {
        camera: front_camera(),
        ..Frame::default()
    };
    hdr_frame.post_fx.hdr_pipeline = true;
    hdr_frame.instances.push(Instance {
        id: 301,
        label: "hdr_scene_target".to_string(),
        mesh: Primitive::Cube {
            half_extents: Vec3::splat(0.8),
        },
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material::matte(0.8, 0.3, 0.2, 0.5),
        cast_shadow: true,
        skin_palette: None,
        diffuse_irradiance: None,
    });
    let render_err = renderer
        .render(&hdr_frame)
        .expect_err("render() must reject hdr_pipeline=true on SDR-only adapter");
    assert_eq!(render_err.code, "E-RENDER");

    let hit = renderer
        .pick_visible_instance(&hdr_frame, 32, 32)
        .expect("pick must accept valid hdr_pipeline=true frames on SDR-only adapters")
        .expect("expected hdr_scene_target hit");
    assert_eq!(hit.instance_index, 0);
    assert_eq!(hit.id, 301);
    assert_eq!(hit.label, "hdr_scene_target");

    // Part B: Direct `pick_run_end` batch-splitting invariants.
    let base = |slot: u32| PickDrawItem {
        slot,
        key: "cube".to_string(),
        is_custom: false,
        skin_palette: None,
        surface_shader: Some([1, 2]),
        mat_key: [Some(10), None, None, None, None, None],
    };
    // 3 identical contiguous visible items coalesce into [0..3].
    let items = vec![base(0), base(1), base(2)];
    assert_eq!(pick_run_end(&items, &[true, true, true], 0), 3);
    // Culled middle item splits the run at index 1.
    assert_eq!(pick_run_end(&items, &[true, false, true], 0), 1);

    // Slot gap splits the run.
    let slot_gap = vec![base(0), base(2)];
    assert_eq!(pick_run_end(&slot_gap, &[true, true], 0), 1);

    // Distinct `is_custom` splits the run.
    let mut diff_custom = base(1);
    diff_custom.is_custom = true;
    assert_eq!(pick_run_end(&[base(0), diff_custom], &[true, true], 0), 1);

    // Distinct mesh `key` splits the run.
    let mut diff_key = base(1);
    diff_key.key = "sphere".to_string();
    assert_eq!(pick_run_end(&[base(0), diff_key], &[true, true], 0), 1);

    // Distinct `skin_palette` splits the run.
    let mut diff_skin = base(1);
    diff_skin.skin_palette = Some(7);
    assert_eq!(pick_run_end(&[base(0), diff_skin], &[true, true], 0), 1);

    // Distinct `surface_shader` splits the run.
    let mut diff_shader = base(1);
    diff_shader.surface_shader = Some([3, 4]);
    assert_eq!(pick_run_end(&[base(0), diff_shader], &[true, true], 0), 1);

    // Distinct `mat_key` splits the run.
    let mut diff_mat = base(1);
    diff_mat.mat_key = [Some(11), None, None, None, None, None];
    assert_eq!(pick_run_end(&[base(0), diff_mat], &[true, true], 0), 1);
}
