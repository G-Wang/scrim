use super::*;

#[test]
fn pass_labels_only_omitted_for_cpu_vulkan() {
    use wgpu::{Backend, DeviceType};
    for (device, backend, expected) in [
        (DeviceType::Cpu, Backend::Vulkan, false),
        (DeviceType::DiscreteGpu, Backend::Vulkan, true),
        (DeviceType::IntegratedGpu, Backend::Metal, true),
        (DeviceType::Cpu, Backend::Dx12, true),
    ] {
        let info = wgpu::AdapterInfo::new(device, backend);
        assert_eq!(should_label_passes(&info), expected, "{info:?}");
    }
}

#[test]
fn device_limits_fit_small_adapters_and_preserve_required_bindings() {
    fn failures(adapter: &wgpu::Limits) -> Vec<&'static str> {
        let mut errors = Vec::new();
        required_limits(adapter).check_limits_with_fail_fn(adapter, false, |field, _, _| {
            errors.push(field);
        });
        errors
    }

    let mut adapter = wgpu::Limits {
        max_color_attachments: 1,
        // Vulkan budgets 16 bytes per color slot, independent of storage.
        max_color_attachment_bytes_per_sample: 16,
        max_dynamic_storage_buffers_per_pipeline_layout: 0,
        max_storage_buffers_per_shader_stage: 1,
        max_storage_buffers_in_vertex_stage: 1,
        max_storage_buffers_in_fragment_stage: 1,
        max_storage_textures_per_shader_stage: 0,
        max_storage_textures_in_vertex_stage: 0,
        max_storage_textures_in_fragment_stage: 0,
        ..wgpu::Limits::downlevel_defaults()
    };
    assert_eq!(failures(&adapter), Vec::<&str>::new());
    adapter.max_color_attachment_bytes_per_sample = 8;
    for side in [1024, 4096] {
        adapter.max_texture_dimension_2d = side;
        let required = required_limits(&adapter);
        assert_eq!(required.max_texture_dimension_2d, side);
        assert_eq!(required.max_color_attachment_bytes_per_sample, 8);
        assert_eq!(
            wgpu::TextureFormat::Rgba8Unorm.target_pixel_byte_cost(),
            Some(8)
        );
        assert!(required.max_bind_groups >= 4);
        assert!(required.max_uniform_buffers_per_shader_stage >= 3);
        assert!(required.max_sampled_textures_per_shader_stage >= 15);
        assert!(required.max_samplers_per_shader_stage >= 3);
        assert!(required.max_vertex_buffers >= 3);
        assert!(required.max_vertex_attributes >= 6);
        assert!(required.max_inter_stage_shader_variables >= 6);
        assert_eq!(failures(&adapter), Vec::<&str>::new());
    }
    macro_rules! reject {
        ($field:ident, $value:expr) => {
            let too_small = wgpu::Limits {
                $field: $value,
                ..adapter.clone()
            };
            assert_eq!(failures(&too_small), [stringify!($field)]);
        };
    }
    reject!(max_color_attachment_bytes_per_sample, 7);
    reject!(max_color_attachments, 0);
    reject!(max_storage_buffers_per_shader_stage, 0);
    reject!(max_storage_buffers_in_vertex_stage, 0);
    reject!(max_storage_buffers_in_fragment_stage, 0);
}

#[test]
fn all_wgsl_shaders_stay_within_downlevel_budget() {
    use std::collections::BTreeSet;
    use wgpu::naga::{
        AddressSpace, ImageClass, ShaderStage, TypeInner,
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct StageUsage {
        sampled_textures: u32,
        storage_textures: u32,
        samplers: u32,
        ubos: u32,
        storage_buffers: u32,
    }

    impl StageUsage {
        fn max_with(self, other: Self) -> Self {
            Self {
                sampled_textures: self.sampled_textures.max(other.sampled_textures),
                storage_textures: self.storage_textures.max(other.storage_textures),
                samplers: self.samplers.max(other.samplers),
                ubos: self.ubos.max(other.ubos),
                storage_buffers: self.storage_buffers.max(other.storage_buffers),
            }
        }
    }

    let downlevel = wgpu::Limits::downlevel_defaults();
    let req = required_limits(&downlevel);

    struct ShaderBudgetSpec<'a> {
        name: &'static str,
        src: &'a str,
        groups: usize,
        group_counts: [u32; 4],
        vs: StageUsage,
        fs: StageUsage,
    }

    let spliced_surface_wgsl = surface_shader_splice::splice_surface_shader_wgsl(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.albedo = in.field.rgb; return o; }",
    )
    .expect("splice minimal field-reading SurfaceShader")
    .wgsl;

    // Exact live binding ledger across all 7 WGSL modules + spliced SurfaceShader (Stewardship Rule 2).
    // Update intentionally alongside docs/DESIGN.md & required_limits when refactoring passes.
    let shaders: &[ShaderBudgetSpec<'_>] = &[
        ShaderBudgetSpec {
            name: "shader.wgsl",
            src: include_str!("../shader.wgsl"),
            groups: 4,
            group_counts: [2, 12, 8, 1],
            vs: StageUsage {
                sampled_textures: 0,
                storage_textures: 0,
                samplers: 0,
                ubos: 2,
                storage_buffers: 1,
            },
            fs: StageUsage {
                sampled_textures: 14,
                storage_textures: 0,
                samplers: 3,
                ubos: 3,
                storage_buffers: 1,
            },
        },
        ShaderBudgetSpec {
            name: "shader.wgsl (spliced SurfaceShader)",
            src: spliced_surface_wgsl.as_str(),
            groups: 4,
            group_counts: [2, 12, 8, 1],
            vs: StageUsage {
                sampled_textures: 0,
                storage_textures: 0,
                samplers: 0,
                ubos: 2,
                storage_buffers: 1,
            },
            fs: StageUsage {
                sampled_textures: 15,
                storage_textures: 0,
                samplers: 3,
                ubos: 3,
                storage_buffers: 1,
            },
        },
        ShaderBudgetSpec {
            name: "post_fx.wgsl",
            src: include_str!("../post_fx.wgsl"),
            groups: 2,
            group_counts: [6, 2, 0, 0],
            vs: StageUsage::default(),
            fs: StageUsage {
                sampled_textures: 5,
                storage_textures: 0,
                samplers: 2,
                ubos: 1,
                storage_buffers: 0,
            },
        },
        ShaderBudgetSpec {
            name: "shadow_mask.wgsl",
            src: include_str!("../shadow_mask.wgsl"),
            groups: 3,
            group_counts: [2, 2, 1, 0],
            vs: StageUsage {
                sampled_textures: 0,
                storage_textures: 0,
                samplers: 0,
                ubos: 2,
                storage_buffers: 1,
            },
            fs: StageUsage {
                sampled_textures: 1,
                storage_textures: 0,
                samplers: 1,
                ubos: 0,
                storage_buffers: 1,
            },
        },
        ShaderBudgetSpec {
            name: "shadow_skin.wgsl",
            src: include_str!("../shadow_skin.wgsl"),
            groups: 2,
            group_counts: [2, 1, 0, 0],
            vs: StageUsage {
                sampled_textures: 0,
                storage_textures: 0,
                samplers: 0,
                ubos: 2,
                storage_buffers: 1,
            },
            fs: StageUsage::default(),
        },
        ShaderBudgetSpec {
            name: "planar_blur.wgsl",
            src: include_str!("../planar_blur.wgsl"),
            groups: 1,
            group_counts: [2, 0, 0, 0],
            vs: StageUsage::default(),
            fs: StageUsage {
                sampled_textures: 1,
                storage_textures: 0,
                samplers: 1,
                ubos: 0,
                storage_buffers: 0,
            },
        },
        ShaderBudgetSpec {
            name: "highlight.wgsl",
            src: include_str!("../highlight.wgsl"),
            groups: 1,
            group_counts: [3, 0, 0, 0],
            vs: StageUsage::default(),
            fs: StageUsage {
                sampled_textures: 2,
                storage_textures: 0,
                samplers: 0,
                ubos: 1,
                storage_buffers: 0,
            },
        },
        ShaderBudgetSpec {
            name: "depth_resolve.wgsl",
            src: include_str!("../depth_resolve.wgsl"),
            groups: 1,
            group_counts: [1, 0, 0, 0],
            vs: StageUsage::default(),
            fs: StageUsage {
                sampled_textures: 1,
                storage_textures: 0,
                samplers: 0,
                ubos: 0,
                storage_buffers: 0,
            },
        },
    ];

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for spec in shaders {
        let name = spec.name;
        let src = spec.src;
        let expected_groups = spec.groups;
        let expected_group_counts = spec.group_counts;
        let expected_vs = spec.vs;
        let expected_fs = spec.fs;
        let module = wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: WGSL parse failed: {}", e.emit_to_string(src)));
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: Naga validation failed: {e:?}"));

        let mut groups = BTreeSet::new();
        let mut slots = BTreeSet::new();
        let mut group_counts = [0u32; 4];
        let gctx = module.to_ctx();

        for (_, gv) in module.global_variables.iter() {
            let Some(rb) = gv.binding else {
                continue;
            };
            assert!(
                rb.group < 4,
                "{name}: @group({}) exceeds 4 WebGPU bind groups",
                rb.group
            );
            assert!(
                slots.insert((rb.group, rb.binding)),
                "{name}: duplicate @group({}) @binding({})",
                rb.group,
                rb.binding
            );
            groups.insert(rb.group);
            group_counts[rb.group as usize] += 1;

            if matches!(gv.space, AddressSpace::Uniform) {
                let ubo_bytes = u64::from(module.types[gv.ty].inner.size(gctx));
                assert!(
                    ubo_bytes <= downlevel.max_uniform_buffer_binding_size
                        && ubo_bytes <= req.max_uniform_buffer_binding_size,
                    "{name}: UBO @group({}) @binding({}) is {ubo_bytes} bytes (> 16 KiB downlevel cap)",
                    rb.group,
                    rb.binding
                );
                if module.types[gv.ty].name.as_deref() == Some("FrameUniforms") {
                    assert_eq!(
                        ubo_bytes,
                        size_of::<FrameUniformsGpu>() as u64,
                        "{name}: WGSL FrameUniforms size ({ubo_bytes} B) drifted from Rust FrameUniformsGpu ({} B)",
                        size_of::<FrameUniformsGpu>()
                    );
                }
                if module.types[gv.ty].name.as_deref() == Some("PointShadowUniforms") {
                    assert_eq!(
                        ubo_bytes,
                        size_of::<point_shadow::PointShadowUniformsGpu>() as u64,
                        "{name}: WGSL PointShadowUniforms size ({ubo_bytes} B) drifted from Rust PointShadowUniformsGpu ({} B)",
                        size_of::<point_shadow::PointShadowUniformsGpu>()
                    );
                }
            }
        }

        let mut max_vs = StageUsage::default();
        let mut max_fs = StageUsage::default();
        for (ep_idx, ep) in module.entry_points.iter().enumerate() {
            let ep_info = info.get_entry_point(ep_idx);
            let mut usage = StageUsage::default();
            for (handle, gv) in module.global_variables.iter() {
                if gv.binding.is_none() || ep_info[handle].is_empty() {
                    continue;
                }
                match gv.space {
                    AddressSpace::Uniform => usage.ubos += 1,
                    AddressSpace::Storage { .. } => usage.storage_buffers += 1,
                    AddressSpace::Handle => match module.types[gv.ty].inner {
                        TypeInner::Image {
                            class: ImageClass::Storage { .. },
                            ..
                        } => usage.storage_textures += 1,
                        TypeInner::Image { .. } => usage.sampled_textures += 1,
                        TypeInner::Sampler { .. } => usage.samplers += 1,
                        ref other => {
                            panic!("{name}: unexpected handle binding type {other:?}")
                        }
                    },
                    other => panic!("{name}: unexpected binding address space {other:?}"),
                }
            }
            match ep.stage {
                ShaderStage::Vertex => max_vs = max_vs.max_with(usage),
                ShaderStage::Fragment => max_fs = max_fs.max_with(usage),
                other => panic!("{name}: unexpected shader stage {other:?}"),
            }
        }

        assert_eq!(groups.len(), expected_groups, "{name}: bind group count");
        assert_eq!(
            group_counts, expected_group_counts,
            "{name}: per-group counts"
        );
        assert_eq!(max_vs, expected_vs, "{name}: vertex stage usage");
        assert_eq!(max_fs, expected_fs, "{name}: fragment stage usage");

        for (label, lim) in [
            ("downlevel_defaults", &downlevel),
            ("required_limits", &req),
        ] {
            assert!(
                groups.len() as u32 <= lim.max_bind_groups,
                "{name} vs {label}"
            );
            assert!(
                max_vs.sampled_textures <= lim.max_sampled_textures_per_shader_stage
                    && max_fs.sampled_textures <= lim.max_sampled_textures_per_shader_stage,
                "{name}: sampled_textures vs {label}"
            );
            assert!(
                max_vs.samplers <= lim.max_samplers_per_shader_stage
                    && max_fs.samplers <= lim.max_samplers_per_shader_stage,
                "{name}: samplers vs {label}"
            );
            assert!(
                max_vs.ubos <= lim.max_uniform_buffers_per_shader_stage
                    && max_fs.ubos <= lim.max_uniform_buffers_per_shader_stage,
                "{name}: ubos vs {label}"
            );
            assert!(
                max_vs.storage_buffers <= lim.max_storage_buffers_per_shader_stage
                    && max_vs.storage_buffers <= lim.max_storage_buffers_in_vertex_stage
                    && max_fs.storage_buffers <= lim.max_storage_buffers_per_shader_stage
                    && max_fs.storage_buffers <= lim.max_storage_buffers_in_fragment_stage,
                "{name}: storage_buffers vs {label}"
            );
            assert!(
                max_vs.storage_textures <= lim.max_storage_textures_per_shader_stage
                    && max_vs.storage_textures <= lim.max_storage_textures_in_vertex_stage
                    && max_fs.storage_textures <= lim.max_storage_textures_per_shader_stage
                    && max_fs.storage_textures <= lim.max_storage_textures_in_fragment_stage,
                "{name}: storage_textures vs {label}"
            );
        }
    }

    // Verify every module-scope global, function, entry point, named struct, and named constant
    // in `shader.wgsl` is listed in `RESERVED_SCRIM_SYMBOLS` so `SurfaceShader` snippets can
    // never access internal bindings/helpers or shadow top-level declarations.
    let scene_module =
        wgsl::parse_str(include_str!("../shader.wgsl")).expect("parse shader.wgsl for symbols");
    let reserved: BTreeSet<&str> = crate::surface_shader::RESERVED_SCRIM_SYMBOLS
        .iter()
        .copied()
        .collect();
    let mut missing_reserved = Vec::new();
    for (_, gv) in scene_module.global_variables.iter() {
        if let Some(name) = gv.name.as_deref()
            && !reserved.contains(name)
        {
            missing_reserved.push(format!("var {name}"));
        }
    }
    for (_, f) in scene_module.functions.iter() {
        if let Some(name) = f.name.as_deref()
            && !reserved.contains(name)
        {
            missing_reserved.push(format!("fn {name}"));
        }
    }
    for ep in &scene_module.entry_points {
        if !reserved.contains(ep.name.as_str()) {
            missing_reserved.push(format!("entry_point {}", ep.name));
        }
    }
    for (_, c) in scene_module.constants.iter() {
        if let Some(name) = c.name.as_deref()
            && !reserved.contains(name)
        {
            missing_reserved.push(format!("const {name}"));
        }
    }
    for (_, ov) in scene_module.overrides.iter() {
        if let Some(name) = ov.name.as_deref()
            && !reserved.contains(name)
        {
            missing_reserved.push(format!("override {name}"));
        }
    }
    for (_, ty) in scene_module.types.iter() {
        if let Some(name) = ty.name.as_deref()
            && matches!(ty.inner, TypeInner::Struct { .. })
            && !reserved.contains(name)
        {
            missing_reserved.push(format!("struct {name}"));
        }
    }
    assert!(
        missing_reserved.is_empty(),
        "shader.wgsl module-scope symbols missing from surface_shader::RESERVED_SCRIM_SYMBOLS: {missing_reserved:?}"
    );
}

#[test]
fn packed_pbr_lut_preserves_sss_and_ltc_bytes_bit_for_bit() {
    let packed = pipelines::build_pbr_lut_rgba16f();
    let sss = crate::sss_lut::build_sss_lut_rgba16f();
    let ltc = crate::ltc_lut::build_ltc_lut_rgba16f();
    let row_bytes = (pipelines::PBR_LUT_WIDTH as usize) * 8;
    let ltc_row_bytes = (crate::ltc_lut::LTC_LUT_WIDTH as usize) * 8;
    assert_eq!(
        packed.len(),
        row_bytes * (pipelines::PBR_LUT_HEIGHT as usize)
    );
    // Rows 0..65, cols 0..129 match the standalone SSS LUT bit-for-bit.
    assert_eq!(&packed[..sss.len()], sss.as_slice());
    // Rows 65..193, cols 0..64 match the standalone 2-band LTC LUT bit-for-bit; cols 64..129 are zero.
    for y in 0..(crate::ltc_lut::LTC_LUT_HEIGHT as usize) {
        let dst_off = ((pipelines::PBR_LUT_LTC_Y_OFFSET as usize) + y) * row_bytes;
        let src_off = y * ltc_row_bytes;
        assert_eq!(
            &packed[dst_off..dst_off + ltc_row_bytes],
            &ltc[src_off..src_off + ltc_row_bytes],
            "LTC row {y} mismatch in packed pbr_lut_tex"
        );
        assert!(
            packed[dst_off + ltc_row_bytes..dst_off + row_bytes]
                .iter()
                .all(|&b| b == 0),
            "unused padding cols in LTC row {y} must be zero-initialized"
        );
    }
}

#[test]
fn build_light_view_proj_stays_finite_at_large_world_offset() {
    let huge = Aabb {
        min: Vec3::new(1e10 - 5.0, 0.0, -5.0),
        max: Vec3::new(1e10 + 5.0, 4.0, 5.0),
    };
    let mat = build_light_view_proj(Vec3::new(-0.4, -0.85, -0.35), huge)
        .expect("light view proj must stay finite at x = 1e10");
    assert!(mat.to_cols_array().iter().all(|v| v.is_finite()));
}

#[test]
fn frame_rendering_telemetry_reports_hdr_fallback_reason_and_disables_post_fx() {
    let mut frame = Frame::default();
    frame.post_fx.hdr_pipeline = true;
    frame.post_fx.msaa_samples = 4;
    frame.post_fx.bloom.enabled = true;
    frame.post_fx.bloom.intensity = 0.5;
    frame.post_fx.bloom.mip_levels = 3;
    frame.post_fx.contact_ao.enabled = true;
    frame.post_fx.contact_ao.strength = 0.6;
    frame.post_fx.ssgi.enabled = true;
    frame.post_fx.ssgi.intensity = 0.4;
    frame.post_fx.dof.enabled = true;
    frame.post_fx.dof.max_blur_px = 4.0;
    frame.post_fx.spatial_aa.enabled = true;
    frame.post_fx.spatial_aa.strength = 0.7;
    frame.post_fx.dither = true;
    frame.post_fx.sun_shafts.enabled = true;
    frame.post_fx.sun_shafts.steps = 16;
    frame.local_fog_volumes.push(crate::ir::LocalFogVolume::new(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::splat(3.0),
        [0.6, 0.7, 0.8],
        0.25,
    ));
    frame.area_lights.push(crate::ir::AreaLight::new(
        Vec3::new(0.0, 2.0, -2.0),
        [1.0, 0.5],
        [1.0, 0.9, 0.8],
        6.0,
    ));
    frame.area_lights.push(crate::ir::AreaLight::new(
        Vec3::new(0.0, 3.0, -2.0),
        [0.5, 0.5],
        [1.0, 1.0, 1.0],
        0.0,
    ));
    frame.sun.casts_shadow = true;
    frame.planar_reflection = Some(crate::ir::PlanarReflectionConfig::new(0.0));
    let mut inst = Instance::new(
        1,
        "skin",
        Primitive::Sphere {
            radius: 0.5,
            segments: 12,
            rings: 8,
        },
        Vec3::ZERO,
        crate::ir::Material::default(),
    );
    inst.material.sss_strength = 0.5;
    inst.material.reflection_strength = 0.8;
    frame.instances.push(inst);

    let unsupported = post_fx::HdrCaps {
        supported: false,
        filterable_hdr: false,
        copy_src_hdr: false,
        copy_src_depth: false,
        reason: "Rgba16Float render attachment is unsupported on this adapter",
    };
    let msaa_unsupported = msaa::MsaaCaps {
        hdr_supported: false,
        hdr_reason: "Rgba16Float lacks 4x MSAA or MULTISAMPLE_RESOLVE support",
        sdr_supported: false,
        sdr_reason: "render target format lacks 4x MSAA or MULTISAMPLE_RESOLVE support",
    };
    let fallback = compute_frame_rendering_telemetry(
        "Gl",
        unsupported,
        msaa_unsupported,
        2048,
        320,
        180,
        &frame,
    );
    assert_eq!(fallback.backend, "Gl");
    assert!(!fallback.hdr_active);
    assert_eq!(
        fallback.hdr_fallback_reason.as_deref(),
        Some("Rgba16Float render attachment is unsupported on this adapter")
    );
    assert_eq!(fallback.msaa_samples, 1);
    assert_eq!(
        fallback.msaa_fallback_reason.as_deref(),
        Some("Rgba16Float render attachment is unsupported on this adapter")
    );
    assert!(!fallback.bloom);
    assert!(!fallback.contact_ao);
    assert!(!fallback.ssgi);
    assert!(!fallback.dof);
    assert!(!fallback.spatial_aa);
    assert!(!fallback.dither);
    assert!(fallback.sss_lut);
    assert!(fallback.shadows);
    assert_eq!(fallback.point_shadow_lights, 0);
    assert_eq!(fallback.point_shadow_face_size, 0);
    assert!(!fallback.planar_reflection_active);
    assert_eq!(fallback.planar_reflection_width, 0);
    assert_eq!(fallback.planar_reflection_height, 0);
    assert_eq!(
        fallback.planar_reflection_fallback_reason.as_deref(),
        Some("Rgba16Float render attachment is unsupported on this adapter")
    );
    assert_eq!(fallback.local_fog_volumes, 0);
    assert_eq!(fallback.sun_shaft_steps, 0);
    assert_eq!(fallback.area_lights, 1);

    let supported = post_fx::HdrCaps {
        supported: true,
        filterable_hdr: true,
        copy_src_hdr: true,
        copy_src_depth: true,
        reason: "",
    };
    let msaa_supported = msaa::MsaaCaps {
        hdr_supported: true,
        hdr_reason: "",
        sdr_supported: true,
        sdr_reason: "",
    };
    let active = compute_frame_rendering_telemetry(
        "Vulkan",
        supported,
        msaa_supported,
        2048,
        320,
        180,
        &frame,
    );
    assert_eq!(active.backend, "Vulkan");
    assert!(active.hdr_active);
    assert_eq!(active.hdr_fallback_reason, None);
    assert_eq!(active.msaa_samples, 4);
    assert_eq!(active.msaa_fallback_reason, None);
    assert!(active.bloom);
    assert!(active.contact_ao);
    assert!(active.ssgi);
    assert!(active.dof);
    assert!(active.spatial_aa);
    assert!(active.dither);
    assert!(active.sss_lut);
    assert!(active.shadows);
    assert!(active.planar_reflection_active);
    assert_eq!(active.planar_reflection_width, 160);
    assert_eq!(active.planar_reflection_height, 90);
    assert_eq!(active.planar_reflection_fallback_reason, None);
    assert_eq!(active.local_fog_volumes, 1);
    assert_eq!(active.sun_shaft_steps, 16);
    assert_eq!(active.area_lights, 1);
    assert_eq!(active.sun_shadow_cascades, 1);

    let mut cascaded = frame.clone();
    cascaded.sun.shadow_cascade = Some(crate::DirectionalShadowCascadeConfig::new(1.5));
    let active_csm = compute_frame_rendering_telemetry(
        "Vulkan",
        supported,
        msaa_supported,
        2048,
        320,
        180,
        &cascaded,
    );
    assert_eq!(active_csm.sun_shadow_cascades, 2);

    // Disabling sun shadows disables sun shafts telemetry while keeping local fog active.
    let mut no_shadow = cascaded;
    no_shadow.sun.casts_shadow = false;
    let active_no_shadow = compute_frame_rendering_telemetry(
        "Vulkan",
        supported,
        msaa_supported,
        2048,
        320,
        180,
        &no_shadow,
    );
    assert_eq!(active_no_shadow.local_fog_volumes, 1);
    assert_eq!(active_no_shadow.sun_shaft_steps, 0);
    assert_eq!(active_no_shadow.area_lights, 1);
    assert_eq!(active_no_shadow.sun_shadow_cascades, 0);
}

#[test]
fn last_render_stats_surfaces_fragmented_batches_resets_and_preserves_on_error() {
    let cfg = RenderConfig {
        width: 128,
        height: 80,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut renderer = Renderer::new(cfg).unwrap();
    assert_eq!(renderer.last_render_stats(), None);

    let cube = Primitive::Cube {
        half_extents: Vec3::splat(0.11),
    };
    let sphere = Primitive::Sphere {
        radius: 0.11,
        segments: 8,
        rings: 6,
    };
    let mat = crate::ir::Material::matte_srgb(0.75, 0.55, 0.35, 0.6);

    let build_grid = |grouped: bool| -> Frame {
        let mut f = Frame::default();
        f.camera.eye = Vec3::new(0.0, 12.0, 9.0);
        f.camera.target = Vec3::ZERO;
        f.sun.casts_shadow = true;
        let mut instances = Vec::with_capacity(1024);
        for row in 0..32usize {
            for col in 0..32usize {
                let i = row * 32 + col;
                let pos = Vec3::new((col as f32 - 15.5) * 0.25, 0.0, (row as f32 - 15.5) * 0.25);
                let mesh = if i % 2 == 0 {
                    cube.clone()
                } else {
                    sphere.clone()
                };
                instances.push(Instance::new(
                    (i + 1) as u64,
                    format!("cell_{i}"),
                    mesh,
                    pos,
                    mat,
                ));
            }
        }
        if grouped {
            let mut evens = Vec::with_capacity(512);
            let mut odds = Vec::with_capacity(512);
            for (i, inst) in instances.into_iter().enumerate() {
                if i % 2 == 0 {
                    evens.push(inst);
                } else {
                    odds.push(inst);
                }
            }
            evens.extend(odds);
            f.instances = evens;
        } else {
            f.instances = instances;
        }
        f
    };

    let alternating = build_grid(false);
    let grouped = build_grid(true);

    // Headless render(): alternating 1024 draws -> grouped 2 draws with 0 changed pixels.
    let img_alt = renderer.render(&alternating).unwrap();
    let st_alt = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_alt.views, 1);
    assert_eq!(st_alt.instance_count, 1024);
    assert_eq!(st_alt.main_draws, 1024);
    assert_eq!(st_alt.opaque_draws, 1024);
    assert_eq!(st_alt.translucent_draws, 0);
    assert_eq!(st_alt.shadow_draws, 1024);
    assert_eq!(st_alt.shadow_passes, 1);
    assert_eq!(st_alt.mesh_uploads, 0);
    assert_eq!(st_alt.instance_uploads, 1);
    assert_eq!(st_alt.skin_uploads, 0);
    assert_eq!(st_alt.per_view.len(), 1);
    assert_eq!(st_alt.per_view[0].main_draws, 1024);
    assert_eq!(st_alt.per_view[0].shadow_draws, 1024);

    let img_grp = renderer.render(&grouped).unwrap();
    let st_grp = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_grp.instance_count, 1024);
    assert_eq!(st_grp.main_draws, 2);
    assert_eq!(st_grp.opaque_draws, 2);
    assert_eq!(st_grp.translucent_draws, 0);
    assert_eq!(st_grp.shadow_draws, 2);
    assert_eq!(st_grp.shadow_passes, 1);
    assert_eq!(img_alt.rgba(), img_grp.rgba());

    // Host render_to_view(): same 1024 -> 2 collapse and 0 changed pixels.
    let target_tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stats-host-target"),
        size: wgpu::Extent3d {
            width: cfg.width,
            height: cfg.height,
            depth_or_array_layers: 1,
        },
        dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        format: renderer.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&Default::default());

    renderer
        .render_to_view(&alternating, &target_view, cfg.width, cfg.height)
        .unwrap();
    let host_st_alt = renderer.last_render_stats().unwrap().clone();
    // `grouped` shares slot 0 and slot 1023 with `alternating`, so switching back
    // uploads only the 1022 changed interior slots while draw counts match identically.
    assert_eq!(
        st_alt.instance_uploaded_bytes,
        1024 * size_of::<InstanceGpu>()
    );
    assert_eq!(
        st_grp.instance_uploaded_bytes,
        1022 * size_of::<InstanceGpu>()
    );
    assert_eq!(
        host_st_alt,
        FrameRenderStats {
            instance_uploaded_bytes: 1022 * size_of::<InstanceGpu>(),
            ..st_alt.clone()
        }
    );
    let enc_alt = renderer
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let host_img_alt = renderer.readback(enc_alt, &target_tex).unwrap();

    renderer
        .render_to_view(&grouped, &target_view, cfg.width, cfg.height)
        .unwrap();
    let host_st_grp = renderer.last_render_stats().unwrap().clone();
    assert_eq!(host_st_grp, st_grp);
    let enc_grp = renderer
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let host_img_grp = renderer.readback(enc_grp, &target_tex).unwrap();
    assert_eq!(host_img_alt.rgba(), host_img_grp.rgba());

    // Mixed opaque + translucent + shadows off resets cleanly (never accumulates).
    let mut mixed = Frame::default();
    mixed.sun.casts_shadow = false;
    mixed.instances.push(Instance::new(
        1,
        "op",
        cube.clone(),
        Vec3::new(-0.5, 0.0, 0.0),
        mat,
    ));
    let glass = crate::ir::Material {
        albedo: [0.2, 0.6, 0.9, 0.4],
        ..Default::default()
    };
    mixed.instances.push(Instance::new(
        2,
        "tr1",
        sphere.clone(),
        Vec3::new(0.4, 0.0, 0.2),
        glass,
    ));
    mixed.instances.push(Instance::new(
        3,
        "tr2",
        cube,
        Vec3::new(0.8, 0.0, -0.3),
        glass,
    ));
    renderer.render(&mixed).unwrap();
    let st_mixed = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_mixed.instance_count, 3);
    assert_eq!(st_mixed.opaque_draws, 1);
    assert_eq!(st_mixed.translucent_draws, 2);
    assert_eq!(st_mixed.main_draws, 3);
    assert_eq!(st_mixed.shadow_draws, 0);
    assert_eq!(st_mixed.shadow_passes, 1);

    // Rejected frames (invalid IR or mismatched host target) must preserve prior stats.
    let mut invalid = mixed.clone();
    invalid.camera.fov_y_deg = 0.0;
    assert!(renderer.render(&invalid).is_err());
    assert_eq!(renderer.last_render_stats(), Some(&st_mixed));

    assert!(
        renderer
            .render_to_view(&mixed, &target_view, cfg.width + 1, cfg.height)
            .is_err()
    );
    assert_eq!(renderer.last_render_stats(), Some(&st_mixed));

    // Empty scene resets draw counts to 0 while keeping shadow_passes=1, instance_uploads=1.
    let empty = Frame::default();
    renderer.render(&empty).unwrap();
    let st_empty = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_empty.instance_count, 0);
    assert_eq!(st_empty.main_draws, 0);
    assert_eq!(st_empty.opaque_draws, 0);
    assert_eq!(st_empty.translucent_draws, 0);
    assert_eq!(st_empty.shadow_draws, 0);
    assert_eq!(st_empty.shadow_passes, 1);
    assert_eq!(st_empty.mesh_uploads, 0);
    assert_eq!(st_empty.instance_uploads, 1);
    assert_eq!(st_empty.skin_uploads, 0);

    // Custom skinned + alpha-cutout shadow caster covers mesh_uploads, skin_uploads, and masked shadow draws.
    let mut skinned = Frame::default();
    skinned.sun.casts_shadow = true;
    let mesh = crate::build_cube(Vec3::splat(0.3));
    let vert_count = mesh.vertices.len();
    skinned.custom_meshes.insert("rig_box".into(), mesh);
    skinned.skin_influences.insert(
        "rig_box".into(),
        crate::SkinInfluenceData::new(vec![
            SkinInfluence {
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            vert_count
        ])
        .unwrap(),
    );
    skinned.skin_palettes.insert(
        7,
        crate::SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    let mut cutout_mat = mat;
    cutout_mat.alpha_cutoff = Some(0.5);
    let mut skinned_inst = Instance::new(
        10,
        "skinned_cutout",
        Primitive::Custom("rig_box".into()),
        Vec3::ZERO,
        cutout_mat,
    );
    skinned_inst.skin_palette = Some(7);
    skinned.instances.push(skinned_inst);
    renderer.render(&skinned).unwrap();
    let st_skin = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_skin.instance_count, 1);
    assert_eq!(st_skin.main_draws, 1);
    assert_eq!(st_skin.opaque_draws, 1);
    assert_eq!(st_skin.translucent_draws, 0);
    assert_eq!(st_skin.shadow_draws, 1);
    assert_eq!(st_skin.mesh_uploads, 1);
    assert_eq!(st_skin.instance_uploads, 1);
    assert_eq!(st_skin.skin_uploads, 1);
}
