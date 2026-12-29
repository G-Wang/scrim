#![forbid(unsafe_code)]
#![cfg(feature = "ui")]

use scrim_core::glam::Vec3;
use scrim_core::{App, Config};
use scrim_platform::{
    UiOverlayBlendSpace, UiOverlayConfig, UiOverlayFilter, UiOverlayRenderer, UiOverlaySizing,
    composite_engine_on_image, composite_engine_on_image_in_space, composite_ui_on_image,
    composite_ui_on_image_in_space, composite_ui_on_image_with_config, required_limits, wgpu,
};
use scrim_render::{
    AdapterSummary, BackendPref, Camera, DofConfig, Frame, Instance, Material, PostFxConfig,
    Primitive, RenderConfig, RenderedImage, Renderer, TonemapMode,
};
use scrim_ui::{
    GlyphAtlas, GlyphAtlasDesc, GlyphMetrics, Layout, NodeId, QuadKind, SizeSpec, TextureRef,
    UiAssets, UiCanvasBuf, UiDisplayList, UiEngine, UiImageBuf, UiNode, UiQuad, UiRect, UiTheme,
    WidgetKind,
};
use std::collections::BTreeMap;

fn request_headless_device() -> (wgpu::Device, wgpu::Queue, AdapterSummary) {
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(instance_desc);
    let try_req = |fallback: bool| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: fallback,
            apply_limit_buckets: false,
        }))
    };
    let adapter = if cfg!(target_os = "macos") {
        try_req(false).or_else(|_| try_req(true))
    } else {
        try_req(true).or_else(|_| try_req(false))
    }
    .expect("headless GPU or Lavapipe adapter for ui_overlay integration tests");
    let limits = required_limits(&adapter.limits());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("scrim-platform-ui-overlay-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("headless device");
    let summary = AdapterSummary::from(device.adapter_info());
    (device, queue, summary)
}

fn make_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn readback_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ui-overlay-test-readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ui-overlay-test-copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * padded_bpr as usize;
        out.extend_from_slice(&data[start..start + unpadded_bpr as usize]);
    }
    drop(data);
    staging.unmap();
    out
}

fn clear_target(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    color: wgpu::Color,
) {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ui-overlay-test-clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    queue.submit(std::iter::once(enc.finish()));
}

/// Builds a synthetic proportional `R8` glyph atlas matching Issue #166's fixture:
/// differing `i` vs `W` advances, distinct `•` and `É`, non-integer `base_scale`,
/// and soft coverage edges.
fn build_proportional_atlas(revision: u64, base_scale: f32, wide_i: bool) -> GlyphAtlas {
    let aw = 48u32;
    let ah = 16u32;
    let mut bytes = vec![0u8; (aw * ah) as usize];

    // Glyph 0 (fallback `?`): 6x8 bordered box at (0, 0)
    for y in 0..8 {
        for x in 0..6 {
            let edge = x == 0 || x == 5 || y == 0 || y == 7;
            bytes[(y * aw + x) as usize] = if edge { 255 } else { 96 };
        }
    }
    // Glyph 1 (`i`): narrow 2x8 stem at (8, 0) with antialiased cap
    for y in 0..8 {
        bytes[(y * aw + 8) as usize] = if y == 0 { 160 } else { 255 };
        bytes[(y * aw + 9) as usize] = if y == 0 { 160 } else { 255 };
    }
    // Glyph 2 (`W`): wide 12x8 block at (12, 0) with soft outer columns
    for y in 0..8 {
        for x in 12..24 {
            bytes[(y * aw + x) as usize] = if x == 12 || x == 23 { 144 } else { 255 };
        }
    }
    // Glyph 3 (`•`): 4x4 bullet at (26, 2)
    for y in 2..6 {
        for x in 26..30 {
            bytes[(y * aw + x) as usize] = 230;
        }
    }
    // Glyph 4 (`É`): 8x10 accented glyph at (32, 0)
    for y in 0..10 {
        for x in 32..40 {
            bytes[(y * aw + x) as usize] = if y < 2 { 190 } else { 255 };
        }
    }
    // Glyph 5 (alt fallback for rev 2): 8x8 solid stripe at (40, 0)
    for y in 0..8 {
        for x in 40..48 {
            bytes[(y * aw + x) as usize] = if y % 2 == 0 { 255 } else { 128 };
        }
    }

    let mut cmap = BTreeMap::new();
    cmap.insert('?', 0);
    cmap.insert(' ', 6);
    cmap.insert('i', 1);
    cmap.insert('W', 2);
    cmap.insert('•', 3);
    if revision == 1 {
        cmap.insert('É', 4);
    }

    let i_advance = if wide_i { 10.0 } else { 3.5 };
    let fallback_id = if revision == 1 { 0 } else { 5 };

    GlyphAtlas::new(GlyphAtlasDesc {
        revision,
        width: aw,
        height: ah,
        line_height_px: 12.0,
        baseline_px: 9.0,
        base_scale,
        fallback_glyph_id: fallback_id,
        glyphs: vec![
            GlyphMetrics::from_atlas_rect(0, [0, 0, 6, 8], 7.0, 0.0, 8.0),
            GlyphMetrics::from_atlas_rect(1, [8, 0, 2, 8], i_advance, 0.5, 8.0),
            GlyphMetrics::from_atlas_rect(2, [12, 0, 12, 8], 13.5, 0.0, 8.0),
            GlyphMetrics::from_atlas_rect(3, [26, 2, 4, 4], 6.0, 1.0, 6.0),
            GlyphMetrics::from_atlas_rect(4, [32, 0, 8, 10], 9.0, 0.0, 9.5),
            GlyphMetrics::from_atlas_rect(5, [40, 0, 8, 8], 9.5, 0.0, 8.0),
            GlyphMetrics::space(6, 4.0),
        ],
        cmap,
        bytes,
    })
    .unwrap()
}

fn build_issue_166_hud(width: u32, height: u32, atlas: Option<GlyphAtlas>) -> (UiEngine, NodeId) {
    let mut ui = UiEngine::new(width as f32, height as f32, UiTheme::default()).unwrap();
    ui.set_glyph_atlas(atlas);

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.key = "root".to_string();
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(width as f32);
    root.height = SizeSpec::Fixed(height as f32);
    root.padding = [6.0; 4];
    root.gap = 4.0;
    root.bg = Some([0, 0, 0, 0]);
    let root_id = ui.tree.add_node(None, root).unwrap();

    let mut panel = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    panel.key = "hud_panel".to_string();
    panel.layout = Layout::Column;
    panel.width = SizeSpec::Fixed(116.0);
    panel.padding = [4.0; 4];
    panel.gap = 4.0;
    panel.bg = Some([20, 28, 42, 196]);
    panel.border = Some([180, 210, 240, 220]);
    panel.border_width = 1.0;
    panel.radius = 4.0;
    let panel_id = ui.tree.add_node(Some(root_id), panel).unwrap();

    let mut wrapped = UiNode::new(
        NodeId(0),
        Some(panel_id),
        WidgetKind::Label {
            text: "iiii WWWW • É".to_string(),
            scale: 1,
            wrap: true,
        },
    );
    wrapped.key = "wrapped_lbl".to_string();
    wrapped.fg = Some([246, 238, 216, 255]);
    ui.tree.add_node(Some(panel_id), wrapped).unwrap();

    // Clipped scroll region whose child intentionally overflows horizontally.
    let mut clip = UiNode::new(
        NodeId(0),
        Some(panel_id),
        WidgetKind::Scroll {
            offset_x: 0.0,
            offset_y: 0.0,
            content_w: 220.0,
            content_h: 24.0,
            show_bar: false,
        },
    );
    clip.key = "clip_box".to_string();
    clip.width = SizeSpec::Fixed(52.0);
    clip.height = SizeSpec::Fixed(22.0);
    clip.bg = Some([14, 18, 28, 220]);
    let clip_id = ui.tree.add_node(Some(panel_id), clip).unwrap();

    let mut overflow_lbl = UiNode::new(
        NodeId(0),
        Some(clip_id),
        WidgetKind::Label {
            text: "WWWWWWWW".to_string(),
            scale: 1,
            wrap: false,
        },
    );
    overflow_lbl.key = "overflow_lbl".to_string();
    overflow_lbl.fg = Some([250, 180, 80, 255]);
    ui.tree.add_node(Some(clip_id), overflow_lbl).unwrap();

    // Focusable button whose width tracks `iiii` advance across atlas swaps.
    let mut btn = UiNode::new(
        NodeId(0),
        Some(panel_id),
        WidgetKind::Button {
            label: "iiii".to_string(),
            scale: 1,
        },
    );
    btn.key = "focus_btn".to_string();
    let btn_id = ui.tree.add_node(Some(panel_id), btn).unwrap();
    ui.focused = Some(btn_id);

    ui.update().unwrap();
    (ui, btn_id)
}

fn build_hdr_scene_frame(tick: u64, camera_x: f32) -> Frame {
    let mut frame = Frame {
        tick,
        camera: Camera {
            eye: Vec3::new(camera_x, 1.3, 3.6),
            target: Vec3::new(0.0, 0.55, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.05,
            far: 80.0,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            dof: DofConfig {
                enabled: true,
                focus_dist: 3.6,
                focus_range: 1.4,
                max_blur_px: 6.0,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let mut floor = Instance::new(
        1,
        "floor",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material {
            albedo: [0.18, 0.22, 0.28, 1.0],
            roughness: 0.7,
            ..Material::default()
        },
    );
    floor.cast_shadow = false;
    frame.instances.push(floor);
    frame.instances.push(Instance::new(
        2,
        "prop",
        Primitive::cube(0.55, 0.55, 0.55),
        Vec3::new(0.2, 0.6, 0.0),
        Material {
            albedo: [0.82, 0.62, 0.32, 1.0],
            metallic: 0.8,
            roughness: 0.25,
            ..Material::default()
        },
    ));
    frame
}

#[test]
fn issue_166_fixture_parity_across_cpu_reference_offscreen_image_and_gpu_overlay_including_warm_swap()
 {
    let (device, queue, summary) = request_headless_device();
    let (w, h) = (192u32, 128u32);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;

    let mut app = App::new();
    app.tick_hz = 60;
    let sim = app.build(&Config::default()).unwrap();
    let sim_hash_before = sim.hash().unwrap();

    let frame_a = build_hdr_scene_frame(1, 0.0);
    let frame_b = build_hdr_scene_frame(2, 0.9);
    let ir_hash_before = frame_a.ir_hash().unwrap();

    let mut renderer = Renderer::from_device(
        device.clone(),
        queue.clone(),
        summary,
        format,
        RenderConfig {
            width: w,
            height: h,
            shadow_size: 256,
            backend: BackendPref::Auto,
        },
    )
    .unwrap();

    let atlas_a = build_proportional_atlas(1, 1.25, false);
    let atlas_b = build_proportional_atlas(2, 1.5, true);
    let (mut ui, btn_id) = build_issue_166_hud(w, h, Some(atlas_a));
    let btn_rect_a = ui.rect_of(btn_id).unwrap();

    // Verify CPU reference rasterization clips cleanly inside the scroll box (x <= 10 + 52 = 62)
    // and never leaks overflowing `WWWWWWWW` ink to the far-right exterior (x >= 140).
    let cpu_ui_a = ui.render_image(w, h, [0, 0, 0, 0]).unwrap();
    let mut ui_nonzero = 0usize;
    let mut far_right_nonzero = 0usize;
    for y in 0..h {
        for x in 0..w {
            let a = cpu_ui_a.rgba[((y * w + x) * 4 + 3) as usize];
            if a > 0 {
                ui_nonzero += 1;
                if x >= 140 {
                    far_right_nonzero += 1;
                }
            }
        }
    }
    assert!(ui_nonzero > 1_000, "expected non-vacuous HUD ink");
    assert_eq!(
        far_right_nonzero, 0,
        "clipped HUD widgets must not leak ink into exterior x>=140"
    );

    // Render base HDR/AgX scene without overlay.
    let (base_tex_a, base_view_a) = make_target(&device, format, w, h, "base-a");
    renderer
        .render_to_view(&frame_a, &base_view_a, w, h)
        .unwrap();
    let base_px_a = readback_rgba8(&device, &queue, &base_tex_a, w, h);
    let base_img_a = RenderedImage::new(w, h, base_px_a.clone()).unwrap();

    // Render GPU overlay on top of the exact same HDR/AgX scene.
    let mut overlay = UiOverlayRenderer::new();
    let (ov_tex_a, ov_view_a) = make_target(&device, format, w, h, "ov-a");
    renderer.render_to_view(&frame_a, &ov_view_a, w, h).unwrap();
    let st_a = overlay
        .render_engine_to_view(&device, &queue, &ov_view_a, format, w, h, &ui)
        .unwrap();
    assert!(st_a.uploaded);
    assert!(st_a.drew_pass);
    assert_eq!((st_a.raster_width, st_a.raster_height), (w, h));
    assert!(st_a.raster_stats.quads_drawn > 0);
    assert!(st_a.raster_stats.pixels_shaded > 0);
    let ov_px_a = readback_rgba8(&device, &queue, &ov_tex_a, w, h);

    // 1) Pure-CPU offscreen `composite_engine_on_image` matches GPU `UiOverlayRenderer` within <=2 LSB,
    //    and pixels outside UI alpha==0 are 100% bit-identical to the un-overlaid 3D scene.
    let cpu_comp_a = composite_engine_on_image(&base_img_a, &ui).unwrap();
    let mut max_diff_a = 0u8;
    let mut exterior_diffs = 0usize;
    let mut interior_diffs_vs_base = 0usize;
    for i in 0..(w * h) as usize {
        let off = i * 4;
        for c in 0..4 {
            max_diff_a = max_diff_a.max(cpu_comp_a.rgba()[off + c].abs_diff(ov_px_a[off + c]));
        }
        if cpu_ui_a.rgba[off + 3] == 0 {
            if ov_px_a[off..off + 4] != base_px_a[off..off + 4] {
                exterior_diffs += 1;
            }
        } else if ov_px_a[off..off + 4] != base_px_a[off..off + 4] {
            interior_diffs_vs_base += 1;
        }
    }
    assert_eq!(exterior_diffs, 0, "exterior pixels must stay bit-identical");
    assert!(
        interior_diffs_vs_base > 800,
        "overlay must visibly composite HUD over HDR scene"
    );
    assert!(
        max_diff_a <= 2,
        "GPU overlay and CPU composite_engine_on_image must agree within 2 LSB, got {max_diff_a}"
    );

    // 2) Moving 3D camera with UNCHANGED UI must hit the upload cache (`uploaded == false`)
    //    while still compositing cleanly over the new 3D frame.
    let (base_tex_b, base_view_b) = make_target(&device, format, w, h, "base-b");
    renderer
        .render_to_view(&frame_b, &base_view_b, w, h)
        .unwrap();
    let base_px_b = readback_rgba8(&device, &queue, &base_tex_b, w, h);
    let base_img_b = RenderedImage::new(w, h, base_px_b.clone()).unwrap();

    let (ov_tex_b, ov_view_b) = make_target(&device, format, w, h, "ov-b");
    renderer.render_to_view(&frame_b, &ov_view_b, w, h).unwrap();
    let st_cached = overlay
        .render_engine_to_view(&device, &queue, &ov_view_b, format, w, h, &ui)
        .unwrap();
    assert!(!st_cached.uploaded, "unchanged UI must skip re-upload");
    assert!(st_cached.drew_pass);
    let ov_px_b = readback_rgba8(&device, &queue, &ov_tex_b, w, h);
    let cpu_comp_b = composite_engine_on_image(&base_img_b, &ui).unwrap();
    let max_diff_b = cpu_comp_b
        .rgba()
        .iter()
        .zip(ov_px_b.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(max_diff_b <= 2, "cached GPU draw mismatch: {max_diff_b}");
    assert_ne!(ov_px_a, ov_px_b, "moving 3D scene must update behind HUD");

    // 3) Warm-cache swap: Atlas A -> Atlas B (wider `i`, missing `É` fallback, base_scale 1.5)
    //    must immediately update button focus bounds, trigger re-upload, and match CPU composite.
    ui.set_glyph_atlas(Some(atlas_b));
    assert!(ui.update().unwrap());
    let btn_rect_b = ui.rect_of(btn_id).unwrap();
    assert!(
        btn_rect_b.w > btn_rect_a.w + 20.0,
        "warm-cache atlas swap must widen focus button bounds: a={} b={}",
        btn_rect_a.w,
        btn_rect_b.w
    );

    let (ov_tex_swap, ov_view_swap) = make_target(&device, format, w, h, "ov-swap-b");
    renderer
        .render_to_view(&frame_a, &ov_view_swap, w, h)
        .unwrap();
    let st_swap = overlay
        .render_engine_to_view(&device, &queue, &ov_view_swap, format, w, h, &ui)
        .unwrap();
    assert!(st_swap.uploaded, "atlas swap must invalidate upload cache");
    assert!(st_swap.drew_pass);
    let ov_px_swap = readback_rgba8(&device, &queue, &ov_tex_swap, w, h);
    let swap_diff_px = ov_px_a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ov_px_swap.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        swap_diff_px > 200,
        "atlas swap must visibly alter composited GPU pixels, got {swap_diff_px}"
    );
    let cpu_comp_swap = composite_engine_on_image(&base_img_a, &ui).unwrap();
    let max_diff_swap = cpu_comp_swap
        .rgba()
        .iter()
        .zip(ov_px_swap.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(max_diff_swap <= 2, "atlas B GPU/CPU drift: {max_diff_swap}");

    // 4) Warm-cache swap back to built-in 5x7 (`None`).
    ui.set_glyph_atlas(None);
    assert!(ui.update().unwrap());
    let (ov_tex_5x7, ov_view_5x7) = make_target(&device, format, w, h, "ov-5x7");
    renderer
        .render_to_view(&frame_a, &ov_view_5x7, w, h)
        .unwrap();
    let st_5x7 = overlay
        .render_engine_to_view(&device, &queue, &ov_view_5x7, format, w, h, &ui)
        .unwrap();
    assert!(st_5x7.uploaded);
    assert!(st_5x7.drew_pass);
    let ov_px_5x7 = readback_rgba8(&device, &queue, &ov_tex_5x7, w, h);
    let cpu_comp_5x7 = composite_engine_on_image(&base_img_a, &ui).unwrap();
    let max_diff_5x7 = cpu_comp_5x7
        .rgba()
        .iter()
        .zip(ov_px_5x7.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff_5x7 <= 2,
        "5x7 fallback GPU/CPU drift: {max_diff_5x7}"
    );

    // 5) Simulation, Frame IR, and plain `Renderer::render` remain untouched.
    assert_eq!(sim.hash().unwrap(), sim_hash_before);
    assert_eq!(frame_a.ir_hash().unwrap(), ir_hash_before);
    let offline = renderer.render(&frame_a).unwrap();
    assert_eq!(
        offline.rgba(),
        base_px_a.as_slice(),
        "offline Renderer::render must exclude UI overlays"
    );
}

#[test]
fn resize_odd_dimensions_and_display_list_viewport_scaling_have_zero_dark_halo() {
    let (device, queue, _summary) = request_headless_device();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;

    // 1) Odd/non-64-aligned narrow resized window (`137x211`) in TargetPixels mode.
    let (narrow_w, narrow_h) = (137u32, 211u32);
    let atlas = build_proportional_atlas(1, 1.25, false);
    let (ui, _) = build_issue_166_hud(narrow_w, narrow_h, Some(atlas));

    let (tex_n, view_n) = make_target(&device, format, narrow_w, narrow_h, "narrow-target");
    clear_target(
        &device,
        &queue,
        &view_n,
        wgpu::Color {
            r: 0.2,
            g: 0.25,
            b: 0.35,
            a: 1.0,
        },
    );
    let base_narrow = RenderedImage::new(
        narrow_w,
        narrow_h,
        readback_rgba8(&device, &queue, &tex_n, narrow_w, narrow_h),
    )
    .unwrap();

    let mut overlay = UiOverlayRenderer::new();
    let st_n = overlay
        .render_engine_to_view(&device, &queue, &view_n, format, narrow_w, narrow_h, &ui)
        .unwrap();
    assert!(st_n.uploaded);
    assert!(st_n.drew_pass);
    let gpu_narrow = readback_rgba8(&device, &queue, &tex_n, narrow_w, narrow_h);
    let cpu_narrow = composite_engine_on_image(&base_narrow, &ui).unwrap();
    let narrow_diff = cpu_narrow
        .rgba()
        .iter()
        .zip(gpu_narrow.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        narrow_diff <= 2,
        "narrow 137x211 GPU/CPU parity drift: {narrow_diff}"
    );

    // 2) DisplayListViewport scaling (64x32 UI scaled 3x -> 192x96) under BOTH Nearest and Linear.
    //    Place a pure white [255,255,255,255] left-half rect next to transparent [0,0,0,0] right
    //    half over a solid pure-white background: with premultiplied 4-tap Linear filtering, EVERY
    //    pixel (including the x=95..96 seam!) must stay pure white (255), proving ZERO dark halo!
    let mut dl = UiDisplayList::with_preallocated_capacity();
    dl.clear(64.0, 32.0);
    dl.push_quad(
        UiRect::new(0.0, 0.0, 64.0, 32.0),
        TextureRef::None,
        UiQuad {
            rect: UiRect::new(0.0, 0.0, 32.0, 32.0),
            uv: [0.0; 4],
            fill: [255, 255, 255, 255],
            border: [0; 4],
            border_width: 0.0,
            corner_radius: 0.0,
            param0: 0.0,
            param1: 0.0,
            param2: 0.0,
            kind: QuadKind::Rect,
            node: NodeId(0),
        },
    )
    .unwrap();
    let assets = UiAssets::default();

    for filter in [UiOverlayFilter::Nearest, UiOverlayFilter::Linear] {
        let cfg = UiOverlayConfig {
            filter,
            sizing: UiOverlaySizing::DisplayListViewport,
        };
        overlay.set_config(cfg);

        let (tw, th) = (192u32, 96u32);
        let (tex_w, view_w) = make_target(&device, format, tw, th, "white-seam");
        clear_target(&device, &queue, &view_w, wgpu::Color::WHITE);
        let st = overlay
            .render_to_view(&device, &queue, &view_w, format, tw, th, &dl, &assets, None)
            .unwrap();
        assert_eq!((st.raster_width, st.raster_height), (64, 32));
        assert!(st.drew_pass);
        let px_white = readback_rgba8(&device, &queue, &tex_w, tw, th);
        let min_rgb = px_white
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .min()
            .unwrap();
        assert!(
            min_rgb >= 253,
            "white UI edge over white background must never create a dark halo under {filter:?}, got min RGB={min_rgb}"
        );

        // Also check scaled parity over a contrasting dark blue background!
        let (tex_c, view_c) = make_target(&device, format, tw, th, "dark-seam");
        clear_target(
            &device,
            &queue,
            &view_c,
            wgpu::Color {
                r: 0.04,
                g: 0.08,
                b: 0.22,
                a: 1.0,
            },
        );
        let base_dark =
            RenderedImage::new(tw, th, readback_rgba8(&device, &queue, &tex_c, tw, th)).unwrap();
        overlay
            .render_to_view(&device, &queue, &view_c, format, tw, th, &dl, &assets, None)
            .unwrap();
        let gpu_dark = readback_rgba8(&device, &queue, &tex_c, tw, th);
        let cpu_dark =
            composite_ui_on_image_with_config(&base_dark, &dl, &assets, None, cfg).unwrap();
        let diff = cpu_dark
            .rgba()
            .iter()
            .zip(gpu_dark.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            diff <= 2,
            "DisplayListViewport {filter:?} GPU/CPU parity drift: {diff}"
        );
        if filter == UiOverlayFilter::Linear {
            // Confirm Linear actually produces smooth intermediate seam pixels (x=95 or x=96)
            // between white (255) and dark blue (~58).
            let seam_r_left = gpu_dark[((48 * tw + 95) * 4) as usize];
            let seam_r_right = gpu_dark[((48 * tw + 96) * 4) as usize];
            assert!(
                (seam_r_left > 70 && seam_r_left < 250)
                    || (seam_r_right > 70 && seam_r_right < 250),
                "Linear filter should smooth seam pixels: left={seam_r_left} right={seam_r_right}"
            );
        }
    }
}

#[test]
fn cache_invalidates_on_in_place_canvas_image_edits_empty_dl_and_device_reset() {
    let (device1, queue1, _summary1) = request_headless_device();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (w, h) = (64u32, 64u32);

    let mut ui = UiEngine::new(w as f32, h as f32, UiTheme::default()).unwrap();
    let mut canvas = UiCanvasBuf::new(16, 16).unwrap();
    canvas.fill([240, 30, 30, 255]);
    ui.assets.register_canvas(1, canvas).unwrap();
    let img_buf = UiImageBuf::new(16, 16, [30, 220, 40, 255].repeat(16 * 16)).unwrap();
    ui.assets.register_image(2, img_buf).unwrap();

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.layout = Layout::Row;
    root.width = SizeSpec::Fixed(64.0);
    root.height = SizeSpec::Fixed(64.0);
    root.bg = Some([0, 0, 0, 0]);
    let root_id = ui.tree.add_node(None, root).unwrap();

    let mut cnode = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Canvas {
            id: 1,
            width: 16,
            height: 16,
        },
    );
    cnode.width = SizeSpec::Fixed(24.0);
    cnode.height = SizeSpec::Fixed(24.0);
    ui.tree.add_node(Some(root_id), cnode).unwrap();

    let mut inode = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Image {
            id: 2,
            width: 16,
            height: 16,
        },
    );
    inode.width = SizeSpec::Fixed(24.0);
    inode.height = SizeSpec::Fixed(24.0);
    ui.tree.add_node(Some(root_id), inode).unwrap();
    ui.update().unwrap();

    let (tex, view) = make_target(&device1, format, w, h, "cache-target");
    let mut overlay = UiOverlayRenderer::new();

    // Draw 1: initial upload.
    clear_target(&device1, &queue1, &view, wgpu::Color::BLACK);
    let st1 = overlay
        .render_engine_to_view(&device1, &queue1, &view, format, w, h, &ui)
        .unwrap();
    assert!(st1.uploaded && st1.drew_pass);
    let px1 = readback_rgba8(&device1, &queue1, &tex, w, h);

    // Draw 2: unchanged -> cache hit.
    clear_target(&device1, &queue1, &view, wgpu::Color::BLACK);
    let st2 = overlay
        .render_engine_to_view(&device1, &queue1, &view, format, w, h, &ui)
        .unwrap();
    assert!(!st2.uploaded && st2.drew_pass);
    assert_eq!(readback_rgba8(&device1, &queue1, &tex, w, h), px1);

    // Draw 3: mutate canvas bytes DIRECTLY in place (even without bumping generation or rebuilding DL!)
    for chunk in ui
        .assets
        .canvases
        .get_mut(&1)
        .unwrap()
        .rgba
        .as_chunks_mut::<4>()
        .0
    {
        *chunk = [30, 80, 245, 255];
    }
    clear_target(&device1, &queue1, &view, wgpu::Color::BLACK);
    let st3 = overlay
        .render_engine_to_view(&device1, &queue1, &view, format, w, h, &ui)
        .unwrap();
    assert!(
        st3.uploaded,
        "in-place canvas pixel edit must invalidate upload cache"
    );
    let px3 = readback_rgba8(&device1, &queue1, &tex, w, h);
    assert_ne!(px3, px1);

    // Draw 4: replace image buffer with same dims and different color.
    ui.assets
        .register_image(
            2,
            UiImageBuf::new(16, 16, [240, 220, 40, 255].repeat(16 * 16)).unwrap(),
        )
        .unwrap();
    clear_target(&device1, &queue1, &view, wgpu::Color::BLACK);
    let st4 = overlay
        .render_engine_to_view(&device1, &queue1, &view, format, w, h, &ui)
        .unwrap();
    assert!(
        st4.uploaded,
        "image replacement must invalidate upload cache"
    );
    let px4 = readback_rgba8(&device1, &queue1, &tex, w, h);
    assert_ne!(px4, px3);

    // Draw 5: empty display list skips GPU pass and preserves target bit-exact.
    let empty_dl = UiDisplayList::default();
    clear_target(&device1, &queue1, &view, wgpu::Color::GREEN);
    let green_before = readback_rgba8(&device1, &queue1, &tex, w, h);
    let st_empty = overlay
        .render_to_view(
            &device1, &queue1, &view, format, w, h, &empty_dl, &ui.assets, None,
        )
        .unwrap();
    assert!(!st_empty.uploaded && !st_empty.drew_pass);
    assert_eq!(readback_rgba8(&device1, &queue1, &tex, w, h), green_before);

    // Draw 6: returning to the previous non-empty UI reuses the cached GPU texture!
    clear_target(&device1, &queue1, &view, wgpu::Color::BLACK);
    let st6 = overlay
        .render_engine_to_view(&device1, &queue1, &view, format, w, h, &ui)
        .unwrap();
    assert!(
        !st6.uploaded && st6.drew_pass,
        "empty display list must not clobber cached texture"
    );
    assert_eq!(readback_rgba8(&device1, &queue1, &tex, w, h), px4);

    // Draw 7: explicit `reset_gpu_cache()` rebuilds cleanly.
    overlay.reset_gpu_cache();
    clear_target(&device1, &queue1, &view, wgpu::Color::BLACK);
    let st7 = overlay
        .render_engine_to_view(&device1, &queue1, &view, format, w, h, &ui)
        .unwrap();
    assert!(st7.uploaded && st7.drew_pass);
    assert_eq!(readback_rgba8(&device1, &queue1, &tex, w, h), px4);

    // Draw 8: reusing the same `UiOverlayRenderer` on a second independent `wgpu::Device`
    //         automatically resets GPU cache without panicking and matches `px4`.
    let (device2, queue2, _summary2) = request_headless_device();
    let (tex2, view2) = make_target(&device2, format, w, h, "device2-target");
    clear_target(&device2, &queue2, &view2, wgpu::Color::BLACK);
    let st8 = overlay
        .render_engine_to_view(&device2, &queue2, &view2, format, w, h, &ui)
        .unwrap();
    assert!(st8.uploaded && st8.drew_pass);
    assert_eq!(readback_rgba8(&device2, &queue2, &tex2, w, h), px4);
}

#[test]
fn negative_validation_rejects_mismatched_font_device_format_assets_and_viewport_loudly() {
    let (device1, queue1, _) = request_headless_device();
    let (device2, queue2, _) = request_headless_device();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (w, h) = (64u32, 48u32);

    let (tex1, view1) = make_target(&device1, format, w, h, "neg-1");
    let (_tex2, view2) = make_target(&device2, format, w, h, "neg-2");
    let atlas_a = build_proportional_atlas(1, 1.0, false);
    let atlas_b = build_proportional_atlas(2, 1.0, true);
    let (ui_a, _) = build_issue_166_hud(w, h, Some(atlas_a.clone()));

    let mut overlay = UiOverlayRenderer::new();
    // Prime warm cache first.
    clear_target(&device1, &queue1, &view1, wgpu::Color::BLACK);
    overlay
        .render_engine_to_view(&device1, &queue1, &view1, format, w, h, &ui_a)
        .unwrap();

    // 1) Mismatched GlyphAtlas (None, wrong revision/hash) must fail loudly with E-UI even on warm cache!
    let err = overlay
        .render_to_view(
            &device1,
            &queue1,
            &view1,
            format,
            w,
            h,
            ui_a.display_list(),
            &ui_a.assets,
            None,
        )
        .unwrap_err();
    assert_eq!(err.code, "E-UI");
    let err = overlay
        .render_to_view(
            &device1,
            &queue1,
            &view1,
            format,
            w,
            h,
            ui_a.display_list(),
            &ui_a.assets,
            Some(&atlas_b),
        )
        .unwrap_err();
    assert_eq!(err.code, "E-UI");

    // Empty display list with mismatched atlas must also fail loudly with E-UI!
    let empty_dl = UiDisplayList::default();
    let err = overlay
        .render_to_view(
            &device1,
            &queue1,
            &view1,
            format,
            w,
            h,
            &empty_dl,
            &ui_a.assets,
            Some(&atlas_a),
        )
        .unwrap_err();
    assert_eq!(err.code, "E-UI");

    // CPU compositor rejects font mismatch identically.
    let dummy_img = RenderedImage::filled(w, h, [0, 0, 0, 255]).unwrap();
    assert_eq!(
        composite_ui_on_image(&dummy_img, ui_a.display_list(), &ui_a.assets, None)
            .unwrap_err()
            .code,
        "E-UI"
    );
    assert_eq!(
        composite_ui_on_image(&dummy_img, &empty_dl, &ui_a.assets, Some(&atlas_a))
            .unwrap_err()
            .code,
        "E-UI"
    );

    // 2) Cross-device queue/view mismatch fails with E-RENDER (never panics).
    assert_eq!(
        overlay
            .render_engine_to_view(&device1, &queue2, &view1, format, w, h, &ui_a)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        overlay
            .render_engine_to_view(&device1, &queue1, &view2, format, w, h, &ui_a)
            .unwrap_err()
            .code,
        "E-RENDER"
    );

    // 3) Unsupported format, format mismatch, dimension mismatch, 0x0, non-RENDER_ATTACHMENT texture.
    assert_eq!(
        overlay
            .render_engine_to_view(
                &device1,
                &queue1,
                &view1,
                wgpu::TextureFormat::Rgba16Float,
                w,
                h,
                &ui_a,
            )
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        overlay
            .render_engine_to_view(
                &device1,
                &queue1,
                &view1,
                wgpu::TextureFormat::Rgba8Unorm,
                w,
                h,
                &ui_a,
            )
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        overlay
            .render_engine_to_view(&device1, &queue1, &view1, format, w + 1, h, &ui_a)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        overlay
            .render_engine_to_view(&device1, &queue1, &view1, format, 0, h, &ui_a)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    let non_rt = device1.create_texture(&wgpu::TextureDescriptor {
        label: Some("non-rt"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let non_rt_view = non_rt.create_view(&wgpu::TextureViewDescriptor::default());
    assert_eq!(
        overlay
            .render_engine_to_view(&device1, &queue1, &non_rt_view, format, w, h, &ui_a)
            .unwrap_err()
            .code,
        "E-RENDER"
    );

    // 4) Manually corrupted UiAssets buffer length fails with E-UI (never panics).
    let mut bad_dl = UiDisplayList::with_preallocated_capacity();
    bad_dl.clear(w as f32, h as f32);
    bad_dl
        .push_quad(
            UiRect::new(0.0, 0.0, 16.0, 16.0),
            TextureRef::Image(7),
            UiQuad {
                rect: UiRect::new(0.0, 0.0, 16.0, 16.0),
                uv: [0.0, 0.0, 1.0, 1.0],
                fill: [255, 255, 255, 255],
                border: [0; 4],
                border_width: 0.0,
                corner_radius: 0.0,
                param0: 0.0,
                param1: 0.0,
                param2: 0.0,
                kind: QuadKind::Image,
                node: NodeId(0),
            },
        )
        .unwrap();
    let mut bad_assets = UiAssets::default();
    bad_assets.images.insert(
        7,
        UiImageBuf {
            width: 8,
            height: 8,
            rgba: vec![255; 12], // Corrupted: expected 256 bytes!
        },
    );
    assert_eq!(
        overlay
            .render_to_view(
                &device1,
                &queue1,
                &view1,
                format,
                w,
                h,
                &bad_dl,
                &bad_assets,
                None
            )
            .unwrap_err()
            .code,
        "E-UI"
    );
    assert_eq!(
        composite_ui_on_image(&dummy_img, &bad_dl, &bad_assets, None)
            .unwrap_err()
            .code,
        "E-UI"
    );

    // 5) Invalid DisplayListViewport sizes fail loudly with E-UI.
    let vp_cfg = UiOverlayConfig {
        filter: UiOverlayFilter::Nearest,
        sizing: UiOverlaySizing::DisplayListViewport,
    };
    overlay.set_config(vp_cfg);
    let mut bad_vp_dl = bad_dl.clone();
    bad_vp_dl.viewport_w = 0.0;
    bad_vp_dl.viewport_h = 0.0;
    let empty_assets = UiAssets::default();
    assert_eq!(
        overlay
            .render_to_view(
                &device1,
                &queue1,
                &view1,
                format,
                w,
                h,
                &bad_vp_dl,
                &empty_assets,
                None
            )
            .unwrap_err()
            .code,
        "E-UI"
    );
    bad_vp_dl.viewport_w = f32::NAN;
    bad_vp_dl.viewport_h = 32.0;
    assert_eq!(
        composite_ui_on_image_with_config(&dummy_img, &bad_vp_dl, &empty_assets, None, vp_cfg)
            .unwrap_err()
            .code,
        "E-UI"
    );
    bad_vp_dl.viewport_w = 5000.0;
    bad_vp_dl.viewport_h = 32.0;
    assert_eq!(
        composite_ui_on_image_with_config(&dummy_img, &bad_vp_dl, &empty_assets, None, vp_cfg)
            .unwrap_err()
            .code,
        "E-UI"
    );

    // 6) Destroyed target texture rejected by native wgpu-core under validation error scope
    //    must return Err("E-RENDER") rather than silently reporting Ok(drew_pass: true).
    overlay.set_config(UiOverlayConfig::default());
    let (destroyed_tex, destroyed_view) = make_target(&device1, format, w, h, "destroyed-target");
    destroyed_tex.destroy();
    let scope = device1.push_error_scope(wgpu::ErrorFilter::Validation);
    let destroyed_err = overlay
        .render_engine_to_view(&device1, &queue1, &destroyed_view, format, w, h, &ui_a)
        .unwrap_err();
    assert_eq!(destroyed_err.code, "E-RENDER");
    let scope_err = pollster::block_on(scope.pop());
    assert!(
        matches!(scope_err, Some(wgpu::Error::Validation { .. })),
        "expected wgpu validation error for destroyed target, got {scope_err:?}"
    );

    // Keep tex1 live until after checks.
    drop(tex1);
}

#[test]
fn all_four_target_formats_match_cpu_blend_spaces_display_free() {
    let (device, queue, _summary) = request_headless_device();
    let (w, h) = (64u32, 48u32);

    let mut dl = UiDisplayList::with_preallocated_capacity();
    dl.clear(w as f32, h as f32);
    // Half-alpha pure white rect: over black -> LinearLight ~188, Encoded ~128.
    dl.push_quad(
        UiRect::new(0.0, 0.0, w as f32, h as f32),
        TextureRef::None,
        UiQuad {
            rect: UiRect::new(4.0, 4.0, 24.0, 24.0),
            uv: [0.0; 4],
            fill: [255, 255, 255, 128],
            border: [0; 4],
            border_width: 0.0,
            corner_radius: 0.0,
            param0: 0.0,
            param1: 0.0,
            param2: 0.0,
            kind: QuadKind::Rect,
            node: NodeId(0),
        },
    )
    .unwrap();
    // Colored translucent panel: over bright sky tests BGRA destination/source swizzle + gamma.
    dl.push_quad(
        UiRect::new(0.0, 0.0, w as f32, h as f32),
        TextureRef::None,
        UiQuad {
            rect: UiRect::new(32.0, 4.0, 24.0, 24.0),
            uv: [0.0; 4],
            fill: [20, 28, 42, 196],
            border: [0; 4],
            border_width: 0.0,
            corner_radius: 0.0,
            param0: 0.0,
            param1: 0.0,
            param2: 0.0,
            kind: QuadKind::Rect,
            node: NodeId(1),
        },
    )
    .unwrap();
    let assets = UiAssets::default();

    let bright_sky = wgpu::Color {
        r: 0.18,
        g: 0.42,
        b: 0.82,
        a: 1.0,
    };

    let mut overlay = UiOverlayRenderer::new();
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        let is_bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let blend_space = if format.has_srgb_suffix() {
            UiOverlayBlendSpace::LinearLight
        } else {
            UiOverlayBlendSpace::Encoded
        };

        for (backdrop_name, clear_color) in [("black", wgpu::Color::BLACK), ("sky", bright_sky)] {
            let (tex, view) = make_target(&device, format, w, h, "fmt-parity");
            clear_target(&device, &queue, &view, clear_color);
            let mut base_px = readback_rgba8(&device, &queue, &tex, w, h);
            if is_bgra {
                for px in base_px.as_chunks_mut::<4>().0 {
                    px.swap(0, 2);
                }
            }
            if backdrop_name == "sky" {
                // Non-vacuously verify unswizzled colored destination (`B > G > R`).
                let sky_px = &base_px[0..4];
                assert!(
                    sky_px[2] > sky_px[1] + 20 && sky_px[1] > sky_px[0] + 20,
                    "expected bright blue sky backdrop (B > G > R) on {format:?}, got {sky_px:?}"
                );
            }
            let base_img = RenderedImage::new(w, h, base_px).unwrap();

            overlay
                .render_to_view(&device, &queue, &view, format, w, h, &dl, &assets, None)
                .unwrap();
            let mut gpu_px = readback_rgba8(&device, &queue, &tex, w, h);
            if is_bgra {
                for px in gpu_px.as_chunks_mut::<4>().0 {
                    px.swap(0, 2);
                }
            }

            let cpu_img = composite_ui_on_image_in_space(
                &base_img,
                &dl,
                &assets,
                None,
                UiOverlayConfig::default(),
                blend_space,
            )
            .unwrap();
            let max_diff = cpu_img
                .rgba()
                .iter()
                .zip(gpu_px.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 2,
                "GPU/CPU mismatch on {format:?} ({backdrop_name}, {blend_space:?}): max_diff={max_diff}"
            );

            if backdrop_name == "black" {
                let sample =
                    &gpu_px[((12 * w + 12) * 4) as usize..((12 * w + 12) * 4 + 4) as usize];
                if format.has_srgb_suffix() {
                    assert!(
                        (186..=190).contains(&sample[0]),
                        "sRGB target white@0.5 over black expected ~188, got {sample:?} ({format:?})"
                    );
                } else {
                    assert!(
                        (126..=130).contains(&sample[0]),
                        "Unorm target white@0.5 over black expected ~128, got {sample:?} ({format:?})"
                    );
                }
            } else {
                // Verify panel 2 over bright sky diverges sharply between LinearLight and Encoded,
                // proving non-vacuous color-space discrimination on colored destinations.
                let alt_space = match blend_space {
                    UiOverlayBlendSpace::LinearLight => UiOverlayBlendSpace::Encoded,
                    UiOverlayBlendSpace::Encoded => UiOverlayBlendSpace::LinearLight,
                };
                let alt_img = composite_ui_on_image_in_space(
                    &base_img,
                    &dl,
                    &assets,
                    None,
                    UiOverlayConfig::default(),
                    alt_space,
                )
                .unwrap();
                let off = ((12 * w + 44) * 4) as usize;
                let sep = (0..3)
                    .map(|c| cpu_img.rgba()[off + c].abs_diff(alt_img.rgba()[off + c]))
                    .max()
                    .unwrap_or(0);
                assert!(
                    sep >= 15,
                    "panel over sky must separate LinearLight vs Encoded by >=15 LSB on {format:?}, got {sep}"
                );
            }
        }
    }
}

#[test]
fn translucent_and_transparent_background_parity_matches_gpu_and_scrim_render() {
    let (device, queue, summary) = request_headless_device();
    let (w, h) = (64u32, 64u32);
    let empty_assets = UiAssets::default();

    // 1) Empty transparent [0, 0, 0, 0] target + straight UI rect [200, 100, 50, 128]:
    //    both GPU and CPU produce matching premultiplied RGB + alpha in LinearLight & Encoded.
    let mut rect_dl = UiDisplayList::with_preallocated_capacity();
    rect_dl.clear(w as f32, h as f32);
    rect_dl
        .push_quad(
            UiRect::new(0.0, 0.0, w as f32, h as f32),
            TextureRef::None,
            UiQuad {
                rect: UiRect::new(0.0, 0.0, 32.0, 64.0),
                uv: [0.0; 4],
                fill: [200, 100, 50, 128],
                border: [0; 4],
                border_width: 0.0,
                corner_radius: 0.0,
                param0: 0.0,
                param1: 0.0,
                param2: 0.0,
                kind: QuadKind::Rect,
                node: NodeId(0),
            },
        )
        .unwrap();

    let mut overlay = UiOverlayRenderer::new();
    for (format, blend_space, expected_rgb) in [
        (
            wgpu::TextureFormat::Rgba8UnormSrgb,
            UiOverlayBlendSpace::LinearLight,
            [147u8, 72, 34, 128],
        ),
        (
            wgpu::TextureFormat::Rgba8Unorm,
            UiOverlayBlendSpace::Encoded,
            [100u8, 50, 25, 128],
        ),
    ] {
        let (tex, view) = make_target(&device, format, w, h, "transp-empty");
        clear_target(&device, &queue, &view, wgpu::Color::TRANSPARENT);
        overlay
            .render_to_view(
                &device,
                &queue,
                &view,
                format,
                w,
                h,
                &rect_dl,
                &empty_assets,
                None,
            )
            .unwrap();
        let gpu_px = readback_rgba8(&device, &queue, &tex, w, h);
        let base_zero = RenderedImage::filled(w, h, [0, 0, 0, 0]).unwrap();
        let cpu_img = composite_ui_on_image_in_space(
            &base_zero,
            &rect_dl,
            &empty_assets,
            None,
            UiOverlayConfig::default(),
            blend_space,
        )
        .unwrap();
        let covered = &cpu_img.rgba()[0..4];
        for c in 0..4 {
            assert!(
                covered[c].abs_diff(expected_rgb[c]) <= 1,
                "{blend_space:?} transparent base covered pixel mismatch ch {c}: got {covered:?}, expected {expected_rgb:?}"
            );
        }
        // Uncovered pixels remain canonical [0, 0, 0, 0].
        assert_eq!(&cpu_img.rgba()[(48 * 4)..(48 * 4 + 4)], &[0, 0, 0, 0]);
        let max_diff = cpu_img
            .rgba()
            .iter()
            .zip(gpu_px.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "transparent base GPU/CPU drift on {format:?}: max_diff={max_diff}"
        );
    }

    // 2) Premultiplied red glass + [0, 0, 0, 128] dark overlay verifies ZERO double-premultiplication
    //    (LinearLight: 188 -> ~137, Encoded: 128 -> ~64, alpha -> ~192).
    let mut black_dl = UiDisplayList::with_preallocated_capacity();
    black_dl.clear(4.0, 4.0);
    black_dl
        .push_quad(
            UiRect::new(0.0, 0.0, 4.0, 4.0),
            TextureRef::None,
            UiQuad {
                rect: UiRect::new(0.0, 0.0, 4.0, 4.0),
                uv: [0.0; 4],
                fill: [0, 0, 0, 128],
                border: [0; 4],
                border_width: 0.0,
                corner_radius: 0.0,
                param0: 0.0,
                param1: 0.0,
                param2: 0.0,
                kind: QuadKind::Rect,
                node: NodeId(0),
            },
        )
        .unwrap();
    let glass_lin = RenderedImage::filled(4, 4, [188, 0, 0, 128]).unwrap();
    let comp_lin = composite_ui_on_image(&glass_lin, &black_dl, &empty_assets, None).unwrap();
    assert!(
        (136..=138).contains(&comp_lin.rgba()[0]) && (191..=192).contains(&comp_lin.rgba()[3]),
        "LinearLight premul red glass over black@0.5 expected [~137, 0, 0, ~192], got {:?}",
        &comp_lin.rgba()[0..4]
    );
    let glass_enc = RenderedImage::filled(4, 4, [128, 0, 0, 128]).unwrap();
    let comp_enc = composite_ui_on_image_in_space(
        &glass_enc,
        &black_dl,
        &empty_assets,
        None,
        UiOverlayConfig::default(),
        UiOverlayBlendSpace::Encoded,
    )
    .unwrap();
    assert!(
        (63..=65).contains(&comp_enc.rgba()[0]) && (191..=192).contains(&comp_enc.rgba()[3]),
        "Encoded premul red glass over black@0.5 expected [~64, 0, 0, ~192], got {:?}",
        &comp_enc.rgba()[0..4]
    );

    // 3) Real `scrim-render` Frame with `transparent_background: true` + 0.5-alpha glass pane
    //    matches GPU `UiOverlayRenderer` vs CPU `composite_engine_on_image_in_space` on BOTH
    //    `Rgba8UnormSrgb` (LinearLight) and `Rgba8Unorm` (Encoded) across RGB AND alpha!
    let mut glass_frame = Frame {
        tick: 1,
        environment: scrim_render::Environment::default().with_transparent_background(true),
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 2.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.05,
            far: 20.0,
        },
        ..Frame::default()
    };
    let mut glass_mat = Material::matte(0.85, 0.15, 0.15, 0.7);
    glass_mat.albedo[3] = 0.5;
    glass_frame.instances.push(Instance::new(
        1,
        "glass",
        Primitive::cube(1.6, 1.6, 0.05),
        Vec3::ZERO,
        glass_mat,
    ));

    let atlas = build_proportional_atlas(1, 1.0, false);
    let (ui, _) = build_issue_166_hud(w, h, Some(atlas));

    for (format, blend_space) in [
        (
            wgpu::TextureFormat::Rgba8UnormSrgb,
            UiOverlayBlendSpace::LinearLight,
        ),
        (
            wgpu::TextureFormat::Rgba8Unorm,
            UiOverlayBlendSpace::Encoded,
        ),
    ] {
        let mut renderer = Renderer::from_device(
            device.clone(),
            queue.clone(),
            summary.clone(),
            format,
            RenderConfig {
                width: w,
                height: h,
                shadow_size: 256,
                backend: BackendPref::Auto,
            },
        )
        .unwrap();

        let (base_tex, base_view) = make_target(&device, format, w, h, "tbg-base");
        renderer
            .render_to_view(&glass_frame, &base_view, w, h)
            .unwrap();
        let base_px = readback_rgba8(&device, &queue, &base_tex, w, h);
        // Sanity check that the glass pane actually produced 0 < alpha < 255 pixels!
        let translucent_count = base_px
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 20 && p[3] < 240)
            .count();
        assert!(
            translucent_count > 400,
            "transparent_background glass frame must contain translucent pixels ({format:?})"
        );

        let (ov_tex, ov_view) = make_target(&device, format, w, h, "tbg-ov");
        renderer
            .render_to_view(&glass_frame, &ov_view, w, h)
            .unwrap();
        overlay
            .render_engine_to_view(&device, &queue, &ov_view, format, w, h, &ui)
            .unwrap();
        let gpu_px = readback_rgba8(&device, &queue, &ov_tex, w, h);

        let base_img = RenderedImage::new(w, h, base_px).unwrap();
        let cpu_img = composite_engine_on_image_in_space(
            &base_img,
            &ui,
            UiOverlayConfig::default(),
            blend_space,
        )
        .unwrap();
        let max_diff = cpu_img
            .rgba()
            .iter()
            .zip(gpu_px.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "transparent_background GPU/CPU RGB+alpha mismatch on {format:?} ({blend_space:?}): max_diff={max_diff}"
        );
    }

    // 4) Sub-LSB-alpha edge under `DisplayListViewport` + `UiOverlayFilter::Linear` over
    //    transparent `[0, 0, 0, 0]` (`2x1` `[255, 255, 255, 1]` next to `[0, 0, 0, 0]` scaled
    //    to `32x8`): LinearLight must match GPU `Rgba8UnormSrgb` hardware output within <=2 LSB
    //    even where linear alpha rounds to 0 while sRGB-encoded RGB is non-zero (~4..6).
    let mut sub_dl = UiDisplayList::with_preallocated_capacity();
    sub_dl.clear(2.0, 1.0);
    sub_dl
        .push_quad(
            UiRect::new(0.0, 0.0, 2.0, 1.0),
            TextureRef::None,
            UiQuad {
                rect: UiRect::new(0.0, 0.0, 1.0, 1.0),
                uv: [0.0; 4],
                fill: [255, 255, 255, 1],
                border: [0; 4],
                border_width: 0.0,
                corner_radius: 0.0,
                param0: 0.0,
                param1: 0.0,
                param2: 0.0,
                kind: QuadKind::Rect,
                node: NodeId(0),
            },
        )
        .unwrap();
    let lin_cfg = UiOverlayConfig {
        filter: UiOverlayFilter::Linear,
        sizing: UiOverlaySizing::DisplayListViewport,
    };
    overlay.set_config(lin_cfg);
    let (sw, sh) = (32u32, 8u32);
    let (sub_tex, sub_view) = make_target(
        &device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        sw,
        sh,
        "sub-lsb-linear",
    );
    clear_target(&device, &queue, &sub_view, wgpu::Color::TRANSPARENT);
    overlay
        .render_to_view(
            &device,
            &queue,
            &sub_view,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            sw,
            sh,
            &sub_dl,
            &empty_assets,
            None,
        )
        .unwrap();
    let sub_gpu = readback_rgba8(&device, &queue, &sub_tex, sw, sh);
    let sub_base = RenderedImage::filled(sw, sh, [0, 0, 0, 0]).unwrap();
    let sub_cpu =
        composite_ui_on_image_with_config(&sub_base, &sub_dl, &empty_assets, None, lin_cfg)
            .unwrap();
    let sub_max_diff = sub_cpu
        .rgba()
        .iter()
        .zip(sub_gpu.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        sub_max_diff <= 2,
        "Linear-filtered sub-LSB alpha edge over transparent target drifted from GPU: max_diff={sub_max_diff}"
    );
    let sub_lsb_nonzero = sub_cpu
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] == 0 && p[0] >= 4)
        .count();
    assert!(
        sub_lsb_nonzero > 0,
        "expected non-vacuous sub-LSB alpha pixels (a==0, r>=4) in LinearLight ramp"
    );
}

#[cfg(feature = "window")]
#[test]
fn desktop_runner_composes_ergonomically_with_ui_overlay_renderer() {
    use scrim_core::Bindings;
    use scrim_platform::{DesktopRunner, PlatformConfig};

    let mut app = App::new();
    app.tick_hz = 60;
    let sim = app.build(&Config::default()).unwrap();
    let ui = UiEngine::new(320.0, 180.0, UiTheme::default()).unwrap();
    let mut overlay = UiOverlayRenderer::new();

    let runner = DesktopRunner::new(
        sim,
        Bindings::default(),
        PlatformConfig::default(),
        Frame::from_sim,
    )
    .with_overlay(move |ctx| {
        overlay.render_engine_overlay(ctx, &ui)?;
        Ok(())
    });
    drop(runner);
}
