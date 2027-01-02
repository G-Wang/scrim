//! Comprehensive verification of opt-in caller-supplied single-channel (`R8`)
//! glyph atlases (`GlyphAtlas`, `GlyphAtlasDesc`, `GlyphMetrics`), proportional
//! wrapping, non-integer scaling, warm-cache invalidation, clipped R8 coverage
//! rasterization, and `SUID` v2 checkpoint validation (`#166`).

#![forbid(unsafe_code)]

use scrim_core::{App, Config, Ctx, Error};
use scrim_ui::{
    BUILTIN_FONT_HASH, BUILTIN_FONT_REVISION, GlyphAtlas, GlyphAtlasDesc, GlyphMetrics, Layout,
    MAX_FONT_ATLAS_BYTES, MAX_FONT_ATLAS_DIM, MAX_FONT_CMAP_ENTRIES, MAX_FONT_GLYPHS,
    MAX_SNAPSHOT_BYTES, NodeId, PLUGIN, QuadKind, SUID_VERSION, SUID_VERSION_FONT, SizeSpec,
    TextWrapCache, TextureRef, UiConfig, UiDisplayList, UiEngine, UiImageBuf, UiNode, UiQaBudgets,
    UiQuad, UiRect, UiStore, UiTheme, WidgetKind, decode_suid, decode_suid_with_font, encode_suid,
    evaluate_qa, rasterize_rgba8, rasterize_rgba8_with_font, src_over_rgba8,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Helper painting a rectangular R8 pattern inside an `aw x ah` single-channel atlas.
fn paint_r8_rect(buf: &mut [u8], aw: u32, rect: [u32; 4], f: impl Fn(u32, u32) -> u8) {
    let [rx, ry, rw, rh] = rect;
    for y in 0..rh {
        for x in 0..rw {
            buf[((ry + y) * aw + (rx + x)) as usize] = f(x, y);
        }
    }
}

/// Builds a synthetic proportional R8 atlas:
/// - `'i'` (id 10): narrow (`advance = 4`, `w = 2`, `h = 10`, `bearing_x = 1`, `bearing_y = 10`)
/// - `'W'` (id 20): wide (`advance = 12`, `w = 11`, `h = 10`, `bearing_x = 0.5`, `bearing_y = 10`)
/// - `'g'` (id 30): descender (`advance = 7`, `w = 6`, `h = 11`, `bearing_x = 0.5`, `bearing_y = 7`)
/// - `'•'` (id 40): distinct bullet glyph (`advance = 6`)
/// - `'É'` (id 50): distinct accented glyph (`advance = 8`)
/// - `'?'` (id 60): distinct question mark (`advance = 7`)
/// - `'<'` (id 70), `'>'` (id 71): arrows (`advance = 6`)
/// - `' '` (id 1): whitespace (`advance = 4`, empty coverage rect)
/// - fallback (id 999): smooth gradient coverage (`advance = 7`, `w = 6`, `h = 8`, `bearing_y = 9`)
fn build_proportional_atlas(revision: u64, base_scale: f32) -> GlyphAtlas {
    let aw = 64u32;
    let ah = 32u32;
    let mut bytes = vec![0u8; (aw * ah) as usize];

    // Pack glyphs with 1 px gutters (plus a deliberately adjacent bright neighbor next to `'i'`
    // at x = 3 so we can verify zero cross-glyph bleed during non-integer bilinear sampling!).
    let rect_i = [1, 1, 2, 10];
    let rect_w = [5, 1, 11, 10];
    let rect_g = [18, 1, 6, 11];
    let rect_bullet = [26, 1, 4, 4];
    let rect_e_acute = [32, 1, 6, 10];
    let rect_qmark = [40, 1, 5, 10];
    let rect_lt = [47, 1, 5, 8];
    let rect_gt = [54, 1, 5, 8];
    let rect_fb = [1, 16, 6, 8];

    // Put a bright 255 sentinel immediately to the right of rect_i (x = 3) while rect_i itself
    // uses intermediate coverage 128 on column 0 and 192 on column 1.
    paint_r8_rect(
        &mut bytes,
        aw,
        rect_i,
        |x, _| if x == 0 { 128 } else { 192 },
    );
    for y in 1..11 {
        bytes[(y * aw + 3) as usize] = 255;
    }
    paint_r8_rect(&mut bytes, aw, rect_w, |x, y| {
        if x == 0 || x == 10 || y == 9 {
            255
        } else {
            160
        }
    });
    paint_r8_rect(&mut bytes, aw, rect_g, |_, y| if y < 7 { 255 } else { 192 });
    paint_r8_rect(&mut bytes, aw, rect_bullet, |_, _| 224);
    paint_r8_rect(
        &mut bytes,
        aw,
        rect_e_acute,
        |_, y| if y < 2 { 200 } else { 255 },
    );
    paint_r8_rect(&mut bytes, aw, rect_qmark, |_, _| 240);
    paint_r8_rect(&mut bytes, aw, rect_lt, |_, _| 255);
    paint_r8_rect(&mut bytes, aw, rect_gt, |_, _| 255);
    paint_r8_rect(&mut bytes, aw, rect_fb, |x, _| (64 + x * 32).min(255) as u8);

    let glyphs = vec![
        GlyphMetrics::space(1, 4.0),
        GlyphMetrics::from_atlas_rect(10, rect_i, 4.0, 1.0, 10.0),
        GlyphMetrics::from_atlas_rect(20, rect_w, 12.0, 0.5, 10.0),
        GlyphMetrics::from_atlas_rect(30, rect_g, 7.0, 0.5, 7.0),
        GlyphMetrics::from_atlas_rect(40, rect_bullet, 6.0, 1.0, 7.0),
        GlyphMetrics::from_atlas_rect(50, rect_e_acute, 8.0, 1.0, 10.0),
        GlyphMetrics::from_atlas_rect(60, rect_qmark, 7.0, 1.0, 10.0),
        GlyphMetrics::from_atlas_rect(70, rect_lt, 6.0, 0.5, 9.0),
        GlyphMetrics::from_atlas_rect(71, rect_gt, 6.0, 0.5, 9.0),
        GlyphMetrics::from_atlas_rect(999, rect_fb, 7.0, 0.5, 9.0),
    ];

    let mut cmap = BTreeMap::new();
    cmap.insert(' ', 1);
    cmap.insert('i', 10);
    cmap.insert('W', 20);
    cmap.insert('g', 30);
    cmap.insert('•', 40);
    cmap.insert('É', 50);
    cmap.insert('?', 60);
    cmap.insert('<', 70);
    cmap.insert('>', 71);

    GlyphAtlas::new(GlyphAtlasDesc {
        width: aw,
        height: ah,
        bytes,
        line_height_px: 14.0,
        baseline_px: 10.0,
        base_scale,
        revision,
        fallback_glyph_id: 999,
        glyphs,
        cmap,
    })
    .expect("valid synthetic proportional atlas")
}

#[test]
fn proportional_advances_unicode_mapping_non_integer_scale_and_clip_agree_between_layout_and_draw()
{
    let atlas_1x = build_proportional_atlas(1, 1.0);
    let atlas_15x = build_proportional_atlas(2, 1.5);

    // Distinct stable glyph IDs for '•', '?', 'É', and explicit fallback for unmapped 'Ω'.
    assert_eq!(atlas_1x.glyph_id('•'), 40);
    assert_eq!(atlas_1x.glyph_id('É'), 50);
    assert_eq!(atlas_1x.glyph_id('?'), 60);
    assert_ne!(atlas_1x.glyph_id('•'), atlas_1x.glyph_id('?'));
    assert_ne!(atlas_1x.glyph_id('É'), atlas_1x.glyph_id('?'));
    assert_eq!(atlas_1x.glyph_id('Ω'), 999);

    // Direct TextWrapCache measurement at integer (1.0) and non-integer (1.5) scales.
    let mut cache = TextWrapCache::with_capacity();
    let (_, lines_i, width_i) = cache
        .wrap_lines_with_font("iiii", 200.0, 1.0, 1.0, true, &atlas_1x)
        .unwrap();
    let (_, lines_w, width_w) = cache
        .wrap_lines_with_font("WWWW", 200.0, 1.0, 1.0, true, &atlas_1x)
        .unwrap();
    assert_eq!(lines_i, 1);
    assert_eq!(lines_w, 1);
    assert_eq!(width_i, 19.0); // 4*4 + 3*1
    assert_eq!(width_w, 51.0); // 4*12 + 3*1
    assert!(width_i < width_w);

    let (_, lines_i15, width_i15) = cache
        .wrap_lines_with_font("iiii", 200.0, 1.5, 1.0, true, &atlas_15x)
        .unwrap();
    let (_, lines_w15, width_w15) = cache
        .wrap_lines_with_font("WWWW", 200.0, 1.5, 1.0, true, &atlas_15x)
        .unwrap();
    assert_eq!(lines_i15, 1);
    assert_eq!(lines_w15, 1);
    assert_eq!(width_i15, 27.0); // 4*6 + 3*1
    assert_eq!(width_w15, 75.0); // 4*18 + 3*1

    // Tight wrap at non-integer scale 1.5: "iiii WWWW g•ÉΩ" inside max_width = 76.0 px.
    // Line 1: "iiii" = 27.0; adding " WWWW" => 27 + 1 + 6 + 1 + 75 = 110 > 76 => wraps!
    // Line 2: "WWWW" = 75.0 <= 76.0 (fits on one line!)
    // Line 3: "g•ÉΩ" = (7+6+8+7)*1.5 + 3*1 = 45.0 <= 76.0
    let mut eng = UiEngine::new(160.0, 120.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(atlas_15x.clone()));

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(160.0);
    root.height = SizeSpec::Fixed(120.0);
    root.padding = [4.0, 4.0, 4.0, 4.0];
    root.gap = 4.0;
    let root_id = eng.add_node(None, root).unwrap();

    let mut lbl = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Label {
            text: "iiii WWWW g•ÉΩ".into(),
            scale: 1,
            wrap: true,
        },
    );
    lbl.key = "wrapped".into();
    lbl.width = SizeSpec::Fixed(76.0);
    lbl.fg = Some([255, 255, 255, 255]);
    let lbl_id = eng.add_node(Some(root_id), lbl).unwrap();

    // Clipped container narrower than "WWWW" at 1.5x (clip width = 30 px < 75 px).
    let mut clip_box = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    clip_box.key = "clip_box".into();
    clip_box.width = SizeSpec::Fixed(30.0);
    clip_box.height = SizeSpec::Fixed(24.0);
    clip_box.clip_children = true;
    let clip_id = eng.add_node(Some(root_id), clip_box).unwrap();

    let mut clipped_lbl = UiNode::new(
        NodeId(0),
        Some(clip_id),
        WidgetKind::Label {
            text: "WWWW".into(),
            scale: 1,
            wrap: false,
        },
    );
    clipped_lbl.key = "clipped_lbl".into();
    clipped_lbl.fg = Some([255, 255, 255, 255]);
    let clipped_lbl_id = eng.add_node(Some(clip_id), clipped_lbl).unwrap();

    assert!(eng.update().unwrap());

    // Verify display list font identity stamping.
    assert_eq!(eng.display_list().font_revision, 2);
    assert_eq!(eng.display_list().font_hash, atlas_15x.content_hash());

    // Check wrapped label height == 3 lines * (14 * 1.5) + 2 * line_gap (3.0) = 69.0 px.
    let lbl_rect = eng.rect_of(lbl_id).unwrap();
    assert_eq!(lbl_rect.w, 76.0);
    assert_eq!(lbl_rect.h, 3.0 * 21.0 + 2.0 * 3.0);

    // Check every emitted glyph quad for `wrapped` lies strictly inside `lbl_rect`
    // and check descender 'g' extends below the line baseline (y_bottom > line_top + 10*1.5)
    // while fitting inside line_height_px * 1.5 = 21.0.
    let wrapped_quads: Vec<&UiQuad> = eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == lbl_id && q.kind == QuadKind::Glyph)
        .collect();
    assert_eq!(wrapped_quads.len(), 12); // 4 'i' + 4 'W' + 'g' + '•' + 'É' + 'Ω'(fallback)
    for q in &wrapped_quads {
        assert!(
            q.rect.right() <= lbl_rect.x + 76.0 + 1e-4,
            "glyph quad right {} exceeded wrap width {}",
            q.rect.right(),
            lbl_rect.x + 76.0
        );
        assert!(
            q.rect.bottom() <= lbl_rect.bottom() + 1e-4,
            "glyph quad bottom {} exceeded label bottom {}",
            q.rect.bottom(),
            lbl_rect.bottom()
        );
        assert_eq!(q.param1, 1.5);
    }
    // Descender 'g' is the 9th glyph (index 8), on line index 2:
    // line_top = lbl_rect.y + 2 * (21.0 + 3.0) = lbl_rect.y + 48.0
    // baseline_y = line_top + 10.0 * 1.5 = line_top + 15.0
    // 'g' has bearing_y = 7.0, h = 11.0 => top = line_top + 4.5, bottom = line_top + 21.0
    let g_quad = wrapped_quads[8];
    let line2_top = lbl_rect.y + 2.0 * (21.0 + 3.0);
    assert!((g_quad.rect.y - (line2_top + 4.5)).abs() < 1e-4);
    assert!((g_quad.rect.bottom() - (line2_top + 21.0)).abs() < 1e-4);
    assert!(g_quad.rect.bottom() > line2_top + 15.0);

    // Rasterize and verify clipped region has ZERO pixels outside clip_box.right() (4 + 30 = 34),
    // while pixels inside clip_box are smoothly lit with non-zero anti-aliased coverage.
    let clear = [0, 0, 0, 255];
    let img = eng.render_image(160, 120, clear).unwrap();
    let clip_rect = eng.rect_of(clip_id).unwrap();
    assert_eq!(clip_rect.w, 30.0);
    let mut inside_lit = 0usize;
    let mut partial_cov = 0usize;
    let mut outside_lit = 0usize;
    for py in (clip_rect.y as u32)..(clip_rect.bottom() as u32) {
        for px in (clip_rect.x as u32)..150 {
            let off = ((py * 160 + px) * 4) as usize;
            let r = img.rgba[off];
            if px < clip_rect.right() as u32 {
                if r > 0 {
                    inside_lit += 1;
                    if r < 255 {
                        partial_cov += 1;
                    }
                }
            } else if r > 0 {
                outside_lit += 1;
            }
        }
    }
    assert!(
        inside_lit > 40,
        "clipped label should render inside clip box"
    );
    assert!(
        partial_cov > 0,
        "R8 coverage rasterizer must produce intermediate anti-aliased coverage values"
    );
    assert_eq!(
        outside_lit, 0,
        "scissor clipping must prevent any glyph pixels past clip_box.right()"
    );
    assert!(
        eng.display_list()
            .quads
            .iter()
            .any(|q| q.node == clipped_lbl_id && q.kind == QuadKind::Glyph)
    );

    // Verify `'i'` has zero cross-glyph bleed from the 255 sentinel at atlas x = 3:
    // Every lit pixel of the first `'i'` quad must have coverage <= 192 (never > 192!).
    let first_i = wrapped_quads[0];
    let mut i_max_r = 0u8;
    let mut i_lit = 0usize;
    for py in (first_i.rect.y.floor() as u32)..(first_i.rect.bottom().ceil() as u32) {
        for px in (first_i.rect.x.floor() as u32)..(first_i.rect.right().ceil() as u32) {
            let r = img.rgba[((py * 160 + px) * 4) as usize];
            if r > 0 {
                i_lit += 1;
                i_max_r = i_max_r.max(r);
            }
        }
    }
    assert!(i_lit > 0, "first 'i' glyph must render pixels");
    assert!(
        i_max_r <= 192,
        "adjacent atlas sentinel (255) leaked into 'i' (max_r={i_max_r} > 192)"
    );
}

#[test]
fn warm_cache_atlas_swap_updates_widths_missing_glyph_fallback_and_focus_bounds() {
    let atlas_a = build_proportional_atlas(1, 1.0);

    // Atlas B: revision 2, much wider 'i' (11 px vs 4 px), drops '•' from cmap (forcing fallback!),
    // wider fallback (14 px), and non-integer base_scale 1.25.
    let mut bytes_b = atlas_a.bytes().to_vec();
    bytes_b[0] = 7; // distinct pixel payload too
    let glyphs_b: Vec<GlyphMetrics> = atlas_a
        .glyphs()
        .iter()
        .map(|e| {
            let mut m = e.metrics;
            if m.id == 10 {
                m.advance_px = 11.0;
                m.width_px = 9.0;
            } else if m.id == 999 {
                m.advance_px = 14.0;
                m.width_px = 12.0;
            }
            m
        })
        .collect();
    let mut cmap_b: BTreeMap<char, u32> = atlas_a.cmap_entries().collect();
    cmap_b.remove(&'•'); // now '•' must resolve to fallback glyph 999!
    let atlas_b = GlyphAtlas::new(GlyphAtlasDesc {
        width: atlas_a.width(),
        height: atlas_a.height(),
        bytes: bytes_b,
        line_height_px: 15.0,
        baseline_px: 11.0,
        base_scale: 1.25,
        revision: 2,
        fallback_glyph_id: 999,
        glyphs: glyphs_b.clone(),
        cmap: cmap_b.clone(),
    })
    .unwrap();

    // Atlas C: intentionally reuses revision = 2 with DIFFERENT metrics ('i' advance = 16) to prove
    // WrapKey::font_hash prevents stale hits even if a caller forgets to bump revision.
    let glyphs_c: Vec<GlyphMetrics> = glyphs_b
        .iter()
        .map(|&m| {
            if m.id == 10 {
                GlyphMetrics {
                    advance_px: 16.0,
                    ..m
                }
            } else {
                m
            }
        })
        .collect();
    let atlas_c = GlyphAtlas::new(GlyphAtlasDesc {
        width: atlas_a.width(),
        height: atlas_a.height(),
        bytes: atlas_a.bytes().to_vec(),
        line_height_px: 15.0,
        baseline_px: 11.0,
        base_scale: 1.25,
        revision: 2,
        fallback_glyph_id: 999,
        glyphs: glyphs_c,
        cmap: cmap_b,
    })
    .unwrap();

    let mut eng = UiEngine::new(320.0, 200.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(atlas_a.clone()));

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(320.0);
    root.height = SizeSpec::Fixed(200.0);
    root.padding = [6.0; 4];
    root.gap = 6.0;
    let root_id = eng.add_node(None, root).unwrap();

    let mut lbl = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Label {
            text: "iiii • Ω".into(),
            scale: 1,
            wrap: true,
        },
    );
    lbl.width = SizeSpec::Fixed(50.0);
    let lbl_id = eng.add_node(Some(root_id), lbl).unwrap();

    let mut btn = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Button {
            label: "iiii •".into(),
            scale: 1,
        },
    );
    btn.action = "ui.go".into();
    let btn_id = eng.add_node(Some(root_id), btn).unwrap();

    let mut choice = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Choice {
            options: vec!["iiii".into(), "WWWW".into()],
            selected: 0,
            scale: 1,
        },
    );
    choice.action = "ui.pick".into();
    let choice_id = eng.add_node(Some(root_id), choice).unwrap();

    eng.set_focus(Some(btn_id)).unwrap();
    assert!(eng.update().unwrap());

    let lbl_rect_a = eng.rect_of(lbl_id).unwrap();
    let btn_rect_a = eng.rect_of(btn_id).unwrap();
    let choice_rect_a = eng.rect_of(choice_id).unwrap();
    let focus_ring_a = eng
        .display_list()
        .quads
        .iter()
        .rev()
        .find(|q| q.node == btn_id && q.kind == QuadKind::Rect && q.fill == [0, 0, 0, 0])
        .copied()
        .expect("focused button emits focus ring rect");
    let bullet_quad_a = eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == btn_id && q.kind == QuadKind::Glyph)
        .nth(4)
        .copied()
        .expect("5th glyph quad is '•'");
    assert_eq!(
        atlas_a
            .glyph_by_slot(bullet_quad_a.param0 as usize)
            .unwrap()
            .metrics
            .id,
        40,
        "under Atlas A, '•' resolves to dedicated glyph id 40"
    );
    let misses_a = eng.wrap_cache_misses();

    // Swap to Atlas B on a WARM cache.
    eng.set_glyph_atlas(Some(atlas_b.clone()));
    assert!(eng.update().unwrap());

    let lbl_rect_b = eng.rect_of(lbl_id).unwrap();
    let btn_rect_b = eng.rect_of(btn_id).unwrap();
    let choice_rect_b = eng.rect_of(choice_id).unwrap();
    let focus_ring_b = eng
        .display_list()
        .quads
        .iter()
        .rev()
        .find(|q| q.node == btn_id && q.kind == QuadKind::Rect && q.fill == [0, 0, 0, 0])
        .copied()
        .expect("focused button emits updated focus ring rect");
    let bullet_quad_b = eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == btn_id && q.kind == QuadKind::Glyph)
        .nth(4)
        .copied()
        .expect("5th glyph quad is '•'");

    assert!(
        eng.wrap_cache_misses() > misses_a,
        "warm cache must miss on new revision"
    );
    assert!(
        lbl_rect_b.h > lbl_rect_a.h,
        "wider Atlas B must wrap label to more lines"
    );
    assert!(
        btn_rect_b.w > btn_rect_a.w + 30.0,
        "focused button width must grow under Atlas B"
    );
    assert!(
        choice_rect_b.w > choice_rect_a.w + 20.0,
        "choice width must grow under Atlas B"
    );
    assert!(
        focus_ring_b.rect.w > focus_ring_a.rect.w + 30.0,
        "focus ring bounds must expand to match new button width"
    );
    assert_eq!(
        atlas_b
            .glyph_by_slot(bullet_quad_b.param0 as usize)
            .unwrap()
            .metrics
            .id,
        999,
        "under Atlas B, unmapped '•' must resolve to fallback glyph id 999"
    );

    // Swap to Atlas C (same revision = 2, different metrics -> content_hash differs).
    let misses_b = eng.wrap_cache_misses();
    eng.set_glyph_atlas(Some(atlas_c));
    assert!(eng.update().unwrap());
    assert!(eng.wrap_cache_misses() > misses_b);
    assert!(eng.rect_of(btn_id).unwrap().w > btn_rect_b.w);

    // Swap back to Atlas A -> warm cache hits Atlas A's retained entry!
    let hits_before = eng.wrap_cache_hits();
    let misses_before = eng.wrap_cache_misses();
    eng.set_glyph_atlas(Some(atlas_a));
    assert!(eng.update().unwrap());
    assert!(eng.wrap_cache_hits() > hits_before);
    assert_eq!(eng.wrap_cache_misses(), misses_before);
    assert_eq!(eng.rect_of(btn_id).unwrap(), btn_rect_a);
}

#[test]
fn rasterizer_exact_coverage_mismatch_errors_and_forged_quad_safety() {
    let atlas = build_proportional_atlas(3, 1.0);
    let other_rev = build_proportional_atlas(4, 1.0);
    let mut eng = UiEngine::new(64.0, 32.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(atlas.clone()));

    let mut lbl = UiNode::new(
        NodeId(0),
        None,
        WidgetKind::Label {
            text: "i".into(),
            scale: 1,
            wrap: false,
        },
    );
    lbl.fg = Some([200, 100, 50, 255]);
    eng.add_node(None, lbl).unwrap();
    eng.update().unwrap();

    let clear = [20, 40, 60, 255];
    let mut rgba = vec![0u8; 64 * 32 * 4];

    // 1. Calling legacy default-5x7 rasterize_rgba8 on an authored display list fails loudly.
    let err =
        rasterize_rgba8(eng.display_list(), 64, 32, clear, &eng.assets, &mut rgba).unwrap_err();
    assert_eq!(err.code, "E-UI");
    assert!(err.message.contains("GlyphAtlas"), "{}", err.message);

    // 2. Passing a mismatched revision or hash fails loudly.
    let err = rasterize_rgba8_with_font(
        eng.display_list(),
        64,
        32,
        clear,
        &eng.assets,
        Some(&other_rev),
        &mut rgba,
    )
    .unwrap_err();
    assert_eq!(err.code, "E-UI");
    assert!(err.message.contains("mismatch"), "{}", err.message);

    // 3. Passing an authored atlas against a default-5x7 display list also fails loudly.
    let mut eng_5x7 = UiEngine::new(64.0, 32.0, UiTheme::default()).unwrap();
    eng_5x7.update().unwrap();
    assert_eq!(eng_5x7.display_list().font_revision, BUILTIN_FONT_REVISION);
    assert_eq!(eng_5x7.display_list().font_hash, BUILTIN_FONT_HASH);
    assert_eq!(
        rasterize_rgba8_with_font(
            eng_5x7.display_list(),
            64,
            32,
            clear,
            &eng_5x7.assets,
            Some(&atlas),
            &mut rgba
        )
        .unwrap_err()
        .code,
        "E-UI"
    );

    // 4. Exact 1:1 coverage check on 'i' (col 0 = 128, col 1 = 192 at x = 1, 2; y = 0..10).
    let stats = eng.rasterize_rgba8(64, 32, clear, &mut rgba).unwrap();
    assert_eq!(stats.pixels_shaded, 20);
    let px_col0 = &rgba[4..8];
    let px_col1 = &rgba[8..12];
    assert_eq!(px_col0, &src_over_rgba8(clear, [200, 100, 50, 128]));
    assert_eq!(px_col1, &src_over_rgba8(clear, [200, 100, 50, 192]));

    // 5. Forged UiQuad with bad param0 (fractional, negative, NaN, out-of-bounds) never panics.
    let mut forged = UiDisplayList::default();
    forged.clear_with_font(64.0, 32.0, atlas.revision(), atlas.content_hash());
    for bad_p0 in [-1.0_f32, 0.5, 9999.0, f32::NAN, f32::INFINITY] {
        forged
            .push_quad(
                UiRect::new(0.0, 0.0, 64.0, 32.0),
                scrim_ui::TextureRef::FontAtlas,
                UiQuad {
                    rect: UiRect::new(0.0, 0.0, 8.0, 8.0),
                    uv: [0.0; 4],
                    fill: [255, 255, 255, 255],
                    border: [0; 4],
                    border_width: 0.0,
                    corner_radius: 0.0,
                    param0: bad_p0,
                    param1: 1.0,
                    param2: 0.0,
                    kind: QuadKind::Glyph,
                    node: NodeId(0),
                },
            )
            .unwrap();
    }
    let fstats =
        rasterize_rgba8_with_font(&forged, 64, 32, clear, &eng.assets, Some(&atlas), &mut rgba)
            .unwrap();
    assert_eq!(fstats.pixels_shaded, 0);
}

#[test]
fn suid_v2_roundtrip_font_hash_validation_tamper_rejection_and_sim_snapshot_parity() {
    let atlas_a = build_proportional_atlas(7, 1.5);
    let atlas_b = build_proportional_atlas(8, 1.5);

    // Default 5x7 still encodes SUID v1 byte-identically.
    let mut eng_5x7 = UiEngine::new(160.0, 100.0, UiTheme::default()).unwrap();
    eng_5x7.update().unwrap();
    let v1_bytes = encode_suid(&eng_5x7).unwrap();
    assert_eq!(
        u32::from_le_bytes(v1_bytes[4..8].try_into().unwrap()),
        SUID_VERSION
    );
    assert_eq!(decode_suid_with_font(&v1_bytes, None).unwrap(), eng_5x7);
    assert_eq!(
        decode_suid_with_font(&v1_bytes, Some(&atlas_a))
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // Authored GlyphAtlas encodes SUID v2 and round-trips identically.
    let mut eng = UiEngine::new(160.0, 100.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(atlas_a.clone()));
    let mut btn = UiNode::new(
        NodeId(0),
        None,
        WidgetKind::Button {
            label: "WWWW • É".into(),
            scale: 1,
        },
    );
    btn.action = "ui.go".into();
    let btn_id = eng.add_node(None, btn).unwrap();
    eng.set_focus(Some(btn_id)).unwrap();
    eng.update().unwrap();

    let v2_bytes = encode_suid(&eng).unwrap();
    assert_eq!(
        u32::from_le_bytes(v2_bytes[4..8].try_into().unwrap()),
        SUID_VERSION_FONT
    );

    let decoded = decode_suid(&v2_bytes).unwrap();
    assert_eq!(decoded, eng);
    assert_eq!(decoded.rect_of(btn_id), eng.rect_of(btn_id));
    assert_eq!(
        decoded.render_image(160, 100, [0, 0, 0, 255]).unwrap(),
        eng.render_image(160, 100, [0, 0, 0, 255]).unwrap()
    );

    // Explicit decode_suid_with_font validation catches all mismatches loudly.
    assert_eq!(
        decode_suid_with_font(&v2_bytes, Some(&atlas_a)).unwrap(),
        eng
    );
    assert_eq!(
        decode_suid_with_font(&v2_bytes, None).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(
        decode_suid_with_font(&v2_bytes, Some(&atlas_b))
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // Tampering any R8 byte in the tail triggers content_hash mismatch (`E-SNAPSHOT`).
    let mut tampered = v2_bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    let err = decode_suid(&tampered).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(
        err.message.contains("content_hash mismatch"),
        "{}",
        err.message
    );

    // Truncating or appending trailing byte fails cleanly.
    assert_eq!(
        decode_suid(&v2_bytes[..v2_bytes.len() - 1])
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    let mut extra = v2_bytes.clone();
    extra.push(0);
    assert_eq!(decode_suid(&extra).unwrap_err().code, "E-SNAPSHOT");

    // Full Sim + PLUGIN snapshot/restore parity + ui::describe font metadata + ui::script rollback.
    fn init_sim_font_ui(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut store = ctx.opaque_mut::<UiStore>()?;
        let eng = store.engine_mut();
        eng.set_glyph_atlas(Some(build_proportional_atlas(7, 1.5)));
        let mut r = UiNode::new(NodeId(0), None, WidgetKind::Box);
        r.width = SizeSpec::Fixed(240.0);
        r.height = SizeSpec::Fixed(120.0);
        r.bg = Some(eng.theme.palette.surface);
        let rid = eng.add_node(None, r)?;
        let mut b = UiNode::new(
            NodeId(0),
            Some(rid),
            WidgetKind::Button {
                label: "WWWW".into(),
                scale: 1,
            },
        );
        b.key = "btn".into();
        b.action = "ui.ok".into();
        eng.add_node(Some(rid), b)?;
        Ok(())
    }

    let mut app = App::new();
    app.plugin(&PLUGIN);
    app.system("test::init_font_ui", init_sim_font_ui)
        .writes_opaque::<UiStore>();
    app.schedule(r#"startup = ["test::init_font_ui"]"#).unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    {
        let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
        cfg.viewport_w = 240.0;
        cfg.viewport_h = 120.0;
    }
    sim.step().unwrap();
    let desc = (scrim_ui::METHODS[0].f)(&mut sim, &json!({})).unwrap();
    assert_eq!(desc["font"]["kind"], "glyph_atlas");
    assert_eq!(desc["font"]["revision"], 7);
    assert_eq!(desc["font"]["base_scale"], 1.5);

    let snap = sim.try_snapshot().unwrap();
    let h1 = sim.hash().unwrap();
    sim.step().unwrap();
    let h2 = sim.hash().unwrap();
    sim.restore(&snap).unwrap();
    assert_eq!(sim.hash().unwrap(), h1);
    sim.step().unwrap();
    assert_eq!(sim.hash().unwrap(), h2);

    // Failed ui::script rolls back cleanly without losing the authored GlyphAtlas!
    assert!(
        (scrim_ui::METHODS[2].f)(
            &mut sim,
            &json!({ "ops": [{ "op": "focus_node", "node": 9999 }] })
        )
        .is_err()
    );
    let desc_after_rb = (scrim_ui::METHODS[0].f)(&mut sim, &json!({})).unwrap();
    assert_eq!(desc_after_rb["font"]["revision"], 7);

    // Adversarial SUID v2 wire-format checks on an empty-tree engine carrying an authored atlas:
    // the v1 empty-tree prefix length equals `encode_suid(&eng_5x7).len()`, so the font section
    // starts immediately at `font_off = v1_bytes.len()`.
    let mut empty_v2 = UiEngine::new(160.0, 100.0, UiTheme::default()).unwrap();
    empty_v2.set_glyph_atlas(Some(atlas_a.clone()));
    let empty_v2_bytes = encode_suid(&empty_v2).unwrap();
    let font_off = v1_bytes.len();
    assert_eq!(
        u64::from_le_bytes(empty_v2_bytes[font_off..font_off + 8].try_into().unwrap()),
        7
    );

    // Forged revision == 0
    let mut bad_rev = empty_v2_bytes.clone();
    bad_rev[font_off..font_off + 8].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(decode_suid(&bad_rev).unwrap_err().code, "E-SNAPSHOT");

    // Forged -0.0 in font.baseline_px (offset: rev 8 + hash 8 + w 4 + h 4 + line_h 4 = +28)
    let mut neg_zero_base = empty_v2_bytes.clone();
    neg_zero_base[font_off + 28..font_off + 32].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    assert_eq!(decode_suid(&neg_zero_base).unwrap_err().code, "E-SNAPSHOT");

    // Forged DoS glyph_count = 16_000 (offset: +40)
    let mut dos_glyphs = empty_v2_bytes.clone();
    dos_glyphs[font_off + 40..font_off + 44].copy_from_slice(&16_000u32.to_le_bytes());
    assert_eq!(decode_suid(&dos_glyphs).unwrap_err().code, "E-SNAPSHOT");

    // Forged unsorted glyph IDs (swap glyph 0 id=1 and glyph 1 id=10 -> 10 before 1)
    let mut unsorted_gid = empty_v2_bytes.clone();
    unsorted_gid[font_off + 44..font_off + 48].copy_from_slice(&10u32.to_le_bytes());
    unsorted_gid[font_off + 84..font_off + 88].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(decode_suid(&unsorted_gid).unwrap_err().code, "E-SNAPSHOT");

    // Forged invalid Unicode scalar (0xD800 surrogate) in cmap
    let cmap_off = font_off + 44 + atlas_a.glyphs().len() * 40;
    let mut bad_cp = empty_v2_bytes.clone();
    bad_cp[cmap_off + 4..cmap_off + 8].copy_from_slice(&0xD800u32.to_le_bytes());
    assert_eq!(decode_suid(&bad_cp).unwrap_err().code, "E-SNAPSHOT");

    // Forged DoS cmap_count = 60_000
    let mut dos_cmap = empty_v2_bytes.clone();
    dos_cmap[cmap_off..cmap_off + 4].copy_from_slice(&60_000u32.to_le_bytes());
    assert_eq!(decode_suid(&dos_cmap).unwrap_err().code, "E-SNAPSHOT");
}

#[test]
fn glyph_atlas_validation_and_canonical_hash_invariants() {
    let base_desc = || {
        let mut cmap = BTreeMap::new();
        cmap.insert('a', 2);
        cmap.insert('b', 1);
        GlyphAtlasDesc {
            width: 8,
            height: 8,
            bytes: vec![255; 64],
            line_height_px: 10.0,
            baseline_px: 8.0,
            base_scale: 1.0,
            revision: 1,
            fallback_glyph_id: 1,
            glyphs: vec![
                GlyphMetrics::from_atlas_rect(2, [0, 0, 4, 4], 5.0, 0.0, 4.0),
                GlyphMetrics::from_atlas_rect(1, [4, 0, 4, 4], 6.0, 0.0, 4.0),
            ],
            cmap,
        }
    };

    // Order-independent & -0.0-canonical content hash.
    let a = GlyphAtlas::new(base_desc()).unwrap();
    let mut d_rev = base_desc();
    d_rev.glyphs.reverse();
    d_rev.baseline_px = -0.0;
    d_rev.glyphs[0].bearing_x_px = -0.0;
    let b = GlyphAtlas::new(d_rev).unwrap();
    assert_eq!(a.glyphs()[0].metrics.id, 1);
    assert_eq!(a.glyphs()[1].metrics.id, 2);
    assert_eq!(b.baseline_px().to_bits(), 0.0_f32.to_bits());
    assert_eq!(
        b.glyphs()[0].metrics.bearing_x_px.to_bits(),
        0.0_f32.to_bits()
    );
    let mut d_same = base_desc();
    d_same.glyphs.reverse();
    d_same.revision = 99;
    assert_eq!(
        GlyphAtlas::new(d_same).unwrap().content_hash(),
        a.content_hash(),
        "content_hash must be independent of input glyph order and revision"
    );

    // Rejections (negative boundary suite).
    let expect_err = |f: fn(&mut GlyphAtlasDesc), substr: &str| {
        let mut d = base_desc();
        f(&mut d);
        let err = GlyphAtlas::new(d).unwrap_err();
        assert_eq!(err.code, "E-UI");
        assert!(
            err.message.contains(substr),
            "expected `{substr}` in `{}`",
            err.message
        );
    };

    expect_err(|d| d.revision = 0, "revision");
    expect_err(|d| d.width = 0, "dimensions");
    expect_err(|d| d.width = MAX_FONT_ATLAS_DIM + 1, "dimensions");
    expect_err(
        |d| {
            d.width = 2048;
            d.height = (MAX_FONT_ATLAS_BYTES / 2048) as u32 + 1;
        },
        "MAX_FONT_ATLAS_BYTES",
    );
    expect_err(
        |d| {
            d.bytes.pop();
        },
        "bytes length",
    );
    expect_err(|d| d.line_height_px = 0.0, "line_height_px");
    expect_err(|d| d.line_height_px = f32::NAN, "line_height_px");
    expect_err(|d| d.baseline_px = -1.0, "baseline_px");
    expect_err(|d| d.baseline_px = 11.0, "baseline_px");
    expect_err(|d| d.base_scale = 0.0, "base_scale");
    expect_err(|d| d.base_scale = 17.0, "base_scale");
    expect_err(|d| d.glyphs.clear(), "glyph count");
    expect_err(|d| d.glyphs[0].id = 1, "duplicate glyph id");
    expect_err(|d| d.fallback_glyph_id = 42, "fallback_glyph_id");
    expect_err(
        |d| {
            d.cmap.insert('z', 999);
        },
        "unknown glyph id",
    );
    expect_err(|d| d.glyphs[0].atlas_rect = [6, 0, 4, 4], "exceeds atlas");
    expect_err(|d| d.glyphs[0].atlas_rect = [u32::MAX, 0, 1, 1], "overflow");
    expect_err(
        |d| d.glyphs[0].atlas_rect = [0, 0, 0, 4],
        "empty atlas_rect",
    );
    expect_err(|d| d.glyphs[0].advance_px = -1.0, "advance_px");
    expect_err(|d| d.glyphs[0].bearing_x_px = f32::INFINITY, "bearing_x_px");

    // wrap_lines_with_font rejects bad scale / letter_gap_px cleanly.
    let mut cache = TextWrapCache::with_capacity();
    assert_eq!(
        cache
            .wrap_lines_with_font("a", 50.0, 0.0, 1.0, true, &a)
            .unwrap_err()
            .code,
        "E-UI"
    );
    assert_eq!(
        cache
            .wrap_lines_with_font("a", 50.0, f32::NAN, 1.0, true, &a)
            .unwrap_err()
            .code,
        "E-UI"
    );
    assert_eq!(
        cache
            .wrap_lines_with_font("a", 50.0, 1.0, -0.5, true, &a)
            .unwrap_err()
            .code,
        "E-UI"
    );
}

#[test]
fn pass1_p0_max_budget_suid_v2_roundtrips_via_ui_store_without_panic() {
    // Reproduces the exact Pass-1 P0 combined budget ceiling:
    // 3 * (1024x2048 RGBA8 = 8 MiB) images + 256 * 16 KiB labels + 3,840 * Choice(64 empty)
    // + max-budget GlyphAtlas (1024x2048 R8 = 2 MiB, 16,384 glyphs, 65,536 cmap entries).
    let mut eng = UiEngine::new(320.0, 200.0, UiTheme::default()).unwrap();

    for id in 0..3u32 {
        let img = UiImageBuf::new(1024, 2048, vec![0u8; 1024 * 2048 * 4]).unwrap();
        eng.register_image(id, img).unwrap();
    }

    let big_text = "x".repeat(16 * 1024);
    for _ in 0..256 {
        let mut lbl = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: big_text.clone(),
                scale: 1,
                wrap: false,
            },
        );
        lbl.visible = false;
        eng.add_node(None, lbl).unwrap();
    }
    let empty_opts = vec![String::new(); 64];
    for _ in 0..3_840 {
        let ch = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Choice {
                options: empty_opts.clone(),
                selected: 0,
                scale: 1,
            },
        );
        eng.add_node(None, ch).unwrap();
    }

    let glyphs: Vec<GlyphMetrics> = (0..MAX_FONT_GLYPHS as u32)
        .map(|id| GlyphMetrics::from_atlas_rect(id, [0, 0, 1, 1], 1.0, 0.0, 1.0))
        .collect();
    let mut cmap = BTreeMap::new();
    let mut cp = 0x20u32;
    while cmap.len() < MAX_FONT_CMAP_ENTRIES {
        if let Some(ch) = char::from_u32(cp) {
            cmap.insert(ch, (cmap.len() as u32) % (MAX_FONT_GLYPHS as u32));
        }
        cp += 1;
    }
    let max_atlas = GlyphAtlas::new(GlyphAtlasDesc {
        width: 1024,
        height: 2048,
        bytes: vec![200u8; MAX_FONT_ATLAS_BYTES],
        line_height_px: 12.0,
        baseline_px: 10.0,
        base_scale: 1.0,
        revision: 42,
        fallback_glyph_id: 0,
        glyphs,
        cmap,
    })
    .unwrap();
    eng.set_glyph_atlas(Some(max_atlas.clone()));

    let store = UiStore::new(eng);
    let bytes = store.to_bytes();
    assert!(
        bytes.len() <= MAX_SNAPSHOT_BYTES,
        "max-budget SUID v2 ({}) exceeded MAX_SNAPSHOT_BYTES ({MAX_SNAPSHOT_BYTES})",
        bytes.len()
    );
    let restored = UiStore::from_bytes(&bytes).unwrap();
    assert_eq!(restored.engine().font_revision(), 42);
    assert_eq!(restored.engine().font_hash(), max_atlas.content_hash());
    assert_eq!(restored.engine().tree.len(), 256 + 3_840);
}

#[test]
fn pass1_p1_qa_contrast_effective_height_and_glyph_ink_clip_bounds_audit() {
    // P1 #2: W-UI-CONTRAST evaluates effective rendered line height (line_height_px * scale * base_scale)
    // against large_scale_threshold * 7.0 px (21.0 px default).
    // fg=[100,100,100,255] on bg=[0,0,0,255] has WCAG contrast ~3.55:1 (passes 3.0 large, fails 4.5 normal).
    let make_contrast_eng = |base_scale: f32, widget_scale: u8| {
        let mut eng = UiEngine::new(160.0, 120.0, UiTheme::default()).unwrap();
        let atlas = build_proportional_atlas(10, base_scale);
        eng.set_glyph_atlas(Some(atlas));
        let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root.width = SizeSpec::Fixed(160.0);
        root.height = SizeSpec::Fixed(120.0);
        root.bg = Some([0, 0, 0, 255]);
        let rid = eng.add_node(None, root).unwrap();
        let mut lbl = UiNode::new(
            NodeId(0),
            Some(rid),
            WidgetKind::Label {
                text: "iiii".into(),
                scale: widget_scale,
                wrap: false,
            },
        );
        lbl.fg = Some([100, 100, 100, 255]);
        eng.add_node(Some(rid), lbl).unwrap();
        eng.update().unwrap();
        evaluate_qa(&eng, UiQaBudgets::default())
    };

    // base_scale=0.25, scale=4 -> eff_h = 14 * 4 * 0.25 = 14.0 px < 21.0 px -> normal 4.5:1 threshold -> FAILS!
    let qa_small = make_contrast_eng(0.25, 4);
    assert_eq!(qa_small.low_contrast_count, 1);
    assert!(qa_small.warnings.iter().any(|w| w.code == "W-UI-CONTRAST"));

    // base_scale=2.0, scale=1 -> eff_h = 14 * 1 * 2.0 = 28.0 px >= 21.0 px -> large 3.0:1 threshold -> PASSES!
    let qa_large = make_contrast_eng(2.0, 1);
    assert_eq!(qa_large.low_contrast_count, 0);

    // P1 #3: Negative bearing_x_px and descender overhang past line_height_px surface under
    // W-UI-CLIP and W-UI-BOUNDS instead of clipping silently.
    let mut cmap = BTreeMap::new();
    cmap.insert('j', 1);
    cmap.insert('g', 2);
    let overhang_atlas = GlyphAtlas::new(GlyphAtlasDesc {
        width: 16,
        height: 16,
        bytes: vec![255u8; 256],
        line_height_px: 13.0,
        baseline_px: 10.0,
        base_scale: 1.5,
        revision: 11,
        fallback_glyph_id: 1,
        glyphs: vec![
            // 'j' overhangs 4 px to the LEFT (x = -6.0 at 1.5x)
            GlyphMetrics::from_atlas_rect(1, [0, 0, 8, 10], 6.0, -4.0, 10.0),
            // 'g' extends down to baseline - 7 + 11 = 14.0 > line_height_px (13.0)
            GlyphMetrics::from_atlas_rect(2, [0, 0, 6, 11], 7.0, 0.5, 7.0),
        ],
        cmap,
    })
    .unwrap();

    let mut eng = UiEngine::new(160.0, 120.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(overhang_atlas));
    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.layout = Layout::Column;
    root.clip_children = true;
    root.bg = Some([0, 0, 0, 255]);
    let rid = eng.add_node(None, root).unwrap();
    let mut lbl = UiNode::new(
        NodeId(0),
        Some(rid),
        WidgetKind::Label {
            text: "jg".into(),
            scale: 1,
            wrap: false,
        },
    );
    lbl.fg = Some([255, 255, 255, 255]);
    eng.add_node(Some(rid), lbl).unwrap();
    eng.update().unwrap();

    let qa_over = evaluate_qa(&eng, UiQaBudgets::default());
    assert!(
        qa_over.out_of_bounds_count >= 1,
        "negative bearing_x_px extending left of viewport x=0 must emit W-UI-BOUNDS"
    );
    assert!(
        qa_over.clip_count >= 1,
        "glyph ink overflowing em-box / clip container must emit W-UI-CLIP"
    );
}

#[test]
fn pass1_p1_batch_texture_guard_and_p2_edge_cases() {
    let atlas = build_proportional_atlas(20, 1.0);
    let mut eng = UiEngine::new(80.0, 40.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(atlas.clone()));

    let mut rgba = vec![0u8; 80 * 40 * 4];
    let clear = [10, 20, 30, 255];

    // P1 #4: QuadKind::Glyph inside a non-FontAtlas batch must draw 0 pixels (CPU/GPU parity).
    for wrong_tex in [
        TextureRef::None,
        TextureRef::Image(1),
        TextureRef::Canvas(2),
    ] {
        let mut dl = UiDisplayList::default();
        dl.clear_with_font(80.0, 40.0, atlas.revision(), atlas.content_hash());
        dl.push_quad(
            UiRect::new(0.0, 0.0, 80.0, 40.0),
            wrong_tex,
            UiQuad {
                rect: UiRect::new(4.0, 4.0, 10.0, 10.0),
                uv: atlas.glyphs()[1].uv,
                fill: [255, 255, 255, 255],
                border: [0; 4],
                border_width: 0.0,
                corner_radius: 0.0,
                param0: 1.0,
                param1: 1.0,
                param2: 0.0,
                kind: QuadKind::Glyph,
                node: NodeId(0),
            },
        )
        .unwrap();
        let st =
            rasterize_rgba8_with_font(&dl, 80, 40, clear, &eng.assets, Some(&atlas), &mut rgba)
                .unwrap();
        assert_eq!(
            st.pixels_shaded, 0,
            "QuadKind::Glyph with {wrong_tex:?} must shade 0 pixels"
        );
    }

    // P2: set_glyph_atlas(None) warm-cache switchback restores exact built-in 5x7 widths & rev=0.
    let mut lbl = UiNode::new(
        NodeId(0),
        None,
        WidgetKind::Label {
            text: "iiii".into(),
            scale: 1,
            wrap: true,
        },
    );
    lbl.fg = Some([255, 255, 255, 255]);
    let lbl_id = eng.add_node(None, lbl).unwrap();
    eng.update().unwrap();
    let w_authored = eng.rect_of(lbl_id).unwrap().w;
    assert_eq!(w_authored, 19.0);
    eng.set_glyph_atlas(None);
    assert!(eng.update().unwrap());
    assert_eq!(eng.font_revision(), BUILTIN_FONT_REVISION);
    assert_eq!(eng.font_hash(), BUILTIN_FONT_HASH);
    assert_eq!(eng.rect_of(lbl_id).unwrap().w, 23.0); // 4*5 + 3*1 built-in 5x7

    // P2: Italic overhang (bearing_x + width > advance), zero-advance glyph, 1x1 & odd-dim glyphs
    // across non-integer scales (0.25, 0.75, 1.25, 3.33), negative/subpixel origins, semi-transparent fill.
    let mut cmap = BTreeMap::new();
    cmap.insert('f', 1);
    cmap.insert('z', 2);
    cmap.insert('o', 3);
    let edge_atlas = GlyphAtlas::new(GlyphAtlasDesc {
        width: 8,
        height: 8,
        bytes: vec![180u8; 64],
        line_height_px: 8.0,
        baseline_px: 6.0,
        base_scale: 1.0,
        revision: 30,
        fallback_glyph_id: 1,
        glyphs: vec![
            // italic right overhang: advance=4, bearing_x=1, width=6 => vis_right=7 > 4
            GlyphMetrics::from_atlas_rect(1, [0, 0, 6, 5], 4.0, 1.0, 6.0),
            // zero-advance combining glyph (1x1)
            GlyphMetrics::from_atlas_rect(2, [7, 7, 1, 1], 0.0, 0.0, 5.0),
            // odd 3x5 glyph
            GlyphMetrics::from_atlas_rect(3, [1, 1, 3, 5], 4.0, 0.0, 5.0),
        ],
        cmap,
    })
    .unwrap();
    assert_eq!(edge_atlas.measure_str_width("f", 1.0, 1.0), 7.0);
    assert_eq!(edge_atlas.measure_str_width("fz", 1.0, 0.0), 7.0);

    for scale in [0.25_f32, 0.75, 1.25, 3.33] {
        let scaled = edge_atlas.with_base_scale(scale, 31).unwrap();
        let mut dl = UiDisplayList::default();
        dl.clear_with_font(80.0, 40.0, scaled.revision(), scaled.content_hash());
        // Subpixel negative origin (-1.3, 2.7) and semi-transparent fill alpha=128
        dl.push_quad(
            UiRect::new(0.0, 0.0, 80.0, 40.0),
            TextureRef::FontAtlas,
            UiQuad {
                rect: UiRect::new(-1.3, 2.7, 3.0 * scale, 5.0 * scale),
                uv: scaled.glyphs()[2].uv,
                fill: [255, 128, 64, 128],
                border: [0; 4],
                border_width: 0.0,
                corner_radius: 0.0,
                param0: 2.0,
                param1: scale,
                param2: 0.0,
                kind: QuadKind::Glyph,
                node: NodeId(0),
            },
        )
        .unwrap();
        let st =
            rasterize_rgba8_with_font(&dl, 80, 40, clear, &eng.assets, Some(&scaled), &mut rgba)
                .unwrap();
        if scale >= 0.75 {
            assert!(
                st.pixels_shaded > 0,
                "scale={scale} subpixel negative-origin glyph should shade clipped pixels"
            );
        }
    }
}

#[test]
fn glyph_atlas_wrap_cache_overflow_preserves_spans_and_suid_v2_determinism() {
    use scrim_ui::{DIRTY_ALL, MAX_TEXT_BYTES, MAX_WRAP_SPANS};

    let atlas = build_proportional_atlas(7, 1.0);
    let fill_exact = |cache: &mut TextWrapCache, target_spans: usize| {
        assert!(target_spans > 0 && target_spans < MAX_WRAP_SPANS);
        cache.clear();
        let filler = "\n".repeat(target_spans - 1);
        let (s, len, _) = cache
            .wrap_lines_with_font(&filler, f32::INFINITY, 1.25, 1.0, false, &atlas)
            .unwrap();
        assert_eq!((s, len), (0, target_spans));
    };

    // 1. Direct wrap_lines_with_font arena-overflow parity (every forced overflow asserts `start == 0`
    //    and `misses == before + 1`).
    let mut fresh = TextWrapCache::with_capacity();
    let mut warm = TextWrapCache::with_capacity();

    // 1a. Non-empty `!max_width.is_finite()` overflow (64 free slots, 65 lines).
    fill_exact(&mut warm, MAX_WRAP_SPANS - 64);
    let misses_before = warm.misses;
    let lines_65 = "W\n".repeat(64) + "W";
    let (s_w, len_w, mw_w) = warm
        .wrap_lines_with_font(&lines_65, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    let (s_f, len_f, mw_f) = fresh
        .wrap_lines_with_font(&lines_65, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!(
        s_w, 0,
        "65-line GlyphAtlas wrap with 64 free slots must trigger reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(len_w, 65);
    assert_eq!(len_w, len_f);
    assert_eq!(mw_w.to_bits(), mw_f.to_bits());
    assert_eq!(warm.spans(s_w, len_w), fresh.spans(s_f, len_f));

    // 1b. Word-boundary flush (`line_chars > 0 && cand_ext > max_width`) crossing `MAX_WRAP_SPANS`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 1);
    let misses_before = warm.misses;
    let (swb, lwb, mwb) = warm
        .wrap_lines_with_font("WW WW WW", 34.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (fwb, flwb, fmwb) = fresh
        .wrap_lines_with_font("WW WW WW", 34.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!(
        swb, 0,
        "GlyphAtlas word-boundary overflow must trigger reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(lwb, 3);
    assert_eq!(lwb, flwb);
    assert_eq!(mwb.to_bits(), fmwb.to_bits());
    assert_eq!(warm.spans(swb, lwb), fresh.spans(fwb, flwb));

    // 1c. Final paragraph flush (`line_chars > 0`) crossing `MAX_WRAP_SPANS`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 1);
    let misses_before = warm.misses;
    let (sfin, lfin, mwfin) = warm
        .wrap_lines_with_font("WW\nWW", 200.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (ffin, flfin, fmwfin) = fresh
        .wrap_lines_with_font("WW\nWW", 200.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!(
        sfin, 0,
        "GlyphAtlas final-line flush overflow must trigger reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(lfin, 2);
    assert_eq!(mwfin.to_bits(), fmwfin.to_bits());
    assert_eq!(warm.spans(sfin, lfin), fresh.spans(ffin, flfin));

    // 1d. Narrow character-split long word crossing `MAX_WRAP_SPANS`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 64);
    let misses_before = warm.misses;
    let long_word = "W".repeat(90);
    let (sw, lw, mww) = warm
        .wrap_lines_with_font(&long_word, 1.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (sf, lf, mwf) = fresh
        .wrap_lines_with_font(&long_word, 1.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!(
        sw, 0,
        "GlyphAtlas char-split word overflow must trigger reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(lw, 90);
    assert_eq!(lw, lf);
    assert_eq!(mww.to_bits(), mwf.to_bits());
    assert_eq!(warm.spans(sw, lw), fresh.spans(sf, lf));

    // 1e. Whitespace-only paragraphs crossing `MAX_WRAP_SPANS`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 64);
    let misses_before = warm.misses;
    let ws_lines = "   \n".repeat(90);
    let (sws, lws, mws) = warm
        .wrap_lines_with_font(&ws_lines, 20.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (fws, flws, fmws) = fresh
        .wrap_lines_with_font(&ws_lines, 20.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!(
        sws, 0,
        "GlyphAtlas whitespace-only overflow must trigger reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(lws, 91);
    assert_eq!(mws.to_bits(), fmws.to_bits());
    assert_eq!(warm.spans(sws, lws), fresh.spans(fws, flws));

    // 1f. Exact `MAX_WRAP_SPANS` (`32_768`) cached (both from empty and via retry) vs. oversized
    //     direct calls (`> MAX_WRAP_SPANS` spans), which must continue measuring full `max_line_w`
    //     (`stop_on_truncate == false`) across all 6 push sites and remain uncached.
    let exact_cap = "\n".repeat(MAX_WRAP_SPANS - 1);
    warm.clear();
    let misses_before = warm.misses;
    let (es0, elen0, _) = warm
        .wrap_lines_with_font(&exact_cap, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((es0, elen0), (0, MAX_WRAP_SPANS));
    assert_eq!(warm.misses, misses_before + 1);
    let hits_before = warm.hits;
    let (es_hit0, elen_hit0, _) = warm
        .wrap_lines_with_font(&exact_cap, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((es_hit0, elen_hit0), (0, MAX_WRAP_SPANS));
    assert_eq!(
        warm.hits,
        hits_before + 1,
        "exact MAX_WRAP_SPANS GlyphAtlas entry from empty arena must be cached"
    );

    fill_exact(&mut warm, 1);
    let misses_before = warm.misses;
    let (es, elen, _) = warm
        .wrap_lines_with_font(&exact_cap, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((es, elen), (0, MAX_WRAP_SPANS));
    assert_eq!(warm.misses, misses_before + 1);
    let hits_before = warm.hits;
    let (es_hit, elen_hit, _) = warm
        .wrap_lines_with_font(&exact_cap, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((es_hit, elen_hit), (0, MAX_WRAP_SPANS));
    assert_eq!(
        warm.hits,
        hits_before + 1,
        "exact MAX_WRAP_SPANS GlyphAtlas entry obtained via retry must be cached"
    );

    let mut empty = TextWrapCache::with_capacity();
    let expected_wwww_w = empty
        .wrap_lines_with_font("WWWW", f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap()
        .2;
    let expected_w_w = empty
        .wrap_lines_with_font("W", f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap()
        .2;
    let expected_i_w = empty
        .wrap_lines_with_font("i", f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap()
        .2;
    assert!(expected_wwww_w > expected_w_w && expected_w_w > expected_i_w);

    // Non-finite: span 32_768 fails at `para.is_empty()`, span 32_769 ("i") fails at
    // `!max_width.is_finite()`, and span 32_770 ("WWWW") must still establish `expected_wwww_w`.
    let over_nonfinite = format!("{}\ni\nWWWW", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 5);
    empty.clear();
    let (ha, hla, hwa) = warm
        .wrap_lines_with_font(&over_nonfinite, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    let (hb, hlb, hwb) = empty
        .wrap_lines_with_font(&over_nonfinite, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((ha, hla), (0, MAX_WRAP_SPANS));
    assert_eq!((hb, hlb), (0, MAX_WRAP_SPANS));
    assert_eq!(hwa, expected_wwww_w);
    assert_eq!(hwa.to_bits(), hwb.to_bits());
    assert_eq!(warm.spans(ha, hla), empty.spans(hb, hlb));
    let hits_before = warm.hits;
    let (ha2, hla2, hwa2) = warm
        .wrap_lines_with_font(&over_nonfinite, f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((ha2, hla2), (0, MAX_WRAP_SPANS));
    assert_eq!(hwa2, expected_wwww_w);
    assert_eq!(warm.hits, hits_before);

    // Finite wrap=true: whitespace-only ("   ") and final-line ("i") flushes fail after arena
    // saturation, yet "WWWW" must still establish `expected_wwww_w`.
    let over_ws_final = format!("{}   \ni\nWWWW", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 7);
    empty.clear();
    let (ha, hla, hwa) = warm
        .wrap_lines_with_font(&over_ws_final, 200.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (hb, hlb, hwb) = empty
        .wrap_lines_with_font(&over_ws_final, 200.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!((ha, hla), (0, MAX_WRAP_SPANS));
    assert_eq!((hb, hlb), (0, MAX_WRAP_SPANS));
    assert_eq!(hwa, expected_wwww_w);
    assert_eq!(hwa.to_bits(), hwb.to_bits());
    assert_eq!(warm.spans(ha, hla), empty.spans(hb, hlb));
    let hits_before = warm.hits;
    let (ha2, hla2, _) = warm
        .wrap_lines_with_font(&over_ws_final, 200.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!((ha2, hla2), (0, MAX_WRAP_SPANS));
    assert_eq!(warm.hits, hits_before);

    // Finite wrap=true word-boundary flush ("i i" at max_width=16.0 flushes "i" at word boundary,
    // then "i", then "W" must still update `max_line_w == expected_w_w`).
    let over_word_wrap = format!("{}i i\nW", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 9);
    empty.clear();
    let (ha, hla, hwa) = warm
        .wrap_lines_with_font(&over_word_wrap, 16.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (hb, hlb, hwb) = empty
        .wrap_lines_with_font(&over_word_wrap, 16.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!((ha, hla), (0, MAX_WRAP_SPANS));
    assert_eq!((hb, hlb), (0, MAX_WRAP_SPANS));
    assert_eq!(hwa, expected_w_w);
    assert_eq!(hwa.to_bits(), hwb.to_bits());
    assert_eq!(warm.spans(ha, hla), empty.spans(hb, hlb));
    let hits_before = warm.hits;
    let (ha2, hla2, _) = warm
        .wrap_lines_with_font(&over_word_wrap, 16.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!((ha2, hla2), (0, MAX_WRAP_SPANS));
    assert_eq!(warm.hits, hits_before);

    // Finite wrap=true char-split flush ("iW" at max_width=8.0 splits narrow "i" before wide "W",
    // so only `stop_on_truncate == false` continues past the char-split push to measure "W").
    let over_char_split = format!("{}iW", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 11);
    empty.clear();
    let (ha, hla, hwa) = warm
        .wrap_lines_with_font(&over_char_split, 8.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    let (hb, hlb, hwb) = empty
        .wrap_lines_with_font(&over_char_split, 8.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!((ha, hla), (0, MAX_WRAP_SPANS));
    assert_eq!((hb, hlb), (0, MAX_WRAP_SPANS));
    assert_eq!(hwa, expected_w_w);
    assert_eq!(hwa.to_bits(), hwb.to_bits());
    assert_eq!(warm.spans(ha, hla), empty.spans(hb, hlb));
    let hits_before = warm.hits;
    let (ha2, hla2, _) = warm
        .wrap_lines_with_font(&over_char_split, 8.0, 1.25, 1.0, true, &atlas)
        .unwrap();
    assert_eq!((ha2, hla2), (0, MAX_WRAP_SPANS));
    assert_eq!(warm.hits, hits_before);

    let (ns, nlen, _) = warm
        .wrap_lines_with_font("WW\nWW", f32::INFINITY, 1.25, 1.0, false, &atlas)
        .unwrap();
    assert_eq!((ns, nlen), (0, 2));

    // 2. Full SUID v2 round-trip when total active label spans exceed MAX_WRAP_SPANS,
    //    including a narrow `wrap: true` multi-byte UTF-8 (`É`) label.
    let mut eng = UiEngine::new(320.0, 200.0, UiTheme::default()).unwrap();
    eng.set_glyph_atlas(Some(atlas.clone()));
    let mut l0 = UiNode::new(
        NodeId(0),
        None,
        WidgetKind::Label {
            text: "\n".repeat(MAX_TEXT_BYTES),
            scale: 1,
            wrap: false,
        },
    );
    // Non-zero width ensures `paint_node` also visits `n0` and exercises arena overflow
    // inside the paint pass (not only `measure_leaf`).
    l0.width = SizeSpec::Fixed(8.0);
    l0.visible = false;
    let n0 = eng.add_node(None, l0).unwrap();
    let n1 = eng
        .add_node(
            None,
            UiNode::new(
                NodeId(0),
                None,
                WidgetKind::Label {
                    text: "i\n".repeat(MAX_TEXT_BYTES / 2),
                    scale: 1,
                    wrap: false,
                },
            ),
        )
        .unwrap();
    let n2 = eng
        .add_node(
            None,
            UiNode::new(
                NodeId(0),
                None,
                WidgetKind::Label {
                    text: "W\n".repeat(MAX_TEXT_BYTES / 2),
                    scale: 1,
                    wrap: false,
                },
            ),
        )
        .unwrap();
    let mut l3 = UiNode::new(
        NodeId(0),
        None,
        WidgetKind::Label {
            text: "É".repeat(120),
            scale: 1,
            wrap: true,
        },
    );
    l3.width = SizeSpec::Fixed(8.0);
    let n3 = eng.add_node(None, l3).unwrap();
    eng.update().unwrap();
    eng.tree.get_mut(n0).unwrap().visible = true;
    eng.mark_dirty(DIRTY_ALL);
    eng.update().unwrap();

    // Verify exact non-truncated heights of all four labels (`n0..n3`) after wrap_cache overflow.
    let pitch = atlas.line_height_px() + eng.theme.typography.line_gap_px;
    let expected_n0_h = (MAX_TEXT_BYTES as f32 + 1.0) * atlas.line_height_px()
        + (MAX_TEXT_BYTES as f32) * eng.theme.typography.line_gap_px;
    let expected_half_h = ((MAX_TEXT_BYTES / 2) as f32 + 1.0) * atlas.line_height_px()
        + ((MAX_TEXT_BYTES / 2) as f32) * eng.theme.typography.line_gap_px;
    let expected_n3_h = 120.0 * atlas.line_height_px() + 119.0 * eng.theme.typography.line_gap_px;
    assert_eq!(eng.rect_of(n0).unwrap().h, expected_n0_h);
    assert_eq!(eng.rect_of(n1).unwrap().h, expected_half_h);
    assert_eq!(eng.rect_of(n2).unwrap().h, expected_half_h);
    assert_eq!(eng.rect_of(n3).unwrap().h, expected_n3_h);

    // Viewport 320x200 culls off-screen lines below y=200: 12 lines (`0..=11`, y=0..=187) per
    // non-empty label (`n1`, `n2`, `n3`) => 36 visible glyph quads.
    let visible_lines = ((200.0_f32 / pitch).ceil() as usize).min(120);
    assert_eq!(visible_lines, 12);

    let encoded = encode_suid(&eng).unwrap();
    let decoded = decode_suid_with_font(&encoded, Some(&atlas)).unwrap();
    assert_eq!(decoded.display_list().batches, eng.display_list().batches);
    assert_eq!(decoded.display_list().quads, eng.display_list().quads);
    assert_eq!(decoded.display_list().quads.len(), visible_lines * 3);
    assert_eq!(decoded.rect_of(n0), eng.rect_of(n0));
    assert_eq!(decoded.rect_of(n1), eng.rect_of(n1));
    assert_eq!(decoded.rect_of(n2), eng.rect_of(n2));
    assert_eq!(decoded.rect_of(n3), eng.rect_of(n3));

    // Also prove the tail lines of `sn1` ('i' line 8191) and `sn3` ('É' line 119) paint cleanly
    // when scrolled into view after genuinely overflowing `MAX_WRAP_SPANS` (32,891 > 32,768).
    let mut scroll_eng = UiEngine::new(320.0, 200.0, UiTheme::default()).unwrap();
    scroll_eng.set_glyph_atlas(Some(atlas.clone()));
    let mut sc = UiNode::new(
        NodeId(0),
        None,
        WidgetKind::Scroll {
            content_w: 0.0,
            content_h: 0.0,
            offset_x: 0.0,
            offset_y: 0.0,
            show_bar: false,
        },
    );
    sc.width = SizeSpec::Grow(1.0);
    sc.height = SizeSpec::Grow(1.0);
    let sc_id = scroll_eng.add_node(None, sc).unwrap();
    let mut sn0 = UiNode::new(
        NodeId(0),
        Some(sc_id),
        WidgetKind::Label {
            text: "\n".repeat(MAX_TEXT_BYTES),
            scale: 1,
            wrap: false,
        },
    );
    sn0.width = SizeSpec::Fixed(8.0);
    let sn0_id = scroll_eng.add_node(Some(sc_id), sn0).unwrap();
    let sn1 = scroll_eng
        .add_node(
            Some(sc_id),
            UiNode::new(
                NodeId(0),
                Some(sc_id),
                WidgetKind::Label {
                    text: "i\n".repeat(MAX_TEXT_BYTES / 2),
                    scale: 1,
                    wrap: false,
                },
            ),
        )
        .unwrap();
    let _sn2 = scroll_eng
        .add_node(
            Some(sc_id),
            UiNode::new(
                NodeId(0),
                Some(sc_id),
                WidgetKind::Label {
                    text: "W\n".repeat(MAX_TEXT_BYTES / 2),
                    scale: 1,
                    wrap: false,
                },
            ),
        )
        .unwrap();
    let mut sn3_node = UiNode::new(
        NodeId(0),
        Some(sc_id),
        WidgetKind::Label {
            text: "É".repeat(120),
            scale: 1,
            wrap: true,
        },
    );
    sn3_node.width = SizeSpec::Fixed(8.0);
    let sn3 = scroll_eng.add_node(Some(sc_id), sn3_node).unwrap();
    scroll_eng.update().unwrap();

    // Scroll to the tail of `sn1` (past sn0 + sn1 - 200 px) and verify final 'i' lines paint.
    let sn1_tail_off =
        scroll_eng.rect_of(sn0_id).unwrap().h + scroll_eng.rect_of(sn1).unwrap().h - 200.0;
    scroll_eng
        .set_scroll_offset(sc_id, 0.0, sn1_tail_off)
        .unwrap();
    scroll_eng.update().unwrap();
    let i_slot = atlas.glyph_slot('i') as f32;
    let sn1_tail: Vec<_> = scroll_eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == sn1 && q.kind == QuadKind::Glyph && q.param0 == i_slot)
        .collect();
    assert!(
        sn1_tail.len() >= 10,
        "scrolling to sn1 tail after MAX_WRAP_SPANS overflow must paint tail 'i' lines, got {}",
        sn1_tail.len()
    );
    assert!(
        sn1_tail
            .iter()
            .any(|q| q.rect.y >= 165.0 && q.rect.y < 200.0),
        "sn1's final 'i' line must reach the bottom of the 200px scroll viewport"
    );

    // Scroll to the very bottom and verify `sn3`'s final wrapped 'É' tail lines paint.
    scroll_eng
        .set_scroll_offset(sc_id, 0.0, 1_000_000.0)
        .unwrap();
    scroll_eng.update().unwrap();
    let e_slot = atlas.glyph_slot('É') as f32;
    let sn3_tail: Vec<_> = scroll_eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == sn3 && q.kind == QuadKind::Glyph && q.param0 == e_slot)
        .collect();
    assert!(
        sn3_tail.len() >= 10,
        "scrolling to bottom after MAX_WRAP_SPANS overflow must paint tail 'É' lines of sn3, got {}",
        sn3_tail.len()
    );
    assert!(
        sn3_tail
            .iter()
            .any(|q| q.rect.y >= 175.0 && q.rect.y < 200.0),
        "sn3's final 'É' line must reach the bottom of the 200px scroll viewport"
    );
}
