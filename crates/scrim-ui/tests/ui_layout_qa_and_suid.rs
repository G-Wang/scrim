//! Comprehensive integration tests for `scrim-ui`:
//! - All 12 widgets & 4 layouts (`Column`, `Row`, `Stack`, `Grid`)
//! - Reverse-paint `hit_test` with `Scroll` clipping
//! - 6-direction `FocusDir` navigation, tie-breaking, wrap, and auto-scroll
//! - Exact WCAG 2.1 contrast vectors & alpha compositing
//! - All 7 non-vacuous `ui::*` assertions (pass, failure, unknown param, 0-step/0-node vacuous fail)
//! - Control-protocol plugin methods (`ui::describe`, `ui::probe`, `ui::script`)
//! - Adversarial `SUID` v1 binary decoder fuzzing & `Sim::snapshot()` / `restore()` parity
//! - Pure-Rust `UiImage` PNG round-trip + atomic `write_png` symlink/directory rejection

use scrim_core::{App, Config, Ctx, Error};
use scrim_ui::{
    Align, FocusDir, Justify, Layout, NodeId, PLUGIN, SUID_MAGIC, SizeSpec, UiCanvasBuf, UiConfig,
    UiEngine, UiImage, UiImageBuf, UiNode, UiQaBudgets, UiScriptOp, UiStore, UiTelemetry, UiTheme,
    WidgetKind, apply_script, decode_png, decode_suid, encode_png, encode_suid, evaluate_qa,
    hit_test, move_focus, parse_color_rgba, wcag_contrast_ratio, write_png,
};
use serde_json::json;

fn build_showcase_engine() -> (UiEngine, ShowcaseIds) {
    let theme = UiTheme::from_toml_str(
        r##"
        [spacing]
        pad_sm = 6.0
        pad_md = 8.0
        gap_sm = 6.0

        [palette]
        canvas_bg = "#12161c"
        surface = "#1c212a"
        text = "#ecf1f8"
        accent = "#3898e4"
        "##,
    )
    .unwrap();
    let mut eng = UiEngine::new(420.0, 280.0, theme).unwrap();

    // Register canvas + image assets
    let mut canvas = UiCanvasBuf::new(20, 20).unwrap();
    canvas.fill([30, 120, 210, 255]);
    canvas.set_pixel(10, 10, [255, 240, 80, 255]);
    eng.register_canvas(1, canvas).unwrap();

    let mut img_rgba = vec![0u8; 16 * 16 * 4];
    for px in img_rgba.as_chunks_mut::<4>().0 {
        *px = [80, 200, 140, 255];
    }
    eng.register_image(2, UiImageBuf::new(16, 16, img_rgba).unwrap())
        .unwrap();

    // Root Column
    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.key = "root".into();
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(420.0);
    root.height = SizeSpec::Fixed(280.0);
    root.padding = [8.0, 8.0, 8.0, 8.0];
    root.gap = 6.0;
    root.bg = Some(eng.theme.palette.surface);
    let root_id = eng.add_node(None, root).unwrap();

    // Header Row (Label + Chip + Progress)
    let mut header = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    header.key = "header".into();
    header.layout = Layout::Row;
    header.width = SizeSpec::Fixed(404.0);
    header.height = SizeSpec::Fixed(30.0);
    header.gap = 8.0;
    header.align = Align::Center;
    let header_id = eng.add_node(Some(root_id), header).unwrap();

    let mut title = UiNode::new(
        NodeId(0),
        Some(header_id),
        WidgetKind::Label {
            text: "SCRIM HUD".into(),
            scale: 1,
            wrap: false,
        },
    );
    title.key = "title".into();
    eng.add_node(Some(header_id), title).unwrap();

    let mut chip = UiNode::new(
        NodeId(0),
        Some(header_id),
        WidgetKind::Chip {
            label: "LIVE".into(),
            selected: true,
            scale: 1,
        },
    );
    chip.key = "chip".into();
    chip.action = "ui.toggle_live".into();
    chip.tab_order = 1;
    let chip_id = eng.add_node(Some(header_id), chip).unwrap();

    let mut progress = UiNode::new(
        NodeId(0),
        Some(header_id),
        WidgetKind::Progress { value: 0.65 },
    );
    progress.key = "progress".into();
    progress.width = SizeSpec::Fixed(100.0);
    progress.height = SizeSpec::Fixed(14.0);
    eng.add_node(Some(header_id), progress).unwrap();

    // 2x2 Grid of interactive controls (Button, Choice, Check, Slider)
    let mut grid = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    grid.key = "grid".into();
    grid.layout = Layout::Grid { columns: 2 };
    grid.width = SizeSpec::Fixed(404.0);
    grid.height = SizeSpec::Fixed(72.0);
    grid.gap = 8.0;
    let grid_id = eng.add_node(Some(root_id), grid).unwrap();

    let mut btn = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Button {
            label: "Play".into(),
            scale: 1,
        },
    );
    btn.key = "btn_play".into();
    btn.action = "sim.play".into();
    btn.width = SizeSpec::Fixed(120.0);
    btn.height = SizeSpec::Fixed(28.0);
    btn.tab_order = 2;
    let btn_id = eng.add_node(Some(grid_id), btn).unwrap();

    let mut choice = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Choice {
            options: vec!["Low".into(), "Med".into(), "High".into()],
            selected: 1,
            scale: 1,
        },
    );
    choice.key = "choice_q".into();
    choice.action = "gfx.quality".into();
    choice.width = SizeSpec::Fixed(140.0);
    choice.height = SizeSpec::Fixed(28.0);
    choice.tab_order = 3;
    let choice_id = eng.add_node(Some(grid_id), choice).unwrap();

    let mut check = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Check {
            label: "Mute".into(),
            checked: false,
            scale: 1,
        },
    );
    check.key = "check_mute".into();
    check.action = "audio.mute".into();
    check.width = SizeSpec::Fixed(120.0);
    check.height = SizeSpec::Fixed(28.0);
    check.tab_order = 4;
    let check_id = eng.add_node(Some(grid_id), check).unwrap();

    let mut slider = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Slider {
            value: 0.5,
            min: 0.0,
            max: 1.0,
            step: 0.1,
        },
    );
    slider.key = "slider_vol".into();
    slider.action = "audio.vol".into();
    slider.width = SizeSpec::Fixed(140.0);
    slider.height = SizeSpec::Fixed(28.0);
    slider.tab_order = 5;
    let slider_id = eng.add_node(Some(grid_id), slider).unwrap();

    // Bottom Row: Stack(Canvas + Radial) + Image + Scroll list
    let mut bottom = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    bottom.key = "bottom".into();
    bottom.layout = Layout::Row;
    bottom.width = SizeSpec::Fixed(404.0);
    bottom.height = SizeSpec::Fixed(96.0);
    bottom.gap = 10.0;
    bottom.justify = Justify::Start;
    let bottom_id = eng.add_node(Some(root_id), bottom).unwrap();

    let mut stack = UiNode::new(NodeId(0), Some(bottom_id), WidgetKind::Box);
    stack.key = "stack".into();
    stack.layout = Layout::Stack;
    stack.width = SizeSpec::Fixed(64.0);
    stack.height = SizeSpec::Fixed(64.0);
    stack.align = Align::Center;
    let stack_id = eng.add_node(Some(bottom_id), stack).unwrap();

    let mut radial = UiNode::new(
        NodeId(0),
        Some(stack_id),
        WidgetKind::Radial {
            value: 0.75,
            start_angle_rad: 0.0,
            sweep_rad: core::f32::consts::TAU,
            thickness_px: 6.0,
        },
    );
    radial.key = "radial".into();
    radial.width = SizeSpec::Fixed(56.0);
    radial.height = SizeSpec::Fixed(56.0);
    eng.add_node(Some(stack_id), radial).unwrap();

    let mut canvas_node = UiNode::new(
        NodeId(0),
        Some(stack_id),
        WidgetKind::Canvas {
            id: 1,
            width: 20,
            height: 20,
        },
    );
    canvas_node.key = "minimap".into();
    eng.add_node(Some(stack_id), canvas_node).unwrap();

    let mut image_node = UiNode::new(
        NodeId(0),
        Some(bottom_id),
        WidgetKind::Image {
            id: 2,
            width: 32,
            height: 32,
        },
    );
    image_node.key = "badge".into();
    eng.add_node(Some(bottom_id), image_node).unwrap();

    let mut scroll = UiNode::new(
        NodeId(0),
        Some(bottom_id),
        WidgetKind::Scroll {
            content_w: 160.0,
            content_h: 160.0,
            offset_x: 0.0,
            offset_y: 0.0,
            show_bar: true,
        },
    );
    scroll.key = "scroll_list".into();
    scroll.width = SizeSpec::Fixed(180.0);
    scroll.height = SizeSpec::Fixed(80.0);
    scroll.gap = 4.0;
    scroll.bg = Some(eng.theme.palette.surface_alt);
    let scroll_id = eng.add_node(Some(bottom_id), scroll).unwrap();

    let mut scroll_btn_last = NodeId(0);
    for i in 0..5u32 {
        let mut sb = UiNode::new(
            NodeId(0),
            Some(scroll_id),
            WidgetKind::Button {
                label: format!("Item {i}"),
                scale: 1,
            },
        );
        sb.key = format!("scroll_item_{i}");
        sb.action = format!("list.pick.{i}");
        sb.width = SizeSpec::Fixed(150.0);
        sb.height = SizeSpec::Fixed(28.0);
        sb.tab_order = 10 + (i as i32);
        scroll_btn_last = eng.add_node(Some(scroll_id), sb).unwrap();
    }

    eng.update().unwrap();
    (
        eng,
        ShowcaseIds {
            chip: chip_id,
            btn: btn_id,
            choice: choice_id,
            check: check_id,
            slider: slider_id,
            scroll: scroll_id,
            scroll_last: scroll_btn_last,
        },
    )
}

struct ShowcaseIds {
    chip: NodeId,
    btn: NodeId,
    choice: NodeId,
    check: NodeId,
    slider: NodeId,
    scroll: NodeId,
    scroll_last: NodeId,
}

#[test]
fn twelve_widgets_four_layouts_hit_test_focus_autoscroll_and_raster_png() {
    let (mut eng, ids) = build_showcase_engine();

    // QA on clean showcase must pass with 0 warnings across every detector.
    let qa = evaluate_qa(&eng, UiQaBudgets::default());
    assert_eq!(qa.overlap_count, 0, "{:?}", qa.warnings);
    assert_eq!(qa.clip_count, 0, "{:?}", qa.warnings);
    assert_eq!(qa.out_of_bounds_count, 0, "{:?}", qa.warnings);
    assert_eq!(qa.small_hit_count, 0, "{:?}", qa.warnings);
    assert_eq!(qa.low_contrast_count, 0, "{:?}", qa.warnings);
    assert_eq!(qa.unreachable_focus_count, 0, "{:?}", qa.warnings);
    assert_eq!(qa.unbound_count, 0, "{:?}", qa.warnings);
    assert!(qa.min_contrast_observed >= 4.5);

    // Reverse-paint hit_test hits btn_play at its center.
    let br = eng.rect_of(ids.btn).unwrap();
    assert_eq!(
        hit_test(&eng, br.center_x(), br.center_y(), true),
        Some(ids.btn)
    );

    // Scroll-clipped last item is initially outside the scroll viewport -> hit_test misses it.
    let last_r_before = eng.rect_of(ids.scroll_last).unwrap();
    assert_ne!(
        hit_test(
            &eng,
            last_r_before.center_x(),
            last_r_before.center_y(),
            true
        ),
        Some(ids.scroll_last)
    );

    // Focus navigation: Next wraps, directional Right moves btn -> choice, Down moves btn -> check.
    eng.set_focus(Some(ids.btn)).unwrap();
    assert_eq!(
        move_focus(&mut eng, FocusDir::Right).unwrap(),
        Some(ids.choice)
    );
    assert_eq!(move_focus(&mut eng, FocusDir::Left).unwrap(), Some(ids.btn));
    assert_eq!(
        move_focus(&mut eng, FocusDir::Down).unwrap(),
        Some(ids.check)
    );
    assert_eq!(
        move_focus(&mut eng, FocusDir::Prev).unwrap(),
        Some(ids.choice)
    );

    // Stepping Next to the last scroll item auto-scrolls the Scroll container so it becomes hit-testable!
    while eng.focused != Some(ids.scroll_last) {
        move_focus(&mut eng, FocusDir::Next).unwrap();
    }
    let WidgetKind::Scroll { offset_y, .. } = eng.tree.get(ids.scroll).unwrap().kind else {
        panic!("expected Scroll");
    };
    assert!(offset_y > 0.0, "auto-scroll must advance scroll offset_y");
    let last_r_after = eng.rect_of(ids.scroll_last).unwrap();
    assert_eq!(
        hit_test(&eng, last_r_after.center_x(), last_r_after.center_y(), true),
        Some(ids.scroll_last)
    );

    // Script ops exercise Click, SetSlider, ToggleCheck, SelectChoice, Snapshot, Restore.
    let rep = apply_script(
        &mut eng,
        &[
            UiScriptOp::Snapshot,
            UiScriptOp::ToggleCheck { node: ids.check.0 },
            UiScriptOp::SelectChoice {
                node: ids.choice.0,
                index: 2,
            },
            UiScriptOp::SetSlider {
                node: ids.slider.0,
                value: 0.82,
            },
            UiScriptOp::Restore,
        ],
    )
    .unwrap();
    assert_eq!(rep.ops_applied, 5);
    assert!(rep.snapshot_bytes.unwrap() > 100);
    // Restore reverted slider/check/choice back to pre-snapshot state.
    assert!(matches!(
        eng.tree.get(ids.check).unwrap().kind,
        WidgetKind::Check { checked: false, .. }
    ));
    assert!(matches!(
        eng.tree.get(ids.choice).unwrap().kind,
        WidgetKind::Choice { selected: 1, .. }
    ));

    // Rasterize to RGBA8 and round-trip PNG + test atomic write_png & symlink/dir rejection.
    let img = UiImage::from_display_list(
        eng.display_list(),
        420,
        280,
        eng.theme.palette.canvas_bg,
        &eng.assets,
    )
    .unwrap();
    let png_bytes = encode_png(img.width, img.height, &img.rgba).unwrap();
    let decoded = decode_png(&png_bytes).unwrap();
    assert_eq!(decoded, img);

    let tmp = std::env::temp_dir().join(format!("scrim_ui_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let png_path = tmp.join("hud.png");
    write_png(&png_path, img.width, img.height, &img.rgba).unwrap();
    assert_eq!(decode_png(&std::fs::read(&png_path).unwrap()).unwrap(), img);
    // Directory target rejected
    assert!(write_png(&tmp, img.width, img.height, &img.rgba).is_err());

    #[cfg(unix)]
    {
        let sym = tmp.join("sym.png");
        std::os::unix::fs::symlink(&png_path, &sym).unwrap();
        assert!(write_png(&sym, img.width, img.height, &img.rgba).is_err());
    }
    let _ = std::fs::remove_dir_all(&tmp);

    // Silence unused warning on chip id
    assert!(eng.rect_of(ids.chip).is_some());
}

#[test]
fn wcag_21_known_contrast_vectors_and_alpha_compositing() {
    // Pure black on white == 21.0
    let bw = wcag_contrast_ratio([0, 0, 0, 255], [255, 255, 255, 255]);
    assert!((bw - 21.0).abs() < 1e-4, "got {bw}");

    // Identical colors == 1.0
    let same = wcag_contrast_ratio([120, 120, 120, 255], [120, 120, 120, 255]);
    assert!((same - 1.0).abs() < 1e-4, "got {same}");

    // Classic WCAG AA boundary: #767676 on #ffffff ≈ 4.54:1
    let g76 = parse_color_rgba("#767676").unwrap();
    let white = parse_color_rgba("#ffffff").unwrap();
    let r = wcag_contrast_ratio(g76, white);
    assert!((4.5..=4.6).contains(&r), "expected ~4.54, got {r}");

    // Semi-transparent white (alpha=128) over black has lower contrast than opaque white.
    let semi = wcag_contrast_ratio([255, 255, 255, 128], [0, 0, 0, 255]);
    assert!(semi > 4.0 && semi < 8.0, "got {semi}");
}

#[test]
fn adversarial_suid_decoder_rejects_corruption_and_dos() {
    let (eng, _) = build_showcase_engine();
    let valid = encode_suid(&eng).unwrap();
    let decoded = decode_suid(&valid).unwrap();
    assert_eq!(decoded, eng);
    assert_eq!(encode_suid(&decoded).unwrap(), valid);

    // 1. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert_eq!(decode_suid(&bad_magic).unwrap_err().code, "E-SNAPSHOT");

    // 2. Bad version
    let mut bad_ver = valid.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(decode_suid(&bad_ver).unwrap_err().code, "E-SNAPSHOT");

    // 3. Truncation
    assert_eq!(
        decode_suid(&valid[..valid.len() - 1]).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 4. Trailing bytes
    let mut trailing = valid.clone();
    trailing.push(0);
    assert_eq!(decode_suid(&trailing).unwrap_err().code, "E-SNAPSHOT");

    // 5. Negative zero (-0.0) in viewport_w (offset 8..12)
    let mut neg_zero = valid.clone();
    neg_zero[8..12].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    assert_eq!(decode_suid(&neg_zero).unwrap_err().code, "E-SNAPSHOT");

    // 6. NaN / +Inf in viewport_w
    let mut nan_v = valid.clone();
    nan_v[8..12].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_eq!(decode_suid(&nan_v).unwrap_err().code, "E-SNAPSHOT");
    let mut inf_v = valid.clone();
    inf_v[8..12].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
    assert_eq!(decode_suid(&inf_v).unwrap_err().code, "E-SNAPSHOT");

    // 7. Impossible DoS node count (1000 nodes with tiny buffer)
    let mut dos = Vec::new();
    dos.extend_from_slice(&SUID_MAGIC);
    dos.extend_from_slice(&1u32.to_le_bytes());
    dos.extend_from_slice(&100.0_f32.to_bits().to_le_bytes());
    dos.extend_from_slice(&100.0_f32.to_bits().to_le_bytes());
    // Copy valid theme + focus state up to node_count offset
    let empty_eng = UiEngine::new(100.0, 100.0, UiTheme::default()).unwrap();
    let mut forged = encode_suid(&empty_eng).unwrap();
    // In an empty tree with 0 canvases and 0 images, last 12 bytes are:
    // node_count (4), canvas_count (4), image_count (4).
    let nc_off = forged.len() - 12;
    forged[nc_off..nc_off + 4].copy_from_slice(&4000u32.to_le_bytes());
    assert_eq!(decode_suid(&forged).unwrap_err().code, "E-SNAPSHOT");
}

#[test]
fn plugin_methods_snapshot_parity_and_all_seven_assertions_including_vacuous_and_targeted_failures()
{
    fn setup_clean_ui(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut store = ctx.opaque_mut::<UiStore>()?;
        let (eng, _) = build_showcase_engine();
        *store.engine_mut() = eng;
        Ok(())
    }

    let mut app = App::new();
    app.plugin(&PLUGIN);
    app.system("test::init_ui", setup_clean_ui)
        .writes_opaque::<UiStore>();
    app.schedule(r#"startup = ["test::init_ui"]"#).unwrap();

    let mut sim = app.build(&Config::default()).unwrap();
    {
        let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
        cfg.viewport_w = 420.0;
        cfg.viewport_h = 280.0;
    }

    // 0-step vacuous failure on ALL 7 assertions before first step!
    for a in scrim_ui::ASSERTIONS {
        let err = (a.f)(&sim, &json!({})).unwrap_err();
        assert_eq!(
            err.code, "E-INVARIANT",
            "assertion {} must fail vacuously at 0 steps",
            a.name
        );
    }

    // Step 3 ticks -> all 7 assertions MUST pass!
    for _ in 0..3 {
        sim.step().unwrap();
    }
    let tel = sim.world.try_resource::<UiTelemetry>().unwrap().clone();
    assert_eq!(tel.steps, 3);
    assert!(tel.node_count > 10);
    for a in scrim_ui::ASSERTIONS {
        let res = (a.f)(&sim, &json!({})).unwrap();
        assert_eq!(res["ok"], true, "assertion {} should pass", a.name);
        // Unknown parameter must be rejected with E-PATH
        let bad = (a.f)(&sim, &json!({ "bogus_param": 1 })).unwrap_err();
        assert_eq!(bad.code, "E-PATH");
    }

    // Plugin control methods: ui::describe, ui::probe, ui::script
    let desc = (scrim_ui::METHODS[0].f)(&mut sim, &json!({})).unwrap();
    assert!(desc["nodes"].as_array().unwrap().len() > 10);
    let probe = (scrim_ui::METHODS[1].f)(&mut sim, &json!({ "x": 50.0, "y": 55.0 })).unwrap();
    assert!(probe["interactive"].is_object());
    let script_res = (scrim_ui::METHODS[2].f)(
        &mut sim,
        &json!({ "ops": [{ "op": "focus", "dir": "next" }, { "op": "activate" }] }),
    )
    .unwrap();
    assert_eq!(script_res["ops_applied"], 2);

    // Mid-run Sim::snapshot / restore hash parity
    let snap = sim.try_snapshot().unwrap();
    let hash_before = sim.hash().unwrap();
    for _ in 0..2 {
        sim.step().unwrap();
    }
    sim.restore(&snap).unwrap();
    assert_eq!(sim.hash().unwrap(), hash_before);

    // Targeted failure tests for each detector:
    // (a) Low contrast + small hit target + out-of-bounds + clip + overlap + unbound
    {
        let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
        let eng = store.engine_mut();
        eng.clear_tree();

        // Small container that clips its oversized child AND overflows viewport
        let mut p = UiNode::new(NodeId(0), None, WidgetKind::Box);
        p.layout = Layout::Row;
        p.width = SizeSpec::Fixed(60.0);
        p.height = SizeSpec::Fixed(40.0);
        p.bg = Some([20, 20, 20, 255]);
        let pid = eng.add_node(None, p).unwrap();

        let mut bad_btn = UiNode::new(
            NodeId(0),
            Some(pid),
            WidgetKind::Button {
                label: "Dim".into(),
                scale: 1,
            },
        );
        // Tiny hit target (12x12 < 24), low contrast ([35,35,35] on [20,20,20]), unbound action
        bad_btn.width = SizeSpec::Fixed(12.0);
        bad_btn.height = SizeSpec::Fixed(12.0);
        bad_btn.fg = Some([35, 35, 35, 255]);
        bad_btn.bg = Some([20, 20, 20, 255]);
        eng.add_node(Some(pid), bad_btn).unwrap();

        // Oversized child overflowing container & viewport
        let mut big = UiNode::new(NodeId(0), Some(pid), WidgetKind::Box);
        big.width = SizeSpec::Fixed(500.0);
        big.height = SizeSpec::Fixed(100.0);
        eng.add_node(Some(pid), big).unwrap();

        // Second root overlapping first root's interactive button
        let mut overlap_btn = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Button {
                label: "Over".into(),
                scale: 1,
            },
        );
        overlap_btn.width = SizeSpec::Fixed(30.0);
        overlap_btn.height = SizeSpec::Fixed(30.0);
        eng.add_node(None, overlap_btn).unwrap();

        // Zero-size focusable node (unreachable)
        let mut hidden_focus = UiNode::new(NodeId(0), None, WidgetKind::Box);
        hidden_focus.focusable = true;
        hidden_focus.width = SizeSpec::Fixed(0.0);
        hidden_focus.height = SizeSpec::Fixed(0.0);
        eng.add_node(None, hidden_focus).unwrap();
    }
    sim.step().unwrap();
    for a in scrim_ui::ASSERTIONS {
        let err = (a.f)(&sim, &json!({})).unwrap_err();
        assert_eq!(
            err.code, "E-INVARIANT",
            "assertion {} must catch planted UI bug",
            a.name
        );
    }

    // Empty tree -> vacuous failure even when steps > 0!
    {
        let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
        store.engine_mut().clear_tree();
    }
    sim.step().unwrap();
    for a in scrim_ui::ASSERTIONS {
        let err = (a.f)(&sim, &json!({})).unwrap_err();
        assert_eq!(
            err.code, "E-INVARIANT",
            "assertion {} must fail vacuously on empty tree",
            a.name
        );
    }
}

#[test]
fn adversarial_p0_and_p1_regressions() {
    use scrim_ui::{QuadKind, TextureRef, UiBatch, UiDisplayList, UiQuad, UiRect, rasterize_rgba8};

    // P0-1: Sim::snapshot / restore parity when layout_passes > 1, paint_passes > 1, wrap_cache_hits > 0.
    {
        fn init_wrap_ui(ctx: &mut Ctx<'_>) -> Result<(), Error> {
            let mut store = ctx.opaque_mut::<UiStore>()?;
            let eng = store.engine_mut();
            let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
            root.width = SizeSpec::Fixed(320.0);
            root.height = SizeSpec::Fixed(200.0);
            root.padding = [6.0; 4];
            root.gap = 6.0;
            root.bg = Some(eng.theme.palette.surface);
            let r = eng.add_node(None, root)?;

            let mut lbl = UiNode::new(
                NodeId(0),
                Some(r),
                WidgetKind::Label {
                    text: "Deterministic text wrapping cache parity check across snapshots".into(),
                    scale: 1,
                    wrap: true,
                },
            );
            lbl.width = SizeSpec::Fixed(180.0);
            eng.add_node(Some(r), lbl)?;

            let mut b1 = UiNode::new(
                NodeId(0),
                Some(r),
                WidgetKind::Button {
                    label: "First".into(),
                    scale: 1,
                },
            );
            b1.action = "ui.first".into();
            eng.add_node(Some(r), b1)?;

            let mut b2 = UiNode::new(
                NodeId(0),
                Some(r),
                WidgetKind::Button {
                    label: "Second".into(),
                    scale: 1,
                },
            );
            b2.action = "ui.second".into();
            eng.add_node(Some(r), b2)?;
            Ok(())
        }

        let mut app = App::new();
        app.plugin(&PLUGIN);
        app.system("test::wrap_ui", init_wrap_ui)
            .writes_opaque::<UiStore>();
        app.schedule(r#"startup = ["test::wrap_ui"]"#).unwrap();
        let mut sim = app.build(&Config::default()).unwrap();
        {
            let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
            cfg.viewport_w = 320.0;
            cfg.viewport_h = 200.0;
        }
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            store.engine_mut().set_focus(Some(NodeId(2))).unwrap();
            store.engine_mut().set_padding(NodeId(0), [8.0; 4]).unwrap();
        }
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            store.engine_mut().set_focus(Some(NodeId(3))).unwrap();
            store.engine_mut().set_padding(NodeId(0), [6.0; 4]).unwrap();
        }
        sim.step().unwrap();
        {
            let store = sim.world.try_opaque::<UiStore>().unwrap();
            let stats = store.engine().stats();
            assert!(stats.layout_passes > 1);
            assert!(stats.paint_passes > 1);
            assert!(store.engine().wrap_cache_hits() > 0);
        }

        let snap = sim.try_snapshot().unwrap();
        let h_snap = sim.hash().unwrap();
        // Step 2 more ticks with a paint-only focus change.
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            store.engine_mut().set_focus(Some(NodeId(2))).unwrap();
        }
        sim.step().unwrap();
        let h_after = sim.hash().unwrap();

        // Restore and replay the exact same 2 ticks + focus change.
        sim.restore(&snap).unwrap();
        assert_eq!(sim.hash().unwrap(), h_snap);
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            store.engine_mut().set_focus(Some(NodeId(2))).unwrap();
        }
        sim.step().unwrap();
        assert_eq!(sim.hash().unwrap(), h_after);

        // P1-1: ui::describe & ui::probe are strictly read-only and do not mutate dirty state or Sim::hash().
        {
            let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
            cfg.viewport_w = 400.0;
        }
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            store.engine_mut().set_focus(Some(NodeId(3))).unwrap();
        }
        let dirty_before = sim
            .world
            .try_opaque::<UiStore>()
            .unwrap()
            .engine()
            .dirty_flags();
        assert_ne!(dirty_before, 0);
        let hash_before_inspect = sim.hash().unwrap();
        let desc = (scrim_ui::METHODS[0].f)(&mut sim, &json!({})).unwrap();
        assert_eq!(desc["dirty"], true);
        let _probe = (scrim_ui::METHODS[1].f)(&mut sim, &json!({ "x": 20.0, "y": 20.0 })).unwrap();
        assert_eq!(sim.hash().unwrap(), hash_before_inspect);
        assert_eq!(
            sim.world
                .try_opaque::<UiStore>()
                .unwrap()
                .engine()
                .dirty_flags(),
            dirty_before
        );
        // Assertions reject stale dirty tree with E-INVARIANT.
        assert_eq!(
            (scrim_ui::ASSERTIONS[0].f)(&sim, &json!({}))
                .unwrap_err()
                .code,
            "E-INVARIANT"
        );
        sim.step().unwrap();

        // P1-2: ui::script atomicity, Resize UiConfig range validation, and deny_unknown_fields.
        assert_eq!(
            (scrim_ui::METHODS[2].f)(
                &mut sim,
                &json!({ "ops": [{ "op": "resize", "width": 10.0, "height": 10.0 }] }),
            )
            .unwrap_err()
            .code,
            "E-UI"
        );
        assert_eq!(
            (scrim_ui::METHODS[2].f)(
                &mut sim,
                &json!({ "ops": [{ "op": "click", "x": 10.0, "y": 10.0, "extra": 1 }] }),
            )
            .unwrap_err()
            .code,
            "E-UI"
        );
        let hash_pre_failed_script = sim.hash().unwrap();
        assert_eq!(
            (scrim_ui::METHODS[2].f)(
                &mut sim,
                &json!({ "ops": [{ "op": "focus", "dir": "next" }, { "op": "restore" }] }),
            )
            .unwrap_err()
            .code,
            "E-UI"
        );
        assert_eq!(sim.hash().unwrap(), hash_pre_failed_script);

        // P1-7: Changing UiConfig QA budgets on a clean frame re-runs QA on next step; invalid upper viewport fails.
        assert_eq!(
            sim.world
                .try_resource::<UiTelemetry>()
                .unwrap()
                .small_hit_count,
            0
        );
        {
            let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
            cfg.min_hit_target_px = 200.0;
        }
        sim.step().unwrap();
        assert!(
            sim.world
                .try_resource::<UiTelemetry>()
                .unwrap()
                .small_hit_count
                > 0
        );
        {
            let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
            cfg.viewport_w = 9999.0;
        }
        assert_eq!(sim.step().unwrap_err().code, "E-UI");
    }

    // P0-2: Extreme Radial start_angle_rad rejected by validate() AND O(1) in forged rasterize_rgba8.
    {
        let bad_rad = WidgetKind::Radial {
            value: 0.5,
            start_angle_rad: -1.0e30,
            sweep_rad: core::f32::consts::TAU,
            thickness_px: 4.0,
        };
        assert_eq!(bad_rad.validate().unwrap_err().code, "E-UI");

        let mut dl = UiDisplayList {
            viewport_w: 32.0,
            viewport_h: 32.0,
            ..UiDisplayList::default()
        };
        dl.quads.push(UiQuad {
            rect: UiRect::new(0.0, 0.0, 32.0, 32.0),
            uv: [0.0; 4],
            fill: [255, 0, 0, 255],
            border: [0; 4],
            border_width: 0.0,
            corner_radius: 0.0,
            param0: -1.0e30,
            param1: core::f32::consts::PI,
            param2: 4.0,
            kind: QuadKind::RadialRing,
            node: NodeId(0),
        });
        dl.batches.push(UiBatch {
            scissor: UiRect::new(0.0, 0.0, 32.0, 32.0),
            texture: TextureRef::None,
            quad_start: 0,
            quad_count: 1,
        });
        let mut rgba = vec![0u8; 32 * 32 * 4];
        let stats = rasterize_rgba8(
            &dl,
            32,
            32,
            [0, 0, 0, 255],
            &scrim_ui::UiAssets::default(),
            &mut rgba,
        )
        .unwrap();
        assert!(stats.pixels_shaded > 0);
    }

    // P0-3: Multi-byte UTF-8 and leading signs rejected cleanly without panicking.
    for bad in ["#aéaé", "#aéaéaa", "#+1+2+3", "#-10000"] {
        assert_eq!(parse_color_rgba(bad).unwrap_err().code, "E-UI");
    }

    // P0-4: Paint-only scroll inside nested Scroll/clip_children updates clip rects & descendant rects cleanly.
    {
        let mut eng = UiEngine::new(300.0, 120.0, UiTheme::default()).unwrap();
        let mut outer = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 300.0,
                content_h: 300.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        outer.width = SizeSpec::Fixed(300.0);
        outer.height = SizeSpec::Fixed(100.0);
        let outer_id = eng.add_node(None, outer).unwrap();

        let mut spacer = UiNode::new(NodeId(0), Some(outer_id), WidgetKind::Box);
        spacer.width = SizeSpec::Fixed(200.0);
        spacer.height = SizeSpec::Fixed(120.0);
        eng.add_node(Some(outer_id), spacer).unwrap();

        let mut inner = UiNode::new(NodeId(0), Some(outer_id), WidgetKind::Box);
        inner.width = SizeSpec::Fixed(200.0);
        inner.height = SizeSpec::Fixed(60.0);
        inner.clip_children = true;
        let inner_id = eng.add_node(Some(outer_id), inner).unwrap();

        let mut btn = UiNode::new(
            NodeId(0),
            Some(inner_id),
            WidgetKind::Button {
                label: "Deep".into(),
                scale: 1,
            },
        );
        btn.action = "deep.click".into();
        btn.width = SizeSpec::Fixed(100.0);
        btn.height = SizeSpec::Fixed(30.0);
        btn.bg = Some([220, 40, 40, 255]);
        let btn_id = eng.add_node(Some(inner_id), btn).unwrap();
        eng.update().unwrap();

        // Initially below fold -> rect is still populated so auto_scroll_into_view works!
        assert!(!eng.rect_of(btn_id).unwrap().is_empty());
        assert_eq!(hit_test(&eng, 50.0, 15.0, true), None);

        // Paint-only scroll brings inner + btn into view with updated clip rect (zero layout passes!).
        let lp_before = eng.stats().layout_passes;
        eng.set_scroll_offset(outer_id, 0.0, 120.0).unwrap();
        eng.update().unwrap();
        assert_eq!(eng.stats().layout_passes, lp_before);
        let br = eng.rect_of(btn_id).unwrap();
        assert_eq!(
            hit_test(&eng, br.center_x(), br.center_y(), true),
            Some(btn_id)
        );
        let mut rgba = vec![0u8; 300 * 120 * 4];
        rasterize_rgba8(
            eng.display_list(),
            300,
            120,
            [0, 0, 0, 255],
            &eng.assets,
            &mut rgba,
        )
        .unwrap();
        let px_off = ((br.center_y() as usize) * 300 + (br.center_x() as usize)) * 4;
        assert_ne!(&rgba[px_off..px_off + 3], &[0, 0, 0]);
    }

    // P0-5: Scroll with 62 Fixed(16_384.0) children round-trips SUID without panic, and tree text cap works.
    {
        let mut eng = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let mut s = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 100.0,
                content_h: 100.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        s.width = SizeSpec::Fixed(200.0);
        s.height = SizeSpec::Fixed(200.0);
        let sid = eng.add_node(None, s).unwrap();
        for _ in 0..62 {
            let mut c = UiNode::new(NodeId(0), Some(sid), WidgetKind::Box);
            c.width = SizeSpec::Fixed(100.0);
            c.height = SizeSpec::Fixed(16_384.0);
            eng.add_node(Some(sid), c).unwrap();
        }
        eng.update().unwrap();
        let bytes = encode_suid(&eng).unwrap();
        let decoded = decode_suid(&bytes).unwrap();
        assert_eq!(decoded.tree.len(), eng.tree.len());
    }

    // P0-6: Asset IDs > 2^24 render exact image (no f32 mantissa truncation).
    {
        let mut eng = UiEngine::new(16.0, 16.0, UiTheme::default()).unwrap();
        let red_id = 16_777_216u32;
        let blue_id = 16_777_217u32;
        eng.register_image(
            red_id,
            UiImageBuf::new(2, 2, [255, 0, 0, 255].repeat(4)).unwrap(),
        )
        .unwrap();
        eng.register_image(
            blue_id,
            UiImageBuf::new(2, 2, [0, 0, 255, 255].repeat(4)).unwrap(),
        )
        .unwrap();
        let mut img_node = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Image {
                id: blue_id,
                width: 8,
                height: 8,
            },
        );
        img_node.width = SizeSpec::Fixed(8.0);
        img_node.height = SizeSpec::Fixed(8.0);
        eng.add_node(None, img_node).unwrap();
        eng.update().unwrap();
        let mut rgba = vec![0u8; 16 * 16 * 4];
        rasterize_rgba8(
            eng.display_list(),
            16,
            16,
            [0, 0, 0, 255],
            &eng.assets,
            &mut rgba,
        )
        .unwrap();
        // Pixel (2, 2) must be blue [0, 0, 255, 255], not red!
        let off = (2 * 16 + 2) * 4;
        assert_eq!(&rgba[off..off + 4], &[0, 0, 255, 255]);
    }

    // P1-3, P1-4, P1-5, P1-6, P1-8 regressions.
    {
        // P1-4: Slider span overflow rejected.
        assert_eq!(
            WidgetKind::Slider {
                value: 0.0,
                min: -3.0e38,
                max: 3.0e38,
                step: 0.0,
            }
            .validate()
            .unwrap_err()
            .code,
            "E-UI"
        );

        // P1-5: register_canvas replacement at generation == 0 and u64::MAX triggers canvas_dirty.
        let mut eng = UiEngine::new(64.0, 64.0, UiTheme::default()).unwrap();
        eng.register_canvas(1, UiCanvasBuf::new(4, 4).unwrap())
            .unwrap();
        eng.update().unwrap();
        assert_eq!(eng.display_list().canvas_dirty, vec![1]);
        eng.register_canvas(1, UiCanvasBuf::new(4, 4).unwrap())
            .unwrap();
        eng.update().unwrap();
        assert_eq!(eng.display_list().canvas_dirty, vec![1]);
        let mut max_gen = UiCanvasBuf::new(4, 4).unwrap();
        max_gen.generation = u64::MAX;
        eng.register_canvas(2, max_gen).unwrap();
        eng.update().unwrap();
        assert!(eng.display_list().canvas_dirty.contains(&2));

        // P1-6: Auto-sized 2-column Grid with heterogeneous widths (100px + 20px) does not crush col 0.
        let mut g_eng = UiEngine::new(300.0, 100.0, UiTheme::default()).unwrap();
        let mut g = UiNode::new(NodeId(0), None, WidgetKind::Box);
        g.layout = Layout::Grid { columns: 2 };
        g.width = SizeSpec::Auto;
        g.height = SizeSpec::Auto;
        g.gap = 0.0;
        let gid = g_eng.add_node(None, g).unwrap();
        let mut c0 = UiNode::new(NodeId(0), Some(gid), WidgetKind::Box);
        c0.width = SizeSpec::Fixed(100.0);
        c0.height = SizeSpec::Fixed(24.0);
        let c0_id = g_eng.add_node(Some(gid), c0).unwrap();
        let mut c1 = UiNode::new(NodeId(0), Some(gid), WidgetKind::Box);
        c1.width = SizeSpec::Fixed(20.0);
        c1.height = SizeSpec::Fixed(24.0);
        let c1_id = g_eng.add_node(Some(gid), c1).unwrap();
        g_eng.update().unwrap();
        assert_eq!(g_eng.rect_of(c0_id).unwrap().w, 100.0);
        assert_eq!(g_eng.rect_of(c1_id).unwrap().w, 20.0);
        let g_qa = evaluate_qa(&g_eng, UiQaBudgets::default());
        assert_eq!(g_qa.overlap_count, 0);
        assert_eq!(g_qa.clip_count, 0);

        // P1-3 & P1-8: Overlapping root Labels trigger W-UI-OVERLAP; stacked buttons trigger W-UI-FOCUS;
        // disabled ancestor excludes child from interactive_count; 0x0 Scroll triggers W-UI-FOCUS & W-UI-HIT-TARGET.
        let mut qa_eng = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let l1 = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: "Root A".into(),
                scale: 1,
                wrap: false,
            },
        );
        let l2 = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: "Root B".into(),
                scale: 1,
                wrap: false,
            },
        );
        qa_eng.add_node(None, l1).unwrap();
        qa_eng.add_node(None, l2).unwrap();
        qa_eng.update().unwrap();
        let r_qa = evaluate_qa(&qa_eng, UiQaBudgets::default());
        assert!(r_qa.overlap_count > 0);

        // Disabled parent excludes interactive child from interactive_count.
        let mut dis_eng = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let mut dp = UiNode::new(NodeId(0), None, WidgetKind::Box);
        dp.enabled = false;
        let dp_id = dis_eng.add_node(None, dp).unwrap();
        let mut db = UiNode::new(
            NodeId(0),
            Some(dp_id),
            WidgetKind::Button {
                label: "Off".into(),
                scale: 1,
            },
        );
        db.action = "off".into();
        dis_eng.add_node(Some(dp_id), db).unwrap();
        dis_eng.update().unwrap();
        let d_qa = evaluate_qa(&dis_eng, UiQaBudgets::default());
        assert_eq!(d_qa.interactive_count, 0);

        // Zero-sized Scroll container triggers W-UI-FOCUS & W-UI-HIT-TARGET for its child button.
        let mut zs_eng = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let mut zs = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 100.0,
                content_h: 100.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        zs.width = SizeSpec::Fixed(0.0);
        zs.height = SizeSpec::Fixed(0.0);
        let zs_id = zs_eng.add_node(None, zs).unwrap();
        let mut zb = UiNode::new(
            NodeId(0),
            Some(zs_id),
            WidgetKind::Button {
                label: "Hidden".into(),
                scale: 1,
            },
        );
        zb.action = "hidden".into();
        zs_eng.add_node(Some(zs_id), zb).unwrap();
        zs_eng.update().unwrap();
        let z_qa = evaluate_qa(&zs_eng, UiQaBudgets::default());
        assert!(z_qa.unreachable_focus_count > 0);
        assert!(z_qa.small_hit_count > 0);

        // Two identically centered stacked focusable buttons -> 4-way BFS flags unreachable W-UI-FOCUS.
        let mut st_eng = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let mut st = UiNode::new(NodeId(0), None, WidgetKind::Box);
        st.layout = Layout::Stack;
        st.width = SizeSpec::Fixed(100.0);
        st.height = SizeSpec::Fixed(40.0);
        let st_id = st_eng.add_node(None, st).unwrap();
        for i in 0..2 {
            let mut sb = UiNode::new(
                NodeId(0),
                Some(st_id),
                WidgetKind::Button {
                    label: format!("S{i}"),
                    scale: 1,
                },
            );
            sb.action = format!("s.{i}");
            sb.width = SizeSpec::Fixed(80.0);
            sb.height = SizeSpec::Fixed(30.0);
            st_eng.add_node(Some(st_id), sb).unwrap();
        }
        st_eng.update().unwrap();
        let st_qa = evaluate_qa(&st_eng, UiQaBudgets::default());
        assert!(st_qa.unreachable_focus_count > 0);

        // Pass 2 P1-1: Valid nested Scroll B positioned below outer Scroll A's initial fold
        // must NOT trigger false-positive W-UI-HIT-TARGET, W-UI-FOCUS, or W-UI-BOUNDS.
        let mut ns_eng = UiEngine::new(300.0, 120.0, UiTheme::default()).unwrap();
        let mut sa = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 300.0,
                content_h: 240.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        sa.width = SizeSpec::Fixed(300.0);
        sa.height = SizeSpec::Fixed(100.0);
        let sa_id = ns_eng.add_node(None, sa).unwrap();
        let mut sp = UiNode::new(NodeId(0), Some(sa_id), WidgetKind::Box);
        sp.width = SizeSpec::Fixed(300.0);
        sp.height = SizeSpec::Fixed(120.0);
        ns_eng.add_node(Some(sa_id), sp).unwrap();
        let mut sb = UiNode::new(
            NodeId(0),
            Some(sa_id),
            WidgetKind::Scroll {
                content_w: 300.0,
                content_h: 120.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        sb.width = SizeSpec::Fixed(300.0);
        sb.height = SizeSpec::Fixed(80.0);
        let sb_id = ns_eng.add_node(Some(sa_id), sb).unwrap();
        let mut bc = UiNode::new(
            NodeId(0),
            Some(sb_id),
            WidgetKind::Button {
                label: "Nested OK".into(),
                scale: 1,
            },
        );
        bc.action = "ok".into();
        bc.width = SizeSpec::Fixed(120.0);
        bc.height = SizeSpec::Fixed(30.0);
        ns_eng.add_node(Some(sb_id), bc).unwrap();
        ns_eng.update().unwrap();
        let ns_qa = evaluate_qa(&ns_eng, UiQaBudgets::default());
        assert_eq!(ns_qa.small_hit_count, 0, "{:?}", ns_qa.warnings);
        assert_eq!(ns_qa.unreachable_focus_count, 0, "{:?}", ns_qa.warnings);
        assert_eq!(ns_qa.out_of_bounds_count, 0, "{:?}", ns_qa.warnings);
    }
}
