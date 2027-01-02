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

#[test]
fn wrap_cache_arena_overflow_preserves_all_spans_and_snapshot_determinism() {
    use scrim_ui::{DIRTY_ALL, MAX_TEXT_BYTES, MAX_WRAP_SPANS, TextWrapCache};

    // Helper: resets `cache` and populates exactly `target_spans` spans (< MAX_WRAP_SPANS).
    let fill_exact = |cache: &mut TextWrapCache, target_spans: usize| {
        assert!(target_spans > 0 && target_spans < MAX_WRAP_SPANS);
        cache.clear();
        let filler = "\n".repeat(target_spans - 1);
        let (s, len, _) = cache.wrap_lines(&filler, f32::INFINITY, 1, 1.0, false);
        assert_eq!((s, len), (0, target_spans));
    };

    // 1. Direct TextWrapCache boundary checks (all forced-overflow checks assert `start == 0`
    //    and `misses == before + 1` so a test that silently fits cannot pass vacuously).
    let mut fresh = TextWrapCache::with_capacity();
    let max_nl = "\n".repeat(MAX_TEXT_BYTES);
    let (s_fresh, len_fresh, w_fresh) = fresh.wrap_lines(&max_nl, f32::INFINITY, 1, 1.0, false);
    assert_eq!((s_fresh, len_fresh), (0, MAX_TEXT_BYTES + 1));
    assert_eq!(fresh.spans(s_fresh, len_fresh).len(), MAX_TEXT_BYTES + 1);
    assert_eq!(w_fresh, 0.0);

    let mut warm = TextWrapCache::with_capacity();

    // 1a. Non-empty `!max_width.is_finite()` overflow: exactly 64 free slots (`32_704` used),
    //     wrapping a 65-line label crosses `MAX_WRAP_SPANS` on its 65th span and resets to 0.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 64);
    let misses_before = warm.misses;
    let lines_65 = "x\n".repeat(64) + "x";
    let (s_65, len_65, w_65) = warm.wrap_lines(&lines_65, f32::INFINITY, 1, 1.0, false);
    let (fs_65, flen_65, fw_65) = fresh.wrap_lines(&lines_65, f32::INFINITY, 1, 1.0, false);
    assert_eq!(
        s_65, 0,
        "65-line wrap with 64 free slots must trigger arena reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(len_65, 65);
    assert_eq!(len_65, flen_65);
    assert_eq!(w_65.to_bits(), fw_65.to_bits());
    assert_eq!(warm.spans(s_65, len_65), fresh.spans(fs_65, flen_65));

    // 1b. Word-boundary flush (`line_chars > 0 && cand_w > max_width`) crossing `MAX_WRAP_SPANS`:
    //     1 free slot left; `"aa bb cc"` at max_width = 14.0 flushes `"aa"` into slot 32_767 and
    //     overflows when flushing `"bb"`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 1);
    let misses_before = warm.misses;
    let (s_wb, len_wb, w_wb) = warm.wrap_lines("aa bb cc", 14.0, 1, 1.0, true);
    let (fs_wb, flen_wb, fw_wb) = fresh.wrap_lines("aa bb cc", 14.0, 1, 1.0, true);
    assert_eq!(
        s_wb, 0,
        "word-boundary flush overflow must trigger arena reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(len_wb, 3);
    assert_eq!(len_wb, flen_wb);
    assert_eq!(w_wb.to_bits(), fw_wb.to_bits());
    assert_eq!(warm.spans(s_wb, len_wb), fresh.spans(fs_wb, flen_wb));

    // 1c. Final paragraph flush (`line_chars > 0`) crossing `MAX_WRAP_SPANS`:
    //     1 free slot left; `"hello\nworld"` wraps into 2 spans, overflowing on `"world"`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 1);
    let misses_before = warm.misses;
    let (s_fin, len_fin, w_fin) = warm.wrap_lines("hello\nworld", 200.0, 1, 1.0, true);
    let (fs_fin, flen_fin, fw_fin) = fresh.wrap_lines("hello\nworld", 200.0, 1, 1.0, true);
    assert_eq!(
        s_fin, 0,
        "final-line flush overflow must trigger arena reset"
    );
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(len_fin, 2);
    assert_eq!(w_fin.to_bits(), fw_fin.to_bits());
    assert_eq!(warm.spans(s_fin, len_fin), fresh.spans(fs_fin, flen_fin));

    // 1d. Character-split long word crossing `MAX_WRAP_SPANS`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 64);
    let misses_before = warm.misses;
    let long_word = "W".repeat(120);
    let (s_w, len_w, w_w) = warm.wrap_lines(&long_word, 6.0, 1, 1.0, true);
    let (fs_w, flen_w, fw_w) = fresh.wrap_lines(&long_word, 6.0, 1, 1.0, true);
    assert_eq!(s_w, 0, "char-split word overflow must trigger arena reset");
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(len_w, 120);
    assert_eq!(len_w, flen_w);
    assert_eq!(w_w.to_bits(), fw_w.to_bits());
    assert_eq!(warm.spans(s_w, len_w), fresh.spans(fs_w, flen_w));

    // 1e. Whitespace-only paragraphs crossing `MAX_WRAP_SPANS`.
    fill_exact(&mut warm, MAX_WRAP_SPANS - 64);
    let misses_before = warm.misses;
    let ws_lines = "   \n".repeat(90);
    let (s_ws, len_ws, w_ws) = warm.wrap_lines(&ws_lines, 20.0, 1, 1.0, true);
    let (fs_ws, flen_ws, fw_ws) = fresh.wrap_lines(&ws_lines, 20.0, 1, 1.0, true);
    assert_eq!(s_ws, 0, "whitespace-only overflow must trigger arena reset");
    assert_eq!(warm.misses, misses_before + 1);
    assert_eq!(len_ws, 91);
    assert_eq!(w_ws.to_bits(), fw_ws.to_bits());
    assert_eq!(warm.spans(s_ws, len_ws), fresh.spans(fs_ws, flen_ws));

    // 1f. Exact `MAX_WRAP_SPANS` (`32_768`) boundary: fits untruncated and IS cached (both from
    //     empty `start_idx == 0` and via retry from `start_idx == 1`), whereas `32_769` spans
    //     returns `(0, MAX_WRAP_SPANS, full_max_w)` identically across occupancies and is NOT cached.
    let exact_cap = "\n".repeat(MAX_WRAP_SPANS - 1);
    warm.clear();
    let (es0, elen0, _) = warm.wrap_lines(&exact_cap, f32::INFINITY, 1, 1.0, false);
    assert_eq!((es0, elen0), (0, MAX_WRAP_SPANS));
    let hits_before = warm.hits;
    let (es_hit, elen_hit, _) = warm.wrap_lines(&exact_cap, f32::INFINITY, 1, 1.0, false);
    assert_eq!((es_hit, elen_hit), (0, MAX_WRAP_SPANS));
    assert_eq!(
        warm.hits,
        hits_before + 1,
        "exact MAX_WRAP_SPANS entry must be cached"
    );

    fill_exact(&mut warm, 1);
    let (es_retry, elen_retry, _) = warm.wrap_lines(&exact_cap, f32::INFINITY, 1, 1.0, false);
    assert_eq!((es_retry, elen_retry), (0, MAX_WRAP_SPANS));
    let hits_before = warm.hits;
    let _ = warm.wrap_lines(&exact_cap, f32::INFINITY, 1, 1.0, false);
    assert_eq!(
        warm.hits,
        hits_before + 1,
        "exact MAX_WRAP_SPANS entry obtained via retry must be cached"
    );

    // Oversized direct calls (`> MAX_WRAP_SPANS` spans) must still continue measuring full
    // `max_line_w` after the arena fills (`stop_on_truncate == false`) across every flush site,
    // return identical prefix spans regardless of prior occupancy, and never cache truncated data.
    let mut empty_for_huge = TextWrapCache::with_capacity();
    let expected_wide_w = empty_for_huge
        .wrap_lines("WIDE_TAIL", f32::INFINITY, 1, 1.0, false)
        .2;
    assert_eq!(expected_wide_w, 53.0);

    // Non-finite: span 32_768 fails at `para.is_empty()`, span 32_769 ("a") fails at
    // `!max_width.is_finite()`, and span 32_770 ("WIDE_TAIL") must still update `max_line_w`.
    let over_nonfinite = format!("{}\na\nWIDE_TAIL", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 5);
    empty_for_huge.clear();
    let (hs_a, hlen_a, hw_a) = warm.wrap_lines(&over_nonfinite, f32::INFINITY, 1, 1.0, false);
    let (hs_b, hlen_b, hw_b) =
        empty_for_huge.wrap_lines(&over_nonfinite, f32::INFINITY, 1, 1.0, false);
    assert_eq!((hs_a, hlen_a), (0, MAX_WRAP_SPANS));
    assert_eq!((hs_b, hlen_b), (0, MAX_WRAP_SPANS));
    assert_eq!(hw_a, expected_wide_w);
    assert_eq!(hw_a.to_bits(), hw_b.to_bits());
    assert_eq!(
        warm.spans(hs_a, hlen_a),
        empty_for_huge.spans(hs_b, hlen_b),
        "oversized span prefix must be identical regardless of prior occupancy"
    );
    let hits_before = warm.hits;
    let (_, hlen_again, hw_again) = warm.wrap_lines(&over_nonfinite, f32::INFINITY, 1, 1.0, false);
    assert_eq!(hlen_again, MAX_WRAP_SPANS);
    assert_eq!(hw_again, expected_wide_w);
    assert_eq!(
        warm.hits, hits_before,
        "truncated oversized wrap must never be cached"
    );

    // Finite wrap=true: whitespace-only flush ("   ") and final-line flush ("a") both fail after
    // arena saturation, yet "WIDE_TAIL" must still establish exact `max_line_w = 53.0`.
    let over_ws_final = format!("{}   \na\nWIDE_TAIL", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 7);
    empty_for_huge.clear();
    let (hs_a, hlen_a, hw_a) = warm.wrap_lines(&over_ws_final, 200.0, 1, 1.0, true);
    let (hs_b, hlen_b, hw_b) = empty_for_huge.wrap_lines(&over_ws_final, 200.0, 1, 1.0, true);
    assert_eq!((hs_a, hlen_a), (0, MAX_WRAP_SPANS));
    assert_eq!((hs_b, hlen_b), (0, MAX_WRAP_SPANS));
    assert_eq!(hw_a, expected_wide_w);
    assert_eq!(hw_a.to_bits(), hw_b.to_bits());
    assert_eq!(warm.spans(hs_a, hlen_a), empty_for_huge.spans(hs_b, hlen_b));
    let hits_before = warm.hits;
    let _ = warm.wrap_lines(&over_ws_final, 200.0, 1, 1.0, true);
    assert_eq!(warm.hits, hits_before);

    // Finite wrap=true word-boundary flush ("a b" at max_width=14.0 flushes "a"=5.0 at word
    // boundary, then "b"=5.0, then "bb"=11.0 must still update `max_line_w = 11.0`).
    let over_word_wrap = format!("{}a b\nbb", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 9);
    empty_for_huge.clear();
    let (hs_a, hlen_a, hw_a) = warm.wrap_lines(&over_word_wrap, 14.0, 1, 1.0, true);
    let (hs_b, hlen_b, hw_b) = empty_for_huge.wrap_lines(&over_word_wrap, 14.0, 1, 1.0, true);
    assert_eq!((hs_a, hlen_a), (0, MAX_WRAP_SPANS));
    assert_eq!((hs_b, hlen_b), (0, MAX_WRAP_SPANS));
    assert_eq!(hw_a, 11.0);
    assert_eq!(hw_a.to_bits(), hw_b.to_bits());
    assert_eq!(warm.spans(hs_a, hlen_a), empty_for_huge.spans(hs_b, hlen_b));
    let hits_before = warm.hits;
    let _ = warm.wrap_lines(&over_word_wrap, 14.0, 1, 1.0, true);
    assert_eq!(warm.hits, hits_before);

    // Finite wrap=true char-split flush on saturated arena ("aaa" at max_width=14.0 -> "aa"+"a").
    let over_char_split = format!("{}aaa", "\n".repeat(MAX_WRAP_SPANS));
    fill_exact(&mut warm, 11);
    empty_for_huge.clear();
    let (hs_a, hlen_a, hw_a) = warm.wrap_lines(&over_char_split, 14.0, 1, 1.0, true);
    let (hs_b, hlen_b, hw_b) = empty_for_huge.wrap_lines(&over_char_split, 14.0, 1, 1.0, true);
    assert_eq!((hs_a, hlen_a), (0, MAX_WRAP_SPANS));
    assert_eq!((hs_b, hlen_b), (0, MAX_WRAP_SPANS));
    assert_eq!(hw_a, 11.0);
    assert_eq!(hw_a.to_bits(), hw_b.to_bits());
    assert_eq!(warm.spans(hs_a, hlen_a), empty_for_huge.spans(hs_b, hlen_b));
    let hits_before = warm.hits;
    let _ = warm.wrap_lines(&over_char_split, 14.0, 1, 1.0, true);
    assert_eq!(warm.hits, hits_before);

    let (ns, nlen, _) = warm.wrap_lines("hello\nworld", f32::INFINITY, 1, 1.0, false);
    assert_eq!((ns, nlen), (0, 2));

    // 2. Full Sim::snapshot() / Sim::restore() determinism repro where combined active label
    //    spans (16,385 + 8,193 + 8,193 + 120 wrapped = 32,891) strictly exceed MAX_WRAP_SPANS
    //    (32,768) and measurement order differs between live visibility toggle vs. SUID restore.
    let mut app = App::new();
    app.plugin(&PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    let (n0, n1, n2, n3) = {
        let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
        let eng = store.engine_mut();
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

        let l1 = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: "b\n".repeat(MAX_TEXT_BYTES / 2),
                scale: 1,
                wrap: false,
            },
        );
        let n1 = eng.add_node(None, l1).unwrap();

        let l2 = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: "c\n".repeat(MAX_TEXT_BYTES / 2),
                scale: 1,
                wrap: false,
            },
        );
        let n2 = eng.add_node(None, l2).unwrap();

        // Narrow `wrap: true` label producing 120 wrapped lines.
        let mut l3 = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: "Z".repeat(120),
                scale: 1,
                wrap: true,
            },
        );
        l3.width = SizeSpec::Fixed(6.0);
        let n3 = eng.add_node(None, l3).unwrap();
        (n0, n1, n2, n3)
    };

    // Tick 1: measure n1, n2, n3 first while n0 is hidden.
    sim.step().unwrap();
    // Tick 2: make n0 visible so n0 is measured after n1/n2/n3 into a populated wrap_cache.
    {
        let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
        let eng = store.engine_mut();
        eng.tree.get_mut(n0).unwrap().visible = true;
        eng.mark_dirty(DIRTY_ALL);
    }
    sim.step().unwrap();

    let snap = sim.try_snapshot().unwrap();
    let hash_live = sim.hash().unwrap();
    let tel_live = sim.world.try_resource::<UiTelemetry>().unwrap().clone();
    let (rects_live, quads_live, expected_heights) = {
        let store = sim.world.try_opaque::<UiStore>().unwrap();
        let eng = store.engine();
        let gap = eng.theme.typography.line_gap_px;
        let exp_n0 = (MAX_TEXT_BYTES as f32 + 1.0) * 7.0 + (MAX_TEXT_BYTES as f32) * gap;
        let exp_half =
            ((MAX_TEXT_BYTES / 2) as f32 + 1.0) * 7.0 + ((MAX_TEXT_BYTES / 2) as f32) * gap;
        let exp_n3 = 120.0 * 7.0 + 119.0 * gap;
        (
            [
                eng.rect_of(n0).unwrap(),
                eng.rect_of(n1).unwrap(),
                eng.rect_of(n2).unwrap(),
                eng.rect_of(n3).unwrap(),
            ],
            eng.display_list().quads.clone(),
            [exp_n0, exp_half, exp_half, exp_n3],
        )
    };
    assert_eq!(
        rects_live[0].h, expected_heights[0],
        "n0 height must reflect all MAX_TEXT_BYTES + 1 lines without truncation"
    );
    assert_eq!(
        rects_live[1].h, expected_heights[1],
        "n1 height must reflect all MAX_TEXT_BYTES/2 + 1 lines without truncation"
    );
    assert_eq!(
        rects_live[2].h, expected_heights[2],
        "n2 height must reflect all MAX_TEXT_BYTES/2 + 1 lines without truncation"
    );
    assert_eq!(
        rects_live[3].h, expected_heights[3],
        "n3 height must reflect all 120 wrapped lines without truncation"
    );
    // Default UiConfig viewport is 1280x720; built-in line pitch is 7 + 3 = 10 px,
    // so exactly 72 lines (y = 0, 10, ..., 710) per non-empty label intersect the viewport.
    assert_eq!(
        tel_live.quad_count,
        (72 * 3) as u32,
        "all 72 visible lines across n1, n2, n3 must be emitted while off-viewport lines are culled"
    );

    // Restore into a fresh Sim (empty wrap_cache measures n0, n1, n2, n3 in root order).
    let mut restored = app.build(&Config::default()).unwrap();
    restored.restore(&snap).unwrap();
    assert_eq!(restored.hash().unwrap(), hash_live);
    let tel_restored = restored
        .world
        .try_resource::<UiTelemetry>()
        .unwrap()
        .clone();
    assert_eq!(tel_restored.quad_count, tel_live.quad_count);
    let (rects_restored, quads_restored) = {
        let store = restored.world.try_opaque::<UiStore>().unwrap();
        let eng = store.engine();
        (
            [
                eng.rect_of(n0).unwrap(),
                eng.rect_of(n1).unwrap(),
                eng.rect_of(n2).unwrap(),
                eng.rect_of(n3).unwrap(),
            ],
            eng.display_list().quads.clone(),
        )
    };
    assert_eq!(rects_restored, rects_live);
    assert_eq!(quads_restored, quads_live);

    // Step one more tick on both to confirm continued parity after restore.
    sim.step().unwrap();
    restored.step().unwrap();
    assert_eq!(restored.hash().unwrap(), sim.hash().unwrap());

    // Also prove tail lines of `sn1` ('b' line 8191) and `sn3` ('Z' line 119) paint cleanly
    // when scrolled into view after genuinely overflowing `MAX_WRAP_SPANS` (32,891 > 32,768).
    let mut sc_eng = UiEngine::new(320.0, 200.0, UiTheme::default()).unwrap();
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
    let sc_id = sc_eng.add_node(None, sc).unwrap();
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
    let sn0_id = sc_eng.add_node(Some(sc_id), sn0).unwrap();
    let sn1 = sc_eng
        .add_node(
            Some(sc_id),
            UiNode::new(
                NodeId(0),
                Some(sc_id),
                WidgetKind::Label {
                    text: "b\n".repeat(MAX_TEXT_BYTES / 2),
                    scale: 1,
                    wrap: false,
                },
            ),
        )
        .unwrap();
    let _sn2 = sc_eng
        .add_node(
            Some(sc_id),
            UiNode::new(
                NodeId(0),
                Some(sc_id),
                WidgetKind::Label {
                    text: "c\n".repeat(MAX_TEXT_BYTES / 2),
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
            text: "Z".repeat(120),
            scale: 1,
            wrap: true,
        },
    );
    sn3_node.width = SizeSpec::Fixed(6.0);
    let sn3 = sc_eng.add_node(Some(sc_id), sn3_node).unwrap();
    sc_eng.update().unwrap();

    // Scroll to the tail of `sn1` (past sn0 + sn1 - 200 px) and verify final 'b' lines paint.
    let sn1_tail_off = sc_eng.rect_of(sn0_id).unwrap().h + sc_eng.rect_of(sn1).unwrap().h - 200.0;
    sc_eng.set_scroll_offset(sc_id, 0.0, sn1_tail_off).unwrap();
    sc_eng.update().unwrap();
    let b_idx = (b'b' - 32) as f32;
    let sn1_tail: Vec<_> = sc_eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == sn1 && q.kind == scrim_ui::QuadKind::Glyph && q.param0 == b_idx)
        .collect();
    assert!(
        sn1_tail.len() >= 18,
        "scrolling to sn1 tail after MAX_WRAP_SPANS overflow must paint tail 'b' lines, got {}",
        sn1_tail.len()
    );
    assert!(
        sn1_tail
            .iter()
            .any(|q| q.rect.y >= 175.0 && q.rect.y < 200.0),
        "sn1's final 'b' line must reach the bottom of the 200px scroll viewport"
    );

    // Scroll to the very bottom and verify `sn3`'s final wrapped 'Z' tail lines paint.
    sc_eng.set_scroll_offset(sc_id, 0.0, 1_000_000.0).unwrap();
    sc_eng.update().unwrap();
    let z_idx = (b'Z' - 32) as f32;
    let sn3_tail: Vec<_> = sc_eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.node == sn3 && q.kind == scrim_ui::QuadKind::Glyph && q.param0 == z_idx)
        .collect();
    assert!(
        sn3_tail.len() >= 18,
        "scrolling to bottom after MAX_WRAP_SPANS overflow must paint tail 'Z' lines of sn3, got {}",
        sn3_tail.len()
    );
    assert!(
        sn3_tail
            .iter()
            .any(|q| q.rect.y >= 185.0 && q.rect.y < 200.0),
        "sn3's final 'Z' line must reach the bottom of the 200px scroll viewport"
    );
}

#[test]
fn issue_373_fractional_scroll_restore_matches_paint_only_layout_hit_and_raster() {
    let assert_rect_bits_eq = |a: scrim_ui::UiRect, b: scrim_ui::UiRect, label: &str| {
        assert_eq!(
            (a.x.to_bits(), a.y.to_bits(), a.w.to_bits(), a.h.to_bits()),
            (b.x.to_bits(), b.y.to_bits(), b.w.to_bits(), b.h.to_bits()),
            "{label}: {a:?} vs {b:?}"
        );
    };
    let assert_quads_bits_eq = |a: &[scrim_ui::UiQuad], b: &[scrim_ui::UiQuad], label: &str| {
        assert_eq!(a.len(), b.len(), "{label}: quad count mismatch");
        for (qi, (qa, qb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(qa.kind, qb.kind, "{label} quad[{qi}].kind");
            assert_eq!(qa.node, qb.node, "{label} quad[{qi}].node");
            assert_eq!(qa.fill, qb.fill, "{label} quad[{qi}].fill");
            assert_eq!(qa.border, qb.border, "{label} quad[{qi}].border");
            assert_rect_bits_eq(qa.rect, qb.rect, &format!("{label} quad[{qi}].rect"));
            assert_eq!(
                qa.uv.map(f32::to_bits),
                qb.uv.map(f32::to_bits),
                "{label} quad[{qi}].uv"
            );
            assert_eq!(
                (
                    qa.border_width.to_bits(),
                    qa.corner_radius.to_bits(),
                    qa.param0.to_bits(),
                    qa.param1.to_bits(),
                    qa.param2.to_bits(),
                ),
                (
                    qb.border_width.to_bits(),
                    qb.corner_radius.to_bits(),
                    qb.param0.to_bits(),
                    qb.param1.to_bits(),
                    qb.param2.to_bits(),
                ),
                "{label} quad[{qi}] float params"
            );
        }
    };

    // 1. Exact Issue #373 reproduction: fractional scroll + SUID round-trip must produce
    //    bit-identical rects, hit testing, and RGBA raster output.
    {
        let mut ui = UiEngine::new(100.0, 40.0, UiTheme::default()).unwrap();
        let mut scroll = UiNode::new(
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
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        let mut btns = Vec::new();
        for _ in 0..4 {
            let mut n = UiNode::new(
                NodeId(0),
                Some(root),
                WidgetKind::Button {
                    label: "abc".into(),
                    scale: 1,
                },
            );
            n.height = SizeSpec::Fixed(17.1);
            n.width = SizeSpec::Grow(1.0);
            btns.push(ui.add_node(Some(root), n).unwrap());
        }
        ui.update().unwrap();
        let applied = ui.set_scroll_offset(root, 0.0, 12.8).unwrap();
        assert_eq!(applied, (0.0, 12.8));
        ui.update().unwrap();
        assert_eq!(ui.stats().layout_passes, 1);
        assert_eq!(ui.stats().paint_passes, 2);

        let bytes = encode_suid(&ui).unwrap();
        let mut restored = decode_suid(&bytes).unwrap();
        restored.update().unwrap();
        assert_eq!(bytes, encode_suid(&restored).unwrap());

        assert_eq!(
            ui.rect_of(btns[3]).unwrap().y.to_bits(),
            38.500004_f32.to_bits(),
            "fourth button y must equal exact canonical content-minus-scroll value"
        );
        for &b in &btns {
            assert_rect_bits_eq(
                ui.rect_of(b).unwrap(),
                restored.rect_of(b).unwrap(),
                "repro rect",
            );
            assert_rect_bits_eq(
                ui.clip_rect_of(b).unwrap(),
                restored.clip_rect_of(b).unwrap(),
                "repro clip",
            );
        }
        assert_quads_bits_eq(
            &ui.display_list().quads,
            &restored.display_list().quads,
            "repro",
        );
        assert_eq!(hit_test(&ui, 50.0, 38.5, true), None);
        assert_eq!(
            hit_test(&ui, 50.0, 38.5, true),
            hit_test(&restored, 50.0, 38.5, true)
        );
        let rgba_live = ui.render_image(100, 40, [0; 4]).unwrap().rgba;
        let rgba_restored = restored.render_image(100, 40, [0; 4]).unwrap().rgba;
        assert_eq!(
            rgba_live, rgba_restored,
            "raster output must have 0 changed pixels"
        );

        // Scrolling back to 0.0 must also stay bit-identical after another restore.
        let zeroed = ui.set_scroll_offset(root, 0.0, 0.0).unwrap();
        assert_eq!(zeroed, (0.0, 0.0));
        ui.update().unwrap();
        let mut restored_zero = decode_suid(&encode_suid(&ui).unwrap()).unwrap();
        restored_zero.update().unwrap();
        for &b in &btns {
            assert_rect_bits_eq(
                ui.rect_of(b).unwrap(),
                restored_zero.rect_of(b).unwrap(),
                "repro zero rect",
            );
        }
        assert_quads_bits_eq(
            &ui.display_list().quads,
            &restored_zero.display_list().quads,
            "repro zero",
        );
        assert_eq!(
            ui.render_image(100, 40, [0; 4]).unwrap().rgba,
            restored_zero.render_image(100, 40, [0; 4]).unwrap().rgba
        );
    }

    // 2. Non-vacuous parity across ALL four layout modes (`Column` w/ align & active justify,
    //    `Row`, `Stack`, `Grid`) between paint-only scroll, forced fresh relayout (`set_padding`),
    //    and `SUID` restore. Every requested non-zero offset is verified unclamped.
    {
        let assert_tree_parity = |ui: &UiEngine, other: &UiEngine, label: &str| {
            assert_eq!(ui.tree.len(), other.tree.len(), "{label}");
            for i in 0..ui.tree.len() {
                let id = NodeId(i as u32);
                assert_rect_bits_eq(
                    ui.rect_of(id).unwrap(),
                    other.rect_of(id).unwrap(),
                    &format!("{label} node {id:?} rect"),
                );
                assert_rect_bits_eq(
                    ui.clip_rect_of(id).unwrap(),
                    other.clip_rect_of(id).unwrap(),
                    &format!("{label} node {id:?} clip"),
                );
            }
            assert_quads_bits_eq(&ui.display_list().quads, &other.display_list().quads, label);
            let w = ui.viewport_w as u32;
            let h = ui.viewport_h as u32;
            assert_eq!(
                ui.render_image(w, h, [0; 4]).unwrap().rgba,
                other.render_image(w, h, [0; 4]).unwrap().rgba,
                "{label} raster"
            );
        };

        // Viewport 96x48 with padding [1.5, 2.5, 1.5, 2.5] => inner 91x45, gap = 3.3.
        // Child counts and sizes are chosen so every non-zero (ox, oy) is strictly inside
        // (0, max_scroll) and justify_center/space_between have rem_h > 0.
        #[allow(clippy::type_complexity)]
        let modes: &[(&str, Layout, Align, Justify, usize, f32, f32, f32, f32)] = &[
            (
                "column_end_dual",
                Layout::Column,
                Align::End,
                Justify::Start,
                6,
                120.3,
                17.1,
                7.3,
                12.8,
            ),
            (
                "column_justify_center",
                Layout::Column,
                Align::Center,
                Justify::Center,
                2,
                120.3,
                12.3,
                5.7,
                0.0,
            ),
            (
                "column_space_between",
                Layout::Column,
                Align::Start,
                Justify::SpaceBetween,
                3,
                120.3,
                8.3,
                9.3,
                0.0,
            ),
            (
                "row_dual",
                Layout::Row,
                Align::Center,
                Justify::Start,
                6,
                52.3,
                61.7,
                14.3,
                6.7,
            ),
            (
                "stack_dual",
                Layout::Stack,
                Align::Center,
                Justify::Start,
                4,
                120.3,
                67.1,
                9.1,
                8.9,
            ),
            (
                "grid_2col_dual",
                Layout::Grid { columns: 2 },
                Align::Center,
                Justify::Start,
                6,
                52.3,
                17.1,
                6.3,
                10.7,
            ),
        ];

        for &(name, layout, align, justify, count, cw, ch, ox, oy) in modes {
            let mut ui = UiEngine::new(96.0, 48.0, UiTheme::default()).unwrap();
            let mut scroll = UiNode::new(
                NodeId(0),
                None,
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar: true,
                },
            );
            scroll.layout = layout;
            scroll.align = align;
            scroll.justify = justify;
            scroll.gap = 3.3;
            scroll.padding = [1.5, 2.5, 1.5, 2.5];
            scroll.width = SizeSpec::Grow(1.0);
            scroll.height = SizeSpec::Grow(1.0);
            let root = ui.add_node(None, scroll).unwrap();
            let mut first_child = None;
            for i in 0..count {
                let mut n = UiNode::new(
                    NodeId(0),
                    Some(root),
                    WidgetKind::Button {
                        label: format!("B{i}"),
                        scale: 1,
                    },
                );
                n.width = SizeSpec::Fixed(cw);
                n.height = SizeSpec::Fixed(ch);
                let cid = ui.add_node(Some(root), n).unwrap();
                if first_child.is_none() {
                    first_child = Some(cid);
                }
            }
            ui.update().unwrap();
            if name == "column_justify_center" {
                // Verify Justify::Center actually shifted the first child downward (rem_h > 0).
                let r0 = ui.rect_of(first_child.unwrap()).unwrap();
                assert!(
                    r0.y > 1.5 + 1.0,
                    "column_justify_center must exercise non-zero rem_h, got y={}",
                    r0.y
                );
            }
            let (ax, ay) = ui.set_scroll_offset(root, ox, oy).unwrap();
            assert_eq!(
                (ax.to_bits(), ay.to_bits()),
                (ox.to_bits(), oy.to_bits()),
                "{name}: requested scroll offsets must not silently clamp"
            );
            if ox > 0.0 {
                assert_ne!(ax.fract(), 0.0, "{name}: ox must remain fractional");
            }
            if oy > 0.0 {
                assert_ne!(ay.fract(), 0.0, "{name}: oy must remain fractional");
            }
            ui.update().unwrap();

            // SUID restore triggers fresh layout + paint.
            let bytes = encode_suid(&ui).unwrap();
            let mut restored = decode_suid(&bytes).unwrap();
            restored.update().unwrap();
            assert_eq!(bytes, encode_suid(&restored).unwrap(), "{name} suid");
            assert_tree_parity(&ui, &restored, name);

            // Forced fresh relayout (dirtying layout then restoring original padding) matches too.
            let mut relayout = ui.clone();
            relayout.set_padding(root, [2.0, 2.5, 1.5, 2.5]).unwrap();
            relayout.set_padding(root, [1.5, 2.5, 1.5, 2.5]).unwrap();
            relayout.update().unwrap();
            assert_eq!(
                relayout.stats().layout_passes,
                ui.stats().layout_passes + 1,
                "{name}: forced relayout must execute a fresh layout pass"
            );
            assert_tree_parity(&ui, &relayout, &format!("{name}_relayout"));
        }
    }

    // 3. Nested `Scroll` inside `Scroll` with genuinely unclamped fractional offsets on BOTH
    //    axes of BOTH containers.
    {
        let mut ui = UiEngine::new(120.0, 64.0, UiTheme::default()).unwrap();
        let mut outer = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: true,
            },
        );
        outer.width = SizeSpec::Grow(1.0);
        outer.height = SizeSpec::Grow(1.0);
        let outer_id = ui.add_node(None, outer).unwrap();

        let mut header = UiNode::new(
            NodeId(0),
            Some(outer_id),
            WidgetKind::Button {
                label: "Hdr".into(),
                scale: 1,
            },
        );
        header.width = SizeSpec::Fixed(180.3);
        header.height = SizeSpec::Fixed(19.7);
        ui.add_node(Some(outer_id), header).unwrap();

        // Total outer content height = 19.7 + 60.6 = 80.3 > 64.0 => max_y = 16.3 > 14.7.
        let mut inner = UiNode::new(
            NodeId(0),
            Some(outer_id),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: true,
            },
        );
        inner.width = SizeSpec::Fixed(140.5);
        inner.height = SizeSpec::Fixed(60.6);
        let inner_id = ui.add_node(Some(outer_id), inner).unwrap();

        let mut leaves = Vec::new();
        for i in 0..6 {
            let mut b = UiNode::new(
                NodeId(0),
                Some(inner_id),
                WidgetKind::Button {
                    label: format!("I{i}"),
                    scale: 1,
                },
            );
            b.width = SizeSpec::Fixed(160.7);
            b.height = SizeSpec::Fixed(17.1);
            leaves.push(ui.add_node(Some(inner_id), b).unwrap());
        }

        ui.update().unwrap();
        let (ox, oy) = ui.set_scroll_offset(outer_id, 11.3, 14.7).unwrap();
        assert_eq!(
            (ox.to_bits(), oy.to_bits()),
            (11.3_f32.to_bits(), 14.7_f32.to_bits())
        );
        assert_ne!(ox.fract(), 0.0);
        assert_ne!(oy.fract(), 0.0);
        ui.update().unwrap();
        let (ix, iy) = ui.set_scroll_offset(inner_id, 7.9, 18.4).unwrap();
        assert_eq!(
            (ix.to_bits(), iy.to_bits()),
            (7.9_f32.to_bits(), 18.4_f32.to_bits())
        );
        assert_ne!(ix.fract(), 0.0);
        assert_ne!(iy.fract(), 0.0);
        ui.update().unwrap();

        let bytes = encode_suid(&ui).unwrap();
        let mut restored = decode_suid(&bytes).unwrap();
        restored.update().unwrap();
        assert_eq!(bytes, encode_suid(&restored).unwrap());

        for &id in &[
            outer_id, inner_id, leaves[0], leaves[1], leaves[2], leaves[3], leaves[4], leaves[5],
        ] {
            assert_rect_bits_eq(
                ui.rect_of(id).unwrap(),
                restored.rect_of(id).unwrap(),
                &format!("nested scroll rect {id:?}"),
            );
            assert_rect_bits_eq(
                ui.clip_rect_of(id).unwrap(),
                restored.clip_rect_of(id).unwrap(),
                &format!("nested scroll clip {id:?}"),
            );
        }
        assert_quads_bits_eq(
            &ui.display_list().quads,
            &restored.display_list().quads,
            "nested scroll",
        );
        assert_eq!(
            ui.render_image(120, 64, [0; 4]).unwrap().rgba,
            restored.render_image(120, 64, [0; 4]).unwrap().rgba
        );
        // Probe hit_test right along every leaf's top boundary and confirm visible leaves hit.
        let mut visible_hits = 0usize;
        for &leaf in &leaves {
            let r = ui.rect_of(leaf).unwrap();
            let h_live = hit_test(&ui, 40.0, r.y, true);
            let h_restored = hit_test(&restored, 40.0, r.y, true);
            assert_eq!(h_live, h_restored);
            if h_live == Some(leaf) {
                visible_hits += 1;
            }
        }
        assert!(
            visible_hits >= 3,
            "expected at least 3 non-vacuous visible leaf hits in nested scroll, got {visible_hits}"
        );
    }

    // 4. Childless `Scroll` with explicit `content_w`/`content_h` and asymmetric non-dyadic
    //    fractional padding max-scroll clamping parity between `set_scroll_offset` and `place_node`.
    {
        let mut ui = UiEngine::new(100.0, 40.0, UiTheme::default()).unwrap();
        let mut scroll = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 150.0,
                content_h: 120.0,
                offset_x: 999.0,
                offset_y: 999.0,
                show_bar: true,
            },
        );
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        ui.update().unwrap();
        let WidgetKind::Scroll {
            offset_x, offset_y, ..
        } = ui.tree.get(root).unwrap().kind
        else {
            panic!("expected Scroll");
        };
        assert_eq!((offset_x, offset_y), (50.0, 80.0));
        let bytes = encode_suid(&ui).unwrap();
        let mut restored = decode_suid(&bytes).unwrap();
        restored.update().unwrap();
        assert_eq!(bytes, encode_suid(&restored).unwrap());

        // Childless Scroll with asymmetric non-dyadic fractional padding scrolled to max extent.
        let mut childless_pad = UiEngine::new(97.3, 41.7, UiTheme::default()).unwrap();
        let mut cp_scroll = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 200.0,
                content_h: 200.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: true,
            },
        );
        cp_scroll.width = SizeSpec::Grow(1.0);
        cp_scroll.height = SizeSpec::Grow(1.0);
        cp_scroll.padding = [1.3, 1.7, 2.1, 0.9];
        let cp_root = childless_pad.add_node(None, cp_scroll).unwrap();
        childless_pad.update().unwrap();
        let cp_applied = childless_pad
            .set_scroll_offset(cp_root, 9999.0, 9999.0)
            .unwrap();
        let expected_cp_x = 200.0_f32 - (97.3_f32 - 1.7_f32 - 0.9_f32);
        let expected_cp_y = 200.0_f32 - (41.7_f32 - 1.3_f32 - 2.1_f32);
        assert_eq!(
            (cp_applied.0.to_bits(), cp_applied.1.to_bits()),
            (expected_cp_x.to_bits(), expected_cp_y.to_bits())
        );
        childless_pad.update().unwrap();
        let cp_bytes = encode_suid(&childless_pad).unwrap();
        let mut cp_restored = decode_suid(&cp_bytes).unwrap();
        cp_restored.update().unwrap();
        assert_eq!(cp_bytes, encode_suid(&cp_restored).unwrap());
        assert_quads_bits_eq(
            &childless_pad.display_list().quads,
            &cp_restored.display_list().quads,
            "childless_pad",
        );

        // Child-bearing Scroll with asymmetric non-dyadic fractional padding scrolled to max extent
        // (exercises exact 1-ULP difference between `h - p0 - p2` vs `h - (p0 + p2)`).
        let mut pad_ui = UiEngine::new(97.3, 41.7, UiTheme::default()).unwrap();
        let mut pad_scroll = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 200.0,
                content_h: 200.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: true,
            },
        );
        pad_scroll.width = SizeSpec::Grow(1.0);
        pad_scroll.height = SizeSpec::Grow(1.0);
        pad_scroll.padding = [1.3, 1.7, 2.1, 0.9];
        let pad_root = pad_ui.add_node(None, pad_scroll).unwrap();
        for i in 0..4 {
            let mut b = UiNode::new(
                NodeId(0),
                Some(pad_root),
                WidgetKind::Button {
                    label: format!("P{i}"),
                    scale: 1,
                },
            );
            b.width = SizeSpec::Fixed(140.3);
            b.height = SizeSpec::Fixed(23.7);
            pad_ui.add_node(Some(pad_root), b).unwrap();
        }
        pad_ui.update().unwrap();
        let pad_applied = pad_ui.set_scroll_offset(pad_root, 9999.0, 9999.0).unwrap();
        assert!(pad_applied.0 > 40.0 && pad_applied.1 > 50.0);
        pad_ui.update().unwrap();
        let pad_bytes = encode_suid(&pad_ui).unwrap();
        let mut pad_restored = decode_suid(&pad_bytes).unwrap();
        pad_restored.update().unwrap();
        assert_eq!(pad_bytes, encode_suid(&pad_restored).unwrap());
        assert_quads_bits_eq(
            &pad_ui.display_list().quads,
            &pad_restored.display_list().quads,
            "pad_ui",
        );
        assert_eq!(
            pad_ui.render_image(97, 42, [0; 4]).unwrap().rgba,
            pad_restored.render_image(97, 42, [0; 4]).unwrap().rgba
        );
    }

    // 5. Full ECS `Sim::snapshot()` / `Sim::restore()` parity with fractional scroll inside `UiStore`.
    {
        let mut app = App::new();
        app.plugin(&scrim_ui::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        {
            let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
            cfg.viewport_w = 100.0;
            cfg.viewport_h = 64.0;
        }
        let (root, fourth_btn) = {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            let eng = store.engine_mut();
            eng.set_viewport(100.0, 64.0).unwrap();
            let mut scroll = UiNode::new(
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
            scroll.width = SizeSpec::Grow(1.0);
            scroll.height = SizeSpec::Fixed(40.0);
            let root = eng.add_node(None, scroll).unwrap();
            let mut fourth = NodeId(0);
            for _ in 0..4 {
                let mut n = UiNode::new(
                    NodeId(0),
                    Some(root),
                    WidgetKind::Button {
                        label: "abc".into(),
                        scale: 1,
                    },
                );
                n.height = SizeSpec::Fixed(17.1);
                n.width = SizeSpec::Grow(1.0);
                fourth = eng.add_node(Some(root), n).unwrap();
            }
            (root, fourth)
        };
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            let applied = store
                .engine_mut()
                .set_scroll_offset(root, 0.0, 12.8)
                .unwrap();
            assert_eq!(applied, (0.0, 12.8));
        }
        sim.step().unwrap();
        let hash_live = sim.hash().unwrap();
        let snap = sim.snapshot();
        let mut restored = app.build(&Config::default()).unwrap();
        restored.restore(&snap).unwrap();
        assert_eq!(restored.hash().unwrap(), hash_live);
        let (y_live, hit_live, rgba_live) = {
            let store = sim.world.try_opaque::<UiStore>().unwrap();
            (
                store.engine().rect_of(fourth_btn).unwrap().y,
                hit_test(store.engine(), 50.0, 38.5, true),
                store.engine().render_image(100, 64, [0; 4]).unwrap().rgba,
            )
        };
        let (y_res, hit_res, rgba_res) = {
            let store = restored.world.try_opaque::<UiStore>().unwrap();
            (
                store.engine().rect_of(fourth_btn).unwrap().y,
                hit_test(store.engine(), 50.0, 38.5, true),
                store.engine().render_image(100, 64, [0; 4]).unwrap().rgba,
            )
        };
        assert_eq!(y_live.to_bits(), 38.500004_f32.to_bits());
        assert_eq!(y_live.to_bits(), y_res.to_bits());
        assert_eq!(hit_live, None);
        assert_eq!(hit_live, hit_res);
        assert_eq!(rgba_live, rgba_res);
    }
}

#[test]
fn issue_374_clipped_quad_culling_preserves_geometry_overhang_and_hard_cap() {
    use scrim_ui::{
        GlyphAtlas, GlyphAtlasDesc, GlyphMetrics, MAX_DISPLAY_QUADS, QuadKind, UiRect,
        auto_scroll_into_view,
    };

    // 1. Exact Issue #374 reproduction: 500 two-line 68-char rows inside a 440x96 Scroll.
    //    Only 4 rows (544 glyphs + 1 scrollbar thumb = 545 quads) enter the display list;
    //    clipped descendants keep exact geometry, and scrolling / auto_scroll_into_view to
    //    the last row paints it cleanly.
    {
        let mut ui = UiEngine::new(440.0, 96.0, UiTheme::default()).unwrap();
        let mut scroll = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: true,
            },
        );
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        let mut rows = Vec::with_capacity(500);
        for i in 0..500 {
            let text = if i == 499 {
                format!("{}\n{}", "Z".repeat(68), "Q".repeat(68))
            } else {
                format!("{}\n{}", "a".repeat(68), "b".repeat(68))
            };
            let mut n = UiNode::new(
                NodeId(0),
                Some(root),
                WidgetKind::Label {
                    text,
                    scale: 1,
                    wrap: false,
                },
            );
            n.height = SizeSpec::Fixed(24.0);
            n.width = SizeSpec::Grow(1.0);
            n.focusable = true;
            rows.push(ui.add_node(Some(root), n).unwrap());
        }
        ui.update().unwrap();

        let screen = UiRect::new(0.0, 0.0, 440.0, 96.0);
        let dl = ui.display_list();
        assert_eq!(
            dl.quads.len(),
            545,
            "expected exactly 4 visible rows * 136 glyphs + 1 scrollbar thumb"
        );
        assert!(
            dl.quads
                .iter()
                .all(|q| !q.rect.intersect(screen).is_empty()),
            "every submitted quad must intersect the 440x96 viewport"
        );
        assert_eq!(
            ui.paint_order().len(),
            5,
            "paint_order must contain only root + 4 visible rows"
        );

        // Clipped descendant #499 retains exact offscreen geometry and clip rect.
        let r_last = ui.rect_of(rows[499]).unwrap();
        assert_eq!(r_last, UiRect::new(0.0, 499.0 * 24.0, 440.0, 24.0));
        assert_eq!(ui.clip_rect_of(rows[499]).unwrap(), screen);
        assert_eq!(
            dl.quads.iter().filter(|q| q.node == rows[499]).count(),
            0,
            "off-screen row 499 must submit 0 quads initially"
        );

        // Scroll to the last row via `auto_scroll_into_view`: row 499 paints and hits cleanly,
        // while row 0 is culled.
        auto_scroll_into_view(&mut ui, rows[499]).unwrap();
        let r_last_scrolled = ui.rect_of(rows[499]).unwrap();
        assert_eq!(r_last_scrolled, UiRect::new(0.0, 72.0, 440.0, 24.0));
        assert_eq!(
            hit_test(&ui, 100.0, 84.0, true),
            Some(rows[499]),
            "row 499 must hit-test cleanly after auto_scroll_into_view"
        );
        assert_eq!(ui.display_list().quads.len(), 545);
        assert_eq!(
            ui.display_list()
                .quads
                .iter()
                .filter(|q| q.node == rows[499])
                .count(),
            136,
            "row 499 must emit all 136 visible glyph quads when scrolled into view"
        );
        assert_eq!(
            ui.display_list()
                .quads
                .iter()
                .filter(|q| q.node == rows[0])
                .count(),
            0,
            "row 0 must be culled after scrolling to bottom"
        );
        let clear = [10, 20, 30, 255];
        let img = ui.render_image(440, 96, clear).unwrap();
        let lit_in_last_row = (72..96u32)
            .flat_map(|y| (0..420u32).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let o = ((y * 440 + x) * 4) as usize;
                img.rgba[o..o + 4] != clear
            })
            .count();
        assert!(
            lit_in_last_row > 200,
            "row 499 must render visible glyph pixels after scrolling to bottom, got {lit_in_last_row}"
        );
    }

    // Helper authored GlyphAtlas with negative-bearing overhanging 'j' and normal 'a', 'W', ' '.
    let make_test_atlas = || {
        let mut cmap = std::collections::BTreeMap::new();
        cmap.insert(' ', 1);
        cmap.insert('a', 2);
        cmap.insert('W', 3);
        cmap.insert('j', 4);
        let mut bytes = vec![0u8; 64 * 16];
        for y in 0..10 {
            for x in 0..40 {
                bytes[y * 64 + x] = 255;
            }
        }
        GlyphAtlas::new(GlyphAtlasDesc {
            width: 64,
            height: 16,
            bytes,
            line_height_px: 10.0,
            baseline_px: 8.0,
            base_scale: 1.0,
            revision: 7,
            fallback_glyph_id: 2,
            glyphs: vec![
                GlyphMetrics::space(1, 10.0),
                GlyphMetrics::from_atlas_rect(2, [0, 0, 5, 8], 5.0, 0.0, 8.0),
                GlyphMetrics::from_atlas_rect(3, [8, 0, 12, 8], 12.0, 0.0, 8.0),
                // Overhangs 6 px to the LEFT of pen origin.
                GlyphMetrics::from_atlas_rect(4, [24, 0, 8, 10], 6.0, -6.0, 8.0),
            ],
            cmap,
        })
        .unwrap()
    };

    // 2. Authored GlyphAtlas 500-row ledger succeeds cleanly AND 100%-clipped authored glyphs
    //    inside a non-Scroll `clip_children: true` Box still emit `W-UI-CLIP` in `evaluate_qa`.
    {
        let atlas = make_test_atlas();
        let mut ui = UiEngine::new(440.0, 96.0, UiTheme::default()).unwrap();
        ui.set_glyph_atlas(Some(atlas.clone()));
        let mut scroll = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: true,
            },
        );
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        let mut last_row = NodeId(0);
        for _ in 0..500 {
            let text = format!("{}\n{}", "a".repeat(68), "a".repeat(68));
            let mut n = UiNode::new(
                NodeId(0),
                Some(root),
                WidgetKind::Label {
                    text,
                    scale: 1,
                    wrap: false,
                },
            );
            n.height = SizeSpec::Fixed(24.0);
            n.width = SizeSpec::Grow(1.0);
            last_row = ui.add_node(Some(root), n).unwrap();
        }
        ui.update().unwrap();
        assert_eq!(ui.display_list().quads.len(), 545);
        ui.set_scroll_offset(root, 0.0, 1_000_000.0).unwrap();
        ui.update().unwrap();
        assert_eq!(
            ui.display_list()
                .quads
                .iter()
                .filter(|q| q.node == last_row)
                .count(),
            136
        );

        // 100%-clipped authored glyph `"    W"` (4 spaces = 40 px + 3 px gap > clip width 32 px):
        // submits 0 glyph quads to the display list yet `evaluate_qa` still flags `W-UI-CLIP`
        // for `lid`, and a root Label whose sole glyph sits strictly outside the viewport still
        // emits `W-UI-BOUNDS`.
        let mut qa_ui = UiEngine::new(120.0, 60.0, UiTheme::default()).unwrap();
        qa_ui.set_glyph_atlas(Some(atlas));
        let mut clip_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        clip_box.width = SizeSpec::Fixed(32.0);
        clip_box.height = SizeSpec::Fixed(24.0);
        clip_box.clip_children = true;
        let cid = qa_ui.add_node(None, clip_box).unwrap();
        let mut lbl = UiNode::new(
            NodeId(0),
            Some(cid),
            WidgetKind::Label {
                text: "    W".into(),
                scale: 1,
                wrap: false,
            },
        );
        lbl.width = SizeSpec::Fixed(32.0);
        lbl.height = SizeSpec::Fixed(20.0);
        let lid = qa_ui.add_node(Some(cid), lbl).unwrap();

        // Root label whose rect fits inside the 120x60 viewport (32x20) while its sole glyph 'W'
        // after 12 spaces sits at x >= 132 > viewport_w=120 (0 quads submitted, W-UI-BOUNDS fired).
        let mut oob_lbl = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Label {
                text: format!("{}W", " ".repeat(12)),
                scale: 1,
                wrap: false,
            },
        );
        oob_lbl.width = SizeSpec::Fixed(32.0);
        oob_lbl.height = SizeSpec::Fixed(20.0);
        let oob_id = qa_ui.add_node(None, oob_lbl).unwrap();

        qa_ui.update().unwrap();
        assert_eq!(
            qa_ui
                .display_list()
                .quads
                .iter()
                .filter(|q| (q.node == lid || q.node == oob_id) && q.kind == QuadKind::Glyph)
                .count(),
            0,
            "100%-clipped glyphs 'W' must be culled from the display list"
        );
        let qa = evaluate_qa(&qa_ui, UiQaBudgets::default());
        assert!(
            qa.warnings
                .iter()
                .any(|w| w.code == "W-UI-CLIP" && w.node == lid.0),
            "evaluate_qa must emit W-UI-CLIP for 100%-clipped authored glyph on lid: {:?}",
            qa.warnings
        );
        assert!(
            qa.warnings
                .iter()
                .any(|w| w.code == "W-UI-BOUNDS" && w.node == oob_id.0),
            "evaluate_qa must emit W-UI-BOUNDS for 100%-clipped off-viewport glyph on oob_id: {:?}",
            qa.warnings
        );
    }

    // 3. Non-Scroll `clip_children: true` Box with 500 rows also culls off-clip rows cleanly.
    {
        let mut ui = UiEngine::new(440.0, 96.0, UiTheme::default()).unwrap();
        let mut clip_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        clip_box.width = SizeSpec::Grow(1.0);
        clip_box.height = SizeSpec::Grow(1.0);
        clip_box.clip_children = true;
        let root = ui.add_node(None, clip_box).unwrap();
        for _ in 0..500 {
            let text = format!("{}\n{}", "a".repeat(68), "b".repeat(68));
            let mut n = UiNode::new(
                NodeId(0),
                Some(root),
                WidgetKind::Label {
                    text,
                    scale: 1,
                    wrap: false,
                },
            );
            n.height = SizeSpec::Fixed(24.0);
            n.width = SizeSpec::Grow(1.0);
            ui.add_node(Some(root), n).unwrap();
        }
        ui.update().unwrap();
        assert_eq!(ui.display_list().quads.len(), 544);
    }

    // 4. Single huge 500-line Label inside a Scroll culls off-screen lines inside the node itself.
    {
        let mut ui = UiEngine::new(440.0, 96.0, UiTheme::default()).unwrap();
        let mut scroll = UiNode::new(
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
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        // 499 lines of "a"*15 + 1 last line of "z"*15 = 7,999 bytes (< MAX_TEXT_BYTES = 16_384).
        let mut lines = Vec::with_capacity(500);
        for _ in 0..499 {
            lines.push("a".repeat(15));
        }
        lines.push("z".repeat(15));
        let lbl_id = ui
            .add_node(
                Some(root),
                UiNode::new(
                    NodeId(0),
                    Some(root),
                    WidgetKind::Label {
                        text: lines.join("\n"),
                        scale: 1,
                        wrap: false,
                    },
                ),
            )
            .unwrap();
        ui.update().unwrap();
        // Pitch = 10 px -> 10 lines (y=0,10,...,90) intersect 0..96 => 150 glyph quads.
        assert_eq!(ui.display_list().quads.len(), 150);
        let z_idx = (b'z' - 32) as f32;
        assert!(
            ui.display_list()
                .quads
                .iter()
                .all(|q| q.node == lbl_id && q.param0 != z_idx),
            "last line 'z' must be culled at scroll offset 0"
        );
        ui.set_scroll_offset(root, 0.0, 1_000_000.0).unwrap();
        ui.update().unwrap();
        let z_count = ui
            .display_list()
            .quads
            .iter()
            .filter(|q| q.node == lbl_id && q.param0 == z_idx)
            .count();
        assert_eq!(
            z_count, 15,
            "scrolling to bottom of single 500-line Label must paint all 15 'z' glyphs"
        );
    }

    // 5. Focus ring extending from an off-clip focused node INTO clip is NOT falsely culled,
    //    while a focused node farther off-clip emits 0 quads.
    {
        let mut theme = UiTheme::default();
        theme.focus.ring_offset_px = 4.0;
        theme.focus.ring_width_px = 2.0;
        theme.focus.ring_color = [255, 0, 200, 255];
        let mut ui = UiEngine::new(200.0, 96.0, theme).unwrap();
        let mut scroll = UiNode::new(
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
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        let mut spacer = UiNode::new(NodeId(0), Some(root), WidgetKind::Box);
        spacer.width = SizeSpec::Fixed(100.0);
        spacer.height = SizeSpec::Fixed(98.0);
        ui.add_node(Some(root), spacer).unwrap();
        let mut near_btn = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Button {
                label: "Near".into(),
                scale: 1,
            },
        );
        near_btn.width = SizeSpec::Fixed(100.0);
        near_btn.height = SizeSpec::Fixed(24.0);
        let near_id = ui.add_node(Some(root), near_btn).unwrap();
        let mut far_btn = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Button {
                label: "Far".into(),
                scale: 1,
            },
        );
        far_btn.width = SizeSpec::Fixed(100.0);
        far_btn.height = SizeSpec::Fixed(24.0);
        let far_id = ui.add_node(Some(root), far_btn).unwrap();

        // Focus `near_id` (y=98..122, strictly outside 0..96, but ring starts at y=94 < 96).
        ui.set_focus(Some(near_id)).unwrap();
        ui.update().unwrap();
        assert_eq!(ui.rect_of(near_id).unwrap().y, 98.0);
        let ring_quads: Vec<_> = ui
            .display_list()
            .quads
            .iter()
            .filter(|q| q.node == near_id)
            .collect();
        assert_eq!(
            ring_quads.len(),
            1,
            "only the protruding focus ring quad of off-clip near_id should be emitted"
        );
        assert_eq!(ring_quads[0].rect.y, 94.0);
        let clear = [0, 0, 0, 255];
        let img = ui.render_image(200, 96, clear).unwrap();
        let ring_px = (94..96u32)
            .flat_map(|y| (0..104u32).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let o = ((y * 200 + x) * 4) as usize;
                img.rgba[o..o + 4] == [255, 0, 200, 255]
            })
            .count();
        assert!(
            ring_px > 50,
            "protruding focus ring must shade visible pixels inside clip, got {ring_px}"
        );

        // Focus `far_id` (y=122..146, ring starts at y=118 >= 96): 0 quads emitted.
        ui.set_focus(Some(far_id)).unwrap();
        ui.update().unwrap();
        assert_eq!(ui.display_list().quads.len(), 0);
    }

    // 6. Authored GlyphAtlas negative-bearing overhang INTO clip from a node whose rect is
    //    strictly outside clip must still be painted and rasterized.
    {
        let atlas = make_test_atlas();
        let mut ui = UiEngine::new(100.0, 40.0, UiTheme::default()).unwrap();
        ui.set_glyph_atlas(Some(atlas));
        let mut clip_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        clip_box.layout = Layout::Row;
        clip_box.width = SizeSpec::Fixed(32.0);
        clip_box.height = SizeSpec::Fixed(24.0);
        clip_box.clip_children = true;
        let cid = ui.add_node(None, clip_box).unwrap();
        let mut pad_box = UiNode::new(NodeId(0), Some(cid), WidgetKind::Box);
        pad_box.width = SizeSpec::Fixed(34.0);
        pad_box.height = SizeSpec::Fixed(20.0);
        ui.add_node(Some(cid), pad_box).unwrap();
        // Starts at x=34 > clip.right()=32, but 'j' has bearing_x=-6 => ink x=28..36 intersects clip!
        let mut j_lbl = UiNode::new(
            NodeId(0),
            Some(cid),
            WidgetKind::Label {
                text: "j".into(),
                scale: 1,
                wrap: false,
            },
        );
        j_lbl.fg = Some([255, 255, 0, 255]);
        let j_id = ui.add_node(Some(cid), j_lbl).unwrap();
        ui.update().unwrap();
        assert_eq!(ui.rect_of(j_id).unwrap().x, 34.0);
        assert_eq!(
            ui.display_list()
                .quads
                .iter()
                .filter(|q| q.node == j_id && q.kind == QuadKind::Glyph)
                .count(),
            1,
            "negative-bearing glyph overhanging into clip must not be culled"
        );
        let clear = [0, 0, 0, 255];
        let img = ui.render_image(100, 40, clear).unwrap();
        let lit = (0..24u32)
            .flat_map(|y| (28..32u32).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let o = ((y * 100 + x) * 4) as usize;
                img.rgba[o..o + 4] == [255, 255, 0, 255]
            })
            .count();
        assert!(
            lit > 0,
            "negative-bearing glyph overhang must shade visible pixels in x=28..32"
        );
    }

    // 7. Overflowing Label text (horizontal wrap:false AND vertical Fixed-height overflow) +
    //    oversized Slider thumb & Check box extending beyond tiny off-clip rects INTO clip
    //    are NOT falsely culled and render visible pixels inside clip.
    {
        let mut ui = UiEngine::new(120.0, 60.0, UiTheme::default()).unwrap();
        let mut scroll = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Scroll {
                content_w: 240.0,
                content_h: 240.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, scroll).unwrap();
        // Tiny 10x10 Label holding 4 lines of 12 chars: rect is 10x10 at (0, 0),
        // text extends horizontally to x=71 and vertically to y=37!
        let mut overflow_lbl = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Label {
                text: "AAAAAAAAAAAA\nBBBBBBBBBBBB\nCCCCCCCCCCCC\nDDDDDDDDDDDD".into(),
                scale: 1,
                wrap: false,
            },
        );
        overflow_lbl.width = SizeSpec::Fixed(10.0);
        overflow_lbl.height = SizeSpec::Fixed(10.0);
        let lid = ui.add_node(Some(root), overflow_lbl).unwrap();

        // Slider with tiny 10x2 rect positioned right below overflow_lbl (y=10..12):
        // track_rect is (6..10, 9..13), thumb is 4x4 at (8..12, 9..13) (`right == 12.0`).
        let mut tiny_slider = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Slider {
                value: 1.0,
                min: 0.0,
                max: 1.0,
                step: 0.1,
            },
        );
        tiny_slider.width = SizeSpec::Fixed(10.0);
        tiny_slider.height = SizeSpec::Fixed(2.0);
        let sid = ui.add_node(Some(root), tiny_slider).unwrap();

        // Check with tiny 10x2 rect positioned at y=12..14: its 8x8 checkbox sits at
        // by = rect.y + max(0, (2-8)*0.5) = rect.y, extending to rect.y + 8 (y=12..20)!
        let mut tiny_check = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Check {
                label: "".into(),
                checked: true,
                scale: 1,
            },
        );
        tiny_check.width = SizeSpec::Fixed(10.0);
        tiny_check.height = SizeSpec::Fixed(2.0);
        let cid = ui.add_node(Some(root), tiny_check).unwrap();

        // Add spacer so Scroll has plenty of scrollable extent on both axes.
        let mut pad = UiNode::new(NodeId(0), Some(root), WidgetKind::Box);
        pad.width = SizeSpec::Fixed(200.0);
        pad.height = SizeSpec::Fixed(200.0);
        ui.add_node(Some(root), pad).unwrap();

        ui.update().unwrap();
        // Scroll (15, 12): overflow_lbl rect is (-15..-5, -12..-2) — completely outside clip
        // on BOTH axes — yet its lines 2..3 (y=8..25) and trailing chars (x=3..56) enter clip!
        ui.set_scroll_offset(root, 15.0, 12.0).unwrap();
        ui.update().unwrap();
        assert!(
            ui.rect_of(lid)
                .unwrap()
                .intersect(ui.clip_rect_of(lid).unwrap())
                .is_empty()
        );
        assert!(
            ui.display_list()
                .quads
                .iter()
                .filter(|q| q.node == lid && q.kind == QuadKind::Glyph)
                .count()
                >= 16,
            "overflowing text from an off-clip Label rect must still paint visible glyphs"
        );
        // Scroll (0, 12): tiny_slider rect is (0..10, -2..0) strictly above clip y=0,
        // while its 4x4 thumb spans x=8..12, y=-3..+1 (entering clip and shading py=0)!
        ui.set_scroll_offset(root, 0.0, 12.0).unwrap();
        ui.update().unwrap();
        assert!(
            ui.rect_of(sid)
                .unwrap()
                .intersect(ui.clip_rect_of(sid).unwrap())
                .is_empty()
        );
        assert!(
            ui.display_list()
                .quads
                .iter()
                .any(|q| q.node == sid && q.rect.right() == 12.0 && q.rect.bottom() == 1.0),
            "Slider thumb quad (8..12, -3..1) extending past tiny off-clip rect must not be culled"
        );
        let clear = [0, 0, 0, 255];
        let img_s = ui.render_image(120, 60, clear).unwrap();
        let thumb_px = 10usize * 4;
        assert_ne!(
            &img_s.rgba[thumb_px..thumb_px + 4],
            &clear,
            "Slider thumb pixel at (10, 0) inside clip must be shaded"
        );

        // Scroll (0, 14): tiny_check rect is (0..10, -2..0) strictly above clip y=0,
        // while its 8x8 checkbox extends to y=+6 inside clip and shades accent pixels!
        ui.set_scroll_offset(root, 0.0, 14.0).unwrap();
        ui.update().unwrap();
        assert!(
            ui.rect_of(cid)
                .unwrap()
                .intersect(ui.clip_rect_of(cid).unwrap())
                .is_empty()
        );
        assert!(
            ui.display_list()
                .quads
                .iter()
                .any(|q| q.node == cid && q.rect.w == 8.0 && q.rect.h == 8.0),
            "Check 8x8 box quad extending past tiny off-clip rect into clip must not be culled"
        );
        let img_c = ui.render_image(120, 60, clear).unwrap();
        let check_lit = (0..6u32)
            .flat_map(|y| (4..12u32).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let o = ((y * 120 + x) * 4) as usize;
                img_c.rgba[o..o + 4] != clear
            })
            .count();
        assert!(
            check_lit > 10,
            "overhanging Check box must shade visible pixels inside clip, got {check_lit}"
        );
    }

    // 8. Fractional scissor boundary parity (exact y=41.0 bottom edge AND negative-x crossing
    //    at clip.x = 0.0): `clip.bottom = 40.3` rounds outward to `ceil = 41` in
    //    `raster::clip_rect_i32`; a quad at `y = 40.4..41.0` shades pixel `py = 40` and MUST NOT
    //    be culled, whereas a quad at exact `y = 41.0..51.0` shades 0 pixels and IS culled.
    {
        let mut ui = UiEngine::new(100.0, 60.0, UiTheme::default()).unwrap();
        let mut clip_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        clip_box.width = SizeSpec::Fixed(100.0);
        clip_box.height = SizeSpec::Fixed(40.3);
        clip_box.clip_children = true;
        let cid = ui.add_node(None, clip_box).unwrap();

        let mut sp = UiNode::new(NodeId(0), Some(cid), WidgetKind::Box);
        sp.width = SizeSpec::Fixed(100.0);
        sp.height = SizeSpec::Fixed(40.4);
        ui.add_node(Some(cid), sp).unwrap();

        // Exact span y = 40.4..41.0 (h = 0.6): encloses pixel center fy = 40.5 -> shaded!
        let mut edge_box = UiNode::new(NodeId(0), Some(cid), WidgetKind::Box);
        edge_box.width = SizeSpec::Fixed(100.0);
        edge_box.height = SizeSpec::Fixed(0.6);
        edge_box.bg = Some([0, 255, 128, 255]);
        let edge_id = ui.add_node(Some(cid), edge_box).unwrap();

        // Placed at EXACT y = 40.4 + 0.6 = 41.0 == ceil(40.3): must be culled!
        let mut below_box = UiNode::new(NodeId(0), Some(cid), WidgetKind::Box);
        below_box.width = SizeSpec::Fixed(100.0);
        below_box.height = SizeSpec::Fixed(10.0);
        below_box.bg = Some([255, 0, 0, 255]);
        let below_id = ui.add_node(Some(cid), below_box).unwrap();

        ui.update().unwrap();
        assert_eq!(ui.rect_of(edge_id).unwrap().y, 40.4);
        assert_eq!(ui.rect_of(below_id).unwrap().y, 41.0);
        assert!(
            ui.display_list().quads.iter().any(|q| q.node == edge_id),
            "quad at y=40.4..41.0 inside fractional clip ceil(40.3)=41 must not be culled"
        );
        assert!(
            !ui.display_list().quads.iter().any(|q| q.node == below_id),
            "quad at exact y=41.0 == ceil(40.3) must be culled"
        );
        let clear = [0, 0, 0, 255];
        let img = ui.render_image(100, 60, clear).unwrap();
        let px40 = ((40 * 100 + 50) * 4) as usize;
        assert_eq!(
            &img.rgba[px40..px40 + 4],
            &[0, 255, 128, 255],
            "pixel py=40 (center 40.5) inside fractional scissor ceil(40.3)=41 must remain shaded"
        );

        // Negative-x fractional crossing across clip.x = 0.0 inside a horizontal Stack Scroll:
        // scrolled by ox = 10.1 -> x = -10.1:
        //   - w = 10.0 => right = -0.1, ceil(-0.1) == 0.0 <= 0.0 => CULLED!
        //   - w = 10.2 => right = +0.1, ceil(+0.1) == 1.0 >  0.0 => KEPT in display_list!
        //   - w = 10.7 => right = +0.6 > 0.5 => KEPT and shades pixel px = 0!
        let mut neg_ui = UiEngine::new(60.0, 20.0, UiTheme::default()).unwrap();
        let mut hscroll = UiNode::new(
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
        hscroll.layout = Layout::Stack;
        hscroll.width = SizeSpec::Grow(1.0);
        hscroll.height = SizeSpec::Grow(1.0);
        let hs_id = neg_ui.add_node(None, hscroll).unwrap();

        let mut wide = UiNode::new(NodeId(0), Some(hs_id), WidgetKind::Box);
        wide.width = SizeSpec::Fixed(120.0);
        wide.height = SizeSpec::Fixed(20.0);
        neg_ui.add_node(Some(hs_id), wide).unwrap();

        let mut b_out = UiNode::new(NodeId(0), Some(hs_id), WidgetKind::Box);
        b_out.width = SizeSpec::Fixed(10.0);
        b_out.height = SizeSpec::Fixed(10.0);
        b_out.bg = Some([255, 0, 0, 255]);
        let id_out = neg_ui.add_node(Some(hs_id), b_out).unwrap();

        let mut b_touch = UiNode::new(NodeId(0), Some(hs_id), WidgetKind::Box);
        b_touch.width = SizeSpec::Fixed(10.2);
        b_touch.height = SizeSpec::Fixed(10.0);
        b_touch.bg = Some([0, 200, 255, 255]);
        let id_touch = neg_ui.add_node(Some(hs_id), b_touch).unwrap();

        let mut b_shade = UiNode::new(NodeId(0), Some(hs_id), WidgetKind::Box);
        b_shade.width = SizeSpec::Fixed(10.7);
        b_shade.height = SizeSpec::Fixed(10.0);
        b_shade.bg = Some([0, 255, 64, 255]);
        let id_shade = neg_ui.add_node(Some(hs_id), b_shade).unwrap();

        neg_ui.update().unwrap();
        let (ax, _) = neg_ui.set_scroll_offset(hs_id, 10.1, 0.0).unwrap();
        assert_eq!(ax.to_bits(), 10.1_f32.to_bits());
        neg_ui.update().unwrap();
        assert!(!neg_ui.display_list().quads.iter().any(|q| q.node == id_out));
        assert!(
            neg_ui
                .display_list()
                .quads
                .iter()
                .any(|q| q.node == id_touch)
        );
        assert!(
            neg_ui
                .display_list()
                .quads
                .iter()
                .any(|q| q.node == id_shade)
        );
        let neg_img = neg_ui.render_image(60, 20, clear).unwrap();
        let px0 = ((5 * 60) * 4) as usize;
        assert_eq!(
            &neg_img.rgba[px0..px0 + 4],
            &[0, 255, 64, 255],
            "negative-x quad extending to x=+0.6 must shade pixel px=0 (center 0.5)"
        );
    }

    // 9. Hard MAX_DISPLAY_QUADS cap is preserved for genuinely visible huge display lists.
    {
        let mut ui = UiEngine::new(440.0, 96.0, UiTheme::default()).unwrap();
        let mut stack = UiNode::new(NodeId(0), None, WidgetKind::Box);
        stack.layout = Layout::Stack;
        stack.width = SizeSpec::Grow(1.0);
        stack.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, stack).unwrap();
        // 500 visible stacked two-line 68-char labels => 68,000 visible quads > MAX_DISPLAY_QUADS.
        for _ in 0..500 {
            let text = format!("{}\n{}", "a".repeat(68), "b".repeat(68));
            let mut n = UiNode::new(
                NodeId(0),
                Some(root),
                WidgetKind::Label {
                    text,
                    scale: 1,
                    wrap: false,
                },
            );
            n.height = SizeSpec::Fixed(24.0);
            n.width = SizeSpec::Grow(1.0);
            ui.add_node(Some(root), n).unwrap();
        }
        let err = ui
            .update()
            .expect_err("genuinely visible > MAX_DISPLAY_QUADS must still fail loudly");
        assert_eq!(err.code, "E-UI");
        assert!(
            err.message
                .contains(&format!("MAX_DISPLAY_QUADS ({MAX_DISPLAY_QUADS})")),
            "unexpected error message: {}",
            err.message
        );
    }
}
