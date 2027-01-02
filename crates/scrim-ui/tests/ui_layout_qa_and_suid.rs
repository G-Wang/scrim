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

#[test]
fn issue_377_focus_qa_simulates_auto_scroll_reachability_without_mutating_engine() {
    // 1. Exact Issue #377 reproduction: 2-row Scroll (h=64) with 3 rows (h=32) + footer (h=32).
    //    Initially btn2 and footer share center_y = 80; real `move_focus(Down)` auto-scrolls list
    //    to offset_y = 32 (moving btn2 to center_y = 48) so footer is reachable. `evaluate_qa`
    //    must report 0 unreachable controls AND leave `ui` completely unmutated.
    {
        let mut ui = UiEngine::new(200.0, 160.0, UiTheme::default()).unwrap();
        let mut column = UiNode::new(NodeId(0), None, WidgetKind::Box);
        column.width = SizeSpec::Grow(1.0);
        column.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, column).unwrap();
        let mut scroll = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Fixed(64.0);
        let list = ui.add_node(Some(root), scroll).unwrap();
        let mut ids = Vec::new();
        for parent in [list, list, list, root] {
            let mut button = UiNode::new(
                NodeId(0),
                Some(parent),
                WidgetKind::Button {
                    label: "Select".into(),
                    scale: 1,
                },
            );
            button.action = "select".into();
            button.width = SizeSpec::Grow(1.0);
            button.height = SizeSpec::Fixed(32.0);
            ids.push(ui.add_node(Some(parent), button).unwrap());
        }
        ui.update().unwrap();
        let suid_before = encode_suid(&ui).unwrap();
        let stats_before = ui.stats();
        let rects_before = ui.rects().to_vec();

        // Confirm initial geometry actually triggers the #377 center tie (btn2.cy == footer.cy == 80).
        assert_eq!(ui.rect_of(ids[2]).unwrap().center_y(), 80.0);
        assert_eq!(ui.rect_of(ids[3]).unwrap().center_y(), 80.0);

        let report = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            report.unreachable_focus_count, 0,
            "reachable footer after 2-row scroll must not emit W-UI-FOCUS: {:?}",
            report.warnings
        );
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);

        // `evaluate_qa` must be 100% read-only (zero mutation of offsets, focus, rects, or stats).
        assert_eq!(ui.focused, None);
        assert_eq!(ui.stats(), stats_before);
        assert_eq!(ui.rects(), rects_before.as_slice());
        assert_eq!(encode_suid(&ui).unwrap(), suid_before);

        // Verify real `move_focus(Down)` matches QA by visiting all 4 controls with center hit parity.
        for id in ui.focus_order().to_vec() {
            let focused = move_focus(&mut ui, FocusDir::Down).unwrap();
            let r = ui.rect_of(id).unwrap();
            assert_eq!(focused, Some(id));
            assert_eq!(hit_test(&ui, r.center_x(), r.center_y(), true), focused);
        }
    }

    // 2. Horizontal `Row` Scroll (w=64) with 3 buttons (w=32) + right sibling button (x=64..96)
    //    sharing col2's initial center_x = 80.
    {
        let mut ui = UiEngine::new(200.0, 80.0, UiTheme::default()).unwrap();
        let mut row = UiNode::new(NodeId(0), None, WidgetKind::Box);
        row.layout = Layout::Row;
        row.width = SizeSpec::Grow(1.0);
        row.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, row).unwrap();

        let mut scroll = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        scroll.layout = Layout::Row;
        scroll.width = SizeSpec::Fixed(64.0);
        scroll.height = SizeSpec::Fixed(32.0);
        let hlist = ui.add_node(Some(root), scroll).unwrap();
        let mut ids = Vec::new();
        for parent in [hlist, hlist, hlist, root] {
            let mut b = UiNode::new(
                NodeId(0),
                Some(parent),
                WidgetKind::Button {
                    label: "Go".into(),
                    scale: 1,
                },
            );
            b.action = "go".into();
            b.width = SizeSpec::Fixed(32.0);
            b.height = SizeSpec::Fixed(32.0);
            ids.push(ui.add_node(Some(parent), b).unwrap());
        }
        ui.update().unwrap();
        assert_eq!(ui.rect_of(ids[2]).unwrap().center_x(), 80.0);
        assert_eq!(ui.rect_of(ids[3]).unwrap().center_x(), 80.0);

        let report = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(report.unreachable_focus_count, 0, "{:?}", report.warnings);
        for id in ui.focus_order().to_vec() {
            assert_eq!(move_focus(&mut ui, FocusDir::Right).unwrap(), Some(id));
        }
    }

    // 3. Nested `Scroll` containers + outer footer:
    //    (3a) 2-level nested `Scroll` where `footer` sits directly at y=64..96 (cy=80): scrolling
    //         `outer` alone leaves `inner_btns[2]` tied at cy=80, scrolling `inner` alone also
    //         leaves `inner_btns[2]` tied at cy=80; ONLY scrolling BOTH (`outer=32, inner=32`,
    //         which strictly requires propagating `outer`'s offset into `inner`'s `prect`) shifts
    //         `inner_btns[2]` to cy=48 < 80 and exposes `footer`.
    //    (3b) 3-level nested `Scroll` (`outer -> mid -> inner`) requiring all three offsets to
    //         reach `32.0` sequentially to expose `footer`.
    {
        let mut ui = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let mut root_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root_box.width = SizeSpec::Grow(1.0);
        root_box.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, root_box).unwrap();

        // Outer Scroll (h=64): holds header (h=32) + inner Scroll (h=64, y=32..96).
        let mut outer = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        outer.width = SizeSpec::Grow(1.0);
        outer.height = SizeSpec::Fixed(64.0);
        let outer_id = ui.add_node(Some(root), outer).unwrap();

        let mut hdr = UiNode::new(
            NodeId(0),
            Some(outer_id),
            WidgetKind::Button {
                label: "Hdr".into(),
                scale: 1,
            },
        );
        hdr.action = "hdr".into();
        hdr.width = SizeSpec::Grow(1.0);
        hdr.height = SizeSpec::Fixed(32.0);
        let _hdr_id = ui.add_node(Some(outer_id), hdr).unwrap();

        let mut inner = UiNode::new(
            NodeId(0),
            Some(outer_id),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        inner.width = SizeSpec::Grow(1.0);
        inner.height = SizeSpec::Fixed(64.0);
        let inner_id = ui.add_node(Some(outer_id), inner).unwrap();

        let mut inner_btns = Vec::new();
        for i in 0..3 {
            let mut b = UiNode::new(
                NodeId(0),
                Some(inner_id),
                WidgetKind::Button {
                    label: format!("In{i}"),
                    scale: 1,
                },
            );
            b.action = format!("in.{i}");
            b.width = SizeSpec::Grow(1.0);
            b.height = SizeSpec::Fixed(32.0);
            inner_btns.push(ui.add_node(Some(inner_id), b).unwrap());
        }

        let mut footer = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Button {
                label: "Foot".into(),
                scale: 1,
            },
        );
        footer.action = "foot".into();
        footer.width = SizeSpec::Grow(1.0);
        footer.height = SizeSpec::Fixed(32.0);
        let footer_id = ui.add_node(Some(root), footer).unwrap();

        ui.update().unwrap();
        // Verify initial centers: inner_btns[1] ties footer at cy=80, inner_btns[2] starts at cy=112
        // (so neither single scroll alone can lift inner_btns[2] above footer's cy=80).
        assert_eq!(ui.rect_of(inner_btns[1]).unwrap().center_y(), 80.0);
        assert_eq!(ui.rect_of(inner_btns[2]).unwrap().center_y(), 112.0);
        assert_eq!(ui.rect_of(footer_id).unwrap().center_y(), 80.0);

        let report = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            report.unreachable_focus_count, 0,
            "2-level nested Scroll auto-scroll must expose outer footer: {:?}",
            report.warnings
        );
        for id in ui.focus_order().to_vec() {
            assert_eq!(move_focus(&mut ui, FocusDir::Down).unwrap(), Some(id));
        }
        let WidgetKind::Scroll {
            offset_y: outer_oy, ..
        } = ui.tree.get(outer_id).unwrap().kind
        else {
            unreachable!()
        };
        let WidgetKind::Scroll {
            offset_y: inner_oy, ..
        } = ui.tree.get(inner_id).unwrap().kind
        else {
            unreachable!()
        };
        assert_eq!(outer_oy, 32.0);
        assert_eq!(inner_oy, 32.0);

        // (3b) 3-level nested Scroll (`outer -> mid -> inner -> 3 rows`) + direct `footer` at cy=80.
        let mut ui3 = UiEngine::new(200.0, 200.0, UiTheme::default()).unwrap();
        let mut rb3 = UiNode::new(NodeId(0), None, WidgetKind::Box);
        rb3.width = SizeSpec::Grow(1.0);
        rb3.height = SizeSpec::Grow(1.0);
        let r3 = ui3.add_node(None, rb3).unwrap();

        let make_scroll = |parent: NodeId| {
            let mut s = UiNode::new(
                NodeId(0),
                Some(parent),
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar: false,
                },
            );
            s.width = SizeSpec::Grow(1.0);
            s.height = SizeSpec::Fixed(64.0);
            s
        };
        let make_btn = |parent: NodeId, label: &str, act: &str| {
            let mut b = UiNode::new(
                NodeId(0),
                Some(parent),
                WidgetKind::Button {
                    label: label.into(),
                    scale: 1,
                },
            );
            b.action = act.into();
            b.width = SizeSpec::Grow(1.0);
            b.height = SizeSpec::Fixed(32.0);
            b
        };

        let s_out = ui3.add_node(Some(r3), make_scroll(r3)).unwrap();
        ui3.add_node(Some(s_out), make_btn(s_out, "H0", "h0"))
            .unwrap();
        let s_mid = ui3.add_node(Some(s_out), make_scroll(s_out)).unwrap();
        ui3.add_node(Some(s_mid), make_btn(s_mid, "H1", "h1"))
            .unwrap();
        let s_in = ui3.add_node(Some(s_mid), make_scroll(s_mid)).unwrap();
        for i in 0..3 {
            ui3.add_node(
                Some(s_in),
                make_btn(s_in, &format!("L{i}"), &format!("l.{i}")),
            )
            .unwrap();
        }
        let foot3 = ui3.add_node(Some(r3), make_btn(r3, "F3", "f3")).unwrap();
        ui3.update().unwrap();
        assert_eq!(ui3.rect_of(foot3).unwrap().center_y(), 80.0);

        let rep3 = evaluate_qa(&ui3, UiQaBudgets::default());
        assert_eq!(
            rep3.unreachable_focus_count, 0,
            "3-level nested Scroll auto-scroll must expose outer footer: {:?}",
            rep3.warnings
        );
        for id in ui3.focus_order().to_vec() {
            assert_eq!(move_focus(&mut ui3, FocusDir::Down).unwrap(), Some(id));
        }
        for sid in [s_out, s_mid, s_in] {
            let WidgetKind::Scroll { offset_y, .. } = ui3.tree.get(sid).unwrap().kind else {
                unreachable!()
            };
            assert_eq!(offset_y, 32.0, "scroll {:?} must scroll by 32", sid);
        }
    }

    // 4. Pre-scrolled initial states:
    //    (4a) `focused == None` with `Scroll` pre-scrolled to bottom so `rows[0]` (`focus_order[0]`)
    //         sits above the scroll fold at `cy = 16.0 == hdr_id.cy`; initial snap auto-scrolls
    //         `rows[0]` back to `cy = 48.0`, exposing `hdr_id` on `Up`.
    //    (4b) `focused == Some(rows[0])` while pre-scrolled to `offset_y = 32`: first `Up` finds no
    //         target (exact `cy = 16.0` tie) and self-scrolls `rows[0]` back into view (`cy = 48.0`),
    //         so the second `Up` reaches `hdr_id`.
    {
        let mut ui = UiEngine::new(200.0, 160.0, UiTheme::default()).unwrap();
        let mut root_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root_box.width = SizeSpec::Grow(1.0);
        root_box.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, root_box).unwrap();

        // Header button at y = 0..32 (cy = 16).
        let mut hdr = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Button {
                label: "Top".into(),
                scale: 1,
            },
        );
        hdr.action = "top".into();
        hdr.width = SizeSpec::Grow(1.0);
        hdr.height = SizeSpec::Fixed(32.0);
        hdr.tab_order = 10; // Make list's btn0 come FIRST in focus_order!
        let hdr_id = ui.add_node(Some(root), hdr).unwrap();

        // Scroll at y = 32..96 (h=64) with 3 rows of h=32 (max_y = 32).
        let mut scroll = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        scroll.width = SizeSpec::Grow(1.0);
        scroll.height = SizeSpec::Fixed(64.0);
        let list = ui.add_node(Some(root), scroll).unwrap();
        let mut rows = Vec::new();
        for i in 0..3 {
            let mut b = UiNode::new(
                NodeId(0),
                Some(list),
                WidgetKind::Button {
                    label: format!("R{i}"),
                    scale: 1,
                },
            );
            b.action = format!("r.{i}");
            b.width = SizeSpec::Grow(1.0);
            b.height = SizeSpec::Fixed(32.0);
            b.tab_order = i;
            rows.push(ui.add_node(Some(list), b).unwrap());
        }
        ui.update().unwrap();
        // Scroll list to offset_y = 32: rows[0] moves to y = 0..32 (cy = 16 == hdr_id.cy!).
        ui.set_scroll_offset(list, 0.0, 32.0).unwrap();
        ui.update().unwrap();
        assert_eq!(ui.rect_of(rows[0]).unwrap().center_y(), 16.0);
        assert_eq!(ui.rect_of(hdr_id).unwrap().center_y(), 16.0);
        assert_eq!(ui.focus_order()[0], rows[0]);

        // (4a) focused == None: starting pre-scrolled at offset_y=32, first directional move_focus
        // snaps to rows[0] and auto-scrolls list -> 0 (moving rows[0] to cy = 48 so Up reaches
        // hdr_id). Verify both `evaluate_qa` and real `move_focus` agree.
        let rep_none = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            rep_none.unreachable_focus_count, 0,
            "pre-scrolled focused==None must reach hdr_id cleanly: {:?}",
            rep_none.warnings
        );
        let mut ui_none_check = ui.clone();
        assert_eq!(
            move_focus(&mut ui_none_check, FocusDir::Down).unwrap(),
            Some(rows[0])
        );
        assert_eq!(
            move_focus(&mut ui_none_check, FocusDir::Up).unwrap(),
            Some(hdr_id)
        );

        // (4b) focused == Some(rows[0]) while pre-scrolled to 32: Up has no target (hdr_id is at
        // same cy=16), so real move_focus(Up) keeps rows[0] AND calls auto_scroll_into_view(rows[0])
        // which scrolls list -> 0, moving rows[0] to cy=48 so a second Up reaches hdr_id!
        ui.set_focus(Some(rows[0])).unwrap();
        ui.update().unwrap();
        let rep_some = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            rep_some.unreachable_focus_count, 0,
            "focused==Some(offscreen) self-scroll on Up must expose hdr_id: {:?}",
            rep_some.warnings
        );
        // Verify real move_focus reproduces the exact 2-step Up sequence!
        assert_eq!(move_focus(&mut ui, FocusDir::Up).unwrap(), Some(rows[0]));
        assert_eq!(move_focus(&mut ui, FocusDir::Up).unwrap(), Some(hdr_id));
    }

    // 5. Dual long side-by-side Scroll lists (300 rows each) + bottom footer = 601 focusable nodes:
    //    `601 * 16 = 9_616 > MAX_FOCUS_QA_STATES (8_192)`, genuinely proving 2-bucket fresh-first
    //    sparse BFS avoids revisit-budget exhaustion and reaches all 601 controls.
    {
        let mut ui = UiEngine::new(240.0, 160.0, UiTheme::default()).unwrap();
        let mut root_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root_box.width = SizeSpec::Grow(1.0);
        root_box.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, root_box).unwrap();

        let mut split = UiNode::new(NodeId(0), Some(root), WidgetKind::Box);
        split.layout = Layout::Row;
        split.width = SizeSpec::Grow(1.0);
        split.height = SizeSpec::Fixed(64.0);
        let split_id = ui.add_node(Some(root), split).unwrap();

        for side in 0..2 {
            let mut sc = UiNode::new(
                NodeId(0),
                Some(split_id),
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar: false,
                },
            );
            sc.width = SizeSpec::Fixed(120.0);
            sc.height = SizeSpec::Fixed(64.0);
            let sc_id = ui.add_node(Some(split_id), sc).unwrap();
            for r in 0..300 {
                let mut b = UiNode::new(
                    NodeId(0),
                    Some(sc_id),
                    WidgetKind::Button {
                        label: format!("S{side}R{r}"),
                        scale: 1,
                    },
                );
                b.action = format!("s{side}.r{r}");
                b.width = SizeSpec::Grow(1.0);
                b.height = SizeSpec::Fixed(32.0);
                ui.add_node(Some(sc_id), b).unwrap();
            }
        }
        let mut footer = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Button {
                label: "Done".into(),
                scale: 1,
            },
        );
        footer.action = "done".into();
        footer.width = SizeSpec::Grow(1.0);
        footer.height = SizeSpec::Fixed(32.0);
        ui.add_node(Some(root), footer).unwrap();

        ui.update().unwrap();
        assert_eq!(ui.focus_order().len(), 601);
        let report = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            report.unreachable_focus_count, 0,
            "dual 300-row scroll lists + footer must all be reachable without state explosion: {:?}",
            report.warnings
        );
    }

    // 6. Genuinely unreachable controls MUST still emit `W-UI-FOCUS`:
    //    (6a) Two identically-centered stacked buttons inside a Scroll.
    //    (6b) Sibling overlaid at the exact center of an unscrollable bottom row (max_y == 0).
    //    (6c) Focusable button inside a 0x0 Scroll and inside an off-screen Scroll.
    {
        // (6a) Identically-centered Stack inside Scroll:
        let mut ui = UiEngine::new(200.0, 120.0, UiTheme::default()).unwrap();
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
        sc.layout = Layout::Stack;
        sc.width = SizeSpec::Fixed(200.0);
        sc.height = SizeSpec::Fixed(64.0);
        let sc_id = ui.add_node(None, sc).unwrap();
        let mut b0 = UiNode::new(
            NodeId(0),
            Some(sc_id),
            WidgetKind::Button {
                label: "A".into(),
                scale: 1,
            },
        );
        b0.action = "a".into();
        b0.width = SizeSpec::Fixed(100.0);
        b0.height = SizeSpec::Fixed(32.0);
        let _b0_id = ui.add_node(Some(sc_id), b0).unwrap();
        let mut b1 = UiNode::new(
            NodeId(0),
            Some(sc_id),
            WidgetKind::Button {
                label: "B".into(),
                scale: 1,
            },
        );
        b1.action = "b".into();
        b1.width = SizeSpec::Fixed(100.0);
        b1.height = SizeSpec::Fixed(32.0);
        let b1_id = ui.add_node(Some(sc_id), b1).unwrap();
        ui.update().unwrap();
        let qa = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(qa.unreachable_focus_count, 1);
        assert!(
            qa.warnings
                .iter()
                .any(|w| w.code == "W-UI-FOCUS" && w.node == b1_id.0),
            "{:?}",
            qa.warnings
        );

        // (6b) Unscrollable Scroll (h=96, 3 rows of h=32 => max_y=0) overlaid by a Stack sibling
        //      at the exact bottom row's center (y=64..96, cy=80): truly unreachable by D-pad!
        let mut ui2 = UiEngine::new(200.0, 120.0, UiTheme::default()).unwrap();
        let mut stack = UiNode::new(NodeId(0), None, WidgetKind::Box);
        stack.layout = Layout::Stack;
        stack.width = SizeSpec::Grow(1.0);
        stack.height = SizeSpec::Grow(1.0);
        let st_id = ui2.add_node(None, stack).unwrap();

        let mut sc2 = UiNode::new(
            NodeId(0),
            Some(st_id),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        sc2.width = SizeSpec::Fixed(200.0);
        sc2.height = SizeSpec::Fixed(96.0);
        let sc2_id = ui2.add_node(Some(st_id), sc2).unwrap();
        for i in 0..3 {
            let mut b = UiNode::new(
                NodeId(0),
                Some(sc2_id),
                WidgetKind::Button {
                    label: format!("U{i}"),
                    scale: 1,
                },
            );
            b.action = format!("u.{i}");
            b.width = SizeSpec::Grow(1.0);
            b.height = SizeSpec::Fixed(32.0);
            ui2.add_node(Some(sc2_id), b).unwrap();
        }
        // Overlay column putting `ghost` at exact y=64..96 (cy=80 == U2's immutable cy=80).
        let mut overlay = UiNode::new(NodeId(0), Some(st_id), WidgetKind::Box);
        overlay.width = SizeSpec::Fixed(200.0);
        overlay.height = SizeSpec::Fixed(96.0);
        let ov_id = ui2.add_node(Some(st_id), overlay).unwrap();
        let mut sp = UiNode::new(NodeId(0), Some(ov_id), WidgetKind::Box);
        sp.width = SizeSpec::Fixed(200.0);
        sp.height = SizeSpec::Fixed(64.0);
        ui2.add_node(Some(ov_id), sp).unwrap();
        let mut ghost = UiNode::new(
            NodeId(0),
            Some(ov_id),
            WidgetKind::Button {
                label: "Ghost".into(),
                scale: 1,
            },
        );
        ghost.action = "ghost".into();
        ghost.width = SizeSpec::Grow(1.0);
        ghost.height = SizeSpec::Fixed(32.0);
        let ghost_id = ui2.add_node(Some(ov_id), ghost).unwrap();
        ui2.update().unwrap();
        let qa2 = evaluate_qa(&ui2, UiQaBudgets::default());
        assert!(
            qa2.warnings
                .iter()
                .any(|w| w.code == "W-UI-FOCUS" && w.node == ghost_id.0),
            "unscrollable bottom-row overlap must keep W-UI-FOCUS on ghost_id: {:?}",
            qa2.warnings
        );

        // (6c) Button inside 0x0 Scroll MUST keep W-UI-FOCUS:
        let mut ui3 = UiEngine::new(200.0, 120.0, UiTheme::default()).unwrap();
        let mut zero_sc = UiNode::new(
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
        zero_sc.width = SizeSpec::Fixed(0.0);
        zero_sc.height = SizeSpec::Fixed(0.0);
        let zsc_id = ui3.add_node(None, zero_sc).unwrap();
        let mut trapped = UiNode::new(
            NodeId(0),
            Some(zsc_id),
            WidgetKind::Button {
                label: "Trapped".into(),
                scale: 1,
            },
        );
        trapped.action = "trap".into();
        trapped.width = SizeSpec::Fixed(80.0);
        trapped.height = SizeSpec::Fixed(32.0);
        let trapped_id = ui3.add_node(Some(zsc_id), trapped).unwrap();
        ui3.update().unwrap();
        let qa3 = evaluate_qa(&ui3, UiQaBudgets::default());
        assert_eq!(qa3.unreachable_focus_count, 1);
        assert!(
            qa3.warnings
                .iter()
                .any(|w| w.code == "W-UI-FOCUS" && w.node == trapped_id.0),
            "{:?}",
            qa3.warnings
        );

        // Button inside a non-zero Scroll pushed completely off-screen MUST also keep W-UI-FOCUS:
        let mut ui4 = UiEngine::new(200.0, 120.0, UiTheme::default()).unwrap();
        let mut root4 = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root4.width = SizeSpec::Grow(1.0);
        root4.height = SizeSpec::Grow(1.0);
        let r4_id = ui4.add_node(None, root4).unwrap();
        let mut spacer = UiNode::new(NodeId(0), Some(r4_id), WidgetKind::Box);
        spacer.width = SizeSpec::Grow(1.0);
        spacer.height = SizeSpec::Fixed(140.0);
        ui4.add_node(Some(r4_id), spacer).unwrap();
        let mut off_sc = UiNode::new(
            NodeId(0),
            Some(r4_id),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        off_sc.width = SizeSpec::Grow(1.0);
        off_sc.height = SizeSpec::Fixed(64.0);
        let off_sc_id = ui4.add_node(Some(r4_id), off_sc).unwrap();
        let mut off_btn = UiNode::new(
            NodeId(0),
            Some(off_sc_id),
            WidgetKind::Button {
                label: "Hidden".into(),
                scale: 1,
            },
        );
        off_btn.action = "hidden".into();
        off_btn.width = SizeSpec::Fixed(80.0);
        off_btn.height = SizeSpec::Fixed(32.0);
        let off_btn_id = ui4.add_node(Some(off_sc_id), off_btn).unwrap();
        ui4.update().unwrap();
        let qa4 = evaluate_qa(&ui4, UiQaBudgets::default());
        assert_eq!(qa4.unreachable_focus_count, 1);
        assert!(
            qa4.warnings
                .iter()
                .any(|w| w.code == "W-UI-FOCUS" && w.node == off_btn_id.0),
            "{:?}",
            qa4.warnings
        );

        // (6d) Rigid non-Scroll `clip_children: true` containers clipping descendants to empty in
        //      all three scroll frames (leaf-to-Scroll including padded inner height == 0, between
        //      nested Scrolls, and above outer Scroll) MUST emit `W-UI-FOCUS`:
        for mode in [
            "zero_h",
            "pushed",
            "padded_zero",
            "between_scrolls",
            "above_scroll",
        ] {
            let mut ui5 = UiEngine::new(200.0, 120.0, UiTheme::default()).unwrap();
            let make_sc = |parent: Option<NodeId>| {
                let mut s = UiNode::new(
                    NodeId(0),
                    parent,
                    WidgetKind::Scroll {
                        content_w: 0.0,
                        content_h: 0.0,
                        offset_x: 0.0,
                        offset_y: 0.0,
                        show_bar: false,
                    },
                );
                s.width = SizeSpec::Fixed(200.0);
                s.height = SizeSpec::Fixed(64.0);
                s
            };
            let clipped_btn_id = match mode {
                "zero_h" | "pushed" | "padded_zero" => {
                    let sc5_id = ui5.add_node(None, make_sc(None)).unwrap();
                    let mut clipper = UiNode::new(NodeId(0), Some(sc5_id), WidgetKind::Box);
                    clipper.clip_children = true;
                    clipper.width = SizeSpec::Fixed(200.0);
                    clipper.height = SizeSpec::Fixed(if mode == "zero_h" { 0.0 } else { 32.0 });
                    if mode == "padded_zero" {
                        clipper.padding = [16.0, 0.0, 16.0, 0.0];
                    }
                    let clip_id = ui5.add_node(Some(sc5_id), clipper).unwrap();
                    if mode == "pushed" {
                        let mut sp = UiNode::new(NodeId(0), Some(clip_id), WidgetKind::Box);
                        sp.width = SizeSpec::Fixed(200.0);
                        sp.height = SizeSpec::Fixed(40.0);
                        ui5.add_node(Some(clip_id), sp).unwrap();
                    }
                    let mut btn = UiNode::new(
                        NodeId(0),
                        Some(clip_id),
                        WidgetKind::Button {
                            label: "Clipped".into(),
                            scale: 1,
                        },
                    );
                    btn.action = "clipped".into();
                    btn.width = SizeSpec::Fixed(80.0);
                    btn.height = SizeSpec::Fixed(32.0);
                    ui5.add_node(Some(clip_id), btn).unwrap()
                }
                "between_scrolls" => {
                    let outer_id = ui5.add_node(None, make_sc(None)).unwrap();
                    let mut clipper = UiNode::new(NodeId(0), Some(outer_id), WidgetKind::Box);
                    clipper.clip_children = true;
                    clipper.width = SizeSpec::Fixed(200.0);
                    clipper.height = SizeSpec::Fixed(0.0);
                    let clip_id = ui5.add_node(Some(outer_id), clipper).unwrap();
                    let inner_id = ui5.add_node(Some(clip_id), make_sc(Some(clip_id))).unwrap();
                    let mut btn = UiNode::new(
                        NodeId(0),
                        Some(inner_id),
                        WidgetKind::Button {
                            label: "Clipped".into(),
                            scale: 1,
                        },
                    );
                    btn.action = "clipped".into();
                    btn.width = SizeSpec::Fixed(80.0);
                    btn.height = SizeSpec::Fixed(32.0);
                    ui5.add_node(Some(inner_id), btn).unwrap()
                }
                "above_scroll" => {
                    let mut clipper = UiNode::new(NodeId(0), None, WidgetKind::Box);
                    clipper.clip_children = true;
                    clipper.width = SizeSpec::Fixed(200.0);
                    clipper.height = SizeSpec::Fixed(10.0);
                    let clip_id = ui5.add_node(None, clipper).unwrap();
                    let mut sp = UiNode::new(NodeId(0), Some(clip_id), WidgetKind::Box);
                    sp.width = SizeSpec::Fixed(200.0);
                    sp.height = SizeSpec::Fixed(20.0);
                    ui5.add_node(Some(clip_id), sp).unwrap();
                    let sc_id = ui5.add_node(Some(clip_id), make_sc(Some(clip_id))).unwrap();
                    let mut btn = UiNode::new(
                        NodeId(0),
                        Some(sc_id),
                        WidgetKind::Button {
                            label: "Clipped".into(),
                            scale: 1,
                        },
                    );
                    btn.action = "clipped".into();
                    btn.width = SizeSpec::Fixed(80.0);
                    btn.height = SizeSpec::Fixed(32.0);
                    ui5.add_node(Some(sc_id), btn).unwrap()
                }
                _ => unreachable!(),
            };
            ui5.update().unwrap();
            let qa5 = evaluate_qa(&ui5, UiQaBudgets::default());
            assert_eq!(qa5.unreachable_focus_count, 1, "mode={mode}");
            assert!(
                qa5.warnings
                    .iter()
                    .any(|w| w.code == "W-UI-FOCUS" && w.node == clipped_btn_id.0),
                "mode={mode}: {:?}",
                qa5.warnings
            );
        }
    }

    // 7. Fractional padding + fractional row height scroll-clamp parity with real `move_focus`:
    //    scroll has asymmetric non-dyadic padding [1.3, 1.7, 2.1, 0.9] and 3 rows of h=24.3
    //    inside a 52.0px Scroll followed by a footer colliding with row 2's initial center.
    {
        let mut ui = UiEngine::new(200.0, 160.0, UiTheme::default()).unwrap();
        let mut root_box = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root_box.width = SizeSpec::Grow(1.0);
        root_box.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, root_box).unwrap();
        let mut sc = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        sc.width = SizeSpec::Grow(1.0);
        sc.height = SizeSpec::Fixed(52.0);
        sc.padding = [1.3, 1.7, 2.1, 0.9];
        let sc_id = ui.add_node(Some(root), sc).unwrap();
        let mut ids = Vec::new();
        for i in 0..3 {
            let mut b = UiNode::new(
                NodeId(0),
                Some(sc_id),
                WidgetKind::Button {
                    label: format!("F{i}"),
                    scale: 1,
                },
            );
            b.action = format!("f.{i}");
            b.width = SizeSpec::Grow(1.0);
            b.height = SizeSpec::Fixed(24.3);
            ids.push(ui.add_node(Some(sc_id), b).unwrap());
        }
        // Row 2 starts at y = 1.3 + 48.6 = 49.9, cy = 62.05.
        // Footer starts at y = 52.0 with h = 20.1 => cy = 62.05 (exact fractional tie!).
        let mut foot = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Button {
                label: "End".into(),
                scale: 1,
            },
        );
        foot.action = "end".into();
        foot.width = SizeSpec::Grow(1.0);
        foot.height = SizeSpec::Fixed(20.1);
        ids.push(ui.add_node(Some(root), foot).unwrap());
        ui.update().unwrap();
        assert!(
            (ui.rect_of(ids[2]).unwrap().center_y() - ui.rect_of(ids[3]).unwrap().center_y()).abs()
                < 0.1
        );

        let report = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(report.unreachable_focus_count, 0, "{:?}", report.warnings);
        for &id in &ids {
            assert_eq!(move_focus(&mut ui, FocusDir::Down).unwrap(), Some(id));
        }
    }

    // 8. Full ECS `scrim_ui::PLUGIN` end-to-end check: `ui::no_unreachable_focus` and
    //    `ui::readable` pass cleanly on the #377 layout without perturbing `Sim::hash()`.
    {
        let mut app = App::new();
        app.plugin(&scrim_ui::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        {
            let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
            cfg.viewport_w = 200.0;
            cfg.viewport_h = 160.0;
        }
        {
            let mut store = sim.world.try_opaque_mut::<UiStore>().unwrap();
            let eng = store.engine_mut();
            let mut column = UiNode::new(NodeId(0), None, WidgetKind::Box);
            column.width = SizeSpec::Grow(1.0);
            column.height = SizeSpec::Grow(1.0);
            let root = eng.add_node(None, column).unwrap();
            let mut scroll = UiNode::new(
                NodeId(0),
                Some(root),
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar: false,
                },
            );
            scroll.width = SizeSpec::Grow(1.0);
            scroll.height = SizeSpec::Fixed(64.0);
            let list = eng.add_node(Some(root), scroll).unwrap();
            for parent in [list, list, list, root] {
                let mut b = UiNode::new(
                    NodeId(0),
                    Some(parent),
                    WidgetKind::Button {
                        label: "Select".into(),
                        scale: 1,
                    },
                );
                b.action = "select".into();
                b.width = SizeSpec::Grow(1.0);
                b.height = SizeSpec::Fixed(32.0);
                eng.add_node(Some(parent), b).unwrap();
            }
        }
        sim.step().unwrap();
        let hash_before = sim.hash().unwrap();
        let no_unreachable = scrim_ui::ASSERTIONS
            .iter()
            .find(|a| a.name == "no_unreachable_focus")
            .unwrap();
        let readable = scrim_ui::ASSERTIONS
            .iter()
            .find(|a| a.name == "readable")
            .unwrap();
        assert_eq!((no_unreachable.f)(&sim, &json!({})).unwrap()["ok"], true);
        assert_eq!((readable.f)(&sim, &json!({})).unwrap()["ok"], true);
        assert_eq!(sim.hash().unwrap(), hash_before);
    }

    // 9. Single-scroll >16 revisit completeness: 18 rows `A_0..A_17` inside a single 1-row Scroll
    //    (h=32, y=100..132), stacked target `T` (with `T.0 < A_17.0` and `A_0..A_16 < T.0`), and
    //    right sibling `B`. Reaching `T` requires revisiting `B` at `offset_y = 17 * 32 = 544`
    //    (the 18th scroll offset!) so `B -> Left` breaks the `(50, 116)` tie in favor of `T`.
    {
        let mut ui = UiEngine::new(200.0, 160.0, UiTheme::default()).unwrap();
        let mut stack = UiNode::new(NodeId(0), None, WidgetKind::Box);
        stack.layout = Layout::Stack;
        stack.width = SizeSpec::Grow(1.0);
        stack.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, stack).unwrap();

        // Layer 1: spacer (h=100) + 1-row Scroll (100x32 at y=100..132).
        let mut col_l = UiNode::new(NodeId(0), Some(root), WidgetKind::Box);
        col_l.width = SizeSpec::Fixed(100.0);
        col_l.height = SizeSpec::Grow(1.0);
        let col_l_id = ui.add_node(Some(root), col_l).unwrap();
        let mut sp_l = UiNode::new(NodeId(0), Some(col_l_id), WidgetKind::Box);
        sp_l.width = SizeSpec::Fixed(100.0);
        sp_l.height = SizeSpec::Fixed(100.0);
        ui.add_node(Some(col_l_id), sp_l).unwrap();
        let mut sc = UiNode::new(
            NodeId(0),
            Some(col_l_id),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        sc.width = SizeSpec::Fixed(100.0);
        sc.height = SizeSpec::Fixed(32.0);
        let list = ui.add_node(Some(col_l_id), sc).unwrap();

        let make_a = |i: usize| {
            let mut b = UiNode::new(
                NodeId(0),
                Some(list),
                WidgetKind::Button {
                    label: format!("A{i}"),
                    scale: 1,
                },
            );
            b.action = format!("a.{i}");
            b.width = SizeSpec::Fixed(100.0);
            b.height = SizeSpec::Fixed(32.0);
            b
        };
        for i in 0..17 {
            ui.add_node(Some(list), make_a(i)).unwrap();
        }

        // Layer 2: stacked `T` at exact (0..100, 100..132), allocated BEFORE `A_17` so `T < A_17`.
        let mut col_t = UiNode::new(NodeId(0), Some(root), WidgetKind::Box);
        col_t.width = SizeSpec::Fixed(100.0);
        col_t.height = SizeSpec::Grow(1.0);
        let col_t_id = ui.add_node(Some(root), col_t).unwrap();
        let mut sp_t = UiNode::new(NodeId(0), Some(col_t_id), WidgetKind::Box);
        sp_t.width = SizeSpec::Fixed(100.0);
        sp_t.height = SizeSpec::Fixed(100.0);
        ui.add_node(Some(col_t_id), sp_t).unwrap();
        let mut t_btn = UiNode::new(
            NodeId(0),
            Some(col_t_id),
            WidgetKind::Button {
                label: "T".into(),
                scale: 1,
            },
        );
        t_btn.action = "t".into();
        t_btn.width = SizeSpec::Fixed(100.0);
        t_btn.height = SizeSpec::Fixed(32.0);
        let t_id = ui.add_node(Some(col_t_id), t_btn).unwrap();

        // Add `A_17` AFTER `T` so `T.0 < A_17.0`.
        let a17_id = ui.add_node(Some(list), make_a(17)).unwrap();
        assert!(t_id < a17_id);

        // Layer 3: right sibling `B` at (100..140, 100..132), center (120, 116).
        let mut row_b = UiNode::new(NodeId(0), Some(root), WidgetKind::Box);
        row_b.layout = Layout::Row;
        row_b.width = SizeSpec::Fixed(140.0);
        row_b.height = SizeSpec::Grow(1.0);
        let row_b_id = ui.add_node(Some(root), row_b).unwrap();
        let mut sp_bx = UiNode::new(NodeId(0), Some(row_b_id), WidgetKind::Box);
        sp_bx.width = SizeSpec::Fixed(100.0);
        sp_bx.height = SizeSpec::Grow(1.0);
        ui.add_node(Some(row_b_id), sp_bx).unwrap();
        let mut col_b = UiNode::new(NodeId(0), Some(row_b_id), WidgetKind::Box);
        col_b.width = SizeSpec::Fixed(40.0);
        col_b.height = SizeSpec::Grow(1.0);
        let col_b_id = ui.add_node(Some(row_b_id), col_b).unwrap();
        let mut sp_by = UiNode::new(NodeId(0), Some(col_b_id), WidgetKind::Box);
        sp_by.width = SizeSpec::Fixed(40.0);
        sp_by.height = SizeSpec::Fixed(100.0);
        ui.add_node(Some(col_b_id), sp_by).unwrap();
        let mut b_btn = UiNode::new(
            NodeId(0),
            Some(col_b_id),
            WidgetKind::Button {
                label: "B".into(),
                scale: 1,
            },
        );
        b_btn.action = "b".into();
        b_btn.width = SizeSpec::Fixed(40.0);
        b_btn.height = SizeSpec::Fixed(32.0);
        let b_id = ui.add_node(Some(col_b_id), b_btn).unwrap();

        ui.update().unwrap();
        assert_eq!(ui.rect_of(t_id).unwrap().center_x(), 50.0);
        assert_eq!(ui.rect_of(t_id).unwrap().center_y(), 116.0);
        assert_eq!(ui.rect_of(b_id).unwrap().center_x(), 120.0);
        assert_eq!(ui.rect_of(b_id).unwrap().center_y(), 116.0);

        let report = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            report.unreachable_focus_count, 0,
            "single-scroll UI must not throttle revisits on B and miss T: {:?}",
            report.warnings
        );

        // Verify exact 20-press real `move_focus` sequence reaches `T`.
        for _ in 0..18 {
            move_focus(&mut ui, FocusDir::Down).unwrap();
        }
        assert_eq!(ui.focused, Some(a17_id));
        assert_eq!(move_focus(&mut ui, FocusDir::Right).unwrap(), Some(b_id));
        assert_eq!(move_focus(&mut ui, FocusDir::Left).unwrap(), Some(t_id));
    }

    // 10. Dirty-state snapshot consistency & invalid `pub ui.focused` parity:
    //     Calling `set_scroll_offset` and `set_padding` WITHOUT `update()` must keep
    //     `evaluate_qa` / `describe_ui_json` internally consistent with the last painted
    //     snapshot (zero stale/live mixing), and invalid `ui.focused` with `dirty == 0`
    //     must behave identically in `evaluate_qa` and `move_focus`.
    {
        let mut ui = UiEngine::new(200.0, 160.0, UiTheme::default()).unwrap();
        let mut col = UiNode::new(NodeId(0), None, WidgetKind::Box);
        col.width = SizeSpec::Grow(1.0);
        col.height = SizeSpec::Grow(1.0);
        let root = ui.add_node(None, col).unwrap();
        let mut sc = UiNode::new(
            NodeId(0),
            Some(root),
            WidgetKind::Scroll {
                content_w: 0.0,
                content_h: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                show_bar: false,
            },
        );
        sc.width = SizeSpec::Grow(1.0);
        sc.height = SizeSpec::Fixed(64.0);
        let list = ui.add_node(Some(root), sc).unwrap();
        let mut ids = Vec::new();
        for parent in [list, list, list, root] {
            let mut b = UiNode::new(
                NodeId(0),
                Some(parent),
                WidgetKind::Button {
                    label: "Row".into(),
                    scale: 1,
                },
            );
            b.action = "row".into();
            b.width = SizeSpec::Grow(1.0);
            b.height = SizeSpec::Fixed(32.0);
            ids.push(ui.add_node(Some(parent), b).unwrap());
        }
        ui.update().unwrap();
        let qa_clean = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(qa_clean.unreachable_focus_count, 0);

        // Mutate scroll offset and padding WITHOUT calling `update()`.
        ui.set_scroll_offset(list, 0.0, 32.0).unwrap();
        ui.set_padding(root, [20.0, 20.0, 20.0, 20.0]).unwrap();
        ui.set_padding(list, [10.0, 10.0, 10.0, 10.0]).unwrap();
        assert_ne!(ui.dirty_flags(), 0);
        let qa_dirty = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(
            qa_dirty, qa_clean,
            "dirty evaluate_qa must stay consistent with the last laid-out/painted snapshot"
        );
        let desc = scrim_ui::describe_ui_json(&ui, UiQaBudgets::default());
        assert_eq!(desc["dirty"], true);
        assert_eq!(desc["qa"]["unreachable_focus_count"], 0);

        // Clean up and verify poked invalid `ui.focused` with `dirty == 0` agrees between QA & move_focus.
        ui.set_padding(root, [0.0; 4]).unwrap();
        ui.set_padding(list, [0.0; 4]).unwrap();
        ui.set_scroll_offset(list, 0.0, 0.0).unwrap();
        ui.update().unwrap();
        ui.focused = Some(NodeId(9999));
        assert_eq!(ui.dirty_flags(), 0);
        let qa_invalid_focus = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(qa_invalid_focus.unreachable_focus_count, 0);
        assert_eq!(move_focus(&mut ui, FocusDir::Down).unwrap(), Some(ids[0]));

        // `clear_tree()` without `update()` must clear per-node scratch cleanly so `evaluate_qa`
        // and `describe_ui_json` never OOB-panic or inherit stale `focus_order`/scroll offsets,
        // even when an unreachable focusable button existed before clearing.
        let mut ui_clr = UiEngine::new(200.0, 120.0, UiTheme::default()).unwrap();
        let mut sc_clr = UiNode::new(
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
        sc_clr.layout = Layout::Stack;
        sc_clr.width = SizeSpec::Fixed(200.0);
        sc_clr.height = SizeSpec::Fixed(64.0);
        let sc_clr_id = ui_clr.add_node(None, sc_clr).unwrap();
        for lbl in ["A", "B"] {
            let mut b = UiNode::new(
                NodeId(0),
                Some(sc_clr_id),
                WidgetKind::Button {
                    label: lbl.into(),
                    scale: 1,
                },
            );
            b.action = "act".into();
            b.width = SizeSpec::Fixed(100.0);
            b.height = SizeSpec::Fixed(32.0);
            ui_clr.add_node(Some(sc_clr_id), b).unwrap();
        }
        ui_clr.update().unwrap();
        assert_eq!(
            evaluate_qa(&ui_clr, UiQaBudgets::default()).unreachable_focus_count,
            1
        );

        ui_clr.clear_tree();
        assert_ne!(ui_clr.dirty_flags(), 0);
        let qa_cleared = evaluate_qa(&ui_clr, UiQaBudgets::default());
        assert_eq!(qa_cleared.node_count, 0);
        assert_eq!(qa_cleared.focusable_count, 0);
        assert_eq!(qa_cleared.unreachable_focus_count, 0);
        let desc_cleared = scrim_ui::describe_ui_json(&ui_clr, UiQaBudgets::default());
        assert_eq!(desc_cleared["dirty"], true);
        assert_eq!(desc_cleared["qa"]["unreachable_focus_count"], 0);

        // Adding a smaller tree after `clear_tree()` without `update()` must not panic or inherit
        // stale `focus_order` entries from the cleared tree.
        let mut solo = UiNode::new(
            NodeId(0),
            None,
            WidgetKind::Button {
                label: "Solo".into(),
                scale: 1,
            },
        );
        solo.action = "solo".into();
        solo.width = SizeSpec::Fixed(80.0);
        solo.height = SizeSpec::Fixed(32.0);
        ui_clr.add_node(None, solo).unwrap();
        let qa_after_readd = evaluate_qa(&ui_clr, UiQaBudgets::default());
        assert_eq!(qa_after_readd.node_count, 1);
        assert_eq!(qa_after_readd.unreachable_focus_count, 0);
        assert!(ui_clr.focus_order().is_empty());
    }

    // 11. Valid 4,002-focus-node (4,052 total nodes) 40-deep nested scrolled stress tree:
    //     verifies deterministic bounded conservative termination under `MAX_FOCUS_QA_WORK`.
    {
        let mut ui = UiEngine::new(400.0, 400.0, UiTheme::default()).unwrap();
        let mut parent: Option<NodeId> = None;
        // 40 nested Scroll containers (within MAX_UI_DEPTH = 64).
        for _ in 0..40 {
            let mut s = UiNode::new(
                NodeId(0),
                parent,
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar: false,
                },
            );
            s.width = SizeSpec::Fixed(320.0);
            s.height = SizeSpec::Fixed(160.0);
            let sid = ui.add_node(parent, s).unwrap();
            parent = Some(sid);
        }
        let inner_scroll = parent.unwrap();
        let mut container = UiNode::new(NodeId(0), Some(inner_scroll), WidgetKind::Box);
        container.width = SizeSpec::Fixed(320.0);
        container.height = SizeSpec::Auto;
        let cont_id = ui.add_node(Some(inner_scroll), container).unwrap();

        // 8 groups x 500 buttons = 4,000 buttons (within MAX_CHILDREN_PER_NODE = 512, MAX_UI_NODES = 4096).
        for g in 0..8 {
            let mut grp = UiNode::new(NodeId(0), Some(cont_id), WidgetKind::Box);
            grp.width = SizeSpec::Fixed(320.0);
            grp.height = SizeSpec::Auto;
            let gid = ui.add_node(Some(cont_id), grp).unwrap();
            for i in 0..500 {
                let mut b = UiNode::new(
                    NodeId(0),
                    Some(gid),
                    WidgetKind::Button {
                        label: format!("{g}:{i}"),
                        scale: 1,
                    },
                );
                b.action = "go".into();
                b.width = SizeSpec::Fixed(80.0);
                b.height = SizeSpec::Fixed(24.0);
                ui.add_node(Some(gid), b).unwrap();
            }
        }
        // Add a 2-button identically centered Stack so `reached_count < focus_nodes.len()` never
        // exits early and the work/state cap is genuinely exercised.
        let mut unreach_stack = UiNode::new(NodeId(0), Some(cont_id), WidgetKind::Box);
        unreach_stack.layout = Layout::Stack;
        unreach_stack.width = SizeSpec::Fixed(80.0);
        unreach_stack.height = SizeSpec::Fixed(24.0);
        let us_id = ui.add_node(Some(cont_id), unreach_stack).unwrap();
        for tag in ["S0", "S1"] {
            let mut b = UiNode::new(
                NodeId(0),
                Some(us_id),
                WidgetKind::Button {
                    label: tag.into(),
                    scale: 1,
                },
            );
            b.action = "s".into();
            b.width = SizeSpec::Fixed(80.0);
            b.height = SizeSpec::Fixed(24.0);
            ui.add_node(Some(us_id), b).unwrap();
        }
        ui.update().unwrap();
        assert_eq!(ui.focus_order().len(), 4_002);
        let rep_a = evaluate_qa(&ui, UiQaBudgets::default());
        let rep_b = evaluate_qa(&ui, UiQaBudgets::default());
        assert_eq!(rep_a, rep_b, "bounded stress QA must be 100% deterministic");
        assert!(
            rep_a.unreachable_focus_count >= 1 && rep_a.warnings_truncated,
            "work-capped 4,002-focus-node stress tree must terminate conservatively and deterministically"
        );
    }
}

#[test]
fn issue_378_scrollbar_thumb_renders_over_opaque_rows_and_clips_cleanly() {
    let diff_bounds =
        |w: usize, h: usize, a: &[u8], b: &[u8]| -> (usize, Option<(usize, usize, usize, usize)>) {
            let mut count = 0usize;
            let mut min_x = usize::MAX;
            let mut max_x = 0usize;
            let mut min_y = usize::MAX;
            let mut max_y = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 4;
                    if a[off..off + 4] != b[off..off + 4] {
                        count += 1;
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            (count, (count > 0).then_some((min_x, max_x, min_y, max_y)))
        };

    // 1. Exact Issue #378 reproduction: 160x80 Scroll with 4 alternating opaque 40px rows.
    //    Both `right_pad = 10.0` and `right_pad = 0.0` (default) across top/mid/bottom scroll
    //    offsets must paint the visible scrollbar thumb AFTER the opaque rows at x=151..=158,
    //    moving cleanly from top to bottom, while preserving layout rects, paint_order, and hit_test.
    {
        let draw = |show_bar: bool, right_pad: f32, offset: f32| -> (UiEngine, NodeId, Vec<u8>) {
            let mut ui = UiEngine::new(160.0, 80.0, UiTheme::default()).unwrap();
            let mut pane = UiNode::new(
                NodeId(0),
                None,
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar,
                },
            );
            pane.width = SizeSpec::Grow(1.0);
            pane.height = SizeSpec::Grow(1.0);
            pane.padding[1] = right_pad;
            let list = ui.add_node(None, pane).unwrap();
            for i in 0..4u8 {
                let mut row = UiNode::new(NodeId(0), Some(list), WidgetKind::Box);
                row.width = SizeSpec::Grow(1.0);
                row.height = SizeSpec::Fixed(40.0);
                row.bg = Some([24, 64 + 25 * i, 112, 255]);
                ui.add_node(Some(list), row).unwrap();
            }
            ui.update().unwrap();
            assert_eq!(ui.set_scroll_offset(list, 0.0, offset).unwrap().1, offset);
            ui.update().unwrap();
            let mut pixels = vec![0u8; 160 * 80 * 4];
            ui.rasterize_rgba8(160, 80, [0, 0, 0, 255], &mut pixels)
                .unwrap();
            (ui, list, pixels)
        };

        for pad in [10.0_f32, 0.0_f32] {
            let mut prev_min_y: Option<usize> = None;
            let mut prev_max_y: Option<usize> = None;
            for offset in [0.0_f32, 40.0_f32, 80.0_f32] {
                let (ui_off, list_off, px_off) = draw(false, pad, offset);
                let (ui_on, list_on, px_on) = draw(true, pad, offset);
                assert_eq!(
                    ui_on.display_list().quads.len(),
                    ui_off.display_list().quads.len() + 1,
                    "pad={pad} offset={offset}: show_bar must emit exactly 1 extra thumb quad"
                );
                // The scrollbar thumb must be emitted AFTER all descendant row quads.
                assert_eq!(
                    ui_on.display_list().quads.last().unwrap().node,
                    list_on,
                    "pad={pad} offset={offset}: thumb quad must be painted after descendants"
                );
                // Layout rects, paint_order, and hit testing must be identical with or without show_bar.
                assert_eq!(ui_on.rects(), ui_off.rects());
                assert_eq!(ui_on.paint_order(), ui_off.paint_order());
                assert_eq!(
                    hit_test(&ui_on, 155.0, 20.0, false),
                    hit_test(&ui_off, 155.0, 20.0, false)
                );
                assert_eq!(list_on, list_off);

                let (changed, bounds) = diff_bounds(160, 80, &px_off, &px_on);
                assert!(
                    changed > 200,
                    "pad={pad} offset={offset}: scrollbar thumb must be visible (got {changed} px)"
                );
                let (min_x, max_x, min_y, max_y) = bounds.unwrap();
                assert_eq!(
                    (min_x, max_x),
                    (151, 158),
                    "pad={pad} offset={offset}: thumb must occupy x=151..=158"
                );
                if let (Some(pmn), Some(pmx)) = (prev_min_y, prev_max_y) {
                    assert!(
                        min_y > pmn && max_y > pmx,
                        "pad={pad} offset={offset}: thumb must move strictly down ({pmn}..={pmx} -> {min_y}..={max_y})"
                    );
                }
                if offset == 0.0 {
                    assert_eq!(min_y, 0);
                    assert!(max_y <= 40);
                } else if offset == 80.0 {
                    assert!(min_y >= 40);
                    assert_eq!(max_y, 79);
                }
                prev_min_y = Some(min_y);
                prev_max_y = Some(max_y);
            }
        }
    }

    // 2. Non-overflowing content (`eff_content_h <= inner_h + 0.5`, including exact boundary
    //    `80.5` inside `80.0`) must NOT draw a thumb even when `show_bar: true`.
    {
        let build = |show_bar: bool, content_h: f32| -> (usize, Vec<u8>) {
            let mut ui = UiEngine::new(160.0, 80.0, UiTheme::default()).unwrap();
            let mut pane = UiNode::new(
                NodeId(0),
                None,
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar,
                },
            );
            pane.width = SizeSpec::Grow(1.0);
            pane.height = SizeSpec::Grow(1.0);
            let list = ui.add_node(None, pane).unwrap();
            let mut row0 = UiNode::new(NodeId(0), Some(list), WidgetKind::Box);
            row0.width = SizeSpec::Grow(1.0);
            row0.height = SizeSpec::Fixed(40.0);
            row0.bg = Some([24, 64, 112, 255]);
            ui.add_node(Some(list), row0).unwrap();
            let mut row1 = UiNode::new(NodeId(0), Some(list), WidgetKind::Box);
            row1.width = SizeSpec::Grow(1.0);
            row1.height = SizeSpec::Fixed(content_h - 40.0);
            row1.bg = Some([24, 89, 112, 255]);
            ui.add_node(Some(list), row1).unwrap();
            ui.update().unwrap();
            let mut px = vec![0u8; 160 * 80 * 4];
            ui.rasterize_rgba8(160, 80, [0, 0, 0, 255], &mut px)
                .unwrap();
            (ui.display_list().quads.len(), px)
        };
        for content_h in [80.0_f32, 80.5_f32] {
            let (n_off, px_off) = build(false, content_h);
            let (n_on, px_on) = build(true, content_h);
            assert_eq!(n_on, n_off, "content_h={content_h}");
            assert_eq!(px_on, px_off, "content_h={content_h}");
        }
    }

    // 3. Ancestor clip, nested Scroll clipping, horizontal non-Scroll `clip_children: true`
    //    clipping, and padded right-gutter (`[8, 10, 8, 4]`) bounds (`thumb_clip = clip.intersect(rect)`).
    {
        let build_nested =
            |inner_show_bar: bool, outer_oy: f32, inner_oy: f32| -> (usize, Vec<u8>) {
                let mut ui = UiEngine::new(160.0, 120.0, UiTheme::default()).unwrap();
                let mut outer = UiNode::new(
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
                outer.width = SizeSpec::Fixed(160.0);
                outer.height = SizeSpec::Fixed(80.0);
                let outer_id = ui.add_node(None, outer).unwrap();

                let mut spacer = UiNode::new(NodeId(0), Some(outer_id), WidgetKind::Box);
                spacer.width = SizeSpec::Grow(1.0);
                spacer.height = SizeSpec::Fixed(60.0);
                spacer.bg = Some([16, 20, 28, 255]);
                ui.add_node(Some(outer_id), spacer).unwrap();

                let mut inner = UiNode::new(
                    NodeId(0),
                    Some(outer_id),
                    WidgetKind::Scroll {
                        content_w: 0.0,
                        content_h: 0.0,
                        offset_x: 0.0,
                        offset_y: 0.0,
                        show_bar: inner_show_bar,
                    },
                );
                inner.width = SizeSpec::Grow(1.0);
                inner.height = SizeSpec::Fixed(60.0);
                let inner_id = ui.add_node(Some(outer_id), inner).unwrap();
                for i in 0..4u8 {
                    let mut row = UiNode::new(NodeId(0), Some(inner_id), WidgetKind::Box);
                    row.width = SizeSpec::Grow(1.0);
                    row.height = SizeSpec::Fixed(40.0);
                    row.bg = Some([30, 50 + 20 * i, 90, 255]);
                    ui.add_node(Some(inner_id), row).unwrap();
                }
                ui.update().unwrap();
                assert_eq!(
                    ui.set_scroll_offset(outer_id, 0.0, outer_oy).unwrap().1,
                    outer_oy
                );
                assert_eq!(
                    ui.set_scroll_offset(inner_id, 0.0, inner_oy).unwrap().1,
                    inner_oy
                );
                ui.update().unwrap();
                let mut px = vec![0u8; 160 * 120 * 4];
                ui.rasterize_rgba8(160, 120, [0, 0, 0, 255], &mut px)
                    .unwrap();
                let inner_quads = ui
                    .display_list()
                    .quads
                    .iter()
                    .filter(|q| q.node == inner_id)
                    .count();
                (inner_quads, px)
            };

        // At outer=0, inner=0: inner thumb spans y=60..82.5, clipped strictly to y=60..=79.
        let (q_off0, px_off0) = build_nested(false, 0.0, 0.0);
        let (q_on0, px_on0) = build_nested(true, 0.0, 0.0);
        assert_eq!(q_off0, 0);
        assert_eq!(q_on0, 1);
        let (chg0, b0) = diff_bounds(160, 120, &px_off0, &px_on0);
        assert!(chg0 > 0);
        let (x0, x1, y0, y1) = b0.unwrap();
        assert_eq!((x0, x1), (151, 158));
        assert_eq!(y0, 60);
        assert_eq!(
            y1, 79,
            "inner thumb must clip strictly at outer Scroll bottom (y=80)"
        );

        // At outer=0, inner=100: inner thumb sits at y=97.5..120 (completely below outer y=80),
        // so scissor culling must emit 0 inner thumb quads and 0 changed pixels.
        let (_, px_off_bot) = build_nested(false, 0.0, 100.0);
        let (q_on_bot, px_on_bot) = build_nested(true, 0.0, 100.0);
        assert_eq!(q_on_bot, 0);
        assert_eq!(px_off_bot, px_on_bot);

        // Scrolling outer down to 40 brings inner to y=20..80, revealing inner's bottom thumb!
        let (_, px_off_rev) = build_nested(false, 40.0, 100.0);
        let (q_on_rev, px_on_rev) = build_nested(true, 40.0, 100.0);
        assert_eq!(q_on_rev, 1);
        let (chg_rev, b_rev) = diff_bounds(160, 120, &px_off_rev, &px_on_rev);
        assert!(chg_rev > 0);
        let (rx0, rx1, ry0, ry1) = b_rev.unwrap();
        assert_eq!((rx0, rx1), (151, 158));
        assert!(ry0 >= 55 && ry1 == 79);

        // Rigid non-Scroll `clip_children: true` ancestor clipping the Scroll's right edge:
        // Scroll (w=160) has thumb at x=151..159; clipping parent to w=155 clips thumb to x=151..=154,
        // and clipping parent to w=150 culls the thumb completely (0 quads, 0 changed pixels).
        let build_hclip = |clip_w: f32, show_bar: bool| -> (usize, Vec<u8>) {
            let mut ui = UiEngine::new(160.0, 80.0, UiTheme::default()).unwrap();
            let mut clipper = UiNode::new(NodeId(0), None, WidgetKind::Box);
            clipper.clip_children = true;
            clipper.width = SizeSpec::Fixed(clip_w);
            clipper.height = SizeSpec::Fixed(80.0);
            let clip_id = ui.add_node(None, clipper).unwrap();
            let mut sc = UiNode::new(
                NodeId(0),
                Some(clip_id),
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar,
                },
            );
            sc.width = SizeSpec::Fixed(160.0);
            sc.height = SizeSpec::Fixed(80.0);
            let sc_id = ui.add_node(Some(clip_id), sc).unwrap();
            for i in 0..4u8 {
                let mut row = UiNode::new(NodeId(0), Some(sc_id), WidgetKind::Box);
                row.width = SizeSpec::Grow(1.0);
                row.height = SizeSpec::Fixed(40.0);
                row.bg = Some([24, 64 + 25 * i, 112, 255]);
                ui.add_node(Some(sc_id), row).unwrap();
            }
            ui.update().unwrap();
            let mut px = vec![0u8; 160 * 80 * 4];
            ui.rasterize_rgba8(160, 80, [0, 0, 0, 255], &mut px)
                .unwrap();
            let sc_quads = ui
                .display_list()
                .quads
                .iter()
                .filter(|q| q.node == sc_id)
                .count();
            (sc_quads, px)
        };
        let (_, px_hc_off) = build_hclip(155.0, false);
        let (q_hc_on, px_hc_on) = build_hclip(155.0, true);
        assert_eq!(q_hc_on, 1);
        let (chg_hc, b_hc) = diff_bounds(160, 80, &px_hc_off, &px_hc_on);
        assert!(chg_hc > 0);
        let (hx0, hx1, hy0, hy1) = b_hc.unwrap();
        assert_eq!((hx0, hx1), (151, 154));
        assert_eq!(hy0, 0);
        assert!(hy1 <= 40);

        let (_, px_hc_cull_off) = build_hclip(150.0, false);
        let (q_hc_cull_on, px_hc_cull_on) = build_hclip(150.0, true);
        assert_eq!(q_hc_cull_on, 0);
        assert_eq!(px_hc_cull_off, px_hc_cull_on);

        // Top/bottom/right padding gutter `[8, 10, 8, 4]`: thumb stays inside vertical padding
        // `[8..=71]` while rendering cleanly in the right padding gutter `x = 151..=158`!
        let draw_padded = |show_bar: bool, offset_y: f32| -> Vec<u8> {
            let mut ui = UiEngine::new(160.0, 80.0, UiTheme::default()).unwrap();
            let mut sc = UiNode::new(
                NodeId(0),
                None,
                WidgetKind::Scroll {
                    content_w: 0.0,
                    content_h: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    show_bar,
                },
            );
            sc.width = SizeSpec::Grow(1.0);
            sc.height = SizeSpec::Grow(1.0);
            sc.padding = [8.0, 10.0, 8.0, 4.0];
            let sc_id = ui.add_node(None, sc).unwrap();
            for i in 0..4u8 {
                let mut row = UiNode::new(NodeId(0), Some(sc_id), WidgetKind::Box);
                row.width = SizeSpec::Grow(1.0);
                row.height = SizeSpec::Fixed(40.0);
                row.bg = Some([24, 64 + 25 * i, 112, 255]);
                ui.add_node(Some(sc_id), row).unwrap();
            }
            ui.update().unwrap();
            ui.set_scroll_offset(sc_id, 0.0, offset_y).unwrap();
            ui.update().unwrap();
            let mut px = vec![0u8; 160 * 80 * 4];
            ui.rasterize_rgba8(160, 80, [0, 0, 0, 255], &mut px)
                .unwrap();
            px
        };
        let (chg_top, b_top) =
            diff_bounds(160, 80, &draw_padded(false, 0.0), &draw_padded(true, 0.0));
        let (chg_bot, b_bot) =
            diff_bounds(160, 80, &draw_padded(false, 96.0), &draw_padded(true, 96.0));
        assert!(chg_top > 150 && chg_bot > 150);
        let (tx0, tx1, ty0, ty1) = b_top.unwrap();
        let (bx0, bx1, by0, by1) = b_bot.unwrap();
        assert_eq!((tx0, tx1), (151, 158));
        assert_eq!((bx0, bx1), (151, 158));
        assert!(ty0 == 8 && ty1 <= 71);
        assert!(by0 >= 8 && by1 == 71);
    }

    // 4. Narrow fractional-`x` Scroll guard (`bar_x >= rect.x`), short-track clamping
    //    (`4.0 < inner_h < 12.0`, both unpadded and fractionally padded), and tiny overflow
    //    (`0.5 < eff_content_h - inner_h < 1.0`) top/bottom track parity.
    {
        // Narrow fractional-x Scrolls: `rect.w = 1.0` at `x = 10.5` and `rect.w = 0.9` at `x = 10.9`
        // have `bar_x < rect.x` and must emit 0 thumb quads and 0 changed pixels; `rect.w = 2.0`
        // at `x = 10.5` (`bar_w = 0.5`, `bar_x = 11.0 >= 10.5`) emits a thumb strictly inside `rect`.
        let draw_narrow =
            |spacer_w: f32, scroll_w: f32, show_bar: bool| -> (UiEngine, NodeId, Vec<u8>) {
                let mut ui = UiEngine::new(64.0, 40.0, UiTheme::default()).unwrap();
                let mut row = UiNode::new(NodeId(0), None, WidgetKind::Box);
                row.layout = Layout::Row;
                row.width = SizeSpec::Grow(1.0);
                row.height = SizeSpec::Grow(1.0);
                let r_id = ui.add_node(None, row).unwrap();
                let mut sp = UiNode::new(NodeId(0), Some(r_id), WidgetKind::Box);
                sp.width = SizeSpec::Fixed(spacer_w);
                sp.height = SizeSpec::Grow(1.0);
                ui.add_node(Some(r_id), sp).unwrap();
                let mut sc = UiNode::new(
                    NodeId(0),
                    Some(r_id),
                    WidgetKind::Scroll {
                        content_w: 0.0,
                        content_h: 80.0,
                        offset_x: 0.0,
                        offset_y: 0.0,
                        show_bar,
                    },
                );
                sc.width = SizeSpec::Fixed(scroll_w);
                sc.height = SizeSpec::Fixed(40.0);
                let sc_id = ui.add_node(Some(r_id), sc).unwrap();
                ui.update().unwrap();
                let mut px = vec![0u8; 64 * 40 * 4];
                ui.rasterize_rgba8(64, 40, [0, 0, 0, 255], &mut px).unwrap();
                (ui, sc_id, px)
            };
        for (sx, sw) in [(10.5_f32, 1.0_f32), (10.9_f32, 0.9_f32)] {
            let (_, _, px_off) = draw_narrow(sx, sw, false);
            let (ui_on, sc_id, px_on) = draw_narrow(sx, sw, true);
            assert_eq!(ui_on.rect_of(sc_id).unwrap().x, sx);
            assert_eq!(
                ui_on
                    .display_list()
                    .quads
                    .iter()
                    .filter(|q| q.node == sc_id)
                    .count(),
                0,
                "narrow Scroll x={sx} w={sw} must not emit an off-rect thumb quad"
            );
            assert_eq!(
                px_on, px_off,
                "narrow Scroll x={sx} w={sw} must shade 0 thumb pixels"
            );
        }
        let (ui_ok, sc_ok, _) = draw_narrow(10.5, 2.0, true);
        let sc_rect = ui_ok.rect_of(sc_ok).unwrap();
        let thumb_ok = ui_ok
            .display_list()
            .quads
            .iter()
            .find(|q| q.node == sc_ok)
            .expect("2.0px-wide Scroll must emit a valid in-rect thumb");
        assert!(thumb_ok.rect.x >= sc_rect.x && thumb_ok.rect.right() <= sc_rect.right());

        // Short 8px Scroll at y=10..18 inside 160x40 viewport:
        let draw_short =
            |show_bar: bool, offset_y: f32, h: f32, pad: [f32; 4]| -> (UiEngine, NodeId, Vec<u8>) {
                let mut ui = UiEngine::new(160.0, 40.0, UiTheme::default()).unwrap();
                let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
                root.width = SizeSpec::Grow(1.0);
                root.height = SizeSpec::Grow(1.0);
                let r_id = ui.add_node(None, root).unwrap();
                let mut sp = UiNode::new(NodeId(0), Some(r_id), WidgetKind::Box);
                sp.width = SizeSpec::Grow(1.0);
                sp.height = SizeSpec::Fixed(10.0);
                ui.add_node(Some(r_id), sp).unwrap();
                let mut sc = UiNode::new(
                    NodeId(0),
                    Some(r_id),
                    WidgetKind::Scroll {
                        content_w: 0.0,
                        content_h: 40.0,
                        offset_x: 0.0,
                        offset_y: 0.0,
                        show_bar,
                    },
                );
                sc.width = SizeSpec::Grow(1.0);
                sc.height = SizeSpec::Fixed(h);
                sc.padding = pad;
                let sc_id = ui.add_node(Some(r_id), sc).unwrap();
                let mut row = UiNode::new(NodeId(0), Some(sc_id), WidgetKind::Box);
                row.width = SizeSpec::Grow(1.0);
                row.height = SizeSpec::Fixed(40.0);
                row.bg = Some([20, 60, 100, 255]);
                ui.add_node(Some(sc_id), row).unwrap();
                ui.update().unwrap();
                assert_eq!(
                    ui.set_scroll_offset(sc_id, 0.0, offset_y).unwrap().1,
                    offset_y
                );
                ui.update().unwrap();
                let mut px = vec![0u8; 160 * 40 * 4];
                ui.rasterize_rgba8(160, 40, [0, 0, 0, 255], &mut px)
                    .unwrap();
                (ui, sc_id, px)
            };
        for oy in [0.0_f32, 32.0_f32] {
            let (_, _, px_off) = draw_short(false, oy, 8.0, [0.0; 4]);
            let (ui_on, sc_id, px_on) = draw_short(true, oy, 8.0, [0.0; 4]);
            let thumb = ui_on
                .display_list()
                .quads
                .iter()
                .find(|q| q.node == sc_id)
                .expect("short scroll thumb must exist");
            assert_eq!(thumb.rect.y, 10.0);
            assert_eq!(thumb.rect.h, 8.0);
            let (chg, bounds) = diff_bounds(160, 40, &px_off, &px_on);
            assert!(chg > 0);
            let (sx0, sx1, sy0, sy1) = bounds.unwrap();
            assert_eq!((sx0, sx1), (151, 158));
            assert_eq!((sy0, sy1), (10, 17));
        }
        // Fractional-padding short track: `h = 12.0`, `padding = [1.5, 0.0, 2.5, 0.0]` -> `inner_h = 8.0`.
        for oy in [0.0_f32, 32.0_f32] {
            let (ui_fp, sc_fp, _) = draw_short(true, oy, 12.0, [1.5, 0.0, 2.5, 0.0]);
            let thumb = ui_fp
                .display_list()
                .quads
                .iter()
                .find(|q| q.node == sc_fp)
                .expect("fractionally padded short scroll thumb must exist");
            assert_eq!(thumb.rect.y, 11.5);
            assert_eq!(thumb.rect.h, 8.0);
        }

        // Tiny overflow (`eff_content_h - inner_h = 0.75 < 1.0`): offset 0 starts at y=0.0,
        // and max scroll reaches exact track bottom 80.0 (`t == 1.0`).
        let mut ui_tiny = UiEngine::new(160.0, 80.0, UiTheme::default()).unwrap();
        let mut sc_tiny = UiNode::new(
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
        sc_tiny.width = SizeSpec::Grow(1.0);
        sc_tiny.height = SizeSpec::Grow(1.0);
        let sc_tiny_id = ui_tiny.add_node(None, sc_tiny).unwrap();
        let mut child = UiNode::new(NodeId(0), Some(sc_tiny_id), WidgetKind::Box);
        child.width = SizeSpec::Grow(1.0);
        child.height = SizeSpec::Fixed(80.75);
        child.bg = Some([20, 60, 100, 255]);
        ui_tiny.add_node(Some(sc_tiny_id), child).unwrap();
        ui_tiny.update().unwrap();
        let thumb_top = ui_tiny
            .display_list()
            .quads
            .iter()
            .find(|q| q.node == sc_tiny_id)
            .expect("tiny-overflow top thumb must exist");
        assert_eq!(thumb_top.rect.y, 0.0);

        assert_eq!(
            ui_tiny.set_scroll_offset(sc_tiny_id, 0.0, 0.75).unwrap().1,
            0.75
        );
        ui_tiny.update().unwrap();
        let thumb_bot = ui_tiny
            .display_list()
            .quads
            .iter()
            .find(|q| q.node == sc_tiny_id)
            .expect("tiny-overflow bottom thumb must exist");
        assert!(
            (thumb_bot.rect.bottom() - 80.0).abs() < 1e-4,
            "max scroll on 0.75px overflow must reach track bottom 80.0, got {}",
            thumb_bot.rect.bottom()
        );
    }

    // 5. Z-order contract: Scroll background/border paints BEFORE children, scrollbar thumb paints
    //    AFTER children, and Scroll's own focus ring (when focusable & focused) paints AFTER thumb.
    {
        let mut ui = UiEngine::new(160.0, 80.0, UiTheme::default()).unwrap();
        let mut sc = UiNode::new(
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
        sc.width = SizeSpec::Fixed(140.0);
        sc.height = SizeSpec::Fixed(64.0);
        sc.bg = Some([12, 16, 24, 255]);
        sc.border = Some([80, 90, 100, 255]);
        sc.border_width = 1.0;
        sc.focusable = true;
        let sc_id = ui.add_node(None, sc).unwrap();
        let mut row_ids = Vec::new();
        for i in 0..3u8 {
            let mut row = UiNode::new(NodeId(0), Some(sc_id), WidgetKind::Box);
            row.width = SizeSpec::Grow(1.0);
            row.height = SizeSpec::Fixed(40.0);
            row.bg = Some([24, 64 + 25 * i, 112, 255]);
            row_ids.push(ui.add_node(Some(sc_id), row).unwrap());
        }
        ui.update().unwrap();
        ui.set_focus(Some(sc_id)).unwrap();
        ui.update().unwrap();

        let quads = &ui.display_list().quads;
        // Expected order: [sc bg+border, row0, row1, sc thumb, sc focus ring] (row2 is off-clip and culled).
        assert_eq!(quads.len(), 5, "quads={quads:?}");
        assert_eq!(quads[0].node, sc_id);
        assert_eq!(quads[0].fill, [12, 16, 24, 255]);
        assert_eq!(quads[0].border, [80, 90, 100, 255]);
        assert_eq!(quads[0].border_width, 1.0);
        assert_eq!(quads[1].node, row_ids[0]);
        assert_eq!(quads[2].node, row_ids[1]);
        assert_eq!(quads[3].node, sc_id);
        assert_eq!(quads[3].fill, ui.theme.palette.border);
        assert_eq!(quads[4].node, sc_id);
        assert_eq!(quads[4].border, ui.theme.focus.ring_color);
    }
}
