//! Dedicated zero-allocation steady-state proof for `scrim-ui`.
//!
//! Kept in its own integration test binary so `#[global_allocator]` observes
//! only deterministic UI update/paint/rasterize work without interference from
//! concurrent tests.

use scrim_ui::{
    Align, Layout, NodeId, SizeSpec, UiCanvasBuf, UiEngine, UiNode, UiTheme, WidgetKind,
    rasterize_rgba8,
};
use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc_if_counting() {
    let _ = COUNTING.try_with(|counting| {
        if counting.get() {
            let _ = ALLOC_COUNT.try_with(|n| n.set(n.get().saturating_add(1)));
        }
    });
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        record_alloc_if_counting();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        record_alloc_if_counting();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct CountGuard;

impl Drop for CountGuard {
    fn drop(&mut self) {
        COUNTING.with(|c| c.set(false));
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let guard = CountGuard;
    let res = f();
    drop(guard);
    (res, ALLOC_COUNT.with(Cell::get))
}

#[test]
fn steady_state_clean_paint_only_and_wrap_cache_hit_perform_zero_heap_allocations() {
    let mut eng = UiEngine::new(320.0, 200.0, UiTheme::default()).unwrap();

    let mut canvas_buf = UiCanvasBuf::new(24, 24).unwrap();
    canvas_buf.fill([40, 80, 140, 255]);
    eng.register_canvas(1, canvas_buf).unwrap();

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.key = "root".into();
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(320.0);
    root.height = SizeSpec::Fixed(200.0);
    root.padding = [8.0, 8.0, 8.0, 8.0];
    root.gap = 6.0;
    root.align = Align::Start;
    root.bg = Some(eng.theme.palette.surface);
    let root_id = eng.add_node(None, root).unwrap();

    let mut lbl = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Label {
            text: "Deterministic wrapped status banner for steady state check".into(),
            scale: 1,
            wrap: true,
        },
    );
    lbl.key = "lbl".into();
    lbl.width = SizeSpec::Fixed(180.0);
    let _lbl_id = eng.add_node(Some(root_id), lbl).unwrap();

    let mut btn = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Button {
            label: "Launch".into(),
            scale: 1,
        },
    );
    btn.key = "btn".into();
    btn.action = "ui.launch".into();
    let btn_id = eng.add_node(Some(root_id), btn).unwrap();

    let mut slider = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Slider {
            value: 0.25,
            min: 0.0,
            max: 1.0,
            step: 0.05,
        },
    );
    slider.key = "slider".into();
    slider.action = "ui.gain".into();
    let slider_id = eng.add_node(Some(root_id), slider).unwrap();

    let mut canvas_node = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Canvas {
            id: 1,
            width: 24,
            height: 24,
        },
    );
    canvas_node.key = "canvas".into();
    let _canvas_id = eng.add_node(Some(root_id), canvas_node).unwrap();

    let mut scroll = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Scroll {
            content_w: 120.0,
            content_h: 120.0,
            offset_x: 0.0,
            offset_y: 0.0,
            show_bar: true,
        },
    );
    scroll.key = "scroll".into();
    scroll.width = SizeSpec::Fixed(140.0);
    scroll.height = SizeSpec::Fixed(40.0);
    let scroll_id = eng.add_node(Some(root_id), scroll).unwrap();
    for i in 0..4 {
        let mut item = UiNode::new(
            NodeId(0),
            Some(scroll_id),
            WidgetKind::Label {
                text: format!("Row {i}"),
                scale: 1,
                wrap: false,
            },
        );
        item.height = SizeSpec::Fixed(24.0);
        eng.add_node(Some(scroll_id), item).unwrap();
    }

    // Warmup initial build + paint + rasterization into a reusable framebuffer.
    assert!(eng.update().unwrap());
    let mut fb = vec![0u8; 320 * 200 * 4];
    rasterize_rgba8(
        eng.display_list(),
        320,
        200,
        eng.theme.palette.canvas_bg,
        &eng.assets,
        &mut fb,
    )
    .unwrap();
    // Warmup focus/slider paint path once so display list capacity covers focus ring quads.
    eng.set_focus(Some(btn_id)).unwrap();
    assert!(eng.update().unwrap());

    // 1. Clean unchanged frame -> Ok(false), 0 layout, 0 paint, 0 heap allocations.
    let before = eng.stats();
    let (ran_clean, allocs_clean) = measure_allocs(|| eng.update().unwrap());
    assert!(!ran_clean);
    assert_eq!(allocs_clean, 0, "clean frame must allocate 0 bytes");
    assert_eq!(eng.stats(), before);

    // 2. Paint-only frame (focus + slider + scroll offset + in-place canvas pixel) + rasterize:
    //    0 layout passes, +1 paint pass, 0 heap allocations.
    let layout_before = eng.stats().layout_passes;
    let paint_before = eng.stats().paint_passes;
    let (_, allocs_paint) = measure_allocs(|| {
        eng.set_focus(Some(slider_id)).unwrap();
        eng.set_slider_value(slider_id, 0.75).unwrap();
        eng.set_scroll_offset(scroll_id, 0.0, 20.0).unwrap();
        eng.mutate_canvas_in_place(1, |c| {
            c.set_pixel(3, 4, [255, 220, 40, 255]);
        })
        .unwrap();
        let updated = eng.update().unwrap();
        assert!(updated);
        rasterize_rgba8(
            eng.display_list(),
            320,
            200,
            eng.theme.palette.canvas_bg,
            &eng.assets,
            &mut fb,
        )
        .unwrap();
    });
    assert_eq!(
        allocs_paint, 0,
        "paint-only update + rasterize_rgba8 must allocate 0 bytes"
    );
    assert_eq!(eng.stats().layout_passes, layout_before);
    assert_eq!(eng.stats().paint_passes, paint_before + 1);
    assert_eq!(eng.display_list().canvas_dirty, vec![1]);

    // 3. Layout-dirty frame with TextWrapCache hit (tweak vertical padding on root keeping
    //    label's wrapped width/scale identical): wrap_cache_hits increases, misses unchanged, 0 allocs.
    let hits_before = eng.wrap_cache_hits();
    let misses_before = eng.wrap_cache_misses();
    let layout_before_2 = eng.stats().layout_passes;
    let (_, allocs_layout_hit) = measure_allocs(|| {
        eng.set_padding(root_id, [10.0, 8.0, 8.0, 8.0]).unwrap();
        let updated = eng.update().unwrap();
        assert!(updated);
    });
    assert_eq!(
        allocs_layout_hit, 0,
        "layout-dirty wrap-cache-hit update must allocate 0 bytes"
    );
    assert_eq!(eng.stats().layout_passes, layout_before_2 + 1);
    assert!(eng.wrap_cache_hits() > hits_before);
    assert_eq!(eng.wrap_cache_misses(), misses_before);
}
