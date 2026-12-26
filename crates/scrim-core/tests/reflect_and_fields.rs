//! Exhaustive integration tests for `scrim-core` M2.1:
//! - Prescriptive `Error` codes (`E-PATH`, `E-RANGE`, `E-SNAPSHOT`, etc.)
//! - `reflect!` and `reflect_enum!` metadata, units, ranges, docs, and schemas
//! - All primitive, `glam`, `scrim-math`, array, `Vec<T>`, `Option<T>`, and nested struct codecs
//! - `f32` boundary rounding (`[0.7..=1.0]`, `[0.0..=0.3]`), `u32::MAX`/`u64::MAX`/`i64::MIN` ranges
//! - Zero-global self-referential cycle detection across concurrent threads
//! - Lossless binary snapshots (`put`/`take`/`to_bytes`/`from_bytes`), OOM/truncation/tag guards
//! - Zero-allocation canonical streaming FNV-1a hashes (`-0.0 == +0.0`, NaN collapse, length framing)

use scrim_core::glam::{IVec2, IVec3, Mat3, Mat4, Quat, UVec2, UVec3, Vec2, Vec3, Vec4};
use scrim_core::scrim_math::spatial::{SQuat, Xform};
use scrim_core::{
    DecodeCtx, DecodeLimits, Error, Field, MAX_SNAPSHOT_DEPTH, MAX_ZERO_BYTE_ITEMS, Reflect,
    parse_const_bound, parse_value, reflect, reflect_enum, set_object, snake_case,
};
use serde_json::{Value, json};

reflect_enum! {
    /// Actor lifecycle state.
    pub enum Phase {
        /// Waiting for orders.
        Idle,
        /// Executing an action.
        Active,
        /// Recovering.
        Cooldown,
    }
}

reflect_enum! {
    /// Single-variant enum edge case.
    pub enum Solo { Only }
}

reflect! {
    /// Marker component with zero fields.
    pub struct Tag {}
}

reflect! {
    /// Inner stats struct with explicit range and unit metadata.
    pub struct Stats {
        /// Current health points.
        pub hp: u32 ["hp"] [1..=100] = 50,
        /// Stamina ratio testing IEEE-754 f32 boundary rounding.
        pub ratio: f32 ["ratio"] [0.7..=1.0] = 0.7,
        /// Upper-edge f32 boundary rounding (`0.3_f32 > 0.3_f64`).
        pub cap: f32 [0.0..=0.3] = 0.3,
    }
}

reflect! {
    /// Struct whose default `hp` (0) intentionally lies outside its `[1..=100]` range.
    pub struct StrictInit {
        pub hp: u32 [1..=100],
        pub label: String,
    }
}

reflect! {
    /// Exercises every primitive, math, container, enum, and range form.
    pub struct KitchenSink {
        pub a_u8: u8 [0..=255] = 7,
        pub a_u16: u16 [0..=65535] = 1024,
        pub a_u32: u32 [0..=4_294_967_295] = 3_000_000_000,
        pub a_u64: u64 [0..=18_446_744_073_709_551_615] = 18_446_744_073_709_551_615,
        pub a_i8: i8 [-128..=127] = -128,
        pub a_i16: i16 [-32768..=32767] = -32768,
        pub a_i32: i32 [-2_147_483_648..=2_147_483_647] = -42,
        pub a_i64: i64 [-9_223_372_036_854_775_808..=9_223_372_036_854_775_807] = -9_223_372_036_854_775_808,
        pub a_f32: f32 ["m/s"] [-100.5..=100.5] = -0.25,
        pub a_f64: f64 ["s"] [-1e6..=1e6] = 123.456_789_012_3,
        pub a_bool: bool = true,
        pub a_str: String = String::from("scrim"),
        pub a_vec2: Vec2 ["m"] [-50.0..=50.0] = Vec2::new(1.0, -2.0),
        pub a_vec3: Vec3 ["m"] = Vec3::new(3.0, 4.0, 5.0),
        pub a_vec4: Vec4 = Vec4::new(1.0, 2.0, 3.0, 4.0),
        pub a_quat: Quat = Quat::IDENTITY,
        pub a_squat: SQuat = SQuat::IDENTITY,
        pub a_mat3: Mat3 = Mat3::IDENTITY,
        pub a_mat4: Mat4 = Mat4::IDENTITY,
        pub a_ivec2: IVec2 [-10..=10] = IVec2::new(-1, 2),
        pub a_ivec3: IVec3 = IVec3::new(1, -2, 3),
        pub a_uvec2: UVec2 [0..=100] = UVec2::new(4, 5),
        pub a_uvec3: UVec3 = UVec3::new(6, 7, 8),
        pub a_xform: Xform = Xform::IDENTITY,
        pub a_arr: [i32; 3] [-10..=10] = [-1, 0, 1],
        pub a_empty_arr: [u32; 0],
        pub a_vec: Vec<u16> [0..=1000] = vec![10, 20, 30],
        pub a_opt: Option<f32> [0.0..] = Some(1.5),
        pub a_phase: Phase = Phase::Active,
        pub a_solo: Solo = Solo::Only,
        pub a_stats: Stats,
        pub a_tag: Tag,
    }
}

reflect! {
    /// Exercises open-ended and all-negative ranges plus radix bounds.
    pub struct OpenAndNegativeRanges {
        pub from_neg: i32 [-5..] = -5,
        pub to_neg: i32 [..=-1] = -1,
        pub both_neg: f32 [-10.0..=-2.5] = -5.0,
        pub hex_bound: u16 [0x00..=0x00ff] = 0x7f,
        pub open_f32_lo: f32 [1.0..] = 1.0,
        pub open_f64_hi: f64 [..=0.0] = -0.5,
    }
}

reflect! {
    /// Container testing nested range error code propagation.
    pub struct Outer {
        pub inner: Stats,
        pub strict: StrictInit = StrictInit { hp: 10, label: String::new() },
        pub list: Vec<Stats>,
        pub pair: [Stats; 2],
        pub maybe: Option<Stats>,
    }
}

reflect! {
    /// Self-referential recursive node proving zero-global cycle termination.
    pub struct TreeNode {
        pub weight: f32 [0.0..=10.0] = 1.0,
        pub kids: Vec<TreeNode>,
        pub next: Option<BoxedSkip>,
    }
}

reflect! {
    /// Mutually recursive peer of `TreeNode` with no own range.
    pub struct BoxedSkip {
        pub back: Vec<TreeNode>,
        pub name: String,
    }
}

reflect! {
    /// Self-referential cycle with zero ranges anywhere.
    pub struct PureCycle {
        pub label: String,
        pub children: Vec<PureCycle>,
    }
}

reflect! {
    /// Pairs of strings and nested lists for hash length-framing checks.
    pub struct HashFraming {
        pub left: String,
        pub right: String,
        pub nested: Vec<Vec<u32>>,
        pub opt: Option<u32>,
    }
}

reflect! {
    /// Float container for canonical hash vs lossless binary snapshot checks.
    pub struct FloatBits {
        pub a: f32,
        pub b: f64,
        pub v: Vec3,
    }
}

#[test]
fn error_constructors_display_and_prefix() {
    let cases = [
        (Error::path("bad path"), "E-PATH"),
        (Error::range("oob"), "E-RANGE"),
        (Error::schedule("cycle"), "E-SCHEDULE"),
        (Error::access("undeclared"), "E-ACCESS"),
        (Error::snapshot("truncated"), "E-SNAPSHOT"),
        (Error::determinism("hash diff"), "E-DETERMINISM"),
        (Error::invariant("zero samples"), "E-INVARIANT"),
        (Error::system("rule failed"), "E-SYSTEM"),
    ];
    for (err, code) in cases {
        assert_eq!(err.code, code);
        assert!(err.to_string().starts_with(&format!("{code}: ")));
        let prefixed = err.clone().with_prefix("actor.hp");
        assert_eq!(prefixed.code, code);
        assert_eq!(prefixed.message, format!("actor.hp: {}", err.message));
    }
}

#[test]
fn helpers_snake_case_and_parse_value() {
    assert_eq!(snake_case("FormationSlot"), "formation_slot");
    assert_eq!(snake_case("Body"), "body");
    assert_eq!(snake_case("already_snake"), "already_snake");
    assert_eq!(snake_case(""), "");

    assert_eq!(parse_value("42"), json!(42));
    assert_eq!(parse_value("true"), json!(true));
    assert_eq!(parse_value("[1, 2, 3]"), json!([1, 2, 3]));
    assert_eq!(parse_value("{\"a\":1}"), json!({"a": 1}));
    assert_eq!(parse_value("Active"), json!("Active"));
    assert_eq!(parse_value("unquoted label"), json!("unquoted label"));
}

#[test]
fn metadata_units_ranges_variants_and_docs() {
    assert_eq!(Stats::type_name(), "Stats");
    assert_eq!(
        Stats::doc(),
        "Inner stats struct with explicit range and unit metadata."
    );
    let fields = Stats::fields();
    assert_eq!(fields.len(), 3);
    assert_eq!(fields[0].name, "hp");
    assert_eq!((fields[0].ty)(), "u32");
    assert_eq!(fields[0].unit, "hp");
    assert_eq!(fields[0].range, Some((1.0, 100.0)));
    assert_eq!(fields[0].doc, "Current health points.");
    assert!((fields[0].variants)().is_empty());

    assert_eq!(fields[1].name, "ratio");
    assert_eq!(fields[1].unit, "ratio");
    assert_eq!(fields[1].range, Some((0.7, 1.0)));

    assert_eq!(fields[2].name, "cap");
    assert_eq!(fields[2].unit, "");
    assert_eq!(fields[2].range, Some((0.0, 0.3)));

    // Open-ended ranges report ±INFINITY for open ends.
    let open = OpenAndNegativeRanges::fields();
    assert_eq!(open[0].range, Some((-5.0, f64::INFINITY)));
    assert_eq!(open[1].range, Some((f64::NEG_INFINITY, -1.0)));
    assert_eq!(open[2].range, Some((-10.0, -2.5)));
    assert_eq!(open[3].range, Some((0.0, 255.0)));

    // Enum metadata & schema.
    assert_eq!(Phase::ty(), "enum Phase");
    assert_eq!(Phase::variants(), &["Idle", "Active", "Cooldown"]);
    assert_eq!(Phase::schema(), "enum Phase(Idle|Active|Cooldown)");
    assert_eq!(Phase::Idle.discriminant(), 0);
    assert_eq!(Phase::Active.discriminant(), 1);
    assert_eq!(Phase::Cooldown.discriminant(), 2);
    assert_eq!(Phase::Cooldown.name(), "Cooldown");

    // Empty struct metadata & schema.
    assert_eq!(Tag::fields().len(), 0);
    assert_eq!(Tag::schema(), "Tag{}");
    assert!(!Tag::has_ranges());
    assert_eq!(Tag::MIN_BYTES, 0);
}

#[test]
fn kitchen_sink_json_and_binary_round_trip() {
    let orig = KitchenSink::default();
    assert_eq!(orig.non_finite(), None);
    assert_eq!(orig.out_of_range(), None);
    assert!(KitchenSink::has_ranges());

    // JSON round-trip.
    let j = Reflect::to_json(&orig);
    let decoded_json = KitchenSink::from_json(&j).expect("kitchen sink JSON decode");
    assert_eq!(decoded_json, orig);

    // Binary round-trip via `to_bytes` / `from_bytes`.
    let bytes = orig.to_bytes();
    let decoded_bin = KitchenSink::from_bytes(&bytes).expect("kitchen sink binary decode");
    assert_eq!(decoded_bin, orig);
    assert_eq!(decoded_bin.canonical_hash(), orig.canonical_hash());

    // Trailing byte must be rejected by `from_bytes`.
    let mut with_extra = bytes.clone();
    with_extra.push(0xaa);
    let err = KitchenSink::from_bytes(&with_extra).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(err.message.contains("trailing"));
}

#[test]
fn f32_boundary_rounding_and_64bit_integer_bounds_exact() {
    // IEEE-754 tricky endpoints: `f64::from(0.7_f32) < 0.7_f64` and `f64::from(0.3_f32) > 0.3_f64`.
    let mut s = Stats::default();
    assert_eq!(s.out_of_range(), None);
    s.set("ratio", &json!(0.7)).unwrap();
    s.set("ratio", &json!(1.0)).unwrap();
    s.set("cap", &json!(0.0)).unwrap();
    s.set("cap", &json!(0.3)).unwrap();

    // One ULP outside must still be rejected with E-RANGE.
    let below_ratio = f32::from_bits(0.7_f32.to_bits() - 1);
    let err = s.set("ratio", &json!(below_ratio)).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    let above_cap = f32::from_bits(0.3_f32.to_bits() + 1);
    let err = s.set("cap", &json!(above_cap)).unwrap_err();
    assert_eq!(err.code, "E-RANGE");

    // Exact u32::MAX, u64::MAX, i64::MIN, i64::MAX round-trip and boundary validation.
    let mut ks = KitchenSink::default();
    ks.set("a_u32", &json!(u32::MAX)).unwrap();
    ks.set("a_u64", &json!(u64::MAX)).unwrap();
    ks.set("a_i64", &json!(i64::MIN)).unwrap();
    assert_eq!(ks.a_i64, i64::MIN);
    ks.set("a_i64", &json!(i64::MAX)).unwrap();
    assert_eq!(ks.a_i64, i64::MAX);
    assert_eq!(ks.out_of_range(), None);

    // Integer overflow beyond Rust type domain produces E-PATH without mutating `ks`.
    let before = ks.clone();
    let err = ks.set("a_u8", &json!(256)).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert_eq!(ks, before);

    let err = ks.set("a_u32", &json!(-1)).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert_eq!(ks, before);

    // Float JSON token for integer field is rejected.
    let err = ks.set("a_i32", &json!(1.0)).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert_eq!(ks, before);
}

#[test]
fn open_and_negative_ranges_reject_non_finite_and_out_of_bounds() {
    let mut r = OpenAndNegativeRanges::default();
    assert_eq!(r.out_of_range(), None);

    r.set("from_neg", &json!(-5)).unwrap();
    assert_eq!(r.set("from_neg", &json!(-6)).unwrap_err().code, "E-RANGE");

    r.set("to_neg", &json!(-1)).unwrap();
    assert_eq!(r.set("to_neg", &json!(0)).unwrap_err().code, "E-RANGE");

    r.set("both_neg", &json!(-10.0)).unwrap();
    r.set("both_neg", &json!(-2.5)).unwrap();
    assert_eq!(r.set("both_neg", &json!(-2.4)).unwrap_err().code, "E-RANGE");
    assert_eq!(
        r.set("both_neg", &json!(-10.1)).unwrap_err().code,
        "E-RANGE"
    );

    r.set("hex_bound", &json!(255)).unwrap();
    assert_eq!(r.set("hex_bound", &json!(256)).unwrap_err().code, "E-RANGE");

    // Open-ended float ranges MUST reject ±Infinity and NaN even though `INF >= 1.0`.
    r.open_f32_lo = f32::INFINITY;
    assert_eq!(r.non_finite(), Some("open_f32_lo"));
    assert!(r.out_of_range().unwrap().contains("open_f32_lo"));

    r.open_f32_lo = f32::NAN;
    assert!(r.out_of_range().unwrap().contains("open_f32_lo"));

    r.open_f32_lo = 1.0;
    r.open_f64_hi = f64::NEG_INFINITY;
    assert_eq!(r.non_finite(), Some("open_f64_hi"));
    assert!(r.out_of_range().unwrap().contains("open_f64_hi"));
}

#[test]
fn json_f32_overflow_unknown_fields_and_set_object_atomicity() {
    let mut ks = KitchenSink::default();
    let orig = ks.clone();

    // f32 overflow from JSON double (`1e300`, `-1e300`, `3.4028236e38`) must fail cleanly.
    for huge in [json!(1e300), json!(-1e300), json!(3.4028236e38)] {
        let err = ks.set("a_f32", &huge).unwrap_err();
        assert_eq!(err.code, "E-PATH");
        assert!(err.message.contains("overflows f32"));
        assert_eq!(ks, orig);
    }

    // Unknown field names list valid fields.
    let err = ks.set("does_not_exist", &json!(1)).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("valid fields:"));
    assert!(err.message.contains("a_u8"));

    // Empty struct reports "has no fields".
    let mut tag = Tag::default();
    let err = tag.set("x", &json!(1)).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("has no fields"));

    // Xform rejects unknown keys and accepts partial `{origin}` / `{basis}` / `{}`.
    let xf_empty = Xform::from_json(&json!({})).unwrap();
    assert_eq!(xf_empty, Xform::IDENTITY);
    let xf_origin = Xform::from_json(&json!({"origin": [1.0, 2.0, 3.0]})).unwrap();
    assert_eq!(xf_origin.origin, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(xf_origin.basis, Mat3::IDENTITY);
    let err = Xform::from_json(&json!({"pos": [0, 0, 0]})).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("basis, origin"));

    // Enum invalid variant names valid variants.
    let err = Phase::from_json(&json!("Stopped")).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("Idle, Active, Cooldown"));

    // `set_object` is all-or-nothing: first field valid, second field invalid -> untouched.
    let mut stats = Stats::default();
    let before = stats.clone();
    let err = set_object(&mut stats, &json!({"hp": 99, "ratio": 0.1})).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(err.message.starts_with("ratio:"));
    assert_eq!(stats, before);

    // Valid multi-field `set_object` commits atomically.
    set_object(&mut stats, &json!({"hp": 99, "ratio": 0.9, "cap": 0.2})).unwrap();
    assert_eq!(stats.hp, 99);
    assert_eq!(stats.ratio, 0.9);
    assert_eq!(stats.cap, 0.2);

    // Non-object rejected with E-PATH.
    assert_eq!(
        set_object(&mut stats, &json!([1, 2])).unwrap_err().code,
        "E-PATH"
    );
}

#[test]
fn nested_range_errors_preserve_e_range_through_structs_and_containers() {
    let mut outer = Outer::default();
    let before = outer.clone();

    // Direct nested struct range error -> must stay E-RANGE (NOT downgraded to E-PATH!).
    let err = outer.set("inner", &json!({"hp": 0})).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(err.message.contains("hp"));
    assert_eq!(outer, before);

    // Nested struct type error -> E-PATH.
    let err = outer.set("inner", &json!({"hp": "bad"})).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert_eq!(outer, before);

    // Omitted field whose default violates its range (`StrictInit.hp` defaults to 0, range 1..=100).
    let err = outer
        .set("strict", &json!({"label": "missing hp"}))
        .unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(err.message.contains("hp"));
    assert_eq!(outer, before);

    // Providing a valid `hp` succeeds.
    outer
        .set("strict", &json!({"hp": 42, "label": "ok"}))
        .unwrap();
    assert_eq!(outer.strict.hp, 42);

    // Vec<Stats> range error preserves E-RANGE with element index.
    let err = outer
        .set("list", &json!([{"hp": 10}, {"hp": 101}]))
        .unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(err.message.contains("[1]"));
    assert!(err.message.contains("hp"));

    // [Stats; 2] range error preserves E-RANGE with element index.
    let err = outer
        .set("pair", &json!([{"hp": 10}, {"ratio": 0.5}]))
        .unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(err.message.contains("[1]"));
    assert!(err.message.contains("ratio"));

    // Option<Stats> null clears, invalid Some preserves E-RANGE.
    outer.set("maybe", &json!(null)).unwrap();
    assert_eq!(outer.maybe, None);
    let err = outer.set("maybe", &json!({"cap": 0.5})).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(err.message.contains("cap"));

    // `out_of_range` walks nested structs, Vec, array, and Option when mutated directly in Rust.
    let mut bad = Outer::default();
    bad.list.push(Stats {
        hp: 0,
        ..Stats::default()
    });
    assert!(bad.out_of_range().unwrap().starts_with("list.[0].hp:"));

    let mut bad_pair = Outer::default();
    bad_pair.pair[1].hp = 200;
    assert!(bad_pair.out_of_range().unwrap().starts_with("pair.[1].hp:"));

    let bad_opt = Outer {
        maybe: Some(Stats {
            ratio: 0.2,
            ..Stats::default()
        }),
        ..Outer::default()
    };
    assert!(bad_opt.out_of_range().unwrap().starts_with("maybe.ratio:"));
}

#[test]
fn recursive_types_terminate_without_globals_across_threads() {
    assert!(TreeNode::has_ranges());
    assert!(BoxedSkip::has_ranges());
    assert!(!PureCycle::has_ranges());

    let schema = TreeNode::schema();
    assert!(schema.contains("TreeNode{"));
    assert!(schema.contains("Vec<TreeNode>"));
    assert!(schema.contains("BoxedSkip{"));

    // Run concurrently on 8 threads to ensure zero shared/thread-local state hazards.
    let handles: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..200 {
                    assert!(TreeNode::has_ranges());
                    assert!(BoxedSkip::has_ranges());
                    assert!(!PureCycle::has_ranges());
                    assert_eq!(
                        PureCycle::schema(),
                        "PureCycle{label:string,children:Vec<PureCycle>}"
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    // Deep nested JSON/binary round-trip on recursive TreeNode.
    let tree = TreeNode {
        weight: 2.5,
        kids: vec![TreeNode {
            weight: 9.0,
            kids: vec![],
            next: Some(BoxedSkip {
                back: vec![TreeNode::default()],
                name: "leaf".into(),
            }),
        }],
        next: None,
    };
    let decoded = TreeNode::from_bytes(&tree.to_bytes()).unwrap();
    assert_eq!(decoded, tree);
    let from_j = TreeNode::from_json(&Reflect::to_json(&tree)).unwrap();
    assert_eq!(from_j, tree);
}

#[test]
fn binary_snapshot_security_oom_truncation_and_strict_tags() {
    // 1. Truncated primitive & string buffers fail cleanly with E-SNAPSHOT.
    for len in 0..4 {
        let mut slice: &[u8] = &[0u8; 4][..len];
        assert_eq!(u32::take(&mut slice).unwrap_err().code, "E-SNAPSHOT");
    }

    // String declaring 1 GiB on a 4-byte buffer fails before allocation.
    let huge_len = (1_000_000_000u32).to_le_bytes();
    let mut s_in: &[u8] = &huge_len;
    assert_eq!(String::take(&mut s_in).unwrap_err().code, "E-SNAPSHOT");

    // Invalid UTF-8 string fails with E-SNAPSHOT.
    let mut bad_utf8 = Vec::new();
    2u32.put(&mut bad_utf8);
    bad_utf8.extend_from_slice(&[0xff, 0xfe]);
    let mut u_in: &[u8] = &bad_utf8;
    assert_eq!(String::take(&mut u_in).unwrap_err().code, "E-SNAPSHOT");

    // 2. Strict bool tags: only 0 and 1 accepted; 2..=255 rejected.
    for tag in [2u8, 127, 255] {
        let buf = [tag];
        let mut b_in: &[u8] = &buf;
        let err = bool::take(&mut b_in).unwrap_err();
        assert_eq!(err.code, "E-SNAPSHOT");
        assert!(err.message.contains("invalid bool tag"));
    }

    // 3. Strict Option tags: only 0 and 1 accepted.
    for tag in [2u8, 42, 255] {
        let buf = [tag];
        let mut o_in: &[u8] = &buf;
        let err = <Option<u32> as Field>::take(&mut o_in).unwrap_err();
        assert_eq!(err.code, "E-SNAPSHOT");
        assert!(err.message.contains("invalid Option tag"));
    }

    // 4. Out-of-range enum discriminant rejected.
    let bad_disc = 3u32.to_le_bytes();
    let mut e_in: &[u8] = &bad_disc;
    let err = Phase::take(&mut e_in).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(err.message.contains("discriminant 3"));

    // 5. OOM protection for non-ZST `Vec<u32>`: claiming 100M items in 12 bytes fails immediately.
    let mut oom_u32 = Vec::new();
    100_000_000u32.put(&mut oom_u32);
    oom_u32.extend_from_slice(&[0u8; 8]);
    let mut v_in: &[u8] = &oom_u32;
    let err = Vec::<u32>::take(&mut v_in).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(err.message.contains("exceeds safe limit"));

    // 6. OOM/CPU-spin protection for ZST `Vec<Tag>` and `Vec<[u32; 0]>`:
    // Valid small counts round-trip, while `MAX_ZERO_BYTE_ITEMS + 1` is rejected!
    let tags = vec![Tag {}, Tag {}, Tag {}];
    let mut tag_bytes = Vec::new();
    tags.put(&mut tag_bytes);
    let mut t_in: &[u8] = &tag_bytes;
    assert_eq!(Vec::<Tag>::take(&mut t_in).unwrap(), tags);

    let over_zst = ((MAX_ZERO_BYTE_ITEMS as u32) + 1).to_le_bytes();
    let mut tz_in: &[u8] = &over_zst;
    assert_eq!(Vec::<Tag>::take(&mut tz_in).unwrap_err().code, "E-SNAPSHOT");
    let mut az_in: &[u8] = &over_zst;
    assert_eq!(
        Vec::<[u32; 0]>::take(&mut az_in).unwrap_err().code,
        "E-SNAPSHOT"
    );
}

#[test]
fn lossless_binary_preserves_float_bits_while_canonical_hash_collapses_them() {
    let pos_zero = FloatBits {
        a: 0.0,
        b: 0.0,
        v: Vec3::new(0.0, 1.0, 0.0),
    };
    let neg_zero = FloatBits {
        a: -0.0,
        b: -0.0,
        v: Vec3::new(-0.0, 1.0, -0.0),
    };

    // Binary snapshot is lossless: exact sign bit of -0.0 survives round-trip.
    let rt_neg = FloatBits::from_bytes(&neg_zero.to_bytes()).unwrap();
    assert_eq!(rt_neg.a.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(rt_neg.b.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(rt_neg.v.x.to_bits(), (-0.0_f32).to_bits());

    // Canonical hash collapses -0.0 == +0.0.
    assert_eq!(pos_zero.canonical_hash(), neg_zero.canonical_hash());

    // Distinct NaN payloads survive binary round-trip losslessly, but collapse in canonical hash.
    let nan_a = FloatBits {
        a: f32::from_bits(0x7fc0_1234),
        b: f64::from_bits(0x7ff8_1111_2222_3333),
        v: Vec3::new(f32::from_bits(0x7f80_0001), 0.0, 1.0),
    };
    let nan_b = FloatBits {
        a: f32::from_bits(0xffc0_9876),
        b: f64::from_bits(0xfff8_aaaa_bbbb_cccc),
        v: Vec3::new(f32::from_bits(0x7fc0_0000), -0.0, 1.0),
    };
    let rt_nan = FloatBits::from_bytes(&nan_a.to_bytes()).unwrap();
    assert_eq!(rt_nan.a.to_bits(), 0x7fc0_1234);
    assert_eq!(rt_nan.b.to_bits(), 0x7ff8_1111_2222_3333);
    assert_eq!(rt_nan.v.x.to_bits(), 0x7f80_0001);
    assert_eq!(nan_a.non_finite(), Some("a"));
    assert_eq!(nan_a.canonical_hash(), nan_b.canonical_hash());
}

#[test]
fn canonical_hash_is_collision_resistant_across_boundaries() {
    // String boundary framing: ("ab", "c") != ("a", "bc").
    let s1 = HashFraming {
        left: "ab".into(),
        right: "c".into(),
        nested: vec![],
        opt: None,
    };
    let s2 = HashFraming {
        left: "a".into(),
        right: "bc".into(),
        nested: vec![],
        opt: None,
    };
    assert_ne!(s1.canonical_hash(), s2.canonical_hash());

    // Vec length framing: [[1], [2]] != [[1, 2]].
    let v1 = HashFraming {
        left: String::new(),
        right: String::new(),
        nested: vec![vec![1], vec![2]],
        opt: None,
    };
    let v2 = HashFraming {
        left: String::new(),
        right: String::new(),
        nested: vec![vec![1, 2]],
        opt: None,
    };
    assert_ne!(v1.canonical_hash(), v2.canonical_hash());

    // Option framing: None != Some(0).
    let o1 = HashFraming {
        opt: None,
        ..HashFraming::default()
    };
    let o2 = HashFraming {
        opt: Some(0),
        ..HashFraming::default()
    };
    assert_ne!(o1.canonical_hash(), o2.canonical_hash());
}

// ---------------------------------------------------------------------------
// Adversarial review regression tests (P0, P1, P2)
// ---------------------------------------------------------------------------

reflect! {
    /// Tricky compile-time float/int exact bounds (P1 #1 + P2 #3 + Pass 2 P1 #1).
    pub struct TrickyExactBounds {
        pub max_f32: f32 [0.0..=3.4028234663852886e38] = f32::MAX,
        pub tie_f64: f64 [1.00000000000000011..=1.0] = 1.0,
        pub exact_u64: u64 [0..=9_007_199_254_740_993] = 9_007_199_254_740_993,
        pub sub_underflow: f64 [0.01e-2147483647..=1.0] = 0.0,
    }
}

reflect! {
    /// Large fixed-size block (`size_of == 16_384`) for `Vec<Option<BigBlock>>` OOM tests.
    pub struct BigBlock {
        pub data: [[[f32; 16]; 16]; 16],
    }
}

reflect! {
    /// Wrapper around `Vec<Option<BigBlock>>` to exercise `from_bytes_with_limits`.
    pub struct BigBlockList {
        pub items: Vec<Option<BigBlock>>,
    }
}

#[test]
fn p0_recursive_binary_and_json_snapshots_respect_depth_limit() {
    // Craft a synthetic `TreeNode` chain of depth N:
    // Each non-leaf node encodes `[weight=1.0_f32, kids.len=1u32, <child>, next=0u8]`.
    fn build_deep_tree_bytes(depth: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity((depth + 1) * 9);
        for _ in 0..depth {
            1.0_f32.put(&mut out);
            1u32.put(&mut out);
        }
        // Leaf node: weight=1.0, kids=[], next=None
        1.0_f32.put(&mut out);
        0u32.put(&mut out);
        out.push(0u8);
        // Close trailing `next = None` tags for all outer nodes.
        out.resize(out.len() + depth, 0u8);
        out
    }

    // Depth 1,000 and 10,000 (90,009 bytes) MUST fail cleanly with E-SNAPSHOT, never stack-overflow.
    for depth in [1_000usize, 10_000] {
        let buf = build_deep_tree_bytes(depth);
        let err = TreeNode::from_bytes(&buf).unwrap_err();
        assert_eq!(err.code, "E-SNAPSHOT");
        assert!(err.message.contains("depth"));
    }

    // Depth just under `MAX_SNAPSHOT_DEPTH / 2` (2 depth units per TreeNode + Vec level) round-trips cleanly.
    let safe_depth = (MAX_SNAPSHOT_DEPTH / 2) - 4;
    let safe_buf = build_deep_tree_bytes(safe_depth);
    let parsed = TreeNode::from_bytes(&safe_buf).expect("safe recursive depth succeeds");
    assert_eq!(parsed.to_bytes(), safe_buf);

    // Programmatically constructed deep JSON Value (bypassing serde_json::from_str's 128 limit)
    // MUST fail cleanly with E-PATH instead of stack-overflowing.
    let mut deep_json = json!({ "weight": 1.0, "kids": [], "next": null });
    for _ in 0..300 {
        let mut map = serde_json::Map::new();
        map.insert("weight".into(), json!(1.0));
        map.insert("kids".into(), Value::Array(vec![deep_json]));
        map.insert("next".into(), Value::Null);
        deep_json = Value::Object(map);
    }
    let err = TreeNode::from_json(&deep_json).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("depth"));
}

#[test]
fn p1_const_bound_matches_rustc_f64_bit_for_bit_and_compiles_tricky_ranges() {
    let cases: &[(&str, f64)] = &[
        ("0.0", 0.0_f64),
        ("0.1", 0.1_f64),
        ("0.3", 0.3_f64),
        ("0.7", 0.7_f64),
        ("1.00000000000000011", 1.00000000000000011_f64),
        ("3.4028234663852886e38", 3.4028234663852886e38_f64),
        ("1.7976931348623157e308", 1.7976931348623157e308_f64),
        ("1.7976931348623159e308", f64::INFINITY),
        ("2.2250738585072014e-308", 2.2250738585072014e-308_f64),
        ("5e-324", f64::from_bits(1)),
        ("2.4703282292062328e-324", f64::from_bits(1)),
        ("2.4703282292062327e-324", 0.0_f64),
        // Sub-underflow exponents hitting `point_pos == i32::MIN` (Pass 2 P1 #1):
        ("0.01e-2147483647", 0.0_f64),
        ("0.0001e-2147483645", 0.0_f64),
        // Exact halfway ties (>19 digits) verifying IEEE-754 round-to-nearest-even:
        (
            "1.00000000000000011102230246251565404236316680908203125",
            1.0_f64,
        ),
        (
            "1.000000000000000111022302462515654042363166809082031251",
            f64::from_bits(1.0_f64.to_bits() + 1),
        ),
        (
            "1.00000000000000033306690738754696212708950042724609375",
            f64::from_bits(1.0_f64.to_bits() + 2),
        ),
    ];

    for &(lit, expected) in cases {
        let pos = parse_const_bound(false, lit);
        assert_eq!(
            pos.float.to_bits(),
            expected.to_bits(),
            "positive bit mismatch for `{lit}`: got {} vs expected {}",
            pos.float,
            expected
        );
        let neg = parse_const_bound(true, lit);
        assert_eq!(
            neg.float.to_bits(),
            (-expected).to_bits(),
            "negative bit mismatch for `-{lit}`"
        );
    }

    // >768-digit sticky-bit tie-breaker: `1.0 + 2^-53 + 10^-850` must round UP to `1.0 + 2^-52`.
    let mut long_tie = String::from("1.00000000000000011102230246251565404236316680908203125");
    long_tie.push_str(&"0".repeat(800));
    long_tie.push('1');
    let parsed_long = parse_const_bound(false, &long_tie);
    assert_eq!(
        parsed_long.float.to_bits(),
        1.0_f64.to_bits() + 1,
        "sticky digit past 768 places must break exact halfway tie upward"
    );

    // Compile-time & runtime consistency on `TrickyExactBounds`.
    let mut t = TrickyExactBounds::default();
    assert_eq!(t.out_of_range(), None);
    t.set("max_f32", &json!(f32::MAX)).unwrap();
    t.set("tie_f64", &json!(1.0)).unwrap();
    assert_eq!(
        t.set("tie_f64", &json!(1.0000000000000002_f64))
            .unwrap_err()
            .code,
        "E-RANGE"
    );

    // Exact 64-bit integer range preserved losslessly in `FieldInfo.exact_range` (P2 #3).
    let exact_field = &TrickyExactBounds::fields()[2];
    assert_eq!(exact_field.name, "exact_u64");
    assert_eq!(
        exact_field.exact_range.unwrap().int_hi,
        9_007_199_254_740_993
    );
    t.set("exact_u64", &json!(9_007_199_254_740_993u64))
        .unwrap();
    assert_eq!(
        t.set("exact_u64", &json!(9_007_199_254_740_994u64))
            .unwrap_err()
            .code,
        "E-RANGE"
    );
}

#[test]
fn p1_oom_amplification_vec_option_big_rejected_before_allocating() {
    assert_eq!(std::mem::size_of::<BigBlock>(), 16_384);
    assert!(std::mem::size_of::<Option<BigBlock>>() >= 16_384);

    // 100,004-byte snapshot claiming 100,000 `Option::<BigBlock>::None` tags (~1.64 GB expanded).
    let mut evil = Vec::with_capacity(100_004);
    100_000u32.put(&mut evil);
    evil.resize(evil.len() + 100_000, 0u8);

    let err = BigBlockList::from_bytes(&evil).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(err.message.contains("budget"));

    // Custom tight allocation limit allows 2 items and rejects 3 items.
    let small = BigBlockList {
        items: vec![None, None],
    };
    let bytes_two = small.to_bytes();
    let tight = DecodeLimits {
        max_alloc_bytes: 2 * std::mem::size_of::<Option<BigBlock>>(),
        ..DecodeLimits::default()
    };
    assert_eq!(
        BigBlockList::from_bytes_with_limits(&bytes_two, tight).unwrap(),
        small
    );

    let three = BigBlockList {
        items: vec![None, None, None],
    };
    let err = BigBlockList::from_bytes_with_limits(&three.to_bytes(), tight).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
}

#[test]
fn p1_cumulative_zst_dos_vec_vec_tag_and_nested_zst_arrays_rejected() {
    // 1. Nested `Vec<Vec<Tag>>`: 20-byte buffer declaring 4 inner lists each of MAX_ZERO_BYTE_ITEMS / 2.
    // Cumulative items = 2 * MAX_ZERO_BYTE_ITEMS > MAX_ZERO_BYTE_ITEMS -> must fail immediately.
    let half = (MAX_ZERO_BYTE_ITEMS / 2) as u32;
    let mut nested_zst = Vec::new();
    4u32.put(&mut nested_zst);
    for _ in 0..4 {
        half.put(&mut nested_zst);
    }
    let mut slice: &[u8] = &nested_zst;
    let err = Vec::<Vec<Tag>>::take(&mut slice).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(err.message.contains("budget"));

    // 2. Nested ZST array amplification: 4-byte buffer claiming 1,048,576 × [[[Tag; 32]; 32]; 32].
    let huge_arr_zst = (MAX_ZERO_BYTE_ITEMS as u32).to_le_bytes();
    let mut arr_slice: &[u8] = &huge_arr_zst;
    let err = Vec::<[[[Tag; 32]; 32]; 32]>::take(&mut arr_slice).unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert!(err.message.contains("budget"));

    // 3. Exact ZST budget with zero double-charging (Pass 2 P1 #2):
    // - `Vec<[Tag; 10]>` with n = 100_000 (1,000,000 leaf tags <= 1,048,576) MUST succeed.
    let ok_100k = 100_000u32.to_le_bytes();
    let mut s_ok: &[u8] = &ok_100k;
    let decoded_100k = Vec::<[Tag; 10]>::take(&mut s_ok).expect("100k * 10 <= MAX_ZERO_BYTE_ITEMS");
    assert_eq!(decoded_100k.len(), 100_000);

    // - `Vec<[Tag; 10]>` with n = 104_858 (1,048,580 > 1,048,576) MUST fail fast.
    let over_10 = 104_858u32.to_le_bytes();
    let mut s_over: &[u8] = &over_10;
    assert_eq!(
        Vec::<[Tag; 10]>::take(&mut s_over).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // - `[[[Tag; 32]; 32]; 32]` (32,768 leaf tags) MUST succeed at exact budget 32,768 and fail at 32,767.
    let exact_limits = DecodeLimits {
        max_zero_byte_items: 32_768,
        ..DecodeLimits::default()
    };
    let mut empty: &[u8] = &[];
    let mut ctx_ok = DecodeCtx::new(exact_limits);
    <[[[Tag; 32]; 32]; 32] as Field>::take_with(&mut empty, &mut ctx_ok)
        .expect("exact 32_768 leaf ZST budget succeeds");
    assert_eq!(ctx_ok.zero_byte_left(), 0);

    let short_limits = DecodeLimits {
        max_zero_byte_items: 32_767,
        ..DecodeLimits::default()
    };
    let mut empty2: &[u8] = &[];
    let mut ctx_short = DecodeCtx::new(short_limits);
    assert_eq!(
        <[[[Tag; 32]; 32]; 32] as Field>::take_with(&mut empty2, &mut ctx_short)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 4. Modest valid `Vec<Vec<Tag>>` round-trips cleanly.
    let valid = vec![vec![Tag {}; 3], vec![], vec![Tag {}; 5]];
    let mut buf = Vec::new();
    valid.put(&mut buf);
    let mut v_in: &[u8] = &buf;
    assert_eq!(Vec::<Vec<Tag>>::take(&mut v_in).unwrap(), valid);
}

#[test]
fn p2_additional_negative_and_ergonomics_coverage() {
    // Option<u32> truncated right after tag 1 (`Some`).
    let mut trunc_opt: &[u8] = &[1u8];
    assert_eq!(
        <Option<u32> as Field>::take(&mut trunc_opt)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // Vec<String> inner element failure (JSON type mismatch & binary truncation).
    let err = Vec::<String>::from_json(&json!(["ok", 123])).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("[1]"));

    let mut trunc_vec_str = Vec::new();
    2u32.put(&mut trunc_vec_str);
    String::from("ok").put(&mut trunc_vec_str);
    5u32.put(&mut trunc_vec_str);
    trunc_vec_str.extend_from_slice(b"ab"); // claims 5 bytes, only 2 present
    let mut vs_in: &[u8] = &trunc_vec_str;
    assert_eq!(
        Vec::<String>::take(&mut vs_in).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // TreeNode::set and TreeNode::out_of_range through recursive children.
    let mut tree = TreeNode::default();
    let err = tree
        .set(
            "kids",
            &json!([{ "weight": 99.0, "kids": [], "next": null }]),
        )
        .unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    let bad_tree = TreeNode {
        weight: 1.0,
        kids: vec![TreeNode {
            weight: -1.0,
            kids: vec![],
            next: None,
        }],
        next: None,
    };
    assert!(bad_tree.out_of_range().unwrap().contains("kids.[0].weight"));

    // Reflect::from_bytes preserves out-of-range simulation state losslessly.
    let oob_stats = Stats {
        hp: 0,
        ratio: 0.1,
        cap: 9.0,
    };
    assert!(oob_stats.out_of_range().is_some());
    assert_eq!(Stats::from_bytes(&oob_stats.to_bytes()).unwrap(), oob_stats);

    // Direct Default impls for SQuat and Xform.
    assert_eq!(SQuat::default(), SQuat::IDENTITY);
    assert_eq!(Xform::default(), Xform::IDENTITY);

    // Enum negative checks: Solo invalid JSON & invalid discriminant, Phase non-string names enum.
    assert_eq!(Solo::from_json(&json!("Other")).unwrap_err().code, "E-PATH");
    let mut bad_solo: &[u8] = &1u32.to_le_bytes();
    assert_eq!(Solo::take(&mut bad_solo).unwrap_err().code, "E-SNAPSHOT");
    let phase_non_str = Phase::from_json(&json!(0)).unwrap_err();
    assert_eq!(phase_non_str.code, "E-PATH");
    assert!(phase_non_str.message.contains("Phase"));

    // f32 and f64 reject JSON null cleanly.
    assert_eq!(f32::from_json(&json!(null)).unwrap_err().code, "E-PATH");
    assert_eq!(f64::from_json(&json!(null)).unwrap_err().code, "E-PATH");

    // Unknown key in nested struct / set_object is NOT double-prefixed (`bogus: `).
    let mut outer = Outer::default();
    let err = outer.set("inner", &json!({"bogus": 1})).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(
        !err.message.starts_with("bogus:"),
        "unexpected duplicate prefix: {}",
        err.message
    );
    assert!(err.message.contains("`Stats` has no field `bogus`"));
}
