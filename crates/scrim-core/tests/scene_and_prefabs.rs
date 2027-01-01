//! Comprehensive integration and adversarial tests for `scrim_core::scene`
//! (declarative TOML scenes/prefabs, inheritance, nested children, symbolic `{ ref = "..." }`
//! links, 2-pass atomic validation, symlink/cycle/depth/DoS safety, and determinism/snapshot parity).

use scrim_core::glam::{IVec3, Mat3, UVec3, Vec2, Vec3};
use scrim_core::scrim_math::hash::Fnv1a64;
use scrim_core::scrim_math::spatial::{SQuat, Xform};
use scrim_core::{
    App, Config, Ctx, DecodeCtx, Entity, Error, Field, GlobalTransform, MAX_CHILD_DEPTH,
    MAX_JSON_DEPTH, MAX_PREFAB_DEPTH, MAX_SCENE_DEPTH, MAX_SCENE_FILE_BYTES, Name, Parent,
    ResolvedEntity, ResolvedScene, Time, Transform, Value, World, describe_scene_json, drive_at,
    load_scene, load_scene_with, parse_scene_str, reflect, spawn_scene,
    validate_relative_scene_path, validate_scene,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

reflect! {
    pub struct Health {
        pub hp: f32 [0.0..=100.0] = 100.0,
        pub tag: String = String::new(),
    }
}

reflect! {
    pub struct Link {
        pub primary: Entity,
        pub optional: Option<Entity> = None,
        pub allies: Vec<Entity> = Vec::new(),
        pub pair: [Entity; 2] = [Entity { index: 0, generation: 0 }; 2],
    }
}

reflect! {
    pub struct NestedRef {
        pub inner: Link,
        pub offset2: Vec2 = Vec2::ZERO,
        pub coords: [u32; 2] = [0, 0],
    }
}

reflect! {
    pub struct DoubleOptLink {
        pub target: Option<Option<Entity>> = None,
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairTag(pub [u32; 2]);

impl Field for PairTag {
    const MIN_BYTES: usize = 8;

    fn ty() -> String {
        "PairTag".into()
    }
    fn to_json(&self) -> Value {
        self.0.to_json()
    }
    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
        <[u32; 2]>::from_json_with(v, depth_left).map(Self)
    }
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out);
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        <[u32; 2]>::take_with(input, ctx).map(Self)
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        self.0.hash_into(h);
    }
}

reflect! {
    pub struct MathAndCustomFields {
        pub mat3: Mat3 = Mat3::IDENTITY,
        pub s_quat: SQuat = SQuat::IDENTITY,
        pub ivec3: IVec3 = IVec3::ZERO,
        pub uvec3: UVec3 = UVec3::ZERO,
        pub xform: Xform = Xform::IDENTITY,
        pub pair_tag: PairTag = PairTag([0, 0]),
    }
}

reflect! {
    pub struct GameParams {
        pub gravity: f32 [-100.0..=0.0] = -9.81,
        pub wave: u32 [1..=99] = 1,
    }
}

fn step_move(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let mut xfs = ctx.write::<Transform>()?;
    for (_, mut xf) in xfs.iter_mut() {
        xf.translation.x += dt;
    }
    Ok(())
}

fn make_app() -> App {
    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<Health>()
        .component::<Link>()
        .component::<NestedRef>()
        .component::<DoubleOptLink>()
        .component::<MathAndCustomFields>()
        .resource(GameParams::default());
    app.system("game::move", step_move)
        .reads::<Time>()
        .writes::<Transform>();
    app.schedule(
        r#"
        [[tick]]
        name = "game::move"
        [[tick]]
        name = "core::transforms"
        after = ["game::move"]
        "#,
    )
    .unwrap();
    app
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static CTR: AtomicU64 = AtomicU64::new(1);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("scrim_scene_test_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn extends_prefabs_children_refs_transforms_and_path_independent_hash() {
    let dir_a = TempDir::new("hash_a");
    let dir_b = TempDir::new("hash_b");

    let base_toml = r#"
name = "base_arena"
doc = "shared base"

[resources.time]
scale = 1.5

[resources.game_params]
gravity = -12.0
wave = 2

[prefab.prop_base]
[prefab.prop_base.components.transform]
scale = [1.0, 1.0, 1.0]
[prefab.prop_base.components.health]
hp = 50.0
tag = "base"

[prefab.crate]
extends = "prop_base"
[prefab.crate.components.health]
tag = "crate"
[[prefab.crate.children]]
name = "lid"
[prefab.crate.children.components.transform]
translation = [0.0, 2.0, 0.0]

[[entity]]
name = "hero"
[entity.components.transform]
translation = [1.0, 0.0, 0.0]
[entity.components.health]
hp = 80.0
tag = "hero"
[entity.components.link]
primary = { ref = "goal" }
optional = { ref = "crate_a/lid" }
allies = [{ ref = "crate_a" }, { ref = "crate_b" }]
pair = [{ ref = "crate_a" }, { ref = "goal" }]

[[entity]]
name = "goal"
[entity.components.transform]
translation = [10.0, 0.0, 0.0]
"#;

    let leaf_toml = r#"
name = "courtyard"
extends = "base.toml"

[resources.game_params]
wave = 5

[[entity]]
name = "hero"
[entity.components.health]
hp = 95.0

[[entity]]
name = "crate_a"
prefab = "crate"
parent = "hero"
[entity.components.transform]
translation = [0.0, 1.0, 0.0]

[[entity]]
name = "crate_b"
prefab = "crate"
[entity.components.transform]
translation = [3.0, 0.0, 0.0]
[entity.components.nested_ref]
inner = { primary = { ref = "hero" }, optional = { ref = "crate_b/lid" }, allies = [{ ref = "goal" }], pair = [{ ref = "hero" }, { ref = "goal" }] }
offset2 = [1.0, -0.0]
coords = [4, 5]

[[entity]]
prefab = "crate"
[entity.components.transform]
translation = [-2.0, 0.0, 0.0]
"#;

    for dir in [&dir_a, &dir_b] {
        fs::write(dir.0.join("base.toml"), base_toml).unwrap();
        fs::write(dir.0.join("leaf.toml"), leaf_toml).unwrap();
    }

    let scene_a = load_scene(&dir_a.0.join("leaf.toml")).unwrap();
    let scene_b = load_scene(&dir_b.0.join("leaf.toml")).unwrap();

    // Path-independent canonical scene_hash and identical in-memory load_scene_with parity
    assert_eq!(scene_a.scene_hash, scene_b.scene_hash);
    assert_eq!(scene_a.name, "courtyard");
    assert_eq!(scene_a.sources.len(), 2);

    let mem_scene = load_scene_with(
        "leaf.toml",
        |_parent, rel| Ok(rel.to_owned()),
        |id| match id {
            "base.toml" => Ok(base_toml.to_owned()),
            "leaf.toml" => Ok(leaf_toml.to_owned()),
            _ => Err(Error::new("E-IO", "missing")),
        },
    )
    .unwrap();
    assert_eq!(mem_scene.scene_hash, scene_a.scene_hash);

    // 2 top-level from base (hero, goal) + crate_a (+ crate_a/lid) + crate_b (+ crate_b/lid) + unnamed crate (+ unnamed lid) = 8 entities
    assert_eq!(scene_a.entities.len(), 8);
    assert!(scene_a.by_name.contains_key("crate_a/lid"));
    assert!(scene_a.by_name.contains_key("crate_b/lid"));

    // Spawn via App::build_with_scene with early set override (CLI/scenario [set] beats scene [resources])
    let app = make_app();
    let cfg = Config {
        seed: 42,
        sets: vec![("game_params.wave".into(), json!(9))],
        ..Config::default()
    };
    let mut sim = app.build_with_scene(&cfg, Some(&scene_a)).unwrap();
    assert_eq!(sim.world.live_entities(), 8);
    // Resource precedence: scene merged gravity=-12.0 & wave=5, then early cfg.sets overrode wave=9
    assert_eq!(sim.world.resource::<GameParams>().gravity, -12.0);
    assert_eq!(sim.world.resource::<GameParams>().wave, 9);
    assert_eq!(sim.world.resource::<Time>().scale, 1.5);

    // Verify auto-Name, symbolic Link refs, NestedRef, and Parent hierarchy
    let by_name: BTreeMap<String, Entity> = {
        let names = sim.world.column::<Name>();
        names.iter().map(|(e, n)| (n.name.clone(), e)).collect()
    };
    let hero = by_name["hero"];
    let goal = by_name["goal"];
    let crate_a = by_name["crate_a"];
    let crate_a_lid = by_name["crate_a/lid"];
    let crate_b = by_name["crate_b"];
    let crate_b_lid = by_name["crate_b/lid"];

    // Patched hero hp=95 kept base tag="hero"
    {
        let healths = sim.world.column::<Health>();
        let hero_hp = healths.get(hero).unwrap();
        assert_eq!(hero_hp.hp, 95.0);
        assert_eq!(hero_hp.tag, "hero");

        // Forward & backward refs resolved to real spawned Entity handles
        let links = sim.world.column::<Link>();
        let hero_link = links.get(hero).unwrap();
        assert_eq!(hero_link.primary, goal);
        assert_eq!(hero_link.optional, Some(crate_a_lid));
        assert_eq!(hero_link.allies, vec![crate_a, crate_b]);
        assert_eq!(hero_link.pair, [crate_a, goal]);

        let nesteds = sim.world.column::<NestedRef>();
        let nested = nesteds.get(crate_b).unwrap();
        assert_eq!(nested.inner.primary, hero);
        assert_eq!(nested.inner.optional, Some(crate_b_lid));
        assert_eq!(nested.offset2.y.to_bits(), 0.0f32.to_bits()); // -0.0 canonicalized to +0.0

        // Parent hierarchy: hero -> crate_a -> crate_a/lid
        let parents = sim.world.column::<Parent>();
        assert_eq!(parents.get(crate_a).unwrap().entity, hero);
        assert_eq!(parents.get(crate_a_lid).unwrap().entity, crate_a);
    }

    // Step 1 tick so core::transforms propagates GlobalTransform cleanly!
    sim.step().unwrap();
    let lid_world_pos = {
        let globals = sim.world.column::<GlobalTransform>();
        globals
            .get(crate_a_lid)
            .unwrap()
            .matrix
            .transform_point3(Vec3::ZERO)
    };
    // y = hero(0) + crate_a(1) + lid(2) = 3.0
    assert!(
        (lid_world_pos.y - 3.0).abs() < 1e-4,
        "lid y={}",
        lid_world_pos.y
    );

    // Snapshot / restore into a fresh empty Sim (no scene) matches bit-exact
    let snap = sim.try_snapshot().unwrap();
    let hash_at_1 = sim.hash().unwrap();
    let mut restored = app
        .build(&Config {
            seed: 999,
            ..Config::default()
        })
        .unwrap();
    restored.restore(&snap).unwrap();
    assert_eq!(restored.hash().unwrap(), hash_at_1);
    sim.steps(10).unwrap();
    restored.steps(10).unwrap();
    assert_eq!(sim.hash().unwrap(), restored.hash().unwrap());

    // Multi-rate (30Hz vs 60Hz) and serial vs parallel determinism parity
    let mut sim_30 = app.build_with_scene(&cfg, Some(&scene_a)).unwrap();
    let mut sim_par = app
        .build_with_scene(
            &Config {
                parallel: true,
                ..cfg.clone()
            },
            Some(&scene_a),
        )
        .unwrap();
    drive_at(&mut sim_30, 11, 30.0, &mut |_| {}).unwrap();
    drive_at(&mut sim_par, 11, 60.0, &mut |_| {}).unwrap();
    assert_eq!(sim_30.hash().unwrap(), sim.hash().unwrap());
    assert_eq!(sim_par.hash().unwrap(), sim.hash().unwrap());

    // describe_scene_json includes schema, components, resources, and resolved scene
    let world0 = app.world().unwrap();
    let desc = describe_scene_json(&world0, Some(&scene_a));
    assert_eq!(desc["scene"]["entity_count"], json!(8));
    assert_eq!(
        desc["scene"]["scene_hash"],
        json!(format!("{:016x}", scene_a.scene_hash))
    );
}

#[test]
fn atomic_validation_rejects_every_fault_with_zero_world_mutation() {
    let app = make_app();

    let assert_atomic_err = |toml_text: &str, expected_code: &str, msg_hint: &str| {
        let mut world = app.world().unwrap();
        let pre_ent = world.spawn();
        world.insert(pre_ent, Transform::default());
        let pre_hash = world.canonical_hash();
        let pre_live = world.live_entities();

        let err = match parse_scene_str("bad.toml", toml_text) {
            Ok(sc) => spawn_scene(&sc, &mut world).unwrap_err(),
            Err(e) => e,
        };
        assert_eq!(
            err.code, expected_code,
            "expected {expected_code} ({msg_hint}), got {err:?}"
        );
        assert_eq!(
            world.live_entities(),
            pre_live,
            "failed spawn_scene must not spawn partial entities ({msg_hint})"
        );
        assert_eq!(
            world.canonical_hash(),
            pre_hash,
            "failed spawn_scene must leave World hash 100% untouched ({msg_hint})"
        );
    };

    // 1. Unknown top-level field (deny_unknown_fields)
    assert_atomic_err("bogus_key = 1\n", "E-SCENE", "unknown field");

    // 2. Unknown component store & resource placed in components & component placed in resources
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.no_such_comp]\nx = 1\n",
        "E-SCENE",
        "unknown component",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.time]\nscale = 1.0\n",
        "E-SCENE",
        "resource in components",
    );
    assert_atomic_err(
        "[resources.health]\nhp = 10.0\n",
        "E-SCENE",
        "component in resources",
    );

    // 3. Dangling { ref = "missing" } and malformed { ref }
    assert_atomic_err(
        r#"
[[entity]]
name = "a"
[entity.components.link]
primary = { ref = "missing" }
"#,
        "E-SCENE",
        "dangling ref",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.link]\nprimary = { ref = 123 }\n",
        "E-SCENE",
        "non-string ref",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.link]\nprimary = { ref = \"\" }\n",
        "E-SCENE",
        "empty ref",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.link]\nprimary = { ref = \" a \" }\n",
        "E-SCENE",
        "whitespace-padded ref",
    );

    // 4. Symbolic { ref = ... } inside non-entity fields: String, Vec2, [u32; 2], Mat3, SQuat, IVec3, UVec3, Xform, custom Field, and [resources]
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.health]\ntag = { ref = \"a\" }\n",
        "E-SCENE",
        "ref in String",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.nested_ref]\noffset2 = { ref = \"a\" }\n",
        "E-SCENE",
        "ref in Vec2",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.nested_ref]\ncoords = { ref = \"a\" }\n",
        "E-SCENE",
        "ref in [u32; 2]",
    );
    for (field, label) in [
        ("mat3 = { ref = \"a\" }", "ref in Mat3"),
        ("s_quat = { ref = \"a\" }", "ref in SQuat"),
        ("ivec3 = { ref = \"a\" }", "ref in IVec3"),
        ("uvec3 = { ref = \"a\" }", "ref in UVec3"),
        ("xform = { ref = \"a\" }", "ref in Xform"),
        ("xform = { basis = { ref = \"a\" } }", "ref in Xform.basis"),
        (
            "xform = { origin = { ref = \"a\" } }",
            "ref in Xform.origin",
        ),
        (
            "pair_tag = { ref = \"a\" }",
            "ref in custom capitalized Field PairTag([u32; 2])",
        ),
    ] {
        let doc = format!(
            "[[entity]]\nname = \"a\"\n[entity.components.math_and_custom_fields]\n{field}\n"
        );
        assert_atomic_err(&doc, "E-SCENE", label);
    }
    assert_atomic_err(
        "[resources.time]\nscale = { ref = \"a\" }\n[[entity]]\nname = \"a\"\n",
        "E-SCENE",
        "ref in resources",
    );

    // 5. Empty [entity.components.parent] must NOT bypass Pass 0 hierarchy checks
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\n[entity.components.parent]\n",
        "E-SCENE",
        "empty explicit [components.parent]",
    );

    // 6. Duplicate entity name, invalid names with '/' or padding, unknown prefab, parent conflicts
    assert_atomic_err(
        "[[entity]]\nname = \"dup\"\n[[entity]]\nname = \"dup\"\n",
        "E-SCENE",
        "duplicate name",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a/b\"\n",
        "E-SCENE",
        "slash in raw entity name",
    );
    assert_atomic_err(
        "[[entity]]\nname = \" hero \"\n",
        "E-SCENE",
        "padded entity name",
    );
    assert_atomic_err(
        "[[entity]]\nprefab = \"ghost\"\n",
        "E-SCENE",
        "unknown prefab",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\nparent = \"ghost\"\n",
        "E-SCENE",
        "unknown parent shorthand",
    );
    assert_atomic_err(
        "[[entity]]\nname = \"a\"\nparent = \"a\"\n",
        "E-SCENE",
        "self parent shorthand",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "root"
[[entity.children]]
name = "ch"
parent = "root"
"#,
        "E-SCENE",
        "nested child with parent shorthand",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "root"
[[entity.children]]
name = "ch"
[entity.children.components.parent]
entity = { ref = "root" }
"#,
        "E-SCENE",
        "nested child with explicit [components.parent]",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "root"
[[entity]]
name = "child"
parent = "root"
[entity.components.parent]
entity = { ref = "root" }
"#,
        "E-SCENE",
        "parent shorthand + explicit conflict",
    );

    // 7. Prefab extends cycle & recursive prefab children cycle
    assert_atomic_err(
        r#"
[prefab.a]
extends = "b"
[prefab.b]
extends = "a"
"#,
        "E-SCENE",
        "prefab extends cycle",
    );
    assert_atomic_err(
        r#"
[prefab.a]
[[prefab.a.children]]
prefab = "b"
[prefab.b]
[[prefab.b.children]]
prefab = "a"
[[entity]]
prefab = "a"
"#,
        "E-SCENE",
        "recursive prefab children cycle",
    );

    // 8. Parent cycles (both shorthand and explicit { ref }) + Transform child missing parent Transform
    assert_atomic_err(
        r#"
[[entity]]
name = "a"
parent = "b"
[[entity]]
name = "b"
parent = "a"
"#,
        "E-SCENE",
        "shorthand Parent cycle",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "a"
[entity.components.parent]
entity = { ref = "b" }
[[entity]]
name = "b"
[entity.components.parent]
entity = { ref = "a" }
"#,
        "E-SCENE",
        "explicit Parent cycle",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "p"
[[entity]]
name = "c"
parent = "p"
[entity.components.transform]
translation = [1.0, 0.0, 0.0]
"#,
        "E-SCENE",
        "child Transform missing parent Transform",
    );

    // 9. Non-finite float & TOML datetime rejected
    assert_atomic_err(
        "[[entity]]\n[entity.components.health]\nhp = nan\n",
        "E-SCENE",
        "NaN float",
    );
    assert_atomic_err(
        "[[entity]]\n[entity.components.health]\ntag = 2026-12-26T00:00:00Z\n",
        "E-SCENE",
        "TOML datetime",
    );

    // 10. Out-of-range component value after a valid entity returns E-RANGE with ZERO partial entities!
    assert_atomic_err(
        r#"
[resources.game_params]
wave = 4

[[entity]]
name = "valid_first"
[entity.components.health]
hp = 50.0

[[entity]]
name = "bad_second"
[entity.components.health]
hp = 999.0
"#,
        "E-RANGE",
        "out-of-range component atomic rollback",
    );

    // 11. Out-of-range resource value returns E-RANGE with ZERO world mutation
    assert_atomic_err(
        "[resources.game_params]\nwave = 999\n",
        "E-RANGE",
        "out-of-range resource",
    );

    // 12. Existing World entity without Transform cannot be explicit parent of a Transform child
    {
        let mut world = app.world().unwrap();
        let bare_parent = world.spawn(); // intentionally no Transform!
        let pre_hash = world.canonical_hash();
        let sc = parse_scene_str(
            "existing_no_xf.toml",
            &format!(
                "[[entity]]\nname = \"child\"\n[entity.components.transform]\ntranslation = [1.0, 0.0, 0.0]\n[entity.components.parent]\nentity = [{}, {}]\n",
                bare_parent.index, bare_parent.generation
            ),
        )
        .unwrap();
        assert_eq!(spawn_scene(&sc, &mut world).unwrap_err().code, "E-SCENE");
        assert_eq!(world.canonical_hash(), pre_hash);
    }

    // 13. parse_scene_str rejects `extends`
    assert_eq!(
        parse_scene_str("child.toml", "extends = \"base.toml\"\n")
            .unwrap_err()
            .code,
        "E-SCENE"
    );
}

#[test]
fn double_option_entity_ref_custom_parent_atomicity_and_nested_prefab_children() {
    let app = make_app();

    // 1. P0 #1: Option<Option<Entity>> resolves cleanly without panicking and rejects dangling ref
    let ok_opt = parse_scene_str(
        "double_opt.toml",
        r#"
[[entity]]
name = "goal"

[[entity]]
name = "seeker"
[entity.components.double_opt_link]
target = { ref = "goal" }
"#,
    )
    .unwrap();
    let mut world = app.world().unwrap();
    let rep = spawn_scene(&ok_opt, &mut world).unwrap();
    let goal = rep.by_name["goal"];
    let seeker = rep.by_name["seeker"];
    assert_eq!(
        world.column::<DoubleOptLink>().get(seeker).unwrap().target,
        Some(Some(goal))
    );

    let bad_opt = parse_scene_str(
        "double_opt_bad.toml",
        r#"
[[entity]]
name = "seeker"
[entity.components.double_opt_link]
target = { ref = "missing" }
"#,
    )
    .unwrap();
    assert_eq!(
        validate_scene(&bad_opt, &world).unwrap_err().code,
        "E-SCENE"
    );

    // 2. P0 #3: Custom World `Parent { id: Entity }` store must fail in Pass 0 with ZERO mutation
    mod custom_parent {
        use scrim_core::{Entity, reflect};
        reflect! {
            pub struct Parent {
                pub id: Entity,
            }
        }
    }
    let mut custom_world = World::new();
    custom_world
        .register_resource(GameParams::default())
        .unwrap();
    custom_world
        .register_component::<custom_parent::Parent>()
        .unwrap();
    let pre_hash = custom_world.canonical_hash();
    let nested_sc = parse_scene_str(
        "custom_parent.toml",
        r#"
[resources.game_params]
wave = 7

[[entity]]
name = "root"
[[entity.children]]
name = "child"
"#,
    )
    .unwrap();
    assert_eq!(
        spawn_scene(&nested_sc, &mut custom_world).unwrap_err().code,
        "E-SCENE"
    );
    assert_eq!(custom_world.live_entities(), 0);
    assert_eq!(custom_world.canonical_hash(), pre_hash);

    // 3. P1 #2: Deeply nested prefab children & extra children on prefab children inside a prefab
    let nested_prefab = parse_scene_str(
        "nested_prefabs.toml",
        r#"
[prefab.gun]
[prefab.gun.components.transform]
translation = [0.0, 0.5, 0.0]

[prefab.tank]
[prefab.tank.components.transform]
translation = [0.0, 0.0, 0.0]

[[prefab.tank.children]]
name = "body"
[prefab.tank.children.components.transform]
translation = [0.0, 1.0, 0.0]
[[prefab.tank.children.children]]
name = "antenna"
[prefab.tank.children.children.components.transform]
translation = [0.0, 2.0, 0.0]

[[prefab.tank.children]]
name = "turret"
prefab = "gun"
[[prefab.tank.children.children]]
name = "sensor"
[prefab.tank.children.children.components.transform]
translation = [0.0, 0.25, 0.0]

[[entity]]
name = "tank_a"
prefab = "tank"
[[entity.children]]
name = "companion"
[entity.children.components.transform]
translation = [2.0, 0.0, 0.0]

[[entity]]
name = "tank_b"
prefab = "tank"

[[entity]]
prefab = "tank"

[[entity]]
prefab = "tank"
"#,
    )
    .unwrap();

    // Named instances qualify every descendant level; scene-level extra child stays bare;
    // both unnamed instances clear descendant names recursively without collision!
    assert!(nested_prefab.by_name.contains_key("tank_a"));
    assert!(nested_prefab.by_name.contains_key("tank_a/body"));
    assert!(nested_prefab.by_name.contains_key("tank_a/body/antenna"));
    assert!(nested_prefab.by_name.contains_key("tank_a/turret"));
    assert!(nested_prefab.by_name.contains_key("tank_a/turret/sensor"));
    assert!(nested_prefab.by_name.contains_key("companion"));
    assert!(nested_prefab.by_name.contains_key("tank_b/body/antenna"));
    assert!(nested_prefab.by_name.contains_key("tank_b/turret/sensor"));
    assert!(!nested_prefab.by_name.contains_key("antenna"));
    assert!(!nested_prefab.by_name.contains_key("sensor"));
    // Each tank = 5 entities (tank, body, antenna, turret, sensor); 4 tanks + 1 companion = 21 entities
    assert_eq!(nested_prefab.entities.len(), 21);
    let unnamed_count = nested_prefab
        .entities
        .iter()
        .filter(|e| e.name.is_none())
        .count();
    assert_eq!(unnamed_count, 10);

    // 4. P2 #6: Hand-built ResolvedScene missing entity name in `by_name` fails validate_scene
    let bad_by_name = ResolvedScene {
        name: "manual".into(),
        doc: String::new(),
        sources: vec!["manual".into()],
        prefabs: BTreeMap::new(),
        resources: BTreeMap::new(),
        entities: vec![ResolvedEntity {
            slot: 0,
            name: Some("orphan".into()),
            prefab: None,
            parent_slot: None,
            components: BTreeMap::new(),
        }],
        by_name: BTreeMap::new(),
        scene_hash: 0,
    };
    assert_eq!(
        validate_scene(&bad_by_name, &world).unwrap_err().code,
        "E-SCENE"
    );
}

#[test]
fn dos_bounds_deep_merge_large_merge_and_path_security_guards() {
    // 1. P0 #4 + Pass 2 P1: Prefab expansion & prefab_cache alias memory-amplification DoS capped at MAX_SCENE_EXPANDED_BYTES
    let big_str = "X".repeat(64 * 1024);
    let mut bomb = format!("[prefab.big]\n[prefab.big.components.health]\ntag = \"{big_str}\"\n");
    for _ in 0..600 {
        bomb.push_str("[[entity]]\nprefab = \"big\"\n");
    }
    assert_eq!(
        parse_scene_str("bomb.toml", &bomb).unwrap_err().code,
        "E-SCENE"
    );

    // 0-entity prefab alias bomb (600 aliases extending one 64 KiB prefab component) -> E-SCENE
    let mut alias_bomb =
        format!("[prefab.big]\n[prefab.big.components.health]\ntag = \"{big_str}\"\n");
    for i in 0..600 {
        alias_bomb.push_str(&format!("[prefab.p{i:04}]\nextends = \"big\"\n"));
    }
    assert_eq!(
        parse_scene_str("alias_bomb.toml", &alias_bomb)
            .unwrap_err()
            .code,
        "E-SCENE"
    );

    // 0-entity prefab child alias bomb (600 aliases extending one prefab with a 64 KiB child) -> E-SCENE
    let mut child_alias_bomb = format!(
        "[prefab.big]\n[[prefab.big.children]]\nname = \"ch\"\n[prefab.big.children.components.health]\ntag = \"{big_str}\"\n"
    );
    for i in 0..600 {
        child_alias_bomb.push_str(&format!("[prefab.p{i:04}]\nextends = \"big\"\n"));
    }
    assert_eq!(
        parse_scene_str("child_alias_bomb.toml", &child_alias_bomb)
            .unwrap_err()
            .code,
        "E-SCENE"
    );

    // 2. P1 #4: Deep TOML table merge exceeding MAX_JSON_DEPTH fails cleanly with E-SCENE
    let mut base_deep = String::from("[[entity]]\nname = \"e\"\n[entity.components.c]\n");
    let mut leaf_deep =
        String::from("extends = \"base.toml\"\n[[entity]]\nname = \"e\"\n[entity.components.c]\n");
    let depth_over = MAX_JSON_DEPTH + 4;
    let mut path_keys = String::new();
    for i in 0..depth_over {
        if i > 0 {
            path_keys.push('.');
        }
        path_keys.push_str(&format!("k{i}"));
    }
    base_deep.push_str(&format!("{path_keys}.a = 1\n"));
    leaf_deep.push_str(&format!("{path_keys}.b = 2\n"));
    let deep_err = load_scene_with(
        "leaf.toml",
        |_, rel| Ok(rel.to_owned()),
        |id| match id {
            "base.toml" => Ok(base_deep.clone()),
            "leaf.toml" => Ok(leaf_deep.clone()),
            _ => Err(Error::new("E-IO", "missing")),
        },
    )
    .unwrap_err();
    assert_eq!(deep_err.code, "E-SCENE");

    // 3. P1 #4: O(N log N) merge of 2,000 named entities patches cleanly and fast
    let mut big_base = String::new();
    let mut big_leaf = String::from("extends = \"base.toml\"\n");
    for i in 0..2000 {
        big_base.push_str(&format!(
            "[[entity]]\nname = \"e{i}\"\n[entity.components.health]\nhp = 10.0\n"
        ));
        big_leaf.push_str(&format!(
            "[[entity]]\nname = \"e{i}\"\n[entity.components.health]\nhp = 90.0\n"
        ));
    }
    let merged_2k = load_scene_with(
        "leaf.toml",
        |_, rel| Ok(rel.to_owned()),
        |id| match id {
            "base.toml" => Ok(big_base.clone()),
            "leaf.toml" => Ok(big_leaf.clone()),
            _ => Err(Error::new("E-IO", "missing")),
        },
    )
    .unwrap();
    assert_eq!(merged_2k.entities.len(), 2000);
    assert_eq!(
        merged_2k.entities[1999].components["health"]["hp"],
        json!(90.0)
    );

    // 4. Merged parent conflict (base explicit [components.parent] + overlay `parent = "..."`)
    let conflict_err = load_scene_with(
        "leaf.toml",
        |_, rel| Ok(rel.to_owned()),
        |id| match id {
            "base.toml" => Ok(
                "[[entity]]\nname = \"r\"\n[[entity]]\nname = \"c\"\n[entity.components.parent]\nentity = { ref = \"r\" }\n"
                    .to_owned(),
            ),
            "leaf.toml" => Ok("extends = \"base.toml\"\n[[entity]]\nname = \"c\"\nparent = \"r\"\n".to_owned()),
            _ => Err(Error::new("E-IO", "missing")),
        },
    )
    .unwrap_err();
    assert_eq!(conflict_err.code, "E-SCENE");

    // 5. MAX_PREFAB_DEPTH and MAX_CHILD_DEPTH caps
    let mut deep_pf = String::new();
    for i in 0..=(MAX_PREFAB_DEPTH + 1) {
        if i == 0 {
            deep_pf.push_str("[prefab.p0]\n");
        } else {
            deep_pf.push_str(&format!("[prefab.p{i}]\nextends = \"p{}\"\n", i - 1));
        }
    }
    assert_eq!(
        parse_scene_str("deep_pf.toml", &deep_pf).unwrap_err().code,
        "E-SCENE"
    );

    let mut deep_ch = String::from("[[entity]]\nname = \"root\"\n");
    let mut prefix = String::from("entity");
    for i in 0..=(MAX_CHILD_DEPTH + 1) {
        prefix.push_str(".children");
        deep_ch.push_str(&format!("[[{prefix}]]\nname = \"c{i}\"\n"));
    }
    assert_eq!(
        parse_scene_str("deep_ch.toml", &deep_ch).unwrap_err().code,
        "E-SCENE"
    );

    // 6. load_scene_with cycle, depth, and MAX_SCENE_FILE_BYTES limits
    assert_eq!(
        load_scene_with(
            "a.toml",
            |_, rel| Ok(rel.to_owned()),
            |id| match id {
                "a.toml" => Ok("extends = \"b.toml\"\n".into()),
                "b.toml" => Ok("extends = \"a.toml\"\n".into()),
                _ => Err(Error::new("E-IO", "missing")),
            },
        )
        .unwrap_err()
        .code,
        "E-SCENE"
    );
    assert_eq!(
        load_scene_with(
            "d0",
            |cur, _| {
                let n: usize = cur[1..].parse().unwrap();
                Ok(format!("d{}", n + 1))
            },
            |cur| {
                let n: usize = cur[1..].parse().unwrap();
                if n > MAX_SCENE_DEPTH + 2 {
                    Ok("name = \"end\"\n".into())
                } else {
                    Ok("extends = \"next\"\n".into())
                }
            },
        )
        .unwrap_err()
        .code,
        "E-SCENE"
    );
    assert_eq!(
        load_scene_with(
            "huge",
            |_, _| unreachable!(),
            |_| Ok(" ".repeat(MAX_SCENE_FILE_BYTES as usize + 1)),
        )
        .unwrap_err()
        .code,
        "E-SCENE"
    );

    // 7. P1 #1: validate_relative_scene_path rejects backslashes, NUL, root, and Windows drive prefixes
    for bad in [
        "",
        "   ",
        " base.toml",
        "base.toml ",
        "sub\\base.toml",
        "\\Windows\\base.toml",
        "/etc/passwd",
        "C:base.toml",
        "C:/base.toml",
        "bad\0.toml",
    ] {
        assert_eq!(
            validate_relative_scene_path(bad, "test").unwrap_err().code,
            "E-SCENE",
            "expected E-SCENE for `{bad:?}`"
        );
    }
    assert!(validate_relative_scene_path("../scenes/base.toml", "test").is_ok());
}

#[test]
fn loader_rejects_extends_cycles_depth_caps_and_symlinks() {
    let dir = TempDir::new("loader_guards");

    // 1. Canonical extends cycle (a -> b -> ./sub/../a)
    fs::create_dir_all(dir.0.join("sub")).unwrap();
    fs::write(dir.0.join("a.toml"), "extends = \"b.toml\"\n").unwrap();
    fs::write(dir.0.join("b.toml"), "extends = \"sub/../a.toml\"\n").unwrap();
    assert_eq!(
        load_scene(&dir.0.join("a.toml")).unwrap_err().code,
        "E-SCENE"
    );

    // 2. MAX_SCENE_DEPTH exceeded (18 files = 17 extends hops > 16)
    for idx in 0..18 {
        let content = if idx == 0 {
            "name = \"root\"\n".to_owned()
        } else {
            format!("extends = \"d{}.toml\"\n", idx - 1)
        };
        fs::write(dir.0.join(format!("d{idx}.toml")), content).unwrap();
    }
    assert_eq!(
        load_scene(&dir.0.join("d17.toml")).unwrap_err().code,
        "E-SCENE"
    );
    // Depth 16 hops (d16 -> ... -> d0) succeeds
    assert!(load_scene(&dir.0.join("d16.toml")).is_ok());

    // 3. Non-regular file (directory), backslash extends, and > MAX_SCENE_FILE_BYTES rejected
    assert_eq!(load_scene(&dir.0.join("sub")).unwrap_err().code, "E-SCENE");
    let bs_scene = dir.0.join("backslash.toml");
    fs::write(&bs_scene, "extends = \"sub\\\\a.toml\"\n").unwrap();
    assert_eq!(load_scene(&bs_scene).unwrap_err().code, "E-SCENE");

    let oversized = dir.0.join("oversized.toml");
    {
        let f = fs::File::create(&oversized).unwrap();
        f.set_len(MAX_SCENE_FILE_BYTES + 1).unwrap();
    }
    assert_eq!(load_scene(&oversized).unwrap_err().code, "E-SCENE");

    // 4. Symlink file AND intermediate symlink directory rejected (Unix)
    #[cfg(unix)]
    {
        let real = dir.0.join("real.toml");
        let link = dir.0.join("link.toml");
        fs::write(&real, "name = \"real\"\n").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(load_scene(&link).unwrap_err().code, "E-SCENE");

        // Symlink referenced via extends also rejected
        let parent_link = dir.0.join("uses_link.toml");
        fs::write(&parent_link, "extends = \"link.toml\"\n").unwrap();
        assert_eq!(load_scene(&parent_link).unwrap_err().code, "E-SCENE");

        // Intermediate symlink directory in extends rejected
        let outside = TempDir::new("outside_symdir");
        fs::write(outside.0.join("base.toml"), "name = \"outside\"\n").unwrap();
        let symdir = dir.0.join("symdir");
        std::os::unix::fs::symlink(&outside.0, &symdir).unwrap();
        let via_symdir = dir.0.join("via_symdir.toml");
        fs::write(&via_symdir, "extends = \"symdir/base.toml\"\n").unwrap();
        assert_eq!(load_scene(&via_symdir).unwrap_err().code, "E-SCENE");
    }

    // 5. validate_scene rejects unknown literal dead Entity in explicit Parent
    let app = make_app();
    let world = app.world().unwrap();
    let sc = parse_scene_str(
        "dead_parent.toml",
        "[[entity]]\n[entity.components.parent]\nentity = [99, 1]\n",
    )
    .unwrap();
    assert_eq!(validate_scene(&sc, &world).unwrap_err().code, "E-SCENE");
}

mod diamond_dag_fixture {
    use scrim_core::{Entity, reflect};

    reflect! {
        pub struct D0 {
            pub target: Option<Entity> = None,
            pub code: u32 = 0,
        }
    }

    macro_rules! def_diamond_level {
        ($name:ident, $child:ident) => {
            reflect! {
                pub struct $name {
                    pub left: Vec<$child> = Vec::new(),
                    pub right: Vec<$child> = Vec::new(),
                }
            }
        };
    }

    def_diamond_level!(D1, D0);
    def_diamond_level!(D2, D1);
    def_diamond_level!(D3, D2);
    def_diamond_level!(D4, D3);
    def_diamond_level!(D5, D4);
    def_diamond_level!(D6, D5);
    def_diamond_level!(D7, D6);
    def_diamond_level!(D8, D7);
    def_diamond_level!(D9, D8);
    def_diamond_level!(D10, D9);
    def_diamond_level!(D11, D10);
    def_diamond_level!(D12, D11);
    def_diamond_level!(D13, D12);
    def_diamond_level!(D14, D13);
    def_diamond_level!(D15, D14);
    def_diamond_level!(D16, D15);
    def_diamond_level!(D17, D16);
    def_diamond_level!(D18, D17);
    def_diamond_level!(D19, D18);
    def_diamond_level!(D20, D19);
    def_diamond_level!(D21, D20);
    def_diamond_level!(D22, D21);
    def_diamond_level!(D23, D22);
    def_diamond_level!(D24, D23);

    reflect! {
        pub struct DiamondRoot {
            pub top: Option<D24> = None,
            pub direct: Option<D4> = None,
        }
    }
}

mod rec_and_collision_fixture {
    use scrim_core::scrim_math::spatial::Xform as MathXform;
    use scrim_core::{Entity, reflect};

    reflect! {
        pub struct RecNode {
            pub label: String = String::new(),
            pub target: Option<Entity> = None,
            pub next: Vec<RecNode> = Vec::new(),
        }
    }

    reflect! {
        pub struct MutA {
            pub link: Option<Entity> = None,
            pub bs: Vec<MutB> = Vec::new(),
        }
    }

    reflect! {
        pub struct MutB {
            pub peer: Option<Entity> = None,
            pub as_: Vec<MutA> = Vec::new(),
        }
    }

    pub mod alpha {
        use scrim_core::{Entity, reflect};
        reflect! {
            pub struct Payload {
                pub target: Option<Entity> = None,
            }
        }
    }

    pub mod beta {
        use scrim_core::reflect;
        reflect! {
            pub struct Payload {
                pub target: u32 = 0,
            }
        }
    }

    pub mod shadow {
        use scrim_core::{Entity, reflect};
        reflect! {
            pub struct Xform {
                pub target: Option<Entity> = None,
            }
        }
    }

    #[allow(non_camel_case_types)]
    pub mod empty_shadow {
        use scrim_core::reflect;
        reflect! {
            pub struct entity {}
        }
        reflect! {
            pub struct Xform {}
        }
    }

    pub mod bad_parent_opt {
        use scrim_core::{Entity, reflect};
        reflect! {
            pub struct Parent {
                pub entity: Option<Entity> = None,
            }
        }
    }

    pub mod bad_parent_empty {
        use super::empty_shadow;
        use scrim_core::reflect;
        reflect! {
            pub struct Parent {
                pub entity: empty_shadow::entity = empty_shadow::entity {},
            }
        }
    }

    reflect! {
        pub struct EmptyBox {}
    }

    reflect! {
        pub struct CollisionHolder {
            pub a: alpha::Payload = alpha::Payload::default(),
            pub b: beta::Payload = beta::Payload::default(),
            pub real_xf: MathXform = MathXform::IDENTITY,
            pub user_xf: shadow::Xform = shadow::Xform::default(),
            pub empty: EmptyBox = EmptyBox::default(),
            pub empty_entity: empty_shadow::entity = empty_shadow::entity {},
            pub opt_empty_entity: Option<empty_shadow::entity> = None,
            pub vec_empty_entity: Vec<empty_shadow::entity> = Vec::new(),
            pub arr_empty_entity: [empty_shadow::entity; 1] = [empty_shadow::entity {}],
            pub empty_xf: empty_shadow::Xform = empty_shadow::Xform {},
            pub arr_empty_xf: [empty_shadow::Xform; 1] = [empty_shadow::Xform {}],
            pub vec_real_xf: Vec<MathXform> = Vec::new(),
            pub arr_real_entity: [Entity; 1] = [Entity { index: 0, generation: 0 }],
            pub deep_rec: Option<Vec<[RecNode; 1]>> = None,
        }
    }
}

#[test]
fn lazy_field_schema_handles_diamond_dag_recursive_types_and_same_named_structs() {
    use diamond_dag_fixture::DiamondRoot;
    use rec_and_collision_fixture::{
        CollisionHolder, MutA, RecNode, bad_parent_empty, bad_parent_opt,
    };

    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<DiamondRoot>()
        .component::<RecNode>()
        .component::<MutA>()
        .component::<CollisionHolder>();

    // 1. 24-level diamond DAG (2^24 leaves if eagerly expanded!) validates & spawns instantaneously.
    {
        let mut world = app.world().unwrap();
        let sc = parse_scene_str(
            "diamond.toml",
            r#"
[[entity]]
name = "anchor"

[[entity]]
name = "holder"
[entity.components.diamond_root]
top = { left = [{ right = [] }] }
direct = { left = [{ right = [{ left = [{ right = [{ target = { ref = "anchor" }, code = 7 }] }] }] }] }
"#,
        )
        .unwrap();
        let spawned = spawn_scene(&sc, &mut world).unwrap();
        let anchor = spawned.by_name["anchor"];
        let holder = spawned.by_name["holder"];
        let root_col = world.column::<DiamondRoot>();
        let root = root_col.get(holder).unwrap();
        assert_eq!(root.top.as_ref().unwrap().left.len(), 1);
        let leaf = &root.direct.as_ref().unwrap().left[0].right[0].left[0].right[0];
        assert_eq!(leaf.target, Some(anchor));
        assert_eq!(leaf.code, 7);
        drop(root_col);

        // Negative: `{ ref = "anchor" }` on non-entity field `code: u32` inside diamond DAG rejected.
        let bad = parse_scene_str(
            "diamond_bad.toml",
            r#"
[[entity]]
name = "anchor"

[[entity]]
name = "holder"
[entity.components.diamond_root]
direct = { left = [{ right = [{ left = [{ right = [{ code = { ref = "anchor" } }] }] }] }] }
"#,
        )
        .unwrap();
        let err = validate_scene(&bad, &world).unwrap_err();
        assert_eq!(err.code, "E-SCENE");
        assert!(err.message.contains("got `u32`"), "unexpected: {err}");
    }

    // 2. Self-recursive `RecNode` resolves `{ ref = "..." }` at arbitrary depth & rejects non-entity fields.
    {
        let mut world = app.world().unwrap();
        let sc = parse_scene_str(
            "recursive.toml",
            r#"
[[entity]]
name = "a"

[[entity]]
name = "b"

[[entity]]
name = "tree"
[entity.components.rec_node]
label = "root"
target = { ref = "a" }
next = [
  { label = "d1", target = { ref = "b" }, next = [
    { label = "d2", target = { ref = "a" }, next = [
      { label = "d3", target = { ref = "b" } }
    ] }
  ] }
]
"#,
        )
        .unwrap();
        let spawned = spawn_scene(&sc, &mut world).unwrap();
        let a = spawned.by_name["a"];
        let b = spawned.by_name["b"];
        {
            let col = world.column::<RecNode>();
            let tree = col.get(spawned.by_name["tree"]).unwrap();
            assert_eq!(tree.target, Some(a));
            assert_eq!(tree.next[0].target, Some(b));
            assert_eq!(tree.next[0].next[0].target, Some(a));
            assert_eq!(tree.next[0].next[0].next[0].target, Some(b));
        }

        // Negative: `{ ref }` on `label: String` at depth 3 rejected with zero world mutations.
        let before = world.live_entities();
        let before_hash = world.canonical_hash();
        let bad = parse_scene_str(
            "recursive_bad.toml",
            r#"
[[entity]]
name = "a"

[[entity]]
name = "tree"
[entity.components.rec_node]
next = [{ next = [{ next = [{ label = { ref = "a" } }] }] }]
"#,
        )
        .unwrap();
        let err = spawn_scene(&bad, &mut world).unwrap_err();
        assert_eq!(err.code, "E-SCENE");
        assert!(err.message.contains("got `string`"), "unexpected: {err}");
        assert_eq!(world.live_entities(), before);
        assert_eq!(world.canonical_hash(), before_hash);

        // Negative: JSON exceeding `MAX_JSON_DEPTH` rejected cleanly in `probe_and_validate_refs`.
        let mut deep_val = json!({ "label": "leaf" });
        for _ in 0..=MAX_JSON_DEPTH {
            deep_val = json!({ "next": [deep_val] });
        }
        let mut comps = BTreeMap::new();
        comps.insert("rec_node".to_owned(), deep_val);
        let deep_scene = ResolvedScene {
            name: "deep_json".into(),
            doc: String::new(),
            sources: vec!["deep_json.toml".into()],
            prefabs: BTreeMap::new(),
            resources: BTreeMap::new(),
            entities: vec![ResolvedEntity {
                slot: 0,
                name: Some("tree".into()),
                prefab: None,
                parent_slot: None,
                components: comps,
            }],
            by_name: BTreeMap::from([("tree".to_owned(), 0)]),
            scene_hash: 0,
        };
        let err = validate_scene(&deep_scene, &world).unwrap_err();
        assert_eq!(err.code, "E-SCENE");
        assert!(
            err.message.contains("maximum nesting depth"),
            "unexpected: {err}"
        );
    }

    // 3. Mutually-recursive `MutA <-> MutB` resolves nested refs and rejects struct-level refs.
    {
        let mut world = app.world().unwrap();
        let sc = parse_scene_str(
            "mutual.toml",
            r#"
[[entity]]
name = "a"

[[entity]]
name = "b"

[[entity]]
name = "mut_holder"
[entity.components.mut_a]
link = { ref = "a" }
bs = [{ peer = { ref = "b" }, as_ = [{ link = { ref = "a" }, bs = [{ peer = { ref = "b" } }] }] }]
"#,
        )
        .unwrap();
        let spawned = spawn_scene(&sc, &mut world).unwrap();
        let a = spawned.by_name["a"];
        let b = spawned.by_name["b"];
        {
            let col = world.column::<MutA>();
            let ma = col.get(spawned.by_name["mut_holder"]).unwrap();
            assert_eq!(ma.link, Some(a));
            assert_eq!(ma.bs[0].peer, Some(b));
            assert_eq!(ma.bs[0].as_[0].link, Some(a));
            assert_eq!(ma.bs[0].as_[0].bs[0].peer, Some(b));
        }

        let bad = parse_scene_str(
            "mutual_bad.toml",
            r#"
[[entity]]
name = "a"

[[entity]]
name = "mut_holder"
[entity.components.mut_a]
bs = [{ as_ = [{ ref = "a" }] }]
"#,
        )
        .unwrap();
        let err = validate_scene(&bad, &world).unwrap_err();
        assert_eq!(err.code, "E-SCENE");
        assert!(err.message.contains("not a struct"), "unexpected: {err}");
    }

    // 4. Same-named structs in distinct modules (`alpha::Payload` vs `beta::Payload`),
    //    shadowed `shadow::Xform` vs `scrim_math::Xform`, empty `entity`/`Xform`/`EmptyBox`
    //    (bare and wrapped in `Option`/`Vec`/`[; 1]`), and `Option<Vec<[RecNode; 1]>>` never collide.
    {
        let mut world = app.world().unwrap();
        let sc = parse_scene_str(
            "collisions.toml",
            r#"
[[entity]]
name = "anchor"

[[entity]]
name = "holder"
[entity.components.collision_holder]
a = { target = { ref = "anchor" } }
b = { target = 42 }
user_xf = { target = { ref = "anchor" } }
empty = {}
empty_entity = {}
empty_xf = {}
arr_real_entity = [{ ref = "anchor" }]
deep_rec = [[{ label = "nested", target = { ref = "anchor" } }]]
"#,
        )
        .unwrap();
        let spawned = spawn_scene(&sc, &mut world).unwrap();
        let anchor = spawned.by_name["anchor"];
        {
            let col = world.column::<CollisionHolder>();
            let holder = col.get(spawned.by_name["holder"]).unwrap();
            assert_eq!(holder.a.target, Some(anchor));
            assert_eq!(holder.b.target, 42);
            assert_eq!(holder.user_xf.target, Some(anchor));
            assert_eq!(holder.arr_real_entity, [anchor]);
            assert_eq!(holder.deep_rec.as_ref().unwrap()[0][0].target, Some(anchor));
        }

        for (label, snippet, expected_substr) in [
            (
                "beta::Payload.target is u32",
                "b = { target = { ref = \"anchor\" } }",
                "got `u32`",
            ),
            (
                "real scrim_math::Xform direct ref",
                "real_xf = { ref = \"anchor\" }",
                "not a struct",
            ),
            (
                "real scrim_math::Xform.origin ref",
                "real_xf = { origin = { ref = \"anchor\" } }",
                "got `Vec3`",
            ),
            (
                "Vec<real scrim_math::Xform>.origin ref",
                "vec_real_xf = [{ origin = { ref = \"anchor\" } }]",
                "got `Vec3`",
            ),
            (
                "empty reflect! struct direct ref",
                "empty = { ref = \"anchor\" }",
                "got `EmptyBox`",
            ),
            (
                "empty reflect! struct unknown subfield ref",
                "empty = { ghost = { ref = \"anchor\" } }",
                "unknown or non-entity field",
            ),
            (
                "empty reflect! struct named `entity` direct ref",
                "empty_entity = { ref = \"anchor\" }",
                "got `entity`",
            ),
            (
                "Option<empty reflect! struct named `entity`> ref",
                "opt_empty_entity = { ref = \"anchor\" }",
                "got `entity`",
            ),
            (
                "Vec<empty reflect! struct named `entity`> ref",
                "vec_empty_entity = [{ ref = \"anchor\" }]",
                "got `entity`",
            ),
            (
                "[empty reflect! struct named `entity`; 1] ref",
                "arr_empty_entity = [{ ref = \"anchor\" }]",
                "got `entity`",
            ),
            (
                "empty reflect! struct named `Xform` direct ref",
                "empty_xf = { ref = \"anchor\" }",
                "got `Xform`",
            ),
            (
                "empty reflect! struct named `Xform` origin subfield ref",
                "empty_xf = { origin = { ref = \"anchor\" } }",
                "unknown or non-entity field",
            ),
            (
                "[empty reflect! struct named `Xform`; 1] origin subfield ref",
                "arr_empty_xf = [{ origin = { ref = \"anchor\" } }]",
                "unknown or non-entity field",
            ),
        ] {
            let bad = parse_scene_str(
                "collision_bad.toml",
                &format!(
                    "[[entity]]\nname = \"anchor\"\n[[entity]]\nname = \"holder\"\n[entity.components.collision_holder]\n{snippet}\n"
                ),
            )
            .unwrap();
            let err = validate_scene(&bad, &world).unwrap_err();
            assert_eq!(err.code, "E-SCENE", "{label}: {err}");
            assert!(
                err.message.contains(expected_substr),
                "{label}: expected `{expected_substr}`, got `{err}`"
            );
        }
    }

    // 5. `validate_parent_store_schema` rejects custom `parent` stores whose `entity` field
    //    is `Option<Entity>` or an empty `reflect! { pub struct entity {} }`.
    {
        let child_scene = parse_scene_str(
            "child_parent.toml",
            "[[entity]]\nname = \"root\"\n[[entity.children]]\nname = \"leaf\"\n",
        )
        .unwrap();

        let mut w_opt = World::new();
        w_opt
            .register_component::<bad_parent_opt::Parent>()
            .unwrap();
        let err_opt = validate_scene(&child_scene, &w_opt).unwrap_err();
        assert_eq!(err_opt.code, "E-SCENE");
        assert!(
            err_opt
                .message
                .contains("does not expose field `entity: Entity`"),
            "unexpected: {err_opt}"
        );

        let mut w_empty = World::new();
        w_empty
            .register_component::<bad_parent_empty::Parent>()
            .unwrap();
        let err_empty = validate_scene(&child_scene, &w_empty).unwrap_err();
        assert_eq!(err_empty.code, "E-SCENE");
        assert!(
            err_empty
                .message
                .contains("does not expose field `entity: Entity`"),
            "unexpected: {err_empty}"
        );
    }
}

#[test]
fn prefab_named_child_overrides_allow_finite_self_nesting_and_still_reject_cycles() {
    let app = make_app();

    // 1. Valid: caller instantiates `box` and overrides named child `slot` to also use `prefab = "box"`.
    {
        let sc = parse_scene_str(
            "nested_box.toml",
            r#"
[prefab.box]
[prefab.box.components.health]
hp = 50.0
tag = "box"
[[prefab.box.children]]
name = "slot"
[prefab.box.children.components.health]
hp = 20.0
tag = "slot"

[[entity]]
name = "outer"
prefab = "box"
[[entity.children]]
name = "slot"
prefab = "box"
[entity.children.components.health]
hp = 75.0
"#,
        )
        .unwrap();
        let mut world = app.world().unwrap();
        let spawned = spawn_scene(&sc, &mut world).unwrap();
        assert_eq!(sc.entities.len(), 3);
        let outer = spawned.by_name["outer"];
        let slot = spawned.by_name["outer/slot"];
        let inner_slot = spawned.by_name["outer/slot/slot"];
        let parents = world.column::<Parent>();
        assert_eq!(parents.get(slot).unwrap().entity, outer);
        assert_eq!(parents.get(inner_slot).unwrap().entity, slot);
        let healths = world.column::<Health>();
        assert_eq!(healths.get(outer).unwrap().hp, 50.0);
        assert_eq!(healths.get(slot).unwrap().hp, 75.0);
        assert_eq!(healths.get(slot).unwrap().tag, "slot");
        assert_eq!(healths.get(inner_slot).unwrap().hp, 20.0);
    }

    // 2. Valid: 3-level matryoshka (`outer(box) -> slot(box) -> slot(box)`),
    //    plus unnamed outer instance with self-nesting override and mixed extra child order.
    {
        let sc = parse_scene_str(
            "matryoshka.toml",
            r#"
[prefab.box]
[[prefab.box.children]]
name = "slot"

[[entity]]
name = "outer"
prefab = "box"
[[entity.children]]
name = "slot"
prefab = "box"
[[entity.children.children]]
name = "slot"
prefab = "box"
[[entity.children]]
name = "extra_after"

[[entity]]
prefab = "box"
[[entity.children]]
name = "slot"
prefab = "box"
"#,
        )
        .unwrap();
        let names: Vec<Option<&str>> = sc.entities.iter().map(|e| e.name.as_deref()).collect();
        assert_eq!(
            names,
            vec![
                Some("outer"),
                Some("outer/slot"),
                Some("outer/slot/slot"),
                Some("outer/slot/slot/slot"),
                Some("extra_after"),
                None,
                None,
                None,
            ]
        );
    }

    // 3. Valid: 2-level caller override through intermediate prefab (`outer_p -> mid(mid_p) -> slot(outer_p)`).
    {
        let sc = parse_scene_str(
            "two_level_override.toml",
            r#"
[prefab.outer_p]
[[prefab.outer_p.children]]
name = "mid"
prefab = "mid_p"

[prefab.mid_p]
[[prefab.mid_p.children]]
name = "slot"

[[entity]]
name = "root"
prefab = "outer_p"
[[entity.children]]
name = "mid"
[[entity.children.children]]
name = "slot"
prefab = "outer_p"
"#,
        )
        .unwrap();
        let names: Vec<&str> = sc
            .entities
            .iter()
            .map(|e| e.name.as_deref().unwrap())
            .collect();
        assert_eq!(
            names,
            vec![
                "root",
                "root/mid",
                "root/mid/slot",
                "root/mid/slot/mid",
                "root/mid/slot/mid/slot",
            ]
        );
    }

    // 4. Valid: another prefab `wrapper` uses `box` and overrides `box`'s `slot` to `box`.
    {
        let sc = parse_scene_str(
            "wrapper_box.toml",
            r#"
[prefab.box]
[[prefab.box.children]]
name = "slot"

[prefab.wrapper]
[[prefab.wrapper.children]]
name = "b1"
prefab = "box"
[[prefab.wrapper.children.children]]
name = "slot"
prefab = "box"

[[entity]]
name = "root"
prefab = "wrapper"
"#,
        )
        .unwrap();
        let names: Vec<&str> = sc
            .entities
            .iter()
            .map(|e| e.name.as_deref().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["root", "root/b1", "root/b1/slot", "root/b1/slot/slot"]
        );
    }

    // 5. Valid: caller replaces a cyclic child's `prefab` with a finite leaf prefab.
    {
        let sc = parse_scene_str(
            "caller_breaks_cycle.toml",
            r#"
[prefab.leaf]
[prefab.leaf.components.health]
hp = 99.0

[prefab.cyclic_slot]
[[prefab.cyclic_slot.children]]
name = "slot"
prefab = "cyclic_slot"

[[entity]]
name = "root"
prefab = "cyclic_slot"
[[entity.children]]
name = "slot"
prefab = "leaf"
"#,
        )
        .unwrap();
        assert_eq!(sc.entities.len(), 2);
        assert_eq!(sc.entities[1].prefab.as_deref(), Some("leaf"));
    }

    // 6. Negative: genuine prefab cycles MUST still fail immediately with cycle errors,
    //    even when the caller attaches component-only, children-only, or self-prefab overrides,
    //    or when a prefab defines an indirect override cycle or inherits a cycle via `extends`.
    let cycle_cases = [
        (
            "direct body cycle with component-only caller override",
            r#"
[prefab.self_loop]
[[prefab.self_loop.children]]
name = "slot"
prefab = "self_loop"

[[entity]]
name = "root"
prefab = "self_loop"
[[entity.children]]
name = "slot"
[entity.children.components.health]
hp = 10.0
"#,
            "self_loop",
        ),
        (
            "direct body cycle with children-only caller override",
            r#"
[prefab.self_loop]
[[prefab.self_loop.children]]
name = "slot"
prefab = "self_loop"

[[entity]]
name = "root"
prefab = "self_loop"
[[entity.children]]
name = "slot"
[[entity.children.children]]
name = "innocent"
"#,
            "self_loop",
        ),
        (
            "direct body cycle with caller re-specifying same cyclic prefab",
            r#"
[prefab.self_loop]
[[prefab.self_loop.children]]
name = "slot"
prefab = "self_loop"

[[entity]]
name = "root"
prefab = "self_loop"
[[entity.children]]
name = "slot"
prefab = "self_loop"
"#,
            "self_loop",
        ),
        (
            "mutual body cycle with children-only caller override",
            r#"
[prefab.cyc_a]
[[prefab.cyc_a.children]]
name = "mid"
prefab = "cyc_b"

[prefab.cyc_b]
[[prefab.cyc_b.children]]
name = "boom"
prefab = "cyc_a"

[[entity]]
name = "root"
prefab = "cyc_a"
[[entity.children]]
name = "mid"
[[entity.children.children]]
name = "extra"
"#,
            "cyc_a",
        ),
        (
            "indirect prefab-defined override cycle (bad_outer -> box -> slot = bad_outer)",
            r#"
[prefab.box]
[[prefab.box.children]]
name = "slot"

[prefab.bad_outer]
[[prefab.bad_outer.children]]
name = "holder"
prefab = "box"
[[prefab.bad_outer.children.children]]
name = "slot"
prefab = "bad_outer"

[[entity]]
name = "root"
prefab = "bad_outer"
"#,
            "bad_outer",
        ),
        (
            "cycle inherited via prefab extends",
            r#"
[prefab.ext_base]
[[prefab.ext_base.children]]
name = "loop"
prefab = "ext_child"

[prefab.ext_child]
extends = "ext_base"

[[entity]]
name = "root"
prefab = "ext_child"
"#,
            "ext_child",
        ),
    ];

    for (label, toml_src, expected_prefab) in cycle_cases {
        let err = parse_scene_str("cycle.toml", toml_src).unwrap_err();
        assert_eq!(err.code, "E-SCENE", "{label}: {err}");
        assert!(
            err.message.contains("recursive prefab instantiation cycle")
                && err.message.contains(expected_prefab),
            "{label}: expected cycle mentioning `{expected_prefab}`, got `{err}`"
        );
    }

    // 7. DoS guard: 16-level binary prefab tree with 50 KiB prefab names (< 3 MiB TOML) must fail
    //    fast against `MAX_SCENE_EXPANDED_BYTES` without churning memory in `PrefabScope` or `drafts`.
    {
        let mut toml = String::new();
        let names: Vec<String> = (0..16)
            .map(|i| format!("p{i:02}_{}", "x".repeat(50_000)))
            .collect();
        for i in 0..16 {
            toml.push_str(&format!("[prefab.{}]\n", names[i]));
            if i + 1 < 16 {
                toml.push_str(&format!(
                    "children = [{{ prefab = \"{}\" }}, {{ prefab = \"{}\" }}]\n",
                    names[i + 1],
                    names[i + 1]
                ));
            }
        }
        toml.push_str(&format!("[[entity]]\nprefab = \"{}\"\n", names[0]));
        assert!(
            toml.len() < 3 * 1024 * 1024,
            "fixture TOML unexpectedly large: {}",
            toml.len()
        );
        let err = parse_scene_str("large_prefab_names.toml", &toml).unwrap_err();
        assert_eq!(err.code, "E-SCENE");
        assert!(
            err.message.contains("MAX_SCENE_EXPANDED_BYTES"),
            "expected expanded-bytes cap, got: {err}"
        );
    }

    // 8. Ordering: a recursive prefab with `approx_bytes > 16 MiB` must still report a cycle
    //    error rather than failing first on `MAX_SCENE_EXPANDED_BYTES`.
    {
        let blob = "a".repeat(4_500_000);
        let f0 = format!("[prefab.big.components.c0]\nv = \"{blob}\"\n");
        let f1 = format!("extends = \"b0.toml\"\n[prefab.big.components.c1]\nv = \"{blob}\"\n");
        let f2 = format!("extends = \"b1.toml\"\n[prefab.big.components.c2]\nv = \"{blob}\"\n");
        let f3 = format!(
            "extends = \"b2.toml\"\n[prefab.big.components.c3]\nv = \"{blob}\"\n[[prefab.big.children]]\nname = \"slot\"\nprefab = \"big\"\n[[entity]]\nname = \"root\"\nprefab = \"big\"\n"
        );
        let err = load_scene_with(
            "b3.toml",
            |_, rel| Ok(rel.to_owned()),
            |p| match p {
                "b0.toml" => Ok(f0.clone()),
                "b1.toml" => Ok(f1.clone()),
                "b2.toml" => Ok(f2.clone()),
                "b3.toml" => Ok(f3.clone()),
                other => Err(scrim_core::Error::new(
                    "E-SCENE",
                    format!("missing {other}"),
                )),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "E-SCENE");
        assert!(
            err.message.contains("recursive prefab instantiation cycle")
                && err.message.contains("big"),
            "expected cycle error before byte cap, got: {err}"
        );
    }
}
