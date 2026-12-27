//! Comprehensive integration and adversarial tests for `scrim_core::scene`
//! (declarative TOML scenes/prefabs, inheritance, nested children, symbolic `{ ref = "..." }`
//! links, 2-pass atomic validation, symlink/cycle/depth/DoS safety, and determinism/snapshot parity).

use scrim_core::glam::{Vec2, Vec3};
use scrim_core::{
    App, Config, Ctx, Entity, Error, GlobalTransform, Name, Parent, Time, Transform,
    describe_scene_json, drive_at, load_scene, load_scene_with, parse_scene_str, reflect,
    spawn_scene, validate_scene,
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

    // 3. Dangling { ref = "missing" }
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

    // 4. Symbolic { ref = ... } inside non-entity fields: String, Vec2, [u32; 2], and [resources]
    assert_atomic_err(
        r#"
[[entity]]
name = "a"
[entity.components.health]
tag = { ref = "a" }
"#,
        "E-SCENE",
        "ref in String",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "a"
[entity.components.nested_ref]
offset2 = { ref = "a" }
"#,
        "E-SCENE",
        "ref in Vec2",
    );
    assert_atomic_err(
        r#"
[[entity]]
name = "a"
[entity.components.nested_ref]
coords = { ref = "a" }
"#,
        "E-SCENE",
        "ref in [u32; 2]",
    );
    assert_atomic_err(
        "[resources.time]\nscale = { ref = \"a\" }\n[[entity]]\nname = \"a\"\n",
        "E-SCENE",
        "ref in resources",
    );

    // 5. Duplicate entity name, unknown prefab, parent + explicit components.parent conflict
    assert_atomic_err(
        "[[entity]]\nname = \"dup\"\n[[entity]]\nname = \"dup\"\n",
        "E-SCENE",
        "duplicate name",
    );
    assert_atomic_err(
        "[[entity]]\nprefab = \"ghost\"\n",
        "E-SCENE",
        "unknown prefab",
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

    // 6. Prefab extends cycle & recursive prefab children cycle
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

    // 7. Parent cycles (both shorthand and explicit { ref }) + Transform child missing parent Transform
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

    // 8. Non-finite float & TOML datetime rejected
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

    // 9. Out-of-range component value after a valid entity returns E-RANGE with ZERO partial entities!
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

    // 10. Out-of-range resource value returns E-RANGE with ZERO world mutation
    assert_atomic_err(
        "[resources.game_params]\nwave = 999\n",
        "E-RANGE",
        "out-of-range resource",
    );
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

    // 3. Symlink file rejected (Unix)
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
    }

    // 4. validate_scene rejects unknown literal dead Entity in explicit Parent
    let app = make_app();
    let world = app.world().unwrap();
    let sc = parse_scene_str(
        "dead_parent.toml",
        "[[entity]]\n[entity.components.parent]\nentity = [99, 1]\n",
    )
    .unwrap();
    assert_eq!(validate_scene(&sc, &world).unwrap_err().code, "E-SCENE");
}
