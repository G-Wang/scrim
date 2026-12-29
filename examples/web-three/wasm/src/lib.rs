//! Standalone `wasm32-unknown-unknown` `cdylib` + native `rlib` bridge for
//! Scrim's lightweight Three.js `Frame` viewer (`examples/web-three`).
//!
//! # Architectural Guarantees
//! - Runs deterministic `scrim-core::Sim` + `scrim-render::Frame` (CPU-only,
//!   `default-features = false`, zero GPU/window/JS/bundler dependencies).
//! - Zero host imports in the compiled `.wasm` (`WebAssembly.instantiate(bytes, {})`).
//! - Transfers `Frame.textures` RGBA8 pixels and custom meshes as raw binary
//!   views out of linear memory instead of bloating JSON, and encodes all `u64`
//!   keys/IDs as decimal strings to avoid IEEE-754 `2^53` precision loss in JS.
//! - Maintains an authoritative `master_entries` replay log separate from
//!   `Sim::restore` snapshots so backward/forward timeline scrubbing never loses
//!   inputs and exported `InputRecord`s replay bit-for-bit on native `scrim replay`.

#![deny(unsafe_code)]

use scrim_core::glam::{Vec2, Vec3};
use scrim_core::{
    App, Command, Config, Ctx, Error, InputEntry, InputEvent, InputRecord, Overrides, Plugin, Sim,
    Value, reflect,
};
use scrim_math::{dmath, spatial};
use scrim_render::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, MeshData, PointLight,
    Primitive, TextureData, Vertex,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, json};
use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

/// Default simulation tick rate for the browser courtyard demo (`60 Hz`).
pub const DEFAULT_TICK_HZ: u32 = 60;
/// Maximum ticks accepted in a single `Session::step` call.
pub const MAX_STEP_TICKS: u32 = 10_000;
/// Maximum tick target accepted by `Session::seek`.
pub const MAX_SEEK_TICK: u64 = 1_000_000;
/// Snapshot cadence for fast backward/forward timeline seeking.
pub const KEYFRAME_INTERVAL: u64 = 30;
/// Maximum cached snapshots per session (older non-zero keyframes are pruned).
pub const MAX_KEYFRAMES: usize = 256;
/// Maximum entries accepted when loading or recording an `InputRecord`.
pub const MAX_RECORD_ENTRIES: usize = 100_000;
/// Stable texture key for the opaque procedural chassis chevron texture.
pub const TEX_CHASSIS_KEY: u64 = 101;
/// Stable texture key for the translucent procedural glowing beacon decal texture.
pub const TEX_DECAL_KEY: u64 = 202;
/// Non-aliasing base instance ID for rover entities (`ROVER_ID_BASE + entity.index`).
const ROVER_ID_BASE: u64 = 1_000_000;
/// Non-aliasing base instance ID for beacon orb entities (`ORB_ID_BASE + entity.index`).
const ORB_ID_BASE: u64 = 2_000_000;

/// 4-byte ASCII magic identifying a versioned little-endian Scrim typed instance stream (`"SCRI"`).
pub const INSTANCE_STREAM_MAGIC: [u8; 4] = *b"SCRI";
/// Current binary layout version for `wasm_frame_typed_json` / `wasm_instances_bin_*`.
pub const INSTANCE_STREAM_VERSION: u32 = 1;
/// Fixed header size in bytes (8-byte aligned: magic, version, count, stride, 3 dict counts, flags).
pub const INSTANCE_STREAM_HEADER_BYTES: usize = 32;
/// Fixed per-instance record stride in bytes (8-byte & 16-byte aligned).
pub const INSTANCE_STREAM_RECORD_STRIDE: usize = 128;
/// Sentinel value (`0xFFFF_FFFF`) indicating `None` for optional `u32` fields (`entity_index`, `base_color_tex_idx`).
pub const INSTANCE_STREAM_NONE_U32: u32 = u32::MAX;
/// Per-instance flags bit 0: `Instance::cast_shadow`.
pub const INSTANCE_FLAG_CAST_SHADOW: u32 = 1 << 0;

reflect! {
    /// Deterministic courtyard rover entity driven by keyboard/button actions or commands.
    pub struct Rover {
        pub pos: Vec3 ["m"] [-100.0..=100.0] = Vec3::ZERO,
        pub yaw: f32 ["rad"] [-1000.0..=1000.0] = 0.0,
        pub speed: f32 ["m/s"] [-20.0..=20.0] = 0.0,
        pub boost_s: f32 ["s"] [0.0..=10.0] = 0.0,
    }
}

reflect! {
    /// Deterministic orbiting beacon orb entity.
    pub struct BeaconOrb {
        pub angle: f32 ["rad"] [-1000.0..=1000.0] = 0.0,
        pub radius: f32 ["m"] [0.5..=20.0] = 4.5,
        pub height: f32 ["m"] [0.5..=10.0] = 2.0,
        pub phase: f32 ["rad"] [-10.0..=10.0] = 0.0,
    }
}

reflect! {
    /// Global arena counters and pulse telemetry.
    pub struct Arena {
        pub pulse_energy: f32 [0.0..=10.0] = 0.0,
        pub pulses_fired: u32 = 0,
        pub distance_m: f32 ["m"] [0.0..=1_000_000.0] = 0.0,
    }
}

reflect! {
    /// Typed reflected command firing an energy pulse across the courtyard beacon.
    pub struct PulseCmd {
        pub strength: f32 [0.1..=5.0] = 1.5,
    }
}

fn demo_init(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let r0 = ctx.spawn()?;
    ctx.insert(
        r0,
        Rover {
            pos: Vec3::new(-3.2, 0.4, 2.2),
            yaw: 0.35,
            speed: 0.0,
            boost_s: 0.0,
        },
    )?;

    let r1 = ctx.spawn()?;
    ctx.insert(
        r1,
        Rover {
            pos: Vec3::new(3.4, 0.4, -2.0),
            yaw: -2.4,
            speed: 0.0,
            boost_s: 0.0,
        },
    )?;

    for i in 0..3u32 {
        let orb = ctx.spawn()?;
        let phase = (i as f32) * (TAU / 3.0);
        ctx.insert(
            orb,
            BeaconOrb {
                angle: phase,
                radius: 4.4,
                height: 2.2 + (i as f32) * 0.25,
                phase,
            },
        )?;
    }
    Ok(())
}

fn demo_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let fwd = dmath::clamp(ctx.action("forward"), -1.0, 1.0);
    let turn = dmath::clamp(ctx.action("turn"), -1.0, 1.0);
    let boost_act = ctx.action("boost") > 0.5;

    let mut pulse_add = 0.0_f32;
    let mut pulse_count = 0u32;
    for rec in ctx.commands::<PulseCmd>()? {
        pulse_add = dmath::clamp(pulse_add + rec.command.strength, 0.0, 10.0);
        pulse_count = pulse_count.saturating_add(1);
    }

    let mut arena = ctx.res_mut::<Arena>()?;
    if pulse_count > 0 {
        arena.pulse_energy = dmath::clamp(arena.pulse_energy + pulse_add, 0.0, 10.0);
        arena.pulses_fired = arena.pulses_fired.saturating_add(pulse_count);
    }
    if dt > 0.0 {
        arena.pulse_energy = dmath::max(0.0, arena.pulse_energy - 1.2 * dt);
    }
    let pulse_boost = arena.pulse_energy * 0.25;
    drop(arena);

    let mut dist_delta = 0.0_f32;
    if dt > 0.0 {
        let mut rovers = ctx.write::<Rover>()?;
        for (idx, (_e, mut r)) in rovers.iter_mut().enumerate() {
            let (steer, throttle) = if idx == 0 {
                let b = if boost_act { 1.0_f32 } else { 0.0_f32 };
                r.boost_s = dmath::clamp(r.boost_s + (b * 2.0 - 0.8) * dt, 0.0, 5.0);
                let auto_fwd = if fwd.abs() > 0.01 { fwd } else { 0.35 };
                let auto_turn = if turn.abs() > 0.01 { turn } else { 0.22 };
                (auto_turn, auto_fwd)
            } else {
                // Autonomous patrol rover orbiting cleanly in the opposite sense.
                (-0.32_f32, 0.42_f32)
            };

            r.yaw = spatial::wrap(r.yaw + steer * 1.45 * dt, -PI, PI);
            let max_speed = 4.0 + (if r.boost_s > 0.05 { 2.5 } else { 0.0 }) + pulse_boost;
            let target_speed = throttle * max_speed;
            r.speed = spatial::move_toward(r.speed, target_speed, 8.0 * dt);

            let (sy, cy) = dmath::sin_cos(r.yaw);
            let step_x = sy * r.speed * dt;
            let step_z = cy * r.speed * dt;
            r.pos.x = dmath::clamp(r.pos.x + step_x, -11.5, 11.5);
            r.pos.z = dmath::clamp(r.pos.z + step_z, -11.5, 11.5);
            r.pos.y = 0.4;

            // Keep clear of the central beacon pillar (radius 1.45 m).
            let dist_center = dmath::hypot(r.pos.x, r.pos.z);
            if dist_center < 1.65 && dist_center > 1e-4 {
                let push = 1.65 / dist_center;
                r.pos.x *= push;
                r.pos.z *= push;
            }
            if idx == 0 {
                dist_delta += dmath::hypot(step_x, step_z);
            }
        }
        drop(rovers);

        let mut orbs = ctx.write::<BeaconOrb>()?;
        for (_e, mut o) in orbs.iter_mut() {
            o.angle = spatial::wrap(o.angle + (0.85 + pulse_boost * 0.4) * dt, -PI, PI);
        }
        drop(orbs);

        let mut arena = ctx.res_mut::<Arena>()?;
        arena.distance_m = dmath::clamp(arena.distance_m + dist_delta, 0.0, 1_000_000.0);
    }

    Ok(())
}

fn build_demo_plugin(app: &mut App) {
    app.component::<Rover>()
        .component::<BeaconOrb>()
        .resource(Arena::default())
        .action("forward", "Rover throttle (-1..1)")
        .action("turn", "Rover steering (-1..1)")
        .action("boost", "Hold (>0.5) for speed boost")
        .command::<PulseCmd>("Emit an energy pulse from the central beacon");
    app.system("demo::init", demo_init)
        .writes::<Rover>()
        .writes::<BeaconOrb>();
    app.system("demo::step", demo_step)
        .writes::<Rover>()
        .writes::<BeaconOrb>()
        .writes::<Arena>();
    app.schedule(
        r#"
        startup = ["demo::init"]
        [[tick]]
        name = "demo::step"
        "#,
    )
    .expect("built-in demo schedule is valid");
}

static DEMO_PLUGIN: Plugin = Plugin {
    name: "web_three_demo",
    doc: "Self-contained deterministic 3D courtyard simulation for the Three.js Frame viewer",
    build: build_demo_plugin,
    methods: &[],
    assertions: &[],
};

/// Constructs the deterministic [`App`] for the browser demo at `tick_hz`.
pub fn build_demo_app(tick_hz: u32) -> Result<App, Error> {
    if tick_hz == 0 || tick_hz > 1000 {
        return Err(Error::path(format!(
            "tick_hz = {tick_hz} out of range (allowed: 1..=1000)"
        )));
    }
    let mut app = App::new();
    app.tick_hz = tick_hz;
    app.plugin(&DEMO_PLUGIN);
    Ok(app)
}

fn make_chassis_texture() -> Result<TextureData, Error> {
    let w = 32u32;
    let h = 32u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let border = x < 2 || y < 2 || x >= w - 2 || y >= h - 2;
            let stripe = ((x + y) / 4) % 2 == 0;
            let (r, g, b) = if border {
                (235u8, 178u8, 52u8)
            } else if stripe {
                (68u8, 132u8, 214u8)
            } else {
                (44u8, 86u8, 148u8)
            };
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    TextureData::from_rgba_srgb(w, h, rgba)
}

fn make_decal_texture() -> Result<TextureData, Error> {
    let w = 32u32;
    let h = 32u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32) - 15.5;
            let dy = (y as f32) - 15.5;
            let dist = dmath::hypot(dx, dy);
            // Crisp translucent badge ring + center chevron (row 0 = bottom V=0).
            if dist > 14.5 {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            } else if dist > 11.5 {
                rgba.extend_from_slice(&[72, 232, 255, 220]);
            } else if y > 10 && y < 22 && dx.abs() < (22.0 - (y as f32)) * 0.6 {
                rgba.extend_from_slice(&[255, 240, 140, 235]);
            } else {
                rgba.extend_from_slice(&[18, 42, 68, 130]);
            }
        }
    }
    TextureData::from_rgba_srgb(w, h, rgba)
}

fn make_beacon_pyramid_mesh() -> MeshData {
    // 4-sided pyramid centered at XZ=0, base y=0..apex y=1.3 with flat face normals.
    let apex = [0.0_f32, 1.3, 0.0];
    let p0 = [-0.65_f32, 0.0, -0.65];
    let p1 = [0.65_f32, 0.0, -0.65];
    let p2 = [0.65_f32, 0.0, 0.65];
    let p3 = [-0.65_f32, 0.0, 0.65];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = ab[1] * ac[2] - ab[2] * ac[1];
        let ny = ab[2] * ac[0] - ab[0] * ac[2];
        let nz = ab[0] * ac[1] - ab[1] * ac[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        let n = if len > 1e-6 {
            [nx / len, ny / len, nz / len]
        } else {
            [0.0, 1.0, 0.0]
        };
        let base = vertices.len() as u32;
        vertices.push(Vertex::new(a, n, [0.0, 0.0]));
        vertices.push(Vertex::new(b, n, [1.0, 0.0]));
        vertices.push(Vertex::new(c, n, [0.5, 1.0]));
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    // Outward CCW faces
    push_tri(p1, p0, apex);
    push_tri(p2, p1, apex);
    push_tri(p3, p2, apex);
    push_tri(p0, p3, apex);
    // Base (downward)
    push_tri(p0, p1, p2);
    push_tri(p0, p2, p3);

    MeshData { vertices, indices }
}

/// Pure, read-only `Sim -> Frame` scene extractor exercising all 6 `Primitive`
/// kinds, procedural sRGB opaque & translucent `TextureData`, world-XZ
/// checkerboard ground, sky/fog, sun shadows, and orbiting point lights.
pub fn extract_demo_frame(sim: &Sim) -> Result<Frame, Error> {
    let mut frame = Frame::from_sim(sim)?;
    let elapsed = sim.try_elapsed()? as f32;
    let arena = sim.world.try_resource::<Arena>()?;

    let (cam_s, cam_c) = dmath::sin_cos(elapsed * 0.14);
    frame.camera = Camera {
        eye: Vec3::new(cam_s * 14.5, 8.2, cam_c * 14.5),
        target: Vec3::new(0.0, 1.2, 0.0),
        up: Vec3::Y,
        fov_y_deg: 46.0,
        near: 0.1,
        far: 180.0,
    };
    frame.environment = Environment {
        sky_top: [0.08, 0.19, 0.42],
        sky_horizon: [0.52, 0.67, 0.84],
        ground_color: [0.16, 0.18, 0.21],
        ambient_intensity: 0.34,
        fog_color: [0.46, 0.59, 0.75],
        fog_density: 0.008,
        transparent_background: false,
    };
    frame.sun = DirectionalLight {
        direction: Vec3::new(-0.45, -0.82, -0.36),
        color: [1.0, 0.96, 0.88],
        intensity: 2.6,
        casts_shadow: true,
        shadow_bounds: None,
        shadow_bias: None,
        shadow_cascade: None,
        light_filter: None,
    };

    // Register procedural sRGB textures (opaque chassis + translucent upright badge) and custom mesh.
    frame
        .textures
        .insert(TEX_CHASSIS_KEY, make_chassis_texture()?);
    frame.textures.insert(TEX_DECAL_KEY, make_decal_texture()?);
    frame
        .custom_meshes
        .insert("beacon_pyramid".to_string(), make_beacon_pyramid_mesh());

    // Checkerboard ground plane (Primitive::Plane + checker_scale).
    frame.instances.push(
        Instance::new(
            1,
            "courtyard_floor",
            Primitive::Plane {
                half_extents: Vec2::new(14.0, 14.0),
                subdivisions: 4,
            },
            Vec3::ZERO,
            Material {
                albedo: [0.34, 0.38, 0.44, 1.0],
                metallic: 0.05,
                roughness: 0.82,
                emissive: [0.0, 0.0, 0.0],
                checker_scale: 0.5,
                ..Material::default()
            },
        )
        .with_cast_shadow(false),
    );

    // Central beacon cylinder + custom pyramid finial + capsule antenna mast.
    frame.instances.push(Instance::new(
        2,
        "beacon_column",
        Primitive::Cylinder {
            radius: 0.68,
            half_height: 1.4,
            segments: 20,
        },
        Vec3::new(0.0, 1.4, 0.0),
        Material::metal_srgb(0.68, 0.72, 0.78, 0.32),
    ));

    let glow = 0.25 + arena.pulse_energy * 0.45;
    frame.instances.push(
        Instance::new(
            3,
            "beacon_pyramid",
            Primitive::Custom("beacon_pyramid".to_string()),
            Vec3::new(0.0, 2.8, 0.0),
            Material {
                albedo: [0.16, 0.82, 0.96, 1.0],
                metallic: 0.2,
                roughness: 0.25,
                emissive: [0.08 * glow, 0.65 * glow, 0.95 * glow],
                ..Material::default()
            },
        )
        .with_rotation(spatial::quat_from_yaw(elapsed * 0.6)),
    );

    frame.instances.push(Instance::new(
        4,
        "beacon_mast",
        Primitive::Capsule {
            radius: 0.14,
            half_height: 0.55,
            segments: 12,
            rings: 6,
        },
        Vec3::new(0.0, 4.45, 0.0),
        Material::metal_srgb(0.9, 0.82, 0.58, 0.25),
    ));

    // Translucent textured holographic decal sign (exercises PR #27 alpha texture + V flip).
    frame.instances.push(
        Instance::new(
            5,
            "beacon_sign",
            Primitive::cube(0.85, 0.85, 0.05),
            Vec3::new(0.0, 1.55, 0.88),
            Material::matte(1.0, 1.0, 1.0, 0.35).with_base_color_texture(
                TEX_DECAL_KEY,
                [1.0, -1.0],
                [0.0, 1.0],
            ),
        )
        .with_cast_shadow(false),
    );

    // Corner bollards (Cube)
    for (ci, &(bx, bz)) in [(-9.5, -9.5), (9.5, -9.5), (9.5, 9.5), (-9.5, 9.5)]
        .iter()
        .enumerate()
    {
        frame.instances.push(Instance::new(
            20 + ci as u64,
            format!("bollard_{ci}"),
            Primitive::cube(0.45, 1.1, 0.45),
            Vec3::new(bx, 1.1, bz),
            Material::matte(0.55, 0.58, 0.62, 0.72),
        ));
    }

    // Rovers (textured opaque cubes bound to entity indices).
    let rover_col = sim.world.try_column::<Rover>()?;
    for (i, (e, r)) in rover_col.iter().enumerate() {
        let tint = if i == 0 {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            [0.95, 0.68, 0.52, 1.0]
        };
        let mat = Material {
            albedo: tint,
            metallic: 0.15,
            roughness: 0.48,
            emissive: if r.boost_s > 0.05 {
                [0.12, 0.28, 0.55]
            } else {
                [0.0, 0.0, 0.0]
            },
            ..Material::default()
        }
        .with_base_color_texture(TEX_CHASSIS_KEY, [1.0, -1.0], [0.0, 1.0]);

        frame.instances.push(
            Instance::new(
                ROVER_ID_BASE + u64::from(e.index),
                format!("rover_{i}"),
                Primitive::cube(0.65, 0.4, 0.95),
                r.pos,
                mat,
            )
            .with_rotation(spatial::quat_from_yaw(r.yaw)),
        );
    }

    // Orbiting energy orbs (Sphere + PointLight).
    let orb_col = sim.world.try_column::<BeaconOrb>()?;
    for (i, (e, o)) in orb_col.iter().enumerate() {
        let (so, co) = dmath::sin_cos(o.angle);
        let ox = so * o.radius;
        let oz = co * o.radius;
        let oy = o.height + dmath::sin(o.angle * 2.0 + o.phase) * 0.35;
        let em_scale = 0.8 + arena.pulse_energy * 0.5;
        let orb_rgb = match i % 3 {
            0 => [0.22, 0.88, 1.0],
            1 => [1.0, 0.62, 0.22],
            _ => [0.55, 0.96, 0.42],
        };
        frame.instances.push(
            Instance::new(
                ORB_ID_BASE + u64::from(e.index),
                format!("orb_{i}"),
                Primitive::Sphere {
                    radius: 0.36,
                    segments: 16,
                    rings: 10,
                },
                Vec3::new(ox, oy, oz),
                Material {
                    albedo: [orb_rgb[0], orb_rgb[1], orb_rgb[2], 1.0],
                    metallic: 0.1,
                    roughness: 0.2,
                    emissive: [
                        orb_rgb[0] * em_scale,
                        orb_rgb[1] * em_scale,
                        orb_rgb[2] * em_scale,
                    ],
                    ..Material::default()
                },
            )
            .with_cast_shadow(false),
        );
        if i == 0 {
            frame.point_lights.push(PointLight {
                position: Vec3::new(ox, oy, oz),
                color: orb_rgb,
                intensity: 3.5 + arena.pulse_energy * 1.2,
                range: 14.0,
                casts_shadow: false,
            });
        }
    }

    frame.validate()?;
    Ok(frame)
}

fn entry_tick(e: &InputEntry) -> u64 {
    match e {
        InputEntry::Level(ev) => ev.tick,
        InputEntry::Command(c) => c.tick,
    }
}

fn entry_kind_rank(e: &InputEntry) -> u8 {
    match e {
        InputEntry::Level(_) => 0,
        InputEntry::Command(_) => 1,
    }
}

/// Pure, `unsafe`-free deterministic session state backing both native tests and
/// the `wasm32-unknown-unknown` C-ABI.
pub struct Session {
    app: App,
    sim: Sim,
    seed: u64,
    tick_hz: u32,
    keyframes: BTreeMap<u64, Vec<u8>>,
    master_entries: Vec<InputEntry>,
    applied_idx: usize,
    last_frame: Frame,
    custom_mesh_verts_buf: Vec<u8>,
    custom_mesh_idx_buf: Vec<u8>,
    instances_bin_buf: Vec<u8>,
    instances_bin_scratch: Vec<u8>,
    out_buf: Vec<u8>,
}

impl Session {
    /// Creates a new browser demo session at tick 0 with keyframe 0 captured.
    pub fn new(seed: u64, tick_hz: u32) -> Result<Self, Error> {
        let app = build_demo_app(tick_hz)?;
        let cfg = Config {
            seed,
            ..Config::default()
        };
        let sim = app.build(&cfg)?;
        let kf0 = sim.try_snapshot()?;
        let last_frame = extract_demo_frame(&sim)?;
        let mut keyframes = BTreeMap::new();
        keyframes.insert(0, kf0);
        Ok(Self {
            app,
            sim,
            seed,
            tick_hz,
            keyframes,
            master_entries: Vec::new(),
            applied_idx: 0,
            last_frame,
            custom_mesh_verts_buf: Vec::new(),
            custom_mesh_idx_buf: Vec::new(),
            instances_bin_buf: Vec::new(),
            instances_bin_scratch: Vec::new(),
            out_buf: Vec::new(),
        })
    }

    /// Creates a new session initialized from a canonical [`InputRecord`] JSON string,
    /// positioned at tick 0 ready to scrub/step bit-for-bit.
    pub fn from_record_json(record_json: &str) -> Result<Self, Error> {
        let rec = InputRecord::parse(record_json)?;
        if rec.entries.len() > MAX_RECORD_ENTRIES {
            return Err(Error::path(format!(
                "input record has {} entries (max: {MAX_RECORD_ENTRIES})",
                rec.entries.len()
            )));
        }
        let app = build_demo_app(rec.tick_hz)?;
        rec.check_app(&app)?;

        // Validate every entry eagerly so bad commands/actions fail immediately.
        let cfg = Config {
            seed: rec.seed,
            ..Config::default()
        };
        let sim = app.build(&cfg)?;
        for entry in &rec.entries {
            match entry {
                InputEntry::Level(ev) => {
                    if !sim.action_names().contains(&ev.action) {
                        return Err(Error::path(format!(
                            "input record references unknown action `{}`",
                            ev.action
                        )));
                    }
                }
                InputEntry::Command(cmd) => {
                    if cmd.from != 0 {
                        return Err(Error::path(format!(
                            "input record command `{}` at tick {} uses unsupported non-zero sender from={} (browser session supports from=0)",
                            cmd.name, cmd.tick, cmd.from
                        )));
                    }
                    sim.command_check(&cmd.name, &cmd.data)?;
                }
            }
        }

        let mut entries = rec.entries;
        entries.sort_by_key(|e| (entry_tick(e), entry_kind_rank(e)));

        let kf0 = sim.try_snapshot()?;
        let last_frame = extract_demo_frame(&sim)?;
        let mut keyframes = BTreeMap::new();
        keyframes.insert(0, kf0);
        Ok(Self {
            app,
            sim,
            seed: rec.seed,
            tick_hz: rec.tick_hz,
            keyframes,
            master_entries: entries,
            applied_idx: 0,
            last_frame,
            custom_mesh_verts_buf: Vec::new(),
            custom_mesh_idx_buf: Vec::new(),
            instances_bin_buf: Vec::new(),
            instances_bin_scratch: Vec::new(),
            out_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn sim(&self) -> &Sim {
        &self.sim
    }

    #[inline]
    pub fn last_frame(&self) -> &Frame {
        &self.last_frame
    }

    #[inline]
    pub fn out_bytes(&self) -> &[u8] {
        &self.out_buf
    }

    /// Returns the packed little-endian `scrim-frame-typed-v1` binary instance buffer populated
    /// by the most recent successful [`Self::frame_typed_envelope_json`] call.
    #[inline]
    pub fn instances_bin_bytes(&self) -> &[u8] {
        &self.instances_bin_buf
    }

    fn apply_entries_at_current_tick(&mut self) -> Result<(), Error> {
        let cur_tick = self.sim.tick();
        while let Some(entry) = self.master_entries.get(self.applied_idx) {
            let et = entry_tick(entry);
            if et > cur_tick {
                break;
            }
            if et == cur_tick {
                match entry {
                    InputEntry::Level(ev) => {
                        self.sim.input(&ev.action, ev.value)?;
                    }
                    InputEntry::Command(cmd) => {
                        self.sim.command_json(&cmd.name, &cmd.data)?;
                    }
                }
            }
            self.applied_idx += 1;
        }
        Ok(())
    }

    fn maybe_capture_keyframe(&mut self) -> Result<(), Error> {
        let t = self.sim.tick();
        if t > 0 && t.is_multiple_of(KEYFRAME_INTERVAL) && !self.keyframes.contains_key(&t) {
            if self.keyframes.len() >= MAX_KEYFRAMES {
                // Prune oldest non-zero keyframe to bound memory while always preserving tick 0.
                if let Some((&oldest_non_zero, _)) = self.keyframes.range(1..).next() {
                    self.keyframes.remove(&oldest_non_zero);
                }
            }
            self.keyframes.insert(t, self.sim.try_snapshot()?);
        }
        Ok(())
    }

    fn step_one(&mut self) -> Result<(), Error> {
        self.apply_entries_at_current_tick()?;
        self.sim.step()?;
        self.maybe_capture_keyframe()?;
        Ok(())
    }

    /// Deterministically advances the simulation by `count` ticks (`1..=MAX_STEP_TICKS`).
    pub fn step(&mut self, count: u32) -> Result<(), Error> {
        if count == 0 || count > MAX_STEP_TICKS {
            return Err(Error::path(format!(
                "step count {count} out of bounds (allowed: 1..={MAX_STEP_TICKS})"
            )));
        }
        for _ in 0..count {
            self.step_one()?;
        }
        Ok(())
    }

    /// Deterministically seeks to `target_tick` without losing any entries in
    /// `master_entries` (restores nearest keyframe `<= target_tick` and steps forward).
    pub fn seek(&mut self, target_tick: u64) -> Result<(), Error> {
        if target_tick > MAX_SEEK_TICK {
            return Err(Error::path(format!(
                "seek target {target_tick} exceeds MAX_SEEK_TICK ({MAX_SEEK_TICK})"
            )));
        }
        if target_tick == self.sim.tick() {
            return Ok(());
        }
        if target_tick < self.sim.tick() {
            let (&kf_tick, kf_bytes) = self
                .keyframes
                .range(..=target_tick)
                .next_back()
                .ok_or_else(|| Error::snapshot("missing tick-0 keyframe in session"))?;
            self.sim.restore(kf_bytes)?;
            self.applied_idx = self
                .master_entries
                .iter()
                .take_while(|e| entry_tick(e) < kf_tick)
                .count();
        }
        while self.sim.tick() < target_tick {
            self.step_one()?;
        }
        Ok(())
    }

    fn check_live_entry_capacity(&self) -> Result<(), Error> {
        let cur_tick = self.sim.tick();
        let retained = self
            .master_entries
            .iter()
            .filter(|e| entry_tick(e) <= cur_tick)
            .count();
        if retained >= MAX_RECORD_ENTRIES {
            return Err(Error::path(format!(
                "live recording reached MAX_RECORD_ENTRIES ({MAX_RECORD_ENTRIES})"
            )));
        }
        Ok(())
    }

    fn prepare_live_branch(&mut self) -> Result<(), Error> {
        let cur_tick = self.sim.tick();
        self.apply_entries_at_current_tick()?;
        // Branching live input at `cur_tick` truncates strictly future entries and keyframes.
        self.master_entries.retain(|e| entry_tick(e) <= cur_tick);
        self.keyframes.retain(|&t, _| t <= cur_tick);
        self.applied_idx = self.master_entries.len();
        Ok(())
    }

    /// Injects a live scalar action at the current tick (recording it in `master_entries`).
    /// Validates action name, finiteness, and entry cap BEFORE truncating any future timeline.
    pub fn input(&mut self, action: &str, value: f32) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::path(format!(
                "action `{action}` value must be finite, got {value}"
            )));
        }
        if !self.sim.action_names().iter().any(|a| a == action) {
            return Err(Error::path(format!("unknown action `{action}`")));
        }
        self.check_live_entry_capacity()?;
        let canon = if value == 0.0 { 0.0_f32 } else { value };
        self.prepare_live_branch()?;
        self.sim.input(action, canon)?;
        self.master_entries.push(InputEntry::Level(InputEvent {
            tick: self.sim.tick(),
            action: action.to_string(),
            value: canon,
        }));
        self.applied_idx = self.master_entries.len();
        Ok(())
    }

    /// Enqueues a typed reflected command at the current tick (recording it in `master_entries`).
    /// Validates JSON, schema/range checks, and entry cap BEFORE truncating any future timeline.
    pub fn command(&mut self, name: &str, data_json: &str) -> Result<(), Error> {
        let data: Value = serde_json::from_str(data_json)
            .map_err(|e| Error::path(format!("invalid command JSON for `{name}`: {e}")))?;
        self.sim.command_check(name, &data)?;
        self.check_live_entry_capacity()?;
        self.prepare_live_branch()?;
        self.sim.command_json(name, &data)?;
        let recorded_data = self
            .sim
            .command_log()
            .last()
            .map(|c| c.data.clone())
            .unwrap_or(data);
        self.master_entries.push(InputEntry::Command(Command {
            tick: self.sim.tick(),
            from: 0,
            name: name.to_string(),
            data: recorded_data,
        }));
        self.applied_idx = self.master_entries.len();
        Ok(())
    }

    /// Returns the reflected `App::describe` JSON schema string.
    pub fn describe_json(&self) -> Result<String, Error> {
        let v = self.app.describe(&Overrides::default())?;
        serde_json::to_string(&v).map_err(|e| Error::path(format!("serialize describe JSON: {e}")))
    }

    /// Extracts the current `Frame`, caches it for binary texture/mesh queries, and returns
    /// the compact `scrim-frame-v1` JSON envelope (metadata-only textures + decimal-string u64s).
    pub fn frame_envelope_json(&mut self) -> Result<String, Error> {
        let frame = extract_demo_frame(&self.sim)?;
        let ir_hash = frame.ir_hash()?;
        let sim_hash = self.sim.hash()?;
        let elapsed_s = self.sim.try_elapsed()?;

        let live_indices = collect_live_indices(&self.sim);
        let (tex_meta, custom_mesh_names) = build_frame_shared_meta(&frame);
        let surface_shaders_meta = pack_frame_surface_shaders_meta(&frame);
        let instances = pack_frame_instances_json(&frame, &live_indices)?;

        let mut envelope = json!({
            "format": "scrim-frame-v1",
            "seed": self.seed.to_string(),
            "tick_hz": self.tick_hz,
            "tick": self.sim.tick(),
            "elapsed_s": elapsed_s,
            "sim_hash": sim_hash,
            "ir_hash": ir_hash,
            "entries_count": self.master_entries.len(),
            "frame": {
                "tick": frame.tick,
                "elapsed_s": frame.elapsed_s,
                "camera": frame.camera,
                "environment": frame.environment,
                "sun": frame.sun,
                "point_lights": frame.point_lights,
                "custom_mesh_names": custom_mesh_names,
                "textures": Value::Object(tex_meta),
                "instances": instances,
            }
        });
        if !surface_shaders_meta.is_empty()
            && let Some(frame_obj) = envelope["frame"].as_object_mut()
        {
            frame_obj.insert(
                "surface_shaders".to_string(),
                Value::Object(surface_shaders_meta),
            );
        }

        let text = serde_json::to_string(&envelope)
            .map_err(|e| Error::path(format!("serialize frame envelope: {e}")))?;
        self.instances_bin_buf.clear();
        self.last_frame = frame;
        Ok(text)
    }

    /// Extracts the current `Frame`, packs all instances into the versioned little-endian
    /// binary stream (`self.instances_bin_bytes()`, `"SCRI"` v1, 32-byte header + 128-byte
    /// records), caches `last_frame`, and returns the compact `scrim-frame-typed-v1` JSON
    /// metadata envelope (omitting per-instance JSON while preserving exact `ir_hash`,
    /// `sim_hash`, dictionaries, optional sparse `material_ext` sidecar, full 64-bit `u64`
    /// IDs, repeated IDs, and instance order).
    ///
    /// Strictly atomic on error: neither `last_frame` nor `instances_bin_buf` is modified if
    /// extraction, hashing, packing, or JSON serialization fails.
    pub fn frame_typed_envelope_json(&mut self) -> Result<String, Error> {
        let frame = extract_demo_frame(&self.sim)?;
        let ir_hash = frame.ir_hash()?;
        let sim_hash = self.sim.hash()?;
        let elapsed_s = self.sim.try_elapsed()?;

        let live_indices = collect_live_indices(&self.sim);
        let (tex_meta, custom_mesh_names) = build_frame_shared_meta(&frame);
        let surface_shaders_meta = pack_frame_surface_shaders_meta(&frame);

        let dicts =
            pack_frame_instances_stream(&frame, &live_indices, &mut self.instances_bin_scratch)?;

        let mut envelope = json!({
            "format": "scrim-frame-typed-v1",
            "seed": self.seed.to_string(),
            "tick_hz": self.tick_hz,
            "tick": self.sim.tick(),
            "elapsed_s": elapsed_s,
            "sim_hash": sim_hash,
            "ir_hash": ir_hash,
            "entries_count": self.master_entries.len(),
            "frame": {
                "tick": frame.tick,
                "elapsed_s": frame.elapsed_s,
                "camera": frame.camera,
                "environment": frame.environment,
                "sun": frame.sun,
                "point_lights": frame.point_lights,
                "custom_mesh_names": custom_mesh_names,
                "textures": Value::Object(tex_meta),
                "instance_count": frame.instances.len(),
                "stream_version": INSTANCE_STREAM_VERSION,
                "stream_header_bytes": INSTANCE_STREAM_HEADER_BYTES,
                "instance_stride_bytes": INSTANCE_STREAM_RECORD_STRIDE,
                "mesh_dict": dicts.mesh_dict,
                "label_dict": dicts.label_dict,
                "texture_key_dict": dicts.texture_key_dict,
            }
        });
        if let Some(frame_obj) = envelope["frame"].as_object_mut() {
            if !surface_shaders_meta.is_empty() {
                frame_obj.insert(
                    "surface_shaders".to_string(),
                    Value::Object(surface_shaders_meta),
                );
            }
            if !dicts.material_ext.is_empty() {
                frame_obj.insert(
                    "material_ext".to_string(),
                    Value::Object(pack_material_ext_json(&dicts.material_ext)?),
                );
            }
        }

        let text = serde_json::to_string(&envelope)
            .map_err(|e| Error::path(format!("serialize typed frame envelope: {e}")))?;
        std::mem::swap(&mut self.instances_bin_buf, &mut self.instances_bin_scratch);
        self.last_frame = frame;
        Ok(text)
    }

    /// Returns reflected component JSON for live entity `entity_idx` (or `E-PATH`).
    pub fn entity_json(&self, entity_idx: u32) -> Result<String, Error> {
        let entity = self
            .sim
            .world
            .alive()
            .into_iter()
            .find(|e| e.index == entity_idx)
            .ok_or_else(|| Error::path(format!("no live entity with index {entity_idx}")))?;
        let comps = self.sim.entity_json(entity)?;
        let out = json!({
            "entity_index": entity.index,
            "generation": entity.generation,
            "tick": self.sim.tick(),
            "components": Value::Object(comps),
        });
        serde_json::to_string(&out).map_err(|e| Error::path(format!("serialize entity JSON: {e}")))
    }

    /// Exports the authoritative [`InputRecord`] JSON (lossless across timeline seeks,
    /// canonically ordered with `Level` before `Command` per tick matching `Sim::record`).
    pub fn record_json(&self) -> Result<String, Error> {
        let mut entries = self.master_entries.clone();
        entries.sort_by_key(|e| (entry_tick(e), entry_kind_rank(e)));
        let rec = InputRecord {
            schema: format!("{:016x}", self.sim.input_schema()),
            seed: self.seed,
            tick_hz: self.tick_hz,
            entries,
        };
        serde_json::to_string_pretty(&rec)
            .map_err(|e| Error::path(format!("serialize InputRecord: {e}")))
    }

    /// Returns a direct byte slice of straight-alpha RGBA8 pixels for texture `key` in
    /// the cached `last_frame`.
    pub fn texture_rgba(&self, key: u64) -> Option<&[u8]> {
        self.last_frame.textures.get(&key).map(TextureData::rgba)
    }

    /// Packs vertex floats (`8 * f32` = 32 bytes/vertex: pos3, norm3, uv2) and `u32`
    /// indices for `custom_meshes[name]` or `prepared_meshes[name]` into contiguous little-endian byte buffers.
    pub fn prepare_custom_mesh_bytes(&mut self, name: &str) -> Option<(usize, usize)> {
        let mesh = self.last_frame.custom_mesh(name)?;
        self.custom_mesh_verts_buf.clear();
        self.custom_mesh_verts_buf
            .reserve(mesh.vertices.len().saturating_mul(32));
        for v in &mesh.vertices {
            for f in v.position.iter().chain(v.normal.iter()).chain(v.uv.iter()) {
                self.custom_mesh_verts_buf
                    .extend_from_slice(&f.to_le_bytes());
            }
        }
        self.custom_mesh_idx_buf.clear();
        self.custom_mesh_idx_buf
            .reserve(mesh.indices.len().saturating_mul(4));
        for &idx in &mesh.indices {
            self.custom_mesh_idx_buf
                .extend_from_slice(&idx.to_le_bytes());
        }
        Some((
            self.custom_mesh_verts_buf.len(),
            self.custom_mesh_idx_buf.len(),
        ))
    }

    pub fn custom_mesh_verts_bytes(&self) -> &[u8] {
        &self.custom_mesh_verts_buf
    }

    pub fn custom_mesh_idx_bytes(&self) -> &[u8] {
        &self.custom_mesh_idx_buf
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn set_out(&mut self, text: String) -> u32 {
        let bytes = text.into_bytes();
        match u32::try_from(bytes.len()) {
            Ok(len) => {
                self.out_buf = bytes;
                len
            }
            Err(_) => {
                self.set_err(&Error::path("WASM output buffer exceeds u32::MAX bytes"));
                0
            }
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn set_err(&mut self, err: &Error) {
        let msg = json!({
            "ok": false,
            "code": err.code,
            "error": err.message,
        })
        .to_string();
        self.out_buf = msg.into_bytes();
    }
}

/// Inspector metadata for an instance using `Material::surface_shader` and/or
/// non-zero `Material::surface_params`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomSurfaceMeta {
    /// Decimal `u64` key into `Frame::surface_shaders` (string-encoded to avoid
    /// JS `2^53` precision loss), or `None` when only non-zero `surface_params`
    /// are populated without a bound shader key.
    pub surface_shader: Option<String>,
    /// 32-character lowercase hex 128-bit FNV-1a fingerprint from
    /// `SurfaceShaderData::content_hash()` when `surface_shader` resolves in
    /// `Frame::surface_shaders`, or `None` (`null` on wire) when dangling/unbound.
    pub content_hash: Option<String>,
    /// All four `vec4<f32>` parameter rows (`[[f32; 4]; 4]`, 16 floats) passed to
    /// `SurfaceInput.params[0..4]` in native `scrim-render`.
    pub surface_params: [[f32; 4]; 4],
}

/// Generally-named optional extended material metadata carried beyond the fixed
/// 128-byte `"SCRI"` v1 instance record (keyed sparsely by record index in `material_ext`).
///
/// Designed as a single extensible sidecar container so future PBR v2+ inspector
/// metadata fields can sit alongside `custom_surface` without fragmenting envelopes
/// across bespoke sidecars.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialExtMeta {
    /// Present whenever the instance sets `Material::surface_shader` or any
    /// non-zero `Material::surface_params` lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_surface: Option<CustomSurfaceMeta>,
}

fn canonicalize_f32_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn is_zero_surface_params(params: &[[f32; 4]; 4]) -> bool {
    params.iter().all(|row| row.iter().all(|&v| v == 0.0))
}

fn is_canonical_u64_decimal(s: &str) -> bool {
    let Ok(parsed) = s.parse::<u64>() else {
        return false;
    };
    s == parsed.to_string()
}

fn is_lower_hex_128(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl MaterialExtMeta {
    /// Returns `true` when no optional extended material fields are populated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.custom_surface.is_none()
    }

    /// Strictly validates all populated fields and rejects empty or malformed entries.
    pub fn validate(&self, rec_idx: usize) -> Result<(), Error> {
        if self.is_empty() {
            return Err(Error::path(format!(
                "material_ext[{rec_idx}] must not be empty"
            )));
        }
        if let Some(cs) = &self.custom_surface {
            if let Some(key) = &cs.surface_shader
                && !is_canonical_u64_decimal(key)
            {
                return Err(Error::path(format!(
                    "material_ext[{rec_idx}].custom_surface.surface_shader `{key}` is not a canonical base-10 u64 string"
                )));
            }
            if let Some(hash) = &cs.content_hash {
                if cs.surface_shader.is_none() {
                    return Err(Error::path(format!(
                        "material_ext[{rec_idx}].custom_surface.content_hash cannot be set when surface_shader is null"
                    )));
                }
                if !is_lower_hex_128(hash) {
                    return Err(Error::path(format!(
                        "material_ext[{rec_idx}].custom_surface.content_hash `{hash}` must be a 32-char lowercase hex digest"
                    )));
                }
            }
            for (r, row) in cs.surface_params.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(Error::path(format!(
                            "material_ext[{rec_idx}].custom_surface.surface_params[{r}][{c}] must be finite"
                        )));
                    }
                }
            }
            if cs.surface_shader.is_none() && is_zero_surface_params(&cs.surface_params) {
                return Err(Error::path(format!(
                    "material_ext[{rec_idx}].custom_surface has null surface_shader and all-zero surface_params"
                )));
            }
        }
        Ok(())
    }

    fn canonicalized(&self) -> Self {
        Self {
            custom_surface: self.custom_surface.as_ref().map(|cs| {
                let mut params = cs.surface_params;
                for row in &mut params {
                    for v in row.iter_mut() {
                        *v = canonicalize_f32_zero(*v);
                    }
                }
                CustomSurfaceMeta {
                    surface_shader: cs.surface_shader.clone(),
                    content_hash: cs.content_hash.clone(),
                    surface_params: params,
                }
            }),
        }
    }
}

/// Deduplicated dictionaries and optional sparse record-index-keyed extended material
/// metadata accompanying a packed `scrim-frame-typed-v1` binary instance stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstanceStreamDicts {
    pub mesh_dict: Vec<Primitive>,
    pub label_dict: Vec<String>,
    pub texture_key_dict: Vec<String>,
    /// Optional sparse sidecar keyed by instance record index (`0..instance_count`) for
    /// extended material fields beyond the fixed 128-byte `"SCRI"` v1 binary record.
    /// Empty when all instances use only the base v1 PBR fields.
    pub material_ext: BTreeMap<u32, MaterialExtMeta>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum MeshDictKey<'a> {
    Cube([u32; 3]),
    Sphere(u32, u16, u16),
    Cylinder(u32, u32, u16),
    Capsule(u32, u32, u16, u16),
    Plane([u32; 2], u16),
    Billboard([u32; 2]),
    Custom(&'a str),
}

fn mesh_dict_key(mesh: &Primitive) -> MeshDictKey<'_> {
    match mesh {
        Primitive::Cube { half_extents } => MeshDictKey::Cube([
            half_extents.x.to_bits(),
            half_extents.y.to_bits(),
            half_extents.z.to_bits(),
        ]),
        Primitive::Sphere {
            radius,
            segments,
            rings,
        } => MeshDictKey::Sphere(radius.to_bits(), *segments, *rings),
        Primitive::Cylinder {
            radius,
            half_height,
            segments,
        } => MeshDictKey::Cylinder(radius.to_bits(), half_height.to_bits(), *segments),
        Primitive::Capsule {
            radius,
            half_height,
            segments,
            rings,
        } => MeshDictKey::Capsule(radius.to_bits(), half_height.to_bits(), *segments, *rings),
        Primitive::Plane {
            half_extents,
            subdivisions,
        } => MeshDictKey::Plane(
            [half_extents.x.to_bits(), half_extents.y.to_bits()],
            *subdivisions,
        ),
        Primitive::Billboard { half_extents } => {
            MeshDictKey::Billboard([half_extents.x.to_bits(), half_extents.y.to_bits()])
        }
        Primitive::Custom(name) => MeshDictKey::Custom(name.as_str()),
    }
}

fn collect_live_indices(sim: &Sim) -> BTreeMap<u32, ()> {
    sim.world
        .alive()
        .into_iter()
        .map(|e| (e.index, ()))
        .collect()
}

fn build_frame_shared_meta(frame: &Frame) -> (Map<String, Value>, Vec<String>) {
    let mut tex_meta = Map::new();
    for (&key, tex) in &frame.textures {
        let h = tex.content_hash();
        tex_meta.insert(
            key.to_string(),
            json!({
                "width": tex.width(),
                "height": tex.height(),
                "byte_size": tex.byte_size(),
                "has_alpha": tex.has_alpha(),
                "content_hash": format!("{:016x}{:016x}", h[0], h[1]),
            }),
        );
    }
    let mut custom_mesh_names: Vec<String> = frame
        .custom_meshes
        .keys()
        .chain(frame.prepared_meshes.keys())
        .cloned()
        .collect();
    custom_mesh_names.sort();
    custom_mesh_names.dedup();
    (tex_meta, custom_mesh_names)
}

/// Builds frame-level metadata (`byte_size`, 128-bit lowercase hex `content_hash`)
/// for every registered [`Frame::surface_shaders`] entry keyed by decimal `u64` string.
pub fn pack_frame_surface_shaders_meta(frame: &Frame) -> Map<String, Value> {
    let mut out = Map::new();
    for (&key, shader) in &frame.surface_shaders {
        let h = shader.content_hash();
        out.insert(
            key.to_string(),
            json!({
                "byte_size": shader.byte_size(),
                "content_hash": format!("{:016x}{:016x}", h[0], h[1]),
            }),
        );
    }
    out
}

/// Serializes a sparse record-index-keyed `material_ext` map into canonical JSON
/// object form (`"<record_index>": MaterialExtMeta`) after validating every entry.
pub fn pack_material_ext_json(
    material_ext: &BTreeMap<u32, MaterialExtMeta>,
) -> Result<Map<String, Value>, Error> {
    let mut out = Map::new();
    for (&rec_idx, ext) in material_ext {
        ext.validate(rec_idx as usize)?;
        let val = serde_json::to_value(ext.canonicalized())
            .map_err(|e| Error::path(format!("serialize material_ext[{rec_idx}]: {e}")))?;
        out.insert(rec_idx.to_string(), val);
    }
    Ok(out)
}

fn extract_material_ext_checked(
    frame: &Frame,
    inst: &Instance,
    rec_idx: usize,
) -> Result<Option<MaterialExtMeta>, Error> {
    let m = &inst.material;
    if !m.has_surface_shader_state() {
        return Ok(None);
    }
    let mut params = [[0.0_f32; 4]; 4];
    for (r, row) in m.surface_params.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::path(format!(
                    "instances[{rec_idx}].material.surface_params[{r}][{c}] must be finite"
                )));
            }
            params[r][c] = canonicalize_f32_zero(v);
        }
    }
    let surface_shader = m.surface_shader.map(|k| k.to_string());
    let content_hash = m
        .surface_shader
        .and_then(|k| frame.surface_shaders.get(&k))
        .map(|shader| {
            let h = shader.content_hash();
            format!("{:016x}{:016x}", h[0], h[1])
        });
    Ok(Some(MaterialExtMeta {
        custom_surface: Some(CustomSurfaceMeta {
            surface_shader,
            content_hash,
            surface_params: params,
        }),
    }))
}

fn resolve_entity_index(inst_id: u64, live_indices: &BTreeMap<u32, ()>) -> Option<u32> {
    if inst_id >= ORB_ID_BASE {
        u32::try_from(inst_id - ORB_ID_BASE)
            .ok()
            .filter(|idx| live_indices.contains_key(idx))
    } else if inst_id >= ROVER_ID_BASE {
        u32::try_from(inst_id - ROVER_ID_BASE)
            .ok()
            .filter(|idx| live_indices.contains_key(idx))
    } else {
        None
    }
}

/// Serializes all instances in `frame` into the canonical `scrim-frame-v1` JSON array
/// representation (decimal-string `u64` IDs, texture keys, and optional `material.ext`).
///
/// Rejects non-finite `surface_params` lanes cleanly with `Error::path` (matching
/// [`pack_frame_instances_stream`]) rather than emitting schema-invalid JSON `null`s.
pub fn pack_frame_instances_json(
    frame: &Frame,
    live_indices: &BTreeMap<u32, ()>,
) -> Result<Vec<Value>, Error> {
    let mut out = Vec::with_capacity(frame.instances.len());
    for (rec_idx, inst) in frame.instances.iter().enumerate() {
        let mut material = json!({
            "albedo": inst.material.albedo,
            "metallic": inst.material.metallic,
            "roughness": inst.material.roughness,
            "emissive": inst.material.emissive,
            "checker_scale": inst.material.checker_scale,
            "base_color_texture": inst.material.base_color_texture.map(|k| k.to_string()),
            "uv_scale": inst.material.uv_scale,
            "uv_offset": inst.material.uv_offset,
        });
        if let Some(ext) = extract_material_ext_checked(frame, inst, rec_idx)? {
            let ext_val = serde_json::to_value(&ext)
                .map_err(|e| Error::path(format!("serialize material_ext[{rec_idx}]: {e}")))?;
            if let Some(mat_obj) = material.as_object_mut() {
                mat_obj.insert("ext".to_string(), ext_val);
            }
        }
        out.push(json!({
            "id": inst.id.to_string(),
            "entity_index": resolve_entity_index(inst.id, live_indices),
            "label": inst.label,
            "mesh": inst.mesh,
            "position": inst.position.to_array(),
            "rotation": inst.rotation.to_array(),
            "scale": inst.scale.to_array(),
            "material": material,
            "cast_shadow": inst.cast_shadow,
        }));
    }
    Ok(out)
}

/// Packs all instances in `frame` into a versioned little-endian binary stream (`"SCRI"` v1)
/// with 32-byte header and fixed 128-byte per-instance records, plus sparse record-index-keyed
/// [`InstanceStreamDicts::material_ext`] for extended material metadata (such as custom WGSL
/// `surface_shader` keys, fingerprints, and 4×4 `surface_params`).
///
/// # Binary Layout (all little-endian)
/// - Header (`32` bytes, 8-byte aligned):
///   - `0..4`: magic `b"SCRI"`
///   - `4..8`: `version: u32 = 1`
///   - `8..12`: `instance_count: u32`
///   - `12..16`: `record_stride_bytes: u32 = 128`
///   - `16..20`: `mesh_dict_len: u32`
///   - `20..24`: `label_dict_len: u32`
///   - `24..28`: `texture_dict_len: u32`
///   - `28..32`: `flags: u32 = 0` (reserved)
/// - Record `i` (`128` bytes at `32 + i * 128`, 8-byte & 16-byte aligned):
///   - `0..8`: `id: u64` (full 64-bit unsigned ID, including values `> 2^53`)
///   - `8..12`: `entity_index: u32` (`0xFFFF_FFFF` for `None`)
///   - `12..16`: `mesh_idx: u32` (index into `mesh_dict`)
///   - `16..20`: `label_idx: u32` (index into `label_dict`)
///   - `20..24`: `base_color_tex_idx: u32` (`0xFFFF_FFFF` for `None`, index into `texture_key_dict`)
///   - `24..28`: `flags: u32` (bit 0 = `cast_shadow`, remaining bits `0`)
///   - `28..32`: `reserved: u32 = 0`
///   - `32..44`: `position: [f32; 3]`
///   - `44..60`: `rotation: [f32; 4]` (`[x, y, z, w]`)
///   - `60..72`: `scale: [f32; 3]`
///   - `72..88`: `albedo: [f32; 4]`
///   - `88..92`: `metallic: f32`
///   - `92..96`: `roughness: f32`
///   - `96..108`: `emissive: [f32; 3]`
///   - `108..112`: `checker_scale: f32`
///   - `112..120`: `uv_scale: [f32; 2]`
///   - `120..128`: `uv_offset: [f32; 2]`
///
/// # Alignment & WASM Linear Memory Lifetime
/// All field offsets within the buffer are naturally aligned (8-byte for `u64`, 4-byte for
/// `u32`/`f32`). Because Rust `Vec<u8>` guarantees 1-byte base alignment and any subsequent
/// WASM call may grow linear memory and detach views over `memory.buffer`, JS callers should
/// copy the bytes immediately via `new Uint8Array(memory.buffer, ptr, len).slice()` (which
/// returns a fresh, detached-safe, 8-byte aligned `ArrayBuffer`) or decode synchronously with
/// `DataView` before invoking another WASM export.
pub fn pack_frame_instances_stream(
    frame: &Frame,
    live_indices: &BTreeMap<u32, ()>,
    out: &mut Vec<u8>,
) -> Result<InstanceStreamDicts, Error> {
    let instance_count = u32::try_from(frame.instances.len())
        .map_err(|_| Error::path("instance count exceeds u32::MAX"))?;
    let total_bytes = INSTANCE_STREAM_HEADER_BYTES
        .checked_add(
            frame
                .instances
                .len()
                .checked_mul(INSTANCE_STREAM_RECORD_STRIDE)
                .ok_or_else(|| Error::path("typed instance stream byte size overflow"))?,
        )
        .ok_or_else(|| Error::path("typed instance stream byte size overflow"))?;
    u32::try_from(total_bytes)
        .map_err(|_| Error::path("typed instance stream byte size exceeds u32::MAX"))?;

    // Pre-extract and validate sparse material_ext before mutating `out` so non-finite
    // `surface_params` errors leave the caller's output buffer untouched.
    let mut material_ext: BTreeMap<u32, MaterialExtMeta> = BTreeMap::new();
    for (rec_idx, inst) in frame.instances.iter().enumerate() {
        if let Some(ext) = extract_material_ext_checked(frame, inst, rec_idx)? {
            material_ext.insert(rec_idx as u32, ext);
        }
    }

    let mut mesh_map: BTreeMap<MeshDictKey<'_>, u32> = BTreeMap::new();
    let mut mesh_dict: Vec<Primitive> = Vec::new();
    let mut label_map: BTreeMap<&str, u32> = BTreeMap::new();
    let mut label_dict: Vec<String> = Vec::new();
    let mut tex_map: BTreeMap<u64, u32> = BTreeMap::new();
    let mut texture_key_dict: Vec<String> = Vec::new();

    out.clear();
    out.reserve(total_bytes);
    // Reserve 32-byte header; patched with finalized dictionary lengths below.
    out.resize(INSTANCE_STREAM_HEADER_BYTES, 0);

    for inst in &frame.instances {
        let entity_idx = match resolve_entity_index(inst.id, live_indices) {
            Some(idx) => {
                if idx == INSTANCE_STREAM_NONE_U32 {
                    return Err(Error::path(
                        "entity_index collides with INSTANCE_STREAM_NONE_U32 sentinel",
                    ));
                }
                idx
            }
            None => INSTANCE_STREAM_NONE_U32,
        };

        let m_key = mesh_dict_key(&inst.mesh);
        let mesh_idx = if let Some(&idx) = mesh_map.get(&m_key) {
            idx
        } else {
            let idx = u32::try_from(mesh_dict.len())
                .map_err(|_| Error::path("mesh_dict exceeds u32::MAX"))?;
            mesh_dict.push(inst.mesh.clone());
            mesh_map.insert(m_key, idx);
            idx
        };

        let label_idx = if let Some(&idx) = label_map.get(inst.label.as_str()) {
            idx
        } else {
            let idx = u32::try_from(label_dict.len())
                .map_err(|_| Error::path("label_dict exceeds u32::MAX"))?;
            label_dict.push(inst.label.clone());
            label_map.insert(inst.label.as_str(), idx);
            idx
        };

        let tex_idx = match inst.material.base_color_texture {
            Some(tex_key) => {
                if let Some(&idx) = tex_map.get(&tex_key) {
                    idx
                } else {
                    let idx = u32::try_from(texture_key_dict.len())
                        .ok()
                        .filter(|&i| i != INSTANCE_STREAM_NONE_U32)
                        .ok_or_else(|| Error::path("texture_key_dict exceeds sentinel capacity"))?;
                    texture_key_dict.push(tex_key.to_string());
                    tex_map.insert(tex_key, idx);
                    idx
                }
            }
            None => INSTANCE_STREAM_NONE_U32,
        };

        let flags = if inst.cast_shadow {
            INSTANCE_FLAG_CAST_SHADOW
        } else {
            0
        };

        out.extend_from_slice(&inst.id.to_le_bytes());
        out.extend_from_slice(&entity_idx.to_le_bytes());
        out.extend_from_slice(&mesh_idx.to_le_bytes());
        out.extend_from_slice(&label_idx.to_le_bytes());
        out.extend_from_slice(&tex_idx.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        for f in inst.position.to_array() {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in inst.rotation.to_array() {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in inst.scale.to_array() {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in inst.material.albedo {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&inst.material.metallic.to_le_bytes());
        out.extend_from_slice(&inst.material.roughness.to_le_bytes());
        for f in inst.material.emissive {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&inst.material.checker_scale.to_le_bytes());
        for f in inst.material.uv_scale {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in inst.material.uv_offset {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }

    let mesh_dict_len = u32::try_from(mesh_dict.len())
        .map_err(|_| Error::path("mesh_dict length exceeds u32::MAX"))?;
    let label_dict_len = u32::try_from(label_dict.len())
        .map_err(|_| Error::path("label_dict length exceeds u32::MAX"))?;
    let tex_dict_len = u32::try_from(texture_key_dict.len())
        .map_err(|_| Error::path("texture_key_dict length exceeds u32::MAX"))?;

    out[0..4].copy_from_slice(&INSTANCE_STREAM_MAGIC);
    out[4..8].copy_from_slice(&INSTANCE_STREAM_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&instance_count.to_le_bytes());
    out[12..16].copy_from_slice(&(INSTANCE_STREAM_RECORD_STRIDE as u32).to_le_bytes());
    out[16..20].copy_from_slice(&mesh_dict_len.to_le_bytes());
    out[20..24].copy_from_slice(&label_dict_len.to_le_bytes());
    out[24..28].copy_from_slice(&tex_dict_len.to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes());

    debug_assert_eq!(out.len(), total_bytes);
    Ok(InstanceStreamDicts {
        mesh_dict,
        label_dict,
        texture_key_dict,
        material_ext,
    })
}

/// Decodes a `scrim-frame-typed-v1` binary instance buffer + dictionaries (and optional
/// sparse `material_ext` sidecar) back into the exact JSON instance representation emitted
/// by [`Session::frame_envelope_json`].
pub fn unpack_frame_instances_stream(
    dicts: &InstanceStreamDicts,
    bytes: &[u8],
) -> Result<Vec<Value>, Error> {
    if bytes.len() < INSTANCE_STREAM_HEADER_BYTES {
        return Err(Error::path(format!(
            "typed instance stream too short: {} < {INSTANCE_STREAM_HEADER_BYTES}",
            bytes.len()
        )));
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ])
    };
    let read_f32 = |off: usize| -> f32 { f32::from_le_bytes(read_u32(off).to_le_bytes()) };

    if bytes[0..4] != INSTANCE_STREAM_MAGIC {
        return Err(Error::path("typed instance stream magic mismatch"));
    }
    let version = read_u32(4);
    if version != INSTANCE_STREAM_VERSION {
        return Err(Error::path(format!(
            "unsupported typed instance stream version {version}"
        )));
    }
    let count = read_u32(8) as usize;
    let stride = read_u32(12) as usize;
    if stride != INSTANCE_STREAM_RECORD_STRIDE {
        return Err(Error::path(format!(
            "unexpected typed instance record stride {stride} (expected {INSTANCE_STREAM_RECORD_STRIDE})"
        )));
    }
    let mesh_len = read_u32(16) as usize;
    let label_len = read_u32(20) as usize;
    let tex_len = read_u32(24) as usize;
    let header_flags = read_u32(28);
    if header_flags != 0 {
        return Err(Error::path(format!(
            "unsupported typed instance stream header flags {header_flags:#x}"
        )));
    }
    if mesh_len != dicts.mesh_dict.len()
        || label_len != dicts.label_dict.len()
        || tex_len != dicts.texture_key_dict.len()
    {
        return Err(Error::path(
            "typed instance stream dictionary lengths do not match metadata envelope",
        ));
    }
    let expected_len = INSTANCE_STREAM_HEADER_BYTES
        .checked_add(
            count
                .checked_mul(INSTANCE_STREAM_RECORD_STRIDE)
                .ok_or_else(|| Error::path("typed instance stream length overflow"))?,
        )
        .ok_or_else(|| Error::path("typed instance stream length overflow"))?;
    if bytes.len() != expected_len {
        return Err(Error::path(format!(
            "typed instance stream byte length {} != expected {expected_len}",
            bytes.len()
        )));
    }
    for (&rec_idx, ext) in &dicts.material_ext {
        let idx = rec_idx as usize;
        if idx >= count {
            return Err(Error::path(format!(
                "material_ext record index {rec_idx} out of bounds for instance_count {count}"
            )));
        }
        ext.validate(idx)?;
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = INSTANCE_STREAM_HEADER_BYTES + i * INSTANCE_STREAM_RECORD_STRIDE;
        let id = read_u64(base);
        let entity_raw = read_u32(base + 8);
        let entity_index = (entity_raw != INSTANCE_STREAM_NONE_U32).then_some(entity_raw);
        let mesh_idx = read_u32(base + 12) as usize;
        let label_idx = read_u32(base + 16) as usize;
        let tex_raw = read_u32(base + 20);
        let flags = read_u32(base + 24);
        let reserved = read_u32(base + 28);
        if (flags & !INSTANCE_FLAG_CAST_SHADOW) != 0 || reserved != 0 {
            return Err(Error::path(format!(
                "typed instance {i} carries unknown flags ({flags:#x}) or reserved bits ({reserved:#x})"
            )));
        }
        let mesh = dicts
            .mesh_dict
            .get(mesh_idx)
            .ok_or_else(|| Error::path(format!("typed instance {i}: mesh_idx {mesh_idx} OOB")))?;
        let label = dicts
            .label_dict
            .get(label_idx)
            .ok_or_else(|| Error::path(format!("typed instance {i}: label_idx {label_idx} OOB")))?;
        let base_color_texture = if tex_raw == INSTANCE_STREAM_NONE_U32 {
            None
        } else {
            let key = dicts
                .texture_key_dict
                .get(tex_raw as usize)
                .ok_or_else(|| Error::path(format!("typed instance {i}: tex_idx {tex_raw} OOB")))?;
            Some(key.clone())
        };
        let mut material = json!({
            "albedo": [
                read_f32(base + 72),
                read_f32(base + 76),
                read_f32(base + 80),
                read_f32(base + 84),
            ],
            "metallic": read_f32(base + 88),
            "roughness": read_f32(base + 92),
            "emissive": [read_f32(base + 96), read_f32(base + 100), read_f32(base + 104)],
            "checker_scale": read_f32(base + 108),
            "base_color_texture": base_color_texture,
            "uv_scale": [read_f32(base + 112), read_f32(base + 116)],
            "uv_offset": [read_f32(base + 120), read_f32(base + 124)],
        });
        if let Some(ext) = dicts.material_ext.get(&(i as u32)) {
            let ext_val = serde_json::to_value(ext.canonicalized())
                .map_err(|e| Error::path(format!("serialize material_ext[{i}]: {e}")))?;
            if let Some(mat_obj) = material.as_object_mut() {
                mat_obj.insert("ext".to_string(), ext_val);
            }
        }
        out.push(json!({
            "id": id.to_string(),
            "entity_index": entity_index,
            "label": label,
            "mesh": mesh,
            "position": [read_f32(base + 32), read_f32(base + 36), read_f32(base + 40)],
            "rotation": [
                read_f32(base + 44),
                read_f32(base + 48),
                read_f32(base + 52),
                read_f32(base + 56),
            ],
            "scale": [read_f32(base + 60), read_f32(base + 64), read_f32(base + 68)],
            "material": material,
            "cast_shadow": (flags & INSTANCE_FLAG_CAST_SHADOW) != 0,
        }));
    }
    Ok(out)
}

/// Safe `wasm32-unknown-unknown` C-ABI module.
///
/// Only `#[unsafe(no_mangle)]` linker attributes require `#[allow(unsafe_code)]` under
/// Rust 2024; there are ZERO `unsafe {}` blocks anywhere in this crate. Every caller-passed
/// `(ptr, len)` pair is strictly bounds-checked against `IN_BUF` before slicing.
#[cfg(target_arch = "wasm32")]
#[allow(unsafe_code)]
mod wasm_abi {
    use super::*;
    use std::cell::RefCell;

    const MAX_WASM_IN_BYTES: usize = 16 * 1024 * 1024;
    const MAX_SESSIONS: usize = 16;

    thread_local! {
        static SESSIONS: RefCell<Vec<Option<Session>>> = const { RefCell::new(Vec::new()) };
        static IN_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        static LAST_ERR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    fn set_last_err(err: &Error) {
        let msg = json!({
            "ok": false,
            "code": err.code,
            "error": err.message,
        })
        .to_string();
        LAST_ERR.with(|b| *b.borrow_mut() = msg.into_bytes());
    }

    fn invalid_handle_err(handle: u32) -> Error {
        Error::path(format!("invalid or destroyed WASM session handle {handle}"))
    }

    fn join_u64(lo: u32, hi: u32) -> u64 {
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// Reads a UTF-8 string strictly from within the prepared `IN_BUF` allocation,
    /// eliminating raw pointer dereferences and guaranteeing zero UB on arbitrary caller args.
    fn read_utf8_arg(ptr: u32, len: u32) -> Result<String, Error> {
        let len_usize = len as usize;
        if len_usize > MAX_WASM_IN_BYTES {
            return Err(Error::path(format!(
                "WASM input length {len_usize} exceeds limit ({MAX_WASM_IN_BYTES})"
            )));
        }
        if len_usize == 0 {
            return Ok(String::new());
        }
        IN_BUF.with(|b| {
            let buf = b.borrow();
            let base = buf.as_ptr() as usize;
            let start = (ptr as usize)
                .checked_sub(base)
                .ok_or_else(|| Error::path("WASM input pointer is outside prepared IN_BUF"))?;
            let end = start
                .checked_add(len_usize)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| Error::path("WASM input range exceeds prepared IN_BUF"))?;
            String::from_utf8(buf[start..end].to_vec())
                .map_err(|e| Error::path(format!("WASM input is not valid UTF-8: {e}")))
        })
    }

    fn insert_session(sess: Session) -> u32 {
        SESSIONS.with(|slots| {
            let mut v = slots.borrow_mut();
            if let Some(idx) = v.iter().position(Option::is_none) {
                v[idx] = Some(sess);
                return (idx + 1) as u32;
            }
            if v.len() >= MAX_SESSIONS {
                set_last_err(&Error::path(format!(
                    "maximum active WASM sessions reached ({MAX_SESSIONS})"
                )));
                return 0;
            }
            v.push(Some(sess));
            v.len() as u32
        })
    }

    fn with_session<R>(handle: u32, default: R, f: impl FnOnce(&mut Session) -> R) -> R {
        if handle == 0 {
            return default;
        }
        SESSIONS.with(|slots| {
            let mut v = slots.borrow_mut();
            let Some(Some(sess)) = v.get_mut((handle - 1) as usize) else {
                return default;
            };
            f(sess)
        })
    }

    fn with_session_checked<R>(handle: u32, default: R, f: impl FnOnce(&mut Session) -> R) -> R {
        if handle == 0 {
            set_last_err(&invalid_handle_err(handle));
            return default;
        }
        SESSIONS.with(|slots| {
            let mut v = slots.borrow_mut();
            let Some(Some(sess)) = v.get_mut((handle - 1) as usize) else {
                set_last_err(&invalid_handle_err(handle));
                return default;
            };
            f(sess)
        })
    }

    fn record_session_err(handle: u32, err: &Error) {
        set_last_err(err);
        with_session(handle, (), |s| s.set_err(err));
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_in_prepare(len: u32) -> *mut u8 {
        let len_usize = len as usize;
        if len_usize > MAX_WASM_IN_BYTES {
            set_last_err(&Error::path(format!(
                "wasm_in_prepare({len_usize}) exceeds limit ({MAX_WASM_IN_BYTES})"
            )));
            return std::ptr::null_mut();
        }
        IN_BUF.with(|b| {
            let mut v = b.borrow_mut();
            v.resize(len_usize, 0);
            v.as_mut_ptr()
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_last_err_ptr() -> *const u8 {
        LAST_ERR.with(|b| b.borrow().as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_last_err_len() -> u32 {
        LAST_ERR.with(|b| u32::try_from(b.borrow().len()).unwrap_or(0))
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_create(seed_lo: u32, seed_hi: u32, tick_hz: u32) -> u32 {
        let seed = join_u64(seed_lo, seed_hi);
        match Session::new(seed, tick_hz) {
            Ok(sess) => insert_session(sess),
            Err(e) => {
                set_last_err(&e);
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_create_from_record(in_ptr: u32, in_len: u32) -> u32 {
        let text = match read_utf8_arg(in_ptr, in_len) {
            Ok(t) => t,
            Err(e) => {
                set_last_err(&e);
                return 0;
            }
        };
        match Session::from_record_json(&text) {
            Ok(sess) => insert_session(sess),
            Err(e) => {
                set_last_err(&e);
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_destroy(handle: u32) {
        if handle == 0 {
            return;
        }
        SESSIONS.with(|slots| {
            let mut v = slots.borrow_mut();
            if let Some(slot) = v.get_mut((handle - 1) as usize) {
                *slot = None;
            }
        });
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_out_ptr(handle: u32) -> *const u8 {
        with_session(handle, std::ptr::null(), |s| s.out_bytes().as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_out_len(handle: u32) -> u32 {
        with_session(handle, 0, |s| {
            u32::try_from(s.out_bytes().len()).unwrap_or(0)
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_step(handle: u32, count: u32) -> u32 {
        with_session_checked(handle, 0, |s| match s.step(count) {
            Ok(()) => 1,
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_seek(handle: u32, tick_lo: u32, tick_hi: u32) -> u32 {
        let target = join_u64(tick_lo, tick_hi);
        with_session_checked(handle, 0, |s| match s.seek(target) {
            Ok(()) => 1,
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_input(handle: u32, act_ptr: u32, act_len: u32, value: f32) -> u32 {
        let action = match read_utf8_arg(act_ptr, act_len) {
            Ok(a) => a,
            Err(e) => {
                record_session_err(handle, &e);
                return 0;
            }
        };
        with_session_checked(handle, 0, |s| match s.input(&action, value) {
            Ok(()) => 1,
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_command(
        handle: u32,
        name_ptr: u32,
        name_len: u32,
        data_ptr: u32,
        data_len: u32,
    ) -> u32 {
        let name = match read_utf8_arg(name_ptr, name_len) {
            Ok(n) => n,
            Err(e) => {
                record_session_err(handle, &e);
                return 0;
            }
        };
        let data = match read_utf8_arg(data_ptr, data_len) {
            Ok(d) => d,
            Err(e) => {
                record_session_err(handle, &e);
                return 0;
            }
        };
        with_session_checked(handle, 0, |s| match s.command(&name, &data) {
            Ok(()) => 1,
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_describe_json(handle: u32) -> u32 {
        with_session_checked(handle, 0, |s| match s.describe_json() {
            Ok(text) => s.set_out(text),
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_frame_json(handle: u32) -> u32 {
        with_session_checked(handle, 0, |s| match s.frame_envelope_json() {
            Ok(text) => s.set_out(text),
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_frame_typed_json(handle: u32) -> u32 {
        with_session_checked(handle, 0, |s| match s.frame_typed_envelope_json() {
            Ok(text) => s.set_out(text),
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_instances_bin_ptr(handle: u32) -> *const u8 {
        with_session(handle, std::ptr::null(), |s| {
            let bytes = s.instances_bin_bytes();
            if bytes.is_empty() {
                std::ptr::null()
            } else {
                bytes.as_ptr()
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_instances_bin_len(handle: u32) -> u32 {
        with_session(handle, 0, |s| {
            u32::try_from(s.instances_bin_bytes().len()).unwrap_or(0)
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_entity_json(handle: u32, entity_idx: u32) -> u32 {
        with_session_checked(handle, 0, |s| match s.entity_json(entity_idx) {
            Ok(text) => s.set_out(text),
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_record_json(handle: u32) -> u32 {
        with_session_checked(handle, 0, |s| match s.record_json() {
            Ok(text) => s.set_out(text),
            Err(e) => {
                set_last_err(&e);
                s.set_err(&e);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_texture_rgba_ptr(handle: u32, key_lo: u32, key_hi: u32) -> *const u8 {
        let key = join_u64(key_lo, key_hi);
        with_session(handle, std::ptr::null(), |s| {
            s.texture_rgba(key).map_or(std::ptr::null(), <[u8]>::as_ptr)
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_texture_rgba_len(handle: u32, key_lo: u32, key_hi: u32) -> u32 {
        let key = join_u64(key_lo, key_hi);
        with_session(handle, 0, |s| {
            s.texture_rgba(key)
                .and_then(|b| u32::try_from(b.len()).ok())
                .unwrap_or(0)
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_custom_mesh_prepare(handle: u32, name_ptr: u32, name_len: u32) -> u32 {
        let name = match read_utf8_arg(name_ptr, name_len) {
            Ok(n) => n,
            Err(e) => {
                record_session_err(handle, &e);
                return 0;
            }
        };
        with_session_checked(handle, 0, |s| {
            if s.prepare_custom_mesh_bytes(&name).is_some() {
                1
            } else {
                let err = Error::path(format!("no custom mesh named `{name}` in last frame"));
                set_last_err(&err);
                s.set_err(&err);
                0
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_custom_mesh_verts_ptr(handle: u32) -> *const u8 {
        with_session(handle, std::ptr::null(), |s| {
            s.custom_mesh_verts_bytes().as_ptr()
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_custom_mesh_verts_len(handle: u32) -> u32 {
        with_session(handle, 0, |s| {
            u32::try_from(s.custom_mesh_verts_bytes().len()).unwrap_or(0)
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_custom_mesh_idx_ptr(handle: u32) -> *const u8 {
        with_session(handle, std::ptr::null(), |s| {
            s.custom_mesh_idx_bytes().as_ptr()
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wasm_custom_mesh_idx_len(handle: u32) -> u32 {
        with_session(handle, 0, |s| {
            u32::try_from(s.custom_mesh_idx_bytes().len()).unwrap_or(0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_frame_envelope_textures_and_custom_meshes_are_deterministic() {
        let mut s1 = Session::new(7, 60).unwrap();
        let mut s2 = Session::new(7, 60).unwrap();

        s1.step(60).unwrap();
        s2.step(60).unwrap();

        let env1_str = s1.frame_envelope_json().unwrap();
        let env2_str = s2.frame_envelope_json().unwrap();
        assert_eq!(env1_str, env2_str);

        let env: Value = serde_json::from_str(&env1_str).unwrap();
        assert_eq!(env["format"], "scrim-frame-v1");
        assert_eq!(env["seed"], "7");
        assert_eq!(env["tick"], 60);
        assert_eq!(env["sim_hash"].as_str().unwrap().len(), 16);
        assert_eq!(env["ir_hash"].as_str().unwrap().len(), 16);

        // Textures in JSON are metadata-only (no `rgba` array), with binary slices available.
        let tex_101 = &env["frame"]["textures"]["101"];
        assert_eq!(tex_101["width"], 32);
        assert_eq!(tex_101["height"], 32);
        assert_eq!(tex_101["has_alpha"], false);
        assert!(tex_101.get("rgba").is_none());
        assert_eq!(tex_101["content_hash"].as_str().unwrap().len(), 32);
        assert_eq!(s1.texture_rgba(TEX_CHASSIS_KEY).unwrap().len(), 32 * 32 * 4);

        let tex_202 = &env["frame"]["textures"]["202"];
        assert_eq!(tex_202["has_alpha"], true);
        assert_eq!(s1.texture_rgba(TEX_DECAL_KEY).unwrap().len(), 32 * 32 * 4);

        // Custom pyramid mesh packs 6 triangles = 18 vertices * 32 bytes & 18 * 4 index bytes.
        let (vlen, ilen) = s1.prepare_custom_mesh_bytes("beacon_pyramid").unwrap();
        assert_eq!(vlen, 18 * 32);
        assert_eq!(ilen, 18 * 4);
        assert_eq!(s1.custom_mesh_verts_bytes().len(), vlen);
        assert_eq!(s1.custom_mesh_idx_bytes().len(), ilen);
    }

    #[test]
    fn seek_preserves_master_entries_and_exported_record_replays_bit_exact_on_native_sim() {
        let mut sess = Session::new(42, 60).unwrap();

        // Inject live actions & commands across ticks 0..=90, including multiple entries on
        // tick 0 and right on the KEYFRAME_INTERVAL boundary (tick 30).
        sess.input("forward", 1.0).unwrap();
        sess.input("boost", 1.0).unwrap();
        sess.step(30).unwrap();
        // Inject Command before Level at tick 30 to also test canonical Level-before-Command ordering.
        sess.command("pulse_cmd", r#"{"strength": 2.5}"#).unwrap();
        sess.input("turn", -0.75).unwrap();
        sess.step(25).unwrap();
        sess.input("boost", -0.0).unwrap(); // negative zero canonicalizes to +0.0
        sess.step(35).unwrap();
        assert_eq!(sess.sim().tick(), 90);

        let hash_90_live = sess.sim().hash().unwrap();
        let env_90: Value = serde_json::from_str(&sess.frame_envelope_json().unwrap()).unwrap();
        let ir_90_live = env_90["ir_hash"].as_str().unwrap().to_owned();

        // Scrub to tick 0 (with tick-0 inputs), current tick (no-op), keyframe boundary 30,
        // and back to 90 -> bit-exact every time!
        sess.seek(0).unwrap();
        assert_eq!(sess.sim().tick(), 0);
        sess.seek(0).unwrap();
        assert_eq!(sess.sim().tick(), 0);
        sess.seek(30).unwrap();
        assert_eq!(sess.sim().tick(), 30);
        sess.seek(30).unwrap();
        assert_eq!(sess.sim().tick(), 30);
        sess.seek(90).unwrap();
        assert_eq!(sess.sim().hash().unwrap(), hash_90_live);
        let env_90_after: Value =
            serde_json::from_str(&sess.frame_envelope_json().unwrap()).unwrap();
        assert_eq!(env_90_after["ir_hash"].as_str().unwrap(), ir_90_live);

        // Verify -0.0 was canonicalized to +0.0 and Level precedes Command at tick 30.
        let rec_json = sess.record_json().unwrap();
        let parsed = InputRecord::parse(&rec_json).unwrap();
        let tick30: Vec<&InputEntry> = parsed
            .entries
            .iter()
            .filter(|e| entry_tick(e) == 30)
            .collect();
        assert_eq!(tick30.len(), 2);
        assert!(matches!(tick30[0], InputEntry::Level(_)));
        assert!(matches!(tick30[1], InputEntry::Command(_)));
        let boost_off = parsed.entries.iter().find_map(|e| match e {
            InputEntry::Level(ev) if ev.action == "boost" && ev.tick == 55 => Some(ev.value),
            _ => None,
        });
        assert_eq!(boost_off.unwrap().to_bits(), 0.0_f32.to_bits());

        // Verify bit-exact parity via BOTH `Session::from_record_json` AND native `Sim::replay`.
        let mut from_rec = Session::from_record_json(&rec_json).unwrap();
        from_rec.step(90).unwrap();
        assert_eq!(from_rec.sim().hash().unwrap(), hash_90_live);

        let native_sim =
            Sim::replay(&build_demo_app(60).unwrap(), &parsed, Vec::new(), 90).unwrap();
        assert_eq!(
            native_sim.hash().unwrap(),
            hash_90_live,
            "browser InputRecord MUST replay bit-identically on native Sim::replay"
        );
    }

    #[test]
    fn branching_live_input_after_seek_truncates_future_entries() {
        let mut sess = Session::new(9, 60).unwrap();
        sess.input("forward", 1.0).unwrap();
        sess.step(40).unwrap();
        sess.command("pulse_cmd", r#"{"strength": 4.0}"#).unwrap();
        sess.step(20).unwrap();
        let old_hash_60 = sess.sim().hash().unwrap();

        // Seek back to tick 25 (before the tick-40 pulse) and inject different input.
        sess.seek(25).unwrap();
        sess.input("turn", 0.9).unwrap();
        sess.step(35).unwrap();
        assert_eq!(sess.sim().tick(), 60);
        assert_ne!(sess.sim().hash().unwrap(), old_hash_60);

        // The tick-40 pulse_cmd must be gone from the exported record.
        let rec = InputRecord::parse(&sess.record_json().unwrap()).unwrap();
        assert!(
            !rec.entries
                .iter()
                .any(|e| matches!(e, InputEntry::Command(c) if c.tick == 40))
        );
        let replayed = Sim::replay(&build_demo_app(60).unwrap(), &rec, Vec::new(), 60).unwrap();
        assert_eq!(replayed.hash().unwrap(), sess.sim().hash().unwrap());
    }

    #[test]
    fn rejected_live_input_or_command_after_seek_does_not_truncate_future_timeline() {
        let mut sess = Session::new(11, 60).unwrap();
        sess.input("forward", 1.0).unwrap();
        sess.step(40).unwrap();
        sess.command("pulse_cmd", r#"{"strength": 3.0}"#).unwrap();
        sess.step(20).unwrap();
        let hash_60 = sess.sim().hash().unwrap();
        let rec_before = sess.record_json().unwrap();

        sess.seek(25).unwrap();
        let hash_25 = sess.sim().hash().unwrap();

        // All rejected calls MUST fail without mutating tick-25 state or erasing tick-40 command.
        assert!(sess.input("unknown_action", 1.0).is_err());
        assert!(sess.input("forward", f32::NAN).is_err());
        assert!(sess.command("unknown_cmd", "{}").is_err());
        assert!(sess.command("pulse_cmd", r#"{"strength": 999.0}"#).is_err());
        assert!(sess.command("pulse_cmd", "not json").is_err());

        assert_eq!(sess.sim().tick(), 25);
        assert_eq!(sess.sim().hash().unwrap(), hash_25);
        assert_eq!(sess.record_json().unwrap(), rec_before);

        // Seeking forward to tick 60 must still reproduce the original tick-40 pulse hash.
        sess.seek(60).unwrap();
        assert_eq!(sess.sim().hash().unwrap(), hash_60);
    }

    #[test]
    fn seek_after_keyframe_pruning_and_u64_max_seed_remain_bit_exact() {
        // Exercise u64::MAX seed preservation in envelope JSON & replay.
        let mut s_max = Session::new(u64::MAX, 60).unwrap();
        s_max.input("forward", 0.5).unwrap();
        s_max.step(10).unwrap();
        let env_max: Value = serde_json::from_str(&s_max.frame_envelope_json().unwrap()).unwrap();
        assert_eq!(env_max["seed"], u64::MAX.to_string());
        let parsed_max = InputRecord::parse(&s_max.record_json().unwrap()).unwrap();
        let native_max =
            Sim::replay(&build_demo_app(60).unwrap(), &parsed_max, Vec::new(), 10).unwrap();
        assert_eq!(native_max.hash().unwrap(), s_max.sim().hash().unwrap());

        // Advance past MAX_KEYFRAMES * KEYFRAME_INTERVAL so pruning runs while keeping tick 0.
        let target = (MAX_KEYFRAMES as u64) * KEYFRAME_INTERVAL + 60;
        let mut s_long = Session::new(5, 60).unwrap();
        s_long.input("forward", 0.8).unwrap();
        s_long.step(target as u32).unwrap();
        assert!(s_long.keyframes.contains_key(&0));
        assert!(s_long.keyframes.len() <= MAX_KEYFRAMES);
        let hash_end = s_long.sim().hash().unwrap();

        // Seek back to early pruned range (tick 15) and back to end -> bit-exact!
        s_long.seek(15).unwrap();
        assert_eq!(s_long.sim().tick(), 15);
        s_long.seek(target).unwrap();
        assert_eq!(s_long.sim().hash().unwrap(), hash_end);
    }

    #[test]
    fn validation_guards_reject_bad_steps_inputs_commands_entities_and_records() {
        let mut sess = Session::new(1, 60).unwrap();
        assert!(sess.step(0).is_err());
        assert!(sess.step(MAX_STEP_TICKS + 1).is_err());
        assert!(sess.seek(MAX_SEEK_TICK + 1).is_err());
        assert!(sess.input("forward", f32::NAN).is_err());
        assert!(sess.input("unknown_action", 1.0).is_err());
        assert!(sess.command("unknown_cmd", "{}").is_err());
        assert!(sess.command("pulse_cmd", r#"{"strength": 999.0}"#).is_err());
        assert!(sess.entity_json(9999).is_err());
        assert!(Session::new(1, 0).is_err());
        assert!(Session::from_record_json("not json").is_err());

        // Reject InputRecord with non-zero command sender `from` (prevents silent parity drift).
        let rec_nonzero_from = InputRecord {
            schema: format!("{:016x}", sess.sim().input_schema()),
            seed: 1,
            tick_hz: 60,
            entries: vec![InputEntry::Command(Command {
                tick: 0,
                from: 2,
                name: "pulse_cmd".to_string(),
                data: json!({"strength": 1.5}),
            })],
        };
        let err = Session::from_record_json(&serde_json::to_string(&rec_nonzero_from).unwrap())
            .err()
            .expect("non-zero Command::from must be rejected");
        assert!(err.message.contains("from=2"));

        // Reject InputRecord exceeding MAX_RECORD_ENTRIES.
        let oversized = InputRecord {
            schema: format!("{:016x}", sess.sim().input_schema()),
            seed: 1,
            tick_hz: 60,
            entries: (0..=MAX_RECORD_ENTRIES)
                .map(|i| {
                    InputEntry::Level(InputEvent {
                        tick: i as u64,
                        action: "forward".to_string(),
                        value: 0.0,
                    })
                })
                .collect(),
        };
        assert!(
            Session::from_record_json(&serde_json::to_string(&oversized).unwrap()).is_err(),
            "oversized InputRecord must be rejected"
        );

        // Valid entity_json on rover entity 0 succeeds.
        let ej: Value = serde_json::from_str(&sess.entity_json(0).unwrap()).unwrap();
        assert_eq!(ej["entity_index"], 0);
        assert!(ej["components"]["rover"].is_object());
    }

    fn parse_dicts(typed_env: &Value) -> InstanceStreamDicts {
        let f = &typed_env["frame"];
        let mut material_ext = BTreeMap::new();
        if let Some(ext_obj) = f.get("material_ext").and_then(Value::as_object) {
            for (k, v) in ext_obj {
                let idx: u32 = k.parse().unwrap();
                let meta: MaterialExtMeta = serde_json::from_value(v.clone()).unwrap();
                material_ext.insert(idx, meta);
            }
        }
        InstanceStreamDicts {
            mesh_dict: serde_json::from_value(f["mesh_dict"].clone()).unwrap(),
            label_dict: serde_json::from_value(f["label_dict"].clone()).unwrap(),
            texture_key_dict: serde_json::from_value(f["texture_key_dict"].clone()).unwrap(),
            material_ext,
        }
    }

    fn assert_typed_matches_json_session(sess: &mut Session) {
        let json_str = sess.frame_envelope_json().unwrap();
        assert!(
            sess.instances_bin_bytes().is_empty(),
            "frame_envelope_json must clear stale typed binary buffer"
        );
        let typed_str = sess.frame_typed_envelope_json().unwrap();
        let bin = sess.instances_bin_bytes().to_vec();

        let env_json: Value = serde_json::from_str(&json_str).unwrap();
        let env_typed: Value = serde_json::from_str(&typed_str).unwrap();

        assert_eq!(env_json["format"], "scrim-frame-v1");
        assert_eq!(env_typed["format"], "scrim-frame-typed-v1");
        assert!(
            env_json["frame"].get("surface_shaders").is_none(),
            "base PBR demo frame should omit empty surface_shaders"
        );
        assert!(
            env_typed["frame"].get("surface_shaders").is_none()
                && env_typed["frame"].get("material_ext").is_none(),
            "base PBR demo typed envelope should omit empty surface_shaders and material_ext"
        );
        for key in [
            "seed",
            "tick_hz",
            "tick",
            "elapsed_s",
            "sim_hash",
            "ir_hash",
            "entries_count",
        ] {
            assert_eq!(env_typed[key], env_json[key], "envelope.{key} mismatch");
        }
        for key in [
            "tick",
            "elapsed_s",
            "camera",
            "environment",
            "sun",
            "point_lights",
            "custom_mesh_names",
            "textures",
        ] {
            assert_eq!(
                env_typed["frame"][key], env_json["frame"][key],
                "frame.{key} mismatch"
            );
        }
        assert!(env_typed["frame"].get("instances").is_none());

        let expected_instances = env_json["frame"]["instances"].as_array().unwrap();
        assert_eq!(
            env_typed["frame"]["instance_count"].as_u64().unwrap() as usize,
            expected_instances.len()
        );
        assert_eq!(
            env_typed["frame"]["stream_version"].as_u64().unwrap() as u32,
            INSTANCE_STREAM_VERSION
        );
        assert_eq!(
            env_typed["frame"]["stream_header_bytes"].as_u64().unwrap() as usize,
            INSTANCE_STREAM_HEADER_BYTES
        );
        assert_eq!(
            env_typed["frame"]["instance_stride_bytes"]
                .as_u64()
                .unwrap() as usize,
            INSTANCE_STREAM_RECORD_STRIDE
        );
        assert_eq!(
            bin.len(),
            INSTANCE_STREAM_HEADER_BYTES + expected_instances.len() * INSTANCE_STREAM_RECORD_STRIDE
        );

        let dicts = parse_dicts(&env_typed);
        let unpacked = unpack_frame_instances_stream(&dicts, &bin).unwrap();
        assert_eq!(unpacked, *expected_instances);
    }

    #[test]
    fn typed_stream_matches_json_envelope_across_steps_commands_and_seeks() {
        let mut sess = Session::new(42, 60).unwrap();
        assert_typed_matches_json_session(&mut sess);

        sess.input("forward", 1.0).unwrap();
        sess.input("boost", 1.0).unwrap();
        sess.step(30).unwrap();
        assert_typed_matches_json_session(&mut sess);

        sess.command("pulse_cmd", r#"{"strength": 2.5}"#).unwrap();
        sess.input("turn", -0.6).unwrap();
        sess.step(30).unwrap();
        assert_typed_matches_json_session(&mut sess);

        // Direct backward & forward seeks must keep exact parity between JSON and typed paths.
        for tick in [0_u64, 15, 30, 60, 0, 60] {
            sess.seek(tick).unwrap();
            assert_typed_matches_json_session(&mut sess);
        }

        // Calling JSON path afterwards clears typed buffer so stale bytes cannot be misread.
        let _ = sess.frame_envelope_json().unwrap();
        assert!(sess.instances_bin_bytes().is_empty());
    }

    #[test]
    fn typed_stream_preserves_high_u64_ids_repeated_ids_all_primitives_and_insert_remove() {
        let mut live_indices = BTreeMap::new();
        live_indices.insert(2_u32, ());
        live_indices.insert(5_u32, ());

        let make_inst = |id: u64,
                         label: &str,
                         mesh: Primitive,
                         pos: Vec3,
                         rot: scrim_core::glam::Quat,
                         scale: Vec3,
                         tex: Option<u64>,
                         cast_shadow: bool| {
            let mut mat = Material {
                albedo: [0.25, 0.5, 0.75, if cast_shadow { 1.0 } else { 0.4 }],
                metallic: 0.35,
                roughness: 0.625,
                emissive: [0.1, 0.2, 0.3],
                checker_scale: if tex.is_none() { 0.5 } else { 0.0 },
                ..Material::default()
            };
            if let Some(k) = tex {
                mat = mat.with_base_color_texture(k, [2.0, -1.0], [0.25, 0.75]);
            }
            let mut inst = Instance::new(id, label, mesh, pos, mat)
                .with_rotation(rot)
                .with_scale(scale)
                .with_cast_shadow(cast_shadow);
            // Exercise exact bit preservation including negative zero in a float slot.
            inst.material.uv_offset[0] = -0.0;
            inst
        };

        let mut reusable_buf = Vec::new();
        let make_frame = |tick: u64, elapsed_s: f64| Frame {
            tick,
            elapsed_s,
            ..Frame::default()
        };

        // 1. Empty frame (0 instances) packs a valid 32-byte header.
        let empty = make_frame(0, 0.0);
        let empty_dicts =
            pack_frame_instances_stream(&empty, &live_indices, &mut reusable_buf).unwrap();
        assert_eq!(reusable_buf.len(), INSTANCE_STREAM_HEADER_BYTES);
        assert!(empty_dicts.mesh_dict.is_empty());
        assert!(empty_dicts.label_dict.is_empty());
        assert!(empty_dicts.texture_key_dict.is_empty());
        assert_eq!(
            unpack_frame_instances_stream(&empty_dicts, &reusable_buf).unwrap(),
            pack_frame_instances_json(&empty, &live_indices).unwrap()
        );

        // 2. Populated frame covering u64 > 2^53, u64::MAX, repeated IDs, all Primitive variants,
        //    Some/None entity_index & texture keys, and both cast_shadow states.
        let mut frame = make_frame(7, 7.0 / 60.0);
        let q1 = scrim_core::glam::Quat::from_xyzw(0.0, 0.70710677, 0.0, 0.70710677);
        let q2 = scrim_core::glam::Quat::from_xyzw(0.5, -0.5, 0.5, 0.5);
        frame.instances = vec![
            make_inst(
                u64::MAX,
                "max_id_cube",
                Primitive::cube(1.0, 2.0, 3.0),
                Vec3::new(1.0, 2.0, 3.0),
                q1,
                Vec3::new(1.0, 1.5, 2.0),
                Some(u64::MAX - 9),
                true,
            ),
            // Repeated ID #1 (u64::MAX - 7)
            make_inst(
                u64::MAX - 7,
                "dup_a",
                Primitive::Sphere {
                    radius: 0.5,
                    segments: 16,
                    rings: 10,
                },
                Vec3::new(-3.0, 0.5, 1.25),
                q2,
                Vec3::splat(1.25),
                None,
                false,
            ),
            make_inst(
                (1_u64 << 53) + 1,
                "above_2_53_plus_1",
                Primitive::Cylinder {
                    radius: 0.4,
                    half_height: 1.2,
                    segments: 12,
                },
                Vec3::new(0.0, 1.0, -2.0),
                scrim_core::glam::Quat::IDENTITY,
                Vec3::ONE,
                Some(TEX_CHASSIS_KEY),
                true,
            ),
            // Repeated ID #2 (same u64::MAX - 7, different position/mesh/material/shadow)
            make_inst(
                u64::MAX - 7,
                "dup_b",
                Primitive::Capsule {
                    radius: 0.25,
                    half_height: 0.75,
                    segments: 12,
                    rings: 6,
                },
                Vec3::new(4.5, 1.5, -0.5),
                q1,
                Vec3::new(0.8, 1.2, 0.8),
                Some(u64::MAX - 9),
                true,
            ),
            make_inst(
                ROVER_ID_BASE + 2, // alive entity_index = Some(2)
                "live_rover",
                Primitive::Plane {
                    half_extents: Vec2::new(6.0, 6.0),
                    subdivisions: 4,
                },
                Vec3::new(0.0, 0.0, 0.0),
                scrim_core::glam::Quat::IDENTITY,
                Vec3::ONE,
                None,
                true,
            ),
            make_inst(
                ORB_ID_BASE + 99, // dead entity -> entity_index = None
                "dead_orb",
                Primitive::Custom("beacon_pyramid".to_string()),
                Vec3::new(2.0, 3.0, 4.0),
                q2,
                Vec3::ONE,
                Some(TEX_DECAL_KEY),
                false,
            ),
            // Repeated ID #3 (same u64::MAX - 7, same label/mesh as #1 to test dict reuse + order)
            make_inst(
                u64::MAX - 7,
                "dup_a",
                Primitive::Sphere {
                    radius: 0.5,
                    segments: 16,
                    rings: 10,
                },
                Vec3::new(9.0, 2.0, -7.0),
                q2,
                Vec3::splat(2.0),
                None,
                true,
            ),
            // Upright billboard cards (duplicate half_extents to verify mesh_dict dedup + exact parity)
            make_inst(
                9_001,
                "foliage_card",
                Primitive::billboard(0.75, 1.25),
                Vec3::new(-2.5, 1.25, 3.0),
                scrim_core::glam::Quat::IDENTITY,
                Vec3::ONE,
                Some(TEX_DECAL_KEY),
                true,
            ),
            make_inst(
                9_002,
                "foliage_card",
                Primitive::billboard(0.75, 1.25),
                Vec3::new(2.5, 1.25, 3.0),
                scrim_core::glam::Quat::IDENTITY,
                Vec3::new(1.5, 1.2, 1.0),
                Some(TEX_DECAL_KEY),
                false,
            ),
            make_inst(
                9_003,
                "foliage_card_tall",
                Primitive::billboard(0.75, 1.5),
                Vec3::new(4.0, 1.5, 3.0),
                scrim_core::glam::Quat::IDENTITY,
                Vec3::ONE,
                Some(TEX_DECAL_KEY),
                true,
            ),
        ];

        let dicts = pack_frame_instances_stream(&frame, &live_indices, &mut reusable_buf).unwrap();
        let unpacked = unpack_frame_instances_stream(&dicts, &reusable_buf).unwrap();
        let expected = pack_frame_instances_json(&frame, &live_indices).unwrap();
        assert_eq!(unpacked, expected);
        assert_eq!(
            dicts
                .mesh_dict
                .iter()
                .filter(|m| matches!(m, Primitive::Billboard { .. }))
                .count(),
            2,
            "identical Primitive::Billboard cards must deduplicate without aliasing distinct extents"
        );
        // Spot-check exact 64-bit decimal IDs and preserved duplicate ordering.
        assert_eq!(unpacked[0]["id"], u64::MAX.to_string());
        assert_eq!(unpacked[1]["id"], (u64::MAX - 7).to_string());
        assert_eq!(unpacked[2]["id"], ((1_u64 << 53) + 1).to_string());
        assert_eq!(unpacked[3]["id"], (u64::MAX - 7).to_string());
        assert_eq!(unpacked[4]["entity_index"], 2);
        assert!(unpacked[5]["entity_index"].is_null());
        assert_eq!(unpacked[6]["id"], (u64::MAX - 7).to_string());
        assert_eq!(unpacked[6]["position"][0], 9.0);
        assert_eq!(unpacked[7]["mesh"]["Billboard"]["half_extents"][0], 0.75);
        assert_eq!(unpacked[8]["mesh"]["Billboard"]["half_extents"][1], 1.25);
        assert_eq!(unpacked[9]["mesh"]["Billboard"]["half_extents"][1], 1.5);
        // Directly verify -0.0 sign bit is preserved verbatim in the packed binary record.
        let uv0_off = INSTANCE_STREAM_HEADER_BYTES + 120;
        assert_eq!(
            u32::from_le_bytes(reusable_buf[uv0_off..uv0_off + 4].try_into().unwrap()),
            (-0.0_f32).to_bits()
        );

        // 3. Insert an instance, pack into the SAME buffer, then remove several and shrink.
        frame.instances.push(make_inst(
            ORB_ID_BASE + 5,
            "inserted_orb",
            Primitive::cube(0.3, 0.3, 0.3),
            Vec3::new(-1.0, 4.0, 1.0),
            scrim_core::glam::Quat::IDENTITY,
            Vec3::ONE,
            Some((1_u64 << 53) + 7),
            true,
        ));
        let dicts_ins =
            pack_frame_instances_stream(&frame, &live_indices, &mut reusable_buf).unwrap();
        assert_eq!(
            reusable_buf.len(),
            INSTANCE_STREAM_HEADER_BYTES + 11 * INSTANCE_STREAM_RECORD_STRIDE
        );
        assert_eq!(
            unpack_frame_instances_stream(&dicts_ins, &reusable_buf).unwrap(),
            pack_frame_instances_json(&frame, &live_indices).unwrap()
        );

        // Remove 5 instances (leaving 6) and ensure reusable buffer trims cleanly with zero residue.
        frame.instances.drain(1..6);
        let dicts_rem =
            pack_frame_instances_stream(&frame, &live_indices, &mut reusable_buf).unwrap();
        assert_eq!(
            reusable_buf.len(),
            INSTANCE_STREAM_HEADER_BYTES + 6 * INSTANCE_STREAM_RECORD_STRIDE
        );
        assert_eq!(
            unpack_frame_instances_stream(&dicts_rem, &reusable_buf).unwrap(),
            pack_frame_instances_json(&frame, &live_indices).unwrap()
        );
    }

    #[test]
    fn typed_stream_payload_size_scales_efficiently_from_demo_to_dense_frames() {
        let mut sess = Session::new(7, 60).unwrap();
        sess.step(15).unwrap();
        let demo_json_len = sess.frame_envelope_json().unwrap().len();
        let demo_typed_meta_len = sess.frame_typed_envelope_json().unwrap().len();
        let demo_typed_total = demo_typed_meta_len + sess.instances_bin_bytes().len();
        assert!(
            demo_typed_total < demo_json_len,
            "typed total ({demo_typed_total} B) should beat JSON ({demo_json_len} B) even on the 14-instance demo"
        );

        // Compare at 1,038 and 4,110 instances (matching Issue #96 benchmark densities).
        let live_indices = BTreeMap::new();
        let mut bin_buf = Vec::new();
        for count in [1_038_usize, 4_110_usize] {
            let mut frame = Frame {
                tick: 60,
                elapsed_s: 1.0,
                ..Frame::default()
            };
            frame.instances.reserve(count);
            for i in 0..count {
                let mesh = match i % 4 {
                    0 => Primitive::cube(0.5, 0.5, 0.5),
                    1 => Primitive::Sphere {
                        radius: 0.35,
                        segments: 12,
                        rings: 8,
                    },
                    2 => Primitive::Cylinder {
                        radius: 0.25,
                        half_height: 0.6,
                        segments: 10,
                    },
                    _ => Primitive::Custom("beacon_pyramid".to_string()),
                };
                let label = match i % 4 {
                    0 => "crate",
                    1 => "orb",
                    2 => "pillar",
                    _ => "beacon",
                };
                let mat = Material {
                    albedo: [0.3, 0.6, 0.9, 1.0],
                    metallic: 0.2,
                    roughness: 0.5,
                    emissive: [0.0, 0.0, 0.0],
                    ..Material::default()
                }
                .with_base_color_texture(TEX_CHASSIS_KEY, [1.0, 1.0], [0.0, 0.0]);
                let x = (i % 64) as f32 * 1.5;
                let z = (i / 64) as f32 * 1.5;
                frame.instances.push(Instance::new(
                    (1_u64 << 53) + (i as u64) + 1,
                    label,
                    mesh,
                    Vec3::new(x, 0.5, z),
                    mat,
                ));
            }

            let json_instances = pack_frame_instances_json(&frame, &live_indices).unwrap();
            let json_bytes = serde_json::to_string(&json_instances).unwrap().len();

            let dicts = pack_frame_instances_stream(&frame, &live_indices, &mut bin_buf).unwrap();
            let dict_json_bytes = serde_json::to_string(&json!({
                "mesh_dict": dicts.mesh_dict,
                "label_dict": dicts.label_dict,
                "texture_key_dict": dicts.texture_key_dict,
            }))
            .unwrap()
            .len();
            let typed_total_bytes = dict_json_bytes + bin_buf.len();

            // Verify >3x wire reduction and bounded dictionary metadata.
            assert!(
                dict_json_bytes < 2048,
                "deduplicated dicts for {count} instances should stay tiny, got {dict_json_bytes} B"
            );
            assert!(
                typed_total_bytes * 3 < json_bytes,
                "at {count} instances expected >3x wire reduction: typed={typed_total_bytes} B vs json={json_bytes} B"
            );

            // Verify full round-trip parity at 1,038 instances.
            if count == 1_038 {
                let unpacked = unpack_frame_instances_stream(&dicts, &bin_buf).unwrap();
                assert_eq!(unpacked, json_instances);
            }
        }
    }

    #[test]
    fn typed_stream_decoder_and_packer_reject_malformed_inputs() {
        let mut live_indices = BTreeMap::new();
        live_indices.insert(u32::MAX, ());

        // Packer must reject entity_index colliding with INSTANCE_STREAM_NONE_U32 sentinel.
        let mut bad_frame = Frame::default();
        bad_frame.instances.push(Instance::new(
            ORB_ID_BASE + u64::from(u32::MAX),
            "sentinel_collision",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material::default(),
        ));
        let mut buf = Vec::new();
        assert!(
            pack_frame_instances_stream(&bad_frame, &live_indices, &mut buf).is_err(),
            "entity_index == u32::MAX must be rejected rather than aliasing None sentinel"
        );

        // Build one valid single-instance stream to mutate for negative decoder tests.
        let empty_live = BTreeMap::new();
        let mut ok_frame = Frame::default();
        ok_frame.instances.push(Instance::new(
            77,
            "box",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material::default().with_base_color_texture(TEX_CHASSIS_KEY, [1.0, 1.0], [0.0, 0.0]),
        ));
        let dicts = pack_frame_instances_stream(&ok_frame, &empty_live, &mut buf).unwrap();
        assert!(unpack_frame_instances_stream(&dicts, &buf).is_ok());

        // Truncated header
        assert!(unpack_frame_instances_stream(&dicts, &buf[..16]).is_err());

        // Wrong magic
        let mut m = buf.clone();
        m[0] = b'X';
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // Wrong version
        let mut m = buf.clone();
        m[4..8].copy_from_slice(&2_u32.to_le_bytes());
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // Wrong stride
        let mut m = buf.clone();
        m[12..16].copy_from_slice(&64_u32.to_le_bytes());
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // Non-zero header flags
        let mut m = buf.clone();
        m[28..32].copy_from_slice(&1_u32.to_le_bytes());
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // Dictionary length mismatches
        let mut bad_dicts = dicts.clone();
        bad_dicts.mesh_dict.clear();
        assert!(unpack_frame_instances_stream(&bad_dicts, &buf).is_err());
        let mut bad_dicts = dicts.clone();
        bad_dicts.label_dict.clear();
        assert!(unpack_frame_instances_stream(&bad_dicts, &buf).is_err());
        let mut bad_dicts = dicts.clone();
        bad_dicts.texture_key_dict.clear();
        assert!(unpack_frame_instances_stream(&bad_dicts, &buf).is_err());

        // Truncated payload & trailing garbage
        assert!(unpack_frame_instances_stream(&dicts, &buf[..buf.len() - 4]).is_err());
        let mut m = buf.clone();
        m.extend_from_slice(&[0; 4]);
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // Unknown per-instance flag bit
        let mut m = buf.clone();
        m[INSTANCE_STREAM_HEADER_BYTES + 24..INSTANCE_STREAM_HEADER_BYTES + 28]
            .copy_from_slice(&(1_u32 << 1).to_le_bytes());
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // Non-zero per-instance reserved word
        let mut m = buf.clone();
        m[INSTANCE_STREAM_HEADER_BYTES + 28..INSTANCE_STREAM_HEADER_BYTES + 32]
            .copy_from_slice(&1_u32.to_le_bytes());
        assert!(unpack_frame_instances_stream(&dicts, &m).is_err());

        // OOB mesh_idx, label_idx, base_color_tex_idx
        for off in [12_usize, 16, 20] {
            let mut m = buf.clone();
            m[INSTANCE_STREAM_HEADER_BYTES + off..INSTANCE_STREAM_HEADER_BYTES + off + 4]
                .copy_from_slice(&99_u32.to_le_bytes());
            assert!(unpack_frame_instances_stream(&dicts, &m).is_err());
        }
    }
}
