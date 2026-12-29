//! Zero-asset 3D deterministic courtyard sandbox (`scrim-sandbox`).
//!
//! Demonstrates Scrim's full `sim -> view` contract:
//! - Deterministic ECS simulation (`Rover`, `SandboxConfig`, `SandboxTelemetry`,
//!   `InspectOrder`, `BeaconPulseEvent`) using `scrim_math::{dmath, spatial}`.
//! - Pure read-only [`extract_scene`] (`fn(&Sim) -> Result<Frame, Error>`)
//!   building a 3D PBR scene with checkerboard ground, corner bollards, metallic
//!   central beacon pillar, custom 4-sided pyramid tip, pulsing cyan point light,
//!   translucent energy shield, and two patrolling grounded rovers.
//! - Zero-global visual CLI verbs (`clip`, `inspect`, `img-diff`) wired in one
//!   line via [`scrim_render::render_verbs!`].

#![forbid(unsafe_code)]

use scrim::{Game, Verb};
use scrim_core::glam::{Vec2, Vec3};
use scrim_core::{App, Assertion, Ctx, Entity, Error, Plugin, Sim, Value, reflect, reflect_enum};
use scrim_math::{dmath, spatial};
use scrim_render::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, MeshData, PointLight,
    Primitive, Vertex,
};
use serde_json::json;
use std::f32::consts::TAU;

reflect_enum! {
    /// Patrol mode assigned to autonomous courtyard rovers.
    pub enum RoverMode {
        Patrol,
        Boost,
        Hold,
    }
}

reflect! {
    /// Autonomous 3D courtyard rover orbiting the central beacon.
    pub struct Rover {
        pub slot: u32 [0..=15] = 0,
        pub angle: f32 ["rad"] [-100_000.0..=100_000.0] = 0.0,
        pub orbit_radius: f32 ["m"] [0.5..=12.0] = 4.6,
        pub angular_speed: f32 ["rad/s"] [-10.0..=10.0] = 0.85,
        pub pos: Vec3 ["m"] [-50.0..=50.0] = Vec3::ZERO,
        pub yaw: f32 ["rad"] [-100_000.0..=100_000.0] = 0.0,
        pub mode: RoverMode = RoverMode::Patrol,
        pub moving: bool = true,
    }
}

reflect! {
    /// Runtime courtyard configuration, including toggleable visual regression switches
    /// for demonstrating Scrim's closed-loop visual invariants.
    pub struct SandboxConfig {
        /// When true, lifts `rover_0` 0.85m above the floor (caught by `grounded`).
        pub rover_hover_bug: bool = false,
        /// When true, pulls `rover_0` into the central beacon pillar (caught by `no_overlap`).
        pub rover_clip_pillar: bool = false,
        /// When true, halts rover orbital motion (caught by `motion` when camera is also frozen).
        pub rover_freeze: bool = false,
        /// When true, locks camera orbit angle (used with `rover_freeze` to test `motion`).
        pub camera_freeze: bool = false,
        /// When true, aims camera away from the courtyard (caught by `visible`).
        pub camera_misaimed: bool = false,
        pub beacon_pulse_hz: f32 ["Hz"] [0.1..=10.0] = 1.0,
        pub orbit_speed_scale: f32 [0.0..=5.0] = 1.0,
    }
}

reflect! {
    /// Simulation telemetry counters tracked across ticks.
    pub struct SandboxTelemetry {
        pub steps: u64 = 0,
        pub boost_ticks: u64 = 0,
        pub orders_applied: u32 = 0,
        pub min_beacon_clearance: f32 ["m"] [0.0..=100.0] = 100.0,
    }
}

reflect! {
    /// Typed reflected command adjusting rover mode and speed multiplier.
    pub struct InspectOrder {
        pub mode: RoverMode = RoverMode::Patrol,
        pub speed_scale: f32 [0.1..=4.0] = 1.0,
    }
}

reflect! {
    /// Emitted periodically as the central beacon pulses.
    pub struct BeaconPulseEvent {
        pub intensity: f32 [0.0..=20.0] = 1.0,
    }
}

const BEACON_RADIUS: f32 = 0.75;
const ROVER_HALF_X: f32 = 0.70;
const ROVER_HALF_Y: f32 = 0.40;
const ROVER_HALF_Z: f32 = 0.90;
const ROVER_BOUND_RADIUS: f32 = 0.95;

fn rover_pose(
    slot: u32,
    angle: f32,
    orbit_radius: f32,
    angular_speed: f32,
    cfg: &SandboxConfig,
) -> (Vec3, f32) {
    let radius = if slot == 0 && cfg.rover_clip_pillar {
        0.65
    } else {
        orbit_radius
    };
    let y_base = if slot == 0 && cfg.rover_hover_bug {
        0.85
    } else {
        0.0
    };
    let (s, c) = dmath::sin_cos(angle);
    let pos = Vec3::new(radius * c, y_base, radius * s);
    // Tangent direction along increasing angle is (-sin, 0, cos); negate when orbiting backward.
    let dir_sign = if angular_speed >= 0.0 { 1.0 } else { -1.0 };
    let tx = -s * dir_sign;
    let tz = c * dir_sign;
    let yaw = dmath::atan2(tx, tz);
    (pos, yaw)
}

fn spawn_sandbox(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let cfg = ctx.res::<SandboxConfig>()?.clone();
    let specs = [
        (0u32, 0.35_f32, 4.6_f32, 0.85_f32),
        (1u32, 3.50_f32, 7.2_f32, -0.62_f32),
    ];
    let mut min_clear = 100.0_f32;
    for (slot, angle, orbit_radius, angular_speed) in specs {
        let e = ctx.spawn()?;
        let (pos, yaw) = rover_pose(slot, angle, orbit_radius, angular_speed, &cfg);
        let radial = dmath::hypot(pos.x, pos.z);
        let clearance = dmath::max(radial - BEACON_RADIUS - ROVER_BOUND_RADIUS, 0.0);
        min_clear = dmath::min(min_clear, clearance);
        ctx.insert(
            e,
            Rover {
                slot,
                angle,
                orbit_radius,
                angular_speed,
                pos,
                yaw,
                mode: RoverMode::Patrol,
                moving: !cfg.rover_freeze,
            },
        )?;
    }
    ctx.res_mut::<SandboxTelemetry>()?.min_beacon_clearance = min_clear;
    Ok(())
}

fn step_sandbox(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let boost = ctx.action("boost") > 0.5;

    let mut cfg = ctx.res_mut::<SandboxConfig>()?;
    let mut order_mode: Option<RoverMode> = None;
    let mut orders_applied = 0u32;
    for order in ctx.commands::<InspectOrder>()? {
        order_mode = Some(order.mode);
        cfg.orbit_speed_scale = dmath::clamp(order.speed_scale, 0.0, 5.0);
        orders_applied = orders_applied.saturating_add(1);
    }
    let cfg_snap = cfg.clone();
    drop(cfg);

    let speed_mult = if boost {
        cfg_snap.orbit_speed_scale * 1.65
    } else {
        cfg_snap.orbit_speed_scale
    };

    // Snapshot & update via `par_each_mut` so `[sim.determinism]` exercises scoped parallel parity.
    let mut snapshot: Vec<(Entity, Rover)> = {
        let col = ctx.read::<Rover>()?;
        col.iter().map(|(e, r)| (e, r.clone())).collect()
    };
    ctx.par_each_mut(&mut snapshot, |_idx, (_e, r)| {
        if let Some(mode) = order_mode {
            r.mode = mode;
        }
        let active = !cfg_snap.rover_freeze && r.mode != RoverMode::Hold;
        r.moving = active;
        if active {
            let mode_scale = if r.mode == RoverMode::Boost {
                1.35
            } else {
                1.0
            };
            r.angle = spatial::wrap(
                r.angle + r.angular_speed * speed_mult * mode_scale * dt,
                0.0,
                TAU,
            );
        }
        let (pos, yaw) = rover_pose(r.slot, r.angle, r.orbit_radius, r.angular_speed, &cfg_snap);
        r.pos = pos;
        r.yaw = yaw;
    });

    let mut min_clear = 100.0_f32;
    {
        let mut col = ctx.write::<Rover>()?;
        for (e, updated) in snapshot {
            let radial = dmath::hypot(updated.pos.x, updated.pos.z);
            let clearance = dmath::max(radial - BEACON_RADIUS - ROVER_BOUND_RADIUS, 0.0);
            min_clear = dmath::min(min_clear, clearance);
            ctx.derive("beacon_clearance", e, clearance);
            if let Some(mut dst) = col.get_mut(e) {
                *dst = updated;
            }
        }
    }

    {
        let mut tel = ctx.res_mut::<SandboxTelemetry>()?;
        tel.steps = tel.steps.saturating_add(1);
        if boost {
            tel.boost_ticks = tel.boost_ticks.saturating_add(1);
        }
        tel.orders_applied = tel.orders_applied.saturating_add(orders_applied);
        tel.min_beacon_clearance = dmath::min(tel.min_beacon_clearance, min_clear);
    }

    if ctx.every(0.5, 1) {
        let t = ctx.elapsed() as f32;
        let pulse = 2.2 + 0.8 * dmath::sin(t * TAU * cfg_snap.beacon_pulse_hz);
        ctx.send(BeaconPulseEvent {
            intensity: dmath::clamp(pulse, 0.0, 20.0),
        })?;
    }

    Ok(())
}

/// Builds a deterministic custom 4-sided pyramid mesh (base at `y = 0.0`, apex at `y = height`)
/// with outward counter-clockwise winding and exact unit face normals.
fn build_beacon_pyramid(half_base: f32, height: f32) -> MeshData {
    let r = half_base;
    let bl = Vec3::new(-r, 0.0, r);
    let br = Vec3::new(r, 0.0, r);
    let tr = Vec3::new(r, 0.0, -r);
    let tl = Vec3::new(-r, 0.0, -r);
    let apex = Vec3::new(0.0, height, 0.0);

    let mut vertices = Vec::with_capacity(18);
    let mut indices = Vec::with_capacity(18);
    let mut push_tri = |a: Vec3, b: Vec3, c: Vec3| {
        let n = (b - a).cross(c - a).normalize();
        let base_idx = vertices.len() as u32;
        vertices.push(Vertex::new(a.to_array(), n.to_array(), [0.0, 0.0]));
        vertices.push(Vertex::new(b.to_array(), n.to_array(), [1.0, 0.0]));
        vertices.push(Vertex::new(c.to_array(), n.to_array(), [0.5, 1.0]));
        indices.extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
    };

    // 4 outward-facing triangular sides (CCW right-handed).
    push_tri(bl, br, apex);
    push_tri(br, tr, apex);
    push_tri(tr, tl, apex);
    push_tri(tl, bl, apex);
    // Outward-facing bottom cap (-Y).
    push_tri(tl, tr, br);
    push_tri(tl, br, bl);

    MeshData { vertices, indices }
}

/// Pure read-only `Sim -> Frame` render extractor (`ExtractFn`) for `scrim-sandbox`.
///
/// Never mutates simulation state; deterministic bit-for-bit across `x86_64` and `arm64`.
pub fn extract_scene(sim: &Sim) -> Result<Frame, Error> {
    let mut frame = Frame::from_sim(sim)?;
    let t = frame.elapsed_s as f32;
    let cfg = sim.world.try_resource::<SandboxConfig>()?;
    let rovers = sim.world.try_column::<Rover>()?;
    let anim_t = if cfg.rover_freeze { 0.0 } else { t };

    // Gentle deterministic camera orbit revealing the twilight sky horizon while
    // keeping the central beacon and both patrolling rovers unclipped.
    let cam_angle = if cfg.camera_freeze {
        0.42
    } else {
        0.42 + t * 0.22
    };
    let (cam_s, cam_c) = dmath::sin_cos(cam_angle);
    let cam_eye = Vec3::new(17.5 * cam_s, 6.2, 17.5 * cam_c);
    frame.camera = if cfg.camera_misaimed {
        Camera {
            eye: cam_eye,
            target: Vec3::new(45.0, 26.0, 45.0),
            up: Vec3::Y,
            fov_y_deg: 46.0,
            near: 0.1,
            far: 200.0,
        }
    } else {
        Camera {
            eye: cam_eye,
            target: Vec3::new(0.0, 1.15, 0.0),
            up: Vec3::Y,
            fov_y_deg: 46.0,
            near: 0.1,
            far: 200.0,
        }
    };

    frame.environment = Environment {
        sky_top: [0.03, 0.08, 0.24],
        sky_horizon: [0.18, 0.30, 0.48],
        ground_color: [0.025, 0.03, 0.04],
        ambient_intensity: 0.42,
        fog_color: [0.14, 0.22, 0.36],
        fog_density: 0.005,
        transparent_background: false,
    };
    frame.sun = DirectionalLight {
        direction: Vec3::new(-0.56, -0.62, -0.55),
        color: [1.0, 0.92, 0.80],
        intensity: 3.1,
        casts_shadow: true,
        shadow_bounds: None,
        shadow_bias: None,
        shadow_cascade: None,
        light_filter: None,
    };

    // Pulsing cyan beacon point light (freezes cleanly with `rover_freeze`).
    let pulse = 2.6 + 0.9 * dmath::sin(anim_t * TAU * cfg.beacon_pulse_hz);
    frame.point_lights.push(PointLight {
        position: Vec3::new(0.0, 4.1, 0.0),
        color: [0.18, 0.88, 1.0],
        intensity: dmath::max(pulse, 0.2),
        range: 18.0,
        casts_shadow: false,
    });

    // Register custom 4-sided beacon spire tip mesh.
    frame.custom_meshes.insert(
        "beacon_pyramid".to_string(),
        build_beacon_pyramid(0.62, 1.35),
    );

    // 1. Dark slate checkerboard courtyard floor (`y = 0.0`, 24m x 24m) + metallic perimeter curbs.
    frame.instances.push(
        Instance::new(
            1,
            "ground_courtyard",
            Primitive::Plane {
                half_extents: Vec2::new(12.0, 12.0),
                subdivisions: 4,
            },
            Vec3::ZERO,
            Material {
                albedo: [0.042, 0.048, 0.062, 1.0],
                metallic: 0.06,
                roughness: 0.72,
                emissive: [0.0, 0.0, 0.0],
                checker_scale: 0.5,
                ..Default::default()
            },
        )
        .with_cast_shadow(false),
    );
    let curb_mat = Material::metal_srgb(0.42, 0.46, 0.54, 0.34);
    let curbs = [
        (
            40u64,
            "curb_north",
            Primitive::cube(12.0, 0.18, 0.22),
            Vec3::new(0.0, 0.18, -11.78),
        ),
        (
            41u64,
            "curb_south",
            Primitive::cube(12.0, 0.18, 0.22),
            Vec3::new(0.0, 0.18, 11.78),
        ),
        (
            42u64,
            "curb_west",
            Primitive::cube(0.22, 0.18, 11.56),
            Vec3::new(-11.78, 0.18, 0.0),
        ),
        (
            43u64,
            "curb_east",
            Primitive::cube(0.22, 0.18, 11.56),
            Vec3::new(11.78, 0.18, 0.0),
        ),
    ];
    for (id, label, prim, pos) in curbs {
        frame
            .instances
            .push(Instance::new(id, label, prim, pos, curb_mat));
    }

    // 2. Central metallic beacon pillar (`min.y = 0.0`, `max.y = 3.2`) + glowing custom pyramid tip.
    frame.instances.push(Instance::new(
        2,
        "beacon_pillar",
        Primitive::Cylinder {
            radius: BEACON_RADIUS,
            half_height: 1.6,
            segments: 24,
        },
        Vec3::new(0.0, 1.6, 0.0),
        Material::metal_srgb(0.80, 0.85, 0.92, 0.22),
    ));
    frame.instances.push(
        Instance::new(
            3,
            "beacon_tip",
            Primitive::Custom("beacon_pyramid".to_string()),
            Vec3::new(0.0, 3.2, 0.0),
            Material::emissive(0.14, 0.86, 1.0, 1.6),
        )
        .with_rotation(spatial::quat_from_yaw(anim_t * 0.9)),
    );

    // 3. Four grounded perimeter bollards (`min.y = 0.0`) with warm amber lantern spheres.
    let corners = [
        (-8.5_f32, -8.5_f32),
        (8.5_f32, -8.5_f32),
        (8.5_f32, 8.5_f32),
        (-8.5_f32, 8.5_f32),
    ];
    for (idx, (cx, cz)) in corners.iter().enumerate() {
        let base_id = 10 + (idx as u64) * 2;
        frame.instances.push(Instance::new(
            base_id,
            format!("bollard_{idx}"),
            Primitive::Cylinder {
                radius: 0.42,
                half_height: 0.75,
                segments: 18,
            },
            Vec3::new(*cx, 0.75, *cz),
            Material::metal_srgb(0.56, 0.61, 0.68, 0.28),
        ));
        frame.instances.push(Instance::new(
            base_id + 1,
            format!("lantern_{idx}"),
            Primitive::sphere(0.22),
            Vec3::new(*cx, 1.72, *cz),
            Material::emissive(1.0, 0.64, 0.16, 1.35),
        ));
    }

    // 4. Framed translucent cyan energy shield glass panel (`min.y = 0.0`, clear of beacon & rover lanes).
    frame.instances.push(
        Instance::new(
            30,
            "energy_shield",
            Primitive::cube(1.6, 1.35, 0.08),
            Vec3::new(0.0, 1.35, -2.0),
            Material {
                albedo: [0.10, 0.62, 0.96, 0.36],
                metallic: 0.12,
                roughness: 0.10,
                emissive: [0.03, 0.16, 0.26],
                checker_scale: 0.0,
                ..Default::default()
            },
        )
        .with_cast_shadow(false),
    );
    let post_mat = Material::metal_srgb(0.62, 0.68, 0.76, 0.26);
    for (idx, sx) in [-1.68_f32, 1.68_f32].iter().enumerate() {
        frame.instances.push(Instance::new(
            31 + idx as u64,
            format!("shield_post_{idx}"),
            Primitive::Cylinder {
                radius: 0.10,
                half_height: 1.40,
                segments: 14,
            },
            Vec3::new(*sx, 1.40, -2.0),
            post_mat,
        ));
    }

    // 5. Patrolling rovers (grounded chassis `rover_0`/`rover_1`, sensor turret, bumper wheels, and forward visor).
    let rover_palette = [
        Material::matte_srgb(0.92, 0.34, 0.14, 0.38), // Vivid terracotta-orange rover 0
        Material::matte_srgb(0.14, 0.78, 0.58, 0.38), // Vivid emerald-teal rover 1
    ];
    let wheel_mat = Material::matte_srgb(0.16, 0.18, 0.21, 0.80);
    for (_entity, r) in rovers.iter() {
        let id_base = 100 + u64::from(r.slot) * 10;
        let rot = spatial::quat_from_yaw(r.yaw);
        let mat = rover_palette[(r.slot as usize) % rover_palette.len()];
        let body_center = Vec3::new(r.pos.x, r.pos.y + ROVER_HALF_Y, r.pos.z);

        frame.instances.push(
            Instance::new(
                id_base,
                format!("rover_{}", r.slot),
                Primitive::cube(ROVER_HALF_X, ROVER_HALF_Y, ROVER_HALF_Z),
                body_center,
                mat,
            )
            .with_rotation(rot),
        );

        // Mounted cylindrical sensor turret (label does NOT start with `rover` so `grounded:rover*`
        // targets only rover hulls).
        frame.instances.push(
            Instance::new(
                id_base + 1,
                format!("turret_{}", r.slot),
                Primitive::Cylinder {
                    radius: 0.28,
                    half_height: 0.16,
                    segments: 16,
                },
                Vec3::new(r.pos.x, r.pos.y + ROVER_HALF_Y * 2.0 + 0.16, r.pos.z),
                Material::metal_srgb(0.78, 0.83, 0.90, 0.22),
            )
            .with_rotation(rot),
        );

        // Glowing forward headlight strip rotated with the rover heading.
        let fwd_offset = spatial::quat_rotate_vec3(rot, Vec3::new(0.0, 0.08, ROVER_HALF_Z + 0.03));
        frame.instances.push(
            Instance::new(
                id_base + 2,
                format!("visor_{}", r.slot),
                Primitive::cube(0.42, 0.10, 0.04),
                body_center + fwd_offset,
                Material::emissive(1.0, 0.92, 0.50, 1.5),
            )
            .with_rotation(rot),
        );

        // Grounded side wheel pods framing the rover silhouette (label prefix `wheel_`).
        for (w_idx, sx) in [-ROVER_HALF_X - 0.08, ROVER_HALF_X + 0.08]
            .iter()
            .enumerate()
        {
            let pod_offset = spatial::quat_rotate_vec3(rot, Vec3::new(*sx, -0.18, 0.0));
            frame.instances.push(
                Instance::new(
                    id_base + 3 + w_idx as u64,
                    format!("wheel_{}_{w_idx}", r.slot),
                    Primitive::cube(0.10, 0.22, 0.72),
                    body_center + pod_offset,
                    wheel_mat,
                )
                .with_rotation(rot),
            );
        }
    }

    Ok(frame)
}

fn assert_beacon_clearance(sim: &Sim, params: &Value) -> Result<Value, Error> {
    let raw = params.get("min_clearance").ok_or_else(|| {
        Error::path("sandbox::all_rovers_clear_of_beacon requires float parameter `min_clearance`")
    })?;
    let min_req = raw.as_f64().ok_or_else(|| {
        Error::path(format!(
            "sandbox::all_rovers_clear_of_beacon `min_clearance` must be a number, got {raw}"
        ))
    })? as f32;
    let tel = sim.world.try_resource::<SandboxTelemetry>()?;
    Ok(json!({
        "pass": tel.min_beacon_clearance >= min_req,
        "min_beacon_clearance": tel.min_beacon_clearance,
        "min_required": min_req,
    }))
}

static ASSERTIONS: &[Assertion] = &[Assertion {
    name: "all_rovers_clear_of_beacon",
    params: "{ min_clearance: f32 }",
    doc: "Assert all rovers maintained at least `min_clearance` meters from the central beacon pillar",
    f: assert_beacon_clearance,
}];

fn build_plugin(app: &mut App) {
    app.component::<Rover>()
        .resource(SandboxConfig::default())
        .resource(SandboxTelemetry::default())
        .event::<BeaconPulseEvent>()
        .action("boost", "Hold to accelerate rover patrol orbits")
        .command::<InspectOrder>("Adjust rover patrol mode and orbital speed scale");

    app.system("sandbox::spawn", spawn_sandbox)
        .reads::<SandboxConfig>()
        .writes::<Rover>()
        .writes::<SandboxTelemetry>();

    app.system("sandbox::step", step_sandbox)
        .writes::<SandboxConfig>()
        .writes::<Rover>()
        .writes::<SandboxTelemetry>()
        .emits::<BeaconPulseEvent>();

    app.schedule(
        r#"
        startup = ["sandbox::spawn"]
        [[tick]]
        name = "sandbox::step"
        "#,
    )
    .expect("valid sandbox schedule");
}

/// Core `sandbox` simulation plugin.
pub static PLUGIN: Plugin = Plugin {
    name: "sandbox",
    doc: "Zero-asset 3D deterministic courtyard sandbox",
    build: build_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};

/// Standard visual CLI verbs (`clip`, `inspect`, `img-diff`) wired with zero globals.
pub static VERBS: &[Verb] = scrim_render::render_verbs!(extract_scene);

/// Top-level `scrim::Game` descriptor for `scrim-sandbox`.
pub static GAME: Game = Game {
    name: "scrim-sandbox",
    doc: "Zero-asset 3D Scrim courtyard sandbox with headless PBR clip capture and visual invariants",
    plugins: &[&PLUGIN],
    verbs: VERBS,
    root: ".",
};
