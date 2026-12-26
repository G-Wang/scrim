//! Core reflected simulation types registered automatically on every [`App`]:
//! - [`Time`]: scaled game clock (`scale`, `paused`, `elapsed`) — zero wall time.
//! - Transform hierarchy: [`Transform`] (local) + optional [`Parent`] + optional
//!   [`BoneOffset`] → resolved into [`GlobalTransform`] by the `core::transforms`
//!   system with O(N) cycle detection and minimal change-stamp propagation.
//! - Scene/asset descriptors: [`AttachToBone`], [`Name`], [`MeshKind`], [`Mesh`].

use crate::ctx::Ctx;
use crate::sim::App;
use crate::{Entity, Error, reflect, reflect_enum};
use scrim_math::glam::{Mat4, Quat, Vec3};
use std::collections::BTreeMap;

reflect! {
    /// Simulation game clock resource.
    ///
    /// Gameplay systems step by `ctx.dt() = fixed_dt * time.scale` (`0.0` while
    /// `time.paused`). Hit-stop and slow motion adjust `scale`, taking effect on
    /// the next tick. Wall-clock time never enters simulation state.
    pub struct Time {
        /// Multiplier applied to the fixed step (`0.0` pauses game time without toggling `paused`).
        pub scale: f32 [0.0..=1000.0] = 1.0,
        /// When `true`, `ctx.dt()` is `0.0` and `elapsed` stands still while input commands still deliver.
        pub paused: bool = false,
        /// Cumulative scaled game seconds elapsed since tick 0.
        pub elapsed: f64 ["s"] [0.0..] = 0.0,
    }
}

reflect! {
    /// Local spatial transform relative to an optional [`Parent`] (or world origin).
    pub struct Transform {
        pub translation: Vec3 ["m"] = Vec3::ZERO,
        pub rotation: Quat = Quat::IDENTITY,
        pub scale: Vec3 = Vec3::ONE,
    }
}

reflect! {
    /// Attaches this entity's [`Transform`] beneath `entity`'s [`GlobalTransform`].
    pub struct Parent {
        pub entity: Entity,
    }
}

reflect! {
    /// World-space transform matrix resolved by the `core::transforms` system.
    pub struct GlobalTransform {
        pub matrix: Mat4 = Mat4::IDENTITY,
    }
}

reflect! {
    /// Requests attachment to a named bone on the parent's skeleton.
    pub struct AttachToBone {
        pub bone: String,
    }
}

reflect! {
    /// Model-space bone transform inserted between the parent's [`GlobalTransform`]
    /// and this entity's local [`Transform`].
    pub struct BoneOffset {
        pub matrix: Mat4 = Mat4::IDENTITY,
    }
}

reflect! {
    /// Human/agent-readable entity label for scene lookup and trace inspection.
    pub struct Name {
        pub name: String,
    }
}

reflect_enum! {
    /// Drawable geometry primitive kind for scene rendering.
    pub enum MeshKind { Box, Ring, Gltf }
}

reflect! {
    /// Renderable mesh descriptor attached to an entity with a [`GlobalTransform`].
    pub struct Mesh {
        pub kind: MeshKind,
        pub size: Vec3 ["m"],
        pub radius: [f32; 2] ["m"],
        pub height: [f32; 2] ["m"],
        pub bottom: bool,
        pub path: String,
        pub overrides: String,
        pub material: String,
        pub offset: Vec3 ["m"],
    }
}

impl Transform {
    /// Constructs a local transform translated to `translation` with identity
    /// rotation and unit scale.
    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::default()
        }
    }

    /// Composes the 4×4 local transform matrix (`T * R * S`).
    #[inline]
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// Registers all core types and the `core::transforms` hierarchy system on `app`.
pub(crate) fn register(app: &mut App) {
    app.resource(Time::default())
        .component::<Transform>()
        .component::<Parent>()
        .component::<GlobalTransform>()
        .component::<AttachToBone>()
        .component::<BoneOffset>()
        .component::<Name>()
        .component::<Mesh>();
    app.system("core::transforms", propagate_transforms)
        .doc("resolves Transform (+ Parent, BoneOffset) into GlobalTransform in parent-before-child order")
        .reads::<Transform>()
        .reads::<Parent>()
        .reads::<BoneOffset>()
        .writes::<GlobalTransform>();
}

#[inline]
fn mat4_bit_eq(a: Mat4, b: Mat4) -> bool {
    a.to_cols_array()
        .iter()
        .zip(b.to_cols_array().iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Resolves local [`Transform`] hierarchies into [`GlobalTransform`] in
/// deterministic parent-before-child order.
///
/// - Uses O(N) memoized DFS to detect cycles, dead parents, and parents missing
///   [`Transform`] before mutating [`GlobalTransform`].
/// - Removes orphaned [`GlobalTransform`] rows whose entities no longer hold
///   [`Transform`].
/// - Only mutates (`DerefMut`) existing [`GlobalTransform`] entries when the
///   resulting matrix bits actually changed, preserving minimal dirty stamps.
fn propagate_transforms(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let local = ctx.read::<Transform>()?;
    let parents = ctx.read::<Parent>()?;
    let bones = ctx.read::<BoneOffset>()?;
    let mut global = ctx.write::<GlobalTransform>()?;

    let n = local.len();
    if n == 0 {
        let stale: Vec<Entity> = global.entities().to_vec();
        for e in stale {
            global.remove(e);
        }
        return Ok(());
    }

    // Map Entity -> dense slot in `local` for O(N log N) memoized depth calculation.
    let mut slot_of: BTreeMap<Entity, usize> = BTreeMap::new();
    for (i, &e) in local.entities().iter().enumerate() {
        slot_of.insert(e, i);
    }

    // state: 0 = unvisited, 1 = visiting (on active stack), 2 = resolved.
    let mut state = vec![0u8; n];
    let mut depths = vec![0u32; n];
    let mut stack: Vec<(usize, Option<usize>)> = Vec::new();

    for start in 0..n {
        if state[start] == 2 {
            continue;
        }
        let mut cur = start;
        loop {
            if state[cur] == 2 {
                break;
            }
            if state[cur] == 1 {
                let e = local.entities()[cur];
                return Err(Error::system(format!(
                    "entity {} (generation {}) is part of a Parent cycle",
                    e.index, e.generation
                )));
            }
            state[cur] = 1;
            let e = local.entities()[cur];
            match parents.get(e) {
                None => {
                    depths[cur] = 0;
                    state[cur] = 2;
                    break;
                }
                Some(p) => {
                    if !ctx.is_alive(p.entity) {
                        return Err(Error::system(format!(
                            "entity {}'s parent [{}, {}] is not alive",
                            e.index, p.entity.index, p.entity.generation
                        )));
                    }
                    let Some(&parent_slot) = slot_of.get(&p.entity) else {
                        return Err(Error::system(format!(
                            "entity {}'s parent {} has no Transform",
                            e.index, p.entity.index
                        )));
                    };
                    stack.push((cur, Some(parent_slot)));
                    cur = parent_slot;
                }
            }
        }
        while let Some((node, parent_opt)) = stack.pop() {
            let p_slot = parent_opt.expect("pushed node always has a parent");
            depths[node] = depths[p_slot].saturating_add(1);
            state[node] = 2;
        }
    }

    // Remove orphaned GlobalTransform rows only after all hierarchy checks pass.
    let stale: Vec<Entity> = global
        .entities()
        .iter()
        .copied()
        .filter(|&e| !local.contains(e))
        .collect();
    for e in stale {
        global.remove(e);
    }

    let mut order: Vec<(u32, usize, Entity)> = Vec::with_capacity(n);
    for (i, &e) in local.entities().iter().enumerate() {
        order.push((depths[i], i, e));
    }
    order.sort_unstable();

    for (_, _, e) in order {
        let local_m = local.get(e).expect("entity in local").matrix();
        let world_m = match parents.get(e) {
            Some(p) => {
                let pm = global.get(p.entity).map_or(Mat4::IDENTITY, |g| g.matrix);
                let bone_m = bones.get(e).map_or(Mat4::IDENTITY, |b| b.matrix);
                pm * bone_m * local_m
            }
            None => local_m,
        };
        match global.get_mut(e) {
            Some(mut g) => {
                // Compare exact bits so `-0.0` vs `+0.0` stays deterministic and
                // unchanged rows never bump their change stamp.
                if !mat4_bit_eq(g.matrix, world_m) {
                    g.matrix = world_m;
                }
            }
            None => global.insert(e, GlobalTransform { matrix: world_m }),
        }
    }
    Ok(())
}
