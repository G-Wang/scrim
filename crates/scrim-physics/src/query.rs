//! Deterministic read-only spatial queries (`raycast_world`, `overlap_aabb`,
//! `overlap_sphere`) against a [`scrim_core::World`].
//!
//! All results are canonically ordered by `(toi, Entity)` or `Entity` so queries
//! produce identical hits across `x86_64` and `arm64`.

use crate::geometry::{Aabb3, WorldShape, collide_shapes, raycast_shape, try_normalize_vec3};
use crate::physics_err;
use crate::types::{Collider, validate_transform};
use scrim_core::glam::Vec3;
use scrim_core::{Entity, Error, Transform, World};

/// Nearest raycast intersection returned by [`raycast_world`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaycastHit {
    pub entity: Entity,
    /// Distance along the unit ray direction from `origin` (`0.0 <= toi <= max_dist`).
    pub toi: f32,
    /// World-space impact point (`origin + unit_dir * toi`).
    pub point: Vec3,
    /// Unit outward surface normal at the impact point.
    pub normal: Vec3,
}

/// Casts a ray from `origin` along `direction` (normalized internally) up to `max_dist`
/// against all entities in `world` holding both [`Transform`] and [`Collider`] whose
/// `layer & mask != 0`.
///
/// Ties at identical `toi` break deterministically by `(entity.index, entity.generation)`.
pub fn raycast_world(
    world: &World,
    origin: Vec3,
    direction: Vec3,
    max_dist: f32,
    mask: u32,
    include_sensors: bool,
) -> Result<Option<RaycastHit>, Error> {
    if !origin.is_finite() || !direction.is_finite() {
        return Err(physics_err(
            "raycast_world: `origin` and `direction` must be finite",
        ));
    }
    if !max_dist.is_finite() || max_dist < 0.0 {
        return Err(physics_err(format!(
            "raycast_world: `max_dist` = {max_dist} must be finite and >= 0.0"
        )));
    }
    let Some(dir) = try_normalize_vec3(direction) else {
        return Err(physics_err(
            "raycast_world: `direction` must have non-zero finite length",
        ));
    };
    if mask == 0 {
        return Ok(None);
    }

    let transforms = world.try_column::<Transform>()?;
    let colliders = world.try_column::<Collider>()?;
    let mut entities: Vec<Entity> = colliders.entities().to_vec();
    entities.sort_unstable();

    let mut best: Option<RaycastHit> = None;
    for entity in entities {
        let Some(col) = colliders.get(entity) else {
            continue;
        };
        if (col.layer & mask) == 0 || (col.sensor && !include_sensors) {
            continue;
        }
        let Some(tf) = transforms.get(entity) else {
            continue;
        };
        col.validate(entity)?;
        let rot = validate_transform(entity, tf)?;
        let shape = WorldShape::from_pose(tf.translation, rot, col);
        if let Some((raw_toi, normal)) = raycast_shape(origin, dir, max_dist, shape) {
            let toi = if raw_toi == 0.0 { 0.0 } else { raw_toi };
            let take = match best {
                None => true,
                Some(cur) => toi < cur.toi || (toi == cur.toi && entity < cur.entity),
            };
            if take {
                best = Some(RaycastHit {
                    entity,
                    toi,
                    point: origin + dir * toi,
                    normal,
                });
            }
        }
    }

    Ok(best)
}

/// Returns all entities whose collider world AABB overlaps `query_aabb` and matches
/// `mask`, sorted canonically by [`Entity`].
pub fn overlap_aabb(
    world: &World,
    query_aabb: Aabb3,
    mask: u32,
    include_sensors: bool,
) -> Result<Vec<Entity>, Error> {
    if !query_aabb.min.is_finite() || !query_aabb.max.is_finite() {
        return Err(physics_err("overlap_aabb: query AABB must be finite"));
    }
    if query_aabb.min.x > query_aabb.max.x
        || query_aabb.min.y > query_aabb.max.y
        || query_aabb.min.z > query_aabb.max.z
    {
        return Err(physics_err("overlap_aabb: query AABB has min > max"));
    }
    if mask == 0 {
        return Ok(Vec::new());
    }

    let transforms = world.try_column::<Transform>()?;
    let colliders = world.try_column::<Collider>()?;
    let mut entities: Vec<Entity> = colliders.entities().to_vec();
    entities.sort_unstable();
    let mut hits = Vec::new();

    for entity in entities {
        let Some(col) = colliders.get(entity) else {
            continue;
        };
        if (col.layer & mask) == 0 || (col.sensor && !include_sensors) {
            continue;
        }
        let Some(tf) = transforms.get(entity) else {
            continue;
        };
        col.validate(entity)?;
        let rot = validate_transform(entity, tf)?;
        let aabb = WorldShape::from_pose(tf.translation, rot, col).aabb();
        if aabb.overlaps(&query_aabb) {
            hits.push(entity);
        }
    }

    Ok(hits)
}

/// Returns all entities whose exact narrowphase shape overlaps the sphere
/// `(center, radius)` and matches `mask`, sorted canonically by [`Entity`].
pub fn overlap_sphere(
    world: &World,
    center: Vec3,
    radius: f32,
    mask: u32,
    include_sensors: bool,
) -> Result<Vec<Entity>, Error> {
    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return Err(physics_err(
            "overlap_sphere: `center` must be finite and `radius` must be finite and > 0.0",
        ));
    }
    if mask == 0 {
        return Ok(Vec::new());
    }

    let query_shape = WorldShape::Sphere { center, radius };
    let query_aabb = query_shape.aabb();
    let transforms = world.try_column::<Transform>()?;
    let colliders = world.try_column::<Collider>()?;
    let mut entities: Vec<Entity> = colliders.entities().to_vec();
    entities.sort_unstable();
    let mut hits = Vec::new();

    for entity in entities {
        let Some(col) = colliders.get(entity) else {
            continue;
        };
        if (col.layer & mask) == 0 || (col.sensor && !include_sensors) {
            continue;
        }
        let Some(tf) = transforms.get(entity) else {
            continue;
        };
        col.validate(entity)?;
        let rot = validate_transform(entity, tf)?;
        let shape = WorldShape::from_pose(tf.translation, rot, col);
        if shape.aabb().overlaps(&query_aabb) && collide_shapes(query_shape, shape).is_some() {
            hits.push(entity);
        }
    }

    Ok(hits)
}
