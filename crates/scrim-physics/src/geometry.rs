//! Deterministic 3D collision shapes, exact narrowphase solvers (all 6
//! Sphere/Box/Capsule primitive pairs), and analytic ray intersections.
//!
//! Every calculation executes strictly through portable scalar arithmetic and
//! `scrim_math::{dmath, spatial}` with zero platform `libm`, hardware FMA, or
//! banned `glam` SIMD reductions so results match bit-for-bit on `x86_64` and `arm64`.

use crate::types::{Collider, ShapeKind};
use scrim_core::glam::{Quat, Vec3};
use scrim_math::{dmath, spatial};

pub use crate::sweep::{CapsuleSphereSweepHit, SWEEP_TANGENT_TOLERANCE, sweep_capsule_sphere};

/// Axis-aligned 3D bounding box (`min <= max` component-wise).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb3 {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb3 {
    /// Returns `true` if `self` and `other` overlap on all three axes (inclusive).
    #[inline]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Expands the AABB uniformly on all axes by `margin`.
    #[inline]
    pub fn expand(&self, margin: f32) -> Self {
        let m = Vec3::splat(margin);
        Self {
            min: self.min - m,
            max: self.max + m,
        }
    }

    /// Union bounding box containing both `self` and `other`.
    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: vec3_min(self.min, other.min),
            max: vec3_max(self.max, other.max),
        }
    }
}

/// Narrowphase contact result between shape `A` and shape `B`.
///
/// Convention: `normal` is always a unit vector pointing from `B` toward `A`
/// (the direction to push `A` to resolve penetration), and `depth >= 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactManifold {
    pub normal: Vec3,
    pub point: Vec3,
    pub depth: f32,
}

impl ContactManifold {
    /// Flips contact orientation so `A` and `B` are swapped (`normal -> -normal`).
    #[inline]
    pub fn flipped(self) -> Self {
        Self {
            normal: -self.normal,
            point: self.point,
            depth: self.depth,
        }
    }
}

/// World-space geometric representation of a [`Collider`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WorldShape {
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Box {
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
    Cylinder {
        center: Vec3,
        half_height: f32,
        radius: f32,
        rotation: Quat,
    },
}

impl WorldShape {
    /// Builds a [`WorldShape`] from world translation, normalized unit quaternion `rot`, and `collider`.
    pub fn from_pose(translation: Vec3, rot: Quat, collider: &Collider) -> Self {
        let center = translation + spatial::quat_rotate_vec3(rot, collider.offset);
        match collider.shape {
            ShapeKind::Sphere => Self::Sphere {
                center,
                radius: collider.radius,
            },
            ShapeKind::Box => Self::Box {
                center,
                half_extents: collider.half_extents,
                rotation: rot,
            },
            ShapeKind::Capsule => {
                let up = spatial::quat_rotate_vec3(rot, Vec3::Y) * collider.half_height;
                Self::Capsule {
                    a: center - up,
                    b: center + up,
                    radius: collider.radius,
                }
            }
            ShapeKind::Cylinder => Self::Cylinder {
                center,
                half_height: collider.half_height,
                radius: collider.radius,
                rotation: rot,
            },
        }
    }

    /// Translates the world shape by `delta`.
    #[inline]
    pub fn translated(self, delta: Vec3) -> Self {
        match self {
            Self::Sphere { center, radius } => Self::Sphere {
                center: center + delta,
                radius,
            },
            Self::Box {
                center,
                half_extents,
                rotation,
            } => Self::Box {
                center: center + delta,
                half_extents,
                rotation,
            },
            Self::Capsule { a, b, radius } => Self::Capsule {
                a: a + delta,
                b: b + delta,
                radius,
            },
            Self::Cylinder {
                center,
                half_height,
                radius,
                rotation,
            } => Self::Cylinder {
                center: center + delta,
                half_height,
                radius,
                rotation,
            },
        }
    }

    /// Computes the tight world-space [`Aabb3`] enclosing this shape.
    ///
    /// Precondition: any `WorldShape::Box::rotation` or `WorldShape::Cylinder::rotation` is a unit quaternion.
    pub fn aabb(&self) -> Aabb3 {
        match *self {
            Self::Sphere { center, radius } => Aabb3 {
                min: center - Vec3::splat(radius),
                max: center + Vec3::splat(radius),
            },
            Self::Box {
                center,
                half_extents: he,
                rotation: rot,
            } => {
                let ax = spatial::quat_rotate_vec3(rot, Vec3::X);
                let ay = spatial::quat_rotate_vec3(rot, Vec3::Y);
                let az = spatial::quat_rotate_vec3(rot, Vec3::Z);
                let ext = Vec3::new(
                    ax.x.abs() * he.x + ay.x.abs() * he.y + az.x.abs() * he.z,
                    ax.y.abs() * he.x + ay.y.abs() * he.y + az.y.abs() * he.z,
                    ax.z.abs() * he.x + ay.z.abs() * he.y + az.z.abs() * he.z,
                );
                Aabb3 {
                    min: center - ext,
                    max: center + ext,
                }
            }
            Self::Capsule { a, b, radius } => {
                let r = Vec3::splat(radius);
                Aabb3 {
                    min: vec3_min(a, b) - r,
                    max: vec3_max(a, b) + r,
                }
            }
            Self::Cylinder {
                center,
                half_height,
                radius,
                rotation,
            } => crate::cylinder::cylinder_aabb(center, half_height, radius, rotation),
        }
    }

    /// Returns the lowest Y coordinate of the shape (`min_y`, matching [`Self::aabb`]'s `min.y`
    /// bit-for-bit) and its representative bottom contact point.
    ///
    /// When a face, edge, or segment lies flush with horizontal (`|sin(tilt)| <= 1e-3` and
    /// vertical span `<= 1e-4 m`), the horizontal `(x, z)` coordinate is projected from the
    /// shape center onto the flush support patch (yielding exact `(center.x, center.z)` whenever
    /// the center's plumb line lies within the support face/segment, eliminating both corner
    /// lever arms and small-tilt inverted-pendulum drift on `90°`-rotated or resting shapes on
    /// `PhysicsConfig::floor_y` under `ANGULAR_PLUGIN`), while genuinely tilted corners/edges and
    /// overhanging slender shapes retain their exact lever arm. Note that projection is relative
    /// to the shape's geometric center (`WorldShape::from_pose` shifts `center` by
    /// `Collider::offset`, so a resting body with non-zero horizontal `Collider::offset` retains
    /// the torque from its offset).
    ///
    /// Preconditions:
    /// - Any `WorldShape::Box::rotation` or `WorldShape::Cylinder::rotation` is a unit quaternion.
    /// - All shape extents (`half_extents` components, `radius`, `half_height`) are non-negative
    ///   and finite.
    pub fn lowest_point(&self) -> Vec3 {
        match *self {
            Self::Sphere { center, radius } => Vec3::new(
                crate::angular::canon_f32(center.x),
                center.y - radius,
                crate::angular::canon_f32(center.z),
            ),
            Self::Box {
                center,
                half_extents: he,
                rotation: rot,
            } => {
                let axes = [
                    spatial::quat_rotate_vec3(rot, Vec3::X),
                    spatial::quat_rotate_vec3(rot, Vec3::Y),
                    spatial::quat_rotate_vec3(rot, Vec3::Z),
                ];
                let ext = [he.x, he.y, he.z];
                let min_y = center.y
                    - (axes[0].y.abs() * ext[0]
                        + axes[1].y.abs() * ext[1]
                        + axes[2].y.abs() * ext[2]);
                let is_flat = [
                    is_floor_axis_flat(axes[0].y, ext[0]),
                    is_floor_axis_flat(axes[1].y, ext[1]),
                    is_floor_axis_flat(axes[2].y, ext[2]),
                ];
                let flat_count = (is_flat[0] as u8) + (is_flat[1] as u8) + (is_flat[2] as u8);
                let (px, pz) = match flat_count {
                    2 => {
                        let f = if !is_flat[0] {
                            0
                        } else if !is_flat[1] {
                            1
                        } else {
                            2
                        };
                        let u = (f + 1) % 3;
                        let v = (f + 2) % 3;
                        let sf = if axes[f].y > 0.0 { -ext[f] } else { ext[f] };
                        let denom = axes[f].y.abs();
                        if denom > 1e-7 {
                            let t = ext[f] / denom;
                            let raw_u = -t * axes[u].y;
                            let raw_v = -t * axes[v].y;
                            if raw_u.abs() <= ext[u] && raw_v.abs() <= ext[v] {
                                (center.x, center.z)
                            } else {
                                let su = dmath::clamp(raw_u, -ext[u], ext[u]);
                                let sv = dmath::clamp(raw_v, -ext[v], ext[v]);
                                let local_p = (axes[f] * sf + axes[u] * su) + axes[v] * sv;
                                let p = center + local_p;
                                (p.x, p.z)
                            }
                        } else {
                            (center.x, center.z)
                        }
                    }
                    1 => {
                        let u = if is_flat[0] {
                            0
                        } else if is_flat[1] {
                            1
                        } else {
                            2
                        };
                        let f1 = (u + 1) % 3;
                        let f2 = (u + 2) % 3;
                        let s1 = if axes[f1].y > 0.0 { -ext[f1] } else { ext[f1] };
                        let s2 = if axes[f2].y > 0.0 { -ext[f2] } else { ext[f2] };
                        let d_fixed = axes[f1] * s1 + axes[f2] * s2;
                        let au = axes[u];
                        let horiz_sq = au.x * au.x + au.z * au.z;
                        let su = if horiz_sq > 1e-7 {
                            let raw_u = -(d_fixed.x * au.x + d_fixed.z * au.z) / horiz_sq;
                            dmath::clamp(raw_u, -ext[u], ext[u])
                        } else {
                            0.0
                        };
                        let local_p = d_fixed + au * su;
                        let p = center + local_p;
                        (p.x, p.z)
                    }
                    3 => (center.x, center.z),
                    _ => {
                        let s0 = if axes[0].y > 0.0 { -ext[0] } else { ext[0] };
                        let s1 = if axes[1].y > 0.0 { -ext[1] } else { ext[1] };
                        let s2 = if axes[2].y > 0.0 { -ext[2] } else { ext[2] };
                        let local_p = (axes[0] * s0 + axes[1] * s1) + axes[2] * s2;
                        let p = center + local_p;
                        (p.x, p.z)
                    }
                };
                Vec3::new(
                    crate::angular::canon_f32(px),
                    min_y,
                    crate::angular::canon_f32(pz),
                )
            }
            Self::Capsule { a, b, radius } => {
                let min_y = dmath::min(a.y, b.y) - radius;
                let dy = (a.y - b.y).abs();
                let seg_len = vec3_len(b - a);
                let (x, z) = if dy <= FLOOR_FLAT_HEIGHT_EPS && dy <= FLOOR_FLAT_SIN_EPS * seg_len {
                    (a.x * 0.5 + b.x * 0.5, a.z * 0.5 + b.z * 0.5)
                } else if a.y < b.y {
                    (a.x, a.z)
                } else {
                    (b.x, b.z)
                };
                Vec3::new(
                    crate::angular::canon_f32(x),
                    min_y,
                    crate::angular::canon_f32(z),
                )
            }
            Self::Cylinder {
                center,
                half_height,
                radius,
                rotation,
            } => crate::cylinder::cylinder_lowest_point(center, half_height, radius, rotation),
        }
    }
}

/// Vertical span tolerance (`m`) for treating a face, edge, or segment as flush with horizontal.
pub(crate) const FLOOR_FLAT_HEIGHT_EPS: f32 = 1e-4;
/// Dimensionless `|sin(tilt)|` tolerance so tiny shapes tilted sharply are never classified as flush.
pub(crate) const FLOOR_FLAT_SIN_EPS: f32 = 1e-3;

#[inline]
fn is_floor_axis_flat(axis_y: f32, half_extent: f32) -> bool {
    let ay = axis_y.abs();
    ay <= FLOOR_FLAT_SIN_EPS && 2.0 * ay * half_extent <= FLOOR_FLAT_HEIGHT_EPS
}

// ---------------------------------------------------------------------------
// Deterministic scalar Vec3 utilities (zero clippy-banned glam/f32 calls)
// ---------------------------------------------------------------------------

#[inline]
pub fn vec3_min(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        dmath::min(a.x, b.x),
        dmath::min(a.y, b.y),
        dmath::min(a.z, b.z),
    )
}

#[inline]
pub fn vec3_max(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        dmath::max(a.x, b.x),
        dmath::max(a.y, b.y),
        dmath::max(a.z, b.z),
    )
}

#[inline]
pub fn vec3_clamp(v: Vec3, lo: Vec3, hi: Vec3) -> Vec3 {
    Vec3::new(
        dmath::clamp(v.x, lo.x, hi.x),
        dmath::clamp(v.y, lo.y, hi.y),
        dmath::clamp(v.z, lo.z, hi.z),
    )
}

#[inline]
pub fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

#[inline]
pub fn vec3_len_sq(v: Vec3) -> f32 {
    vec3_dot(v, v)
}

#[inline]
pub fn vec3_len(v: Vec3) -> f32 {
    vec3_len_sq(v).sqrt()
}

#[inline]
pub fn try_normalize_vec3(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let m = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
    if m <= 1e-12 || !m.is_finite() {
        return None;
    }
    let scaled = Vec3::new(v.x / m, v.y / m, v.z / m);
    let len = vec3_len(scaled);
    if len > 0.0 && len.is_finite() {
        let out = Vec3::new(scaled.x / len, scaled.y / len, scaled.z / len);
        out.is_finite().then_some(out)
    } else {
        None
    }
}

#[inline]
pub fn clamp_vec3_length(v: Vec3, max_len: f32) -> Vec3 {
    if !v.is_finite() {
        return v;
    }
    if max_len.is_nan() {
        return Vec3::splat(f32::NAN);
    }
    if max_len <= 0.0 {
        return Vec3::ZERO;
    }
    if !max_len.is_finite() {
        return v;
    }
    let m = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
    if m == 0.0 {
        return v;
    }
    // Prescale by `v / m` (never `v * (1.0 / m)`) so both tiny subnormals (`1e-40`)
    // and huge vectors (`1e25`) normalize cleanly into `[1.0, sqrt(3)]` without overflow.
    let scaled = Vec3::new(v.x / m, v.y / m, v.z / m);
    let scaled_len = vec3_len(scaled);
    if !scaled_len.is_finite() || scaled_len <= 0.0 {
        return v;
    }
    if scaled_len > max_len / m {
        let factor = max_len / scaled_len;
        Vec3::new(scaled.x * factor, scaled.y * factor, scaled.z * factor)
    } else {
        v
    }
}

// ---------------------------------------------------------------------------
// Narrowphase dispatch (all 6 Sphere/Box/Capsule combinations)
// ---------------------------------------------------------------------------

/// Computes a deterministic [`ContactManifold`] between `shape_a` and `shape_b`,
/// returning `None` if separated (`depth <= 0.0`).
///
/// The returned `normal` always points from `shape_b` toward `shape_a`.
pub fn collide_shapes(shape_a: WorldShape, shape_b: WorldShape) -> Option<ContactManifold> {
    match (shape_a, shape_b) {
        (
            WorldShape::Sphere {
                center: ca,
                radius: ra,
            },
            WorldShape::Sphere {
                center: cb,
                radius: rb,
            },
        ) => collide_sphere_sphere(ca, ra, cb, rb),

        (
            WorldShape::Sphere { center, radius },
            WorldShape::Box {
                center: bc,
                half_extents: bh,
                rotation: br,
            },
        ) => collide_sphere_box(center, radius, bc, bh, br),

        (
            WorldShape::Box {
                center: bc,
                half_extents: bh,
                rotation: br,
            },
            WorldShape::Sphere { center, radius },
        ) => collide_sphere_box(center, radius, bc, bh, br).map(ContactManifold::flipped),

        (
            WorldShape::Box {
                center: ca,
                half_extents: ha,
                rotation: ra,
            },
            WorldShape::Box {
                center: cb,
                half_extents: hb,
                rotation: rb,
            },
        ) => collide_box_box(ca, ha, ra, cb, hb, rb),

        (
            WorldShape::Capsule { a, b, radius: ra },
            WorldShape::Sphere {
                center: cs,
                radius: rs,
            },
        ) => collide_capsule_sphere(a, b, ra, cs, rs),

        (
            WorldShape::Sphere {
                center: cs,
                radius: rs,
            },
            WorldShape::Capsule { a, b, radius: ra },
        ) => collide_capsule_sphere(a, b, ra, cs, rs).map(ContactManifold::flipped),

        (
            WorldShape::Capsule {
                a: a0,
                b: a1,
                radius: ra,
            },
            WorldShape::Capsule {
                a: b0,
                b: b1,
                radius: rb,
            },
        ) => collide_capsule_capsule(a0, a1, ra, b0, b1, rb),

        (
            WorldShape::Capsule { a, b, radius },
            WorldShape::Box {
                center: bc,
                half_extents: bh,
                rotation: br,
            },
        ) => collide_capsule_box(a, b, radius, bc, bh, br),

        (
            WorldShape::Box {
                center: bc,
                half_extents: bh,
                rotation: br,
            },
            WorldShape::Capsule { a, b, radius },
        ) => collide_capsule_box(a, b, radius, bc, bh, br).map(ContactManifold::flipped),

        (
            WorldShape::Sphere { center, radius },
            WorldShape::Cylinder {
                center: cc,
                half_height: chh,
                radius: cr,
                rotation: crot,
            },
        ) => crate::cylinder::collide_sphere_cylinder(center, radius, cc, cr, chh, crot),

        (
            WorldShape::Cylinder {
                center: cc,
                half_height: chh,
                radius: cr,
                rotation: crot,
            },
            WorldShape::Sphere { center, radius },
        ) => crate::cylinder::collide_sphere_cylinder(center, radius, cc, cr, chh, crot)
            .map(ContactManifold::flipped),

        (
            WorldShape::Capsule { a, b, radius },
            WorldShape::Cylinder {
                center: cc,
                half_height: chh,
                radius: cr,
                rotation: crot,
            },
        ) => crate::cylinder::collide_capsule_cylinder(a, b, radius, cc, cr, chh, crot),

        (
            WorldShape::Cylinder {
                center: cc,
                half_height: chh,
                radius: cr,
                rotation: crot,
            },
            WorldShape::Capsule { a, b, radius },
        ) => crate::cylinder::collide_capsule_cylinder(a, b, radius, cc, cr, chh, crot)
            .map(ContactManifold::flipped),

        (
            WorldShape::Cylinder {
                center: cc,
                half_height: chh,
                radius: cr,
                rotation: crot,
            },
            WorldShape::Box {
                center: bc,
                half_extents: bh,
                rotation: br,
            },
        ) => crate::cylinder::collide_cylinder_box(cc, cr, chh, crot, bc, bh, br),

        (
            WorldShape::Box {
                center: bc,
                half_extents: bh,
                rotation: br,
            },
            WorldShape::Cylinder {
                center: cc,
                half_height: chh,
                radius: cr,
                rotation: crot,
            },
        ) => crate::cylinder::collide_cylinder_box(cc, cr, chh, crot, bc, bh, br)
            .map(ContactManifold::flipped),

        (
            WorldShape::Cylinder {
                center: ca,
                half_height: hha,
                radius: ra,
                rotation: qa,
            },
            WorldShape::Cylinder {
                center: cb,
                half_height: hhb,
                radius: rb,
                rotation: qb,
            },
        ) => crate::cylinder::collide_cylinder_cylinder(ca, ra, hha, qa, cb, rb, hhb, qb),
    }
}

/// Analytic floor plane collision (`y = floor_y`, normal `+Y`).
pub fn collide_shape_floor(shape: WorldShape, floor_y: f32) -> Option<ContactManifold> {
    let low = shape.lowest_point();
    let depth = floor_y - low.y;
    if depth > 0.0 {
        Some(ContactManifold {
            normal: Vec3::Y,
            point: Vec3::new(low.x, floor_y, low.z),
            depth,
        })
    } else {
        None
    }
}

/// 1. Sphere vs. Sphere (normal from B to A).
pub fn collide_sphere_sphere(ca: Vec3, ra: f32, cb: Vec3, rb: f32) -> Option<ContactManifold> {
    let delta = ca - cb;
    let dist_sq = vec3_len_sq(delta);
    let r_sum = ra + rb;
    if dist_sq >= r_sum * r_sum {
        return None;
    }
    let dist = dist_sq.sqrt();
    let (normal, depth) = if dist > 1e-6 {
        (delta * (1.0 / dist), r_sum - dist)
    } else {
        (Vec3::Y, r_sum)
    };
    let point = cb + normal * (rb - depth * 0.5);
    Some(ContactManifold {
        normal,
        point,
        depth,
    })
}

/// 2. Sphere vs. Oriented Box (normal from Box B toward Sphere A).
///
/// Precondition: `box_rot` is a unit quaternion.
pub fn collide_sphere_box(
    sphere_center: Vec3,
    radius: f32,
    box_center: Vec3,
    half_extents: Vec3,
    box_rot: Quat,
) -> Option<ContactManifold> {
    let inv_rot = box_rot.conjugate();
    let local_c = spatial::quat_rotate_vec3(inv_rot, sphere_center - box_center);
    let clamped = vec3_clamp(local_c, -half_extents, half_extents);
    let diff = local_c - clamped;
    let dist_sq = vec3_len_sq(diff);

    if dist_sq > 1e-12 {
        if dist_sq >= radius * radius {
            return None;
        }
        let dist = dist_sq.sqrt();
        let local_n = diff * (1.0 / dist);
        let normal = spatial::quat_rotate_vec3(box_rot, local_n);
        let point = box_center + spatial::quat_rotate_vec3(box_rot, clamped);
        return Some(ContactManifold {
            normal,
            point,
            depth: radius - dist,
        });
    }

    // Sphere center lies inside (or exactly on surface of) the box: push out along nearest face.
    let dx = half_extents.x - local_c.x.abs();
    let dy = half_extents.y - local_c.y.abs();
    let dz = half_extents.z - local_c.z.abs();

    let (local_n, local_pt, face_dist) = if dy <= dx && dy <= dz {
        let sy = if local_c.y >= 0.0 { 1.0 } else { -1.0 };
        (
            Vec3::new(0.0, sy, 0.0),
            Vec3::new(local_c.x, sy * half_extents.y, local_c.z),
            dy,
        )
    } else if dx <= dz {
        let sx = if local_c.x >= 0.0 { 1.0 } else { -1.0 };
        (
            Vec3::new(sx, 0.0, 0.0),
            Vec3::new(sx * half_extents.x, local_c.y, local_c.z),
            dx,
        )
    } else {
        let sz = if local_c.z >= 0.0 { 1.0 } else { -1.0 };
        (
            Vec3::new(0.0, 0.0, sz),
            Vec3::new(local_c.x, local_c.y, sz * half_extents.z),
            dz,
        )
    };

    let depth = face_dist + radius;
    if depth <= 0.0 {
        return None;
    }
    Some(ContactManifold {
        normal: spatial::quat_rotate_vec3(box_rot, local_n),
        point: box_center + spatial::quat_rotate_vec3(box_rot, local_pt),
        depth,
    })
}

/// Clips a convex 3D polygon (`buf[..len]`) against half-space `dot(p, plane_n) <= plane_d`.
fn clip_poly_plane(input: &[Vec3], output: &mut [Vec3; 16], plane_n: Vec3, plane_d: f32) -> usize {
    if input.is_empty() {
        return 0;
    }
    let mut out_len = 0usize;
    let mut s = input[input.len() - 1];
    let mut ds = vec3_dot(s, plane_n) - plane_d;
    for &e in input {
        let de = vec3_dot(e, plane_n) - plane_d;
        let s_in = ds <= 0.0;
        let e_in = de <= 0.0;
        if s_in && e_in {
            if out_len < output.len() {
                output[out_len] = e;
                out_len += 1;
            }
        } else if s_in && !e_in {
            let denom = ds - de;
            let t = if denom.abs() > 1e-12 {
                dmath::clamp(ds / denom, 0.0, 1.0)
            } else {
                0.0
            };
            if out_len < output.len() {
                output[out_len] = s + (e - s) * t;
                out_len += 1;
            }
        } else if !s_in && e_in {
            let denom = ds - de;
            let t = if denom.abs() > 1e-12 {
                dmath::clamp(ds / denom, 0.0, 1.0)
            } else {
                0.0
            };
            if out_len < output.len() {
                output[out_len] = s + (e - s) * t;
                out_len += 1;
            }
            if out_len < output.len() {
                output[out_len] = e;
                out_len += 1;
            }
        }
        s = e;
        ds = de;
    }
    out_len
}

/// Computes the exact contact patch centroid between a reference OBB face and the
/// most anti-parallel incident face of the other OBB via Sutherland–Hodgman clipping.
#[allow(clippy::too_many_arguments)]
fn box_face_contact_point(
    ref_c: Vec3,
    ref_axes: &[Vec3; 3],
    ref_ext: &[f32; 3],
    ref_axis_idx: usize,
    ref_n: Vec3,
    inc_c: Vec3,
    inc_axes: &[Vec3; 3],
    inc_ext: &[f32; 3],
) -> Vec3 {
    // 1. Find the incident face on `inc` most anti-parallel to `ref_n`.
    let mut best_inc_axis = 0usize;
    let mut best_abs_dot = -1.0_f32;
    let mut best_dot = 0.0_f32;
    for (k, &axis) in inc_axes.iter().enumerate() {
        let d = vec3_dot(axis, ref_n);
        let ad = d.abs();
        if ad > best_abs_dot {
            best_abs_dot = ad;
            best_dot = d;
            best_inc_axis = k;
        }
    }
    let inc_sign = if best_dot >= 0.0 { -1.0 } else { 1.0 };
    let iu = (best_inc_axis + 1) % 3;
    let iv = (best_inc_axis + 2) % 3;
    let fc = inc_c + inc_axes[best_inc_axis] * (inc_sign * inc_ext[best_inc_axis]);
    let du = inc_axes[iu] * inc_ext[iu];
    let dv = inc_axes[iv] * inc_ext[iv];

    let mut poly_a = [Vec3::ZERO; 16];
    let mut poly_b = [Vec3::ZERO; 16];
    poly_a[0] = fc - du - dv;
    poly_a[1] = fc + du - dv;
    poly_a[2] = fc + du + dv;
    poly_a[3] = fc - du + dv;
    let mut len = 4usize;

    // 2. Clip the incident quad against the 4 side planes of the reference face.
    let ru = (ref_axis_idx + 1) % 3;
    let rv = (ref_axis_idx + 2) % 3;
    let side_planes = [
        (ref_axes[ru], vec3_dot(ref_c, ref_axes[ru]) + ref_ext[ru]),
        (-ref_axes[ru], vec3_dot(ref_c, -ref_axes[ru]) + ref_ext[ru]),
        (ref_axes[rv], vec3_dot(ref_c, ref_axes[rv]) + ref_ext[rv]),
        (-ref_axes[rv], vec3_dot(ref_c, -ref_axes[rv]) + ref_ext[rv]),
    ];
    for &(pn, pd) in &side_planes {
        len = clip_poly_plane(&poly_a[..len], &mut poly_b, pn, pd);
        if len == 0 {
            break;
        }
        poly_a[..len].copy_from_slice(&poly_b[..len]);
    }

    // 3. Average clipped vertices penetrating behind the reference face plane (projected to mid-plane).
    let ref_face_d = vec3_dot(ref_c, ref_n) + ref_ext[ref_axis_idx];
    let mut sum = Vec3::ZERO;
    let mut count = 0u32;
    for &p in &poly_a[..len] {
        let pen = ref_face_d - vec3_dot(p, ref_n);
        if pen >= -1e-4 {
            let clamped_pen = dmath::max(pen, 0.0);
            sum += p + ref_n * (clamped_pen * 0.5);
            count += 1;
        }
    }
    if count > 0 {
        return sum * (1.0 / (count as f32));
    }

    // Deterministic fallback: clamp incident box center into reference box extents.
    let rel = inc_c - ref_c;
    let lx = dmath::clamp(vec3_dot(rel, ref_axes[0]), -ref_ext[0], ref_ext[0]);
    let ly = dmath::clamp(vec3_dot(rel, ref_axes[1]), -ref_ext[1], ref_ext[1]);
    let lz = dmath::clamp(vec3_dot(rel, ref_axes[2]), -ref_ext[2], ref_ext[2]);
    ref_c + ref_axes[0] * lx + ref_axes[1] * ly + ref_axes[2] * lz
}

/// 3. Oriented Box vs. Oriented Box via 3D Separating Axis Theorem (15 candidate axes).
///
/// Precondition: `ra` and `rb` are unit quaternions.
/// Normal points from Box B toward Box A. Tracks minimum face and edge penetrations
/// separately (no intra-category distortion) and selects an edge-edge axis over a face
/// axis only when `edge_depth * 1.05 + 1e-4 < face_depth` so flat stacks stay stable.
/// Contact points are computed via Sutherland–Hodgman reference/incident face clipping
/// (face contacts) or exact closest segment points (edge-edge contacts).
pub fn collide_box_box(
    ca: Vec3,
    ha: Vec3,
    ra: Quat,
    cb: Vec3,
    hb: Vec3,
    rb: Quat,
) -> Option<ContactManifold> {
    let axes_a = [
        spatial::quat_rotate_vec3(ra, Vec3::X),
        spatial::quat_rotate_vec3(ra, Vec3::Y),
        spatial::quat_rotate_vec3(ra, Vec3::Z),
    ];
    let axes_b = [
        spatial::quat_rotate_vec3(rb, Vec3::X),
        spatial::quat_rotate_vec3(rb, Vec3::Y),
        spatial::quat_rotate_vec3(rb, Vec3::Z),
    ];
    let ext_a = [ha.x, ha.y, ha.z];
    let ext_b = [hb.x, hb.y, hb.z];

    let center_delta = ca - cb; // Points from B to A.

    let project_box = |axes: &[Vec3; 3], ext: &[f32; 3], axis: Vec3| -> f32 {
        vec3_dot(axes[0], axis).abs() * ext[0]
            + vec3_dot(axes[1], axis).abs() * ext[1]
            + vec3_dot(axes[2], axis).abs() * ext[2]
    };

    // Track face axes (A: 0..3, B: 0..3) and edge-edge cross axes independently.
    let mut best_face: Option<(f32, Vec3, u8, usize)> = None;
    let mut best_edge: Option<(f32, Vec3, usize, usize)> = None;

    // 3 face normals of A
    for (idx, &ax) in axes_a.iter().enumerate() {
        let pen = (project_box(&axes_a, &ext_a, ax) + project_box(&axes_b, &ext_b, ax))
            - vec3_dot(center_delta, ax).abs();
        if pen <= 0.0 {
            return None;
        }
        if best_face.is_none_or(|(d, _, _, _)| pen + 1e-6 < d) {
            best_face = Some((pen, ax, 0, idx));
        }
    }
    // 3 face normals of B
    for (idx, &bx) in axes_b.iter().enumerate() {
        let pen = (project_box(&axes_a, &ext_a, bx) + project_box(&axes_b, &ext_b, bx))
            - vec3_dot(center_delta, bx).abs();
        if pen <= 0.0 {
            return None;
        }
        if best_face.is_none_or(|(d, _, _, _)| pen + 1e-6 < d) {
            best_face = Some((pen, bx, 1, idx));
        }
    }
    // 9 edge-edge cross axes
    for (ia, &ax) in axes_a.iter().enumerate() {
        for (ib, &bx) in axes_b.iter().enumerate() {
            let cross = ax.cross(bx);
            let len_sq = vec3_len_sq(cross);
            if len_sq > 1e-8 {
                let unit = cross * (1.0 / len_sq.sqrt());
                let pen = (project_box(&axes_a, &ext_a, unit) + project_box(&axes_b, &ext_b, unit))
                    - vec3_dot(center_delta, unit).abs();
                if pen <= 0.0 {
                    return None;
                }
                if best_edge.is_none_or(|(d, _, _, _)| pen < d) {
                    best_edge = Some((pen, unit, ia, ib));
                }
            }
        }
    }

    let (face_depth, face_axis, face_kind, face_idx) = best_face?;
    let (best_depth, best_axis, best_kind, best_i, best_j) = match best_edge {
        Some((edge_depth, edge_axis, ia, ib)) if edge_depth * 1.05 + 1e-4 < face_depth => {
            (edge_depth, edge_axis, 2u8, ia, ib)
        }
        _ => (face_depth, face_axis, face_kind, face_idx, 0),
    };

    if !best_depth.is_finite() || best_depth <= 0.0 {
        return None;
    }

    // Orient normal strictly from B toward A (deterministic fallback when centers coincide).
    let d_dot = vec3_dot(center_delta, best_axis);
    let normal = if d_dot < -1e-7 {
        -best_axis
    } else if d_dot > 1e-7 {
        best_axis
    } else if best_axis.y < 0.0 {
        -best_axis
    } else {
        best_axis
    };

    let point = match best_kind {
        // Reference face on A (`ref_n = -normal` points outward from A toward B).
        0 => box_face_contact_point(ca, &axes_a, &ext_a, best_i, -normal, cb, &axes_b, &ext_b),
        // Reference face on B (`ref_n = +normal` points outward from B toward A).
        1 => box_face_contact_point(cb, &axes_b, &ext_b, best_i, normal, ca, &axes_a, &ext_a),
        // Edge-edge: midpoint of exact closest points between the two supporting edges.
        _ => {
            let mut ea_c = ca;
            for k in 0..3 {
                if k != best_i {
                    let s = if vec3_dot(axes_a[k], -normal) >= 0.0 {
                        ext_a[k]
                    } else {
                        -ext_a[k]
                    };
                    ea_c += axes_a[k] * s;
                }
            }
            let a0 = ea_c - axes_a[best_i] * ext_a[best_i];
            let a1 = ea_c + axes_a[best_i] * ext_a[best_i];

            let mut eb_c = cb;
            for k in 0..3 {
                if k != best_j {
                    let s = if vec3_dot(axes_b[k], normal) >= 0.0 {
                        ext_b[k]
                    } else {
                        -ext_b[k]
                    };
                    eb_c += axes_b[k] * s;
                }
            }
            let b0 = eb_c - axes_b[best_j] * ext_b[best_j];
            let b1 = eb_c + axes_b[best_j] * ext_b[best_j];

            let (pa, pb) = closest_points_segment_segment(a0, a1, b0, b1);
            (pa + pb) * 0.5
        }
    };

    Some(ContactManifold {
        normal,
        point,
        depth: best_depth,
    })
}

/// Closest point on segment `[a, b]` to `p`.
#[inline]
pub fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let ab_sq = vec3_len_sq(ab);
    if ab_sq <= 1e-12 {
        return a;
    }
    let t = dmath::clamp(vec3_dot(p - a, ab) / ab_sq, 0.0, 1.0);
    a + ab * t
}

/// Exact closest points `(c1, c2)` between line segments `[p1, q1]` and `[p2, q2]`.
///
/// Clean-room implementation of Christer Ericson's *Real-Time Collision Detection*
/// §5.1.9 algorithm using portable scalar operations.
pub fn closest_points_segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = vec3_len_sq(d1);
    let e = vec3_len_sq(d2);
    let f = vec3_dot(d2, r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, dmath::clamp(f / e, 0.0, 1.0))
    } else {
        let c = vec3_dot(d1, r);
        if e <= 1e-12 {
            (dmath::clamp(-c / a, 0.0, 1.0), 0.0)
        } else {
            let b = vec3_dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom > 1e-12 {
                dmath::clamp((b * f - c * e) / denom, 0.0, 1.0)
            } else {
                0.0
            };
            let t_nom = b * s + f;
            let t = if t_nom < 0.0 {
                s = dmath::clamp(-c / a, 0.0, 1.0);
                0.0
            } else if t_nom > e {
                s = dmath::clamp((b - c) / a, 0.0, 1.0);
                1.0
            } else {
                t_nom / e
            };
            (s, t)
        }
    };

    (p1 + d1 * s, p2 + d2 * t)
}

/// 4. Capsule vs. Sphere (normal from Sphere B toward Capsule A).
pub fn collide_capsule_sphere(
    cap_a: Vec3,
    cap_b: Vec3,
    cap_r: f32,
    sphere_c: Vec3,
    sphere_r: f32,
) -> Option<ContactManifold> {
    let closest = closest_point_on_segment(cap_a, cap_b, sphere_c);
    collide_sphere_sphere(closest, cap_r, sphere_c, sphere_r)
}

/// 5. Capsule vs. Capsule (normal from Capsule B toward Capsule A).
pub fn collide_capsule_capsule(
    a0: Vec3,
    a1: Vec3,
    ra: f32,
    b0: Vec3,
    b1: Vec3,
    rb: f32,
) -> Option<ContactManifold> {
    let (ca, cb) = closest_points_segment_segment(a0, a1, b0, b1);
    collide_sphere_sphere(ca, ra, cb, rb)
}

/// 6. Capsule vs. Oriented Box (normal from Box B toward Capsule A).
///
/// Precondition: `box_rot` is a unit quaternion.
/// Transforms the capsule segment into the box's local frame and analytically
/// minimizes the exact piecewise-quadratic squared distance `f(t)` from
/// `p(t) = a + t * (b - a)` (`t ∈ [0, 1]`) to the AABB `[-he, +he]` over all
/// axis slab breakpoints, handling both exterior and interior capsule segments.
pub fn collide_capsule_box(
    cap_a: Vec3,
    cap_b: Vec3,
    radius: f32,
    box_center: Vec3,
    half_extents: Vec3,
    box_rot: Quat,
) -> Option<ContactManifold> {
    let inv_rot = box_rot.conjugate();
    let la = spatial::quat_rotate_vec3(inv_rot, cap_a - box_center);
    let lb = spatial::quat_rotate_vec3(inv_rot, cap_b - box_center);
    let d = lb - la;

    // Collect sorted breakpoints in [0.0, 1.0] where any coordinate crosses ±half_extents.
    let mut breaks = [0.0_f32; 8];
    let mut n_breaks = 2usize;
    breaks[0] = 0.0;
    breaks[1] = 1.0;

    let a_arr = la.to_array();
    let d_arr = d.to_array();
    let h_arr = half_extents.to_array();

    for axis in 0..3 {
        let di = d_arr[axis];
        if di.abs() > 1e-12 {
            for bound in [-h_arr[axis], h_arr[axis]] {
                let t = (bound - a_arr[axis]) / di;
                if t > 0.0 && t < 1.0 {
                    breaks[n_breaks] = t;
                    n_breaks += 1;
                }
            }
        }
    }
    // Small insertion sort (n_breaks <= 8) with total ordering.
    for i in 1..n_breaks {
        let key = breaks[i];
        let mut j = i;
        while j > 0 && breaks[j - 1] > key {
            breaks[j] = breaks[j - 1];
            j -= 1;
        }
        breaks[j] = key;
    }

    let dist_sq_at = |t: f32| -> f32 {
        let p = la + d * t;
        let clamped = vec3_clamp(p, -half_extents, half_extents);
        vec3_len_sq(p - clamped)
    };

    let mut best_t = 0.0_f32;
    let mut best_dist_sq = dist_sq_at(0.0);
    let mut best_is_flat_mid = false;

    for seg in 0..(n_breaks - 1) {
        let t0 = breaks[seg];
        let t1 = breaks[seg + 1];
        let tm = (t0 + t1) * 0.5;
        let pm = la + d * tm;
        let pm_arr = pm.to_array();

        // On [t0, t1], each coordinate has fixed sign relative to [-h, +h], so
        // f(t) = sum_i ((a_i - target_i) + d_i * t)^2 = quad_a * t^2 + 2 * quad_b * t + const.
        let mut quad_a = 0.0_f32;
        let mut quad_b = 0.0_f32;
        for i in 0..3 {
            let target = if pm_arr[i] < -h_arr[i] {
                Some(-h_arr[i])
            } else if pm_arr[i] > h_arr[i] {
                Some(h_arr[i])
            } else {
                None
            };
            if let Some(tgt) = target {
                quad_a += d_arr[i] * d_arr[i];
                quad_b += (a_arr[i] - tgt) * d_arr[i];
            }
        }

        if quad_a <= 1e-12 {
            // Distance is constant across [t0, t1]: prefer midpoint `tm` over endpoints on ties.
            let dsq = dist_sq_at(tm);
            if dsq + 1e-12 < best_dist_sq
                || (!best_is_flat_mid && (dsq - best_dist_sq).abs() <= 1e-12)
            {
                best_dist_sq = dsq;
                best_t = tm;
                best_is_flat_mid = true;
            }
        } else {
            let cand_t = dmath::clamp(-quad_b / quad_a, t0, t1);
            for t_check in [t0, cand_t, t1] {
                let dsq = dist_sq_at(t_check);
                if dsq < best_dist_sq {
                    best_dist_sq = dsq;
                    best_t = t_check;
                    best_is_flat_mid = false;
                }
            }
        }
    }

    // If the capsule segment itself penetrates the box interior (`best_dist_sq == 0`),
    // maximize the exact piecewise-linear concave core depth `min_k (c_k + m_k * t)` over
    // the 6 box face planes on `[t_enter, t_exit]` by evaluating endpoints plus all pairwise
    // plane-distance intersections `f_p(t) == f_q(t)`.
    if best_dist_sq <= 1e-12 {
        let mut t_enter = 0.0_f32;
        let mut t_exit = 1.0_f32;
        for i in 0..3 {
            let di = d_arr[i];
            if di.abs() <= 1e-12 {
                if a_arr[i] < -h_arr[i] || a_arr[i] > h_arr[i] {
                    t_enter = 1.0;
                    t_exit = 0.0;
                    break;
                }
            } else {
                let inv_d = 1.0 / di;
                let mut t_lo = (-h_arr[i] - a_arr[i]) * inv_d;
                let mut t_hi = (h_arr[i] - a_arr[i]) * inv_d;
                if t_lo > t_hi {
                    std::mem::swap(&mut t_lo, &mut t_hi);
                }
                t_enter = dmath::max(t_enter, t_lo);
                t_exit = dmath::min(t_exit, t_hi);
            }
        }

        // Fixed stack buffer: 4 base candidates + up to C(6, 2) = 15 pairwise plane intersections.
        let mut cands = [0.0_f32; 20];
        let mut n_cands = 0usize;
        let mut push_cand = |t: f32| {
            if t.is_finite() && (0.0..=1.0).contains(&t) && n_cands < cands.len() {
                cands[n_cands] = t;
                n_cands += 1;
            }
        };

        if t_enter <= t_exit {
            push_cand(t_enter);
            push_cand((t_enter + t_exit) * 0.5);
            push_cand(t_exit);
            push_cand(best_t);

            // Six signed face-distance functions f_k(t) = c_k + m_k * t on [t_enter, t_exit].
            let planes: [(f32, f32); 6] = [
                (h_arr[0] - a_arr[0], -d_arr[0]),
                (h_arr[0] + a_arr[0], d_arr[0]),
                (h_arr[1] - a_arr[1], -d_arr[1]),
                (h_arr[1] + a_arr[1], d_arr[1]),
                (h_arr[2] - a_arr[2], -d_arr[2]),
                (h_arr[2] + a_arr[2], d_arr[2]),
            ];
            for p in 0..6 {
                for q in (p + 1)..6 {
                    let dm = planes[p].1 - planes[q].1;
                    if dm.abs() > 1e-12 {
                        let t_eq = (planes[q].0 - planes[p].0) / dm;
                        if t_eq > t_enter && t_eq < t_exit {
                            push_cand(t_eq);
                        }
                    }
                }
            }
        } else {
            push_cand(0.0);
            push_cand(best_t);
            push_cand(0.5);
            push_cand(1.0);
        }

        let mut deepest: Option<ContactManifold> = None;
        for &t in &cands[..n_cands] {
            let world_p = cap_a + (cap_b - cap_a) * t;
            if let Some(m) = collide_sphere_box(world_p, radius, box_center, half_extents, box_rot)
                && deepest.is_none_or(|cur| m.depth > cur.depth)
            {
                deepest = Some(m);
            }
        }
        return deepest;
    }

    let world_closest = cap_a + (cap_b - cap_a) * best_t;
    collide_sphere_box(world_closest, radius, box_center, half_extents, box_rot)
}

// ---------------------------------------------------------------------------
// Analytic deterministic ray intersections (returning `(toi, unit_normal)`)
// ---------------------------------------------------------------------------

#[inline]
fn canonical_toi(t: f32) -> f32 {
    if t == 0.0 { 0.0 } else { t }
}

/// Intersects ray `origin + dir * t` (`dir` unit, `t ∈ [0, max_dist]`) with `shape`.
///
/// Precondition: `dir` is a unit vector and any `WorldShape::Box::rotation` or
/// `WorldShape::Cylinder::rotation` is a unit quaternion.
pub fn raycast_shape(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    shape: WorldShape,
) -> Option<(f32, Vec3)> {
    match shape {
        WorldShape::Sphere { center, radius } => ray_sphere(origin, dir, max_dist, center, radius),
        WorldShape::Box {
            center,
            half_extents,
            rotation,
        } => ray_box(origin, dir, max_dist, center, half_extents, rotation),
        WorldShape::Capsule { a, b, radius } => ray_capsule(origin, dir, max_dist, a, b, radius),
        WorldShape::Cylinder {
            center,
            half_height,
            radius,
            rotation,
        } => crate::cylinder::ray_cylinder(
            origin,
            dir,
            max_dist,
            center,
            radius,
            half_height,
            rotation,
        ),
    }
}

/// Ray vs. Sphere (returns `t = 0.0` with outward/reversed-dir normal if starting inside).
///
/// Precondition: `dir` is a unit vector. Uses closest-approach geometry to avoid
/// catastrophic cancellation when `|origin - center| >> radius`.
pub fn ray_sphere(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    center: Vec3,
    radius: f32,
) -> Option<(f32, Vec3)> {
    let m = origin - center;
    let r_sq = radius * radius;
    if vec3_len_sq(m) <= r_sq {
        let n = try_normalize_vec3(m).unwrap_or(-dir);
        return Some((0.0, n));
    }
    let tca = -vec3_dot(m, dir);
    if tca < 0.0 {
        return None;
    }
    let perp = m + dir * tca;
    let d_sq = vec3_len_sq(perp);
    if d_sq > r_sq {
        return None;
    }
    let thc = dmath::max(r_sq - d_sq, 0.0).sqrt();
    let t = canonical_toi(dmath::max(tca - thc, 0.0));
    if t > max_dist {
        return None;
    }
    let hit = origin + dir * t;
    let normal = try_normalize_vec3(hit - center).unwrap_or(-dir);
    Some((t, normal))
}

/// Ray vs. Oriented Box via slab intersection in local box coordinates.
///
/// Precondition: `dir` is a unit vector and `rot` is a unit quaternion.
pub fn ray_box(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    center: Vec3,
    half_extents: Vec3,
    rot: Quat,
) -> Option<(f32, Vec3)> {
    let inv_rot = rot.conjugate();
    let lo = spatial::quat_rotate_vec3(inv_rot, origin - center).to_array();
    let ld = spatial::quat_rotate_vec3(inv_rot, dir).to_array();
    let he = half_extents.to_array();

    let mut t_min = 0.0_f32;
    let mut t_max = max_dist;
    let mut hit_axis: Option<(usize, f32)> = None;

    for i in 0..3 {
        if ld[i].abs() <= 1e-12 {
            if lo[i] < -he[i] || lo[i] > he[i] {
                return None;
            }
        } else {
            let inv_d = 1.0 / ld[i];
            let mut t1 = (-he[i] - lo[i]) * inv_d;
            let mut t2 = (he[i] - lo[i]) * inv_d;
            let mut n_sign = -1.0_f32;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
                n_sign = 1.0;
            }
            if t1 > t_min {
                t_min = t1;
                hit_axis = Some((i, n_sign));
            }
            t_max = dmath::min(t_max, t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    let local_n = match hit_axis {
        Some((0, s)) => Vec3::new(s, 0.0, 0.0),
        Some((1, s)) => Vec3::new(0.0, s, 0.0),
        Some((2, s)) => Vec3::new(0.0, 0.0, s),
        _ => {
            // Origin started inside the box: outward normal of nearest face.
            let dx = he[0] - lo[0].abs();
            let dy = he[1] - lo[1].abs();
            let dz = he[2] - lo[2].abs();
            if dy <= dx && dy <= dz {
                Vec3::new(0.0, if lo[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0)
            } else if dx <= dz {
                Vec3::new(if lo[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 0.0, if lo[2] >= 0.0 { 1.0 } else { -1.0 })
            }
        }
    };

    Some((
        canonical_toi(t_min),
        spatial::quat_rotate_vec3(rot, local_n),
    ))
}

/// Ray vs. Capsule (exact finite cylinder body + both spherical end caps).
///
/// Precondition: `dir` is a unit vector.
pub fn ray_capsule(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    cap_a: Vec3,
    cap_b: Vec3,
    radius: f32,
) -> Option<(f32, Vec3)> {
    let seg = cap_b - cap_a;
    let seg_len_sq = vec3_len_sq(seg);
    if seg_len_sq <= 1e-12 {
        return ray_sphere(origin, dir, max_dist, cap_a, radius);
    }

    // Inside-start check.
    let closest0 = closest_point_on_segment(cap_a, cap_b, origin);
    if vec3_len_sq(origin - closest0) <= radius * radius {
        let n = try_normalize_vec3(origin - closest0).unwrap_or(-dir);
        return Some((0.0, n));
    }

    let seg_len = seg_len_sq.sqrt();
    let axis = seg * (1.0 / seg_len);

    let mut best: Option<(f32, Vec3)> = None;
    let mut consider = |hit: Option<(f32, Vec3)>| {
        if let Some((raw_t, n)) = hit {
            let t = canonical_toi(raw_t);
            if t <= max_dist && best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, n));
            }
        }
    };

    // 1. Check both end-cap spheres.
    consider(ray_sphere(origin, dir, max_dist, cap_a, radius));
    consider(ray_sphere(origin, dir, max_dist, cap_b, radius));

    // 2. Check finite cylinder side wall using cancellation-safe closest perpendicular approach.
    let m = origin - cap_a;
    let m_dot_a = vec3_dot(m, axis);
    let d_dot_a = vec3_dot(dir, axis);
    let m_perp = m - axis * m_dot_a;
    let d_perp = dir - axis * d_dot_a;

    let qa = vec3_len_sq(d_perp);
    if qa > 1e-12 {
        let d_perp_len = qa.sqrt();
        let u_perp = d_perp * (1.0 / d_perp_len);
        let s_ca = -vec3_dot(m_perp, u_perp);
        if s_ca >= 0.0 {
            let closest_perp = m_perp + u_perp * s_ca;
            let dist_sq = vec3_len_sq(closest_perp);
            let r_sq = radius * radius;
            if dist_sq <= r_sq {
                let s_hc = dmath::max(r_sq - dist_sq, 0.0).sqrt();
                let t = canonical_toi((s_ca - s_hc) / d_perp_len);
                if t >= 0.0 && t <= max_dist {
                    let h = m_dot_a + d_dot_a * t;
                    if h >= 0.0 && h <= seg_len {
                        let hit_p = origin + dir * t;
                        let on_axis = cap_a + axis * h;
                        let n = try_normalize_vec3(hit_p - on_axis).unwrap_or(-dir);
                        consider(Some((t, n)));
                    }
                }
            }
        }
    }

    best
}
