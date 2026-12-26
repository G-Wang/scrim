//! Deterministic 3D spatial mathematics and fixed-order `glam` wrappers.
//!
//! `scrim-math` enables `glam/scalar-math` so all `glam` vector, quaternion,
//! and matrix operations execute identical portable scalar code across `x86_64`,
//! `arm64`, and WASM (avoiding SSE2 vs NEON lane-reduction and unconditional
//! NEON FMA differences). As defense-in-depth, every helper in this module also
//! uses explicit scalar operation order and [`crate::dmath`] transcendentals so
//! results remain bit-identical regardless of `glam` backend features.

use crate::dmath;
use glam::{Mat3, Quat, Vec2, Vec3, Vec4};

// ---------------------------------------------------------------------------
// Fixed-order 4-lane reductions (Quat & Vec4)
// ---------------------------------------------------------------------------

/// Fixed-order quaternion dot product: `(a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w)`.
#[inline]
pub fn dot4(a: Quat, b: Quat) -> f32 {
    (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w)
}

/// Fixed-order squared length of a quaternion.
#[inline]
pub fn length_squared4(q: Quat) -> f32 {
    dot4(q, q)
}

/// Fixed-order Euclidean length of a quaternion.
#[inline]
pub fn length4(q: Quat) -> f32 {
    dot4(q, q).sqrt()
}

/// Normalizes `q` using a fixed lane-reduction order.
///
/// Produces non-finite components on a zero quaternion; use [`try_normalize4`]
/// or [`normalize4_or_identity`] when zero inputs are possible.
#[inline]
pub fn normalize4(q: Quat) -> Quat {
    let inv = 1.0 / length4(q);
    Quat::from_xyzw(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
}

/// Fallible fixed-order quaternion normalization; returns `None` if length is
/// zero, subnormal-collapsed, or non-finite.
#[inline]
pub fn try_normalize4(q: Quat) -> Option<Quat> {
    let len = length4(q);
    if len > 0.0 && len.is_finite() {
        let inv = 1.0 / len;
        let out = Quat::from_xyzw(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
        out.is_finite().then_some(out)
    } else {
        None
    }
}

/// Fixed-order quaternion normalization returning [`Quat::IDENTITY`] on degenerate input.
#[inline]
pub fn normalize4_or_identity(q: Quat) -> Quat {
    try_normalize4(q).unwrap_or(Quat::IDENTITY)
}

/// Returns `true` if `|length_squared4(q) - 1.0| <= 2e-4`.
#[inline]
pub fn is_normalized4(q: Quat) -> bool {
    (length_squared4(q) - 1.0).abs() <= 2e-4
}

/// Fixed-order `Vec4` dot product: `(a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w)`.
#[inline]
pub fn dot4_vec(a: Vec4, b: Vec4) -> f32 {
    (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w)
}

/// Fixed-order `Vec4` Euclidean length.
#[inline]
pub fn length4_vec(v: Vec4) -> f32 {
    dot4_vec(v, v).sqrt()
}

/// Fixed-order `Vec4` normalization.
#[inline]
pub fn normalize4_vec(v: Vec4) -> Vec4 {
    let inv = 1.0 / length4_vec(v);
    Vec4::new(v.x * inv, v.y * inv, v.z * inv, v.w * inv)
}

/// Fallible fixed-order `Vec4` normalization.
#[inline]
pub fn try_normalize4_vec(v: Vec4) -> Option<Vec4> {
    let len = length4_vec(v);
    if len > 0.0 && len.is_finite() {
        let inv = 1.0 / len;
        let out = Vec4::new(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        out.is_finite().then_some(out)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Deterministic quaternion builders, multiplication & interpolation
// ---------------------------------------------------------------------------

/// Builds a rotation quaternion of `angle` radians about unit vector `axis`.
#[inline]
pub fn quat_from_axis_angle(axis: Vec3, angle: f32) -> Quat {
    let (s, c) = dmath::sin_cos(angle * 0.5);
    let v = axis * s;
    Quat::from_xyzw(v.x, v.y, v.z, c)
}

/// Rotation of `angle` radians about `+X`.
#[inline]
pub fn quat_from_rotation_x(angle: f32) -> Quat {
    let (s, c) = dmath::sin_cos(angle * 0.5);
    Quat::from_xyzw(s, 0.0, 0.0, c)
}

/// Rotation of `angle` radians about `+Y` (yaw).
#[inline]
pub fn quat_from_rotation_y(angle: f32) -> Quat {
    let (s, c) = dmath::sin_cos(angle * 0.5);
    Quat::from_xyzw(0.0, s, 0.0, c)
}

/// Alias for [`quat_from_rotation_y`].
#[inline]
pub fn quat_from_yaw(yaw: f32) -> Quat {
    quat_from_rotation_y(yaw)
}

/// Rotation of `angle` radians about `+Z`.
#[inline]
pub fn quat_from_rotation_z(angle: f32) -> Quat {
    let (s, c) = dmath::sin_cos(angle * 0.5);
    Quat::from_xyzw(0.0, 0.0, s, c)
}

/// Deterministic scalar quaternion multiplication `a * b`.
#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    SQuat::from_glam(a).times(SQuat::from_glam(b)).to_glam()
}

/// Deterministic scalar vector rotation by unit quaternion `q` (unfused IEEE-754
/// scalar arithmetic, immune to SIMD FMA differences).
#[inline]
pub fn quat_rotate_vec3(q: Quat, v: Vec3) -> Vec3 {
    SQuat::from_glam(q).rotate_vec3(v)
}

/// Shortest-arc normalized linear interpolation of two unit quaternions.
#[inline]
pub fn nlerp(a: Quat, b: Quat, t: f32) -> Quat {
    let b = if dot4(a, b) < 0.0 {
        Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w)
    } else {
        b
    };
    let s = 1.0 - t;
    normalize4(Quat::from_xyzw(
        a.x * s + b.x * t,
        a.y * s + b.y * t,
        a.z * s + b.z * t,
        a.w * s + b.w * t,
    ))
}

/// Shortest-arc spherical linear interpolation of two unit quaternions.
pub fn slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let mut d = dot4(a, b);
    let b = if d < 0.0 {
        d = -d;
        Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w)
    } else {
        b
    };
    if d > 0.9995 {
        return nlerp(a, b, t);
    }
    let theta = dmath::acos_clamped(d);
    let s = dmath::sin(theta);
    let wa = dmath::sin((1.0 - t) * theta) / s;
    let wb = dmath::sin(t * theta) / s;
    normalize4(Quat::from_xyzw(
        a.x * wa + b.x * wb,
        a.y * wa + b.y * wb,
        a.z * wa + b.z * wb,
        a.w * wa + b.w * wb,
    ))
}

/// Unsigned angle in `[0, π]` between two unit quaternions.
#[inline]
pub fn angle_between(a: Quat, b: Quat) -> f32 {
    2.0 * dmath::acos_clamped(dot4(a, b).abs())
}

/// Shortest rotation taking unit vector `from` to unit vector `to`.
pub fn quat_from_rotation_arc(from: Vec3, to: Vec3) -> Quat {
    const ONE_MINUS_EPS: f32 = 1.0 - 2.0 * f32::EPSILON;
    let d = from.dot(to);
    if d > ONE_MINUS_EPS {
        Quat::IDENTITY
    } else if d < -ONE_MINUS_EPS {
        let axis = from.any_orthonormal_vector().normalize_or(Vec3::X);
        quat_from_axis_angle(axis, std::f32::consts::PI)
    } else {
        let c = from.cross(to);
        normalize4(Quat::from_xyzw(c.x, c.y, c.z, 1.0 + d))
    }
}

/// Unit `Vec2` at `angle` radians from `+X`: `(cos(angle), sin(angle))`.
#[inline]
pub fn vec2_from_angle(angle: f32) -> Vec2 {
    let (s, c) = dmath::sin_cos(angle);
    Vec2::new(c, s)
}

// ---------------------------------------------------------------------------
// Scalar quaternion (`SQuat`) and rigid/affine transform (`Xform`)
// ---------------------------------------------------------------------------

/// Four-scalar quaternion `(x, y, z, w)` with fixed operation order on every CPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SQuat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for SQuat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl SQuat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Fixed-order pairwise dot product matching [`dot4`].
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        (self.x * o.x + self.y * o.y) + (self.z * o.z + self.w * o.w)
    }

    #[inline]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let l = self.length();
        Self {
            x: self.x / l,
            y: self.y / l,
            z: self.z / l,
            w: self.w / l,
        }
    }

    #[inline]
    pub fn try_normalized(self) -> Option<Self> {
        let l = self.length();
        if l > 0.0 && l.is_finite() {
            let q = Self {
                x: self.x / l,
                y: self.y / l,
                z: self.z / l,
                w: self.w / l,
            };
            (q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()).then_some(q)
        } else {
            None
        }
    }

    #[inline]
    pub fn negated(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: -self.w,
        }
    }

    /// Conjugate (exact inverse for unit quaternions).
    #[inline]
    pub fn inverse(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    /// Fixed-order Hamilton product `self * q`.
    #[inline]
    pub fn times(self, q: Self) -> Self {
        Self {
            x: self.w * q.x + self.x * q.w + self.y * q.z - self.z * q.y,
            y: self.w * q.y + self.y * q.w + self.z * q.x - self.x * q.z,
            z: self.w * q.z + self.z * q.w + self.x * q.y - self.y * q.x,
            w: self.w * q.w - self.x * q.x - self.y * q.y - self.z * q.z,
        }
    }

    /// Rotates a 3D vector `v` by unit quaternion `self` using unfused scalar arithmetic.
    #[inline]
    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    /// Fallible unit rotation axis computed directly from `(x, y, z)` in `f64`
    /// (avoiding `1 - w^2` cancellation for small angles). Returns `None` if the
    /// imaginary part is zero or non-finite.
    pub fn try_axis(self) -> Option<Vec3> {
        let (x, y, z) = (f64::from(self.x), f64::from(self.y), f64::from(self.z));
        let len = (x * x + y * y + z * z).sqrt();
        if len > 0.0 && len.is_finite() {
            let out = Vec3::new((x / len) as f32, (y / len) as f32, (z / len) as f32);
            out.is_finite().then_some(out)
        } else {
            None
        }
    }

    /// Unit rotation axis of `self`, falling back to [`Vec3::X`] for zero-angle
    /// or degenerate quaternions.
    #[inline]
    pub fn axis(self) -> Vec3 {
        self.try_axis().unwrap_or(Vec3::X)
    }

    /// Rotation angle in `[0, 2π]` of a unit quaternion, computed via `atan2`
    /// from the imaginary norm and `w` for full precision at small angles.
    #[inline]
    pub fn angle(self) -> f32 {
        let (x, y, z) = (f64::from(self.x), f64::from(self.y), f64::from(self.z));
        let sin_half = (x * x + y * y + z * z).sqrt() as f32;
        2.0 * dmath::atan2(sin_half, self.w)
    }

    /// Shortest-arc spherical linear interpolation toward `to` by `weight`.
    pub fn slerp_to(self, to: Self, weight: f32) -> Self {
        let mut cosom = self.dot(to);
        let to = if cosom < 0.0 {
            cosom = -cosom;
            to.negated()
        } else {
            to
        };
        let (s0, s1) = if 1.0 - cosom > 1e-6 {
            let omega = dmath::acos_clamped(cosom);
            let sinom = dmath::sin(omega);
            (
                dmath::sin((1.0 - weight) * omega) / sinom,
                dmath::sin(weight * omega) / sinom,
            )
        } else {
            (1.0 - weight, weight)
        };
        Self {
            x: s0 * self.x + s1 * to.x,
            y: s0 * self.y + s1 * to.y,
            z: s0 * self.z + s1 * to.z,
            w: s0 * self.w + s1 * to.w,
        }
    }

    #[inline]
    pub fn to_glam(self) -> Quat {
        Quat::from_xyzw(self.x, self.y, self.z, self.w)
    }

    #[inline]
    pub fn from_glam(q: Quat) -> Self {
        Self {
            x: q.x,
            y: q.y,
            z: q.z,
            w: q.w,
        }
    }

    /// Fallible conversion to a 3x3 rotation matrix; returns `None` on zero or non-finite quaternions.
    pub fn try_basis(self) -> Option<Mat3> {
        let d = self.dot(self);
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        let s = 2.0 / d;
        let (xs, ys, zs) = (self.x * s, self.y * s, self.z * s);
        let (wx, wy, wz) = (self.w * xs, self.w * ys, self.w * zs);
        let (xx, xy, xz) = (self.x * xs, self.x * ys, self.x * zs);
        let (yy, yz, zz) = (self.y * ys, self.y * zs, self.z * zs);
        let m = Mat3::from_cols(
            Vec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
            Vec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
            Vec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
        );
        m.is_finite().then_some(m)
    }

    /// Converts a non-zero quaternion to a 3x3 column-major rotation matrix.
    ///
    /// Returns non-finite entries for a zero quaternion; prefer [`Self::try_basis`]
    /// when inputs may be degenerate.
    pub fn basis(self) -> Mat3 {
        let d = self.dot(self);
        let s = 2.0 / d;
        let (xs, ys, zs) = (self.x * s, self.y * s, self.z * s);
        let (wx, wy, wz) = (self.w * xs, self.w * ys, self.w * zs);
        let (xx, xy, xz) = (self.x * xs, self.x * ys, self.x * zs);
        let (yy, yz, zz) = (self.y * ys, self.y * zs, self.z * zs);
        Mat3::from_cols(
            Vec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
            Vec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
            Vec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
        )
    }
}

#[inline]
fn at(m: &Mat3, r: usize, c: usize) -> f32 {
    m.col(c)[r]
}

/// Rodrigues rotation matrix for `angle` radians about unit `axis`.
pub fn axis_angle(axis: Vec3, angle: f32) -> Mat3 {
    let sq = Vec3::new(axis.x * axis.x, axis.y * axis.y, axis.z * axis.z);
    let (sine, cosine) = dmath::sin_cos(angle);
    let t = 1.0 - cosine;
    let (xyzt, zyxs) = (axis.x * axis.y * t, axis.z * sine);
    let (xzyt, yzxs) = (axis.x * axis.z * t, axis.y * sine);
    let (yzxt, xyzs) = (axis.y * axis.z * t, axis.x * sine);
    let r00 = sq.x + cosine * (1.0 - sq.x);
    let r11 = sq.y + cosine * (1.0 - sq.y);
    let r22 = sq.z + cosine * (1.0 - sq.z);
    Mat3::from_cols(
        Vec3::new(r00, xyzt + zyxs, xzyt - yzxs),
        Vec3::new(xyzt - zyxs, r11, yzxt + xyzs),
        Vec3::new(xzyt + yzxs, yzxt - xyzs, r22),
    )
}

/// Fallible Gram–Schmidt orthonormalization over the columns `(x, y, z)` of `m`.
/// Returns `None` if the matrix is singular, collinear, or non-finite.
pub fn try_orthonormalized(m: Mat3) -> Option<Mat3> {
    if !m.is_finite() {
        return None;
    }
    let x = m.x_axis.try_normalize()?;
    let y = (m.y_axis - x * x.dot(m.y_axis)).try_normalize()?;
    let z = (m.z_axis - x * x.dot(m.z_axis) - y * y.dot(m.z_axis)).try_normalize()?;
    let out = Mat3::from_cols(x, y, z);
    out.is_finite().then_some(out)
}

/// Gram–Schmidt orthonormalization over the columns `(x, y, z)` of a non-singular `m`.
///
/// Produces non-finite columns on singular/degenerate input; use
/// [`try_orthonormalized`] for untrusted matrices.
pub fn orthonormalized(m: Mat3) -> Mat3 {
    let x = m.x_axis.normalize();
    let y = (m.y_axis - x * x.dot(m.y_axis)).normalize();
    let z = (m.z_axis - x * x.dot(m.z_axis) - y * y.dot(m.z_axis)).normalize();
    Mat3::from_cols(x, y, z)
}

fn shepperd_rotation(mut m: Mat3) -> SQuat {
    if m.determinant() < 0.0 {
        m = -m;
    }
    let trace = at(&m, 0, 0) + at(&m, 1, 1) + at(&m, 2, 2);
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        let inv = 1.0 / s;
        SQuat {
            x: (at(&m, 2, 1) - at(&m, 1, 2)) * inv,
            y: (at(&m, 0, 2) - at(&m, 2, 0)) * inv,
            z: (at(&m, 1, 0) - at(&m, 0, 1)) * inv,
            w: s * 0.25,
        }
    } else if at(&m, 0, 0) > at(&m, 1, 1) && at(&m, 0, 0) > at(&m, 2, 2) {
        let s = (at(&m, 0, 0) - at(&m, 1, 1) - at(&m, 2, 2) + 1.0).sqrt() * 2.0;
        let inv = 1.0 / s;
        SQuat {
            x: s * 0.25,
            y: (at(&m, 0, 1) + at(&m, 1, 0)) * inv,
            z: (at(&m, 0, 2) + at(&m, 2, 0)) * inv,
            w: (at(&m, 2, 1) - at(&m, 1, 2)) * inv,
        }
    } else if at(&m, 1, 1) > at(&m, 2, 2) {
        let s = (at(&m, 1, 1) - at(&m, 0, 0) - at(&m, 2, 2) + 1.0).sqrt() * 2.0;
        let inv = 1.0 / s;
        SQuat {
            x: (at(&m, 0, 1) + at(&m, 1, 0)) * inv,
            y: s * 0.25,
            z: (at(&m, 1, 2) + at(&m, 2, 1)) * inv,
            w: (at(&m, 0, 2) - at(&m, 2, 0)) * inv,
        }
    } else {
        let s = (at(&m, 2, 2) - at(&m, 0, 0) - at(&m, 1, 1) + 1.0).sqrt() * 2.0;
        let inv = 1.0 / s;
        SQuat {
            x: (at(&m, 0, 2) + at(&m, 2, 0)) * inv,
            y: (at(&m, 1, 2) + at(&m, 2, 1)) * inv,
            z: s * 0.25,
            w: (at(&m, 1, 0) - at(&m, 0, 1)) * inv,
        }
    }
}

/// Fallible rotation extraction from a 3x3 basis (removing scale/shear and reflection).
/// Returns `None` if `m` is singular, collinear, or non-finite.
pub fn try_rotation(m: Mat3) -> Option<SQuat> {
    let ortho = try_orthonormalized(m)?;
    let q = shepperd_rotation(ortho);
    (q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()).then_some(q)
}

/// Extracts the rotation quaternion of a non-singular 3x3 basis (removing scale/shear
/// and reflection). Prefer [`try_rotation`] when inputs may be singular.
pub fn rotation(m: Mat3) -> SQuat {
    shepperd_rotation(orthonormalized(m))
}

/// Fallible right-handed basis whose `-Z` axis points along `direction` with `+Y`
/// aligned toward `up`. Returns `None` if `direction` or `up` is degenerate,
/// non-finite, or collinear.
pub fn try_looking_at(direction: Vec3, up: Vec3) -> Option<Mat3> {
    if !direction.is_finite() || !up.is_finite() {
        return None;
    }
    let dir = direction.try_normalize()?;
    let z = -dir;
    let x = up.cross(z).try_normalize()?;
    let y = z.cross(x);
    Some(Mat3::from_cols(x, y, z))
}

/// Right-handed basis with `-Z` pointing along `direction` and `+Y` toward `up`.
///
/// Falls back deterministically to an orthogonal up vector when `up` is collinear
/// with `direction`, zero, or non-finite, and returns [`Mat3::IDENTITY`] if
/// `direction` is zero or non-finite.
pub fn looking_at(direction: Vec3, up: Vec3) -> Mat3 {
    let Some(dir) = direction
        .is_finite()
        .then(|| direction.try_normalize())
        .flatten()
    else {
        return Mat3::IDENTITY;
    };
    let z = -dir;
    let x = if up.is_finite() {
        up.cross(z).try_normalize()
    } else {
        None
    }
    .or_else(|| Vec3::Z.cross(z).try_normalize())
    .or_else(|| Vec3::X.cross(z).try_normalize())
    .unwrap_or(Vec3::X);
    let y = z.cross(x);
    Mat3::from_cols(x, y, z)
}

/// 3D affine transform: column-major 3x3 `basis` plus translation `origin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xform {
    pub basis: Mat3,
    pub origin: Vec3,
}

impl Default for Xform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Xform {
    pub const IDENTITY: Self = Self {
        basis: Mat3::IDENTITY,
        origin: Vec3::ZERO,
    };

    #[inline]
    pub const fn new(basis: Mat3, origin: Vec3) -> Self {
        Self { basis, origin }
    }

    #[inline]
    pub fn point(&self, p: Vec3) -> Vec3 {
        self.basis * p + self.origin
    }

    #[inline]
    pub fn then(&self, other: &Self) -> Self {
        Self {
            basis: self.basis * other.basis,
            origin: self.point(other.origin),
        }
    }

    /// Affine inverse; returns `None` if `self.basis` is singular or the inverted
    /// transform overflows to non-finite values.
    pub fn try_inverse(&self) -> Option<Self> {
        if !self.basis.is_finite() || !self.origin.is_finite() {
            return None;
        }
        let det = self.basis.determinant();
        if !det.is_finite() || det == 0.0 {
            return None;
        }
        let b = self.basis.inverse();
        let out = Self {
            basis: b,
            origin: b * -self.origin,
        };
        (out.basis.is_finite() && out.origin.is_finite()).then_some(out)
    }

    /// Affine inverse (assumes invertible `basis`).
    #[inline]
    pub fn inverse(&self) -> Self {
        let b = self.basis.inverse();
        Self {
            basis: b,
            origin: b * -self.origin,
        }
    }

    /// Interpolates rigid transforms: rotations slerped (unit scale), origins lerped.
    pub fn interpolate(&self, to: &Self, w: f32) -> Self {
        let (a, b) = (rotation(self.basis), rotation(to.basis));
        Self {
            basis: a.slerp_to(b, w).normalized().basis(),
            origin: self.origin.lerp(to.origin, w),
        }
    }

    /// Fallible extraction of `(rotation, origin)`; returns `None` if `basis` is singular
    /// or `origin` is non-finite.
    #[inline]
    pub fn try_parts(&self) -> Option<(Quat, Vec3)> {
        if !self.origin.is_finite() {
            return None;
        }
        Some((try_rotation(self.basis)?.to_glam(), self.origin))
    }

    /// Extracts `(rotation, origin)` storage form (assumes non-singular `basis`).
    #[inline]
    pub fn parts(&self) -> (Quat, Vec3) {
        (rotation(self.basis).to_glam(), self.origin)
    }

    /// Constructs a rigid transform from `(rotation, origin)`.
    #[inline]
    pub fn from_parts(q: Quat, origin: Vec3) -> Self {
        Self {
            basis: SQuat::from_glam(q).basis(),
            origin,
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar and vector motion helpers
// ---------------------------------------------------------------------------

/// Unsigned angle in `[0, π]` between two 3D vectors.
#[inline]
pub fn angle_to(a: Vec3, b: Vec3) -> f32 {
    dmath::atan2(a.cross(b).length(), a.dot(b))
}

/// Signed angle in `[-π, π]` from `a` to `b` about `axis`.
#[inline]
pub fn signed_angle_to(a: Vec3, b: Vec3, axis: Vec3) -> f32 {
    let c = a.cross(b);
    let u = dmath::atan2(c.length(), a.dot(b));
    if c.dot(axis) < 0.0 { -u } else { u }
}

/// Moves `from` toward `to` by at most `max_delta` (no-op for `max_delta <= 0`).
#[inline]
pub fn move_toward(from: f32, to: f32, max_delta: f32) -> f32 {
    if from.is_nan() || to.is_nan() || max_delta.is_nan() {
        return f32::NAN;
    }
    if max_delta <= 0.0 {
        return from;
    }
    let diff = f64::from(to) - f64::from(from);
    if diff.abs() <= f64::from(max_delta) {
        to
    } else {
        (f64::from(from) + diff.signum() * f64::from(max_delta)) as f32
    }
}

/// Moves 3D point `from` toward `to` by at most `max_delta` (no-op for `max_delta <= 0`),
/// computing displacement length in `f64` to avoid `f32` overflow/underflow.
#[inline]
pub fn move_toward3(from: Vec3, to: Vec3, max_delta: f32) -> Vec3 {
    if from.is_nan() || to.is_nan() || max_delta.is_nan() {
        return Vec3::NAN;
    }
    if max_delta <= 0.0 {
        return from;
    }
    let dx = f64::from(to.x) - f64::from(from.x);
    let dy = f64::from(to.y) - f64::from(from.y);
    let dz = f64::from(to.z) - f64::from(from.z);
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    let md = f64::from(max_delta);
    if len <= md || len == 0.0 {
        to
    } else {
        let s = md / len;
        Vec3::new(
            (f64::from(from.x) + dx * s) as f32,
            (f64::from(from.y) + dy * s) as f32,
            (f64::from(from.z) + dz * s) as f32,
        )
    }
}

/// Wraps `v` into `[min, max)` using `f64` range arithmetic (immune to `f32`
/// `max - min` overflow). Returns `min` if `max <= min`, `NaN` if any input is non-finite.
#[inline]
pub fn wrap(v: f32, min: f32, max: f32) -> f32 {
    if !(v.is_finite() && min.is_finite() && max.is_finite()) {
        return f32::NAN;
    }
    let min64 = f64::from(min);
    let max64 = f64::from(max);
    let range = max64 - min64;
    if range <= 0.0 {
        return min;
    }
    let v64 = f64::from(v);
    let wrapped = (v64 - range * ((v64 - min64) / range).floor()) as f32;
    if wrapped >= max || wrapped < min {
        min
    } else {
        wrapped
    }
}

/// Cubic Hermite interpolation in `[0.0, 1.0]` between `edge0` and `edge1`,
/// computed in `f64` to avoid `edge1 - edge0` overflow on wide spans.
///
/// When `|edge1 - edge0| < 1e-6`, returns a step function (`0.0` if `x < edge0`,
/// else `1.0`), propagating `NaN`.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge0.is_nan() || edge1.is_nan() || x.is_nan() {
        return f32::NAN;
    }
    let e0 = f64::from(edge0);
    let e1 = f64::from(edge1);
    let span = e1 - e0;
    if span.abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = dmath::clamp_f64((f64::from(x) - e0) / span, 0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)) as f32
}

/// Clamps the length of `v` to at most `max_len` (returns `Vec2::ZERO` for `max_len <= 0`),
/// computing vector length in `f64` so large finite vectors never overflow to `0`.
#[inline]
pub fn limit2(v: Vec2, max_len: f32) -> Vec2 {
    if v.is_nan() || max_len.is_nan() {
        return Vec2::NAN;
    }
    if max_len <= 0.0 {
        return Vec2::ZERO;
    }
    let (vx, vy) = (f64::from(v.x), f64::from(v.y));
    let len = (vx * vx + vy * vy).sqrt();
    let limit = f64::from(max_len);
    if len > limit {
        let s = limit / len;
        Vec2::new((vx * s) as f32, (vy * s) as f32)
    } else {
        v
    }
}

/// Linear interpolation `a + (b - a) * t` evaluated in `f64` so wide finite spans
/// such as `(-f32::MAX, f32::MAX)` do not overflow `b - a` to `NaN` at `t == 0`.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    let a64 = f64::from(a);
    (a64 + (f64::from(b) - a64) * f64::from(t)) as f32
}

// ---------------------------------------------------------------------------
// Deterministic camera picking and bounded ray-heightfield intersection
// ---------------------------------------------------------------------------

/// Maximum sample steps taken by [`Ray::heightfield`] (bounds worst-case pick cost).
pub const MAX_MARCH: u64 = 1 << 20;

/// Ray `origin + t * dir` (`dir` unit length).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

/// Perspective camera looking from `eye` toward `target` with `+Y` up, vertical
/// `fov_y` in degrees `(0, 180)`, and `aspect = width / height > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickCamera {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y: f32,
    pub aspect: f32,
}

fn normalize_vec3_f64(dx: f64, dy: f64, dz: f64, fallback: Vec3) -> Vec3 {
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len > 0.0 && len.is_finite() {
        let out = Vec3::new((dx / len) as f32, (dy / len) as f32, (dz / len) as f32);
        if out.is_finite() {
            return out;
        }
    }
    fallback
}

impl PickCamera {
    #[inline]
    pub const fn new(eye: Vec3, target: Vec3, fov_y: f32, aspect: f32) -> Self {
        Self {
            eye,
            target,
            fov_y,
            aspect,
        }
    }

    /// Returns `true` iff camera parameters are finite and in valid ranges.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.eye.is_finite()
            && self.target.is_finite()
            && self.fov_y.is_finite()
            && self.fov_y > 0.0
            && self.fov_y < 180.0
            && self.aspect.is_finite()
            && self.aspect > 0.0
    }

    /// Forward, right, and up unit vectors, plus `tan(fov_y / 2)`.
    fn basis(&self) -> (Vec3, Vec3, Vec3, f32) {
        let f = normalize_vec3_f64(
            f64::from(self.target.x) - f64::from(self.eye.x),
            f64::from(self.target.y) - f64::from(self.eye.y),
            f64::from(self.target.z) - f64::from(self.eye.z),
            Vec3::NEG_Z,
        );
        let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
        let u = r.cross(f);
        let t = dmath::tan(self.fov_y.to_radians() * 0.5);
        (f, r, u, t)
    }

    /// Fallible ray through normalized viewport coordinates `(u, v)` in `[0, 1]`.
    /// Returns `None` if camera parameters or `(u, v)` are invalid/non-finite.
    pub fn try_ray(&self, u: f32, v: f32) -> Option<Ray> {
        if !self.is_valid() || !u.is_finite() || !v.is_finite() {
            return None;
        }
        let (f, r, up, t) = self.basis();
        if !(t > 0.0 && t.is_finite()) {
            return None;
        }
        let nx = (f64::from(u) * 2.0 - 1.0) * f64::from(t) * f64::from(self.aspect);
        let ny = (1.0 - f64::from(v) * 2.0) * f64::from(t);
        let dx = f64::from(f.x) + f64::from(r.x) * nx + f64::from(up.x) * ny;
        let dy = f64::from(f.y) + f64::from(r.y) * nx + f64::from(up.y) * ny;
        let dz = f64::from(f.z) + f64::from(r.z) * nx + f64::from(up.z) * ny;
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if !(len > 0.0 && len.is_finite()) {
            return None;
        }
        let dir = Vec3::new((dx / len) as f32, (dy / len) as f32, (dz / len) as f32);
        dir.is_finite().then_some(Ray {
            origin: self.eye,
            dir,
        })
    }

    /// Casts a ray through normalized viewport coordinates `(u, v)` in `[0, 1]`
    /// (left-to-right, top-to-bottom). Assumes a valid camera; use [`Self::try_ray`]
    /// for fallible validation.
    pub fn ray(&self, u: f32, v: f32) -> Ray {
        let (f, r, up, t) = self.basis();
        let nx = (u * 2.0 - 1.0) * t * self.aspect;
        let ny = (1.0 - v * 2.0) * t;
        Ray {
            origin: self.eye,
            dir: (f + r * nx + up * ny).normalize(),
        }
    }

    /// Fallible ray through pixel `(x, y)` of a `w × h` viewport (pixel centers at `+0.5`).
    /// Returns `None` if `w <= 0`, `h <= 0`, or any parameter is non-finite/invalid.
    pub fn try_ray_px(&self, x: f32, y: f32, w: f32, h: f32) -> Option<Ray> {
        if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0)
        {
            return None;
        }
        self.try_ray((x + 0.5) / w, (y + 0.5) / h)
    }

    /// Casts a ray through pixel `(x, y)` of a `w × h` viewport (pixel centers at `+0.5`).
    /// Assumes positive finite `w` and `h`; prefer [`Self::try_ray_px`] for untrusted sizes.
    pub fn ray_px(&self, x: f32, y: f32, w: f32, h: f32) -> Ray {
        self.ray((x + 0.5) / w, (y + 0.5) / h)
    }

    /// Projects world point `p` into normalized viewport coordinates `(u, v)`
    /// (points inside the viewport lie in `[0, 1]`; off-screen points in front
    /// of the camera return finite coordinates outside `[0, 1]`). Returns `None`
    /// if `p` lies behind the camera, camera parameters are invalid, or the
    /// projection overflows/underflows.
    pub fn project(&self, p: Vec3) -> Option<(f32, f32)> {
        if !self.is_valid() || !p.is_finite() {
            return None;
        }
        let (f, r, up, t) = self.basis();
        let t64 = f64::from(t);
        let tx = t64 * f64::from(self.aspect);
        if !(t64 > 0.0 && t64.is_finite() && tx > 0.0 && tx.is_finite()) {
            return None;
        }
        let dx = f64::from(p.x) - f64::from(self.eye.x);
        let dy = f64::from(p.y) - f64::from(self.eye.y);
        let dz = f64::from(p.z) - f64::from(self.eye.z);
        let depth = dx * f64::from(f.x) + dy * f64::from(f.y) + dz * f64::from(f.z);
        if depth <= 1e-6 || !depth.is_finite() {
            return None;
        }
        let rx = dx * f64::from(r.x) + dy * f64::from(r.y) + dz * f64::from(r.z);
        let uy = dx * f64::from(up.x) + dy * f64::from(up.y) + dz * f64::from(up.z);
        let u = ((rx / depth / tx + 1.0) * 0.5) as f32;
        let v = ((1.0 - uy / depth / t64) * 0.5) as f32;
        (u.is_finite() && v.is_finite()).then_some((u, v))
    }
}

impl Ray {
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }

    /// Intersects the ray with horizontal plane `y`, returning `None` if parallel,
    /// behind the origin, or non-finite.
    pub fn ground(&self, y: f32) -> Option<Vec3> {
        if !self.origin.is_finite()
            || !self.dir.is_finite()
            || self.dir.y.abs() <= 1e-9
            || !y.is_finite()
        {
            return None;
        }
        let t = (y - self.origin.y) / self.dir.y;
        if !(t.is_finite() && t > 0.0) {
            return None;
        }
        let p = self.at(t);
        p.is_finite().then_some(p)
    }

    /// Marches along the ray in fixed index increments `t = k * step` up to `max`
    /// (capped at [`MAX_MARCH`] steps) to find the first intersection at or below
    /// `height(x, z)`, then refines with 8 bisection steps (`step / 256`).
    ///
    /// Returns `None` if the ray is non-finite, `step <= 0`, `max < 0`, either is
    /// non-finite, `t` overflows `f32`, or no hit occurs within the march budget.
    pub fn heightfield(
        &self,
        height: impl Fn(f32, f32) -> f32,
        step: f32,
        max: f32,
    ) -> Option<Vec3> {
        if !(self.origin.is_finite()
            && self.dir.is_finite()
            && step > 0.0
            && step.is_finite()
            && max >= 0.0
            && max.is_finite())
        {
            return None;
        }
        let below = |t: f32| -> Option<bool> {
            let p = self.at(t);
            if !p.is_finite() {
                return None;
            }
            let h = height(p.x, p.z);
            h.is_finite().then_some(p.y <= h)
        };
        if below(0.0)? {
            return Some(self.origin);
        }
        let n = ((f64::from(max) / f64::from(step)) as u64).min(MAX_MARCH);
        let mut a = 0.0f32;
        for k in 1..=n {
            let t = (f64::from(k as u32) * f64::from(step)) as f32;
            if !t.is_finite() || t > max {
                break;
            }
            let Some(is_below) = below(t) else {
                break;
            };
            if is_below {
                let mut b = t;
                for _ in 0..8 {
                    let m = a + (b - a) * 0.5;
                    if below(m).unwrap_or(false) {
                        b = m;
                    } else {
                        a = m;
                    }
                }
                let hit = self.at(b);
                return hit.is_finite().then_some(hit);
            }
            a = t;
        }
        None
    }
}
