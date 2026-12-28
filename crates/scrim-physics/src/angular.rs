//! Deterministic `f64` 6-DOF rotational inertia, midpoint angular-momentum
//! integration, and anisotropic contact-point Delassus math for [`crate::AngularBody`].
//!
//! All trigonometric evaluations route through [`scrim_math::dmath`] and all
//! `f64` arithmetic uses standard IEEE-754 operations (`+`, `-`, `*`, `/`, `sqrt`)
//! for 4-way cross-OS bit-exact determinism (`x86_64`, `arm64`, `macos-arm64`,
//! `windows-x86_64`).

use scrim_core::glam::{Quat, Vec3};
use scrim_math::dmath;

pub(crate) const ZERO_MAT3: [[f64; 3]; 3] = [[0.0; 3]; 3];

#[inline]
pub(crate) fn canon_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
pub(crate) fn v3_to_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[inline]
pub(crate) fn f64_to_v3(v: [f64; 3]) -> Vec3 {
    Vec3::new(
        canon_f32(v[0] as f32),
        canon_f32(v[1] as f32),
        canon_f32(v[2] as f32),
    )
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub(crate) fn clamp_len3(v: [f64; 3], max_len: f64) -> [f64; 3] {
    if max_len <= 0.0 {
        return [0.0; 3];
    }
    let l2 = dot3(v, v);
    if l2 > max_len * max_len {
        let inv = max_len / l2.sqrt();
        scale3(v, inv)
    } else {
        v
    }
}

#[inline]
pub(crate) fn mat3_mul_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub(crate) fn quat_to_f64(q: Quat) -> [f64; 4] {
    quat_normalize_f64([
        f64::from(q.x),
        f64::from(q.y),
        f64::from(q.z),
        f64::from(q.w),
    ])
}

#[inline]
pub(crate) fn f64_to_quat(q: [f64; 4]) -> Quat {
    let u = quat_normalize_f64(q);
    Quat::from_xyzw(
        canon_f32(u[0] as f32),
        canon_f32(u[1] as f32),
        canon_f32(u[2] as f32),
        canon_f32(u[3] as f32),
    )
}

#[inline]
pub(crate) fn quat_normalize_f64(q: [f64; 4]) -> [f64; 4] {
    let l2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if l2 <= 0.0 || !l2.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / l2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
pub(crate) fn quat_mul_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

/// Returns the 3 orthonormal world-space basis columns `[u0, u1, u2]` of unit quaternion `q`.
#[inline]
pub(crate) fn quat_basis_columns(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    let u0 = [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)];
    let u1 = [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)];
    let u2 = [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)];
    [u0, u1, u2]
}

/// Rotates `v` by unit quaternion `q` in `f64` (`R * v`).
#[inline]
pub(crate) fn quat_rotate_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [u0, u1, u2] = quat_basis_columns(q);
    [
        u0[0] * v[0] + u1[0] * v[1] + u2[0] * v[2],
        u0[1] * v[0] + u1[1] * v[1] + u2[1] * v[2],
        u0[2] * v[0] + u1[2] * v[1] + u2[2] * v[2],
    ]
}

/// Rotates `v` by the inverse (conjugate) of unit quaternion `q` in `f64` (`R^T * v`).
#[inline]
pub(crate) fn quat_inv_rotate_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [u0, u1, u2] = quat_basis_columns(q);
    [dot3(u0, v), dot3(u1, v), dot3(u2, v)]
}

/// Computes `R * diag(diag) * R^T` in `f64`, where `R` is the world orientation of the
/// body's principal inertia frame (`q_body * q_frame`).
///
/// Manifestly symmetric (`M[i][j] == M[j][i]`) and positive-semidefinite when `diag >= 0`.
pub(crate) fn world_tensor_from_principal(
    q_body: [f64; 4],
    q_frame: [f64; 4],
    diag: [f64; 3],
) -> [[f64; 3]; 3] {
    let q_p = quat_normalize_f64(quat_mul_f64(q_body, q_frame));
    let cols = quat_basis_columns(q_p);
    let mut m = [[0.0_f64; 3]; 3];
    for k in 0..3 {
        let d = diag[k];
        if d == 0.0 {
            continue;
        }
        let u = cols[k];
        m[0][0] += d * u[0] * u[0];
        m[0][1] += d * u[0] * u[1];
        m[0][2] += d * u[0] * u[2];
        m[1][1] += d * u[1] * u[1];
        m[1][2] += d * u[1] * u[2];
        m[2][2] += d * u[2] * u[2];
    }
    m[1][0] = m[0][1];
    m[2][0] = m[0][2];
    m[2][1] = m[1][2];
    m
}

/// Advances unit quaternion `q` by world-space angular velocity `omega` over `dt`
/// via the exact exponential map `exp(dt * omega) * q` (left-multiplied for world `omega`).
pub(crate) fn quat_exp_step_f64(q: [f64; 4], omega: [f64; 3], dt: f64) -> [f64; 4] {
    let w_len = len3(omega);
    let theta = w_len * dt;
    if theta == 0.0 || !theta.is_finite() {
        return q;
    }
    let half = 0.5 * theta;
    let (dq_xyz, dq_w) = if half <= 1.0e-3 {
        // 16-digit f64 Taylor expansion avoids division by tiny w_len and matches sin(half)/w_len.
        let h2 = half * half;
        let sinc_half = 1.0 - h2 / 6.0 + (h2 * h2) / 120.0;
        let coeff = 0.5 * dt * sinc_half;
        let c = 1.0 - 0.5 * h2 + (h2 * h2) / 24.0;
        (scale3(omega, coeff), c)
    } else {
        let (s, c) = dmath::sin_cos(half as f32);
        let coeff = f64::from(s) / w_len;
        (scale3(omega, coeff), f64::from(c))
    };
    let dq = [dq_xyz[0], dq_xyz[1], dq_xyz[2], dq_w];
    quat_normalize_f64(quat_mul_f64(dq, q))
}

/// Integrates a dynamic rigid body's world orientation and angular velocity over `sub_dt`
/// by conserving world-space angular momentum `L = I_world(R) * omega` through a 2nd-order
/// midpoint exponential step (capturing gyroscopic nutation while conserving `L` to machine
/// precision in torque-free, undamped free flight).
///
/// Returns `(q_next, omega_next, inv_inertia_world_next)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_dynamic_angular_substep(
    q_body: [f64; 4],
    q_frame: [f64; 4],
    principal: [f64; 3],
    inv_principal: [f64; 3],
    omega: [f64; 3],
    torque: [f64; 3],
    angular_impulse: [f64; 3],
    angular_damping: f64,
    max_angular_speed: f64,
    sub_dt: f64,
) -> ([f64; 4], [f64; 3], [[f64; 3]; 3]) {
    let i0 = world_tensor_from_principal(q_body, q_frame, principal);
    let mut l_vec = add3(
        add3(mat3_mul_vec3(i0, omega), scale3(torque, sub_dt)),
        angular_impulse,
    );
    let damp = 1.0 / (1.0 + angular_damping * sub_dt);
    l_vec = scale3(l_vec, damp);

    let inv_i0 = world_tensor_from_principal(q_body, q_frame, inv_principal);
    let mut omega0 = mat3_mul_vec3(inv_i0, l_vec);
    if len3(omega0) > max_angular_speed {
        omega0 = clamp_len3(omega0, max_angular_speed);
        l_vec = mat3_mul_vec3(i0, omega0);
    }

    let q_mid = quat_exp_step_f64(q_body, omega0, 0.5 * sub_dt);
    let inv_i_mid = world_tensor_from_principal(q_mid, q_frame, inv_principal);
    let omega_mid = clamp_len3(mat3_mul_vec3(inv_i_mid, l_vec), max_angular_speed);

    let q_next = quat_exp_step_f64(q_body, omega_mid, sub_dt);
    let inv_i_next = world_tensor_from_principal(q_next, q_frame, inv_principal);
    let omega_next = clamp_len3(mat3_mul_vec3(inv_i_next, l_vec), max_angular_speed);

    (q_next, omega_next, inv_i_next)
}

/// Constructs a deterministic right-handed orthonormal tangent basis `(t1, t2)` perpendicular
/// to unit normal `n` in `f64`.
pub(crate) fn tangent_basis_f64(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    let ref_axis = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let raw_t1 = cross3(n, ref_axis);
    let t1_len = len3(raw_t1);
    let t1 = if t1_len > 1.0e-15 {
        scale3(raw_t1, 1.0 / t1_len)
    } else {
        [1.0, 0.0, 0.0]
    };
    let raw_t2 = cross3(n, t1);
    let t2_len = len3(raw_t2);
    let t2 = if t2_len > 1.0e-15 {
        scale3(raw_t2, 1.0 / t2_len)
    } else {
        [0.0, 1.0, 0.0]
    };
    (t1, t2)
}

/// Computes contact-point world velocity `v + omega × r` in `f64`.
#[inline]
pub(crate) fn point_velocity_f64(vel: [f64; 3], omega: [f64; 3], r: [f64; 3]) -> [f64; 3] {
    add3(vel, cross3(omega, r))
}
