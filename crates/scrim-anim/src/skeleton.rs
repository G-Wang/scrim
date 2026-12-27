//! Clean-room flat topological [`Skeleton`], [`Trs`], [`LocalPose`], [`ModelPose`],
//! and [`SkinPalette`] with bit-exact scalar matrix math (`x86_64 == arm64`).

use std::collections::BTreeMap;

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{
    angle_between, dot4, nlerp, normalize4, quat_mul, quat_rotate_vec3, slerp,
};

use crate::anim_err;
use crate::types::{
    MAX_ANIM_COORD, MAX_BONE_SCALE, MIN_BONE_SCALE, canon_f32, canon_quat, canon_vec3,
    vec3_in_range,
};

/// Hard upper bound on bones per [`Skeleton`] (DoS-safe decode & build limit).
pub const MAX_SKELETON_BONES: usize = 256;

/// Local or model-space bone transform (`Translation`, unit `Rotation`, positive `Scale`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trs {
    /// Local or model translation (`m`).
    pub translation: Vec3,
    /// Unit orientation quaternion.
    pub rotation: Quat,
    /// Positive per-axis scale (`Vec3::ONE` by default).
    pub scale: Vec3,
}

impl Default for Trs {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Trs {
    /// Identity bone transform.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Constructs a [`Trs`] with translation and identity rotation/scale.
    #[inline]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    /// Constructs a [`Trs`] with translation, rotation, and unit scale.
    #[inline]
    pub const fn from_tr(translation: Vec3, rotation: Quat) -> Self {
        Self {
            translation,
            rotation,
            scale: Vec3::ONE,
        }
    }

    /// Validates finite bounds, positive scale in `[MIN_BONE_SCALE, MAX_BONE_SCALE]`,
    /// and finite non-zero quaternion, returning a canonicalized copy.
    pub fn validated(self, label: &str) -> Result<Self, Error> {
        self.validated_with_bounds(MAX_ANIM_COORD, MIN_BONE_SCALE, MAX_BONE_SCALE, label)
    }

    /// Validates finite bounds against caller-provided coordinate/scale limits and a finite
    /// non-zero quaternion, returning a canonicalized copy.
    pub fn validated_with_bounds(
        self,
        max_coord: f32,
        min_scale: f32,
        max_scale: f32,
        label: &str,
    ) -> Result<Self, Error> {
        if !vec3_in_range(self.translation, -max_coord, max_coord) {
            return Err(anim_err(format!(
                "{label}: translation={:?} must be finite and in [-{max_coord}, {max_coord}]",
                self.translation
            )));
        }
        if !vec3_in_range(self.scale, min_scale, max_scale) {
            return Err(anim_err(format!(
                "{label}: scale={:?} must be finite and in [{min_scale}, {max_scale}]",
                self.scale
            )));
        }
        let q = self.rotation;
        if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
            return Err(anim_err(format!("{label}: rotation={q:?} must be finite")));
        }
        let l2 = dot4(q, q);
        if !l2.is_finite() || l2 < 1e-6 {
            return Err(anim_err(format!(
                "{label}: rotation={q:?} has degenerate zero length"
            )));
        }
        let unit = if (l2 - 1.0).abs() <= 2e-6 {
            q
        } else {
            normalize4(q)
        };
        Ok(Self {
            translation: canon_vec3(self.translation),
            rotation: canon_quat(unit),
            scale: canon_vec3(self.scale),
        })
    }

    /// Canonicalizes `-0.0` lanes and quaternion sign hemisphere without altering geometry.
    #[inline]
    pub fn canonicalized(self) -> Self {
        Self {
            translation: canon_vec3(self.translation),
            rotation: canon_quat(self.rotation),
            scale: canon_vec3(self.scale),
        }
    }

    /// Deterministic scalar composition `parent * child` (`T_p + R_p * (S_p * T_c)`, `R_p * R_c`, `S_p * S_c`).
    #[inline]
    pub fn compose(parent: Self, child: Self) -> Self {
        let scaled = Vec3::new(
            parent.scale.x * child.translation.x,
            parent.scale.y * child.translation.y,
            parent.scale.z * child.translation.z,
        );
        let t = parent.translation + quat_rotate_vec3(parent.rotation, scaled);
        let r = normalize4(quat_mul(parent.rotation, child.rotation));
        let s = Vec3::new(
            parent.scale.x * child.scale.x,
            parent.scale.y * child.scale.y,
            parent.scale.z * child.scale.z,
        );
        Self {
            translation: t,
            rotation: r,
            scale: s,
        }
    }

    /// Transforms a 3D point `p` by this `Trs` (`translation + rotation * (scale * p)`).
    #[inline]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let scaled = Vec3::new(self.scale.x * p.x, self.scale.y * p.y, self.scale.z * p.z);
        self.translation + quat_rotate_vec3(self.rotation, scaled)
    }

    /// Inverse-transforms a 3D point `p` (`(rotation^-1 * (p - translation)) / scale`).
    #[inline]
    pub fn inverse_transform_point(self, p: Vec3) -> Vec3 {
        let inv_r = quat_conjugate(self.rotation);
        let unrot = quat_rotate_vec3(inv_r, p - self.translation);
        Vec3::new(
            unrot.x / self.scale.x,
            unrot.y / self.scale.y,
            unrot.z / self.scale.z,
        )
    }

    /// Exact shortest-arc interpolation between `a` and `b` at `t in [0, 1]`.
    #[inline]
    pub fn blend(a: Self, b: Self, t: f32) -> Self {
        let t = dmath::clamp(t, 0.0, 1.0);
        let s = 1.0 - t;
        Self {
            translation: Vec3::new(
                a.translation.x * s + b.translation.x * t,
                a.translation.y * s + b.translation.y * t,
                a.translation.z * s + b.translation.z * t,
            ),
            rotation: slerp(a.rotation, b.rotation, t),
            scale: Vec3::new(
                a.scale.x * s + b.scale.x * t,
                a.scale.y * s + b.scale.y * t,
                a.scale.z * s + b.scale.z * t,
            ),
        }
    }

    /// Fast shortest-arc `nlerp` blend between `a` and `b` at `t in [0, 1]`.
    #[inline]
    pub fn blend_fast(a: Self, b: Self, t: f32) -> Self {
        let t = dmath::clamp(t, 0.0, 1.0);
        let s = 1.0 - t;
        Self {
            translation: Vec3::new(
                a.translation.x * s + b.translation.x * t,
                a.translation.y * s + b.translation.y * t,
                a.translation.z * s + b.translation.z * t,
            ),
            rotation: nlerp(a.rotation, b.rotation, t),
            scale: Vec3::new(
                a.scale.x * s + b.scale.x * t,
                a.scale.y * s + b.scale.y * t,
                a.scale.z * s + b.scale.z * t,
            ),
        }
    }

    /// Applies additive offset `(sample - ref_pose) * weight` onto `base`.
    ///
    /// Rotation delta `dq = slerp(I, sample.rotation * ref_pose.rotation^-1, weight)` is
    /// left-multiplied (`dq * base.rotation`) in the bone's parent space.
    #[inline]
    pub fn apply_additive(base: Self, sample: Self, ref_pose: Self, weight: f32) -> Self {
        let w = dmath::clamp(weight, 0.0, 1.0);
        if w <= 0.0 {
            return base;
        }
        let dt = (sample.translation - ref_pose.translation) * w;
        let dq_full = normalize4(quat_mul(sample.rotation, quat_conjugate(ref_pose.rotation)));
        let dq = slerp(Quat::IDENTITY, dq_full, w);
        let ds = Vec3::new(
            dmath::clamp(
                base.scale.x + (sample.scale.x - ref_pose.scale.x) * w,
                MIN_BONE_SCALE,
                MAX_BONE_SCALE,
            ),
            dmath::clamp(
                base.scale.y + (sample.scale.y - ref_pose.scale.y) * w,
                MIN_BONE_SCALE,
                MAX_BONE_SCALE,
            ),
            dmath::clamp(
                base.scale.z + (sample.scale.z - ref_pose.scale.z) * w,
                MIN_BONE_SCALE,
                MAX_BONE_SCALE,
            ),
        );
        Self {
            translation: base.translation + dt,
            rotation: normalize4(quat_mul(dq, base.rotation)),
            scale: ds,
        }
    }

    /// Converts this `Trs` to a column-major 4×4 matrix `[f32; 16]` using explicit scalar math.
    #[inline]
    pub fn to_mat4(self) -> [f32; 16] {
        let q = self.rotation;
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        let sx = self.scale.x;
        let sy = self.scale.y;
        let sz = self.scale.z;

        [
            canon_f32((1.0 - (yy + zz)) * sx),
            canon_f32((xy + wz) * sx),
            canon_f32((xz - wy) * sx),
            0.0,
            canon_f32((xy - wz) * sy),
            canon_f32((1.0 - (xx + zz)) * sy),
            canon_f32((yz + wx) * sy),
            0.0,
            canon_f32((xz + wy) * sz),
            canon_f32((yz - wx) * sz),
            canon_f32((1.0 - (xx + yy)) * sz),
            0.0,
            canon_f32(self.translation.x),
            canon_f32(self.translation.y),
            canon_f32(self.translation.z),
            1.0,
        ]
    }

    /// Computes the exact inverse column-major 4×4 matrix of this `Trs` (`S^-1 * R^-1 * T^-1`).
    #[inline]
    pub fn to_inverse_mat4(self) -> [f32; 16] {
        let inv_r = quat_conjugate(self.rotation);
        let inv_s = Vec3::new(1.0 / self.scale.x, 1.0 / self.scale.y, 1.0 / self.scale.z);
        let neg_t = quat_rotate_vec3(inv_r, -self.translation);
        let tx = neg_t.x * inv_s.x;
        let ty = neg_t.y * inv_s.y;
        let tz = neg_t.z * inv_s.z;

        // Upper-left 3x3 is `diag(inv_s) * R^T` (column-major).
        let q = inv_r;
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        // Column j of `diag(inv_s) * M(inv_r)` multiplies row i by `inv_s[i]`.
        [
            canon_f32((1.0 - (yy + zz)) * inv_s.x),
            canon_f32((xy + wz) * inv_s.y),
            canon_f32((xz - wy) * inv_s.z),
            0.0,
            canon_f32((xy - wz) * inv_s.x),
            canon_f32((1.0 - (xx + zz)) * inv_s.y),
            canon_f32((yz + wx) * inv_s.z),
            0.0,
            canon_f32((xz + wy) * inv_s.x),
            canon_f32((yz - wx) * inv_s.y),
            canon_f32((1.0 - (xx + yy)) * inv_s.z),
            0.0,
            canon_f32(tx),
            canon_f32(ty),
            canon_f32(tz),
            1.0,
        ]
    }
}

/// Unit quaternion conjugate (inverse of a unit quaternion).
#[inline]
pub(crate) fn quat_conjugate(q: Quat) -> Quat {
    Quat::from_xyzw(-q.x, -q.y, -q.z, q.w)
}

/// Bit-exact scalar column-major 4×4 matrix multiplication `a * b`.
#[inline]
pub fn mat4_mul_scalar(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        let b0 = b[col * 4];
        let b1 = b[col * 4 + 1];
        let b2 = b[col * 4 + 2];
        let b3 = b[col * 4 + 3];
        for row in 0..4 {
            let v = (a[row] * b0 + a[4 + row] * b1) + (a[8 + row] * b2 + a[12 + row] * b3);
            out[col * 4 + row] = canon_f32(v);
        }
    }
    out
}

/// Scalar Euclidean length of a [`Vec3`].
#[inline]
pub(crate) fn vec3_len(v: Vec3) -> f32 {
    ((v.x * v.x + v.y * v.y) + v.z * v.z).sqrt()
}

/// Scalar dot product of two [`Vec3`] values.
#[inline]
pub(crate) fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

/// Scalar cross product of two [`Vec3`] values.
#[inline]
pub(crate) fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// Fallible scalar normalization of a [`Vec3`].
#[inline]
pub(crate) fn try_normalize_vec3(v: Vec3) -> Option<Vec3> {
    let l = vec3_len(v);
    if l > 1e-6 && l.is_finite() {
        let inv = 1.0 / l;
        let out = Vec3::new(v.x * inv, v.y * inv, v.z * inv);
        out.is_finite().then_some(out)
    } else {
        None
    }
}

/// Single bone descriptor inside a [`Skeleton`].
#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    /// Unique non-empty bone name.
    pub name: String,
    /// Parent bone index (`None` for root bone; strictly `< self_index` when `Some`).
    pub parent: Option<u16>,
    /// Bind/rest transform in parent-bone local space.
    pub bind_local: Trs,
}

impl Bone {
    /// Constructs a validated bone descriptor.
    pub fn new(name: impl Into<String>, parent: Option<u16>, bind_local: Trs) -> Self {
        Self {
            name: name.into(),
            parent,
            bind_local,
        }
    }
}

/// Flat, topologically-sorted, cache-friendly 3D bone hierarchy (`parent < child`).
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    name: String,
    bones: Vec<Bone>,
    bind_model: Vec<Trs>,
    inv_bind_mats: Vec<[f32; 16]>,
    name_to_index: BTreeMap<String, u16>,
}

impl Skeleton {
    /// Builds and validates a topologically ordered [`Skeleton`].
    ///
    /// Enforces `1..=MAX_SKELETON_BONES`, unique non-empty names, strict topological order
    /// (`parent < index`), and valid finite bind transforms.
    pub fn new(name: impl Into<String>, bones: Vec<Bone>) -> Result<Self, Error> {
        let name = name.into();
        if name.is_empty() || name.len() > crate::clip::MAX_NAME_LEN {
            return Err(anim_err(format!(
                "Skeleton name length {} must be in 1..={}",
                name.len(),
                crate::clip::MAX_NAME_LEN
            )));
        }
        if bones.is_empty() || bones.len() > MAX_SKELETON_BONES {
            return Err(anim_err(format!(
                "Skeleton `{name}` bone count {} must be in 1..={MAX_SKELETON_BONES}",
                bones.len()
            )));
        }

        let mut clean_bones = Vec::with_capacity(bones.len());
        let mut bind_model = Vec::with_capacity(bones.len());
        let mut inv_bind_mats = Vec::with_capacity(bones.len());
        let mut name_to_index = BTreeMap::new();

        for (i, b) in bones.into_iter().enumerate() {
            if b.name.is_empty() || b.name.len() > crate::clip::MAX_NAME_LEN {
                return Err(anim_err(format!(
                    "Skeleton `{name}` bone[{i}] name length {} must be in 1..={}",
                    b.name.len(),
                    crate::clip::MAX_NAME_LEN
                )));
            }
            if name_to_index.contains_key(&b.name) {
                return Err(anim_err(format!(
                    "Skeleton `{name}` has duplicate bone name `{}`",
                    b.name
                )));
            }
            if let Some(p) = b.parent
                && (p as usize) >= i
            {
                return Err(anim_err(format!(
                    "Skeleton `{name}` bone[{i}] (`{}`) has non-topological parent {p} (must be < {i})",
                    b.name
                )));
            }
            let bind_local = b
                .bind_local
                .validated(&format!("Skeleton `{name}` bone[{i}] (`{}`)", b.name))?;
            let model_trs = match b.parent {
                None => bind_local,
                Some(p) => Trs::compose(bind_model[p as usize], bind_local),
            };
            if !vec3_in_range(model_trs.translation, -MAX_ANIM_COORD, MAX_ANIM_COORD)
                || !vec3_in_range(model_trs.scale, MIN_BONE_SCALE, MAX_BONE_SCALE)
            {
                return Err(anim_err(format!(
                    "Skeleton `{name}` bone[{i}] (`{}`) composed bind model transform exceeds valid range",
                    b.name
                )));
            }
            let inv_m = model_trs.to_inverse_mat4();
            if inv_m.iter().any(|x| !x.is_finite()) {
                return Err(anim_err(format!(
                    "Skeleton `{name}` bone[{i}] (`{}`) inverse bind matrix is non-finite",
                    b.name
                )));
            }

            name_to_index.insert(b.name.clone(), i as u16);
            clean_bones.push(Bone {
                name: b.name,
                parent: b.parent,
                bind_local,
            });
            bind_model.push(model_trs);
            inv_bind_mats.push(inv_m);
        }

        Ok(Self {
            name,
            bones: clean_bones,
            bind_model,
            inv_bind_mats,
            name_to_index,
        })
    }

    /// Builds a topologically ordered [`Skeleton`] using caller-provided explicit
    /// column-major 4×4 inverse bind matrices (e.g., imported from glTF 2.0
    /// `skin.inverseBindMatrices`) instead of deriving them from `bind_local`.
    ///
    /// Every matrix is validated to be finite, affine (bottom row `[0, 0, 0, 1]`
    /// within `1e-4`), and orientation-preserving (`det(upper 3x3) > 1e-12`), with
    /// `-0.0` canonicalized to `+0.0`. Note that `AnimLibrary` v1 binary snapshots
    /// reconstruct inverse bind matrices from `bind_local` on restore.
    pub fn new_with_inverse_bind_mats(
        name: impl Into<String>,
        bones: Vec<Bone>,
        inv_bind_mats: Vec<[f32; 16]>,
    ) -> Result<Self, Error> {
        let mut skel = Self::new(name, bones)?;
        if inv_bind_mats.len() != skel.bones.len() {
            return Err(anim_err(format!(
                "Skeleton `{}` inv_bind_mats count {} does not match bone count {}",
                skel.name,
                inv_bind_mats.len(),
                skel.bones.len()
            )));
        }
        let mut clean_ibms = Vec::with_capacity(inv_bind_mats.len());
        for (i, m) in inv_bind_mats.into_iter().enumerate() {
            if m.iter().any(|x| !x.is_finite()) {
                return Err(anim_err(format!(
                    "Skeleton `{}` inv_bind_mats[{i}] contains non-finite entries",
                    skel.name
                )));
            }
            if m[3].abs() > 1e-4
                || m[7].abs() > 1e-4
                || m[11].abs() > 1e-4
                || (m[15] - 1.0).abs() > 1e-4
            {
                return Err(anim_err(format!(
                    "Skeleton `{}` inv_bind_mats[{i}] must be affine with bottom row [0, 0, 0, 1]",
                    skel.name
                )));
            }
            let c0 = [m[0] as f64, m[1] as f64, m[2] as f64];
            let c1 = [m[4] as f64, m[5] as f64, m[6] as f64];
            let c2 = [m[8] as f64, m[9] as f64, m[10] as f64];
            let cx = [
                c1[1] * c2[2] - c1[2] * c2[1],
                c1[2] * c2[0] - c1[0] * c2[2],
                c1[0] * c2[1] - c1[1] * c2[0],
            ];
            let det = (c0[0] * cx[0] + c0[1] * cx[1]) + c0[2] * cx[2];
            if !det.is_finite() || det <= 1e-12 {
                return Err(anim_err(format!(
                    "Skeleton `{}` inv_bind_mats[{i}] has non-positive or degenerate upper-3x3 determinant {det}",
                    skel.name
                )));
            }
            let mut clean = [0.0_f32; 16];
            for (dst, src) in clean.iter_mut().zip(m.iter()) {
                *dst = canon_f32(*src);
            }
            clean[3] = 0.0;
            clean[7] = 0.0;
            clean[11] = 0.0;
            clean[15] = 1.0;
            clean_ibms.push(clean);
        }
        skel.inv_bind_mats = clean_ibms;
        Ok(skel)
    }

    /// Clean-room 18-bone procedural humanoid biped skeleton (`+Y` up, `+Z` forward, feet at `y = 0.0`).
    pub fn humanoid_biped(name: impl Into<String>) -> Self {
        let bones = vec![
            // 0: root on ground
            Bone::new("root", None, Trs::IDENTITY),
            // 1: pelvis
            Bone::new(
                "pelvis",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.95, 0.0)),
            ),
            // 2: spine
            Bone::new(
                "spine",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.22, 0.0)),
            ),
            // 3: chest
            Bone::new(
                "chest",
                Some(2),
                Trs::from_translation(Vec3::new(0.0, 0.25, 0.0)),
            ),
            // 4: neck
            Bone::new(
                "neck",
                Some(3),
                Trs::from_translation(Vec3::new(0.0, 0.16, 0.0)),
            ),
            // 5: head
            Bone::new(
                "head",
                Some(4),
                Trs::from_translation(Vec3::new(0.0, 0.12, 0.0)),
            ),
            // 6..=8: left arm
            Bone::new(
                "upper_arm_l",
                Some(3),
                Trs::from_translation(Vec3::new(0.20, 0.10, 0.0)),
            ),
            Bone::new(
                "forearm_l",
                Some(6),
                Trs::from_translation(Vec3::new(0.0, -0.30, 0.0)),
            ),
            Bone::new(
                "hand_l",
                Some(7),
                Trs::from_translation(Vec3::new(0.0, -0.26, 0.0)),
            ),
            // 9..=11: right arm
            Bone::new(
                "upper_arm_r",
                Some(3),
                Trs::from_translation(Vec3::new(-0.20, 0.10, 0.0)),
            ),
            Bone::new(
                "forearm_r",
                Some(9),
                Trs::from_translation(Vec3::new(0.0, -0.30, 0.0)),
            ),
            Bone::new(
                "hand_r",
                Some(10),
                Trs::from_translation(Vec3::new(0.0, -0.26, 0.0)),
            ),
            // 12..=14: left leg (pelvis y=0.95 -> thigh 0.90 -> shin 0.45 -> foot 0.00)
            Bone::new(
                "thigh_l",
                Some(1),
                Trs::from_translation(Vec3::new(0.11, -0.05, 0.0)),
            ),
            Bone::new(
                "shin_l",
                Some(12),
                Trs::from_translation(Vec3::new(0.0, -0.45, 0.0)),
            ),
            Bone::new(
                "foot_l",
                Some(13),
                Trs::from_translation(Vec3::new(0.0, -0.45, 0.0)),
            ),
            // 15..=17: right leg
            Bone::new(
                "thigh_r",
                Some(1),
                Trs::from_translation(Vec3::new(-0.11, -0.05, 0.0)),
            ),
            Bone::new(
                "shin_r",
                Some(15),
                Trs::from_translation(Vec3::new(0.0, -0.45, 0.0)),
            ),
            Bone::new(
                "foot_r",
                Some(16),
                Trs::from_translation(Vec3::new(0.0, -0.45, 0.0)),
            ),
        ];
        Self::new(name, bones).expect("valid procedural humanoid biped skeleton")
    }

    /// Skeleton asset name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Flat topologically ordered slice of bones.
    #[inline]
    pub fn bones(&self) -> &[Bone] {
        &self.bones
    }

    /// Number of bones (`1..=MAX_SKELETON_BONES`).
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    /// Precomputed model-space bind pose transforms.
    #[inline]
    pub fn bind_model(&self) -> &[Trs] {
        &self.bind_model
    }

    /// Precomputed inverse bind matrices (`column-major [f32; 16]`).
    #[inline]
    pub fn inv_bind_mats(&self) -> &[[f32; 16]] {
        &self.inv_bind_mats
    }

    /// Looks up bone index by name in `O(log B)`.
    #[inline]
    pub fn bone_index(&self, name: &str) -> Option<usize> {
        self.name_to_index.get(name).map(|&i| i as usize)
    }

    /// Returns a boolean mask marking `root_idx` and all its descendants (`true`).
    pub fn subtree_mask(&self, root_idx: usize) -> Vec<bool> {
        let mut mask = vec![false; self.bones.len()];
        if root_idx >= self.bones.len() {
            return mask;
        }
        mask[root_idx] = true;
        // Strict topological order guarantees every parent is visited before its children.
        for i in (root_idx + 1)..self.bones.len() {
            if let Some(p) = self.bones[i].parent
                && mask[p as usize]
            {
                mask[i] = true;
            }
        }
        mask
    }

    /// Produces a [`LocalPose`] initialized to the skeleton's rest bind pose.
    pub fn bind_local_pose(&self) -> LocalPose {
        LocalPose {
            bones: self.bones.iter().map(|b| b.bind_local).collect(),
        }
    }

    /// Evaluates flat forward kinematics (`LocalPose -> ModelPose`) in a single linear pass.
    pub fn eval_model_pose(&self, local: &LocalPose, out: &mut ModelPose) {
        out.bones.resize(self.bones.len(), Trs::IDENTITY);
        for i in 0..self.bones.len() {
            out.bones[i] = match self.bones[i].parent {
                None => local.bones[i],
                Some(p) => Trs::compose(out.bones[p as usize], local.bones[i]),
            };
        }
    }

    /// Computes column-major skinning matrices (`model_mat[i] * inv_bind_mat[i]`) in a flat pass.
    pub fn eval_skin_palette(&self, model: &ModelPose, out: &mut SkinPalette) {
        out.matrices.resize(self.bones.len(), [0.0; 16]);
        for i in 0..self.bones.len() {
            let mm = model.bones[i].to_mat4();
            out.matrices[i] = mat4_mul_scalar(&mm, &self.inv_bind_mats[i]);
        }
    }

    /// Maximum translation (`m`) + rotation (`rad`) + scale deviation of `local` from bind pose.
    pub fn max_deviation_from_bind(&self, local: &LocalPose) -> f32 {
        let mut worst = 0.0_f32;
        for (i, bone) in self.bones.iter().enumerate() {
            let cur = local.bones[i];
            let dt = vec3_len(cur.translation - bone.bind_local.translation);
            let dr = angle_between(cur.rotation, bone.bind_local.rotation);
            let ds = vec3_len(cur.scale - bone.bind_local.scale);
            worst = dmath::max(worst, dmath::max(dt, dmath::max(dr, ds)));
        }
        worst
    }
}

/// Per-bone local-space transforms matching a [`Skeleton`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LocalPose {
    /// Local transform per bone index.
    pub bones: Vec<Trs>,
}

/// Per-bone model-space (skeleton-space) transforms computed via forward kinematics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelPose {
    /// Model-space transform per bone index.
    pub bones: Vec<Trs>,
}

/// Per-bone column-major 4×4 skinning matrices (`model_pose * inv_bind_mat`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SkinPalette {
    /// Column-major 4×4 matrix per bone index.
    pub matrices: Vec<[f32; 16]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_bone_chain() -> Vec<Bone> {
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "child",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            ),
        ]
    }

    fn translation_mat4(tx: f32, ty: f32, tz: f32) -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
            tx, ty, tz, 1.0, // col 3
        ]
    }

    #[test]
    fn new_with_inverse_bind_mats_preserves_explicit_ibms_and_canonicalizes_neg_zero() {
        let mut ibm0 = translation_mat4(-0.0, 0.5, 0.0);
        ibm0[3] = -0.0;
        let ibm1 = translation_mat4(0.0, -2.0, 0.0);
        let skel =
            Skeleton::new_with_inverse_bind_mats("explicit", two_bone_chain(), vec![ibm0, ibm1])
                .expect("valid explicit IBMs");
        assert_eq!(skel.inv_bind_mats()[0][12].to_bits(), 0.0_f32.to_bits());
        assert_eq!(skel.inv_bind_mats()[0][13], 0.5);
        assert_eq!(skel.inv_bind_mats()[1][13], -2.0);

        let local = skel.bind_local_pose();
        let mut model = ModelPose::default();
        let mut palette = SkinPalette::default();
        skel.eval_model_pose(&local, &mut model);
        skel.eval_skin_palette(&model, &mut palette);
        // child model_pose is ty=+1.0, explicit IBM is ty=-2.0 -> skin matrix has ty=-1.0
        assert!((palette.matrices[1][13] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn new_with_inverse_bind_mats_rejects_invalid_inputs() {
        // Length mismatch
        let err = Skeleton::new_with_inverse_bind_mats(
            "bad_len",
            two_bone_chain(),
            vec![translation_mat4(0.0, 0.0, 0.0)],
        )
        .unwrap_err();
        assert_eq!(err.code, "E-ANIM");

        // Non-finite entry
        let mut nan_m = translation_mat4(0.0, 0.0, 0.0);
        nan_m[12] = f32::NAN;
        assert_eq!(
            Skeleton::new_with_inverse_bind_mats(
                "bad_nan",
                two_bone_chain(),
                vec![nan_m, translation_mat4(0.0, 0.0, 0.0)]
            )
            .unwrap_err()
            .code,
            "E-ANIM"
        );

        // Non-affine bottom row
        let mut persp = translation_mat4(0.0, 0.0, 0.0);
        persp[3] = 0.01;
        assert_eq!(
            Skeleton::new_with_inverse_bind_mats(
                "bad_affine",
                two_bone_chain(),
                vec![persp, translation_mat4(0.0, 0.0, 0.0)]
            )
            .unwrap_err()
            .code,
            "E-ANIM"
        );

        // Reflection / negative determinant
        let mut refl = translation_mat4(0.0, 0.0, 0.0);
        refl[0] = -1.0;
        assert_eq!(
            Skeleton::new_with_inverse_bind_mats(
                "bad_refl",
                two_bone_chain(),
                vec![refl, translation_mat4(0.0, 0.0, 0.0)]
            )
            .unwrap_err()
            .code,
            "E-ANIM"
        );

        // Singular / zero determinant
        let mut sing = translation_mat4(0.0, 0.0, 0.0);
        sing[10] = 0.0;
        assert_eq!(
            Skeleton::new_with_inverse_bind_mats(
                "bad_sing",
                two_bone_chain(),
                vec![sing, translation_mat4(0.0, 0.0, 0.0)]
            )
            .unwrap_err()
            .code,
            "E-ANIM"
        );
    }
}
