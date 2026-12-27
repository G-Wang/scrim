//! Stateless Tier B volumetric soft-tissue finite-element solver (`scrim-physics::soft_tissue`).
//!
//! Implements clean-room, `#![forbid(unsafe_code)]`, 4-way cross-platform
//! (`x86_64 == arm64 == macOS == Windows`, `dev == release`) bit-exact
//! quasi-static Stable Neo-Hookean (SNH) tetrahedral FEM for hero close-up
//! flesh deformation:
//!
//! - **Constitutive model:** Exact rest-state Hooke-matched Stable Neo-Hookean
//!   strain energy (Smith, De Goes & Kim, *ACM TOG / SIGGRAPH* 2018), well-defined
//!   with finite energy and restoring stress even under complete element inversion
//!   (`J = det(F) <= 0`).
//! - **Solvers ([`SoftTissueSolverKind`]):**
//!   - [`SoftTissueSolverKind::LbfgsArmijo`] — default fixed-window limited-memory
//!     BFGS (Nocedal 1980) with lumped-stiffness diagonal preconditioning and
//!     deterministic Armijo backtracking line search.
//!   - [`SoftTissueSolverKind::ProjectedNewtonPcg`] — Projected Newton using
//!     deterministic 3×3 signed Jacobi SVD, Smith et al. (2019) analytic 9×9 SNH
//!     eigensystem, Chen et al. (2024, CC BY 4.0) absolute eigenvalue filtering
//!     `Λ_m^+ = max(|Λ_m|, 1e-8 μ)`, and matrix-free 3×3 block-Jacobi PCG for
//!     near-incompressible regimes (`ν ∈ [0.47, 0.495]`).
//! - **Unilateral `C^2` SDF contact & stateless lagged Coulomb friction:** Evaluates
//!   `scrim-math::sdf::SdfNode` directly on watertight mesh boundary vertices with
//!   zero Cargo coupling to `scrim-anim` or `scrim-render`.
//! - **Barycentric delta transfer:** [`bind_vertices_to_tet_mesh`] and
//!   [`apply_barycentric_delta`] transfer FEM displacements onto arbitrary render
//!   meshes while preserving fine surface wrinkles and Tier A skinning detail.

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::bits::{canonical_f32, canonical_f64};
use scrim_math::dmath::{clamp_f64, max_f64, min_f64};
use scrim_math::glam::Vec3;
use scrim_math::sdf::{SdfNode, ValidatedSdf};

use crate::physics_err;

/// Maximum number of vertices in a [`TetMesh`] (DoS guard).
pub const MAX_TET_VERTS: usize = 4_096;

/// Maximum number of tetrahedra in a [`TetMesh`] (DoS guard).
pub const MAX_TETS: usize = 16_384;

/// Maximum outer solver iterations (L-BFGS or Projected Newton).
pub const MAX_SOLVE_ITERS: u16 = 128;

/// Maximum Armijo line-search backtracking evaluations per outer step.
pub const MAX_LINE_SEARCH_STEPS: u8 = 16;

/// Maximum inner Preconditioned Conjugate Gradient iterations per Newton step.
pub const MAX_PCG_ITERS: u16 = 128;

/// Maximum L-BFGS history window length.
pub const MAX_LBFGS_MEMORY: u8 = 12;

/// Maximum supported Poisson's ratio (`< 0.5` to prevent singular Lamé `λ`).
pub const MAX_POISSON_RATIO: f32 = 0.495;

/// Maximum surface vertices accepted by [`bind_vertices_to_tet_mesh`] / [`apply_barycentric_delta`].
pub const MAX_BINDS: usize = 65_536;

const MAX_COORD_MAG: f64 = 1.0e4;
const MIN_REST_DET: f64 = 1.0e-18;
const ARMIJO_C1: f64 = 1.0e-4;
const JACOBI_SWEEPS: usize = 12;
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

// ---------------------------------------------------------------------------
// Scalar f64 3D linear algebra helpers (zero libm, zero mul_add, zero DMat*)
// ---------------------------------------------------------------------------

#[inline]
fn c0_f32(x: f32) -> f32 {
    canonical_f32(x)
}

#[inline]
fn c0_f64(x: f64) -> f64 {
    canonical_f64(x)
}

#[inline]
fn vec3_to_f64(v: Vec3) -> [f64; 3] {
    [v.x as f64, v.y as f64, v.z as f64]
}

#[inline]
fn f64_to_vec3(v: [f64; 3]) -> Vec3 {
    Vec3::new(
        c0_f32(v[0] as f32),
        c0_f32(v[1] as f32),
        c0_f32(v[2] as f32),
    )
}

#[inline]
fn is_valid_coord3(v: [f64; 3]) -> bool {
    v[0].is_finite()
        && v[1].is_finite()
        && v[2].is_finite()
        && v[0].abs() <= MAX_COORD_MAG
        && v[1].abs() <= MAX_COORD_MAG
        && v[2].abs() <= MAX_COORD_MAG
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3_sq(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    len3_sq(a).sqrt()
}

/// Column-major 3×3 matrix determinant (`cols = [c0, c1, c2]`).
#[inline]
fn det3(cols: [[f64; 3]; 3]) -> f64 {
    dot3(cols[0], cross3(cols[1], cols[2]))
}

/// Column-major 3×3 matrix-vector product `M * v`.
#[inline]
fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        (m[0][0] * v[0] + m[1][0] * v[1]) + m[2][0] * v[2],
        (m[0][1] * v[0] + m[1][1] * v[1]) + m[2][1] * v[2],
        (m[0][2] * v[0] + m[1][2] * v[1]) + m[2][2] * v[2],
    ]
}

/// Column-major 3×3 matrix product `A * B`.
#[inline]
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        mat3_mul_vec(a, b[0]),
        mat3_mul_vec(a, b[1]),
        mat3_mul_vec(a, b[2]),
    ]
}

/// Frobenius inner product `<A, B>_F = sum_{c, r} A[c][r] * B[c][r]`.
#[inline]
fn frob_dot(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
    (dot3(a[0], b[0]) + dot3(a[1], b[1])) + dot3(a[2], b[2])
}

/// Outer product `u * v^T` stored column-major (`col[c][r] = u[r] * v[c]`).
#[inline]
fn outer3(u: [f64; 3], v: [f64; 3]) -> [[f64; 3]; 3] {
    [scale3(u, v[0]), scale3(u, v[1]), scale3(u, v[2])]
}

/// Column-major 3×3 cofactor matrix `[c1×c2, c2×c0, c0×c1]`.
#[inline]
fn cofactor3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [cross3(m[1], m[2]), cross3(m[2], m[0]), cross3(m[0], m[1])]
}

/// Invert a non-singular column-major 3×3 matrix `M`.
fn invert3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let cof = cofactor3(m);
    let d = dot3(m[0], cof[0]);
    if !d.is_finite() || d.abs() <= MIN_REST_DET {
        return None;
    }
    let inv_d = 1.0 / d;
    // M^{-1} = cof(M)^T / det(M). Column c of M^{-1} is row c of cof(M) scaled by inv_d.
    let inv = [
        [cof[0][0] * inv_d, cof[1][0] * inv_d, cof[2][0] * inv_d],
        [cof[0][1] * inv_d, cof[1][1] * inv_d, cof[2][1] * inv_d],
        [cof[0][2] * inv_d, cof[1][2] * inv_d, cof[2][2] * inv_d],
    ];
    for col in &inv {
        for &val in col {
            if !val.is_finite() {
                return None;
            }
        }
    }
    Some(inv)
}

/// Invert a symmetric 3×3 SPD block (`[k00, k01, k02, k11, k12, k22]`), returning
/// its symmetric inverse `[m00, m01, m02, m11, m12, m22]`. Falls back safely to
/// diagonal inverse if numerically ill-conditioned.
fn invert_sym_spd_3x3(k: [f64; 6]) -> [f64; 6] {
    let (a, b, c, d, e, f) = (k[0], k[1], k[2], k[3], k[4], k[5]);
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    let det = (a * c00 + b * c01) + c * c02;
    let diag_scale = max_f64(a.abs() * d.abs() * f.abs(), 1.0e-30);
    if det.is_finite() && det > 1.0e-18 * diag_scale {
        let inv_det = 1.0 / det;
        let out = [
            c00 * inv_det,
            c01 * inv_det,
            c02 * inv_det,
            c11 * inv_det,
            c12 * inv_det,
            c22 * inv_det,
        ];
        if out.iter().all(|v| v.is_finite()) {
            return out;
        }
    }
    let inv_a = if a > 1.0e-30 { 1.0 / a } else { 1.0 };
    let inv_d = if d > 1.0e-30 { 1.0 / d } else { 1.0 };
    let inv_f = if f > 1.0e-30 { 1.0 / f } else { 1.0 };
    [inv_a, 0.0, 0.0, inv_d, 0.0, inv_f]
}

#[inline]
fn sym3_mul_vec(s: [f64; 6], v: [f64; 3]) -> [f64; 3] {
    [
        (s[0] * v[0] + s[1] * v[1]) + s[2] * v[2],
        (s[1] * v[0] + s[3] * v[1]) + s[4] * v[2],
        (s[2] * v[0] + s[4] * v[1]) + s[5] * v[2],
    ]
}

#[inline]
fn sym3_add_outer(s: &mut [f64; 6], w: f64, v: [f64; 3]) {
    s[0] += w * v[0] * v[0];
    s[1] += w * v[0] * v[1];
    s[2] += w * v[0] * v[2];
    s[3] += w * v[1] * v[1];
    s[4] += w * v[1] * v[2];
    s[5] += w * v[2] * v[2];
}

/// Fixed-sweep deterministic symmetric 3×3 eigendecomposition `S = Q diag(evals) Q^T`.
///
/// Uses Wilkinson's algebraic Givens tangent (zero `sin`/`cos`/`atan2`), returning
/// eigenvalues sorted descending `evals[0] >= evals[1] >= evals[2]` and right-handed
/// orthonormal columns `Q` (`det(Q) = +1`).
fn jacobi_sym_3x3(mut s: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

    for _ in 0..JACOBI_SWEEPS {
        for &(p, r) in &PAIRS {
            let a_pr = s[p][r];
            let thresh = 1.0e-30 * (s[p][p].abs() + s[r][r].abs() + 1.0e-30);
            if a_pr.abs() <= thresh {
                continue;
            }
            let tau = (s[r][r] - s[p][p]) / (2.0 * a_pr);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let cos_t = 1.0 / (1.0 + t * t).sqrt();
            let sin_t = t * cos_t;

            let a_pp = s[p][p];
            let a_rr = s[r][r];
            s[p][p] = a_pp - t * a_pr;
            s[r][r] = a_rr + t * a_pr;
            s[p][r] = 0.0;
            s[r][p] = 0.0;

            let k = 3 - p - r;
            let a_kp = s[k][p];
            let a_kr = s[k][r];
            let new_kp = cos_t * a_kp - sin_t * a_kr;
            let new_kr = sin_t * a_kp + cos_t * a_kr;
            s[k][p] = new_kp;
            s[p][k] = new_kp;
            s[k][r] = new_kr;
            s[r][k] = new_kr;

            let qp = q[p];
            let qr = q[r];
            for row in 0..3 {
                q[p][row] = cos_t * qp[row] - sin_t * qr[row];
                q[r][row] = sin_t * qp[row] + cos_t * qr[row];
            }
        }
    }

    let mut evals = [s[0][0], s[1][1], s[2][2]];
    let mut vecs = q;

    // Deterministic descending sort of 3 eigenpairs.
    let order_pairs = [(0, 1), (1, 2), (0, 1)];
    for &(i, j) in &order_pairs {
        if evals[i] < evals[j] {
            evals.swap(i, j);
            vecs.swap(i, j);
        }
    }
    // Enforce right-handed Q (det(Q) = +1) via orthogonal column normalization.
    if det3(vecs) < 0.0 {
        vecs[2] = scale3(vecs[2], -1.0);
    }
    (evals, vecs)
}

/// Deterministic unit vector perpendicular to unit vector `u`.
fn perp_unit_3(u: [f64; 3]) -> [f64; 3] {
    let ref_v = if u[0].abs() <= u[1].abs() && u[0].abs() <= u[2].abs() {
        [1.0, 0.0, 0.0]
    } else if u[1].abs() <= u[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let c = cross3(u, ref_v);
    let l = len3(c);
    if l > 1.0e-15 {
        scale3(c, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Computes a deterministic 3×3 signed Singular Value Decomposition
/// `F = U * diag(s0, s1, s2) * V^T` in pure `f64`.
///
/// Guarantees:
/// - `U` and `V` are proper rotations (`det(U) = +1`, `det(V) = +1`).
/// - Singular values satisfy `s0 >= s1 >= |s2|` with the sign of `det(F)`
///   carried strictly on `s2` (`s0 * s1 * s2 == det(F)`), handling rank-deficient,
///   repeated, and inverted (`det(F) <= 0`) matrices cleanly without trig calls.
pub fn signed_svd_3x3(f: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3]) {
    // Form symmetric Gram matrix C = F^T F.
    let c00 = dot3(f[0], f[0]);
    let c01 = dot3(f[0], f[1]);
    let c02 = dot3(f[0], f[2]);
    let c11 = dot3(f[1], f[1]);
    let c12 = dot3(f[1], f[2]);
    let c22 = dot3(f[2], f[2]);
    let gram = [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]];

    let (_, v) = jacobi_sym_3x3(gram);
    let b = mat3_mul(f, v);

    let f_scale = max_f64((c00 + c11 + c22).sqrt(), 1.0);
    let tol = 1.0e-14 * f_scale;

    let n0 = len3(b[0]);
    let u0 = if n0 > tol {
        scale3(b[0], 1.0 / n0)
    } else {
        [1.0, 0.0, 0.0]
    };

    // Re-orthogonalize b1 against u0 for rank-deficient / near-degenerate stability.
    let proj10 = dot3(b[1], u0);
    let r1 = sub3(b[1], scale3(u0, proj10));
    let n1 = len3(r1);
    let u1 = if n1 > tol {
        scale3(r1, 1.0 / n1)
    } else {
        perp_unit_3(u0)
    };

    // Complete proper right-handed basis det(U) = +1.
    let u2 = cross3(u0, u1);
    let u = [u0, u1, u2];

    let s0 = dot3(u0, b[0]);
    let s1 = dot3(u1, b[1]);
    let s2 = dot3(u2, b[2]);
    (u, [s0, s1, s2], v)
}

// ---------------------------------------------------------------------------
// Stable Neo-Hookean (Smith, De Goes & Kim 2018/2019; Chen et al. 2024)
// ---------------------------------------------------------------------------

/// Evaluates the zero-rest-offset Stable Neo-Hookean strain energy density `Ψ(F)`,
/// First Piola–Kirchhoff stress `P(F) = ∂Ψ/∂F`, and `J = det(F)` in pure `f64`.
///
/// Uses Smith, De Goes & Kim (*SIGGRAPH* 2018):
/// `Ψ(F) = 0.5 μ (I_C - 3) + 0.5 λ (J - α)^2 - 0.5 μ^2 / λ`, `α = 1 + μ/λ`,
/// `P(F) = μ F + λ (J - α) cof(F)`, so `Ψ(I) = 0`, `Ψ(F) >= 0`, and `P(I) = 0`.
pub fn snh_energy_and_pk1(f: [[f64; 3]; 3], mu: f64, lambda: f64) -> (f64, [[f64; 3]; 3], f64) {
    let i_c = (dot3(f[0], f[0]) + dot3(f[1], f[1])) + dot3(f[2], f[2]);
    let cof = cofactor3(f);
    let j = dot3(f[0], cof[0]);
    let alpha = 1.0 + mu / lambda;
    let jm = j - alpha;
    let psi = 0.5 * mu * (i_c - 3.0) + 0.5 * lambda * jm * jm - (0.5 * mu * mu) / lambda;
    let scale_cof = lambda * jm;
    let pk1 = [
        add3(scale3(f[0], mu), scale3(cof[0], scale_cof)),
        add3(scale3(f[1], mu), scale3(cof[1], scale_cof)),
        add3(scale3(f[2], mu), scale3(cof[2], scale_cof)),
    ];
    (psi, pk1, j)
}

/// Complete analytic 9×9 Stable Neo-Hookean Hessian eigensystem `∂²Ψ / ∂F²`
/// (Smith, De Goes & Kim 2019), expressed in column-major 3×3 eigenmatrices.
#[derive(Clone, Copy, Debug)]
pub struct SnhEigensystem {
    /// Unfiltered analytic eigenvalues:
    /// - indices `0..3`: scaling modes (eigenvalues of the 3×3 block `A`)
    /// - indices `3..6`: twist (skew) modes `μ + σ_k (λ (J - 1) - μ)`
    /// - indices `6..9`: flip (shear) modes `μ - σ_k (λ (J - 1) - μ)`
    pub eigenvalues: [f64; 9],
    /// Orthonormal 3×3 Frobenius eigenmatrices (`<E_i, E_j>_F = δ_ij`).
    pub eigenmatrices: [[[f64; 3]; 3]; 9],
    /// Signed singular values `[σ_0, σ_1, σ_2]` (`σ_0 σ_1 σ_2 = det(F)`).
    pub singular_values: [f64; 3],
    /// Left rotation factor `U` (`det(U) = +1`).
    pub u: [[f64; 3]; 3],
    /// Right rotation factor `V` (`det(V) = +1`).
    pub v: [[f64; 3]; 3],
}

impl SnhEigensystem {
    /// Applies the exact (unfiltered) 9×9 Hessian `∂²Ψ / ∂F²` to perturbation `dF`.
    #[inline]
    pub fn apply_exact(&self, df: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        self.apply_with_weights(self.eigenvalues, df)
    }

    /// Applies the Chen et al. (2024) absolute-eigenvalue-filtered SPD Hessian
    /// `Λ_m^+ = max(|Λ_m|, 1e-8 μ)` to perturbation `dF`.
    #[inline]
    pub fn apply_abs_filtered(&self, mu: f64, df: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let floor = 1.0e-8 * mu;
        let mut w = [0.0; 9];
        for i in 0..9 {
            w[i] = max_f64(self.eigenvalues[i].abs(), floor);
        }
        self.apply_with_weights(w, df)
    }

    #[inline]
    fn apply_with_weights(&self, weights: [f64; 9], df: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for m in 0..9 {
            let coeff = weights[m] * frob_dot(self.eigenmatrices[m], df);
            let em = self.eigenmatrices[m];
            for c in 0..3 {
                out[c][0] += coeff * em[c][0];
                out[c][1] += coeff * em[c][1];
                out[c][2] += coeff * em[c][2];
            }
        }
        out
    }
}

/// Computes the exact analytic 9×9 eigensystem of `∂²Ψ_SNH / ∂F²` (Smith et al. 2019).
pub fn snh_hessian_eigensystem(f: [[f64; 3]; 3], mu: f64, lambda: f64) -> SnhEigensystem {
    let (u, s, v) = signed_svd_3x3(f);
    let j = (s[0] * s[1]) * s[2];
    let alpha = 1.0 + mu / lambda;

    // 3×3 scaling Hessian block A (zero division by singular values).
    let s12 = s[1] * s[2];
    let s20 = s[2] * s[0];
    let s01 = s[0] * s[1];
    let a00 = mu + lambda * s12 * s12;
    let a11 = mu + lambda * s20 * s20;
    let a22 = mu + lambda * s01 * s01;
    let off_k = lambda * (2.0 * j - alpha);
    let a01 = off_k * s[2];
    let a02 = off_k * s[1];
    let a12 = off_k * s[0];
    let a_mat = [[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]];
    let (scale_evals, q_scale) = jacobi_sym_3x3(a_mat);

    let mut eigenvalues = [0.0; 9];
    let mut eigenmatrices = [[[0.0; 3]; 3]; 9];

    // Modes 0..3: scaling eigenmatrices U * diag(q_m) * V^T.
    let uv0 = outer3(u[0], v[0]);
    let uv1 = outer3(u[1], v[1]);
    let uv2 = outer3(u[2], v[2]);
    for m in 0..3 {
        eigenvalues[m] = scale_evals[m];
        let qm = q_scale[m];
        let mut em = [[0.0; 3]; 3];
        for c in 0..3 {
            for r in 0..3 {
                em[c][r] = (qm[0] * uv0[c][r] + qm[1] * uv1[c][r]) + qm[2] * uv2[c][r];
            }
        }
        eigenmatrices[m] = em;
    }

    // Modes 3..6 (twist) & 6..9 (flip): complementary pair (i, j) to axis k.
    let ljm = lambda * (j - alpha); // == lambda * (j - 1) - mu
    const COMP_PAIRS: [(usize, usize, usize); 3] = [(0, 1, 2), (1, 2, 0), (2, 0, 1)];
    for &(k, i, p) in &COMP_PAIRS {
        let ck = s[k] * ljm;
        eigenvalues[3 + k] = mu + ck;
        eigenvalues[6 + k] = mu - ck;

        let uivp = outer3(u[i], v[p]);
        let upvi = outer3(u[p], v[i]);
        let mut e_twist = [[0.0; 3]; 3];
        let mut e_flip = [[0.0; 3]; 3];
        for c in 0..3 {
            for r in 0..3 {
                e_twist[c][r] = FRAC_1_SQRT_2 * (uivp[c][r] - upvi[c][r]);
                e_flip[c][r] = FRAC_1_SQRT_2 * (uivp[c][r] + upvi[c][r]);
            }
        }
        eigenmatrices[3 + k] = e_twist;
        eigenmatrices[6 + k] = e_flip;
    }

    SnhEigensystem {
        eigenvalues,
        eigenmatrices,
        singular_values: s,
        u,
        v,
    }
}

// ---------------------------------------------------------------------------
// Public material, mesh, constraint, config & report types
// ---------------------------------------------------------------------------

/// Isotropic Stable Neo-Hookean soft-tissue material & contact parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftTissueMaterial {
    /// Young's modulus `E` in Pascals (`> 0.0`, `<= 1.0e9`; e.g., `60_000.0` for finger pad flesh).
    pub youngs_modulus_pa: f32,
    /// Poisson's ratio `ν` in `[0.0, MAX_POISSON_RATIO]` (`0.45` default; `0.48` for near-incompressible flesh).
    pub poisson_ratio: f32,
    /// Unilateral `C^2` SDF contact penalty stiffness (`N/m` per boundary vertex, `>= 0.0`, `<= 1.0e9`).
    pub contact_stiffness: f32,
    /// Stateless regularized Coulomb friction coefficient `μ_f` in `[0.0, 2.0]` (`0.0` disables friction pass).
    pub contact_friction: f32,
    /// `C^2` cubic-to-quadratic contact barrier transition depth in meters (`[1.0e-5, 0.1]`).
    pub contact_smooth_eps: f32,
    /// Tangential slip regularization radius for smooth Coulomb friction in meters (`[1.0e-6, 0.1]`).
    pub friction_smooth_eps: f32,
}

impl Default for SoftTissueMaterial {
    fn default() -> Self {
        Self {
            youngs_modulus_pa: 60_000.0,
            poisson_ratio: 0.45,
            contact_stiffness: 200_000.0,
            contact_friction: 0.0,
            contact_smooth_eps: 1.0e-3,
            friction_smooth_eps: 5.0e-4,
        }
    }
}

impl SoftTissueMaterial {
    /// Validates all material parameters and returns `(μ, λ, α)` matched to
    /// linear Hooke's law at `F = I` (`μ = μ_0`, `λ = λ_0 + μ_0`, `α = 1 + μ/λ`).
    pub fn lame_parameters(&self) -> Result<(f64, f64, f64), Error> {
        if !self.youngs_modulus_pa.is_finite()
            || self.youngs_modulus_pa <= 0.0
            || self.youngs_modulus_pa > 1.0e9
        {
            return Err(physics_err(format!(
                "SoftTissueMaterial::youngs_modulus_pa = {} must be finite in (0, 1e9]",
                self.youngs_modulus_pa
            )));
        }
        if !self.poisson_ratio.is_finite()
            || self.poisson_ratio < 0.0
            || self.poisson_ratio > MAX_POISSON_RATIO
        {
            return Err(physics_err(format!(
                "SoftTissueMaterial::poisson_ratio = {} must be finite in [0.0, {MAX_POISSON_RATIO}]",
                self.poisson_ratio
            )));
        }
        if !self.contact_stiffness.is_finite()
            || self.contact_stiffness < 0.0
            || self.contact_stiffness > 1.0e9
        {
            return Err(physics_err(format!(
                "SoftTissueMaterial::contact_stiffness = {} must be finite in [0, 1e9]",
                self.contact_stiffness
            )));
        }
        if !self.contact_friction.is_finite()
            || self.contact_friction < 0.0
            || self.contact_friction > 2.0
        {
            return Err(physics_err(format!(
                "SoftTissueMaterial::contact_friction = {} must be finite in [0.0, 2.0]",
                self.contact_friction
            )));
        }
        if !self.contact_smooth_eps.is_finite()
            || self.contact_smooth_eps < 1.0e-5
            || self.contact_smooth_eps > 0.1
        {
            return Err(physics_err(format!(
                "SoftTissueMaterial::contact_smooth_eps = {} must be finite in [1e-5, 0.1]",
                self.contact_smooth_eps
            )));
        }
        if !self.friction_smooth_eps.is_finite()
            || self.friction_smooth_eps < 1.0e-6
            || self.friction_smooth_eps > 0.1
        {
            return Err(physics_err(format!(
                "SoftTissueMaterial::friction_smooth_eps = {} must be finite in [1e-6, 0.1]",
                self.friction_smooth_eps
            )));
        }

        let e = self.youngs_modulus_pa as f64;
        let nu = self.poisson_ratio as f64;
        let mu0 = e / (2.0 * (1.0 + nu));
        let lambda0 = (e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = mu0;
        let lambda = lambda0 + mu0;
        let alpha = 1.0 + mu / lambda;
        Ok((mu, lambda, alpha))
    }
}

#[derive(Clone, Copy, Debug)]
struct BoundaryFaceMeta {
    tet_index: u32,
    local_slots: [u8; 3],
}

/// Validated, immutable rest-pose tetrahedral soft-tissue cage.
#[derive(Clone, Debug)]
pub struct TetMesh {
    rest_positions: Vec<Vec3>,
    tets: Vec<[u32; 4]>,
    inv_rest_dm: Vec<[[f64; 3]; 3]>,
    /// Precomputed shape-function gradient vectors `[g0, g1, g2, g3]` per tet
    /// (`g_1..=g_3` are rows `0..3` of `D_m^{-1}`, `g_0 = -(g_1 + g_2 + g_3)`).
    grad_weights: Vec<[[f64; 3]; 4]>,
    rest_volumes: Vec<f64>,
    total_rest_volume: f64,
    lumped_node_volumes: Vec<f64>,
    boundary_faces: Vec<[u32; 3]>,
    boundary_face_meta: Vec<BoundaryFaceMeta>,
    boundary_vertices: Vec<u32>,
    bbox_diag: f64,
}

impl TetMesh {
    /// Builds and strictly validates a right-handed tetrahedral mesh.
    ///
    /// Rejects empty/oversized inputs, out-of-bounds or duplicate vertex indices,
    /// duplicate tetrahedra, non-manifold faces (`> 2` incident tets), degenerate
    /// meshes with no exterior boundary, and any tetrahedron with rest determinant
    /// `det(D_m) <= 1e-18` (absolute floor `MIN_REST_DET = 1e-18` m³; keep mesh
    /// coordinates near meter-to-millimeter physical scales).
    pub fn new(rest_positions: Vec<Vec3>, tets: Vec<[u32; 4]>) -> Result<Self, Error> {
        if rest_positions.is_empty() || rest_positions.len() > MAX_TET_VERTS {
            return Err(physics_err(format!(
                "TetMesh vertex count {} must be in 1..={MAX_TET_VERTS}",
                rest_positions.len()
            )));
        }
        if tets.is_empty() || tets.len() > MAX_TETS {
            return Err(physics_err(format!(
                "TetMesh tetrahedron count {} must be in 1..={MAX_TETS}",
                tets.len()
            )));
        }

        let mut canonical_rest = Vec::with_capacity(rest_positions.len());
        let mut bb_min = [f64::INFINITY; 3];
        let mut bb_max = [f64::NEG_INFINITY; 3];
        for (vi, &p) in rest_positions.iter().enumerate() {
            let pf = vec3_to_f64(p);
            if !is_valid_coord3(pf) {
                return Err(physics_err(format!(
                    "TetMesh rest_positions[{vi}] = {p:?} must be finite and within +/-{MAX_COORD_MAG}"
                )));
            }
            for k in 0..3 {
                bb_min[k] = min_f64(bb_min[k], pf[k]);
                bb_max[k] = max_f64(bb_max[k], pf[k]);
            }
            canonical_rest.push(f64_to_vec3(pf));
        }
        let bbox_diag = len3(sub3(bb_max, bb_min));

        let n_verts = canonical_rest.len();
        let mut inv_rest_dm = Vec::with_capacity(tets.len());
        let mut grad_weights = Vec::with_capacity(tets.len());
        let mut rest_volumes = Vec::with_capacity(tets.len());
        let mut lumped_node_volumes = vec![0.0_f64; n_verts];
        let mut total_rest_volume = 0.0_f64;

        // Track canonical sorted vertex 4-tuples to reject duplicate/overlapping tetrahedra.
        let mut seen_tets: BTreeSet<[u32; 4]> = BTreeSet::new();
        // Deterministic face incidence map for outward boundary extraction.
        // Key: sorted vertex triple; value: (count, outward face verts, meta).
        let mut face_map: BTreeMap<[u32; 3], (u32, [u32; 3], BoundaryFaceMeta)> = BTreeMap::new();

        for (ti, &tet) in tets.iter().enumerate() {
            for &idx in &tet {
                if (idx as usize) >= n_verts {
                    return Err(physics_err(format!(
                        "TetMesh tet[{ti}] index {idx} out of bounds for {n_verts} vertices"
                    )));
                }
            }
            if tet[0] == tet[1]
                || tet[0] == tet[2]
                || tet[0] == tet[3]
                || tet[1] == tet[2]
                || tet[1] == tet[3]
                || tet[2] == tet[3]
            {
                return Err(physics_err(format!(
                    "TetMesh tet[{ti}] = {tet:?} contains duplicate vertex indices"
                )));
            }
            let mut tet_key = tet;
            tet_key.sort_unstable();
            if !seen_tets.insert(tet_key) {
                return Err(physics_err(format!(
                    "TetMesh tet[{ti}] = {tet:?} duplicates an existing tetrahedron"
                )));
            }

            let p0 = vec3_to_f64(canonical_rest[tet[0] as usize]);
            let p1 = vec3_to_f64(canonical_rest[tet[1] as usize]);
            let p2 = vec3_to_f64(canonical_rest[tet[2] as usize]);
            let p3 = vec3_to_f64(canonical_rest[tet[3] as usize]);
            let dm = [sub3(p1, p0), sub3(p2, p0), sub3(p3, p0)];
            let det_dm = det3(dm);
            if !det_dm.is_finite() || det_dm <= MIN_REST_DET {
                return Err(physics_err(format!(
                    "TetMesh tet[{ti}] has non-positive or degenerate rest determinant det(D_m) = {det_dm} (must be right-handed with det > {MIN_REST_DET})"
                )));
            }
            let Some(inv_dm) = invert3(dm) else {
                return Err(physics_err(format!(
                    "TetMesh tet[{ti}] rest matrix D_m is singular/ill-conditioned"
                )));
            };

            let vol = det_dm / 6.0;
            total_rest_volume += vol;
            for &idx in &tet {
                lumped_node_volumes[idx as usize] += 0.25 * vol;
            }

            // Rows 0, 1, 2 of D_m^{-1} correspond to nodal gradients for local vertices 1, 2, 3.
            let g1 = [inv_dm[0][0], inv_dm[1][0], inv_dm[2][0]];
            let g2 = [inv_dm[0][1], inv_dm[1][1], inv_dm[2][1]];
            let g3 = [inv_dm[0][2], inv_dm[1][2], inv_dm[2][2]];
            let g0 = [
                -(g1[0] + g2[0] + g3[0]),
                -(g1[1] + g2[1] + g3[1]),
                -(g1[2] + g2[2] + g3[2]),
            ];

            inv_rest_dm.push(inv_dm);
            grad_weights.push([g0, g1, g2, g3]);
            rest_volumes.push(vol);

            // 4 outward-oriented faces for right-handed tet (v0, v1, v2, v3):
            let faces: [([u8; 3], [u32; 3]); 4] = [
                ([0, 2, 1], [tet[0], tet[2], tet[1]]),
                ([0, 1, 3], [tet[0], tet[1], tet[3]]),
                ([0, 3, 2], [tet[0], tet[3], tet[2]]),
                ([1, 2, 3], [tet[1], tet[2], tet[3]]),
            ];
            for (local_slots, verts) in faces {
                let mut key = verts;
                key.sort_unstable();
                let entry = face_map.entry(key).or_insert((
                    0,
                    verts,
                    BoundaryFaceMeta {
                        tet_index: ti as u32,
                        local_slots,
                    },
                ));
                entry.0 += 1;
                if entry.0 > 2 {
                    return Err(physics_err(format!(
                        "TetMesh has non-manifold face {key:?} shared by more than 2 tetrahedra"
                    )));
                }
            }
        }

        let mut boundary_faces = Vec::new();
        let mut boundary_face_meta = Vec::new();
        let mut boundary_vert_set = BTreeSet::new();
        for (_, (count, verts, meta)) in face_map {
            if count == 1 {
                boundary_faces.push(verts);
                boundary_face_meta.push(meta);
                for v in verts {
                    boundary_vert_set.insert(v);
                }
            }
        }
        if boundary_faces.is_empty() {
            return Err(physics_err(
                "TetMesh has no exterior boundary faces (all faces are shared by 2 tetrahedra)",
            ));
        }
        let boundary_vertices: Vec<u32> = boundary_vert_set.into_iter().collect();

        Ok(Self {
            rest_positions: canonical_rest,
            tets,
            inv_rest_dm,
            grad_weights,
            rest_volumes,
            total_rest_volume: c0_f64(total_rest_volume),
            lumped_node_volumes,
            boundary_faces,
            boundary_face_meta,
            boundary_vertices,
            bbox_diag,
        })
    }

    /// Generates a watertight, T-junction-free, right-handed hexahedral grid
    /// decomposed into 6 Kuhn/Freudenthal tetrahedra per cell (`6 * nx * ny * nz` tets).
    pub fn box_grid(min: Vec3, max: Vec3, nx: u32, ny: u32, nz: u32) -> Result<Self, Error> {
        let min_f = vec3_to_f64(min);
        let max_f = vec3_to_f64(max);
        if !is_valid_coord3(min_f) || !is_valid_coord3(max_f) {
            return Err(physics_err(
                "TetMesh::box_grid min/max corners must be finite and within coordinate bounds",
            ));
        }
        if max_f[0] - min_f[0] <= 1.0e-6
            || max_f[1] - min_f[1] <= 1.0e-6
            || max_f[2] - min_f[2] <= 1.0e-6
        {
            return Err(physics_err(format!(
                "TetMesh::box_grid requires max > min + 1e-6 on every axis (min={min:?}, max={max:?})"
            )));
        }
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(physics_err(
                "TetMesh::box_grid requires nx >= 1, ny >= 1, nz >= 1",
            ));
        }
        let vx = (nx as usize)
            .checked_add(1)
            .ok_or_else(|| physics_err("grid overflow"))?;
        let vy = (ny as usize)
            .checked_add(1)
            .ok_or_else(|| physics_err("grid overflow"))?;
        let vz = (nz as usize)
            .checked_add(1)
            .ok_or_else(|| physics_err("grid overflow"))?;
        let n_verts = vx
            .checked_mul(vy)
            .and_then(|v| v.checked_mul(vz))
            .ok_or_else(|| physics_err("TetMesh::box_grid vertex count overflow"))?;
        if n_verts > MAX_TET_VERTS {
            return Err(physics_err(format!(
                "TetMesh::box_grid vertex count {n_verts} exceeds MAX_TET_VERTS={MAX_TET_VERTS}"
            )));
        }
        let n_tets = (nx as usize)
            .checked_mul(ny as usize)
            .and_then(|v| v.checked_mul(nz as usize))
            .and_then(|v| v.checked_mul(6))
            .ok_or_else(|| physics_err("TetMesh::box_grid tet count overflow"))?;
        if n_tets > MAX_TETS {
            return Err(physics_err(format!(
                "TetMesh::box_grid tet count {n_tets} exceeds MAX_TETS={MAX_TETS}"
            )));
        }

        let mut rest_positions = Vec::with_capacity(n_verts);
        for iz in 0..vz {
            let tz = (iz as f64) / (nz as f64);
            let z = min_f[2] + (max_f[2] - min_f[2]) * tz;
            for iy in 0..vy {
                let ty = (iy as f64) / (ny as f64);
                let y = min_f[1] + (max_f[1] - min_f[1]) * ty;
                for ix in 0..vx {
                    let tx = (ix as f64) / (nx as f64);
                    let x = min_f[0] + (max_f[0] - min_f[0]) * tx;
                    rest_positions.push(f64_to_vec3([x, y, z]));
                }
            }
        }

        let idx = |ix: usize, iy: usize, iz: usize| -> u32 { ((iz * vy + iy) * vx + ix) as u32 };
        let mut tets = Vec::with_capacity(n_tets);
        for iz in 0..(nz as usize) {
            for iy in 0..(ny as usize) {
                for ix in 0..(nx as usize) {
                    let p000 = idx(ix, iy, iz);
                    let p100 = idx(ix + 1, iy, iz);
                    let p010 = idx(ix, iy + 1, iz);
                    let p110 = idx(ix + 1, iy + 1, iz);
                    let p001 = idx(ix, iy, iz + 1);
                    let p101 = idx(ix + 1, iy, iz + 1);
                    let p011 = idx(ix, iy + 1, iz + 1);
                    let p111 = idx(ix + 1, iy + 1, iz + 1);

                    // Kuhn 6-tet decomposition around main diagonal p000 -> p111,
                    // oriented right-handed (det(D_m) > 0) with matching face diagonals.
                    tets.push([p000, p100, p110, p111]);
                    tets.push([p000, p101, p100, p111]);
                    tets.push([p000, p110, p010, p111]);
                    tets.push([p000, p010, p011, p111]);
                    tets.push([p000, p001, p101, p111]);
                    tets.push([p000, p011, p001, p111]);
                }
            }
        }

        Self::new(rest_positions, tets)
    }

    #[inline]
    pub fn rest_positions(&self) -> &[Vec3] {
        &self.rest_positions
    }

    #[inline]
    pub fn tets(&self) -> &[[u32; 4]] {
        &self.tets
    }

    #[inline]
    pub fn rest_volumes(&self) -> &[f64] {
        &self.rest_volumes
    }

    #[inline]
    pub fn inv_rest_dm(&self) -> &[[[f64; 3]; 3]] {
        &self.inv_rest_dm
    }

    #[inline]
    pub fn boundary_vertices(&self) -> &[u32] {
        &self.boundary_vertices
    }

    #[inline]
    pub fn boundary_faces(&self) -> &[[u32; 3]] {
        &self.boundary_faces
    }

    #[inline]
    pub fn total_rest_volume(&self) -> f64 {
        self.total_rest_volume
    }
}

/// Bone-attachment constraint mode for a tetrahedral vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TetPinKind {
    /// Exact Dirichlet boundary condition (`x_v == target`, removed from free DOFs).
    Hard,
    /// Soft quadratic attachment spring `0.5 * stiffness * ||x_v - target||^2` (`stiffness > 0`).
    Tether { stiffness: f32 },
}

/// Vertex pin constraint anchoring a soft-tissue node to a target world position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetPinConstraint {
    pub vertex: u32,
    pub target: Vec3,
    pub kind: TetPinKind,
}

/// Quasi-static nonlinear optimization backend for [`solve_soft_tissue_quasistatic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftTissueSolverKind {
    /// Fixed-window L-BFGS (Nocedal 1980) with lumped-stiffness diagonal scaling and
    /// deterministic Armijo line search (default for `ν <= 0.46`).
    LbfgsArmijo {
        memory: u8,
        max_iters: u16,
        max_backtrack: u8,
    },
    /// Projected Newton with Smith et al. (2019) analytic 9×9 SNH eigensystem,
    /// Chen et al. (2024) absolute-eigenvalue filtering, and matrix-free 3×3
    /// block-Jacobi PCG (recommended for near-incompressible `ν ∈ [0.47, 0.495]`).
    ProjectedNewtonPcg {
        max_newton: u16,
        pcg_iters: u16,
        max_backtrack: u8,
    },
}

impl Default for SoftTissueSolverKind {
    fn default() -> Self {
        Self::LbfgsArmijo {
            memory: 6,
            max_iters: 40,
            max_backtrack: 8,
        }
    }
}

/// Configuration for [`solve_soft_tissue_quasistatic`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftTissueSolveConfig {
    pub solver: SoftTissueSolverKind,
    /// Convergence tolerance on the free-DOF infinity norm `||∇E||_∞` (Newtons, `>= 0.0`).
    pub grad_tol: f32,
    /// Extra SDF contact clearance offset in meters (`[0.0, 0.25]`).
    pub contact_margin: f32,
    /// Optional uniform gravitational acceleration (`m/s^2`, `Vec3::ZERO` disables gravity).
    pub gravity: Vec3,
    /// Tissue mass density in `kg/m^3` used when `gravity != Vec3::ZERO` (default `1050.0`).
    pub density_kg_m3: f32,
}

impl Default for SoftTissueSolveConfig {
    fn default() -> Self {
        Self {
            solver: SoftTissueSolverKind::default(),
            grad_tol: 1.0e-5,
            contact_margin: 0.0,
            gravity: Vec3::ZERO,
            density_kg_m3: 1_050.0,
        }
    }
}

impl SoftTissueSolveConfig {
    fn validate(&self) -> Result<(), Error> {
        match self.solver {
            SoftTissueSolverKind::LbfgsArmijo {
                memory,
                max_iters,
                max_backtrack,
            } => {
                if memory == 0 || memory > MAX_LBFGS_MEMORY {
                    return Err(physics_err(format!(
                        "LbfgsArmijo::memory = {memory} must be in 1..={MAX_LBFGS_MEMORY}"
                    )));
                }
                if max_iters > MAX_SOLVE_ITERS {
                    return Err(physics_err(format!(
                        "LbfgsArmijo::max_iters = {max_iters} exceeds MAX_SOLVE_ITERS={MAX_SOLVE_ITERS}"
                    )));
                }
                if max_backtrack == 0 || max_backtrack > MAX_LINE_SEARCH_STEPS {
                    return Err(physics_err(format!(
                        "LbfgsArmijo::max_backtrack = {max_backtrack} must be in 1..={MAX_LINE_SEARCH_STEPS}"
                    )));
                }
            }
            SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton,
                pcg_iters,
                max_backtrack,
            } => {
                if max_newton > MAX_SOLVE_ITERS {
                    return Err(physics_err(format!(
                        "ProjectedNewtonPcg::max_newton = {max_newton} exceeds MAX_SOLVE_ITERS={MAX_SOLVE_ITERS}"
                    )));
                }
                if pcg_iters == 0 || pcg_iters > MAX_PCG_ITERS {
                    return Err(physics_err(format!(
                        "ProjectedNewtonPcg::pcg_iters = {pcg_iters} must be in 1..={MAX_PCG_ITERS}"
                    )));
                }
                if max_backtrack == 0 || max_backtrack > MAX_LINE_SEARCH_STEPS {
                    return Err(physics_err(format!(
                        "ProjectedNewtonPcg::max_backtrack = {max_backtrack} must be in 1..={MAX_LINE_SEARCH_STEPS}"
                    )));
                }
            }
        }
        if !self.grad_tol.is_finite() || self.grad_tol < 0.0 {
            return Err(physics_err(format!(
                "SoftTissueSolveConfig::grad_tol = {} must be finite and >= 0.0",
                self.grad_tol
            )));
        }
        if !self.contact_margin.is_finite()
            || self.contact_margin < 0.0
            || self.contact_margin > 0.25
        {
            return Err(physics_err(format!(
                "SoftTissueSolveConfig::contact_margin = {} must be finite in [0.0, 0.25]",
                self.contact_margin
            )));
        }
        let g = vec3_to_f64(self.gravity);
        if !g[0].is_finite()
            || !g[1].is_finite()
            || !g[2].is_finite()
            || g[0].abs() > 100.0
            || g[1].abs() > 100.0
            || g[2].abs() > 100.0
        {
            return Err(physics_err(format!(
                "SoftTissueSolveConfig::gravity = {:?} must be finite with |component| <= 100.0",
                self.gravity
            )));
        }
        if !self.density_kg_m3.is_finite()
            || self.density_kg_m3 <= 0.0
            || self.density_kg_m3 > 1.0e5
        {
            return Err(physics_err(format!(
                "SoftTissueSolveConfig::density_kg_m3 = {} must be finite in (0, 1e5]",
                self.density_kg_m3
            )));
        }
        Ok(())
    }
}

/// Deterministic diagnostics and equilibrium positions produced by [`solve_soft_tissue_quasistatic`].
#[derive(Clone, Debug, PartialEq)]
pub struct SoftTissueSolveReport {
    pub positions: Vec<Vec3>,
    pub iterations: u16,
    pub converged: bool,
    pub initial_energy: f64,
    pub final_energy: f64,
    pub elastic_energy: f64,
    pub pin_energy: f64,
    pub contact_energy: f64,
    pub grad_norm_inf: f64,
    pub min_det_f: f64,
    pub max_det_f: f64,
    pub inverted_tets: u32,
    pub total_rest_volume: f64,
    pub total_deformed_volume: f64,
    pub active_contact_verts: u32,
    pub max_penetration: f64,
    pub line_search_backtracks: u32,
    pub pcg_total_iters: u32,
}

// ---------------------------------------------------------------------------
// Internal objective evaluation (energy, exact gradient, contact & friction)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TetherPin {
    vertex: usize,
    target: [f64; 3],
    stiffness: f64,
}

#[derive(Clone, Copy)]
struct LaggedFrictionSite {
    vertex: usize,
    normal: [f64; 3],
    mu_fn: f64,
}

#[derive(Clone, Copy)]
struct ActiveContactSite {
    vertex: usize,
    normal: [f64; 3],
    stiffness_d2: f64,
}

#[derive(Clone, Copy)]
struct EvalBreakdown {
    total: f64,
    elastic: f64,
    pin: f64,
    contact: f64,
    grad_inf: f64,
    min_det_f: f64,
    max_det_f: f64,
    inverted_tets: u32,
    total_deformed_volume: f64,
    active_contact_verts: u32,
    max_penetration: f64,
}

/// Smooth `C^2` unilateral contact barrier:
/// - `pen <= 0`: `(0, 0, 0)`
/// - `0 < pen < eps`: cubic `(k/(6 eps)) pen^3`, `E' = (k/(2 eps)) pen^2`, `E'' = (k/eps) pen`
/// - `pen >= eps`: shifted quadratic with continuous `E, E', E''` (`E'' = k`).
#[inline]
fn contact_barrier_c2(pen: f64, k_c: f64, eps: f64) -> (f64, f64, f64) {
    if pen <= 0.0 || k_c <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if pen < eps {
        let inv_eps = 1.0 / eps;
        let e = (k_c * inv_eps / 6.0) * (pen * pen * pen);
        let de = (k_c * inv_eps * 0.5) * (pen * pen);
        let d2e = k_c * inv_eps * pen;
        (e, de, d2e)
    } else {
        let d = pen - eps;
        let e = (k_c * eps * eps) / 6.0 + 0.5 * k_c * eps * d + 0.5 * k_c * d * d;
        let de = k_c * (pen - 0.5 * eps);
        let d2e = k_c;
        (e, de, d2e)
    }
}

struct SolveContext<'a> {
    mesh: &'a TetMesh,
    mu: f64,
    lambda: f64,
    k_contact: f64,
    contact_eps: f64,
    contact_margin: f64,
    friction_eps: f64,
    gravity: [f64; 3],
    has_gravity: bool,
    density: f64,
    hard_pinned: Vec<bool>,
    tethers: Vec<TetherPin>,
    sdf: Option<ValidatedSdf<'a>>,
    x_init_ref: Vec<[f64; 3]>,
    rest_f64: Vec<[f64; 3]>,
    lagged_friction: Vec<LaggedFrictionSite>,
}

impl<'a> SolveContext<'a> {
    fn eval_energy_and_grad(
        &self,
        x: &[[f64; 3]],
        grad: &mut [[f64; 3]],
        mut active_out: Option<&mut Vec<ActiveContactSite>>,
    ) -> Result<EvalBreakdown, Error> {
        for g in grad.iter_mut() {
            *g = [0.0, 0.0, 0.0];
        }
        if let Some(ref mut act) = active_out {
            act.clear();
        }

        let mut elastic = 0.0_f64;
        let mut min_det_f = f64::INFINITY;
        let mut max_det_f = f64::NEG_INFINITY;
        let mut inverted_tets = 0u32;
        let mut total_deformed_volume = 0.0_f64;

        for (ti, &tet) in self.mesh.tets.iter().enumerate() {
            let i0 = tet[0] as usize;
            let i1 = tet[1] as usize;
            let i2 = tet[2] as usize;
            let i3 = tet[3] as usize;
            let x0 = x[i0];
            let ds = [sub3(x[i1], x0), sub3(x[i2], x0), sub3(x[i3], x0)];
            let f = mat3_mul(ds, self.mesh.inv_rest_dm[ti]);
            let (psi, pk1, j) = snh_energy_and_pk1(f, self.mu, self.lambda);
            let vol = self.mesh.rest_volumes[ti];

            elastic += vol * psi;
            total_deformed_volume += vol * j;
            min_det_f = min_f64(min_det_f, j);
            max_det_f = max_f64(max_det_f, j);
            if j <= 0.0 {
                inverted_tets += 1;
            }

            let gw = self.mesh.grad_weights[ti];
            for a in 0..4 {
                let vi = tet[a] as usize;
                let gv = scale3(mat3_mul_vec(pk1, gw[a]), vol);
                grad[vi] = add3(grad[vi], gv);
            }
        }

        let mut pin = 0.0_f64;
        for t in &self.tethers {
            let diff = sub3(x[t.vertex], t.target);
            pin += 0.5 * t.stiffness * len3_sq(diff);
            grad[t.vertex] = add3(grad[t.vertex], scale3(diff, t.stiffness));
        }

        if self.has_gravity {
            for (vi, &xv) in x.iter().enumerate() {
                if self.hard_pinned[vi] {
                    continue;
                }
                let m = self.density * self.mesh.lumped_node_volumes[vi];
                let disp = sub3(xv, self.rest_f64[vi]);
                pin -= m * dot3(self.gravity, disp);
                grad[vi] = sub3(grad[vi], scale3(self.gravity, m));
            }
        }

        let mut contact = 0.0_f64;
        let mut active_contact_verts = 0u32;
        let mut max_penetration = 0.0_f64;
        if let Some(ref sdf) = self.sdf {
            for &v_u32 in &self.mesh.boundary_vertices {
                let vi = v_u32 as usize;
                let q = sdf
                    .query(x[vi])
                    .map_err(|e| physics_err(format!("SDF query failed at vertex {vi}: {e}")))?;
                let pen = self.contact_margin - q.signed_distance;
                if pen > 0.0 {
                    active_contact_verts += 1;
                    max_penetration = max_f64(max_penetration, pen);
                    if !self.hard_pinned[vi] && self.k_contact > 0.0 {
                        let (e_c, de_c, d2e_c) =
                            contact_barrier_c2(pen, self.k_contact, self.contact_eps);
                        contact += e_c;
                        grad[vi] = sub3(grad[vi], scale3(q.normal, de_c));
                        if let Some(ref mut act) = active_out {
                            act.push(ActiveContactSite {
                                vertex: vi,
                                normal: q.normal,
                                stiffness_d2: d2e_c,
                            });
                        }
                    }
                }
            }
        }

        // Stateless lagged regularized Coulomb tangential friction potential.
        if !self.lagged_friction.is_empty() {
            let eps_f = self.friction_eps;
            let eps_f_sq = eps_f * eps_f;
            for site in &self.lagged_friction {
                let vi = site.vertex;
                if self.hard_pinned[vi] {
                    continue;
                }
                let du = sub3(x[vi], self.x_init_ref[vi]);
                let un = dot3(du, site.normal);
                let ut = sub3(du, scale3(site.normal, un));
                let r = (len3_sq(ut) + eps_f_sq).sqrt();
                contact += site.mu_fn * (r - eps_f);
                let inv_r = 1.0 / r;
                grad[vi] = add3(grad[vi], scale3(ut, site.mu_fn * inv_r));
            }
        }

        let mut grad_inf = 0.0_f64;
        for (vi, g) in grad.iter_mut().enumerate() {
            if self.hard_pinned[vi] {
                *g = [0.0, 0.0, 0.0];
            } else {
                let peak = max_f64(g[0].abs(), max_f64(g[1].abs(), g[2].abs()));
                grad_inf = max_f64(grad_inf, peak);
            }
        }

        let total = (elastic + pin) + contact;
        if !total.is_finite() || !grad_inf.is_finite() {
            return Err(physics_err(
                "soft-tissue objective evaluated to non-finite energy or gradient",
            ));
        }

        Ok(EvalBreakdown {
            total,
            elastic,
            pin,
            contact,
            grad_inf,
            min_det_f,
            max_det_f,
            inverted_tets,
            total_deformed_volume,
            active_contact_verts,
            max_penetration,
        })
    }

    fn eval_energy_only(&self, x: &[[f64; 3]]) -> Result<f64, Error> {
        let mut elastic = 0.0_f64;
        for (ti, &tet) in self.mesh.tets.iter().enumerate() {
            let x0 = x[tet[0] as usize];
            let ds = [
                sub3(x[tet[1] as usize], x0),
                sub3(x[tet[2] as usize], x0),
                sub3(x[tet[3] as usize], x0),
            ];
            let f = mat3_mul(ds, self.mesh.inv_rest_dm[ti]);
            let (psi, _, _) = snh_energy_and_pk1(f, self.mu, self.lambda);
            elastic += self.mesh.rest_volumes[ti] * psi;
        }

        let mut pin = 0.0_f64;
        for t in &self.tethers {
            let diff = sub3(x[t.vertex], t.target);
            pin += 0.5 * t.stiffness * len3_sq(diff);
        }

        if self.has_gravity {
            for (vi, &xv) in x.iter().enumerate() {
                if self.hard_pinned[vi] {
                    continue;
                }
                let m = self.density * self.mesh.lumped_node_volumes[vi];
                pin -= m * dot3(self.gravity, sub3(xv, self.rest_f64[vi]));
            }
        }

        let mut contact = 0.0_f64;
        if let Some(ref sdf) = self.sdf
            && self.k_contact > 0.0
        {
            for &v_u32 in &self.mesh.boundary_vertices {
                let vi = v_u32 as usize;
                if self.hard_pinned[vi] {
                    continue;
                }
                let q = sdf
                    .query(x[vi])
                    .map_err(|e| physics_err(format!("SDF query failed at vertex {vi}: {e}")))?;
                let pen = self.contact_margin - q.signed_distance;
                if pen > 0.0 {
                    let (e_c, _, _) = contact_barrier_c2(pen, self.k_contact, self.contact_eps);
                    contact += e_c;
                }
            }
        }

        if !self.lagged_friction.is_empty() {
            let eps_f = self.friction_eps;
            let eps_f_sq = eps_f * eps_f;
            for site in &self.lagged_friction {
                let vi = site.vertex;
                if self.hard_pinned[vi] {
                    continue;
                }
                let du = sub3(x[vi], self.x_init_ref[vi]);
                let un = dot3(du, site.normal);
                let ut = sub3(du, scale3(site.normal, un));
                let r = (len3_sq(ut) + eps_f_sq).sqrt();
                contact += site.mu_fn * (r - eps_f);
            }
        }

        Ok((elastic + pin) + contact)
    }

    fn build_lumped_inv_diag(&self) -> Vec<f64> {
        let n = self.mesh.rest_positions.len();
        let mut diag = vec![0.0_f64; n];
        let bulk_eff = self.mu + self.lambda;
        for (ti, &tet) in self.mesh.tets.iter().enumerate() {
            let vol = self.mesh.rest_volumes[ti];
            let gw = self.mesh.grad_weights[ti];
            for a in 0..4 {
                diag[tet[a] as usize] += vol * bulk_eff * len3_sq(gw[a]);
            }
        }
        for t in &self.tethers {
            diag[t.vertex] += t.stiffness;
        }
        let min_d = max_f64(1.0e-6 * self.mu, 1.0e-6);
        let mut inv_diag = vec![0.0_f64; n];
        for i in 0..n {
            if !self.hard_pinned[i] {
                inv_diag[i] = 1.0 / max_f64(diag[i], min_d);
            }
        }
        inv_diag
    }
}

#[inline]
fn vec_dot(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let mut acc = 0.0_f64;
    for (u, v) in a.iter().zip(b.iter()) {
        acc += dot3(*u, *v);
    }
    acc
}

fn clamp_step_direction(p: &mut [[f64; 3]], max_disp: f64) {
    let mut peak = 0.0_f64;
    for v in p.iter() {
        peak = max_f64(peak, len3(*v));
    }
    if peak > max_disp && peak.is_finite() {
        let scale = max_disp / peak;
        for v in p.iter_mut() {
            *v = scale3(*v, scale);
        }
    }
}

/// Performs deterministic Armijo backtracking line search along descent direction `p`.
/// Returns `Some((accepted_step, backtracks))` or `None` if no decrease was found.
fn armijo_backtrack(
    ctx: &SolveContext<'_>,
    x: &[[f64; 3]],
    p: &[[f64; 3]],
    e_curr: f64,
    dg: f64,
    max_backtrack: u8,
    x_trial: &mut [[f64; 3]],
) -> Result<Option<(f64, u32)>, Error> {
    let mut step = 1.0_f64;
    for bt in 0..max_backtrack {
        let mut all_valid = true;
        for i in 0..x.len() {
            let cand = add3(x[i], scale3(p[i], step));
            if !is_valid_coord3(cand) {
                all_valid = false;
                break;
            }
            x_trial[i] = cand;
        }
        if all_valid {
            let e_trial = ctx.eval_energy_only(x_trial)?;
            if e_trial.is_finite() && e_trial <= e_curr + ARMIJO_C1 * step * dg {
                return Ok(Some((step, bt as u32)));
            }
        }
        step *= 0.5;
    }
    Ok(None)
}

fn run_lbfgs_solve(
    ctx: &SolveContext<'_>,
    x: &mut [[f64; 3]],
    memory: u8,
    max_iters: u16,
    max_backtrack: u8,
    grad_tol: f64,
) -> Result<(EvalBreakdown, u16, bool, u32), Error> {
    let n = x.len();
    let m_cap = memory as usize;
    let inv_d = ctx.build_lumped_inv_diag();
    let max_disp = max_f64(ctx.mesh.bbox_diag * 2.0, 1.0);

    let mut g = vec![[0.0; 3]; n];
    let mut g_next = vec![[0.0; 3]; n];
    let mut p = vec![[0.0; 3]; n];
    let mut q = vec![[0.0; 3]; n];
    let mut x_trial = vec![[0.0; 3]; n];

    let mut s_hist: Vec<Vec<[f64; 3]>> = (0..m_cap).map(|_| vec![[0.0; 3]; n]).collect();
    let mut y_hist: Vec<Vec<[f64; 3]>> = (0..m_cap).map(|_| vec![[0.0; 3]; n]).collect();
    let mut rho_hist = vec![0.0_f64; m_cap];
    let mut alpha_buf = vec![0.0_f64; m_cap];
    let mut hist_len = 0usize;
    let mut hist_head = 0usize; // next write slot

    let mut state = ctx.eval_energy_and_grad(x, &mut g, None)?;
    if state.grad_inf <= grad_tol {
        return Ok((state, 0, true, 0));
    }

    let mut iters = 0u16;
    let mut total_backtracks = 0u32;

    for iter in 0..max_iters {
        // Two-loop L-BFGS recursion (Nocedal 1980).
        if hist_len == 0 {
            for i in 0..n {
                p[i] = scale3(g[i], -inv_d[i]);
            }
        } else {
            q.copy_from_slice(&g);
            for (offset, alpha_slot) in alpha_buf.iter_mut().enumerate().take(hist_len) {
                let idx = (hist_head + m_cap - 1 - offset) % m_cap;
                let a = rho_hist[idx] * vec_dot(&s_hist[idx], &q);
                *alpha_slot = a;
                let yv = &y_hist[idx];
                for i in 0..n {
                    q[i] = sub3(q[i], scale3(yv[i], a));
                }
            }

            let last_idx = (hist_head + m_cap - 1) % m_cap;
            let sy = vec_dot(&s_hist[last_idx], &y_hist[last_idx]);
            let yy = vec_dot(&y_hist[last_idx], &y_hist[last_idx]);
            let gamma = if yy > 1.0e-30 && sy > 0.0 {
                clamp_f64(sy / yy, 1.0e-12, 1.0e12)
            } else {
                1.0
            };

            for i in 0..n {
                p[i] = scale3(q[i], gamma);
            }

            for offset in (0..hist_len).rev() {
                let idx = (hist_head + m_cap - 1 - offset) % m_cap;
                let beta = rho_hist[idx] * vec_dot(&y_hist[idx], &p);
                let diff = alpha_buf[offset] - beta;
                let sv = &s_hist[idx];
                for i in 0..n {
                    p[i] = add3(p[i], scale3(sv[i], diff));
                }
            }
            for i in 0..n {
                if ctx.hard_pinned[i] {
                    p[i] = [0.0, 0.0, 0.0];
                } else {
                    p[i] = scale3(p[i], -1.0);
                }
            }
        }

        let mut dg = vec_dot(&p, &g);
        if !dg.is_finite() || dg >= 0.0 {
            // Reset curvature history and take preconditioned steepest descent.
            hist_len = 0;
            for i in 0..n {
                p[i] = scale3(g[i], -inv_d[i]);
            }
            dg = vec_dot(&p, &g);
            if !dg.is_finite() || dg >= 0.0 {
                break;
            }
        }

        clamp_step_direction(&mut p, max_disp);
        dg = vec_dot(&p, &g);

        let mut accepted =
            armijo_backtrack(ctx, x, &p, state.total, dg, max_backtrack, &mut x_trial)?;
        if accepted.is_none() && hist_len > 0 {
            // Retry once with clean steepest-descent direction before giving up.
            hist_len = 0;
            for i in 0..n {
                p[i] = scale3(g[i], -inv_d[i]);
            }
            clamp_step_direction(&mut p, max_disp);
            dg = vec_dot(&p, &g);
            if dg.is_finite() && dg < 0.0 {
                accepted =
                    armijo_backtrack(ctx, x, &p, state.total, dg, max_backtrack, &mut x_trial)?;
            }
        }

        let Some((_, bt)) = accepted else {
            break;
        };
        total_backtracks += bt;
        iters = iter + 1;

        let next_state = ctx.eval_energy_and_grad(&x_trial, &mut g_next, None)?;

        // Record (s_k, y_k) if strict positive curvature holds.
        let slot = hist_head;
        let mut sy = 0.0_f64;
        let mut ss = 0.0_f64;
        let mut yy = 0.0_f64;
        for i in 0..n {
            let si = sub3(x_trial[i], x[i]);
            let yi = sub3(g_next[i], g[i]);
            s_hist[slot][i] = si;
            y_hist[slot][i] = yi;
            sy += dot3(si, yi);
            ss += len3_sq(si);
            yy += len3_sq(yi);
        }
        if sy.is_finite() && yy > 0.0 && sy > 1.0e-12 * (ss * yy).sqrt() {
            rho_hist[slot] = 1.0 / sy;
            hist_head = (hist_head + 1) % m_cap;
            if hist_len < m_cap {
                hist_len += 1;
            }
        }

        x.copy_from_slice(&x_trial);
        g.copy_from_slice(&g_next);
        state = next_state;

        if state.grad_inf <= grad_tol {
            return Ok((state, iters, true, total_backtracks));
        }
    }

    let converged = state.grad_inf <= grad_tol;
    Ok((state, iters, converged, total_backtracks))
}

#[derive(Clone, Copy)]
struct CachedTetSpdHessian {
    weights: [f64; 9],
    eigenmatrices: [[[f64; 3]; 3]; 9],
}

/// Factored rank-2 strictly PSD tangent Hessian of the regularized Coulomb friction
/// potential `mu_fn * (sqrt(||u_t||^2 + eps_f^2) - eps_f)`:
/// `H_f = w_perp * (v_hat v_hat^T) + w_par * (u_hat u_hat^T)`.
///
/// Keeping the orthonormal factors separate avoids mixing `w_perp` and `w_par` inside
/// a dense 3×3 matrix during PCG matrix-vector products, preserving full `f64` precision
/// even when `||u_t|| / eps_f >> 1e8`.
#[derive(Clone, Copy)]
struct CachedFrictionHessian {
    vertex: usize,
    u_hat: [f64; 3],
    v_hat: [f64; 3],
    w_par: f64,
    w_perp: f64,
}

impl CachedFrictionHessian {
    fn new(vertex: usize, normal: [f64; 3], ut: [f64; 3], mu_fn: f64, eps_f_sq: f64) -> Self {
        let ut_sq = len3_sq(ut);
        let r_sq = ut_sq + eps_f_sq;
        let r = r_sq.sqrt();
        let w_perp = mu_fn / r;
        if ut_sq > 0.0 {
            let u_raw = scale3(ut, 1.0 / ut_sq.sqrt());
            let v_raw = cross3(normal, u_raw);
            let v_len = len3(v_raw);
            let (u_hat, v_hat) = if v_len > 1.0e-12 {
                let v_hat = scale3(v_raw, 1.0 / v_len);
                let u_hat = cross3(v_hat, normal);
                (u_hat, v_hat)
            } else {
                let u_hat = perp_unit_3(normal);
                let v_hat = cross3(normal, u_hat);
                (u_hat, v_hat)
            };
            let w_par = (mu_fn * eps_f_sq) / (r * r_sq);
            Self {
                vertex,
                u_hat,
                v_hat,
                w_par,
                w_perp,
            }
        } else {
            let u_hat = perp_unit_3(normal);
            let v_hat = cross3(normal, u_hat);
            Self {
                vertex,
                u_hat,
                v_hat,
                w_par: w_perp,
                w_perp,
            }
        }
    }

    #[inline]
    fn apply(&self, d: [f64; 3]) -> [f64; 3] {
        let du = dot3(self.u_hat, d);
        let dv = dot3(self.v_hat, d);
        add3(
            scale3(self.u_hat, self.w_par * du),
            scale3(self.v_hat, self.w_perp * dv),
        )
    }

    #[inline]
    fn add_to_sym3(&self, sym: &mut [f64; 6]) {
        sym3_add_outer(sym, self.w_perp, self.v_hat);
        sym3_add_outer(sym, self.w_par, self.u_hat);
    }
}

fn run_projected_newton_pcg(
    ctx: &SolveContext<'_>,
    x: &mut [[f64; 3]],
    max_newton: u16,
    pcg_iters: u16,
    max_backtrack: u8,
    grad_tol: f64,
) -> Result<(EvalBreakdown, u16, bool, u32, u32), Error> {
    let n = x.len();
    let n_tets = ctx.mesh.tets.len();
    let max_disp = max_f64(ctx.mesh.bbox_diag * 2.0, 1.0);
    let eig_floor = 1.0e-8 * ctx.mu;
    let reg_diag = 1.0e-9 * max_f64(ctx.mu, 1.0);

    let mut g = vec![[0.0; 3]; n];
    let mut p = vec![[0.0; 3]; n];
    let mut r = vec![[0.0; 3]; n];
    let mut z = vec![[0.0; 3]; n];
    let mut d = vec![[0.0; 3]; n];
    let mut q = vec![[0.0; 3]; n];
    let mut x_trial = vec![[0.0; 3]; n];
    let mut k_diag = vec![[0.0_f64; 6]; n];
    let mut m_inv = vec![[0.0_f64; 6]; n];
    let mut active_contacts: Vec<ActiveContactSite> =
        Vec::with_capacity(ctx.mesh.boundary_vertices.len());
    let mut fric_hess: Vec<CachedFrictionHessian> = Vec::with_capacity(ctx.lagged_friction.len());
    let mut tet_hess = vec![
        CachedTetSpdHessian {
            weights: [0.0; 9],
            eigenmatrices: [[[0.0; 3]; 3]; 9],
        };
        n_tets
    ];

    let mut state = ctx.eval_energy_and_grad(x, &mut g, Some(&mut active_contacts))?;
    if state.grad_inf <= grad_tol {
        return Ok((state, 0, true, 0, 0));
    }

    let mut iters = 0u16;
    let mut total_backtracks = 0u32;
    let mut total_pcg_iters = 0u32;

    for newton_iter in 0..max_newton {
        k_diag.fill([reg_diag, 0.0, 0.0, reg_diag, 0.0, reg_diag]);

        // 1. Assemble per-tet SPD eigensystems (Chen et al. 2024 abs filter) + 3×3 block diagonal.
        for (ti, &tet) in ctx.mesh.tets.iter().enumerate() {
            let x0 = x[tet[0] as usize];
            let ds = [
                sub3(x[tet[1] as usize], x0),
                sub3(x[tet[2] as usize], x0),
                sub3(x[tet[3] as usize], x0),
            ];
            let f = mat3_mul(ds, ctx.mesh.inv_rest_dm[ti]);
            let eig = snh_hessian_eigensystem(f, ctx.mu, ctx.lambda);
            let mut weights = [0.0; 9];
            for m in 0..9 {
                weights[m] = max_f64(eig.eigenvalues[m].abs(), eig_floor);
            }
            tet_hess[ti] = CachedTetSpdHessian {
                weights,
                eigenmatrices: eig.eigenmatrices,
            };

            let vol = ctx.mesh.rest_volumes[ti];
            let gw = ctx.mesh.grad_weights[ti];
            for a in 0..4 {
                let vi = tet[a] as usize;
                if ctx.hard_pinned[vi] {
                    continue;
                }
                let ga = gw[a];
                for m in 0..9 {
                    let eg = mat3_mul_vec(eig.eigenmatrices[m], ga);
                    sym3_add_outer(&mut k_diag[vi], vol * weights[m], eg);
                }
            }
        }

        // 2. Add tether, active contact (Gauss-Newton PSD), and lagged friction Hessians.
        for t in &ctx.tethers {
            if !ctx.hard_pinned[t.vertex] {
                k_diag[t.vertex][0] += t.stiffness;
                k_diag[t.vertex][3] += t.stiffness;
                k_diag[t.vertex][5] += t.stiffness;
            }
        }
        for c in &active_contacts {
            if !ctx.hard_pinned[c.vertex] {
                sym3_add_outer(&mut k_diag[c.vertex], c.stiffness_d2, c.normal);
            }
        }
        fric_hess.clear();
        if !ctx.lagged_friction.is_empty() {
            let eps_f_sq = ctx.friction_eps * ctx.friction_eps;
            for site in &ctx.lagged_friction {
                let vi = site.vertex;
                if ctx.hard_pinned[vi] {
                    continue;
                }
                let du = sub3(x[vi], ctx.x_init_ref[vi]);
                let un = dot3(du, site.normal);
                let ut = sub3(du, scale3(site.normal, un));
                let fh = CachedFrictionHessian::new(vi, site.normal, ut, site.mu_fn, eps_f_sq);
                fh.add_to_sym3(&mut k_diag[vi]);
                fric_hess.push(fh);
            }
        }

        // 3. Invert 3×3 block-Jacobi preconditioner.
        for i in 0..n {
            if ctx.hard_pinned[i] {
                m_inv[i] = [0.0; 6];
            } else {
                m_inv[i] = invert_sym_spd_3x3(k_diag[i]);
            }
        }

        // 4. Matrix-free PCG solve for H^+ p = -g.
        let mut g_norm_sq = 0.0_f64;
        for i in 0..n {
            p[i] = [0.0, 0.0, 0.0];
            r[i] = scale3(g[i], -1.0);
            g_norm_sq += len3_sq(g[i]);
            z[i] = sym3_mul_vec(m_inv[i], r[i]);
            d[i] = z[i];
        }
        let r_tol_sq = max_f64(1.0e-24, 1.0e-8 * g_norm_sq);
        let mut rz = vec_dot(&r, &z);

        if rz.is_finite() && rz > 1.0e-30 {
            for _ in 0..pcg_iters {
                total_pcg_iters += 1;

                // q = H^+ * d (matrix-free).
                q.fill([0.0, 0.0, 0.0]);
                for (ti, &tet) in ctx.mesh.tets.iter().enumerate() {
                    let gw = ctx.mesh.grad_weights[ti];
                    // dF = sum_{a=0..4} d[tet[a]] * g_a^T.
                    let mut df = [[0.0; 3]; 3];
                    for a in 0..4 {
                        let da = d[tet[a] as usize];
                        let ga = gw[a];
                        for c in 0..3 {
                            let gc = ga[c];
                            df[c][0] += da[0] * gc;
                            df[c][1] += da[1] * gc;
                            df[c][2] += da[2] * gc;
                        }
                    }
                    let th = &tet_hess[ti];
                    let mut dp = [[0.0; 3]; 3];
                    for m in 0..9 {
                        let coeff = th.weights[m] * frob_dot(th.eigenmatrices[m], df);
                        let em = th.eigenmatrices[m];
                        for c in 0..3 {
                            dp[c][0] += coeff * em[c][0];
                            dp[c][1] += coeff * em[c][1];
                            dp[c][2] += coeff * em[c][2];
                        }
                    }
                    let vol = ctx.mesh.rest_volumes[ti];
                    for a in 0..4 {
                        let vi = tet[a] as usize;
                        if !ctx.hard_pinned[vi] {
                            let qa = scale3(mat3_mul_vec(dp, gw[a]), vol);
                            q[vi] = add3(q[vi], qa);
                        }
                    }
                }
                for i in 0..n {
                    if !ctx.hard_pinned[i] {
                        q[i] = add3(q[i], scale3(d[i], reg_diag));
                    }
                }
                for t in &ctx.tethers {
                    if !ctx.hard_pinned[t.vertex] {
                        q[t.vertex] = add3(q[t.vertex], scale3(d[t.vertex], t.stiffness));
                    }
                }
                for c in &active_contacts {
                    if !ctx.hard_pinned[c.vertex] {
                        let nd = dot3(c.normal, d[c.vertex]);
                        q[c.vertex] = add3(q[c.vertex], scale3(c.normal, c.stiffness_d2 * nd));
                    }
                }
                for fh in &fric_hess {
                    q[fh.vertex] = add3(q[fh.vertex], fh.apply(d[fh.vertex]));
                }

                let dq = vec_dot(&d, &q);
                if !dq.is_finite() || dq <= 1.0e-30 {
                    break;
                }
                let alpha_cg = rz / dq;
                let mut r_norm_sq = 0.0_f64;
                for i in 0..n {
                    p[i] = add3(p[i], scale3(d[i], alpha_cg));
                    r[i] = sub3(r[i], scale3(q[i], alpha_cg));
                    r_norm_sq += len3_sq(r[i]);
                }
                if r_norm_sq <= r_tol_sq {
                    break;
                }
                for i in 0..n {
                    z[i] = sym3_mul_vec(m_inv[i], r[i]);
                }
                let rz_new = vec_dot(&r, &z);
                if !rz_new.is_finite() || rz_new <= 1.0e-30 {
                    break;
                }
                let beta_cg = rz_new / rz;
                for i in 0..n {
                    d[i] = add3(z[i], scale3(d[i], beta_cg));
                }
                rz = rz_new;
            }
        }

        // Guard strict descent against extreme roundoff.
        let mut dg = vec_dot(&p, &g);
        if !dg.is_finite() || dg >= 0.0 {
            for i in 0..n {
                p[i] = scale3(sym3_mul_vec(m_inv[i], g[i]), -1.0);
            }
            dg = vec_dot(&p, &g);
            if !dg.is_finite() || dg >= 0.0 {
                break;
            }
        }

        clamp_step_direction(&mut p, max_disp);
        dg = vec_dot(&p, &g);

        let Some((_, bt)) =
            armijo_backtrack(ctx, x, &p, state.total, dg, max_backtrack, &mut x_trial)?
        else {
            break;
        };
        total_backtracks += bt;
        iters = newton_iter + 1;

        x.copy_from_slice(&x_trial);
        state = ctx.eval_energy_and_grad(x, &mut g, Some(&mut active_contacts))?;

        if state.grad_inf <= grad_tol {
            return Ok((state, iters, true, total_backtracks, total_pcg_iters));
        }
    }

    let converged = state.grad_inf <= grad_tol;
    Ok((state, iters, converged, total_backtracks, total_pcg_iters))
}

/// Solves a purely stateless quasi-static Stable Neo-Hookean soft-tissue equilibrium
/// problem from `initial_positions` under optional bone `pins` and an optional
/// unilateral analytical `sdf` obstacle.
///
/// Zero cross-frame state or solver history is retained: calling this function in
/// any timeline order produces bit-exact identical output on all architectures.
pub fn solve_soft_tissue_quasistatic(
    mesh: &TetMesh,
    initial_positions: &[Vec3],
    pins: &[TetPinConstraint],
    sdf: Option<&SdfNode>,
    material: SoftTissueMaterial,
    config: SoftTissueSolveConfig,
) -> Result<SoftTissueSolveReport, Error> {
    let (mu, lambda, _alpha) = material.lame_parameters()?;
    config.validate()?;

    let n = mesh.rest_positions.len();
    if initial_positions.len() != n {
        return Err(physics_err(format!(
            "initial_positions length {} does not match TetMesh vertex count {n}",
            initial_positions.len()
        )));
    }
    if pins.len() > n {
        return Err(physics_err(format!(
            "pin count {} exceeds TetMesh vertex count {n}",
            pins.len()
        )));
    }

    let mut x = Vec::with_capacity(n);
    for (vi, &p) in initial_positions.iter().enumerate() {
        let pf = vec3_to_f64(p);
        if !is_valid_coord3(pf) {
            return Err(physics_err(format!(
                "initial_positions[{vi}] = {p:?} must be finite and within +/-{MAX_COORD_MAG}"
            )));
        }
        x.push(pf);
    }

    let mut seen_pin = vec![false; n];
    let mut hard_pinned = vec![false; n];
    let mut tethers = Vec::new();
    for (pi, pin) in pins.iter().enumerate() {
        let vi = pin.vertex as usize;
        if vi >= n {
            return Err(physics_err(format!(
                "pins[{pi}].vertex = {} out of bounds for {n} vertices",
                pin.vertex
            )));
        }
        if seen_pin[vi] {
            return Err(physics_err(format!(
                "duplicate TetPinConstraint for vertex {vi}"
            )));
        }
        seen_pin[vi] = true;
        let target = vec3_to_f64(pin.target);
        if !is_valid_coord3(target) {
            return Err(physics_err(format!(
                "pins[{pi}].target = {:?} must be finite and within +/-{MAX_COORD_MAG}",
                pin.target
            )));
        }
        match pin.kind {
            TetPinKind::Hard => {
                hard_pinned[vi] = true;
                x[vi] = target;
            }
            TetPinKind::Tether { stiffness } => {
                if !stiffness.is_finite() || stiffness <= 0.0 || stiffness > 1.0e9 {
                    return Err(physics_err(format!(
                        "pins[{pi}] Tether stiffness = {stiffness} must be finite in (0, 1e9]"
                    )));
                }
                tethers.push(TetherPin {
                    vertex: vi,
                    target,
                    stiffness: stiffness as f64,
                });
            }
        }
    }

    let validated_sdf = match sdf {
        Some(node) => Some(
            node.prepare()
                .map_err(|e| physics_err(format!("invalid contact SDF: {e}")))?,
        ),
        None => None,
    };

    let gravity = vec3_to_f64(config.gravity);
    let has_gravity = gravity[0] != 0.0 || gravity[1] != 0.0 || gravity[2] != 0.0;
    let rest_f64: Vec<[f64; 3]> = mesh
        .rest_positions
        .iter()
        .map(|&p| vec3_to_f64(p))
        .collect();
    let x_init_ref = x.clone();

    let mut ctx = SolveContext {
        mesh,
        mu,
        lambda,
        k_contact: material.contact_stiffness as f64,
        contact_eps: material.contact_smooth_eps as f64,
        contact_margin: config.contact_margin as f64,
        friction_eps: material.friction_smooth_eps as f64,
        gravity,
        has_gravity,
        density: config.density_kg_m3 as f64,
        hard_pinned,
        tethers,
        sdf: validated_sdf,
        x_init_ref,
        rest_f64,
        lagged_friction: Vec::new(),
    };

    // Evaluate initial energy before solving (with hard BCs applied).
    let mut g_tmp = vec![[0.0; 3]; n];
    let init_state = ctx.eval_energy_and_grad(&x, &mut g_tmp, None)?;

    let all_hard_pinned = ctx.hard_pinned.iter().all(|&p| p);
    if all_hard_pinned {
        let positions = x.into_iter().map(f64_to_vec3).collect();
        return Ok(SoftTissueSolveReport {
            positions,
            iterations: 0,
            converged: true,
            initial_energy: c0_f64(init_state.total),
            final_energy: c0_f64(init_state.total),
            elastic_energy: c0_f64(init_state.elastic),
            pin_energy: c0_f64(init_state.pin),
            contact_energy: c0_f64(init_state.contact),
            grad_norm_inf: 0.0,
            min_det_f: c0_f64(init_state.min_det_f),
            max_det_f: c0_f64(init_state.max_det_f),
            inverted_tets: init_state.inverted_tets,
            total_rest_volume: mesh.total_rest_volume,
            total_deformed_volume: c0_f64(init_state.total_deformed_volume),
            active_contact_verts: init_state.active_contact_verts,
            max_penetration: c0_f64(init_state.max_penetration),
            line_search_backtracks: 0,
            pcg_total_iters: 0,
        });
    }

    let grad_tol = config.grad_tol as f64;
    let run_pass = |ctx: &SolveContext<'_>,
                    x: &mut Vec<[f64; 3]>|
     -> Result<(EvalBreakdown, u16, bool, u32, u32), Error> {
        match config.solver {
            SoftTissueSolverKind::LbfgsArmijo {
                memory,
                max_iters,
                max_backtrack,
            } => {
                let (st, it, conv, bt) =
                    run_lbfgs_solve(ctx, x, memory, max_iters, max_backtrack, grad_tol)?;
                Ok((st, it, conv, bt, 0))
            }
            SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton,
                pcg_iters,
                max_backtrack,
            } => run_projected_newton_pcg(ctx, x, max_newton, pcg_iters, max_backtrack, grad_tol),
        }
    };

    // Stateless single-step IPC-style lagged Coulomb friction (Li et al. 2020):
    // When contact_friction > 0 and an SDF is active, run an initial frictionless pass
    // to obtain contact normals and normal forces f_n_bar, then freeze those lagged
    // parameters for Pass 2 so every Armijo step decreases a strictly conservative
    // objective with exact gradients. Note that single-step lagging keeps `mu_fn`
    // fixed during Pass 2 even if a boundary vertex lifts slightly off the surface.
    let (final_state, iterations, converged, backtracks, pcg_iters, initial_energy) =
        if material.contact_friction > 0.0 && ctx.sdf.is_some() && ctx.k_contact > 0.0 {
            let mut x_warm = x.clone();
            let (_, _, _, bt_warm, pcg_warm) = run_pass(&ctx, &mut x_warm)?;
            let mu_f = material.contact_friction as f64;
            if let Some(ref sdf_ref) = ctx.sdf {
                for &v_u32 in &ctx.mesh.boundary_vertices {
                    let vi = v_u32 as usize;
                    if ctx.hard_pinned[vi] {
                        continue;
                    }
                    let q = sdf_ref.query(x_warm[vi]).map_err(|e| {
                        physics_err(format!("SDF query failed at vertex {vi}: {e}"))
                    })?;
                    let pen = ctx.contact_margin - q.signed_distance;
                    if pen > 0.0 {
                        let (_, fn_bar, _) =
                            contact_barrier_c2(pen, ctx.k_contact, ctx.contact_eps);
                        if fn_bar > 0.0 {
                            ctx.lagged_friction.push(LaggedFrictionSite {
                                vertex: vi,
                                normal: q.normal,
                                mu_fn: mu_f * fn_bar,
                            });
                        }
                    }
                }
            }
            // Start friction-augmented solve from initial_positions (x_init_ref) so
            // tangential displacement starts at 0 and initial_energy is measured on the
            // exact friction-augmented objective.
            let init_f = ctx.eval_energy_and_grad(&x, &mut g_tmp, None)?;
            let (st, it, conv, bt, pcg) = run_pass(&ctx, &mut x)?;
            (st, it, conv, bt_warm + bt, pcg_warm + pcg, init_f.total)
        } else {
            let (st, it, conv, bt, pcg) = run_pass(&ctx, &mut x)?;
            (st, it, conv, bt, pcg, init_state.total)
        };

    let positions = x.into_iter().map(f64_to_vec3).collect();
    Ok(SoftTissueSolveReport {
        positions,
        iterations,
        converged,
        initial_energy: c0_f64(initial_energy),
        final_energy: c0_f64(final_state.total),
        elastic_energy: c0_f64(final_state.elastic),
        pin_energy: c0_f64(final_state.pin),
        contact_energy: c0_f64(final_state.contact),
        grad_norm_inf: c0_f64(final_state.grad_inf),
        min_det_f: c0_f64(final_state.min_det_f),
        max_det_f: c0_f64(final_state.max_det_f),
        inverted_tets: final_state.inverted_tets,
        total_rest_volume: mesh.total_rest_volume,
        total_deformed_volume: c0_f64(final_state.total_deformed_volume),
        active_contact_verts: final_state.active_contact_verts,
        max_penetration: c0_f64(final_state.max_penetration),
        line_search_backtracks: backtracks,
        pcg_total_iters: pcg_iters,
    })
}

// ---------------------------------------------------------------------------
// Barycentric delta transfer (Ericson §5.1.5 point-to-triangle fallback)
// ---------------------------------------------------------------------------

/// Binding of one surface mesh vertex to an enclosing or nearest boundary
/// tetrahedron in a [`TetMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarycentricBind {
    pub tet_index: u32,
    pub weights: [f32; 4],
    /// `0.0` if inside the enclosing tetrahedron, otherwise Euclidean distance to
    /// the closest boundary triangle face in meters.
    pub exterior_distance: f32,
}

/// Exact Voronoi point-to-triangle closest point & barycentric weights `(u, v, w)`
/// in pure `f64` (Christer Ericson, *Real-Time Collision Detection*, §5.1.5).
fn closest_point_on_triangle_bary(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add3(a, scale3(ab, v)), [1.0 - v, v, 0.0]);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add3(a, scale3(ac, w)), [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add3(b, scale3(sub3(c, b), w)), [0.0, 1.0 - w, w]);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let pt = add3(add3(scale3(a, u), scale3(b, v)), scale3(c, w));
    (pt, [u, v, w])
}

/// Deterministically binds rest-pose surface vertices onto a [`TetMesh`].
///
/// Interior vertices bind to the lowest-index enclosing tetrahedron (`exterior_distance = 0.0`);
/// vertices slightly outside the coarse cage project onto the nearest boundary triangle face
/// with deterministic tie-breaking by lowest boundary face index.
pub fn bind_vertices_to_tet_mesh(
    mesh: &TetMesh,
    rest_surface_vertices: &[Vec3],
) -> Result<Vec<BarycentricBind>, Error> {
    if rest_surface_vertices.len() > MAX_BINDS {
        return Err(physics_err(format!(
            "bind_vertices_to_tet_mesh vertex count {} exceeds MAX_BINDS={MAX_BINDS}",
            rest_surface_vertices.len()
        )));
    }

    let rest_f64: Vec<[f64; 3]> = mesh
        .rest_positions
        .iter()
        .map(|&p| vec3_to_f64(p))
        .collect();
    let mut binds = Vec::with_capacity(rest_surface_vertices.len());

    for (vi, &sv) in rest_surface_vertices.iter().enumerate() {
        let p = vec3_to_f64(sv);
        if !is_valid_coord3(p) {
            return Err(physics_err(format!(
                "rest_surface_vertices[{vi}] = {sv:?} must be finite and within +/-{MAX_COORD_MAG}"
            )));
        }

        // 1. Deterministic lowest-index enclosing tet scan.
        let mut enclosed: Option<BarycentricBind> = None;
        for (ti, &tet) in mesh.tets.iter().enumerate() {
            let rel = sub3(p, rest_f64[tet[0] as usize]);
            let b123 = mat3_mul_vec(mesh.inv_rest_dm[ti], rel);
            let b0 = 1.0 - (b123[0] + b123[1] + b123[2]);
            let min_b = min_f64(min_f64(b0, b123[0]), min_f64(b123[1], b123[2]));
            if min_b >= -1.0e-6 {
                let w0 = max_f64(b0, 0.0);
                let w1 = max_f64(b123[0], 0.0);
                let w2 = max_f64(b123[1], 0.0);
                let w3 = max_f64(b123[2], 0.0);
                let sum = (w0 + w1) + (w2 + w3);
                let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
                enclosed = Some(BarycentricBind {
                    tet_index: ti as u32,
                    weights: [
                        c0_f32((w0 * inv) as f32),
                        c0_f32((w1 * inv) as f32),
                        c0_f32((w2 * inv) as f32),
                        c0_f32((w3 * inv) as f32),
                    ],
                    exterior_distance: 0.0,
                });
                break;
            }
        }
        if let Some(b) = enclosed {
            binds.push(b);
            continue;
        }

        // 2. Fallback: project onto nearest boundary triangle face.
        let mut best_dist_sq = f64::INFINITY;
        let mut best_bind = BarycentricBind {
            tet_index: 0,
            weights: [1.0, 0.0, 0.0, 0.0],
            exterior_distance: 0.0,
        };
        for (fi, &face) in mesh.boundary_faces.iter().enumerate() {
            let a = rest_f64[face[0] as usize];
            let b = rest_f64[face[1] as usize];
            let c = rest_f64[face[2] as usize];
            let (cp, bary) = closest_point_on_triangle_bary(p, a, b, c);
            let d2 = len3_sq(sub3(p, cp));
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                let meta = mesh.boundary_face_meta[fi];
                let mut w4 = [0.0_f64; 4];
                w4[meta.local_slots[0] as usize] = max_f64(bary[0], 0.0);
                w4[meta.local_slots[1] as usize] = max_f64(bary[1], 0.0);
                w4[meta.local_slots[2] as usize] = max_f64(bary[2], 0.0);
                let sum = (w4[0] + w4[1]) + (w4[2] + w4[3]);
                let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
                best_bind = BarycentricBind {
                    tet_index: meta.tet_index,
                    weights: [
                        c0_f32((w4[0] * inv) as f32),
                        c0_f32((w4[1] * inv) as f32),
                        c0_f32((w4[2] * inv) as f32),
                        c0_f32((w4[3] * inv) as f32),
                    ],
                    exterior_distance: c0_f32(d2.sqrt() as f32),
                };
            }
        }
        binds.push(best_bind);
    }

    Ok(binds)
}

/// Transfers tetrahedral FEM displacement deltas (`solved_tet - baseline_tet`) onto
/// an arbitrary surface vertex buffer atomically (leaves `out_surface_vertices`
/// untouched if validation fails).
///
/// Computing `out[j] = baseline_surface[j] + Σ_k w_k (x_solved[i_k] - x_baseline[i_k])`
/// preserves all fine surface detail and Tier A skinning displacements identically
/// whenever `solved_tet == baseline_tet`.
pub fn apply_barycentric_delta(
    mesh: &TetMesh,
    binds: &[BarycentricBind],
    baseline_tet_positions: &[Vec3],
    solved_tet_positions: &[Vec3],
    baseline_surface_vertices: &[Vec3],
    out_surface_vertices: &mut [Vec3],
) -> Result<(), Error> {
    let n_tet_verts = mesh.rest_positions.len();
    if baseline_tet_positions.len() != n_tet_verts || solved_tet_positions.len() != n_tet_verts {
        return Err(physics_err(format!(
            "tet position slices ({}, {}) must match TetMesh vertex count {n_tet_verts}",
            baseline_tet_positions.len(),
            solved_tet_positions.len()
        )));
    }
    if binds.len() > MAX_BINDS {
        return Err(physics_err(format!(
            "binds length {} exceeds MAX_BINDS={MAX_BINDS}",
            binds.len()
        )));
    }
    if binds.len() != baseline_surface_vertices.len() || binds.len() != out_surface_vertices.len() {
        return Err(physics_err(format!(
            "surface slice lengths (binds={}, baseline={}, out={}) must match",
            binds.len(),
            baseline_surface_vertices.len(),
            out_surface_vertices.len()
        )));
    }

    let mut deltas = Vec::with_capacity(n_tet_verts);
    for vi in 0..n_tet_verts {
        let b = vec3_to_f64(baseline_tet_positions[vi]);
        let s = vec3_to_f64(solved_tet_positions[vi]);
        if !is_valid_coord3(b) || !is_valid_coord3(s) {
            return Err(physics_err(format!(
                "tet position at vertex {vi} must be finite and within +/-{MAX_COORD_MAG}"
            )));
        }
        deltas.push(sub3(s, b));
    }

    let mut staged = Vec::with_capacity(binds.len());
    let n_tets = mesh.tets.len();
    for (j, bind) in binds.iter().enumerate() {
        let ti = bind.tet_index as usize;
        if ti >= n_tets {
            return Err(physics_err(format!(
                "binds[{j}].tet_index = {} out of bounds for {n_tets} tets",
                bind.tet_index
            )));
        }
        let base_p = vec3_to_f64(baseline_surface_vertices[j]);
        if !is_valid_coord3(base_p) {
            return Err(physics_err(format!(
                "baseline_surface_vertices[{j}] must be finite and within +/-{MAX_COORD_MAG}"
            )));
        }
        let mut w_sum = 0.0_f64;
        for &w in &bind.weights {
            if !w.is_finite() || w < -1.0e-5 {
                return Err(physics_err(format!(
                    "binds[{j}] contains invalid weight {w}"
                )));
            }
            w_sum += w as f64;
        }
        if (w_sum - 1.0).abs() > 1.0e-3 {
            return Err(physics_err(format!(
                "binds[{j}] weights must sum to 1.0 (got {w_sum})"
            )));
        }

        let tet = mesh.tets[ti];
        let mut disp = [0.0_f64; 3];
        for k in 0..4 {
            let wk = bind.weights[k] as f64;
            let dk = deltas[tet[k] as usize];
            disp = add3(disp, scale3(dk, wk));
        }
        let out_p = add3(base_p, disp);
        if !is_valid_coord3(out_p) {
            return Err(physics_err(format!(
                "apply_barycentric_delta produced out-of-range position at surface vertex {j}"
            )));
        }
        staged.push(f64_to_vec3(out_p));
    }

    out_surface_vertices.copy_from_slice(&staged);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use scrim_math::sdf::SdfPrimitive;

    #[test]
    fn friction_hessian_is_cancellation_free_at_extreme_slip_and_matches_fd() {
        let n = [0.0, 1.0, 0.0];
        let mu_fn = 42.5;
        let eps_f = 1.0e-6;
        let eps_f_sq = eps_f * eps_f;

        // 1. Extreme slip ||u_t|| = 1000.0, eps_f = 1e-6 (||u_t|| / eps_f = 1e9):
        //    Factored rank-2 operator preserves exact positive parallel curvature
        //    mu_fn * eps_f^2 / r^3 to full f64 precision with zero cancellation.
        let ut_big = [600.0, 0.0, 800.0]; // ||u_t|| = 1000.0
        let fh_big = CachedFrictionHessian::new(0, n, ut_big, mu_fn, eps_f_sq);
        let u_hat = [0.6, 0.0, 0.8];
        let v_hat = [0.8, 0.0, -0.6];
        let r_sq = 1.0e6 + eps_f_sq;
        let r = r_sq.sqrt();
        let expected_par = (mu_fn * eps_f_sq) / (r * r_sq);
        let expected_perp = mu_fn / r;

        let got_par = dot3(u_hat, fh_big.apply(u_hat));
        let got_perp = dot3(v_hat, fh_big.apply(v_hat));
        let got_n = dot3(n, fh_big.apply(n));
        assert!(
            got_par > 0.0 && (got_par - expected_par).abs() <= 1.0e-12 * expected_par,
            "parallel curvature lost precision: got={got_par} expected={expected_par}"
        );
        assert!(
            (got_perp - expected_perp).abs() <= 1.0e-12 * expected_perp,
            "perp curvature mismatch: got={got_perp} expected={expected_perp}"
        );
        assert!(
            got_n.abs() <= 1.0e-15,
            "normal curvature must be 0, got {got_n}"
        );

        let mut sym = [0.0; 6];
        fh_big.add_to_sym3(&mut sym);
        assert!(dot3(v_hat, sym3_mul_vec(sym, v_hat)) > 0.0);

        // 2. Zero slip returns exact isotropic (mu_fn / eps_f) * (I - n n^T).
        let fh_zero = CachedFrictionHessian::new(0, n, [0.0, 0.0, 0.0], mu_fn, eps_f_sq);
        let iso_exp = mu_fn / eps_f;
        assert!((dot3(u_hat, fh_zero.apply(u_hat)) - iso_exp).abs() <= 1.0e-9 * iso_exp);
        assert!((dot3(v_hat, fh_zero.apply(v_hat)) - iso_exp).abs() <= 1.0e-9 * iso_exp);
        assert!(dot3(n, fh_zero.apply(n)).abs() <= 1.0e-15);

        // 3. Moderate slip central-FD parity against exact friction gradient on an oblique normal.
        let n_ob = scale3([1.0, 2.0, -2.0], 1.0 / 3.0);
        let du = [0.015, -0.008, 0.021];
        let ut_from_du = |v: [f64; 3]| sub3(v, scale3(n_ob, dot3(v, n_ob)));
        let grad_f = |v: [f64; 3]| {
            let ut = ut_from_du(v);
            let rv = (len3_sq(ut) + 1.0e-6).sqrt();
            scale3(ut, mu_fn / rv)
        };
        let fh_mod = CachedFrictionHessian::new(0, n_ob, ut_from_du(du), mu_fn, 1.0e-6);
        let h = 1.0e-6;
        for axis in 0..3 {
            let mut dp = du;
            let mut dm = du;
            dp[axis] += h;
            dm[axis] -= h;
            let fd_col = scale3(sub3(grad_f(dp), grad_f(dm)), 1.0 / (2.0 * h));
            let mut e_axis = [0.0; 3];
            e_axis[axis] = 1.0;
            let an_col = fh_mod.apply(e_axis);
            let err = len3(sub3(an_col, fd_col));
            assert!(
                err <= 1.0e-6 * (len3(fd_col) + 1.0),
                "friction Hessian FD mismatch axis {axis}: an={an_col:?} fd={fd_col:?}"
            );
        }
    }

    #[test]
    fn objective_eval_energy_and_grad_matches_central_fd_across_all_terms() {
        // Exercises SNH elasticity + cubic (0 < pen < eps) & quadratic (pen >= eps) C^2 SDF
        // barrier + Tether pins + gravity + lagged Coulomb friction simultaneously.
        let mesh = TetMesh::box_grid(
            Vec3::new(-0.02, 0.0, -0.02),
            Vec3::new(0.02, 0.02, 0.02),
            1,
            1,
            1,
        )
        .unwrap();
        let mat = SoftTissueMaterial {
            youngs_modulus_pa: 60_000.0,
            poisson_ratio: 0.45,
            contact_stiffness: 120_000.0,
            contact_friction: 0.5,
            contact_smooth_eps: 0.005,
            friction_smooth_eps: 0.002,
        };
        let (mu, lambda, _) = mat.lame_parameters().unwrap();
        let sdf_node = SdfNode::Primitive(SdfPrimitive::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: 0.006,
        });
        let sdf = sdf_node.prepare().unwrap();

        let n = mesh.rest_positions.len();
        let rest_f64: Vec<[f64; 3]> = mesh
            .rest_positions
            .iter()
            .map(|&p| vec3_to_f64(p))
            .collect();
        let mut x = rest_f64.clone();
        // Put vertex 0 deep in quadratic contact (pen = 0.008 > eps=0.005),
        // vertex 1 in cubic contact (pen = 0.002 < eps=0.005), and add tangential slip.
        x[0] = [-0.017, -0.002, -0.018];
        x[1] = [0.022, 0.004, -0.019];
        x[2] = [-0.019, 0.019, -0.021];

        let mut hard_pinned = vec![false; n];
        hard_pinned[7] = true; // one hard-pinned vertex must produce exact zero gradient

        let ctx = SolveContext {
            mesh: &mesh,
            mu,
            lambda,
            k_contact: mat.contact_stiffness as f64,
            contact_eps: mat.contact_smooth_eps as f64,
            contact_margin: 0.0,
            friction_eps: mat.friction_smooth_eps as f64,
            gravity: [0.0, -9.81, 0.0],
            has_gravity: true,
            density: 1_050.0,
            hard_pinned,
            tethers: vec![TetherPin {
                vertex: 2,
                target: [-0.02, 0.025, -0.02],
                stiffness: 15_000.0,
            }],
            sdf: Some(sdf),
            x_init_ref: rest_f64.clone(),
            rest_f64,
            lagged_friction: vec![
                LaggedFrictionSite {
                    vertex: 0,
                    normal: [0.0, 1.0, 0.0],
                    mu_fn: 25.0,
                },
                LaggedFrictionSite {
                    vertex: 1,
                    normal: [0.0, 1.0, 0.0],
                    mu_fn: 12.0,
                },
            ],
        };

        let mut grad = vec![[0.0; 3]; n];
        let _ = ctx.eval_energy_and_grad(&x, &mut grad, None).unwrap();
        assert_eq!(grad[7], [0.0, 0.0, 0.0], "hard-pinned gradient must be 0");

        let h = 1.0e-7;
        for vi in 0..n {
            if ctx.hard_pinned[vi] {
                continue;
            }
            for axis in 0..3 {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[vi][axis] += h;
                xm[vi][axis] -= h;
                let ep = ctx.eval_energy_only(&xp).unwrap();
                let em = ctx.eval_energy_only(&xm).unwrap();
                let fd = (ep - em) / (2.0 * h);
                let an = grad[vi][axis];
                let rel = (an - fd).abs() / (fd.abs() + 1.0);
                assert!(
                    rel <= 1.0e-6,
                    "gradient FD mismatch vertex {vi} axis {axis}: an={an} fd={fd} rel={rel}"
                );
            }
        }
    }
}
