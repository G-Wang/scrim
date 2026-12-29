//! Skin ordered perimeter samples. No profile resampling or topology inference.
use super::*;

/// Maximum perimeter points supported per cap in [`LoftCapMode::EarClip`]
/// (bounds worst-case deterministic ear-clipping and self-intersection checks).
pub const MAX_EAR_CLIP_RING_POINTS: usize = 4096;

/// Texture coordinates along the sequence of rings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoftVMode {
    /// Equal intervals, including for unevenly spaced rings.
    #[default]
    Uniform,
    /// Normalize the accumulated mean distance between corresponding samples on adjacent rings.
    ArcLength,
}

/// Triangulation strategy for enabled start and end caps in [`build_loft`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoftCapMode {
    /// Flat-shaded centroid fan (`n + 1` vertices, `n` triangles per cap).
    /// Requires strictly convex, non-degenerate rings and preserves all existing
    /// meshes, provenance (`CapStartCenter`/`CapEndCenter`), and hashes bit-for-bit.
    #[default]
    ConvexFan,
    /// Deterministic `f64` 2D ear-clipping triangulation (`n` rim vertices,
    /// `n - 2` triangles per cap, no synthetic center vertex). Supports simple
    /// planar concave rings (e.g. U-channels, L-brackets, notched stone/metal
    /// profiles) up to [`MAX_EAR_CLIP_RING_POINTS`] points per ring and rejects
    /// non-planar (including localized out-of-plane twists whose cap triangles
    /// tilt away from the flat cap normal), ultra-thin/cancelled (`<= 1e-6`
    /// relative signed area), degenerate, or self-intersecting rings with
    /// `E-RENDER`.
    EarClip,
}

/// Optional closed ends, orientation, cap triangulation and texture spacing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoftOptions {
    pub cap_start: bool,
    pub cap_end: bool,
    /// Reverse every triangle and normal while preserving vertex/UV order.
    pub flip_winding: bool,
    pub v_mode: LoftVMode,
    /// Triangulation mode for enabled start/end caps (defaults to [`LoftCapMode::ConvexFan`]).
    pub cap_mode: LoftCapMode,
}

/// One ring of a loft. Supply each perimeter point once, in winding order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoftSection<'a> {
    pub positions: &'a [Vec3],
    /// Split the normals where the two adjoining bands meet. Interior rows only.
    pub hard_edge: bool,
}

/// Connect matching samples on successive rings into a [`MeshData`] for
/// [`crate::Frame::custom_meshes`]. Give the rings the same number of points
/// (at least three) and place the UV seam at sample zero. The usual outward
/// normal is `(next_in_ring - here) × (next_ring - here)`. Insert two close
/// rings to make a bevel. No orientation is inferred from volume.
///
/// Each side row has one extra vertex to repeat the first normal at `u = 1`.
/// A crease emits the incoming row followed by the outgoing row. Caps are
/// emitted flat-shaded in start, end order: [`LoftCapMode::ConvexFan`] (default)
/// builds a centroid fan requiring strictly convex planar ends, while
/// [`LoftCapMode::EarClip`] triangulates simple planar concave rings directly
/// over the `n` rim vertices (`n - 2` triangles, no center vertex). Uncapped
/// profiles may be concave. Keep winding consistent. Area normals on successive
/// rings must turn **less than 90°**. Add intermediate sections on tight bends.
/// A right angle between the two triangles of a side quad is allowed. Greater
/// folds across that diagonal are rejected. Other intersections, including
/// twists and intersections between distant bands, are unchecked.
///
/// Returns `E-RENDER` on invalid counts, creases, coordinates, degenerate
/// geometry, invalid/non-planar/self-intersecting caps or an over-budget mesh.
///
/// ```
/// use scrim_core::glam::Vec3;
/// use scrim_render_ir::{build_loft, Frame, LoftSection, LoftOptions};
/// let base = [Vec3::X, -Vec3::Z, -Vec3::X, Vec3::Z];
/// let tip = base.map(|p| p * 0.7 + Vec3::Y);
/// let sections = [&base, &tip].map(|positions| LoftSection { positions, hard_edge: false });
/// let mesh = build_loft(&sections, LoftOptions { cap_end: true, ..Default::default() })?;
/// let mut frame = Frame::default();
/// frame.custom_meshes.insert("taper".into(), mesh);
/// # Ok::<(), scrim_core::Error>(())
/// ```
pub fn build_loft(sections: &[LoftSection<'_>], opts: LoftOptions) -> Result<MeshData, Error> {
    build_loft_impl(sections, opts, None)
}

/// Which face owns this copy of a perimeter sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoftVertexRole {
    SideSmooth,
    /// The band ending at a hard edge.
    SideCreaseIn,
    /// The band starting at a hard edge.
    SideCreaseOut,
    CapStartCenter,
    CapStartRim,
    CapEndCenter,
    CapEndRim,
}

/// Indices into the input sections, independent of winding and UV spacing.
/// All copies of a given `(section, spoke)` should receive identical weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoftVertexSource {
    pub section: u32,
    /// `None` only for generated cap centers.
    pub spoke: Option<u32>,
    /// The duplicate of spoke zero at the far end of a side UV row.
    pub seam_copy: bool,
    pub role: LoftVertexRole,
}

/// One entry per output vertex, in exactly the order of [`MeshData::vertices`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoftProvenance {
    pub vertices: Vec<LoftVertexSource>,
}

/// Build the same geometry as [`build_loft`] and retain the source of
/// each emitted vertex. Use this to assign joint weights before animation
/// without guessing the order of UV seams, crease splits or flat caps.
///
/// ```
/// use scrim_core::glam::Vec3;
/// use scrim_render_ir::{LoftSection, SkinInfluence, build_loft_with_provenance};
/// let ring = [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z];
/// let top = ring.map(|p| p + Vec3::Y);
/// let rows = [&ring, &top].map(|positions| LoftSection { positions, hard_edge: false });
/// let (mesh, src) = build_loft_with_provenance(&rows, Default::default())?;
/// let weights: Vec<_> = src.vertices.iter()
///     .map(|v| SkinInfluence::rigid(v.section as u16)).collect();
/// assert_eq!(weights.len(), mesh.vertices.len());
/// # Ok::<(), scrim_core::Error>(())
/// ```
pub fn build_loft_with_provenance(
    sections: &[LoftSection<'_>],
    opts: LoftOptions,
) -> Result<(MeshData, LoftProvenance), Error> {
    let mut provenance = LoftProvenance::default();
    let mesh = build_loft_impl(sections, opts, Some(&mut provenance))?;
    debug_assert_eq!(mesh.vertices.len(), provenance.vertices.len());
    Ok((mesh, provenance))
}

fn build_loft_impl(
    sections: &[LoftSection<'_>],
    opts: LoftOptions,
    mut sources: Option<&mut LoftProvenance>,
) -> Result<MeshData, Error> {
    let rows = sections.len();
    if rows < 2 {
        return Err(render_err("loft needs at least two sections"));
    }
    let n = sections[0].positions.len();
    if n < 3 {
        return Err(render_err("loft needs at least three points per ring"));
    }
    let creases = sections.iter().filter(|s| s.hard_edge).count();
    let caps = usize::from(opts.cap_start) + usize::from(opts.cap_end);
    let (nv, ni) = counts(rows, n, creases, caps, opts.cap_mode)?;
    for (r, s) in sections.iter().enumerate() {
        if s.positions.len() != n {
            return Err(render_err(format!(
                "loft section {r} needs {n} positions, found {}",
                s.positions.len()
            )));
        }
        if s.hard_edge && (r == 0 || r == rows - 1) {
            return Err(render_err(format!(
                "loft section {r}: hard_edge requires an interior row"
            )));
        }
        if let Some(i) = s.positions.iter().position(|p| !p.is_finite()) {
            return Err(render_err(format!(
                "loft section {r} point {i} is non-finite"
            )));
        }
        // A line can sweep nonzero triangles but has no cross section.
        let p = s.positions;
        let axis = delta(p[1], p[0]);
        if p[2..]
            .iter()
            .all(|q| cross(axis, delta(*q, p[0])) == [0.; 3])
        {
            return Err(render_err(format!(
                "loft section {r}: duplicate first edge or collinear perimeter"
            )));
        }
    }
    let start = opts
        .cap_start
        .then(|| build_cap(sections[0].positions, 0, opts.cap_mode))
        .transpose()?;
    let end = opts
        .cap_end
        .then(|| build_cap(sections[rows - 1].positions, rows - 1, opts.cap_mode))
        .transpose()?;
    // Accumulate the two triangles of each quad in perimeter order. One
    // accumulator per distinct point, shared by both UVs at the seam.
    let mut sums = vec![NormalSum::default(); n * (rows + creases)];
    let mut previous_area = ring_area(sections[0].positions);
    let mut v = vec![0.0f64; rows];
    let mut base = 0;
    for (r, pair) in sections.windows(2).enumerate() {
        let [lo, hi] = [pair[0].positions, pair[1].positions];
        let area = ring_area(hi);
        if dot(previous_area, area) <= 0. {
            return Err(render_err(format!(
                "loft band {r}: folded or reversed winding, zero area or section turn of at least 90 degrees"
            )));
        }
        previous_area = area;
        let mut length = 0.;
        for i in 0..n {
            let j = (i + 1) % n;
            let invalid = || {
                render_err(format!(
                    "loft band {r} edge {i}: collapsed, folded or overflowing face"
                ))
            };
            let a = face(lo[i], lo[j], hi[i]).ok_or_else(invalid)?;
            let b = face(lo[j], hi[j], hi[i]).ok_or_else(invalid)?;
            if dot(a, b) < 0. {
                return Err(invalid());
            }
            let both = std::array::from_fn(|k| a[k] + b[k]);
            let (wa, wb) = (max_abs(a), max_abs(b));
            sums[base + i].add(a, wa);
            sums[base + j].add(both, wa + wb);
            sums[base + n + i].add(both, wa + wb);
            sums[base + n + j].add(b, wb);
            if opts.v_mode == LoftVMode::ArcLength {
                let edge = delta(hi[i], lo[i]);
                length += dot(edge, edge).sqrt();
            }
        }
        v[r + 1] = v[r]
            + match opts.v_mode {
                LoftVMode::Uniform => 1.,
                LoftVMode::ArcLength => length / n as f64,
            };
        base += n * (1 + usize::from(pair[1].hard_edge));
    }
    let mut mesh = MeshData {
        vertices: Vec::with_capacity(nv),
        indices: Vec::with_capacity(ni),
    };
    if let Some(src) = &mut sources {
        src.vertices.reserve_exact(nv);
    }
    let stride = n + 1;
    let mut normals = sums.chunks_exact(n);
    for (r, s) in sections.iter().enumerate() {
        let t = (v[r] / v[rows - 1]) as f32;
        for copy in 0..=usize::from(s.hard_edge) {
            if let Some(src) = &mut sources {
                let role = if !s.hard_edge {
                    LoftVertexRole::SideSmooth
                } else if copy == 0 {
                    LoftVertexRole::SideCreaseIn
                } else {
                    LoftVertexRole::SideCreaseOut
                };
                src.vertices.extend((0..=n).map(|i| LoftVertexSource {
                    section: r as u32,
                    spoke: Some((i % n) as u32),
                    seam_copy: i == n,
                    role,
                }));
            }
            let row = normals.next().expect("checked side row count");
            for i in 0..=n {
                let index = i % n;
                let p = s.positions[index];
                let normal = row[index].normal().ok_or_else(|| {
                    render_err(format!(
                        "loft section {r} point {index} has a zero normal or nearly cancelling faces"
                    ))
                })?;
                mesh.vertices.push(Vertex::new(
                    p.to_array(),
                    normal.map(|x| x as f32),
                    [i as f32 / n as f32, t],
                ));
            }
        }
        if r + 1 < rows {
            let first = mesh.vertices.len() - stride;
            for i in first..first + n {
                let a = i as u32;
                let b = a + stride as u32;
                mesh.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }
    if let Some(c) = start {
        c.append(&mut mesh, sections[0].positions, 0, sources.as_deref_mut());
    }
    if let Some(c) = end {
        c.append(
            &mut mesh,
            sections[rows - 1].positions,
            (rows - 1) as u32,
            sources,
        );
    }
    if opts.flip_winding {
        for tri in mesh.indices.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        for vert in &mut mesh.vertices {
            vert.normal = vert.normal.map(|x| c0(-x));
        }
    }
    debug_assert_eq!((mesh.vertices.len(), mesh.indices.len()), (nv, ni));
    mesh.validate("loft")?;
    Ok(mesh)
}

// ConvexFan caps emit a center and n rim vertices (n triangles).
// EarClip caps emit n rim vertices (n - 2 triangles, no synthetic center).
fn counts(
    rows: usize,
    n: usize,
    creases: usize,
    caps: usize,
    cap_mode: LoftCapMode,
) -> Result<(usize, usize), Error> {
    if caps > 0 && cap_mode == LoftCapMode::EarClip && n > MAX_EAR_CLIP_RING_POINTS {
        return Err(render_err(format!(
            "loft ear-clip cap has {n} points per ring, limit is {MAX_EAR_CLIP_RING_POINTS}"
        )));
    }
    let size = || {
        let side_v = n.checked_add(1)?.checked_mul(rows.checked_add(creases)?)?;
        let side_i = rows
            .checked_sub(1)?
            .checked_mul(2)?
            .checked_mul(n)?
            .checked_mul(3)?;
        let (cap_v, cap_i) = match cap_mode {
            LoftCapMode::ConvexFan => (
                n.checked_add(1)?.checked_mul(caps)?,
                caps.checked_mul(n)?.checked_mul(3)?,
            ),
            LoftCapMode::EarClip => (
                n.checked_mul(caps)?,
                caps.checked_mul(n.checked_sub(2)?)?.checked_mul(3)?,
            ),
        };
        Some((side_v.checked_add(cap_v)?, side_i.checked_add(cap_i)?))
    };
    let (nv, ni) = size().ok_or_else(|| render_err("loft size overflows address space"))?;
    if nv > MAX_VERTICES_PER_MESH
        || ni > MAX_INDICES_PER_MESH
        || nv > u32::MAX as usize
        || ni > u32::MAX as usize
    {
        return Err(render_err(format!(
            "loft needs {nv} vertices and {ni} indices, limits are {MAX_VERTICES_PER_MESH} and {MAX_INDICES_PER_MESH}"
        )));
    }
    Ok((nv, ni))
}

// Preserve the direction of very small or nearly cancelling areas without
// adding double-precision features to the shared vector dependency.
type Wide = [f64; 3];
type Pt2 = [f64; 2];

fn delta(b: Vec3, a: Vec3) -> Wide {
    std::array::from_fn(|k| f64::from(b[k]) - f64::from(a[k]))
}
fn cross([a, b, c]: Wide, [x, y, z]: Wide) -> Wide {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}
fn dot(a: Wide, b: Wide) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub2(b: Pt2, a: Pt2) -> Pt2 {
    [b[0] - a[0], b[1] - a[1]]
}
#[inline]
fn dot2(a: Pt2, b: Pt2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn cross2(a: Pt2, b: Pt2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
#[inline]
fn len2_sq(v: Pt2) -> f64 {
    dot2(v, v)
}
#[inline]
fn orient2d(a: Pt2, b: Pt2, c: Pt2) -> f64 {
    cross2(sub2(b, a), sub2(c, a))
}

fn point_on_segment2(p: Pt2, a: Pt2, b: Pt2) -> bool {
    let ab = sub2(b, a);
    let len_sq = len2_sq(ab);
    if len_sq == 0.0 {
        return len2_sq(sub2(p, a)) <= 1.0e-18;
    }
    let len = len_sq.sqrt();
    if orient2d(a, b, p).abs() > 1.0e-10 * len {
        return false;
    }
    let tol = 1.0e-10 * len_sq;
    dot2(sub2(p, a), ab) >= -tol && dot2(sub2(p, b), sub2(a, b)) >= -tol
}

fn segments_intersect_or_touch(a: Pt2, b: Pt2, c: Pt2, d: Pt2) -> bool {
    let max_span = dmath::max_f64(
        dmath::max_f64((b[0] - a[0]).abs(), (b[1] - a[1]).abs()),
        dmath::max_f64((d[0] - c[0]).abs(), (d[1] - c[1]).abs()),
    );
    // Conservative superset of `point_on_segment2`'s `1e-10 * len` tolerance (even at 45 deg,
    // `len <= sqrt(2) * max_span`, so `2.0e-10 * max_span > 1.0e-10 * len`).
    let pad = dmath::max_f64(2.5e-10, 2.0e-10 * max_span);
    let ab_min_x = dmath::min_f64(a[0], b[0]);
    let ab_max_x = dmath::max_f64(a[0], b[0]);
    let cd_min_x = dmath::min_f64(c[0], d[0]);
    let cd_max_x = dmath::max_f64(c[0], d[0]);
    if ab_max_x + pad < cd_min_x || cd_max_x + pad < ab_min_x {
        return false;
    }
    let ab_min_y = dmath::min_f64(a[1], b[1]);
    let ab_max_y = dmath::max_f64(a[1], b[1]);
    let cd_min_y = dmath::min_f64(c[1], d[1]);
    let cd_max_y = dmath::max_f64(c[1], d[1]);
    if ab_max_y + pad < cd_min_y || cd_max_y + pad < ab_min_y {
        return false;
    }
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    {
        return true;
    }
    point_on_segment2(c, a, b)
        || point_on_segment2(d, a, b)
        || point_on_segment2(a, c, d)
        || point_on_segment2(b, c, d)
}

// Newell area vector. Translate by the first vertex before taking crosses.
// Compare area vectors directly so concentric planar lips with zero travel
// have the same winding test as bands following a curved path.
fn ring_area(ring: &[Vec3]) -> Wide {
    let origin = ring[0];
    let mut area = [0.; 3];
    for pair in ring[1..].windows(2) {
        let f = cross(delta(pair[0], origin), delta(pair[1], origin));
        for k in 0..3 {
            area[k] += f[k];
        }
    }
    area
}

#[derive(Clone, Copy, Default)]
struct NormalSum {
    area: Wide,
    weight: f64,
}

impl NormalSum {
    fn add(&mut self, area: Wide, weight: f64) {
        for (sum, v) in self.area.iter_mut().zip(area) {
            *sum += v;
        }
        self.weight += weight;
    }

    fn normal(&self) -> Option<Wide> {
        // The inputs are f32. Do not amplify a roundoff-sized residual
        // from opposing faces. Both sides scale with squared length.
        if max_abs(self.area) <= 1.0e-6 * self.weight {
            return None;
        }
        unit(self.area)
    }
}

fn max_abs(p: Wide) -> f64 {
    let mut scale = 0.;
    for x in p {
        if x.abs() > scale {
            scale = x.abs();
        }
    }
    scale
}

fn unit(p: Wide) -> Option<Wide> {
    let scale = max_abs(p);
    if scale == 0. || !scale.is_finite() {
        return None;
    }
    let q = p.map(|x| x / scale);
    let length = dot(q, q).sqrt();
    Some(q.map(|x| x / length))
}

// Individual deltas and crosses must still fit the mesh's f32 range.
fn face(a: Vec3, b: Vec3, c: Vec3) -> Option<Wide> {
    if !(b - a).is_finite() || !(c - a).is_finite() || !(c - b).is_finite() {
        return None;
    }
    let normal = cross(delta(b, a), delta(c, a));
    (normal != [0.; 3] && normal.iter().all(|x| (*x as f32).is_finite())).then_some(normal)
}

enum Cap {
    ConvexFan {
        center: Vec3,
        normal: Wide,
        u: Wide,
        v: Wide,
        radius: f64,
    },
    EarClip {
        normal: Wide,
        uvs: Vec<[f32; 2]>,
        triangles: Vec<[u32; 3]>,
    },
}

fn build_cap(ring: &[Vec3], r: usize, mode: LoftCapMode) -> Result<Cap, Error> {
    match mode {
        LoftCapMode::ConvexFan => cap_convex_fan(ring, r),
        LoftCapMode::EarClip => cap_ear_clip(ring, r),
    }
}

fn cap_convex_fan(ring: &[Vec3], r: usize) -> Result<Cap, Error> {
    let n = ring.len();
    let center = Vec3::from_array(std::array::from_fn(|k| {
        (ring.iter().map(|p| f64::from(p[k])).sum::<f64>() / n as f64) as f32
    }));
    let invalid = || {
        render_err(format!(
            "loft cap at section {r} needs a non-degenerate convex fan"
        ))
    };
    let mut sum = [0.; 3];
    for i in 0..n {
        let f = face(center, ring[i], ring[(i + 1) % n]).ok_or_else(invalid)?;
        for k in 0..3 {
            sum[k] += f[k];
        }
    }
    let normal = unit(sum).ok_or_else(invalid)?;
    let radial = |i: usize| delta(ring[i % n], center);
    let v = unit(cross(normal, radial(0))).ok_or_else(invalid)?;
    let u = cross(v, normal);

    // Consistently oriented fans can still wind twice (a pentagram).
    // Count crossings of a half-line through the center in the cap plane.
    let mut turns = 0;
    let mut radius = 0.;
    for i in 0..n {
        let (a, b) = (radial(i), radial(i + 1));
        let edge = |j: usize| delta(ring[(j + 1) % n], ring[j % n]);
        if dot(cross(a, b), normal) <= 0. || dot(cross(edge(i), edge(i + 1)), normal) < 0. {
            return Err(invalid());
        }
        if dot(a, v) <= 0. && dot(b, v) > 0. {
            turns += 1;
        }
        let d = dot(a, a).sqrt();
        if d > radius {
            radius = d;
        }
    }
    if turns != 1 {
        return Err(invalid());
    }
    Ok(Cap::ConvexFan {
        center,
        normal,
        u,
        v,
        radius,
    })
}

fn eval_ear_score(
    v: usize,
    pts2: &[Pt2],
    prev: &[usize],
    next: &[usize],
    strict: bool,
) -> Option<f64> {
    let p = prev[v];
    let q = next[v];
    let a = pts2[p];
    let b = pts2[v];
    let c = pts2[q];
    let area2 = orient2d(a, b, c);
    let perim2 = len2_sq(sub2(b, a)) + len2_sq(sub2(c, b)) + len2_sq(sub2(a, c));
    if !perim2.is_finite() || perim2 <= 0.0 {
        return None;
    }
    if strict {
        if area2 <= 1.0e-12 * perim2 {
            return None;
        }
    } else if area2 <= 0.0 {
        return None;
    }

    let min_x = dmath::min_f64(a[0], dmath::min_f64(b[0], c[0]));
    let max_x = dmath::max_f64(a[0], dmath::max_f64(b[0], c[0]));
    let min_y = dmath::min_f64(a[1], dmath::min_f64(b[1], c[1]));
    let max_y = dmath::max_f64(a[1], dmath::max_f64(b[1], c[1]));
    let box_pad = if strict { 1.0e-11 } else { 0.0 };
    let tri_eps = if strict { -1.0e-12 * perim2 } else { 0.0 };

    let mut k = next[q];
    while k != p {
        let pt = pts2[k];
        if pt[0] >= min_x - box_pad
            && pt[0] <= max_x + box_pad
            && pt[1] >= min_y - box_pad
            && pt[1] <= max_y + box_pad
            && orient2d(a, b, pt) >= tri_eps
            && orient2d(b, c, pt) >= tri_eps
            && orient2d(c, a, pt) >= tri_eps
        {
            return None;
        }
        k = next[k];
    }
    Some(area2 / perim2)
}

fn cap_ear_clip(ring: &[Vec3], r: usize) -> Result<Cap, Error> {
    let n = ring.len();
    // Center and normalize in f64 relative to ring[0] so both large world translations and
    // wide dynamic scales (1e-40..1e16) remain well-conditioned.
    let rel: Vec<Wide> = ring.iter().map(|&p| delta(p, ring[0])).collect();
    let mut mean = [0.0f64; 3];
    for p in &rel {
        for k in 0..3 {
            mean[k] += p[k];
        }
    }
    let inv_n = 1.0 / (n as f64);
    for m in &mut mean {
        *m *= inv_n;
    }
    let centered: Vec<Wide> = rel
        .iter()
        .map(|p| [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]])
        .collect();
    let mut radius = 0.0f64;
    for c in &centered {
        let d = dot(*c, *c).sqrt();
        if d > radius {
            radius = d;
        }
    }
    if !radius.is_finite() || radius == 0.0 {
        return Err(render_err(format!(
            "loft cap at section {r}: degenerate perimeter (zero radius)"
        )));
    }
    let pts_norm: Vec<Wide> = centered.iter().map(|c| c.map(|x| x / radius)).collect();

    // Newell signed area normal on normalized points.
    let mut area_norm = [0.0f64; 3];
    let mut area_weight = 0.0f64;
    for i in 0..n {
        let c = cross(pts_norm[i], pts_norm[(i + 1) % n]);
        for k in 0..3 {
            area_norm[k] += c[k];
        }
        area_weight += dot(c, c).sqrt();
    }
    if !area_weight.is_finite() || area_weight == 0.0 || max_abs(area_norm) <= 1.0e-6 * area_weight
    {
        return Err(render_err(format!(
            "loft cap at section {r}: zero or cancelled signed area (degenerate or self-intersecting ring)"
        )));
    }
    let normal = unit(area_norm)
        .ok_or_else(|| render_err(format!("loft cap at section {r}: degenerate cap normal")))?;

    // Right-handed orthonormal basis `(u, v, normal)` (`u x v == +normal`), selecting the rim
    // vertex farthest from the normal axis so concave rings whose vertex 0 lies near the centroid
    // still produce a well-conditioned basis.
    let mut best_perp = [0.0f64; 3];
    let mut best_sq = 0.0f64;
    for &p in &pts_norm {
        let cand = cross(normal, p);
        let sq = dot(cand, cand);
        if sq > best_sq {
            best_sq = sq;
            best_perp = cand;
        }
    }
    let v_axis = unit(best_perp)
        .ok_or_else(|| render_err(format!("loft cap at section {r}: degenerate cap basis")))?;
    let u_axis = cross(v_axis, normal);

    // Project onto `(u_axis, v_axis)` and enforce strict planarity relative to cap radius.
    const MAX_PLANARITY_REL: f64 = 1.0e-3;
    let mut pts2 = Vec::with_capacity(n);
    let mut uvs = Vec::with_capacity(n);
    let mut max_z = 0.0f64;
    for &p in &pts_norm {
        let z = dot(p, normal).abs();
        if z > max_z {
            max_z = z;
        }
        let ux = dot(p, u_axis);
        let vy = dot(p, v_axis);
        pts2.push([ux, vy]);
        uvs.push([
            dmath::clamp((0.5 + 0.5 * ux) as f32, 0.0, 1.0),
            dmath::clamp((0.5 + 0.5 * vy) as f32, 0.0, 1.0),
        ]);
    }
    if !max_z.is_finite() || max_z > MAX_PLANARITY_REL {
        return Err(render_err(format!(
            "loft cap at section {r} is non-planar (relative deviation {max_z:.4} exceeds {MAX_PLANARITY_REL})"
        )));
    }

    // Validate simple polygon topology: no collapsed edges, duplicate/pinched vertices,
    // 180-degree folded spikes, or crossing/touching non-adjacent edges.
    for i in 0..n {
        for j in (i + 1)..n {
            if len2_sq(sub2(pts2[j], pts2[i])) <= 1.0e-18 {
                if j == i + 1 || (i == 0 && j == n - 1) {
                    let edge = if i == 0 && j == n - 1 { j } else { i };
                    return Err(render_err(format!(
                        "loft cap at section {r} edge {edge}: collapsed zero-length edge"
                    )));
                }
                return Err(render_err(format!(
                    "loft cap at section {r}: duplicate or pinched vertices {i} and {j}"
                )));
            }
        }
    }
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let next = (i + 1) % n;
        let e_prev = sub2(pts2[i], pts2[prev]);
        let e_next = sub2(pts2[next], pts2[i]);
        let lp = len2_sq(e_prev).sqrt();
        let ln = len2_sq(e_next).sqrt();
        if cross2(e_prev, e_next).abs() <= 1.0e-10 * lp * ln && dot2(e_prev, e_next) < 0.0 {
            return Err(render_err(format!(
                "loft cap at section {r} vertex {i}: folded 180-degree spike"
            )));
        }
    }
    for i in 0..n {
        let a = pts2[i];
        let b = pts2[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts2[j];
            let d = pts2[(j + 1) % n];
            if segments_intersect_or_touch(a, b, c, d) {
                return Err(render_err(format!(
                    "loft cap at section {r}: self-intersecting or touching edges {i} and {j}"
                )));
            }
        }
    }
    let mut signed_area2 = 0.0f64;
    for i in 0..n {
        signed_area2 += cross2(pts2[i], pts2[(i + 1) % n]);
    }
    if !signed_area2.is_finite() || signed_area2 <= 1.0e-10 {
        return Err(render_err(format!(
            "loft cap at section {r}: degenerate zero-area ring"
        )));
    }

    // Quality-guided deterministic ear-clipping over the cyclic doubly-linked ring.
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut alive = vec![true; n];
    let mut ear_score: Vec<Option<f64>> = (0..n)
        .map(|v| eval_ear_score(v, &pts2, &prev, &next, true))
        .collect();
    let mut rem_count = n;
    let mut strict_mode = true;
    let mut triangles = Vec::with_capacity(n - 2);
    let mut tri_area2 = 0.0f64;

    let pick_best =
        |alive: &[bool], scores: &[Option<f64>], rem: usize, prev: &[usize], next: &[usize]| {
            let mut best: Option<(usize, f64)> = None;
            for (v, (&is_alive, &score)) in alive.iter().zip(scores).enumerate() {
                if is_alive && let Some(mut q) = score {
                    if rem == 4 {
                        let p = prev[v];
                        let nq = next[v];
                        let opp = next[nq];
                        let rem_area2 = orient2d(pts2[p], pts2[nq], pts2[opp]);
                        let rem_perim2 = len2_sq(sub2(pts2[nq], pts2[p]))
                            + len2_sq(sub2(pts2[opp], pts2[nq]))
                            + len2_sq(sub2(pts2[p], pts2[opp]));
                        if rem_area2 <= 0.0 || !rem_perim2.is_finite() || rem_perim2 <= 0.0 {
                            continue;
                        }
                        q = dmath::min_f64(q, rem_area2 / rem_perim2);
                    }
                    if best.is_none_or(|(_, bq)| q > bq) {
                        best = Some((v, q));
                    }
                }
            }
            best.map(|(v, _)| v)
        };

    while rem_count > 3 {
        let mut chosen = pick_best(&alive, &ear_score, rem_count, &prev, &next);
        if chosen.is_none() && rem_count < n {
            // Refresh cached ears (previously blocked ears may now be unblocked after clipping).
            for v in 0..n {
                if alive[v] {
                    ear_score[v] = eval_ear_score(v, &pts2, &prev, &next, strict_mode);
                }
            }
            chosen = pick_best(&alive, &ear_score, rem_count, &prev, &next);
        }
        if chosen.is_none() && strict_mode {
            // Exact zero-tolerance fallback for hairline near-collinear simple rings.
            strict_mode = false;
            for v in 0..n {
                if alive[v] {
                    ear_score[v] = eval_ear_score(v, &pts2, &prev, &next, false);
                }
            }
            chosen = pick_best(&alive, &ear_score, rem_count, &prev, &next);
        }
        let Some(v) = chosen else {
            return Err(render_err(format!(
                "loft cap at section {r}: could not triangulate simple planar ring"
            )));
        };
        let p = prev[v];
        let q = next[v];
        triangles.push([p as u32, v as u32, q as u32]);
        tri_area2 += orient2d(pts2[p], pts2[v], pts2[q]);
        alive[v] = false;
        ear_score[v] = None;
        next[p] = q;
        prev[q] = p;
        rem_count -= 1;
        ear_score[p] = eval_ear_score(p, &pts2, &prev, &next, strict_mode);
        ear_score[q] = eval_ear_score(q, &pts2, &prev, &next, strict_mode);
    }

    let first = alive
        .iter()
        .position(|&a| a)
        .ok_or_else(|| render_err(format!("loft cap at section {r}: missing final triangle")))?;
    let second = next[first];
    let third = next[second];
    let last_area2 = orient2d(pts2[first], pts2[second], pts2[third]);
    if last_area2 <= 0.0 {
        return Err(render_err(format!(
            "loft cap at section {r}: degenerate final cap triangle"
        )));
    }
    triangles.push([first as u32, second as u32, third as u32]);
    tri_area2 += last_area2;

    if triangles.len() != n - 2 || (tri_area2 - signed_area2).abs() > 1.0e-5 * signed_area2 {
        return Err(render_err(format!(
            "loft cap at section {r}: cap triangulation area mismatch (non-simple ring)"
        )));
    }

    // Verify every emitted cap triangle's true 3D unit normal agrees with the flat cap normal
    // whenever its out-of-plane span exceeds the directional f32 quantization floor, so localized
    // out-of-plane teeth or high-aspect twisted flaps cannot slip past global `max_z` without
    // falsely rejecting valid f32-rounded tilted high-N rings.
    const MIN_TRI_NORMAL_DOT: f64 = 0.999;
    let f32_eps = f64::from(f32::EPSILON);
    let f32_subnormal_ulp = f64::from(f32::from_bits(1));
    let mut max_plane_err = 0.0f64;
    for p in ring {
        let mut err = 0.0f64;
        for k in 0..3 {
            let ulp = dmath::max_f64(f64::from(p[k]).abs() * f32_eps, f32_subnormal_ulp);
            err += 0.5 * ulp * normal[k].abs();
        }
        if err > max_plane_err {
            max_plane_err = err;
        }
    }
    let plane_noise_eps = 4.0 * max_plane_err / radius;
    for &[a, b, c] in &triangles {
        let pa = pts_norm[a as usize];
        let pb = pts_norm[b as usize];
        let pc = pts_norm[c as usize];
        let za = dot(pa, normal);
        let zb = dot(pb, normal);
        let zc = dot(pc, normal);
        let dz_span =
            dmath::max_f64(za, dmath::max_f64(zb, zc)) - dmath::min_f64(za, dmath::min_f64(zb, zc));
        if dz_span <= plane_noise_eps {
            continue;
        }
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let tri_n = unit(cross(e1, e2)).ok_or_else(|| {
            render_err(format!(
                "loft cap at section {r}: degenerate 3D cap triangle ({a}, {b}, {c})"
            ))
        })?;
        let align = dot(tri_n, normal);
        if !align.is_finite() || align < MIN_TRI_NORMAL_DOT {
            return Err(render_err(format!(
                "loft cap at section {r} is non-planar (triangle ({a}, {b}, {c}) normal alignment {align:.4} below {MIN_TRI_NORMAL_DOT})"
            )));
        }
    }

    Ok(Cap::EarClip {
        normal,
        uvs,
        triangles,
    })
}

impl Cap {
    fn append(
        &self,
        mesh: &mut MeshData,
        ring: &[Vec3],
        section: u32,
        sources: Option<&mut LoftProvenance>,
    ) {
        let start = section == 0;
        let (center_role, rim_role) = if start {
            (LoftVertexRole::CapStartCenter, LoftVertexRole::CapStartRim)
        } else {
            (LoftVertexRole::CapEndCenter, LoftVertexRole::CapEndRim)
        };
        match self {
            Cap::ConvexFan {
                center,
                normal,
                u,
                v,
                radius,
            } => {
                if let Some(src) = sources {
                    src.vertices.push(LoftVertexSource {
                        section,
                        spoke: None,
                        seam_copy: false,
                        role: center_role,
                    });
                    src.vertices
                        .extend((0..ring.len()).map(|i| LoftVertexSource {
                            section,
                            spoke: Some(i as u32),
                            seam_copy: false,
                            role: rim_role,
                        }));
                }
                let normal = normal.map(|x| if start { -x as f32 } else { x as f32 });
                let base = mesh.vertices.len() as u32;
                mesh.vertices
                    .push(Vertex::new(center.to_array(), normal, [0.5, 0.5]));
                for (i, p) in ring.iter().enumerate() {
                    let d = delta(*p, *center).map(|x| x / (2. * *radius));
                    let uv = [*u, *v].map(|axis| dmath::clamp((0.5 + dot(d, axis)) as f32, 0., 1.));
                    mesh.vertices.push(Vertex::new(p.to_array(), normal, uv));
                    let a = base + 1 + i as u32;
                    let b = base + 1 + ((i + 1) % ring.len()) as u32;
                    mesh.indices
                        .extend(if start { [base, b, a] } else { [base, a, b] });
                }
            }
            Cap::EarClip {
                normal,
                uvs,
                triangles,
            } => {
                if let Some(src) = sources {
                    src.vertices
                        .extend((0..ring.len()).map(|i| LoftVertexSource {
                            section,
                            spoke: Some(i as u32),
                            seam_copy: false,
                            role: rim_role,
                        }));
                }
                let normal = normal.map(|x| if start { -x as f32 } else { x as f32 });
                let base = mesh.vertices.len() as u32;
                for (p, &uv) in ring.iter().zip(uvs) {
                    mesh.vertices.push(Vertex::new(p.to_array(), normal, uv));
                }
                for &[a, b, c] in triangles {
                    let (ia, ib, ic) = (base + a, base + b, base + c);
                    mesh.indices
                        .extend(if start { [ia, ic, ib] } else { [ia, ib, ic] });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
