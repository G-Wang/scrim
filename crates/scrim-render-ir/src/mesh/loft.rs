//! Skin ordered perimeter samples. No profile resampling or topology inference.
use super::*;

/// Texture coordinates along the sequence of rings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoftVMode {
    /// Equal intervals, including for unevenly spaced rings.
    #[default]
    Uniform,
    /// Normalize the accumulated mean distance between corresponding samples on adjacent rings.
    ArcLength,
}

/// Optional closed ends, orientation and texture spacing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoftOptions {
    pub cap_start: bool,
    pub cap_end: bool,
    /// Reverse every triangle and normal while preserving vertex/UV order.
    pub flip_winding: bool,
    pub v_mode: LoftVMode,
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
/// separate flat-shaded centroid fans in start, end order. Use convex planar
/// ends for caps. We check their projection along the area normal. Uncapped
/// profiles may be concave. Keep winding consistent. Area normals on successive
/// rings must turn **less than 90°**. Add intermediate sections on tight bends.
/// A right angle between the two triangles of a side quad is allowed. Greater
/// folds across that diagonal are rejected. Other intersections, including
/// twists and intersections between distant bands, are unchecked.
///
/// Returns `E-RENDER` on invalid counts, creases, coordinates, degenerate
/// geometry, invalid cap fans or an over-budget mesh.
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
    let (nv, ni) = counts(rows, n, creases, caps)?;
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
        .then(|| cap(sections[0].positions, 0))
        .transpose()?;
    let end = opts
        .cap_end
        .then(|| cap(sections[rows - 1].positions, rows - 1))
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
                let normal=row[index].normal().ok_or_else(||render_err(format!(
                    "loft section {r} point {index} has a zero normal or nearly cancelling faces"
                )))?;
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

// Each cap contains a center and n perimeter samples. No UV seam on a cap.
fn counts(rows: usize, n: usize, creases: usize, caps: usize) -> Result<(usize, usize), Error> {
    let size = || {
        let nv = n
            .checked_add(1)?
            .checked_mul(rows.checked_add(creases)?.checked_add(caps)?)?;
        let ni = rows
            .checked_sub(1)?
            .checked_mul(2)?
            .checked_add(caps)?
            .checked_mul(n)?
            .checked_mul(3)?;
        Some((nv, ni))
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

fn delta(b: Vec3, a: Vec3) -> Wide {
    std::array::from_fn(|k| f64::from(b[k]) - f64::from(a[k]))
}
fn cross([a, b, c]: Wide, [x, y, z]: Wide) -> Wide {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}
fn dot(a: Wide, b: Wide) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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

struct Cap {
    center: Vec3,
    normal: Wide,
    u: Wide,
    v: Wide,
    radius: f64,
}

fn cap(ring: &[Vec3], r: usize) -> Result<Cap, Error> {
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
    Ok(Cap {
        center,
        normal,
        u,
        v,
        radius,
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
        if let Some(src) = sources {
            let (center, rim) = if start {
                (LoftVertexRole::CapStartCenter, LoftVertexRole::CapStartRim)
            } else {
                (LoftVertexRole::CapEndCenter, LoftVertexRole::CapEndRim)
            };
            src.vertices.push(LoftVertexSource {
                section,
                spoke: None,
                seam_copy: false,
                role: center,
            });
            src.vertices
                .extend((0..ring.len()).map(|i| LoftVertexSource {
                    section,
                    spoke: Some(i as u32),
                    seam_copy: false,
                    role: rim,
                }));
        }
        let normal = self
            .normal
            .map(|x| if start { -x as f32 } else { x as f32 });
        let base = mesh.vertices.len() as u32;
        mesh.vertices
            .push(Vertex::new(self.center.to_array(), normal, [0.5, 0.5]));
        for (i, p) in ring.iter().enumerate() {
            let d = delta(*p, self.center).map(|x| x / (2. * self.radius));
            let uv = [self.u, self.v].map(|axis| dmath::clamp((0.5 + dot(d, axis)) as f32, 0., 1.));
            mesh.vertices.push(Vertex::new(p.to_array(), normal, uv));
            let a = base + 1 + i as u32;
            let b = base + 1 + ((i + 1) % ring.len()) as u32;
            mesh.indices
                .extend(if start { [base, b, a] } else { [base, a, b] });
        }
    }
}

#[cfg(test)]
mod tests;
