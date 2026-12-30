//! Clean-room deterministic 3D navigation mesh representation, geometry helpers,
//! spatial acceleration grid, and DoS-safe canonical binary snapshot codec.

use std::collections::BTreeMap;

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::Vec3;

use crate::nav_err;
use crate::query::{orient2d_sign, tri_area_xz_exact_f64};
use crate::types::{MAX_NAV_COORD, vec3_in_range};

/// Maximum vertices allowed on a single convex navigation polygon.
pub const MAX_POLY_VERTS: usize = 16;

/// Hard upper bound on vertices per [`NavMesh`] (DoS-safe decode & build limit).
pub const MAX_MESH_VERTICES: usize = 524_288;

/// Hard upper bound on polygons per [`NavMesh`] (DoS-safe decode & build limit).
pub const MAX_MESH_POLYS: usize = 131_072;

/// Maximum 2D spatial grid cells used to accelerate polygon lookup.
const MAX_GRID_CELLS: usize = 65_536;

/// Minimum allowed traversal cost multiplier on a polygon.
pub const MIN_COST_MUL: f32 = 0.01;

/// Maximum allowed traversal cost multiplier on a polygon.
pub const MAX_COST_MUL: f32 = 1000.0;

const NAVMESH_MAGIC: [u8; 4] = *b"SNVM";
const NAVMESH_FORMAT_VERSION: u32 = 1;

/// Input descriptor for building a [`NavMesh`] directly from convex polygons.
#[derive(Clone, Debug, PartialEq)]
pub struct PolyInput {
    /// Vertex indices into the mesh vertex buffer (`3..=MAX_POLY_VERTS`, CCW when viewed from `+Y`).
    pub verts: Vec<u32>,
    /// Walkable area bitmask (must be non-zero; default `1`).
    pub area_mask: u32,
    /// Traversal cost multiplier in `[0.01, 1000.0]` (`1.0` = neutral, `< 1.0` = fast road, `> 1.0` = slow mud).
    pub cost_mul: f32,
}

impl PolyInput {
    /// Creates a default walkable polygon (`area_mask = 1`, `cost_mul = 1.0`).
    pub fn new(verts: Vec<u32>) -> Self {
        Self {
            verts,
            area_mask: 1,
            cost_mul: 1.0,
        }
    }

    /// Builder setting `area_mask` and `cost_mul`.
    pub fn with_area(mut self, area_mask: u32, cost_mul: f32) -> Self {
        self.area_mask = area_mask;
        self.cost_mul = cost_mul;
        self
    }
}

/// A validated convex 3D navigation polygon with symmetric edge-portal adjacency.
///
/// Winding convention: vertices are ordered **counter-clockwise when viewed from `+Y`**
/// (`tri_area_xz(v0, v1, v2) > 0`, where `((v1 - v0) × (v2 - v0)).y > 0`).
/// Crossing edge `i` (`verts[i] -> verts[(i + 1) % n]`) outward into `neighbors[i]` places
/// `verts[(i + 1) % n]` on the **left** and `verts[i]` on the **right**.
#[derive(Clone, Debug, PartialEq)]
pub struct NavPoly {
    /// Polygon vertex indices (`3..=MAX_POLY_VERTS`).
    pub verts: Vec<u32>,
    /// Adjacent polygon index across edge `(verts[i], verts[(i + 1) % len])`, or `None` if boundary wall.
    pub neighbors: Vec<Option<u32>>,
    /// Arithmetic centroid of the polygon vertices.
    pub center: Vec3,
    /// Unit upward-pointing surface normal (`normal.y > 0`).
    pub normal: Vec3,
    /// World-space AABB minimum.
    pub aabb_min: Vec3,
    /// World-space AABB maximum.
    pub aabb_max: Vec3,
    /// Walkable area bitmask (`!= 0`).
    pub area_mask: u32,
    /// Traversal cost multiplier (`[0.01, 1000.0]`).
    pub cost_mul: f32,
}

/// A snapped point located on a specific [`NavMesh`] polygon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavPoint {
    /// World-space position resting on polygon `poly`.
    pub pos: Vec3,
    /// Polygon index inside [`NavMesh::polys`].
    pub poly: u32,
    /// Squared 3D Euclidean distance (`m^2`) from the query point to `pos`.
    pub dist_sq: f32,
}

/// Maximum grid cells any single polygon may populate before routing into `overflow`.
/// Bounds total grid reference memory to `O(polys.len())` regardless of polygon overlap.
const MAX_CELLS_PER_POLY: usize = 16;

/// Deterministic uniform 2D XZ acceleration grid over [`NavMesh`] polygons.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpatialGrid2D {
    pub origin_x: f32,
    pub origin_z: f32,
    pub inv_cell: f32,
    pub nx: usize,
    pub nz: usize,
    pub cells: Vec<Vec<u32>>,
    /// Large polygons spanning more than `MAX_CELLS_PER_POLY` cells (stored once each).
    pub overflow: Vec<u32>,
}

impl SpatialGrid2D {
    fn empty() -> Self {
        Self {
            origin_x: 0.0,
            origin_z: 0.0,
            inv_cell: 1.0,
            nx: 0,
            nz: 0,
            cells: Vec::new(),
            overflow: Vec::new(),
        }
    }

    fn build(polys: &[NavPoly], min_x: f32, min_z: f32, max_x: f32, max_z: f32) -> Self {
        if polys.is_empty() {
            return Self::empty();
        }
        let span_x = dmath::max(max_x - min_x, 1.0);
        let span_z = dmath::max(max_z - min_z, 1.0);
        let max_span = dmath::max(span_x, span_z);

        // Choose a deterministic cell size from mean poly footprint (capped at world span,
        // NOT an arbitrary small constant) and widen if needed so `nx * nz <= MAX_GRID_CELLS`.
        let mut avg_extent = 0.0_f64;
        for p in polys {
            let ex = p.aabb_max.x - p.aabb_min.x;
            let ez = p.aabb_max.z - p.aabb_min.z;
            avg_extent += f64::from(dmath::max(ex, ez));
        }
        let avg = (avg_extent / (polys.len() as f64)) as f32;
        let mut cell = dmath::clamp(avg * 1.5, 1.0, max_span);

        let area = f64::from(span_x) * f64::from(span_z);
        let min_cell_for_cap = (area / (MAX_GRID_CELLS as f64)).sqrt() as f32;
        if min_cell_for_cap.is_finite() && min_cell_for_cap > cell {
            cell = min_cell_for_cap * 1.05;
        }
        let mut nx = ((span_x / cell).ceil() as usize).max(1);
        let mut nz = ((span_z / cell).ceil() as usize).max(1);
        while nx.saturating_mul(nz) > MAX_GRID_CELLS {
            cell *= 1.5;
            nx = ((span_x / cell).ceil() as usize).max(1);
            nz = ((span_z / cell).ceil() as usize).max(1);
        }
        let inv_cell = 1.0 / cell;
        let mut cells = vec![Vec::new(); nx * nz];
        let mut overflow = Vec::new();

        for (pi, p) in polys.iter().enumerate() {
            let x0 = (((p.aabb_min.x - min_x) * inv_cell).floor() as isize)
                .clamp(0, (nx - 1) as isize) as usize;
            let x1 = (((p.aabb_max.x - min_x) * inv_cell).floor() as isize)
                .clamp(0, (nx - 1) as isize) as usize;
            let z0 = (((p.aabb_min.z - min_z) * inv_cell).floor() as isize)
                .clamp(0, (nz - 1) as isize) as usize;
            let z1 = (((p.aabb_max.z - min_z) * inv_cell).floor() as isize)
                .clamp(0, (nz - 1) as isize) as usize;
            let covered = (x1 - x0 + 1).saturating_mul(z1 - z0 + 1);
            if covered > MAX_CELLS_PER_POLY {
                overflow.push(pi as u32);
                continue;
            }
            for iz in z0..=z1 {
                let row = iz * nx;
                for ix in x0..=x1 {
                    cells[row + ix].push(pi as u32);
                }
            }
        }

        Self {
            origin_x: min_x,
            origin_z: min_z,
            inv_cell,
            nx,
            nz,
            cells,
            overflow,
        }
    }

    /// Collects sorted, deduplicated polygon indices overlapping the XZ box `[min_x..=max_x] × [min_z..=max_z]`.
    pub(crate) fn query_aabb_xz(
        &self,
        polys: &[NavPoly],
        min_x: f32,
        min_z: f32,
        max_x: f32,
        max_z: f32,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if self.nx == 0 || self.nz == 0 {
            return;
        }
        let x0 = (((min_x - self.origin_x) * self.inv_cell).floor() as isize)
            .clamp(0, (self.nx - 1) as isize) as usize;
        let x1 = (((max_x - self.origin_x) * self.inv_cell).floor() as isize)
            .clamp(0, (self.nx - 1) as isize) as usize;
        let z0 = (((min_z - self.origin_z) * self.inv_cell).floor() as isize)
            .clamp(0, (self.nz - 1) as isize) as usize;
        let z1 = (((max_z - self.origin_z) * self.inv_cell).floor() as isize)
            .clamp(0, (self.nz - 1) as isize) as usize;

        for iz in z0..=z1 {
            let row = iz * self.nx;
            for ix in x0..=x1 {
                out.extend_from_slice(&self.cells[row + ix]);
            }
        }
        for &pi in &self.overflow {
            let p = &polys[pi as usize];
            if p.aabb_max.x >= min_x
                && p.aabb_min.x <= max_x
                && p.aabb_max.z >= min_z
                && p.aabb_min.z <= max_z
            {
                out.push(pi);
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// Deterministic, snapshot-serializable 3D navigation mesh stored in Scrim's
/// opaque `"nav::mesh"` store.
#[derive(Clone, Debug, PartialEq)]
pub struct NavMesh {
    vertices: Vec<Vec3>,
    polys: Vec<NavPoly>,
    version: u64,
    min_cost_mul: f32,
    bounds_min: Vec3,
    bounds_max: Vec3,
    grid: SpatialGrid2D,
}

impl NavMesh {
    /// Creates an empty navigation mesh (`version == 0`).
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            polys: Vec::new(),
            version: 0,
            min_cost_mul: 1.0,
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            grid: SpatialGrid2D::empty(),
        }
    }

    /// Returns `true` if the mesh contains no walkable polygons.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.polys.is_empty()
    }

    /// Monotonic version counter incremented whenever the mesh is replaced or updated.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Read-only slice of 3D world vertices.
    #[inline]
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    /// Read-only slice of validated convex polygons.
    #[inline]
    pub fn polys(&self) -> &[NavPoly] {
        &self.polys
    }

    /// Minimum `cost_mul` across all polygons (used to guarantee an admissible A* heuristic).
    #[inline]
    pub fn min_cost_mul(&self) -> f32 {
        self.min_cost_mul
    }

    /// World-space bounding box `(min, max)` of all polygons (or `(ZERO, ZERO)` if empty).
    #[inline]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.bounds_min, self.bounds_max)
    }

    /// Replaces this mesh's contents with `other` while ensuring `version` strictly changes
    /// from `self.version` (wrapping cleanly past `u64::MAX`) so active [`NavAgent`](crate::NavAgent)s
    /// automatically replan.
    pub fn replace(&mut self, mut other: NavMesh) {
        let next_ver = if self.version == u64::MAX {
            if other.version != 0 && other.version != u64::MAX {
                other.version
            } else {
                1
            }
        } else {
            (self.version + 1).max(other.version)
        };
        other.version = next_ver;
        *self = other;
    }

    /// Sets an explicit mesh version (useful when constructing standalone meshes outside `World`).
    pub fn with_version(mut self, version: u64) -> Self {
        self.version = version;
        self
    }

    pub(crate) fn grid(&self) -> &SpatialGrid2D {
        &self.grid
    }

    /// Builds a validated [`NavMesh`] from 3D triangle index triples, automatically orienting
    /// each walkable triangle CCW when viewed from `+Y` and stitching shared edges.
    pub fn from_triangles(vertices: Vec<Vec3>, triangles: &[[u32; 3]]) -> Result<Self, Error> {
        if triangles.len() > MAX_MESH_POLYS {
            return Err(nav_err(format!(
                "NavMesh::from_triangles polygon count {} exceeds maximum {MAX_MESH_POLYS}",
                triangles.len()
            )));
        }
        let mut inputs = Vec::with_capacity(triangles.len());
        for (ti, &[a, b, c]) in triangles.iter().enumerate() {
            let va = *vertices.get(a as usize).ok_or_else(|| {
                nav_err(format!(
                    "NavMesh::from_triangles: triangle[{ti}] vertex index {a} out of bounds (len={})",
                    vertices.len()
                ))
            })?;
            let vb = *vertices.get(b as usize).ok_or_else(|| {
                nav_err(format!(
                    "NavMesh::from_triangles: triangle[{ti}] vertex index {b} out of bounds (len={})",
                    vertices.len()
                ))
            })?;
            let vc = *vertices.get(c as usize).ok_or_else(|| {
                nav_err(format!(
                    "NavMesh::from_triangles: triangle[{ti}] vertex index {c} out of bounds (len={})",
                    vertices.len()
                ))
            })?;
            let area = tri_area_xz(va, vb, vc);
            if area >= 0.0 {
                inputs.push(PolyInput::new(vec![a, b, c]));
            } else {
                inputs.push(PolyInput::new(vec![a, c, b]));
            }
        }
        Self::from_polys(vertices, &inputs)
    }
}

/// Internal polygon specification with pre-linked neighbor lists (used by `NavMeshBuilder`).
pub(crate) struct RawPolySpec {
    pub verts: Vec<u32>,
    pub neighbors: Vec<Option<u32>>,
    pub area_mask: u32,
    pub cost_mul: f32,
}

type EdgeUses = Vec<(u32, usize, bool)>;

impl NavMesh {
    /// Builds a validated [`NavMesh`] from convex CCW polygons, automatically stitching
    /// reciprocal opposite directed edges `(u, v) <-> (v, u)`.
    pub fn from_polys(mut vertices: Vec<Vec3>, poly_inputs: &[PolyInput]) -> Result<Self, Error> {
        validate_and_canonicalize_vertices(&mut vertices)?;
        if poly_inputs.len() > MAX_MESH_POLYS {
            return Err(nav_err(format!(
                "NavMesh polygon count {} exceeds maximum {MAX_MESH_POLYS}",
                poly_inputs.len()
            )));
        }

        let mut polys = Vec::with_capacity(poly_inputs.len());
        // Key by unordered vertex pair `(min, max)` -> list of `(poly_idx, edge_idx, dir_from_min)`.
        let mut edge_map: BTreeMap<(u32, u32), EdgeUses> = BTreeMap::new();

        for (pi, input) in poly_inputs.iter().enumerate() {
            let neighbors = vec![None; input.verts.len()];
            let poly = build_validated_poly(
                pi,
                &vertices,
                input.verts.clone(),
                neighbors,
                input.area_mask,
                input.cost_mul,
            )?;
            let n = poly.verts.len();
            for ei in 0..n {
                let u = poly.verts[ei];
                let v = poly.verts[(ei + 1) % n];
                let (key, forward) = if u < v {
                    ((u, v), true)
                } else {
                    ((v, u), false)
                };
                edge_map
                    .entry(key)
                    .or_default()
                    .push((pi as u32, ei, forward));
            }
            polys.push(poly);
        }

        // Stitch unique opposite edge pairs deterministically (skipping non-manifold >2 edges).
        for edges in edge_map.values() {
            if edges.len() == 2 {
                let (pa, ea, fa) = edges[0];
                let (pb, eb, fb) = edges[1];
                if pa != pb && fa != fb {
                    polys[pa as usize].neighbors[ea] = Some(pb);
                    polys[pb as usize].neighbors[eb] = Some(pa);
                }
            }
        }

        Self::finalize(vertices, polys, 1)
    }

    /// Builds a validated [`NavMesh`] with explicit pre-linked neighbor lists (used by
    /// [`NavMeshBuilder`](crate::NavMeshBuilder) for stepped/multi-level portals).
    pub(crate) fn from_raw_parts(
        mut vertices: Vec<Vec3>,
        raw_polys: Vec<RawPolySpec>,
        version: u64,
    ) -> Result<Self, Error> {
        validate_and_canonicalize_vertices(&mut vertices)?;
        if raw_polys.len() > MAX_MESH_POLYS {
            return Err(nav_err(format!(
                "NavMesh polygon count {} exceeds maximum {MAX_MESH_POLYS}",
                raw_polys.len()
            )));
        }
        let mut polys = Vec::with_capacity(raw_polys.len());
        for (pi, spec) in raw_polys.into_iter().enumerate() {
            if spec.neighbors.len() != spec.verts.len() {
                return Err(nav_err(format!(
                    "NavMesh poly[{pi}] neighbors len {} != verts len {}",
                    spec.neighbors.len(),
                    spec.verts.len()
                )));
            }
            polys.push(build_validated_poly(
                pi,
                &vertices,
                spec.verts,
                spec.neighbors,
                spec.area_mask,
                spec.cost_mul,
            )?);
        }
        validate_neighbor_symmetry(&vertices, &polys, false)?;
        Self::finalize(vertices, polys, version)
    }

    fn finalize(vertices: Vec<Vec3>, polys: Vec<NavPoly>, version: u64) -> Result<Self, Error> {
        if polys.is_empty() {
            return Ok(Self {
                vertices: Vec::new(),
                polys,
                version,
                min_cost_mul: 1.0,
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ZERO,
                grid: SpatialGrid2D::empty(),
            });
        }
        let mut bmin = polys[0].aabb_min;
        let mut bmax = polys[0].aabb_max;
        let mut min_cost = polys[0].cost_mul;
        for p in &polys[1..] {
            bmin = Vec3::new(
                dmath::min(bmin.x, p.aabb_min.x),
                dmath::min(bmin.y, p.aabb_min.y),
                dmath::min(bmin.z, p.aabb_min.z),
            );
            bmax = Vec3::new(
                dmath::max(bmax.x, p.aabb_max.x),
                dmath::max(bmax.y, p.aabb_max.y),
                dmath::max(bmax.z, p.aabb_max.z),
            );
            min_cost = dmath::min(min_cost, p.cost_mul);
        }
        let grid = SpatialGrid2D::build(&polys, bmin.x, bmin.z, bmax.x, bmax.z);
        Ok(Self {
            vertices,
            polys,
            version,
            min_cost_mul: min_cost,
            bounds_min: bmin,
            bounds_max: bmax,
            grid,
        })
    }

    /// Encodes the [`NavMesh`] into a canonical, cross-architecture little-endian binary snapshot.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.vertices.len() * 12 + self.polys.len() * 44);
        out.extend_from_slice(&NAVMESH_MAGIC);
        out.extend_from_slice(&NAVMESH_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.polys.len() as u32).to_le_bytes());

        for v in &self.vertices {
            out.extend_from_slice(&canonical_f32_bits(v.x).to_le_bytes());
            out.extend_from_slice(&canonical_f32_bits(v.y).to_le_bytes());
            out.extend_from_slice(&canonical_f32_bits(v.z).to_le_bytes());
        }
        for p in &self.polys {
            out.push(p.verts.len() as u8);
            for &vi in &p.verts {
                out.extend_from_slice(&vi.to_le_bytes());
            }
            for &nb in &p.neighbors {
                let encoded = nb.unwrap_or(u32::MAX);
                out.extend_from_slice(&encoded.to_le_bytes());
            }
            out.extend_from_slice(&p.area_mask.to_le_bytes());
            out.extend_from_slice(&canonical_f32_bits(p.cost_mul).to_le_bytes());
        }
        out
    }

    /// Decodes a [`NavMesh`] from canonical binary snapshot bytes, enforcing strict
    /// bounds, DoS-safe pre-allocation checks, geometric validity, and neighbor symmetry.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut cur = bytes;
        let magic = take_bytes(&mut cur, 4)?;
        if magic != NAVMESH_MAGIC {
            return Err(Error::snapshot(format!(
                "NavMesh snapshot invalid magic {magic:?}, expected {NAVMESH_MAGIC:?}"
            )));
        }
        let fmt_ver = take_u32(&mut cur)?;
        if fmt_ver != NAVMESH_FORMAT_VERSION {
            return Err(Error::snapshot(format!(
                "NavMesh snapshot unsupported format version {fmt_ver}, expected {NAVMESH_FORMAT_VERSION}"
            )));
        }
        let version = take_u64(&mut cur)?;
        let vert_count = take_u32(&mut cur)? as usize;
        let poly_count = take_u32(&mut cur)? as usize;

        if vert_count > MAX_MESH_VERTICES {
            return Err(Error::snapshot(format!(
                "NavMesh snapshot vertex count {vert_count} exceeds maximum {MAX_MESH_VERTICES}"
            )));
        }
        if poly_count > MAX_MESH_POLYS {
            return Err(Error::snapshot(format!(
                "NavMesh snapshot polygon count {poly_count} exceeds maximum {MAX_MESH_POLYS}"
            )));
        }

        // Pre-validate minimum remaining payload bytes BEFORE allocating any Vec.
        let min_vert_bytes = vert_count
            .checked_mul(12)
            .ok_or_else(|| Error::snapshot("NavMesh snapshot vertex byte size overflow"))?;
        // Each polygon needs at least 1 (n) + 3*4 (verts) + 3*4 (neighbors) + 4 (area) + 4 (cost) = 33 bytes.
        let min_poly_bytes = poly_count
            .checked_mul(33)
            .ok_or_else(|| Error::snapshot("NavMesh snapshot polygon byte size overflow"))?;
        let min_total = min_vert_bytes
            .checked_add(min_poly_bytes)
            .ok_or_else(|| Error::snapshot("NavMesh snapshot total byte size overflow"))?;
        if cur.len() < min_total {
            return Err(Error::snapshot(format!(
                "NavMesh snapshot truncated: {} bytes remaining, need at least {min_total}",
                cur.len()
            )));
        }

        let mut vertices = Vec::with_capacity(vert_count);
        for vi in 0..vert_count {
            let x = take_f32(&mut cur)?;
            let y = take_f32(&mut cur)?;
            let z = take_f32(&mut cur)?;
            let v = Vec3::new(x, y, z);
            if !vec3_in_range(v, -MAX_NAV_COORD, MAX_NAV_COORD) {
                return Err(Error::snapshot(format!(
                    "NavMesh snapshot vertex[{vi}]={v:?} out of valid range"
                )));
            }
            vertices.push(v);
        }

        let mut polys = Vec::with_capacity(poly_count);
        for pi in 0..poly_count {
            let n = take_bytes(&mut cur, 1)?[0] as usize;
            if !(3..=MAX_POLY_VERTS).contains(&n) {
                return Err(Error::snapshot(format!(
                    "NavMesh snapshot poly[{pi}] vertex count {n} outside 3..={MAX_POLY_VERTS}"
                )));
            }
            let needed = n * 8 + 8;
            if cur.len() < needed {
                return Err(Error::snapshot(format!(
                    "NavMesh snapshot truncated inside poly[{pi}]"
                )));
            }
            let mut verts = Vec::with_capacity(n);
            for _ in 0..n {
                verts.push(take_u32(&mut cur)?);
            }
            let mut neighbors = Vec::with_capacity(n);
            for _ in 0..n {
                let raw = take_u32(&mut cur)?;
                neighbors.push(if raw == u32::MAX { None } else { Some(raw) });
            }
            let area_mask = take_u32(&mut cur)?;
            let cost_mul = take_f32(&mut cur)?;
            let poly = build_validated_poly(pi, &vertices, verts, neighbors, area_mask, cost_mul)
                .map_err(|e| Error::snapshot(e.message))?;
            polys.push(poly);
        }

        if !cur.is_empty() {
            return Err(Error::snapshot(format!(
                "NavMesh snapshot has {} trailing unread bytes",
                cur.len()
            )));
        }

        validate_neighbor_symmetry(&vertices, &polys, true)?;
        Self::finalize(vertices, polys, version).map_err(|e| Error::snapshot(e.message))
    }

    /// Evaluates the exact C0 edge-continuous surface Y on `poly_idx` at world `(x, z)`
    /// via fan-triangle barycentric interpolation (falling back to closest boundary edge).
    ///
    /// # Panics
    /// Panics if `poly_idx as usize >= self.polys().len()`.
    pub fn poly_surface_y(&self, poly_idx: u32, x: f32, z: f32) -> f32 {
        let poly = &self.polys[poly_idx as usize];
        let v0 = self.vertices[poly.verts[0] as usize];
        let n = poly.verts.len();

        for i in 1..(n - 1) {
            let va = self.vertices[poly.verts[i] as usize];
            let vb = self.vertices[poly.verts[i + 1] as usize];
            if let Some(y) = barycentric_y_in_triangle_xz(v0, va, vb, x, z) {
                return y;
            }
        }

        // Fallback: closest point on polygon boundary in XZ (edge-continuous).
        let mut best_d2 = f32::INFINITY;
        let mut best_y = poly.center.y;
        for i in 0..n {
            let a = self.vertices[poly.verts[i] as usize];
            let b = self.vertices[poly.verts[(i + 1) % n] as usize];
            let (t, d2) = closest_param_on_segment_xz(a, b, x, z);
            if d2 < best_d2 {
                best_d2 = d2;
                best_y = a.y + (b.y - a.y) * t;
            }
        }
        best_y
    }

    /// Computes the 3D closest point on polygon `poly_idx` to `point`, returning `(closest_pt, dist_sq)`.
    ///
    /// For flat horizontal polygons, closed-boundary XZ inclusion is decided via exact
    /// `orient2d_sign` so interior points project orthogonally without triangle-fan drift;
    /// off-interior and non-flat projections run in `f64` via [`closest_point_on_triangle_3d`].
    ///
    /// Returns `(Vec3::splat(f32::NAN), f32::NAN)` if `point` is non-finite (checked after
    /// validating `poly_idx`).
    ///
    /// # Panics
    /// Panics if `poly_idx as usize >= self.polys().len()`.
    pub fn closest_point_on_poly(&self, poly_idx: u32, point: Vec3) -> (Vec3, f32) {
        let poly = &self.polys[poly_idx as usize];
        if !point.is_finite() {
            return (Vec3::splat(f32::NAN), f32::NAN);
        }
        let n = poly.verts.len();
        // Flat horizontal polygon: any finite point inside or on the exact closed XZ
        // boundary projects orthogonally straight to `(point.x, y, point.z)` without
        // triangle-fan internal-diagonal or barycentric reconstruction drift.
        if poly.aabb_min.y == poly.aabb_max.y
            && point.x >= poly.aabb_min.x
            && point.x <= poly.aabb_max.x
            && point.z >= poly.aabb_min.z
            && point.z <= poly.aabb_max.z
            && self.is_in_flat_poly_xz(poly, point.x as f64, point.z as f64)
        {
            let y = if poly.aabb_min.y == 0.0 {
                0.0
            } else {
                poly.aabb_min.y
            };
            let dy = point.y as f64 - y as f64;
            return (Vec3::new(point.x, y, point.z), (dy * dy) as f32);
        }

        let v0 = self.vertices[poly.verts[0] as usize];
        let px = point.x as f64;
        let py = point.y as f64;
        let pz = point.z as f64;
        let mut have_best = false;
        let mut best_pt = poly.center;
        for i in 1..(n - 1) {
            let va = self.vertices[poly.verts[i] as usize];
            let vb = self.vertices[poly.verts[i + 1] as usize];
            let pt = closest_point_on_triangle_3d(point, v0, va, vb);
            let better = if !have_best {
                true
            } else {
                let bx = pt.x as f64;
                let by = pt.y as f64;
                let bz = pt.z as f64;
                let ax = best_pt.x as f64;
                let ay = best_pt.y as f64;
                let az = best_pt.z as f64;
                // Exact `||pt - p||^2 - ||best_pt - p||^2 = (pt - best_pt) · ((pt - p) + (best_pt - p))`
                // avoids `O(|p|^2)` cancellation on far finite queries.
                (bx - ax) * ((bx - px) + (ax - px))
                    + (by - ay) * ((by - py) + (ay - py))
                    + (bz - az) * ((bz - pz) + (az - pz))
                    < 0.0
            };
            if better {
                have_best = true;
                best_pt = pt;
            }
        }
        if !have_best {
            return (poly.center, f32::INFINITY);
        }
        let dx = best_pt.x as f64 - px;
        let dy = best_pt.y as f64 - py;
        let dz = best_pt.z as f64 - pz;
        (best_pt, (dx * dx + dy * dy + dz * dz) as f32)
    }

    #[inline]
    fn is_in_flat_poly_xz(&self, poly: &NavPoly, px: f64, pz: f64) -> bool {
        let n = poly.verts.len();
        for i in 0..n {
            let a = self.vertices[poly.verts[i] as usize];
            let b = self.vertices[poly.verts[(i + 1) % n] as usize];
            if orient2d_sign([a.x as f64, a.z as f64], [b.x as f64, b.z as f64], [px, pz]) > 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn is_in_poly_xz_exact(&self, poly_idx: u32, px: f64, pz: f64) -> bool {
        self.is_in_flat_poly_xz(&self.polys[poly_idx as usize], px, pz)
    }

    /// Returns `true` if world `(x, z)` lies inside or on the boundary of convex polygon `poly_idx`.
    ///
    /// # Panics
    /// Panics if `poly_idx as usize >= self.polys().len()`.
    pub fn point_in_poly_xz(&self, poly_idx: u32, x: f32, z: f32) -> bool {
        let poly = &self.polys[poly_idx as usize];
        let max_coord = dmath::max(
            dmath::max(poly.aabb_min.x.abs(), poly.aabb_max.x.abs()),
            dmath::max(poly.aabb_min.z.abs(), poly.aabb_max.z.abs()),
        );
        let pad = dmath::max(1e-4, max_coord * 1e-6);
        if x < poly.aabb_min.x - pad
            || x > poly.aabb_max.x + pad
            || z < poly.aabb_min.z - pad
            || z > poly.aabb_max.z + pad
        {
            return false;
        }
        let n = poly.verts.len();
        let p = Vec3::new(x, 0.0, z);
        for i in 0..n {
            let a = self.vertices[poly.verts[i] as usize];
            let b = self.vertices[poly.verts[(i + 1) % n] as usize];
            let edge_len = ((b.x - a.x) * (b.x - a.x) + (b.z - a.z) * (b.z - a.z)).sqrt();
            let area_tol = dmath::max(1e-4, edge_len * pad);
            if tri_area_xz(a, b, p) < -area_tol {
                return false;
            }
        }
        true
    }

    /// Returns the `(left, right)` world vertices of the shared portal when stepping
    /// from `from_poly` into `to_poly`, or `None` if they do not share an edge.
    pub fn portal_vertices(&self, from_poly: u32, to_poly: u32) -> Option<(Vec3, Vec3)> {
        let poly = self.polys.get(from_poly as usize)?;
        let n = poly.verts.len();
        for ei in 0..n {
            if poly.neighbors[ei] == Some(to_poly) {
                let right = self.vertices[poly.verts[ei] as usize];
                let left = self.vertices[poly.verts[(ei + 1) % n] as usize];
                return Some((left, right));
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Validation & binary decoding helpers
// ---------------------------------------------------------------------------

fn validate_and_canonicalize_vertices(vertices: &mut [Vec3]) -> Result<(), Error> {
    if vertices.len() > MAX_MESH_VERTICES {
        return Err(nav_err(format!(
            "NavMesh vertex count {} exceeds maximum {MAX_MESH_VERTICES}",
            vertices.len()
        )));
    }
    for (vi, v) in vertices.iter_mut().enumerate() {
        if !vec3_in_range(*v, -MAX_NAV_COORD, MAX_NAV_COORD) {
            return Err(nav_err(format!(
                "NavMesh vertex[{vi}]={v:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]"
            )));
        }
        if v.x == 0.0 {
            v.x = 0.0;
        }
        if v.y == 0.0 {
            v.y = 0.0;
        }
        if v.z == 0.0 {
            v.z = 0.0;
        }
    }
    Ok(())
}

fn build_validated_poly(
    pi: usize,
    vertices: &[Vec3],
    verts: Vec<u32>,
    neighbors: Vec<Option<u32>>,
    area_mask: u32,
    cost_mul: f32,
) -> Result<NavPoly, Error> {
    let n = verts.len();
    if !(3..=MAX_POLY_VERTS).contains(&n) {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] has {n} vertices; must be in 3..={MAX_POLY_VERTS}"
        )));
    }
    if area_mask == 0 {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] area_mask must be non-zero"
        )));
    }
    if !cost_mul.is_finite() || !(MIN_COST_MUL..=MAX_COST_MUL).contains(&cost_mul) {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] cost_mul={cost_mul} must be finite and in [{MIN_COST_MUL}, {MAX_COST_MUL}]"
        )));
    }

    // Reject duplicate vertex indices inside the same polygon.
    for i in 0..n {
        for j in (i + 1)..n {
            if verts[i] == verts[j] {
                return Err(nav_err(format!(
                    "NavMesh poly[{pi}] repeats vertex index {} at slots {i} and {j}",
                    verts[i]
                )));
            }
        }
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut sum = Vec3::ZERO;

    for (k, &vi) in verts.iter().enumerate() {
        let Some(&v) = vertices.get(vi as usize) else {
            return Err(nav_err(format!(
                "NavMesh poly[{pi}].verts[{k}]={vi} out of bounds (vertices len={})",
                vertices.len()
            )));
        };
        sum += v;
        bmin = Vec3::new(
            dmath::min(bmin.x, v.x),
            dmath::min(bmin.y, v.y),
            dmath::min(bmin.z, v.z),
        );
        bmax = Vec3::new(
            dmath::max(bmax.x, v.x),
            dmath::max(bmax.y, v.y),
            dmath::max(bmax.z, v.z),
        );
    }

    // Check CCW convexity in XZ, non-zero edge lengths, single 2*PI winding (rejecting 720-deg
    // multi-wound polygons), and compute Newell 3D surface normal.
    let mut area_xz = 0.0_f32;
    let mut normal_acc = Vec3::ZERO;
    let mut total_turn = 0.0_f32;
    let v0 = vertices[verts[0] as usize];

    for i in 0..n {
        let prev = vertices[verts[(i + n - 1) % n] as usize];
        let curr = vertices[verts[i] as usize];
        let next = vertices[verts[(i + 1) % n] as usize];

        let e_prev_x = curr.x - prev.x;
        let e_prev_z = curr.z - prev.z;
        let e_curr_x = next.x - curr.x;
        let e_curr_z = next.z - curr.z;
        let len_prev_sq = e_prev_x * e_prev_x + e_prev_z * e_prev_z;
        let len_curr_sq = e_curr_x * e_curr_x + e_curr_z * e_curr_z;
        if len_curr_sq <= 1e-10 {
            return Err(nav_err(format!(
                "NavMesh poly[{pi}] has degenerate zero-length XZ edge at vertex[{i}]"
            )));
        }

        // Cross product `(e_prev x e_curr).y` equals `tri_area_xz(prev, curr, next)`.
        let cross_y = e_prev_z * e_curr_x - e_prev_x * e_curr_z;
        let dot_xz = e_prev_x * e_curr_x + e_prev_z * e_curr_z;
        let scale = (len_prev_sq * len_curr_sq).sqrt();
        if cross_y < -1e-4 * dmath::max(scale, 1.0) {
            return Err(nav_err(format!(
                "NavMesh poly[{pi}] is non-convex or clockwise at vertex[{i}] (turn={cross_y})"
            )));
        }
        // Exterior turn angle in `[-eps, PI)`: for any simple convex CCW polygon,
        // `sum(exterior_turn) == 2 * PI` (whereas a 720-deg star sums to `4 * PI`).
        let turn_angle = dmath::atan2(cross_y, dot_xz);
        if turn_angle < -1e-2 || turn_angle >= std::f32::consts::PI - 1e-4 {
            return Err(nav_err(format!(
                "NavMesh poly[{pi}] has invalid interior turn angle {turn_angle} rad at vertex[{i}]"
            )));
        }
        total_turn += turn_angle;

        if i >= 1 && i + 1 < n {
            let va = curr;
            let vb = next;
            area_xz += tri_area_xz(v0, va, vb);
            normal_acc += vec3_cross(va - v0, vb - v0);
        }
    }
    if (total_turn - std::f32::consts::TAU).abs() > 0.05 {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] has invalid winding total {total_turn} rad (expected 2*PI; multi-wound or self-crossing polygon rejected)"
        )));
    }
    if !area_xz.is_finite() || area_xz <= 1e-6 {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] has degenerate or clockwise XZ area ({area_xz})"
        )));
    }
    let Some(normal) = try_normalize_vec3(normal_acc) else {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] has degenerate 3D normal"
        )));
    };
    if normal.y < 1e-3 {
        return Err(nav_err(format!(
            "NavMesh poly[{pi}] is vertical or downward-facing (normal.y={})",
            normal.y
        )));
    }

    let inv_n = 1.0 / (n as f32);
    Ok(NavPoly {
        verts,
        neighbors,
        center: Vec3::new(sum.x * inv_n, sum.y * inv_n, sum.z * inv_n),
        normal,
        aabb_min: bmin,
        aabb_max: bmax,
        area_mask,
        cost_mul,
    })
}

fn validate_neighbor_symmetry(
    vertices: &[Vec3],
    polys: &[NavPoly],
    as_snapshot: bool,
) -> Result<(), Error> {
    let mk = |msg: String| {
        if as_snapshot {
            Error::snapshot(msg)
        } else {
            nav_err(msg)
        }
    };
    let count = polys.len() as u32;
    let mut matched: Vec<Vec<bool>> = polys.iter().map(|p| vec![false; p.verts.len()]).collect();

    for (pi, p) in polys.iter().enumerate() {
        let pid = pi as u32;
        let na = p.verts.len();
        for ei in 0..na {
            let Some(nb) = p.neighbors[ei] else {
                continue;
            };
            if nb >= count {
                return Err(mk(format!(
                    "NavMesh poly[{pi}].neighbors[{ei}]={nb} out of bounds (polys len={count})"
                )));
            }
            if nb == pid {
                return Err(mk(format!(
                    "NavMesh poly[{pi}].neighbors[{ei}] cannot reference itself"
                )));
            }
            if matched[pi][ei] {
                continue;
            }

            let a_right = vertices[p.verts[ei] as usize];
            let a_left = vertices[p.verts[(ei + 1) % na] as usize];

            // Require a unique, unused reciprocal edge on `nb` whose opposite XZ endpoints
            // geometrically match `(a_left, a_right)` (allowing vertical step deltas in Y).
            let nb_poly = &polys[nb as usize];
            let nb_len = nb_poly.verts.len();
            let mut found_eb: Option<usize> = None;
            for eb in 0..nb_len {
                if matched[nb as usize][eb] || nb_poly.neighbors[eb] != Some(pid) {
                    continue;
                }
                let b_right = vertices[nb_poly.verts[eb] as usize];
                let b_left = vertices[nb_poly.verts[(eb + 1) % nb_len] as usize];
                let tol = dmath::max(
                    1e-3,
                    dmath::max(
                        dmath::max(a_left.x.abs(), a_left.z.abs()),
                        dmath::max(a_right.x.abs(), a_right.z.abs()),
                    ) * (4.0 * f32::EPSILON),
                );
                if (a_left.x - b_right.x).abs() <= tol
                    && (a_left.z - b_right.z).abs() <= tol
                    && (a_right.x - b_left.x).abs() <= tol
                    && (a_right.z - b_left.z).abs() <= tol
                {
                    found_eb = Some(eb);
                    break;
                }
            }
            let Some(eb) = found_eb else {
                return Err(mk(format!(
                    "NavMesh invalid neighbor link: poly[{pi}] edge {ei} -> poly[{nb}] lacks a matching opposite shared XZ portal"
                )));
            };
            matched[pi][ei] = true;
            matched[nb as usize][eb] = true;
        }
    }
    Ok(())
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

fn take_bytes<'a>(input: &mut &'a [u8], len: usize) -> Result<&'a [u8], Error> {
    if input.len() < len {
        return Err(Error::snapshot(format!(
            "NavMesh snapshot unexpected EOF (wanted {len} bytes, {} left)",
            input.len()
        )));
    }
    let (head, tail) = input.split_at(len);
    *input = tail;
    Ok(head)
}

fn take_u32(input: &mut &[u8]) -> Result<u32, Error> {
    let b = take_bytes(input, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn take_u64(input: &mut &[u8]) -> Result<u64, Error> {
    let b = take_bytes(input, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn take_f32(input: &mut &[u8]) -> Result<f32, Error> {
    let bits = take_u32(input)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(Error::snapshot(format!(
            "NavMesh snapshot contains non-finite float bits 0x{bits:08x}"
        )));
    }
    Ok(if v == 0.0 { 0.0 } else { v })
}

// ---------------------------------------------------------------------------
// Deterministic scalar vector & triangle geometry helpers
// ---------------------------------------------------------------------------

/// Scalar 3D dot product with explicit `(x*x + y*y) + z*z` evaluation order.
#[inline]
pub fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

/// Scalar 3D cross product.
#[inline]
pub fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// Scalar 3D squared length.
#[inline]
pub fn vec3_len_sq(v: Vec3) -> f32 {
    vec3_dot(v, v)
}

/// Scalar 3D Euclidean length.
#[inline]
pub fn vec3_len(v: Vec3) -> f32 {
    vec3_len_sq(v).sqrt()
}

/// Overflow- and subnormal-safe 3D unit vector normalization.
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

/// Overflow- and subnormal-safe 2D XZ unit normalization (`y = 0`).
#[inline]
pub fn try_normalize_xz(v: Vec3) -> Option<Vec3> {
    try_normalize_vec3(Vec3::new(v.x, 0.0, v.z))
}

/// Signed 2× area of triangle `(a, b, c)` projected onto the XZ plane, matching
/// the `+Y` component of the right-handed 3D cross product `(b - a) × (c - a)`.
///
/// Positive when `(a, b, c)` is counter-clockwise viewed from `+Y` (e.g. `+Z` to `+X`).
#[inline]
pub fn tri_area_xz(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z)
}

/// Interpolates exact `C^0` Y along directed edge `(u, v)` in XZ using the dominant axis in `f64`.
#[inline]
fn interp_edge_y_f64(u: Vec3, v: Vec3, x: f64, z: f64) -> f32 {
    let dx = v.x as f64 - u.x as f64;
    let dz = v.z as f64 - u.z as f64;
    let t = if dx.abs() >= dz.abs() {
        if dx == 0.0 {
            0.0
        } else {
            dmath::clamp_f64((x - u.x as f64) / dx, 0.0, 1.0)
        }
    } else {
        dmath::clamp_f64((z - u.z as f64) / dz, 0.0, 1.0)
    };
    let y = if t == 0.0 {
        u.y
    } else if t == 1.0 {
        v.y
    } else {
        (u.y as f64 + (v.y as f64 - u.y as f64) * t) as f32
    };
    if y == 0.0 { 0.0 } else { y }
}

/// Interpolates exact `C^0` Y of `(x, z)` inside strictly CCW triangle `(a, b, c)` in XZ using
/// exact `orient2d_sign` inclusion (rejecting collinear/CW fan triangles and zero cross-diagonal
/// `-1e-4` bleed), exact on-edge linear interpolation (`orient2d_sign == 0`), and adaptive +
/// Shewchuk `Exp` symmetric `f64` barycentric weights for strictly interior points.
#[inline]
fn barycentric_y_in_triangle_xz(a: Vec3, b: Vec3, c: Vec3, x: f32, z: f32) -> Option<f32> {
    let pa = [a.x as f64, a.z as f64];
    let pb = [b.x as f64, b.z as f64];
    let pc = [c.x as f64, c.z as f64];
    // Reject collinear or CW degenerate fan triangles (valid polygons may contain collinear
    // boundary vertices where `orient2d_sign(pa, pb, pc) == 0`).
    if orient2d_sign(pa, pb, pc) >= 0 {
        return None;
    }
    let pp = [x as f64, z as f64];
    let s0 = orient2d_sign(pb, pc, pp);
    if s0 > 0 {
        return None;
    }
    let s1 = orient2d_sign(pc, pa, pp);
    if s1 > 0 {
        return None;
    }
    let s2 = orient2d_sign(pa, pb, pp);
    if s2 > 0 {
        return None;
    }
    // Exact boundary short-circuit guarantees C^0 continuity across edges and avoids sliver
    // barycentric cancellation when `(x, z)` lies directly on an edge or vertex.
    if s0 == 0 {
        return Some(interp_edge_y_f64(b, c, pp[0], pp[1]));
    }
    if s1 == 0 {
        return Some(interp_edge_y_f64(c, a, pp[0], pp[1]));
    }
    if s2 == 0 {
        return Some(interp_edge_y_f64(a, b, pp[0], pp[1]));
    }
    let a0 = dmath::max_f64(0.0, tri_area_xz_exact_f64(pb, pc, pp));
    let a1 = dmath::max_f64(0.0, tri_area_xz_exact_f64(pc, pa, pp));
    let a2 = dmath::max_f64(0.0, tri_area_xz_exact_f64(pa, pb, pp));
    let sum = (a0 + a1) + a2;
    if !(sum > 0.0 && sum.is_finite()) {
        return None;
    }
    let y = (((a0 * a.y as f64 + a1 * b.y as f64) + a2 * c.y as f64) / sum) as f32;
    Some(if y == 0.0 { 0.0 } else { y })
}

/// Closest parameter `t in [0, 1]` and squared 2D XZ distance from `(x, z)` to segment `[a, b]`.
#[inline]
pub fn closest_param_on_segment_xz(a: Vec3, b: Vec3, x: f32, z: f32) -> (f32, f32) {
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let len_sq = dx * dx + dz * dz;
    let t = if len_sq <= 1e-12 {
        0.0
    } else {
        dmath::clamp(((x - a.x) * dx + (z - a.z) * dz) / len_sq, 0.0, 1.0)
    };
    let cx = a.x + dx * t - x;
    let cz = a.z + dz * t - z;
    (t, cx * cx + cz * cz)
}

/// Exact closest 3D point on triangle `(a, b, c)` to point `p` (Voronoi feature regions
/// and orthogonal plane projection evaluated in `f64` to avoid `f32` cancellation).
///
/// Returns `Vec3::splat(f32::NAN)` if any input vertex or `p` is non-finite.
pub fn closest_point_on_triangle_3d(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    if !p.is_finite() || !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return Vec3::splat(f32::NAN);
    }
    let ax = a.x as f64;
    let ay = a.y as f64;
    let az = a.z as f64;
    let abx = b.x as f64 - ax;
    let aby = b.y as f64 - ay;
    let abz = b.z as f64 - az;
    let acx = c.x as f64 - ax;
    let acy = c.y as f64 - ay;
    let acz = c.z as f64 - az;
    let apx = p.x as f64 - ax;
    let apy = p.y as f64 - ay;
    let apz = p.z as f64 - az;

    let d1 = abx * apx + aby * apy + abz * apz;
    let d2 = acx * apx + acy * apy + acz * apz;
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bcx = c.x as f64 - b.x as f64;
    let bcy = c.y as f64 - b.y as f64;
    let bcz = c.z as f64 - b.z as f64;
    let bpx = p.x as f64 - b.x as f64;
    let bpy = p.y as f64 - b.y as f64;
    let bpz = p.z as f64 - b.z as f64;
    let d3 = abx * bpx + aby * bpy + abz * bpz;
    let bc_bp = bcx * bpx + bcy * bpy + bcz * bpz;
    if d3 >= 0.0 && bc_bp <= 0.0 {
        return b;
    }

    // Factored via `bc = ac - ab`: `vc = d1 * d4 - d3 * d2 = d1 * bc_bp - d3 * bc_ap`.
    let bc_ap = bcx * apx + bcy * apy + bcz * apz;
    let vc = d1 * bc_bp - d3 * bc_ap;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 > d3 {
        let denom = d1 - d3;
        let v = if denom > 1e-300 { d1 / denom } else { 0.0 };
        return Vec3::new(
            (ax + abx * v) as f32,
            (ay + aby * v) as f32,
            (az + abz * v) as f32,
        );
    }

    let cpx = p.x as f64 - c.x as f64;
    let cpy = p.y as f64 - c.y as f64;
    let cpz = p.z as f64 - c.z as f64;
    let d5 = abx * cpx + aby * cpy + abz * cpz;
    let d6 = acx * cpx + acy * cpy + acz * cpz;
    let cb_cp = -(bcx * cpx + bcy * cpy + bcz * cpz);
    if d6 >= 0.0 && cb_cp <= 0.0 {
        return c;
    }

    // Factored via `bc = ac - ab`: `vb = d5 * d2 - d1 * d6 = d1 * cb_cp + d5 * bc_ap`.
    let vb = d1 * cb_cp + d5 * bc_ap;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 > d6 {
        let denom = d2 - d6;
        let w = if denom > 1e-300 { d2 / denom } else { 0.0 };
        return Vec3::new(
            (ax + acx * w) as f32,
            (ay + acy * w) as f32,
            (az + acz * w) as f32,
        );
    }

    // `va = d3 * d6 - d5 * d4 = -(d3 * cb_cp + d5 * bc_bp)` avoids cancellation on edge `bc`.
    let va = -(d3 * cb_cp + d5 * bc_bp);
    if va <= 0.0 && bc_bp >= 0.0 && cb_cp >= 0.0 && bc_bp + cb_cp > 0.0 {
        let denom = bc_bp + cb_cp;
        let w = if denom > 1e-300 { bc_bp / denom } else { 0.0 };
        return Vec3::new(
            (b.x as f64 + bcx * w) as f32,
            (b.y as f64 + bcy * w) as f32,
            (b.z as f64 + bcz * w) as f32,
        );
    }

    // `p` projects strictly onto the interior of `(a, b, c)`: use exact orthogonal
    // plane projection so points already on the triangle never suffer barycentric drift.
    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    let n2 = nx * nx + ny * ny + nz * nz;
    let ab2 = abx * abx + aby * aby + abz * abz;
    let ac2 = acx * acx + acy * acy + acz * acz;
    let scale = dmath::max_f64(ab2, ac2);
    if scale == 0.0 || n2 <= scale * scale * 1e-30 {
        return closest_point_on_triangle_edges_3d(p, a, b, c);
    }
    if a.y == b.y && b.y == c.y {
        let flat_y = if a.y == 0.0 { 0.0 } else { a.y };
        return Vec3::new(p.x, flat_y, p.z);
    }
    let t = (apx * nx + apy * ny + apz * nz) / n2;
    Vec3::new(
        (p.x as f64 - nx * t) as f32,
        (p.y as f64 - ny * t) as f32,
        (p.z as f64 - nz * t) as f32,
    )
}

#[inline]
fn closest_point_on_segment_3d(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ax = a.x as f64;
    let ay = a.y as f64;
    let az = a.z as f64;
    let abx = b.x as f64 - ax;
    let aby = b.y as f64 - ay;
    let abz = b.z as f64 - az;
    let ab2 = abx * abx + aby * aby + abz * abz;
    if ab2 <= 1e-300 {
        return a;
    }
    let apx = p.x as f64 - ax;
    let apy = p.y as f64 - ay;
    let apz = p.z as f64 - az;
    let proj = apx * abx + apy * aby + apz * abz;
    if proj <= 0.0 {
        return a;
    }
    if proj >= ab2 {
        return b;
    }
    let t = proj / ab2;
    Vec3::new(
        (ax + abx * t) as f32,
        (ay + aby * t) as f32,
        (az + abz * t) as f32,
    )
}

fn closest_point_on_triangle_edges_3d(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let px = p.x as f64;
    let py = p.y as f64;
    let pz = p.z as f64;
    let mut best = closest_point_on_segment_3d(p, a, b);
    for cand in [
        closest_point_on_segment_3d(p, a, c),
        closest_point_on_segment_3d(p, b, c),
    ] {
        let bx = cand.x as f64;
        let by = cand.y as f64;
        let bz = cand.z as f64;
        let ax = best.x as f64;
        let ay = best.y as f64;
        let az = best.z as f64;
        if (bx - ax) * ((bx - px) + (ax - px))
            + (by - ay) * ((by - py) + (ay - py))
            + (bz - az) * ((bz - pz) + (az - pz))
            < 0.0
        {
            best = cand;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_in_flat_poly_xz_exact_orient2d_rejects_sub_ulp_outside_point() {
        let p_m38 = 1.0 / ((1_u64 << 38) as f32);
        let mesh = NavMesh::from_triangles(
            vec![
                Vec3::new(0.0, 0.0, p_m38),
                Vec3::new(0.0, 0.0, 65_536.0),
                Vec3::new(65_536.0, 0.0, 65_536.0),
            ],
            &[[0, 1, 2]],
        )
        .unwrap();
        let poly = &mesh.polys()[0];
        // Strictly outside diagonal edge `v2 -> v0` by `2^-39 / sqrt(2)`.
        assert!(!mesh.is_in_flat_poly_xz(poly, 32_768.0, 32_768.0));
        // Strictly inside on the `+z` side of the diagonal edge (`+2^-37 = next_up(32_768)`).
        assert!(mesh.is_in_flat_poly_xz(poly, 32_768.0, 32_768.0_f64.next_up()));
    }

    #[test]
    fn poly_surface_y_sliver_edge_and_interior_exactness() {
        // Pass 7 P1 #2 counterexample: valid `100_000 m` quad whose fan triangle `(v0, v2, v3)`
        // is an extreme sliver (`v0.z = 5e-12`). Naive `f64` barycentrics cancelled to `0.0` (or
        // `100.0`) at the midpoint `(75_000, 75_000)` of edge `v2-v3` instead of exact `50.0`.
        for (y2, y3) in [(0.0_f32, 100.0_f32), (100.0_f32, 0.0_f32)] {
            let mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 5e-12),
                    Vec3::new(0.0, 0.0, 100_000.0),
                    Vec3::new(100_000.0, y2, 100_000.0),
                    Vec3::new(50_000.0, y3, 50_000.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mid_y = mesh.poly_surface_y(0, 75_000.0, 75_000.0);
            assert_eq!(
                mid_y, 50.0,
                "edge v2-v3 midpoint must interpolate exactly to 50.0 (y2={y2}, y3={y3})"
            );

            // Strictly interior point inside an extreme sliver forcing `tri_area_xz_exact_exp`
            // (`v0.z = 0.008` -> diagonal at `x = 50_000` sits at `z = 50_000 + 0.5 * v0.z ≈ 50_000.004`,
            // so `z = 50_000.0_f32.next_up() = 50_000.00390625` yields `a2 |det| ≈ 9.375 <= 1e-7 * 1e10`,
            // falling through the `f64` adaptive filter to exact Shewchuk `Exp`).
            let v0_z = 0.008_f32;
            let interior_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, v0_z),
                    Vec3::new(0.0, 0.0, 100_000.0),
                    Vec3::new(100_000.0, y2, 100_000.0),
                    Vec3::new(50_000.0, y3, 50_000.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let diag_half_z = 0.5 * v0_z as f64;
            let frac = (50_000.0_f32.next_up() as f64 - 50_000.0) / diag_half_z;
            let expected = ((1.0 - frac) * y3 as f64 + frac * (0.5 * y2 as f64)) as f32;
            let got = interior_mesh.poly_surface_y(0, 50_000.0, 50_000.0_f32.next_up());
            assert!(
                (got - expected).abs() <= 1e-4,
                "sub-filter interior sliver point must match exact barycentric {expected}, got {got} (y2={y2}, y3={y3})"
            );
        }
    }

    #[test]
    fn poly_surface_y_collinear_boundary_vertices_regressions() {
        // Pass 8 P0 #1 Counterexample 1: valid 100% planar 45-degree ramp pentagon `y = x` whose
        // first fan triangle `(v0, v1, v2)` is collinear along `z = 0`.
        let planar_pent = NavMesh::from_polys(
            vec![
                Vec3::new(10.0, 10.0, 0.0),
                Vec3::new(5.0, 5.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
                Vec3::new(10.0, 10.0, 10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3, 4])],
        )
        .unwrap();
        assert_eq!(planar_pent.poly_surface_y(0, 10.0, 0.0), 10.0);
        assert_eq!(planar_pent.poly_surface_y(0, 7.5, 0.0), 7.5);
        assert_eq!(planar_pent.poly_surface_y(0, 100.0, 0.0), 10.0);

        // Pass 8 P0 #1 Counterexample 2: valid pentagon with an elevated collinear boundary vertex
        // `v1 = (5, 100, 0)` where collinear fan triangle `(v0, v1, v2)` must be skipped cleanly.
        let elevated_pent = NavMesh::from_polys(
            vec![
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(5.0, 100.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, 10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3, 4])],
        )
        .unwrap();
        assert_eq!(elevated_pent.poly_surface_y(0, 5.0, 0.0), 0.0);
        assert_eq!(elevated_pent.poly_surface_y(0, 10.0, 0.0), 0.0);
        assert_eq!(elevated_pent.poly_surface_y(0, 100.0, 0.0), 0.0);
    }
}
