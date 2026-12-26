//! Clean-room deterministic 3D voxel heightfield [`NavMeshBuilder`].
//!
//! Rasterizes arbitrary 3D triangle meshes and oriented boxes (floors, ramps, stairs,
//! pillars, walls, bridges, overhangs) into multi-layer open walkable spans, applies
//! agent-radius boundary erosion, and merges coplanar same-area spans into T-junction-free
//! convex polygons (`<= 16` vertices) with symmetric portal links.

use std::collections::{BTreeMap, VecDeque};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{dot4, normalize4, quat_rotate_vec3};

use crate::mesh::{
    MAX_COST_MUL, MIN_COST_MUL, NavMesh, RawPolySpec, try_normalize_vec3, vec3_cross,
};
use crate::nav_err;
use crate::types::{MAX_NAV_COORD, vec3_in_range};

/// Maximum merged rectangle side length in cells (`4 + 4 + 4 + 4 = 16 == MAX_POLY_VERTS`).
const MAX_RECT_SIDE: usize = 4;

/// Configuration parameters for the deterministic 3D voxel [`NavMeshBuilder`].
#[derive(Clone, Debug, PartialEq)]
pub struct NavBuildConfig {
    /// Horizontal XZ voxel cell size (`m`, in `[0.05, 10.0]`, default `0.5`).
    pub cell_size: f32,
    /// Vertical Y voxel quantization step (`m`, in `[0.01, 5.0]`, default `0.1`).
    pub cell_height: f32,
    /// Agent collision radius (`m`, in `[0.0, 20.0]`, default `0.4`) eroded inward from
    /// walls/cliffs by `erode_rings = ceil(agent_radius / cell_size)` cells (minimum
    /// navigable corridor width is `(2 * erode_rings + 1) * cell_size`).
    pub agent_radius: f32,
    /// Minimum vertical headroom (`m`, in `[0.1, 20.0]`, default `1.8`) required under overhangs/bridges.
    pub agent_height: f32,
    /// Maximum vertical step height (`m`, in `[0.0, 10.0]`, default `0.45`) climbable between adjacent cells.
    pub max_climb: f32,
    /// Maximum walkable surface slope angle (`deg`, in `[0.0, 85.0]`, default `45.0`).
    pub max_slope_deg: f32,
    /// Hard upper bound on total XZ voxel cells (`nx * nz`, default `262_144`) to prevent OOM on huge worlds.
    pub max_cells: usize,
}

impl Default for NavBuildConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.5,
            cell_height: 0.1,
            agent_radius: 0.4,
            agent_height: 1.8,
            max_climb: 0.45,
            max_slope_deg: 45.0,
            max_cells: 262_144,
        }
    }
}

impl NavBuildConfig {
    /// Validates all builder parameters strictly.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.cell_size.is_finite() || !(0.05..=10.0).contains(&self.cell_size) {
            return Err(nav_err(format!(
                "NavBuildConfig.cell_size={} must be finite and in [0.05, 10.0]",
                self.cell_size
            )));
        }
        if !self.cell_height.is_finite() || !(0.01..=5.0).contains(&self.cell_height) {
            return Err(nav_err(format!(
                "NavBuildConfig.cell_height={} must be finite and in [0.01, 5.0]",
                self.cell_height
            )));
        }
        if !self.agent_radius.is_finite() || !(0.0..=20.0).contains(&self.agent_radius) {
            return Err(nav_err(format!(
                "NavBuildConfig.agent_radius={} must be finite and in [0.0, 20.0]",
                self.agent_radius
            )));
        }
        if !self.agent_height.is_finite() || !(0.1..=20.0).contains(&self.agent_height) {
            return Err(nav_err(format!(
                "NavBuildConfig.agent_height={} must be finite and in [0.1, 20.0]",
                self.agent_height
            )));
        }
        if !self.max_climb.is_finite() || !(0.0..=10.0).contains(&self.max_climb) {
            return Err(nav_err(format!(
                "NavBuildConfig.max_climb={} must be finite and in [0.0, 10.0]",
                self.max_climb
            )));
        }
        if !self.max_slope_deg.is_finite() || !(0.0..=85.0).contains(&self.max_slope_deg) {
            return Err(nav_err(format!(
                "NavBuildConfig.max_slope_deg={} must be finite and in [0.0, 85.0]",
                self.max_slope_deg
            )));
        }
        if self.max_cells == 0 || self.max_cells > 4_194_304 {
            return Err(nav_err(format!(
                "NavBuildConfig.max_cells={} must be in 1..=4194304",
                self.max_cells
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct AreaVolume {
    min: Vec3,
    max: Vec3,
    area_mask: u32,
    cost_mul: f32,
}

#[derive(Clone, Copy, Debug)]
struct SolidSpan {
    smin: i32,
    smax: i32,
    walkable: bool,
}

#[derive(Clone, Copy, Debug)]
struct OpenSpan {
    floor: i32,
    ceiling: i32,
    area_mask: u32,
    cost_mul: f32,
    /// Neighbor open span index in `(dir 0: +X, dir 1: +Z, dir 2: -X, dir 3: -Z)`.
    neighbors: [Option<usize>; 4],
    eroded: bool,
    poly_id: Option<u32>,
}

/// Clean-room deterministic 3D voxel heightfield navigation mesh builder.
#[derive(Clone, Debug)]
pub struct NavMeshBuilder {
    config: NavBuildConfig,
    triangles: Vec<[Vec3; 3]>,
    solid_boxes: Vec<[[Vec3; 3]; 12]>,
    area_volumes: Vec<AreaVolume>,
}

impl NavMeshBuilder {
    /// Creates a new builder with the given [`NavBuildConfig`].
    pub fn new(config: NavBuildConfig) -> Self {
        Self {
            config,
            triangles: Vec::new(),
            solid_boxes: Vec::new(),
            area_volumes: Vec::new(),
        }
    }

    /// Adds a single 3D triangle `(a, b, c)`.
    ///
    /// Winding determines upward walkability via `((b - a) × (c - a)).y >= cos(max_slope_deg)`.
    pub fn add_triangle(&mut self, a: Vec3, b: Vec3, c: Vec3) -> Result<&mut Self, Error> {
        for v in [a, b, c] {
            if !vec3_in_range(v, -MAX_NAV_COORD, MAX_NAV_COORD) {
                return Err(nav_err(format!(
                    "NavMeshBuilder::add_triangle vertex {v:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]"
                )));
            }
        }
        self.triangles.push([a, b, c]);
        Ok(self)
    }

    /// Adds a flat horizontal ground quad at elevation `y` spanning `[min_x, max_x] × [min_z, max_z]`.
    pub fn add_ground_plane(
        &mut self,
        min_x: f32,
        max_x: f32,
        min_z: f32,
        max_z: f32,
        y: f32,
    ) -> Result<&mut Self, Error> {
        if !(min_x.is_finite()
            && max_x.is_finite()
            && min_z.is_finite()
            && max_z.is_finite()
            && y.is_finite())
            || max_x <= min_x
            || max_z <= min_z
        {
            return Err(nav_err(format!(
                "NavMeshBuilder::add_ground_plane invalid bounds x=[{min_x}, {max_x}] z=[{min_z}, {max_z}] y={y}"
            )));
        }
        let v0 = Vec3::new(min_x, y, min_z);
        let v1 = Vec3::new(min_x, y, max_z);
        let v2 = Vec3::new(max_x, y, max_z);
        let v3 = Vec3::new(max_x, y, min_z);
        self.add_triangle(v0, v1, v2)?;
        self.add_triangle(v0, v2, v3)?;
        Ok(self)
    }

    /// Adds a solid 3D oriented box (floors, walls, pillars, ramps, stairs, bridges, ceilings).
    ///
    /// Unlike individual triangles, every cell covered by an `add_box` volume is filled solidly
    /// from its exact bottom face `y_min` to top face `y_max` (preventing hollow box interiors).
    pub fn add_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
    ) -> Result<&mut Self, Error> {
        if !vec3_in_range(center, -MAX_NAV_COORD, MAX_NAV_COORD) {
            return Err(nav_err(format!(
                "NavMeshBuilder::add_box center={center:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]"
            )));
        }
        if !vec3_in_range(half_extents, 1e-4, MAX_NAV_COORD) {
            return Err(nav_err(format!(
                "NavMeshBuilder::add_box half_extents={half_extents:?} must be finite and positive"
            )));
        }
        let q_len_sq = dot4(rotation, rotation);
        if !rotation.x.is_finite()
            || !rotation.y.is_finite()
            || !rotation.z.is_finite()
            || !rotation.w.is_finite()
            || !q_len_sq.is_finite()
            || q_len_sq < 1e-6
        {
            return Err(nav_err(format!(
                "NavMeshBuilder::add_box rotation={rotation:?} must be finite and non-zero"
            )));
        }
        let q = normalize4(rotation);
        let hx = half_extents.x;
        let hy = half_extents.y;
        let hz = half_extents.z;
        let local = [
            Vec3::new(-hx, -hy, -hz), // 0
            Vec3::new(hx, -hy, -hz),  // 1
            Vec3::new(hx, hy, -hz),   // 2
            Vec3::new(-hx, hy, -hz),  // 3
            Vec3::new(-hx, -hy, hz),  // 4
            Vec3::new(hx, -hy, hz),   // 5
            Vec3::new(hx, hy, hz),    // 6
            Vec3::new(-hx, hy, hz),   // 7
        ];
        let mut w = [Vec3::ZERO; 8];
        for i in 0..8 {
            w[i] = center + quat_rotate_vec3(q, local[i]);
            if !vec3_in_range(w[i], -MAX_NAV_COORD, MAX_NAV_COORD) {
                return Err(nav_err(format!(
                    "NavMeshBuilder::add_box corner {i}={:?} exceeds [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
                    w[i]
                )));
            }
        }
        // Outward-facing quads verified against `(b - a) × (c - a)`:
        let faces = [
            [3, 7, 6, 2], // +Y top
            [0, 1, 5, 4], // -Y bottom
            [1, 2, 6, 5], // +X right
            [0, 4, 7, 3], // -X left
            [4, 5, 6, 7], // +Z front
            [0, 3, 2, 1], // -Z back
        ];
        let mut tris = [[Vec3::ZERO; 3]; 12];
        for (fi, [a, b, c, d]) in faces.iter().copied().enumerate() {
            tris[fi * 2] = [w[a], w[b], w[c]];
            tris[fi * 2 + 1] = [w[a], w[c], w[d]];
        }
        self.solid_boxes.push(tris);
        Ok(self)
    }

    /// Tags walkable spans whose top center lies inside `[min, max]` with custom
    /// `area_mask` and traversal `cost_mul`. Later volumes override earlier overlapping volumes.
    pub fn add_area_volume(
        &mut self,
        min: Vec3,
        max: Vec3,
        area_mask: u32,
        cost_mul: f32,
    ) -> Result<&mut Self, Error> {
        if !vec3_in_range(min, -MAX_NAV_COORD, MAX_NAV_COORD)
            || !vec3_in_range(max, -MAX_NAV_COORD, MAX_NAV_COORD)
            || max.x < min.x
            || max.y < min.y
            || max.z < min.z
        {
            return Err(nav_err(format!(
                "NavMeshBuilder::add_area_volume invalid AABB min={min:?} max={max:?}"
            )));
        }
        if area_mask == 0 {
            return Err(nav_err(
                "NavMeshBuilder::add_area_volume area_mask must be non-zero",
            ));
        }
        if !cost_mul.is_finite() || !(MIN_COST_MUL..=MAX_COST_MUL).contains(&cost_mul) {
            return Err(nav_err(format!(
                "NavMeshBuilder::add_area_volume cost_mul={cost_mul} must be finite and in [{MIN_COST_MUL}, {MAX_COST_MUL}]"
            )));
        }
        self.area_volumes.push(AreaVolume {
            min,
            max,
            area_mask,
            cost_mul,
        });
        Ok(self)
    }

    /// Builds a deterministic, T-junction-free 3D [`NavMesh`] from the added geometry.
    pub fn build(&self) -> Result<NavMesh, Error> {
        self.config.validate()?;
        if self.triangles.is_empty() && self.solid_boxes.is_empty() {
            return Err(nav_err(
                "NavMeshBuilder::build requires at least one triangle or box",
            ));
        }

        // 1. Compute global AABB and voxel grid extents.
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut include_tri = |tri: &[Vec3; 3]| {
            for &v in tri {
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
        };
        for tri in &self.triangles {
            include_tri(tri);
        }
        for b in &self.solid_boxes {
            for tri in b {
                include_tri(tri);
            }
        }

        let cs = self.config.cell_size;
        let ch = self.config.cell_height;
        let inv_cs = 1.0 / cs;

        let mut nx = ((((bmax.x - bmin.x) / cs) - 1e-4).ceil() as usize).max(1);
        let mut nz = ((((bmax.z - bmin.z) / cs) - 1e-4).ceil() as usize).max(1);
        // Ensure no trailing grid column collapses to zero width when clamping emitted
        // vertices to `[-MAX_NAV_COORD, MAX_NAV_COORD]`.
        while nx > 1 && bmin.x + ((nx - 1) as f32) * cs >= MAX_NAV_COORD {
            nx -= 1;
        }
        while nz > 1 && bmin.z + ((nz - 1) as f32) * cs >= MAX_NAV_COORD {
            nz -= 1;
        }
        let total_cells = nx
            .checked_mul(nz)
            .ok_or_else(|| nav_err("NavMeshBuilder grid dimensions overflow usize"))?;
        if total_cells > self.config.max_cells {
            return Err(nav_err(format!(
                "NavMeshBuilder grid {nx}x{nz} ({total_cells} cells) exceeds max_cells={}; increase cell_size or max_cells",
                self.config.max_cells
            )));
        }

        let min_walkable_ny =
            dmath::cos(self.config.max_slope_deg * (std::f32::consts::PI / 180.0));
        let agent_h_cells = dmath::max(((self.config.agent_height / ch) - 1e-4).ceil(), 1.0) as i32;
        let max_climb_cells = ((self.config.max_climb / ch) + 1e-4).floor() as i32;

        // 2a. Rasterize raw triangles into per-cell sorted solid Y-spans.
        let mut solid_cells: Vec<Vec<SolidSpan>> = vec![Vec::new(); total_cells];
        let max_abs_coord = dmath::max(
            dmath::max(bmin.x.abs(), bmax.x.abs()),
            dmath::max(
                dmath::max(bmin.y.abs(), bmax.y.abs()),
                dmath::max(bmin.z.abs(), bmax.z.abs()),
            ),
        );
        // Keep clipping/nudge tolerance strictly above 0.5 ULP at large coordinates so
        // `cx0 + eps` / `cx1 - eps` remain distinct from cell boundaries, while staying <= 0.2 * cs.
        let eps = dmath::min(
            cs * 0.2,
            dmath::max(cs * 1e-4, max_abs_coord * (4.0 * f32::EPSILON)),
        );

        for &[a, b, c] in &self.triangles {
            let Some(normal) = try_normalize_vec3(vec3_cross(b - a, c - a)) else {
                continue;
            };
            let walkable = normal.y >= min_walkable_ny - 1e-5;

            let tmin_x = dmath::min(a.x, dmath::min(b.x, c.x));
            let tmax_x = dmath::max(a.x, dmath::max(b.x, c.x));
            let tmin_z = dmath::min(a.z, dmath::min(b.z, c.z));
            let tmax_z = dmath::max(a.z, dmath::max(b.z, c.z));

            let mut nudge = Vec3::ZERO;
            if tmax_x - tmin_x <= eps * 2.0 && normal.x.abs() > 0.5 {
                nudge.x = if normal.x > 0.0 { -eps } else { eps };
            }
            if tmax_z - tmin_z <= eps * 2.0 && normal.z.abs() > 0.5 {
                nudge.z = if normal.z > 0.0 { -eps } else { eps };
            }
            let pa = a + nudge;
            let pb = b + nudge;
            let pc = c + nudge;

            let pmin_x = dmath::min(pa.x, dmath::min(pb.x, pc.x));
            let pmax_x = dmath::max(pa.x, dmath::max(pb.x, pc.x));
            let pmin_z = dmath::min(pa.z, dmath::min(pb.z, pc.z));
            let pmax_z = dmath::max(pa.z, dmath::max(pb.z, pc.z));

            let x0 = (((pmin_x - bmin.x) * inv_cs).floor() as isize).clamp(0, (nx - 1) as isize)
                as usize;
            let x1 = (((pmax_x - bmin.x) * inv_cs).floor() as isize).clamp(0, (nx - 1) as isize)
                as usize;
            let z0 = (((pmin_z - bmin.z) * inv_cs).floor() as isize).clamp(0, (nz - 1) as isize)
                as usize;
            let z1 = (((pmax_z - bmin.z) * inv_cs).floor() as isize).clamp(0, (nz - 1) as isize)
                as usize;

            for iz in z0..=z1 {
                let cz0 = bmin.z + (iz as f32) * cs;
                let cz1 = cz0 + cs;
                let row = iz * nx;
                for ix in x0..=x1 {
                    let cx0 = bmin.x + (ix as f32) * cs;
                    let cx1 = cx0 + cs;
                    if let Some((ymin, ymax)) =
                        clip_tri_y_in_cell(pa, pb, pc, cx0, cx1, cz0, cz1, eps * 0.5)
                    {
                        let smin = (((ymin - bmin.y) / ch) + 1e-4).floor() as i32;
                        let smax = ((((ymax - bmin.y) / ch) - 1e-4).ceil() as i32).max(smin);
                        insert_solid_span(
                            &mut solid_cells[row + ix],
                            SolidSpan {
                                smin,
                                smax,
                                walkable,
                            },
                        );
                    }
                }
            }
        }

        // 2b. Rasterize every solid oriented box as a filled `[box_ymin, box_ymax]` column span
        //     per overlapped cell so interiors are solidly filled (never hollow shells).
        for box_tris in &self.solid_boxes {
            let mut bx_min = f32::INFINITY;
            let mut bx_max = f32::NEG_INFINITY;
            let mut bz_min = f32::INFINITY;
            let mut bz_max = f32::NEG_INFINITY;
            let mut face_walkable = [false; 12];
            for (ti, &[a, b, c]) in box_tris.iter().enumerate() {
                for v in [a, b, c] {
                    bx_min = dmath::min(bx_min, v.x);
                    bx_max = dmath::max(bx_max, v.x);
                    bz_min = dmath::min(bz_min, v.z);
                    bz_max = dmath::max(bz_max, v.z);
                }
                if let Some(n) = try_normalize_vec3(vec3_cross(b - a, c - a)) {
                    face_walkable[ti] = n.y >= min_walkable_ny - 1e-5;
                }
            }

            let x0 = (((bx_min - bmin.x) * inv_cs).floor() as isize).clamp(0, (nx - 1) as isize)
                as usize;
            let x1 = (((bx_max - bmin.x) * inv_cs).floor() as isize).clamp(0, (nx - 1) as isize)
                as usize;
            let z0 = (((bz_min - bmin.z) * inv_cs).floor() as isize).clamp(0, (nz - 1) as isize)
                as usize;
            let z1 = (((bz_max - bmin.z) * inv_cs).floor() as isize).clamp(0, (nz - 1) as isize)
                as usize;

            for iz in z0..=z1 {
                let cz0 = bmin.z + (iz as f32) * cs;
                let cz1 = cz0 + cs;
                let row = iz * nx;
                for ix in x0..=x1 {
                    let cx0 = bmin.x + (ix as f32) * cs;
                    let cx1 = cx0 + cs;
                    let mut col_min = f32::INFINITY;
                    let mut col_max = f32::NEG_INFINITY;
                    let mut top_walk = false;
                    let mut any_hit = false;

                    for (ti, &[a, b, c]) in box_tris.iter().enumerate() {
                        if let Some((ymin, ymax)) =
                            clip_tri_y_in_cell(a, b, c, cx0, cx1, cz0, cz1, eps)
                        {
                            any_hit = true;
                            col_min = dmath::min(col_min, ymin);
                            if ymax > col_max + 1e-4 {
                                col_max = ymax;
                                top_walk = face_walkable[ti];
                            } else if (ymax - col_max).abs() <= 1e-4 {
                                top_walk = top_walk || face_walkable[ti];
                            }
                        }
                    }

                    if any_hit {
                        let smin = (((col_min - bmin.y) / ch) + 1e-4).floor() as i32;
                        let smax = ((((col_max - bmin.y) / ch) - 1e-4).ceil() as i32).max(smin);
                        insert_solid_span(
                            &mut solid_cells[row + ix],
                            SolidSpan {
                                smin,
                                smax,
                                walkable: top_walk,
                            },
                        );
                    }
                }
            }
        }

        // 3. Extract multi-level open walkable spans with >= agent_height clearance.
        let mut open_cells: Vec<Vec<OpenSpan>> = vec![Vec::new(); total_cells];
        for iz in 0..nz {
            let cz_mid = bmin.z + (iz as f32 + 0.5) * cs;
            let row = iz * nx;
            for ix in 0..nx {
                let cx_mid = bmin.x + (ix as f32 + 0.5) * cs;
                let solids = &solid_cells[row + ix];
                for si in 0..solids.len() {
                    let s = solids[si];
                    if !s.walkable {
                        continue;
                    }
                    let floor = s.smax;
                    let ceiling = if si + 1 < solids.len() {
                        solids[si + 1].smin
                    } else {
                        i32::MAX
                    };
                    if ceiling == i32::MAX || ceiling.saturating_sub(floor) >= agent_h_cells {
                        let y_world = bmin.y + (floor as f32) * ch;
                        let mut area_mask = 1u32;
                        let mut cost_mul = 1.0_f32;
                        for vol in &self.area_volumes {
                            if cx_mid >= vol.min.x
                                && cx_mid <= vol.max.x
                                && y_world >= vol.min.y
                                && y_world <= vol.max.y
                                && cz_mid >= vol.min.z
                                && cz_mid <= vol.max.z
                            {
                                area_mask = vol.area_mask;
                                cost_mul = vol.cost_mul;
                            }
                        }
                        open_cells[row + ix].push(OpenSpan {
                            floor,
                            ceiling,
                            area_mask,
                            cost_mul,
                            neighbors: [None; 4],
                            eroded: false,
                            poly_id: None,
                        });
                    }
                }
            }
        }

        // 4. Link 4-connected neighbors `(dir 0:+X, 1:+Z, 2:-X, 3:-Z)` symmetrically.
        let dirs: [(isize, isize); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
        for iz in 0..nz {
            for ix in 0..nx {
                let ci = iz * nx + ix;
                let span_count = open_cells[ci].len();
                for si in 0..span_count {
                    let cur_floor = open_cells[ci][si].floor;
                    let cur_ceil = open_cells[ci][si].ceiling;
                    for (dir, &(dx, dz)) in dirs.iter().enumerate() {
                        let nx_i = ix as isize + dx;
                        let nz_i = iz as isize + dz;
                        if nx_i < 0 || nz_i < 0 || nx_i >= nx as isize || nz_i >= nz as isize {
                            continue;
                        }
                        let nci = (nz_i as usize) * nx + (nx_i as usize);
                        let mut best: Option<(usize, i32)> = None;
                        for (nsi, nb) in open_cells[nci].iter().enumerate() {
                            let dy = (cur_floor - nb.floor).abs();
                            if dy > max_climb_cells {
                                continue;
                            }
                            let top = cur_ceil.min(nb.ceiling);
                            let bot = cur_floor.max(nb.floor);
                            if (top == i32::MAX || top.saturating_sub(bot) >= agent_h_cells)
                                && best.is_none_or(|(_, bd)| dy < bd)
                            {
                                best = Some((nsi, dy));
                            }
                        }
                        if let Some((nsi, _)) = best {
                            open_cells[ci][si].neighbors[dir] = Some(nsi);
                        }
                    }
                }
            }
        }

        // Enforce strict link reciprocity across stacked levels.
        for iz in 0..nz {
            for ix in 0..nx {
                let ci = iz * nx + ix;
                for si in 0..open_cells[ci].len() {
                    for (dir, &(dx, dz)) in dirs.iter().enumerate() {
                        let Some(nsi) = open_cells[ci][si].neighbors[dir] else {
                            continue;
                        };
                        let nci =
                            ((iz as isize + dz) as usize) * nx + ((ix as isize + dx) as usize);
                        let opp = (dir + 2) % 4;
                        if open_cells[nci][nsi].neighbors[opp] != Some(si) {
                            open_cells[ci][si].neighbors[dir] = None;
                        }
                    }
                }
            }
        }

        // 5. Erode walkable spans within `ceil(agent_radius / cell_size)` of any wall/cliff boundary.
        let erode_rings = if self.config.agent_radius > 0.0 {
            (self.config.agent_radius * inv_cs).ceil() as u32
        } else {
            0
        };
        if erode_rings > 0 {
            let mut dist: Vec<Vec<u32>> =
                open_cells.iter().map(|c| vec![u32::MAX; c.len()]).collect();
            let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();

            for iz in 0..nz {
                for ix in 0..nx {
                    let ci = iz * nx + ix;
                    for (si, slot) in dist[ci].iter_mut().enumerate() {
                        if is_boundary_span(&open_cells, nx, ix, iz, si) {
                            *slot = 0;
                            queue.push_back((ix, iz, si));
                        }
                    }
                }
            }

            while let Some((ix, iz, si)) = queue.pop_front() {
                let ci = iz * nx + ix;
                let d = dist[ci][si];
                if d + 1 >= erode_rings {
                    continue;
                }
                for (dir, &(dx, dz)) in dirs.iter().enumerate() {
                    let Some(nsi) = open_cells[ci][si].neighbors[dir] else {
                        continue;
                    };
                    let nix = (ix as isize + dx) as usize;
                    let niz = (iz as isize + dz) as usize;
                    let nci = niz * nx + nix;
                    if dist[nci][nsi] > d + 1 {
                        dist[nci][nsi] = d + 1;
                        queue.push_back((nix, niz, nsi));
                    }
                }
            }

            for ci in 0..total_cells {
                for si in 0..open_cells[ci].len() {
                    if dist[ci][si] < erode_rings {
                        open_cells[ci][si].eroded = true;
                    }
                }
            }

            // Clear links to eroded spans so merged rectangles stay strictly valid.
            for iz in 0..nz {
                for ix in 0..nx {
                    let ci = iz * nx + ix;
                    for si in 0..open_cells[ci].len() {
                        if open_cells[ci][si].eroded {
                            open_cells[ci][si].neighbors = [None; 4];
                            continue;
                        }
                        for (dir, &(dx, dz)) in dirs.iter().enumerate() {
                            if let Some(nsi) = open_cells[ci][si].neighbors[dir] {
                                let nci = ((iz as isize + dz) as usize) * nx
                                    + ((ix as isize + dx) as usize);
                                if open_cells[nci][nsi].eroded {
                                    open_cells[ci][si].neighbors[dir] = None;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 6. Merge coplanar same-area surviving spans into max 4x4 convex rectangles
        //    (guaranteed <= 16 boundary edges and zero T-junctions).
        #[derive(Clone, Debug)]
        struct MergedRect {
            rx0: usize,
            rz0: usize,
            rw: usize,
            rh: usize,
            floor: i32,
            area_mask: u32,
            cost_mul: f32,
            /// Open span index at `(rx0 + dx, rz0 + dz)` in row-major `[dz * rw + dx]`.
            span_ids: Vec<usize>,
        }

        let mut rects: Vec<MergedRect> = Vec::new();
        for iz in 0..nz {
            for ix in 0..nx {
                let ci = iz * nx + ix;
                for si in 0..open_cells[ci].len() {
                    let seed = open_cells[ci][si];
                    if seed.eroded || seed.poly_id.is_some() {
                        continue;
                    }
                    let seed_cost_bits = seed.cost_mul.to_bits();

                    // Expand +X up to MAX_RECT_SIDE.
                    let mut row0_spans = vec![si];
                    let mut cur_x = ix;
                    let mut cur_si = si;
                    while row0_spans.len() < MAX_RECT_SIDE {
                        let Some(next_si) = open_cells[iz * nx + cur_x][cur_si].neighbors[0] else {
                            break;
                        };
                        let next_x = cur_x + 1;
                        let nb = open_cells[iz * nx + next_x][next_si];
                        if nb.eroded
                            || nb.poly_id.is_some()
                            || nb.floor != seed.floor
                            || nb.area_mask != seed.area_mask
                            || nb.cost_mul.to_bits() != seed_cost_bits
                        {
                            break;
                        }
                        row0_spans.push(next_si);
                        cur_x = next_x;
                        cur_si = next_si;
                    }
                    let rw = row0_spans.len();

                    // Expand +Z up to MAX_RECT_SIDE preserving full internal 4-connectivity.
                    let mut all_spans = row0_spans.clone();
                    let mut prev_row = row0_spans;
                    let mut rh = 1usize;
                    while rh < MAX_RECT_SIDE {
                        let next_z = iz + rh;
                        let mut cand_row: Vec<usize> = Vec::with_capacity(rw);
                        let mut ok = true;
                        for dx in 0..rw {
                            let x = ix + dx;
                            let prev_si = prev_row[dx];
                            let Some(nsi) = open_cells[(next_z - 1) * nx + x][prev_si].neighbors[1]
                            else {
                                ok = false;
                                break;
                            };
                            let nb = open_cells[next_z * nx + x][nsi];
                            if nb.eroded
                                || nb.poly_id.is_some()
                                || nb.floor != seed.floor
                                || nb.area_mask != seed.area_mask
                                || nb.cost_mul.to_bits() != seed_cost_bits
                            {
                                ok = false;
                                break;
                            }
                            if dx > 0 {
                                let left_si = cand_row[dx - 1];
                                if open_cells[next_z * nx + (x - 1)][left_si].neighbors[0]
                                    != Some(nsi)
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            cand_row.push(nsi);
                        }
                        if !ok {
                            break;
                        }
                        all_spans.extend_from_slice(&cand_row);
                        prev_row = cand_row;
                        rh += 1;
                    }

                    let pid = rects.len() as u32;
                    for dz in 0..rh {
                        for dx in 0..rw {
                            let cidx = (iz + dz) * nx + (ix + dx);
                            let sidx = all_spans[dz * rw + dx];
                            open_cells[cidx][sidx].poly_id = Some(pid);
                        }
                    }
                    rects.push(MergedRect {
                        rx0: ix,
                        rz0: iz,
                        rw,
                        rh,
                        floor: seed.floor,
                        area_mask: seed.area_mask,
                        cost_mul: seed.cost_mul,
                        span_ids: all_spans,
                    });
                }
            }
        }

        if rects.is_empty() {
            return Ok(NavMesh::empty().with_version(1));
        }

        // 7. Emit deduplicated 3D vertices and CCW T-junction-free polygon boundary edges.
        let mut vert_map: BTreeMap<(usize, i32, usize), u32> = BTreeMap::new();
        let mut vertices: Vec<Vec3> = Vec::new();
        let mut intern_vert = |gx: usize, floor: i32, gz: usize| -> u32 {
            if let Some(&idx) = vert_map.get(&(gx, floor, gz)) {
                return idx;
            }
            let idx = vertices.len() as u32;
            vertices.push(Vec3::new(
                dmath::clamp(bmin.x + (gx as f32) * cs, -MAX_NAV_COORD, MAX_NAV_COORD),
                dmath::clamp(bmin.y + (floor as f32) * ch, -MAX_NAV_COORD, MAX_NAV_COORD),
                dmath::clamp(bmin.z + (gz as f32) * cs, -MAX_NAV_COORD, MAX_NAV_COORD),
            ));
            vert_map.insert((gx, floor, gz), idx);
            idx
        };

        let mut raw_polys: Vec<RawPolySpec> = Vec::with_capacity(rects.len());

        for r in &rects {
            let mut verts: Vec<u32> = Vec::with_capacity(8);
            let mut neighbors: Vec<Option<u32>> = Vec::with_capacity(8);

            // Helper emitting a side's sub-segments, coalescing consecutive sub-edges
            // with the exact same neighbor poly ID so there are zero T-junctions.
            let mut emit_side = |segs: &[((usize, usize), Option<u32>)]| {
                let mut i = 0;
                while i < segs.len() {
                    let (start_corner, nb) = segs[i];
                    let v_idx = intern_vert(start_corner.0, r.floor, start_corner.1);
                    verts.push(v_idx);
                    neighbors.push(nb);
                    while i + 1 < segs.len() && segs[i + 1].1 == nb {
                        i += 1;
                    }
                    i += 1;
                }
            };

            // CCW side order viewed from +Y:
            // Side 0 (West, -X): (rx0, rz0) -> (rx0, rz0 + rh), dir = 2 (-X)
            let mut side = Vec::with_capacity(MAX_RECT_SIDE);
            for dz in 0..r.rh {
                let iz = r.rz0 + dz;
                let si = r.span_ids[dz * r.rw];
                let nb = open_cells[iz * nx + r.rx0][si].neighbors[2]
                    .and_then(|nsi| open_cells[iz * nx + (r.rx0 - 1)][nsi].poly_id);
                side.push(((r.rx0, iz), nb));
            }
            emit_side(&side);

            // Side 1 (South, +Z): (rx0, rz0 + rh) -> (rx0 + rw, rz0 + rh), dir = 1 (+Z)
            side.clear();
            let iz_s = r.rz0 + r.rh - 1;
            for dx in 0..r.rw {
                let ix = r.rx0 + dx;
                let si = r.span_ids[(r.rh - 1) * r.rw + dx];
                let nb = open_cells[iz_s * nx + ix][si].neighbors[1]
                    .and_then(|nsi| open_cells[(iz_s + 1) * nx + ix][nsi].poly_id);
                side.push(((ix, r.rz0 + r.rh), nb));
            }
            emit_side(&side);

            // Side 2 (East, +X): (rx0 + rw, rz0 + rh) -> (rx0 + rw, rz0), dir = 0 (+X)
            side.clear();
            let ix_e = r.rx0 + r.rw - 1;
            for step in 0..r.rh {
                let dz = r.rh - 1 - step;
                let iz = r.rz0 + dz;
                let si = r.span_ids[dz * r.rw + (r.rw - 1)];
                let nb = open_cells[iz * nx + ix_e][si].neighbors[0]
                    .and_then(|nsi| open_cells[iz * nx + (ix_e + 1)][nsi].poly_id);
                side.push(((r.rx0 + r.rw, iz + 1), nb));
            }
            emit_side(&side);

            // Side 3 (North, -Z): (rx0 + rw, rz0) -> (rx0, rz0), dir = 3 (-Z)
            side.clear();
            for step in 0..r.rw {
                let dx = r.rw - 1 - step;
                let ix = r.rx0 + dx;
                let si = r.span_ids[dx];
                let nb = open_cells[r.rz0 * nx + ix][si].neighbors[3]
                    .and_then(|nsi| open_cells[(r.rz0 - 1) * nx + ix][nsi].poly_id);
                side.push(((ix + 1, r.rz0), nb));
            }
            emit_side(&side);

            raw_polys.push(RawPolySpec {
                verts,
                neighbors,
                area_mask: r.area_mask,
                cost_mul: r.cost_mul,
            });
        }

        NavMesh::from_raw_parts(vertices, raw_polys, 1)
    }
}

/// Inserts a solid span into a sorted cell column, merging overlapping or touching spans.
fn insert_solid_span(col: &mut Vec<SolidSpan>, mut span: SolidSpan) {
    let mut i = 0;
    while i < col.len() {
        let cur = col[i];
        if cur.smax < span.smin {
            i += 1;
            continue;
        }
        if span.smax < cur.smin {
            col.insert(i, span);
            return;
        }
        // Overlapping or touching: merge `[min(smin), max(smax)]` and preserve top walkability.
        let walkable = if cur.smax > span.smax {
            cur.walkable
        } else if span.smax > cur.smax {
            span.walkable
        } else {
            cur.walkable || span.walkable
        };
        span = SolidSpan {
            smin: cur.smin.min(span.smin),
            smax: cur.smax.max(span.smax),
            walkable,
        };
        col.remove(i);
    }
    col.push(span);
}

/// Returns `true` if open span `(ix, iz, si)` is missing any axial or 2-step diagonal neighbor.
fn is_boundary_span(
    open_cells: &[Vec<OpenSpan>],
    nx: usize,
    ix: usize,
    iz: usize,
    si: usize,
) -> bool {
    let dirs: [(isize, isize); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    let span = open_cells[iz * nx + ix][si];
    for dir in 0..4 {
        let Some(nsi) = span.neighbors[dir] else {
            return true;
        };
        // Check clockwise adjacent diagonal via two orthogonal steps (`dir` then `(dir + 1) % 4`)
        // so sharp wall corners are eroded just as cleanly as flat walls.
        let (dx, dz) = dirs[dir];
        let nix = (ix as isize + dx) as usize;
        let niz = (iz as isize + dz) as usize;
        let next_dir = (dir + 1) % 4;
        if open_cells[niz * nx + nix][nsi].neighbors[next_dir].is_none() {
            return true;
        }
    }
    false
}

/// Clips 3D triangle `(a, b, c)` against the XZ cell `[cx0, cx1] × [cz0, cz1]` via
/// stack-allocated Sutherland–Hodgman clipping, returning the exact `(y_min, y_max)`
/// spanned by the triangle inside that cell (or `None` if disjoint).
#[allow(clippy::too_many_arguments)]
fn clip_tri_y_in_cell(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    cx0: f32,
    cx1: f32,
    cz0: f32,
    cz1: f32,
    eps: f32,
) -> Option<(f32, f32)> {
    let mut buf_a = [Vec3::ZERO; 12];
    let mut buf_b = [Vec3::ZERO; 12];
    buf_a[0] = a;
    buf_a[1] = b;
    buf_a[2] = c;
    let mut len = 3usize;

    // Clip against 4 vertical cell planes with tiny inward tolerance on upper boundaries
    // so adjacent cells don't double-capture coplanar outer faces.
    let clip_axis = |src: &[Vec3],
                     src_len: usize,
                     dst: &mut [Vec3; 12],
                     axis_is_z: bool,
                     limit: f32,
                     keep_ge: bool|
     -> usize {
        if src_len == 0 {
            return 0;
        }
        let val = |p: Vec3| if axis_is_z { p.z } else { p.x };
        let signed = |p: Vec3| {
            if keep_ge {
                val(p) - limit
            } else {
                limit - val(p)
            }
        };
        let mut out_len = 0usize;
        let mut prev = src[src_len - 1];
        let mut d_prev = signed(prev);
        for &curr in &src[..src_len] {
            let d_curr = signed(curr);
            let in_prev = d_prev >= 0.0;
            let in_curr = d_curr >= 0.0;
            if in_curr {
                if !in_prev && out_len < dst.len() {
                    let denom = d_prev - d_curr;
                    let t = if denom.abs() > 1e-12 {
                        dmath::clamp(d_prev / denom, 0.0, 1.0)
                    } else {
                        0.5
                    };
                    dst[out_len] = prev + (curr - prev) * t;
                    out_len += 1;
                }
                if out_len < dst.len() {
                    dst[out_len] = curr;
                    out_len += 1;
                }
            } else if in_prev && out_len < dst.len() {
                let denom = d_prev - d_curr;
                let t = if denom.abs() > 1e-12 {
                    dmath::clamp(d_prev / denom, 0.0, 1.0)
                } else {
                    0.5
                };
                dst[out_len] = prev + (curr - prev) * t;
                out_len += 1;
            }
            prev = curr;
            d_prev = d_curr;
        }
        out_len
    };

    len = clip_axis(&buf_a, len, &mut buf_b, false, cx0 + eps, true);
    if len == 0 {
        return None;
    }
    len = clip_axis(&buf_b, len, &mut buf_a, false, cx1 - eps, false);
    if len == 0 {
        return None;
    }
    len = clip_axis(&buf_a, len, &mut buf_b, true, cz0 + eps, true);
    if len == 0 {
        return None;
    }
    len = clip_axis(&buf_b, len, &mut buf_a, true, cz1 - eps, false);
    if len == 0 {
        return None;
    }

    let mut ymin = buf_a[0].y;
    let mut ymax = buf_a[0].y;
    for &p in &buf_a[1..len] {
        ymin = dmath::min(ymin, p.y);
        ymax = dmath::max(ymax, p.y);
    }
    Some((ymin, ymax))
}
