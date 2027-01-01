//! GPU uniform/instance buffer layouts, mesh buffer upload helpers,
//! pipeline/run draw emitter, and canonical primitive cache keys.

use super::config::RenderConfig;
use super::shadow::{NearCascadePlan, SunShadowProjection};
use super::{skin, surface_shader, texture};
use crate::ir::{Camera, Frame, Instance, MAX_POINT_LIGHTS, Primitive, render_err};
use crate::mesh::{MeshData, SkinInfluence};
use bytemuck::{Pod, Zeroable};
use scrim_core::Error;
use scrim_core::glam::Vec3;
use scrim_math::dmath;
use std::collections::BTreeMap;
use std::f32::consts::PI;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct PointLightGpu {
    pub(super) pos_range: [f32; 4],
    pub(super) color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct FrameUniformsGpu {
    pub(super) view_proj: [[f32; 4]; 4],
    pub(super) light_view_proj: [[f32; 4]; 4],
    pub(super) camera_pos: [f32; 4],
    pub(super) cam_right: [f32; 4],
    pub(super) cam_up: [f32; 4],
    pub(super) cam_fwd: [f32; 4],
    pub(super) sun_dir: [f32; 4],
    pub(super) sun_color: [f32; 4],
    pub(super) sky_top: [f32; 4],
    pub(super) sky_horizon: [f32; 4],
    pub(super) ground_color: [f32; 4],
    pub(super) fog_color: [f32; 4],
    pub(super) point_lights: [PointLightGpu; MAX_POINT_LIGHTS],
    pub(super) refl_params: [f32; 4],
    pub(super) time_params: [f32; 4],
    pub(super) cascade_light_view_proj: [[f32; 4]; 4],
    pub(super) cascade_params: [f32; 4],
    pub(super) cascade_atlas: [f32; 4],
    pub(super) probe_pos_intensity: [f32; 4],
    pub(super) probe_box_min_flags: [f32; 4],
    pub(super) probe_box_max_mips: [f32; 4],
    pub(super) refraction_params: [f32; 4],
    pub(super) sun_filter_u_row: [f32; 4],
    pub(super) sun_filter_v_row: [f32; 4],
    pub(super) sun_filter_t_row: [f32; 4],
    pub(super) sun_filter_params: [f32; 4],
    pub(super) surface_field_u_row: [f32; 4],
    pub(super) surface_field_v_row: [f32; 4],
    pub(super) surface_field_params: [f32; 4],
}

pub(super) const LIGHT_VIEW_PROJ_OFFSET: u64 =
    std::mem::offset_of!(FrameUniformsGpu, light_view_proj) as u64;
const _: () = assert!(LIGHT_VIEW_PROJ_OFFSET == 64);
const _: () = assert!(size_of::<FrameUniformsGpu>() == 1616);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct InstanceGpu {
    pub(super) model: [[f32; 4]; 4],
    pub(super) normal_mat: [[f32; 4]; 4],
    pub(super) albedo: [f32; 4],
    pub(super) pbr: [f32; 4],
    pub(super) emissive: [f32; 4],
    pub(super) uv_transform: [f32; 4],
    pub(super) pbr_ext: [f32; 4],
    pub(super) surface_sss: [f32; 4],
    pub(super) surface_fuzz: [f32; 4],
    pub(super) contact_shading: [f32; 4],
    pub(super) contact_shading_ext: [f32; 4],
    pub(super) billboard: [f32; 4],
    pub(super) surface_params: [[f32; 4]; 4],
    pub(super) lightmap_uv_transform: [f32; 4],
    pub(super) lightmap_params: [f32; 4],
    pub(super) diffuse_irradiance_r: [f32; 4],
    pub(super) diffuse_irradiance_g: [f32; 4],
    pub(super) diffuse_irradiance_b: [f32; 4],
    pub(super) transmission_params: [f32; 4],
    pub(super) transmission_tint: [f32; 4],
}
const _: () = assert!(size_of::<InstanceGpu>() == 464);

pub(super) struct GpuMesh {
    pub(super) vb: wgpu::Buffer,
    pub(super) skin_vb: Option<wgpu::Buffer>,
    pub(super) lm_vb: Option<wgpu::Buffer>,
    pub(super) ib: wgpu::Buffer,
    pub(super) index_count: u32,
}

#[derive(Clone, Copy)]
pub(super) struct SurfacePipelineResolver<'a> {
    pub(super) cache: &'a surface_shader::SurfaceShaderCache,
    pub(super) ephemeral: &'a BTreeMap<surface_shader::SurfacePipelineKey, wgpu::RenderPipeline>,
    pub(super) target: surface_shader::SurfaceShaderTarget,
    pub(super) blend: surface_shader::SurfaceShaderBlend,
    pub(super) reflection_cw: bool,
    pub(super) sample_count: u32,
}

impl<'a> SurfacePipelineResolver<'a> {
    pub(super) fn resolve(
        &self,
        shader_hash: [u64; 2],
        skinned: bool,
    ) -> Option<&'a wgpu::RenderPipeline> {
        let key = surface_shader::SurfacePipelineKey {
            shader_hash,
            target: self.target,
            blend: self.blend,
            skinned,
            reflection_cw: self.reflection_cw,
            sample_count: self.sample_count,
        };
        self.cache.get(&key).or_else(|| self.ephemeral.get(&key))
    }
}

/// Shared contiguous-run draw emitter across solid shadow, masked shadow, main opaque,
/// and main translucent passes. Tracks pipeline/material/skin bind state and asserts
/// preflight invariants in debug builds so skinned or custom-shader draws cannot be
/// silently skipped.
pub(super) struct RunEmitter<'a> {
    static_pipe: &'a wgpu::RenderPipeline,
    skin_pipe: Option<&'a wgpu::RenderPipeline>,
    surface_resolver: Option<SurfacePipelineResolver<'a>>,
    frame_bg: &'a wgpu::BindGroup,
    shadow_bg: Option<&'a wgpu::BindGroup>,
    textures: &'a texture::TextureCache,
    skin_upload: Option<&'a skin::SkinFrameUpload>,
    mat_slot: Option<u32>,
    skin_slot: u32,
    bind_lightmap_vb: bool,
    bound_pipeline: Option<(bool, Option<[u64; 2]>)>,
    bound_mat: Option<texture::MaterialTextureKey>,
    bound_skin_off: Option<u32>,
    pub(super) draws: usize,
}

impl<'a> RunEmitter<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        static_pipe: &'a wgpu::RenderPipeline,
        skin_pipe: Option<&'a wgpu::RenderPipeline>,
        surface_resolver: Option<SurfacePipelineResolver<'a>>,
        frame_bg: &'a wgpu::BindGroup,
        shadow_bg: Option<&'a wgpu::BindGroup>,
        textures: &'a texture::TextureCache,
        skin_upload: Option<&'a skin::SkinFrameUpload>,
        mat_slot: Option<u32>,
        skin_slot: u32,
        bind_lightmap_vb: bool,
    ) -> Self {
        Self {
            static_pipe,
            skin_pipe,
            surface_resolver,
            frame_bg,
            shadow_bg,
            textures,
            skin_upload,
            mat_slot,
            skin_slot,
            bind_lightmap_vb,
            bound_pipeline: None,
            bound_mat: None,
            bound_skin_off: None,
            draws: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &GpuMesh,
        skin_palette: Option<u64>,
        surface_shader: Option<[u64; 2]>,
        mat_key: texture::MaterialTextureKey,
        start: u32,
        end: u32,
    ) {
        if let Some(pal_key) = skin_palette {
            let pipe = if let Some(hash) = surface_shader {
                self.surface_resolver
                    .as_ref()
                    .and_then(|r| r.resolve(hash, true))
            } else {
                self.skin_pipe
            };
            let (Some(pipe), Some(upload), Some(skin_vb)) =
                (pipe, self.skin_upload, mesh.skin_vb.as_ref())
            else {
                debug_assert!(
                    false,
                    "skinned draw missing prepared pipeline/upload/skin_vb"
                );
                return;
            };
            let Some(&off) = upload.offsets.get(&pal_key) else {
                debug_assert!(false, "skinned draw missing planned skin palette offset");
                return;
            };
            let desired = (true, surface_shader);
            if self.bound_pipeline != Some(desired) {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, self.frame_bg, &[]);
                if let Some(sbg) = self.shadow_bg {
                    pass.set_bind_group(1, sbg, &[]);
                }
                self.bound_pipeline = Some(desired);
                self.bound_mat = None;
                self.bound_skin_off = None;
            }
            if let Some(mslot) = self.mat_slot
                && self.bound_mat != Some(mat_key)
            {
                pass.set_bind_group(mslot, self.textures.group(mat_key), &[]);
                self.bound_mat = Some(mat_key);
            }
            if self.bound_skin_off != Some(off) {
                pass.set_bind_group(self.skin_slot, &upload.bind_group, &[off]);
                self.bound_skin_off = Some(off);
            }
            pass.set_vertex_buffer(0, mesh.vb.slice(..));
            pass.set_vertex_buffer(1, skin_vb.slice(..));
            if self.bind_lightmap_vb {
                pass.set_vertex_buffer(2, mesh.lm_vb.as_ref().unwrap_or(&mesh.vb).slice(..));
            }
            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, start..end);
            self.draws += 1;
        } else {
            let pipe = if let Some(hash) = surface_shader {
                let Some(p) = self
                    .surface_resolver
                    .as_ref()
                    .and_then(|r| r.resolve(hash, false))
                else {
                    debug_assert!(
                        false,
                        "static draw missing prepared surface shader pipeline"
                    );
                    return;
                };
                p
            } else {
                self.static_pipe
            };
            let desired = (false, surface_shader);
            if self.bound_pipeline != Some(desired) {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, self.frame_bg, &[]);
                if let Some(sbg) = self.shadow_bg {
                    pass.set_bind_group(1, sbg, &[]);
                }
                self.bound_pipeline = Some(desired);
                self.bound_mat = None;
                self.bound_skin_off = None;
            }
            if let Some(mslot) = self.mat_slot
                && self.bound_mat != Some(mat_key)
            {
                pass.set_bind_group(mslot, self.textures.group(mat_key), &[]);
                self.bound_mat = Some(mat_key);
            }
            pass.set_vertex_buffer(0, mesh.vb.slice(..));
            if self.bind_lightmap_vb {
                pass.set_vertex_buffer(1, mesh.lm_vb.as_ref().unwrap_or(&mesh.vb).slice(..));
            }
            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, start..end);
            self.draws += 1;
        }
    }
}

/// Computes the minimal inclusive `[first, last]` slot span of `next` whose raw bytes
/// differ from the GPU shadow buffer `prev` (or extend beyond `prev.len()`).
///
/// Returns `None` when every slot in `0..next.len()` is already resident and byte-identical.
pub(super) fn diff_instance_span(
    prev: &[InstanceGpu],
    next: &[InstanceGpu],
) -> Option<(usize, usize)> {
    let mut first: Option<usize> = None;
    let mut last: usize = 0;
    for (i, n) in next.iter().enumerate() {
        let same = prev
            .get(i)
            .is_some_and(|p| bytemuck::bytes_of(p) == bytemuck::bytes_of(n));
        if !same {
            if first.is_none() {
                first = Some(i);
            }
            last = i;
        }
    }
    first.map(|f| (f, last))
}

pub(super) fn upload_skin_vb(
    device: &wgpu::Device,
    label: &str,
    vertex_count: usize,
    influences: &[SkinInfluence],
) -> Result<wgpu::Buffer, Error> {
    if influences.len() != vertex_count {
        return Err(render_err(format!(
            "skin influence count {} does not match vertex count {vertex_count} for `{label}`",
            influences.len()
        )));
    }
    let bytes = bytemuck::cast_slice(influences);
    let max_buf = device.limits().max_buffer_size;
    if (bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "skin influence buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            bytes.len()
        )));
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("skin_vb:{label}")),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| {
            render_err(format!(
                "skin influence buffer map failed for `{label}`: {e}"
            ))
        })?
        .copy_from_slice(bytes);
    buf.unmap();
    Ok(buf)
}

pub(super) fn upload_lightmap_uv_vb(
    device: &wgpu::Device,
    label: &str,
    vertex_count: usize,
    uvs: &[[f32; 2]],
) -> Result<wgpu::Buffer, Error> {
    if uvs.len() != vertex_count {
        return Err(render_err(format!(
            "lightmap UV count {} does not match vertex count {vertex_count} for `{label}`",
            uvs.len()
        )));
    }
    let bytes = bytemuck::cast_slice(uvs);
    let max_buf = device.limits().max_buffer_size;
    if (bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "lightmap UV buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            bytes.len()
        )));
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("lm_vb:{label}")),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| render_err(format!("lightmap UV buffer map failed for `{label}`: {e}")))?
        .copy_from_slice(bytes);
    buf.unmap();
    Ok(buf)
}

pub(super) fn upload_mesh(
    device: &wgpu::Device,
    label: &str,
    mesh: &MeshData,
    influences: Option<&[SkinInfluence]>,
    lightmap_uvs: Option<&[[f32; 2]]>,
) -> Result<GpuMesh, Error> {
    let max_buf = device.limits().max_buffer_size;
    let v_bytes = bytemuck::cast_slice(&mesh.vertices);
    if (v_bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "vertex buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            v_bytes.len()
        )));
    }
    let i_bytes = bytemuck::cast_slice(&mesh.indices);
    if (i_bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "index buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            i_bytes.len()
        )));
    }
    let skin_vb = if let Some(inf) = influences {
        Some(upload_skin_vb(device, label, mesh.vertices.len(), inf)?)
    } else {
        None
    };
    let lm_vb = if let Some(uvs) = lightmap_uvs {
        Some(upload_lightmap_uv_vb(
            device,
            label,
            mesh.vertices.len(),
            uvs,
        )?)
    } else {
        None
    };

    let vb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("vb:{label}")),
        size: v_bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    vb.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| render_err(format!("vertex buffer map failed for `{label}`: {e}")))?
        .copy_from_slice(v_bytes);
    vb.unmap();

    let ib = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("ib:{label}")),
        size: i_bytes.len() as u64,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    ib.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| render_err(format!("index buffer map failed for `{label}`: {e}")))?
        .copy_from_slice(i_bytes);
    ib.unmap();

    Ok(GpuMesh {
        vb,
        skin_vb,
        lm_vb,
        ib,
        index_count: mesh.indices.len() as u32,
    })
}

pub(super) fn needs_world_overflow_check(inst: &Instance) -> bool {
    // All built-in bounds are symmetric. When the extents, scales and
    // translation are <= 1e18, a TRS coordinate sums at most three rotated
    // products on the order of 1e36, safely below f32::MAX. Otherwise check
    // actual corners. Custom meshes may also have a posed vertex range.
    let Some(local) = crate::mesh::primitive_local_aabb(&inst.mesh) else {
        return true;
    };
    let limit = Vec3::splat(1.0e18);
    // Instance validation has already rejected non-positive scales.
    !(inst.scale.cmple(limit).all()
        && inst.position.abs().cmple(limit).all()
        && local.max.cmple(limit).all())
}

/// Packs one [`Instance`] into its GPU storage-buffer representation (`464 B`), shared by
/// both `Renderer::draw_views` and `Renderer::bake_reflection_probe` so field layouts never drift.
pub(super) fn build_instance_gpu(
    frame: &Frame,
    inst: &Instance,
    surface_shader: Option<[u64; 2]>,
    translucent: bool,
) -> InstanceGpu {
    let translucent_flag = if translucent { 1.0 } else { 0.0 };
    let lightmap_intensity = if inst.material.lightmap_texture.is_some() {
        inst.material.lightmap_intensity
    } else {
        0.0
    };
    let has_lightmap_uv1 = lightmap_intensity > 0.0
        && matches!(
            &inst.mesh,
            Primitive::Custom(name) if frame.lightmap_uvs.contains_key(name.as_str())
        );
    InstanceGpu {
        model: inst.model_matrix().to_cols_array_2d(),
        normal_mat: inst.normal_matrix().to_cols_array_2d(),
        albedo: inst.material.albedo,
        uv_transform: [
            inst.material.uv_scale[0],
            inst.material.uv_scale[1],
            inst.material.uv_offset[0],
            inst.material.uv_offset[1],
        ],
        pbr: [
            inst.material.metallic,
            inst.material.roughness,
            inst.material.checker_scale,
            if inst.material.micro_detail_texture.is_some() {
                1.0
            } else {
                0.0
            },
        ],
        emissive: [
            inst.material.emissive[0],
            inst.material.emissive[1],
            inst.material.emissive[2],
            inst.material.reflection_strength,
        ],
        pbr_ext: [
            inst.material.normal_scale,
            inst.material.alpha_cutoff.unwrap_or(-1.0),
            if inst.material.normal_texture.is_some() {
                1.0
            } else {
                0.0
            },
            if inst.material.has_uv_texture() || surface_shader.is_some() {
                1.0
            } else {
                0.0
            },
        ],
        surface_sss: [
            inst.material.sss_strength,
            inst.material.sss_curvature,
            inst.material.micro_detail_scale,
            inst.material.micro_detail_strength,
        ],
        surface_fuzz: [
            inst.material.fuzz_color[0],
            inst.material.fuzz_color[1],
            inst.material.fuzz_color[2],
            inst.material.fuzz_strength,
        ],
        contact_shading: [
            inst.material.contact_shading.blanch_intensity,
            inst.material.contact_shading.shear_norm,
            inst.material.contact_shading.crease_darkening,
            inst.material.contact_shading.motion_fold_slope,
        ],
        contact_shading_ext: [
            inst.material.contact_shading.contact_ao_weight,
            inst.material.contact_shading.tension_norm,
            inst.material.contact_shading.subcutaneous_contrast,
            inst.material.contact_shading.fold_frequency,
        ],
        billboard: match inst.mesh {
            Primitive::Billboard { half_extents: h } => [
                1.0,
                h.x * inst.scale.x.abs(),
                h.y * inst.scale.y.abs(),
                translucent_flag,
            ],
            _ => [0.0, 0.0, 0.0, translucent_flag],
        },
        surface_params: inst.material.surface_params,
        lightmap_uv_transform: [
            inst.material.lightmap_uv_scale[0],
            inst.material.lightmap_uv_scale[1],
            inst.material.lightmap_uv_offset[0],
            inst.material.lightmap_uv_offset[1],
        ],
        lightmap_params: [
            lightmap_intensity,
            if has_lightmap_uv1 { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ],
        diffuse_irradiance_r: inst.diffuse_irradiance.map_or([0.0; 4], |irr| irr.r),
        diffuse_irradiance_g: inst.diffuse_irradiance.map_or([0.0; 4], |irr| irr.g),
        diffuse_irradiance_b: inst.diffuse_irradiance.map_or([0.0; 4], |irr| irr.b),
        transmission_params: [
            inst.material.transmission.factor,
            inst.material.transmission.ior,
            inst.material.transmission.thickness,
            0.0,
        ],
        transmission_tint: [
            inst.material.transmission.attenuation_color[0],
            inst.material.transmission.attenuation_color[1],
            inst.material.transmission.attenuation_color[2],
            if inst.material.transmission.is_active() {
                inst.material
                    .transmission
                    .attenuation_distance
                    .map_or(0.0, |d| 1.0 / d)
            } else {
                0.0
            },
        ],
    }
}

pub(super) fn resolve_sun_light_filter(
    sun: &crate::ir::DirectionalLight,
) -> Result<Option<(u64, crate::ir::DirectionalLightFilterProjection)>, &'static str> {
    let Some(filter) = sun.light_filter else {
        return Ok(None);
    };
    if sun.intensity <= 0.0 {
        return Ok(None);
    }
    filter
        .projection_rows(sun.direction)
        .map(|proj| Some((filter.texture, proj)))
}

pub(super) fn resolve_surface_field(
    frame: &Frame,
) -> Option<(u64, crate::ir::SurfaceFieldProjection)> {
    let field = frame.surface_field?;
    let tex = frame.textures.get(&field.texture)?;
    if tex.color_space() != crate::ir::TextureColorSpace::Linear {
        return None;
    }
    let proj = field.projection_rows().ok()?;
    Some((field.texture, proj))
}

pub(super) struct CameraBasisGpu {
    pub(super) view_proj: scrim_core::glam::Mat4,
    pub(super) cam_fwd: Vec3,
    pub(super) cam_right: Vec3,
    pub(super) cam_up: Vec3,
}

pub(super) fn compute_camera_basis(camera: &Camera, width: u32, height: u32) -> CameraBasisGpu {
    let view_proj = camera.view_projection(width, height);
    let cam_fwd = (camera.target - camera.eye).normalize();
    let s = cam_fwd.cross(camera.up.normalize()).normalize();
    let u = s.cross(cam_fwd);
    let aspect = (width as f32) / (height as f32);
    let half_rad = (camera.fov_y_deg * 0.5) * (PI / 180.0);
    let (sin_h, cos_h) = dmath::sin_cos(half_rad);
    let tan_half = sin_h / cos_h;
    CameraBasisGpu {
        view_proj,
        cam_fwd,
        cam_right: s * (aspect * tan_half),
        cam_up: u * tan_half,
    }
}

pub(super) fn resolve_surface_field_uniforms(frame: &Frame) -> ([f32; 4], [f32; 4], [f32; 4]) {
    match resolve_surface_field(frame) {
        Some((_, proj)) => (proj.u_row, proj.v_row, [1.0, 0.0, 0.0, 0.0]),
        None => ([0.0; 4], [0.0; 4], [0.0; 4]),
    }
}

pub(super) fn build_frame_uniforms(
    frame: &Frame,
    camera: &Camera,
    cfg: RenderConfig,
    sun_shadow: SunShadowProjection,
    near_cascade: Option<NearCascadePlan>,
    two_split_atlas: bool,
    shadow_atlas_dims: [u32; 2],
) -> FrameUniformsGpu {
    let basis = compute_camera_basis(camera, cfg.width, cfg.height);
    let to_sun = -frame.sun.direction.normalize();

    let mut point_lights = [PointLightGpu::zeroed(); MAX_POINT_LIGHTS];
    for (dst, src) in point_lights.iter_mut().zip(&frame.point_lights) {
        dst.pos_range = [src.position.x, src.position.y, src.position.z, src.range];
        dst.color_intensity = [src.color[0], src.color[1], src.color[2], src.intensity];
    }

    let atlas_w = shadow_atlas_dims[0].max(1) as f32;
    let atlas_h = shadow_atlas_dims[1].max(1) as f32;
    let (far_u_offset, u_scale) = if two_split_atlas {
        (0.5, 0.5)
    } else {
        (0.0, 1.0)
    };
    let (cascade_light_view_proj, cascade_params) = match near_cascade {
        Some(plan) if two_split_atlas => (
            plan.projection.light_vp.to_cols_array_2d(),
            [
                plan.near_split_end_m,
                plan.blend_start_m,
                plan.projection.normal_bias,
                plan.projection.depth_bias,
            ],
        ),
        _ => ([[0.0; 4]; 4], [0.0; 4]),
    };

    let (probe_pos_intensity, probe_box_min_flags, probe_box_max_mips) = match frame
        .reflection_probe
        .as_ref()
        .filter(|p| p.intensity > 0.0)
    {
        Some(probe) => {
            let max_mip = probe.data.mip_levels().saturating_sub(1) as f32;
            let pos = [
                probe.position.x,
                probe.position.y,
                probe.position.z,
                probe.intensity,
            ];
            let (bmin, bmax) = match probe.box_bounds {
                Some(b) => (
                    [b.min.x, b.min.y, b.min.z, 1.0],
                    [b.max.x, b.max.y, b.max.z, max_mip],
                ),
                None => ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, max_mip]),
            };
            (pos, bmin, bmax)
        }
        None => ([0.0; 4], [0.0; 4], [0.0; 4]),
    };

    let (sun_filter_u_row, sun_filter_v_row, sun_filter_t_row, sun_filter_params) =
        match resolve_sun_light_filter(&frame.sun).ok().flatten() {
            Some((_, proj)) => (
                proj.u_row,
                proj.v_row,
                proj.t_row,
                [1.0, f32::from(proj.one_sided), 0.0, 0.0],
            ),
            None => ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]),
        };

    let (surface_field_u_row, surface_field_v_row, surface_field_params) =
        resolve_surface_field_uniforms(frame);

    FrameUniformsGpu {
        view_proj: basis.view_proj.to_cols_array_2d(),
        light_view_proj: sun_shadow.light_vp.to_cols_array_2d(),
        camera_pos: [
            camera.eye.x,
            camera.eye.y,
            camera.eye.z,
            frame.environment.fog_density,
        ],
        cam_right: [
            basis.cam_right.x,
            basis.cam_right.y,
            basis.cam_right.z,
            f32::from(frame.post_fx.hdr_pipeline && frame.post_fx.depth_fog),
        ],
        cam_up: [basis.cam_up.x, basis.cam_up.y, basis.cam_up.z, 0.0],
        cam_fwd: [
            basis.cam_fwd.x,
            basis.cam_fwd.y,
            basis.cam_fwd.z,
            f32::from(frame.post_fx.hdr_pipeline),
        ],
        sun_dir: [
            to_sun.x,
            to_sun.y,
            to_sun.z,
            if frame.sun.casts_shadow { 1.0 } else { 0.0 },
        ],
        sun_color: [
            frame.sun.color[0],
            frame.sun.color[1],
            frame.sun.color[2],
            frame.sun.intensity,
        ],
        sky_top: [
            frame.environment.sky_top[0],
            frame.environment.sky_top[1],
            frame.environment.sky_top[2],
            frame.environment.ambient_intensity,
        ],
        sky_horizon: [
            frame.environment.sky_horizon[0],
            frame.environment.sky_horizon[1],
            frame.environment.sky_horizon[2],
            1.0 / (sun_shadow.resolution.max(1) as f32),
        ],
        ground_color: [
            frame.environment.ground_color[0],
            frame.environment.ground_color[1],
            frame.environment.ground_color[2],
            0.0,
        ],
        fog_color: [
            frame.environment.fog_color[0],
            frame.environment.fog_color[1],
            frame.environment.fog_color[2],
            frame.point_lights.len() as f32,
        ],
        point_lights,
        refl_params: [0.0; 4],
        time_params: [
            frame.elapsed_s as f32,
            0.0,
            sun_shadow.normal_bias,
            sun_shadow.depth_bias,
        ],
        cascade_light_view_proj,
        cascade_params,
        cascade_atlas: [far_u_offset, u_scale, 1.0 / atlas_w, 1.0 / atlas_h],
        probe_pos_intensity,
        probe_box_min_flags,
        probe_box_max_mips,
        refraction_params: [0.0, camera.near, camera.far, 0.0],
        sun_filter_u_row,
        sun_filter_v_row,
        sun_filter_t_row,
        sun_filter_params,
        surface_field_u_row,
        surface_field_v_row,
        surface_field_params,
    }
}

#[inline]
fn f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Canonical cache key (`String`) for deduplicating identical procedural meshes on the GPU.
pub(super) fn primitive_cache_key(prim: &Primitive) -> String {
    match prim {
        Primitive::Cube { half_extents: h } => format!(
            "cube:{:08x}:{:08x}:{:08x}",
            f32_bits(h.x),
            f32_bits(h.y),
            f32_bits(h.z)
        ),
        Primitive::Sphere {
            radius,
            segments,
            rings,
        } => format!("sphere:{:08x}:{segments}:{rings}", f32_bits(*radius)),
        Primitive::Cylinder {
            radius,
            half_height,
            segments,
        } => format!(
            "cyl:{:08x}:{:08x}:{segments}",
            f32_bits(*radius),
            f32_bits(*half_height)
        ),
        Primitive::Capsule {
            radius,
            half_height,
            segments,
            rings,
        } => format!(
            "cap:{:08x}:{:08x}:{segments}:{rings}",
            f32_bits(*radius),
            f32_bits(*half_height)
        ),
        Primitive::Plane {
            half_extents: h,
            subdivisions,
        } => format!(
            "plane:{:08x}:{:08x}:{subdivisions}",
            f32_bits(h.x),
            f32_bits(h.y)
        ),
        Primitive::Billboard { .. } => "billboard".to_string(),
        Primitive::Custom(name) => format!("custom:{name}"),
    }
}
