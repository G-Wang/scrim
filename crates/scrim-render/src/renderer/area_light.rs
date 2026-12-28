//! GPU uniform packing and LTC lookup-table texture creation for opt-in
//! rectangular area lights (Issue #114).

use crate::ir::{AreaLight, MAX_AREA_LIGHTS};
use crate::ltc_lut::{LTC_LUT_HEIGHT, LTC_LUT_WIDTH, build_ltc_lut_rgba16f};
use bytemuck::{Pod, Zeroable};
use scrim_core::glam::Vec3;
use std::mem::size_of;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct AreaLightGpu {
    /// `xyz = world center`, `w = 1.0` if two-sided else `0.0`.
    pub(super) center_two_sided: [f32; 4],
    /// `xyz = unit_right * half_width`, `w = half_width` (reserved metadata).
    pub(super) right_hx: [f32; 4],
    /// `xyz = unit_up * half_height`, `w = half_height` (reserved metadata).
    pub(super) up_hy: [f32; 4],
    /// `xyz = unit emitting normal (+Z rotated by orientation)`, `w = 0.0`.
    pub(super) normal_pad: [f32; 4],
    /// `xyz = linear RGB`, `w = radiance intensity`.
    pub(super) color_intensity: [f32; 4],
}
const _: () = assert!(size_of::<AreaLightGpu>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct AreaLightUniformsGpu {
    /// `x = active_count (0..=MAX_AREA_LIGHTS)`, `yzw = 0.0`.
    pub(super) params: [f32; 4],
    pub(super) lights: [AreaLightGpu; MAX_AREA_LIGHTS],
}
const _: () = assert!(size_of::<AreaLightUniformsGpu>() == 656);

/// Counts emitting area lights (`intensity > 0` and non-black color) up to [`MAX_AREA_LIGHTS`].
#[must_use]
pub(super) fn active_area_light_count(area_lights: &[AreaLight]) -> usize {
    area_lights
        .iter()
        .take(MAX_AREA_LIGHTS)
        .filter(|al| al.intensity > 0.0 && (al.color[0] + al.color[1] + al.color[2]) > 0.0)
        .count()
}

/// Packs validated rectangular area lights into the GPU uniform buffer.
///
/// Inactive zero-intensity / black lights are omitted so `params[0] == 0.0` skips all
/// LTC shader work and LUT fetches with zero overhead.
#[must_use]
pub(super) fn build_area_light_uniforms(area_lights: &[AreaLight]) -> AreaLightUniformsGpu {
    let mut lights = [AreaLightGpu::zeroed(); MAX_AREA_LIGHTS];
    let mut count = 0usize;
    for al in area_lights.iter().take(MAX_AREA_LIGHTS) {
        if al.intensity <= 0.0 || (al.color[0] + al.color[1] + al.color[2]) <= 0.0 {
            continue;
        }
        let q = scrim_math::spatial::normalize4(al.rotation);
        let right = q * Vec3::X;
        let up = q * Vec3::Y;
        let normal = q * Vec3::Z;
        let hx = al.half_extents[0];
        let hy = al.half_extents[1];
        let rx = right * hx;
        let uy = up * hy;
        lights[count] = AreaLightGpu {
            center_two_sided: [
                al.position.x,
                al.position.y,
                al.position.z,
                f32::from(al.two_sided),
            ],
            right_hx: [rx.x, rx.y, rx.z, hx],
            up_hy: [uy.x, uy.y, uy.z, hy],
            normal_pad: [normal.x, normal.y, normal.z, 0.0],
            color_intensity: [al.color[0], al.color[1], al.color[2], al.intensity],
        };
        count += 1;
    }
    AreaLightUniformsGpu {
        params: [count as f32, 0.0, 0.0, 0.0],
        lights,
    }
}

/// Uploads the deterministic `64 × 128` `Rgba16Float` GGX LTC lookup table once at startup.
pub(super) fn create_ltc_lut_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::TextureView {
    let bytes = build_ltc_lut_rgba16f();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-ltc-lut-tex"),
        size: wgpu::Extent3d {
            width: LTC_LUT_WIDTH,
            height: LTC_LUT_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        tex.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(LTC_LUT_WIDTH * 8),
            rows_per_image: Some(LTC_LUT_HEIGHT),
        },
        wgpu::Extent3d {
            width: LTC_LUT_WIDTH,
            height: LTC_LUT_HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}
