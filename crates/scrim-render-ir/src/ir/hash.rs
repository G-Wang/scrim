//! Bit-exact cross-architecture canonical FNV-1a hashing (`Frame::ir_hash`) for the Render IR.

use super::helpers::{hash_f32_slice, hash_vec3};
use super::material::{default_normal_scale, default_uv_scale};
use super::post_fx::is_default_bloom_spread;
use super::{
    Camera, DirectionalShadowBias, Frame, Instance, Primitive, TextureColorSpace, TonemapMode,
};
use scrim_core::Error;
use scrim_math::hash::Fnv1a64;

impl Frame {
    /// Computes a canonical 64-bit FNV-1a hex digest of this validated Render IR
    /// (bit-identical across `x86_64` and `arm64`, `dev` and `release`).
    pub fn ir_hash(&self) -> Result<String, Error> {
        self.validate()?;
        Ok(self.ir_hash_validated())
    }

    pub(super) fn ir_hash_validated(&self) -> String {
        self.ir_hash_with(&self.camera, &self.instances)
    }

    /// Only for a validated source, validated camera and an ordered subset
    /// of the original instances. Preserve the entire asset registry in the hash.
    #[doc(hidden)]
    pub fn ir_hash_with(&self, camera: &Camera, instances: &[Instance]) -> String {
        let mut h = Fnv1a64::new();
        h.write_str("scrim-render-ir-v1");
        h.write_u64(self.tick);
        h.write_f64(self.elapsed_s);

        // Camera
        hash_vec3(&mut h, camera.eye);
        hash_vec3(&mut h, camera.target);
        hash_vec3(&mut h, camera.up);
        h.write_f32(camera.fov_y_deg);
        h.write_f32(camera.near);
        h.write_f32(camera.far);

        // Environment
        hash_f32_slice(&mut h, &self.environment.sky_top);
        hash_f32_slice(&mut h, &self.environment.sky_horizon);
        hash_f32_slice(&mut h, &self.environment.ground_color);
        h.write_f32(self.environment.ambient_intensity);
        hash_f32_slice(&mut h, &self.environment.fog_color);
        h.write_f32(self.environment.fog_density);
        if self.environment.transparent_background {
            h.write_str("scrim-render-ir-transparent-bg-v1");
            h.write_bool(true);
        }

        // Sun
        hash_vec3(&mut h, self.sun.direction);
        hash_f32_slice(&mut h, &self.sun.color);
        h.write_f32(self.sun.intensity);
        h.write_u8(u8::from(self.sun.casts_shadow));
        if let Some(bounds) = self.sun.shadow_bounds {
            h.write_str("scrim-render-ir-sun-shadow-bounds-v1");
            hash_vec3(&mut h, bounds.min);
            hash_vec3(&mut h, bounds.max);
        }
        if let Some(bias) = self.sun.shadow_bias {
            h.write_str("scrim-render-ir-sun-shadow-bias-v1");
            match bias {
                DirectionalShadowBias::TexelScaled {
                    normal_texels,
                    depth_texels,
                } => {
                    h.write_u8(0);
                    h.write_f32(normal_texels);
                    h.write_f32(depth_texels);
                }
                DirectionalShadowBias::Fixed {
                    normal_bias,
                    depth_bias,
                } => {
                    h.write_u8(1);
                    h.write_f32(normal_bias);
                    h.write_f32(depth_bias);
                }
            }
        }
        if let Some(cascade) = self.sun.shadow_cascade {
            h.write_str("scrim-render-ir-sun-shadow-cascade-v1");
            h.write_f32(cascade.near_split_distance_m);
            h.write_f32(cascade.blend_fraction);
        }

        if let Some(cue) = &self.occluded_highlight {
            h.write_str("scrim-render-ir-occluded-highlight-v1");
            h.write_u64(cue.ids.len() as u64);
            for &id in &cue.ids {
                h.write_u64(id);
            }
            hash_f32_slice(&mut h, &cue.color);
            h.write_f32(cue.opacity);
            h.write_f32(cue.depth_threshold);
        }

        // Point lights
        h.write_u64(self.point_lights.len() as u64);
        for pl in &self.point_lights {
            hash_vec3(&mut h, pl.position);
            hash_f32_slice(&mut h, &pl.color);
            h.write_f32(pl.intensity);
            h.write_f32(pl.range);
        }
        if self.point_lights.iter().any(|pl| pl.casts_shadow) {
            h.write_str("scrim-render-ir-point-shadow-v1");
            for pl in &self.point_lights {
                h.write_u8(u8::from(pl.casts_shadow));
            }
        }

        // Custom meshes (BTreeMap iteration order is deterministic)
        h.write_u64(self.custom_meshes.len() as u64);
        for (name, mesh) in &self.custom_meshes {
            h.write_str(name);
            h.write_u64(mesh.vertices.len() as u64);
            for v in &mesh.vertices {
                hash_f32_slice(&mut h, &v.position);
                hash_f32_slice(&mut h, &v.normal);
                hash_f32_slice(&mut h, &v.uv);
            }
            h.write_u64(mesh.indices.len() as u64);
            for &idx in &mesh.indices {
                h.write_u32(idx);
            }
        }

        // Instances
        h.write_u64(instances.len() as u64);
        for inst in instances {
            h.write_u64(inst.id);
            h.write_str(&inst.label);
            match &inst.mesh {
                Primitive::Cube { half_extents } => {
                    h.write_u8(1);
                    hash_vec3(&mut h, *half_extents);
                }
                Primitive::Sphere {
                    radius,
                    segments,
                    rings,
                } => {
                    h.write_u8(2);
                    h.write_f32(*radius);
                    h.write_u32(u32::from(*segments));
                    h.write_u32(u32::from(*rings));
                }
                Primitive::Cylinder {
                    radius,
                    half_height,
                    segments,
                } => {
                    h.write_u8(3);
                    h.write_f32(*radius);
                    h.write_f32(*half_height);
                    h.write_u32(u32::from(*segments));
                }
                Primitive::Capsule {
                    radius,
                    half_height,
                    segments,
                    rings,
                } => {
                    h.write_u8(4);
                    h.write_f32(*radius);
                    h.write_f32(*half_height);
                    h.write_u32(u32::from(*segments));
                    h.write_u32(u32::from(*rings));
                }
                Primitive::Plane {
                    half_extents,
                    subdivisions,
                } => {
                    h.write_u8(5);
                    h.write_f32(half_extents.x);
                    h.write_f32(half_extents.y);
                    h.write_u32(u32::from(*subdivisions));
                }
                Primitive::Custom(name) => {
                    h.write_u8(6);
                    h.write_str(name);
                }
                Primitive::Billboard { half_extents } => {
                    h.write_u8(7);
                    h.write_f32(half_extents.x);
                    h.write_f32(half_extents.y);
                }
            }
            hash_vec3(&mut h, inst.position);
            h.write_f32(inst.rotation.x);
            h.write_f32(inst.rotation.y);
            h.write_f32(inst.rotation.z);
            h.write_f32(inst.rotation.w);
            hash_vec3(&mut h, inst.scale);
            hash_f32_slice(&mut h, &inst.material.albedo);
            h.write_f32(inst.material.metallic);
            h.write_f32(inst.material.roughness);
            hash_f32_slice(&mut h, &inst.material.emissive);
            h.write_f32(inst.material.checker_scale);
            h.write_u8(u8::from(inst.cast_shadow));
        }

        // Leave the entire v1 byte stream intact on frames without texture state.
        if !self.textures.is_empty()
            || instances.iter().any(|i| {
                let m = &i.material;
                m.base_color_texture.is_some()
                    || m.uv_scale != default_uv_scale()
                    || m.uv_offset != [0.; 2]
            })
        {
            h.write_str("scrim-render-ir-tex-ext-v1");
            h.write_u64(self.textures.len() as u64);
            for (&key, t) in &self.textures {
                h.write_u64(key);
                h.write_u32(t.width());
                h.write_u32(t.height());
                for word in t.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.base_color_texture.is_some());
                if let Some(key) = m.base_color_texture {
                    h.write_u64(key);
                }
                hash_f32_slice(&mut h, &m.uv_scale);
                hash_f32_slice(&mut h, &m.uv_offset);
            }
        }

        // Leave both v1 and tex-ext-v1 byte streams intact when no v2 PBR channel
        // or Linear texture is present.
        if self
            .textures
            .values()
            .any(|t| t.color_space() != TextureColorSpace::Srgb)
            || instances.iter().any(|i| {
                let m = &i.material;
                m.normal_texture.is_some()
                    || m.normal_scale != default_normal_scale()
                    || m.metallic_roughness_texture.is_some()
                    || m.emissive_texture.is_some()
                    || m.alpha_cutoff.is_some()
            })
        {
            h.write_str("scrim-render-ir-pbr-ext-v2");
            h.write_u64(self.textures.len() as u64);
            for (&key, t) in &self.textures {
                h.write_u64(key);
                h.write_u8(match t.color_space() {
                    TextureColorSpace::Srgb => 0,
                    TextureColorSpace::Linear => 1,
                });
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.normal_texture.is_some());
                if let Some(key) = m.normal_texture {
                    h.write_u64(key);
                }
                h.write_f32(m.normal_scale);
                h.write_bool(m.metallic_roughness_texture.is_some());
                if let Some(key) = m.metallic_roughness_texture {
                    h.write_u64(key);
                }
                h.write_bool(m.emissive_texture.is_some());
                if let Some(key) = m.emissive_texture {
                    h.write_u64(key);
                }
                h.write_bool(m.alpha_cutoff.is_some());
                if let Some(cutoff) = m.alpha_cutoff {
                    h.write_f32(cutoff);
                }
            }
        }

        // Leave all v1 / tex-ext-v1 / pbr-ext-v2 byte streams intact when PR #47 post_fx is default.
        if !self.post_fx.is_v2_default() {
            let p = &self.post_fx;
            h.write_str("scrim-render-ir-postfx-v2");
            h.write_bool(p.hdr_pipeline);
            h.write_u8(match p.tonemap {
                TonemapMode::Aces => 0,
                TonemapMode::Reinhard => 1,
                TonemapMode::AgX => 2,
            });
            h.write_f32(p.exposure);
            h.write_bool(p.depth_fog);
            h.write_bool(p.bloom.enabled);
            h.write_f32(p.bloom.threshold);
            h.write_f32(p.bloom.soft_knee);
            h.write_f32(p.bloom.intensity);
            h.write_u8(p.bloom.mip_levels);
            h.write_bool(p.outline.enabled);
            hash_f32_slice(&mut h, &p.outline.color);
            h.write_f32(p.outline.strength);
            h.write_f32(p.outline.depth_threshold);
        }

        // Gated PR 4a surface extension block (preserves all v1/tex/pbr/postfx-v2 digests).
        if instances.iter().any(|i| i.material.has_surface_ext()) {
            h.write_str("scrim-render-ir-surface-ext-v1");
            for inst in instances {
                let m = &inst.material;
                h.write_f32(m.sss_strength);
                h.write_f32(m.sss_curvature);
                hash_f32_slice(&mut h, &m.fuzz_color);
                h.write_f32(m.fuzz_strength);
                h.write_bool(m.micro_detail_texture.is_some());
                if let Some(key) = m.micro_detail_texture {
                    h.write_u64(key);
                }
                h.write_f32(m.micro_detail_scale);
                h.write_f32(m.micro_detail_strength);
            }
        }

        // Gated PR 4a post-FX quality extension block (preserves all PR #47 digests).
        if !self.post_fx.is_quality_default() {
            let p = &self.post_fx;
            h.write_str("scrim-render-ir-postfx-quality-v1");
            h.write_bool(p.contact_ao.enabled);
            h.write_f32(p.contact_ao.radius_px);
            h.write_f32(p.contact_ao.world_radius);
            h.write_f32(p.contact_ao.bias);
            h.write_f32(p.contact_ao.strength);
            h.write_bool(p.ssgi.enabled);
            h.write_f32(p.ssgi.radius_px);
            h.write_f32(p.ssgi.intensity);
            h.write_f32(p.ssgi.depth_falloff);
            h.write_bool(p.dof.enabled);
            h.write_f32(p.dof.focus_dist);
            h.write_f32(p.dof.focus_range);
            h.write_f32(p.dof.max_blur_px);
            h.write_bool(p.spatial_aa.enabled);
            h.write_f32(p.spatial_aa.strength);
            h.write_f32(p.spatial_aa.edge_threshold);
            hash_f32_slice(&mut h, &p.tint_key);
            h.write_bool(p.dither);
        }

        // Gated PR 3 skinning extension block (preserves all 22 prior golden digests).
        if !self.skin_palettes.is_empty()
            || !self.skin_influences.is_empty()
            || instances.iter().any(|i| i.skin_palette.is_some())
        {
            h.write_str("scrim-render-ir-skin-ext-v1");
            h.write_u64(self.skin_palettes.len() as u64);
            for (&key, pal) in &self.skin_palettes {
                h.write_u64(key);
                h.write_u64(pal.bone_count() as u64);
                for word in pal.content_hash() {
                    h.write_u64(word);
                }
            }
            h.write_u64(self.skin_influences.len() as u64);
            for (name, inf) in &self.skin_influences {
                h.write_str(name);
                h.write_u64(inf.len() as u64);
                for word in inf.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                h.write_bool(inst.skin_palette.is_some());
                if let Some(key) = inst.skin_palette {
                    h.write_u64(key);
                }
            }
        }

        // Gated M8.3b-A Layer 4 contact shading block (preserves all 26 prior golden digests).
        if instances.iter().any(|i| i.material.has_contact_shading()) {
            h.write_str("scrim-render-ir-contact-shading-v1");
            for inst in instances {
                let cs = &inst.material.contact_shading;
                h.write_f32(cs.blanch_intensity);
                h.write_f32(cs.shear_norm);
                h.write_f32(cs.crease_darkening);
                h.write_f32(cs.motion_fold_slope);
                h.write_f32(cs.contact_ao_weight);
                h.write_f32(cs.tension_norm);
                h.write_f32(cs.subcutaneous_contrast);
                h.write_f32(cs.fold_frequency);
            }
        }

        // Gated Issue #66 horizontal planar reflection block (preserves all 29 prior golden digests).
        if self.planar_reflection.is_some()
            || instances
                .iter()
                .any(|i| i.material.reflection_strength != 0.0)
        {
            h.write_str("scrim-render-ir-planar-reflection-v1");
            h.write_bool(self.planar_reflection.is_some());
            if let Some(refl) = self.planar_reflection {
                h.write_f32(refl.plane_y);
                h.write_f32(refl.resolution_scale);
                h.write_f32(refl.clip_bias);
                h.write_f32(refl.distortion_scale);
            }
            for inst in instances {
                h.write_f32(inst.material.reflection_strength);
            }
        }
        if let Some(refl) = self.planar_reflection
            && refl.filter_mips > 0
        {
            h.write_str("scrim-render-ir-planar-reflection-filter-v1");
            h.write_u32(refl.filter_mips);
        }

        // Gated Issue #67 HDR local fog volumes + sun shafts block (preserves all 29 prior golden digests).
        if !self.local_fog_volumes.is_empty() || !self.post_fx.is_atmosphere_default() {
            h.write_str("scrim-render-ir-atmosphere-v1");
            h.write_bool(self.post_fx.fog_max_distance.is_some());
            if let Some(d) = self.post_fx.fog_max_distance {
                h.write_f32(d);
            }
            let ss = &self.post_fx.sun_shafts;
            h.write_bool(ss.enabled);
            h.write_f32(ss.intensity);
            h.write_f32(ss.density);
            h.write_f32(ss.anisotropy);
            h.write_f32(ss.max_distance);
            h.write_u32(ss.steps);
            h.write_u64(self.local_fog_volumes.len() as u64);
            for vol in &self.local_fog_volumes {
                hash_vec3(&mut h, vol.center);
                hash_vec3(&mut h, vol.radii);
                hash_f32_slice(&mut h, &vol.color);
                h.write_f32(vol.density);
                h.write_f32(vol.falloff);
            }
        }

        // Gated Issue #112 bloom spread block (preserves all 29 prior golden digests when spread == 1.0).
        if !is_default_bloom_spread(&self.post_fx.bloom.spread) {
            h.write_str("scrim-render-ir-bloom-spread-v1");
            h.write_f32(self.post_fx.bloom.spread);
        }

        // Gated Issue #114 rectangular LTC area lights block (preserves all 29 prior golden digests when empty).
        if !self.area_lights.is_empty() {
            h.write_str("scrim-render-ir-area-lights-v1");
            h.write_u64(self.area_lights.len() as u64);
            for al in &self.area_lights {
                hash_vec3(&mut h, al.position);
                h.write_f32(al.rotation.x);
                h.write_f32(al.rotation.y);
                h.write_f32(al.rotation.z);
                h.write_f32(al.rotation.w);
                hash_f32_slice(&mut h, &al.half_extents);
                hash_f32_slice(&mut h, &al.color);
                h.write_f32(al.intensity);
                h.write_bool(al.two_sided);
            }
        }

        // Gated Issue #121 bounded SurfaceShader block (preserves all 30 prior golden digests when unused).
        if !self.surface_shaders.is_empty()
            || instances
                .iter()
                .any(|i| i.material.has_surface_shader_state())
        {
            h.write_str("scrim-render-ir-surface-shader-v1");
            h.write_u64(self.surface_shaders.len() as u64);
            for (&key, shader) in &self.surface_shaders {
                h.write_u64(key);
                h.write_u64(shader.byte_size() as u64);
                for word in shader.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.surface_shader.is_some());
                if let Some(key) = m.surface_shader {
                    h.write_u64(key);
                }
                for row in &m.surface_params {
                    hash_f32_slice(&mut h, row);
                }
            }
        }

        // Gated Issue #142 PreparedMesh block (O(1) per mesh; preserves all 30 prior golden digests when empty).
        if !self.prepared_meshes.is_empty() {
            h.write_str("scrim-render-ir-prepared-meshes-v1");
            h.write_u64(self.prepared_meshes.len() as u64);
            for (name, pm) in &self.prepared_meshes {
                h.write_str(name);
                h.write_u64(pm.vertex_count() as u64);
                h.write_u64(pm.index_count() as u64);
                for word in pm.ir_content_hash() {
                    h.write_u64(word);
                }
            }
        }

        // Gated Issue #149 static diffuse lightmap block (preserves all 30 prior golden digests when unused).
        if !self.lightmap_uvs.is_empty()
            || instances.iter().any(|i| i.material.has_lightmap_config())
        {
            h.write_str("scrim-render-ir-lightmap-v1");
            h.write_u64(self.lightmap_uvs.len() as u64);
            for (name, lm) in &self.lightmap_uvs {
                h.write_str(name);
                h.write_u64(lm.len() as u64);
                for word in lm.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.lightmap_texture.is_some());
                if let Some(key) = m.lightmap_texture {
                    h.write_u64(key);
                }
                hash_f32_slice(&mut h, &m.lightmap_uv_scale);
                hash_f32_slice(&mut h, &m.lightmap_uv_offset);
                h.write_f32(m.lightmap_intensity);
            }
        }

        // Gated Issue #165 per-instance L1 diffuse irradiance block (preserves all 30 prior golden digests when unused).
        if instances.iter().any(|i| i.diffuse_irradiance.is_some()) {
            h.write_str("scrim-render-ir-instance-diffuse-l1-v1");
            for inst in instances {
                h.write_bool(inst.diffuse_irradiance.is_some());
                if let Some(irr) = inst.diffuse_irradiance {
                    hash_f32_slice(&mut h, &irr.r);
                    hash_f32_slice(&mut h, &irr.g);
                    hash_f32_slice(&mut h, &irr.b);
                }
            }
        }

        // Gated Issue #146 stateless baked octahedral reflection probe block (O(1); preserves all 37 prior golden digests when None).
        if let Some(probe) = &self.reflection_probe {
            h.write_str("scrim-render-ir-reflection-probe-v1");
            hash_vec3(&mut h, probe.position);
            h.write_bool(probe.box_bounds.is_some());
            if let Some(bounds) = probe.box_bounds {
                hash_vec3(&mut h, bounds.min);
                hash_vec3(&mut h, bounds.max);
            }
            h.write_f32(probe.intensity);
            h.write_u32(probe.data.base_size());
            h.write_u32(probe.data.mip_levels());
            for word in probe.data.content_hash() {
                h.write_u64(word);
            }
        }

        // Gated Issue #168 depth-aware transmission/refraction block (preserves all 39 prior golden digests when default).
        if instances.iter().any(|i| i.material.has_transmission()) {
            h.write_str("scrim-render-ir-transmission-v1");
            for inst in instances {
                let tr = &inst.material.transmission;
                h.write_f32(tr.factor);
                h.write_f32(tr.ior);
                h.write_f32(tr.thickness);
                hash_f32_slice(&mut h, &tr.attenuation_color);
            }
        }

        // Gated Issue #298 Beer-Lambert transmission attenuation_distance block (preserves all 57 prior golden digests when None).
        if instances
            .iter()
            .any(|i| i.material.transmission.attenuation_distance.is_some())
        {
            h.write_str("scrim-render-ir-transmission-attenuation-distance-v1");
            for inst in instances {
                match inst.material.transmission.attenuation_distance {
                    Some(dist) => {
                        h.write_u8(1);
                        h.write_f32(dist);
                    }
                    None => h.write_u8(0),
                }
            }
        }

        // Gated Issue #222 directional light filter (cookie/gobo) block (preserves all 43 prior golden digests when None).
        if let Some(filter) = self.sun.light_filter {
            h.write_str("scrim-render-ir-sun-light-filter-v1");
            h.write_u64(filter.texture);
            hash_vec3(&mut h, filter.center);
            hash_vec3(&mut h, filter.u_axis);
            hash_vec3(&mut h, filter.v_axis);
            h.write_bool(filter.one_sided);
        }

        // Gated Issue #224 shared world-space linear surface field block (preserves all 44 prior golden digests when None).
        if let Some(field) = self.surface_field {
            h.write_str("scrim-render-ir-surface-field-v1");
            h.write_u64(field.texture);
            hash_vec3(&mut h, field.origin);
            hash_vec3(&mut h, field.u_axis);
            hash_vec3(&mut h, field.v_axis);
        }

        // Gated Issue #156 stateless 4x hardware MSAA block (preserves all 47 prior golden digests when 1).
        if self.post_fx.msaa_samples != 1 {
            h.write_str("scrim-render-ir-msaa-v1");
            h.write_u32(self.post_fx.msaa_samples);
        }

        // Gated Issue #256 opt-in texture mipmap block (preserves all 51 prior golden digests when unused).
        if self.textures.values().any(|t| t.generate_mips()) {
            h.write_str("scrim-render-ir-texture-mips-v1");
            h.write_u64(self.textures.len() as u64);
            for (&key, t) in &self.textures {
                h.write_u64(key);
                h.write_bool(t.generate_mips());
            }
        }
        format!("{:016x}", h.finish())
    }
}
