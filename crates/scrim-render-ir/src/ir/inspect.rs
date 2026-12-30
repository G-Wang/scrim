//! On-demand structured JSON inspection (`Frame::to_inspect_json`) for coding-agent framing checks.

use super::{Frame, PreparedFrame, ProjectedInstance};
use crate::mesh::Aabb;
use crate::surface_shader::{MAX_FRAME_SURFACE_SHADERS, MAX_SURFACE_SHADERS};
use scrim_core::glam::Vec3;
use scrim_core::{Error, Value};
use serde_json::json;
use std::collections::BTreeSet;

impl Frame {
    /// Emits a structured JSON inspection snapshot (camera, lights, `ir_hash`,
    /// scene bounds, and per-instance projected screen-space bounding boxes) for
    /// coding agents to verify visual framing and spatial placement numerically.
    pub fn to_inspect_json(&self, width: u32, height: u32) -> Result<Value, Error> {
        PreparedFrame::prepare(self)?.to_inspect_json(width, height)
    }

    #[doc(hidden)]
    pub fn inspect_projected(
        &self,
        width: u32,
        height: u32,
        ir_hash: &str,
        projected: &[ProjectedInstance],
    ) -> Value {
        let scene_aabb = if let Some(first) = projected.first() {
            let mut b = first.world_aabb;
            for p in &projected[1..] {
                b = b.union(p.world_aabb);
            }
            b
        } else {
            Aabb {
                min: Vec3::splat(-5.0),
                max: Vec3::splat(5.0),
            }
        };
        let visible_count = projected.iter().filter(|p| p.on_screen).count();
        let instances_json: Vec<Value> = projected
            .iter()
            .zip(&self.instances)
            .map(|(p, inst)| {
                let mut m = serde_json::Map::new();
                m.insert("id".into(), json!(p.id));
                m.insert("skin_palette".into(), json!(inst.skin_palette));
                if let Some(irr) = inst.diffuse_irradiance {
                    m.insert("diffuse_irradiance".into(), json!(irr));
                }
                if let Some(shader_key) = inst.material.surface_shader {
                    m.insert("surface_shader".into(), json!(shader_key));
                }
                if inst.material.has_surface_shader_state() {
                    let params = inst
                        .material
                        .surface_params
                        .map(|row| row.map(|v| if v == 0.0 { 0.0 } else { v }));
                    m.insert("surface_params".into(), json!(params));
                }
                m.insert(
                    "base_color_texture".into(),
                    json!(inst.material.base_color_texture),
                );
                m.insert("normal_texture".into(), json!(inst.material.normal_texture));
                m.insert("normal_scale".into(), json!(inst.material.normal_scale));
                m.insert(
                    "metallic_roughness_texture".into(),
                    json!(inst.material.metallic_roughness_texture),
                );
                m.insert(
                    "emissive_texture".into(),
                    json!(inst.material.emissive_texture),
                );
                m.insert(
                    "micro_detail_texture".into(),
                    json!(inst.material.micro_detail_texture),
                );
                m.insert(
                    "micro_detail_scale".into(),
                    json!(inst.material.micro_detail_scale),
                );
                m.insert(
                    "micro_detail_strength".into(),
                    json!(inst.material.micro_detail_strength),
                );
                m.insert(
                    "lightmap_texture".into(),
                    json!(inst.material.lightmap_texture),
                );
                m.insert(
                    "lightmap_uv_scale".into(),
                    json!(inst.material.lightmap_uv_scale),
                );
                m.insert(
                    "lightmap_uv_offset".into(),
                    json!(inst.material.lightmap_uv_offset),
                );
                m.insert(
                    "lightmap_intensity".into(),
                    json!(inst.material.lightmap_intensity),
                );
                m.insert("sss_strength".into(), json!(inst.material.sss_strength));
                m.insert("sss_curvature".into(), json!(inst.material.sss_curvature));
                m.insert("fuzz_color".into(), json!(inst.material.fuzz_color));
                m.insert("fuzz_strength".into(), json!(inst.material.fuzz_strength));
                m.insert(
                    "contact_shading".into(),
                    json!(inst.material.contact_shading),
                );
                m.insert(
                    "reflection_strength".into(),
                    json!(inst.material.reflection_strength),
                );
                m.insert("alpha_cutoff".into(), json!(inst.material.alpha_cutoff));
                m.insert("uv_scale".into(), json!(inst.material.uv_scale));
                m.insert("uv_offset".into(), json!(inst.material.uv_offset));
                m.insert("label".into(), json!(p.label));
                m.insert("on_screen".into(), json!(p.on_screen));
                m.insert("clipped".into(), json!(p.clipped));
                m.insert("depth_min".into(), json!(p.depth_min));
                m.insert("depth_max".into(), json!(p.depth_max));
                m.insert("screen_bbox".into(), json!(p.screen_bbox));
                m.insert("coverage_pct".into(), json!(p.coverage_pct));
                m.insert(
                    "world_aabb".into(),
                    json!({
                        "min": p.world_aabb.min.to_array(),
                        "max": p.world_aabb.max.to_array(),
                    }),
                );
                Value::Object(m)
            })
            .collect();
        let skin_palettes_json: Vec<Value> = self
            .skin_palettes
            .iter()
            .map(|(key, pal)| {
                json!({
                    "key": key,
                    "bone_count": pal.bone_count(),
                    "content_hash": format!("{:016x}{:016x}", pal.content_hash()[0], pal.content_hash()[1]),
                })
            })
            .collect();
        let mut report = json!({
            "tick": self.tick,
            "elapsed_s": self.elapsed_s,
            "viewport": [width, height],
            "ir_hash": ir_hash,
            "camera": {
                "eye": self.camera.eye.to_array(),
                "target": self.camera.target.to_array(),
                "up": self.camera.up.to_array(),
                "fov_y_deg": self.camera.fov_y_deg,
                "near": self.camera.near,
                "far": self.camera.far,
            },
            "environment": {
                "sky_top": self.environment.sky_top,
                "sky_horizon": self.environment.sky_horizon,
                "ground_color": self.environment.ground_color,
                "ambient_intensity": self.environment.ambient_intensity,
                "fog_color": self.environment.fog_color,
                "fog_density": self.environment.fog_density,
                "transparent_background": self.environment.transparent_background,
            },
            "sun": {
                "direction": self.sun.direction.to_array(),
                "color": self.sun.color,
                "intensity": self.sun.intensity,
                "casts_shadow": self.sun.casts_shadow,
                "shadow_bounds": self.sun.shadow_bounds,
                "shadow_bias": self.sun.shadow_bias,
            },
            "post_fx": self.post_fx,
            "planar_reflection": self.planar_reflection,
            "local_fog_volumes": self.local_fog_volumes,
            "area_light_count": self.area_lights.len(),
            "area_lights": self.area_lights,
            "point_light_count": self.point_lights.len(),
            "custom_mesh_count": self.custom_meshes.len() + self.prepared_meshes.len(),
            "skin_palette_count": self.skin_palettes.len(),
            "skin_palettes": skin_palettes_json,
            "skin_influence_count": self.skin_influences.len(),
            "lightmap_uv_count": self.lightmap_uvs.len(),
            "texture_count": self.textures.len(),
            "textures": self.textures.iter().map(|(key, tex)| {
                let mut entry = json!({
                    "key": key,
                    "width": tex.width(),
                    "height": tex.height(),
                    "byte_size": tex.byte_size(),
                    "color_space": tex.color_space(),
                    "has_alpha": tex.has_alpha(),
                    "content_hash": format!("{:016x}{:016x}", tex.content_hash()[0], tex.content_hash()[1]),
                });
                if tex.generate_mips() {
                    entry["generate_mips"] = json!(true);
                    entry["mip_level_count"] = json!(tex.mip_level_count());
                    entry["resident_byte_size"] = json!(tex.resident_byte_size());
                }
                entry
            }).collect::<Vec<_>>(),
            "instance_count": self.instances.len(),
            "visible_instance_count": visible_count,
            "scene_aabb": {
                "min": scene_aabb.min.to_array(),
                "max": scene_aabb.max.to_array(),
            },
            "instances": instances_json,
        });
        if let Some(cascade) = self.sun.shadow_cascade {
            report["sun"]["shadow_cascade"] = json!(cascade);
        }
        if let Some(filter) = self.sun.light_filter {
            report["sun"]["light_filter"] = json!(filter);
        }
        if let Some(field) = self.surface_field {
            report["surface_field"] = json!(field);
        }
        if !self.surface_shaders.is_empty()
            || self
                .instances
                .iter()
                .any(|i| i.material.surface_shader.is_some())
        {
            let referenced_shaders: BTreeSet<u64> = self
                .instances
                .iter()
                .filter_map(|i| i.material.surface_shader)
                .filter(|k| self.surface_shaders.contains_key(k))
                .collect();
            report["surface_shader_count"] = json!(self.surface_shaders.len());
            report["referenced_surface_shader_count"] = json!(referenced_shaders.len());
            report["max_surface_shaders"] = json!(MAX_SURFACE_SHADERS);
            report["max_frame_surface_shaders"] = json!(MAX_FRAME_SURFACE_SHADERS);
            report["surface_shaders"] = json!(
                self.surface_shaders
                    .iter()
                    .map(|(key, shader)| {
                        let hash = shader.content_hash();
                        json!({
                            "key": key,
                            "byte_size": shader.byte_size(),
                            "referenced": referenced_shaders.contains(key),
                            "content_hash": format!("{:016x}{:016x}", hash[0], hash[1]),
                        })
                    })
                    .collect::<Vec<_>>()
            );
        }
        if let Some(cue) = &self.occluded_highlight {
            report["occluded_highlight"] = json!(cue);
        }
        if let Some(probe) = &self.reflection_probe {
            let hash = probe.data.content_hash();
            report["reflection_probe"] = json!({
                "position": probe.position.to_array(),
                "box_bounds": probe.box_bounds,
                "intensity": probe.intensity,
                "base_size": probe.data.base_size(),
                "mip_levels": probe.data.mip_levels(),
                "byte_size": probe.data.byte_size(),
                "content_hash": format!("{:016x}{:016x}", hash[0], hash[1]),
            });
        }
        let transmission_instances = self
            .instances
            .iter()
            .filter(|i| i.material.transmission.is_active())
            .count();
        if transmission_instances > 0 {
            report["transmission_instances"] = json!(transmission_instances);
        }
        report
    }
}
