use scrim_core::{
    App, Bindings, Command, Config, Cooldown, Ctx, DecodeCtx, Entity, Error, Field,
    GlobalTransform, InputEvent, Parent, Reflect, Tail, Transform, World, drive_at, join_mut,
    join3_mut, reflect, reflect_enum, set_object,
};
use scrim_math::colour::{bt601, bt601_f32, rec709, rec709_f32, y_of};
use scrim_math::dmath;
use scrim_math::glam::{IVec2, UVec2, Vec2, Vec3, Vec4};
use scrim_math::hash::{Fnv1a64, content_key};
use scrim_math::rng::{Rng, SplitMix};
use scrim_math::spatial::{
    PickCamera, SQuat, Xform, angle_between, angle_to, axis_angle, dot4, dot4_vec, length4,
    length4_vec, lerp, limit2, looking_at, move_toward, move_toward3, nlerp, normalize4,
    normalize4_vec, orthonormalized, quat_from_axis_angle, quat_from_rotation_arc,
    quat_from_rotation_x, quat_from_rotation_y, quat_from_rotation_z, quat_mul, quat_rotate_vec3,
    rotation, signed_angle_to, slerp, smoothstep, vec2_from_angle, wrap,
};
use scrim_math::stats::{median, median_high, percentile};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;

pub const SCHEMA_VERSION: u32 = 1;
pub const SUITE_NAME: &str = "scrim-determinism";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashReport {
    pub schema_version: u32,
    pub suite: String,
    pub cases: BTreeMap<String, u64>,
    pub aggregate_hash: u64,
}

impl HashReport {
    pub fn from_cases(
        suite: impl Into<String>,
        cases: BTreeMap<String, u64>,
    ) -> Result<Self, String> {
        let suite = suite.into();
        if suite.is_empty() {
            return Err("E-DETERMINISM: `suite` must not be empty".to_string());
        }
        if cases.is_empty() {
            return Err("E-DETERMINISM: hash report must contain at least one case".to_string());
        }
        if cases.keys().any(|k| k.is_empty()) {
            return Err("E-DETERMINISM: case name must not be empty".to_string());
        }
        let aggregate_hash = compute_aggregate(SCHEMA_VERSION, &suite, &cases);
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            suite,
            cases,
            aggregate_hash,
        })
    }

    /// Emits architecture-independent canonical JSON (no timestamps, hostnames,
    /// or CPU arch fields) so byte-level diffs across `x86_64` and `arm64` stay exact.
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"schema_version\": {},\n", self.schema_version));
        out.push_str(&format!("  \"suite\": \"{}\",\n", escape_json(&self.suite)));
        out.push_str(&format!(
            "  \"aggregate_hash\": \"{:016x}\",\n",
            self.aggregate_hash
        ));
        out.push_str("  \"cases\": {\n");
        let len = self.cases.len();
        for (i, (name, digest)) in self.cases.iter().enumerate() {
            let comma = if i + 1 < len { "," } else { "" };
            out.push_str(&format!(
                "    \"{}\": \"{:016x}\"{comma}\n",
                escape_json(name),
                digest
            ));
        }
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Strictly parses canonical hash JSON, rejecting:
    /// - unknown or duplicate keys
    /// - invalid JSON numbers (e.g. leading zeros like `01`) or non-canonical escapes (`\/`)
    /// - empty `suite` or `cases`, unsupported `schema_version`
    /// - tampered `aggregate_hash`
    /// - any non-canonical formatting (CRLF, extra whitespace, unsorted keys)
    pub fn parse_canonical_json(input: &str) -> Result<Self, String> {
        let mut p = JsonParser::new(input);
        p.expect_char('{')?;

        let mut schema_version: Option<u32> = None;
        let mut suite: Option<String> = None;
        let mut aggregate_hash: Option<u64> = None;
        let mut cases: Option<BTreeMap<String, u64>> = None;

        p.skip_ws();
        if p.peek() == Some('}') {
            return Err("E-DETERMINISM: empty hash JSON object".to_string());
        }

        loop {
            let key = p.parse_string()?;
            p.expect_char(':')?;
            match key.as_str() {
                "schema_version" => {
                    if schema_version.is_some() {
                        return Err("E-DETERMINISM: duplicate `schema_version` field".to_string());
                    }
                    schema_version = Some(p.parse_u32()?);
                }
                "suite" => {
                    if suite.is_some() {
                        return Err("E-DETERMINISM: duplicate `suite` field".to_string());
                    }
                    suite = Some(p.parse_string()?);
                }
                "aggregate_hash" => {
                    if aggregate_hash.is_some() {
                        return Err("E-DETERMINISM: duplicate `aggregate_hash` field".to_string());
                    }
                    let hex = p.parse_string()?;
                    aggregate_hash = Some(parse_hex_u64(&hex, "aggregate_hash")?);
                }
                "cases" => {
                    if cases.is_some() {
                        return Err("E-DETERMINISM: duplicate `cases` field".to_string());
                    }
                    cases = Some(p.parse_cases_map()?);
                }
                other => {
                    return Err(format!("E-DETERMINISM: unexpected JSON key `{other}`"));
                }
            }

            p.skip_ws();
            match p.peek() {
                Some(',') => {
                    p.bump();
                }
                Some('}') => {
                    p.bump();
                    break;
                }
                _ => {
                    return Err(format!(
                        "E-DETERMINISM: expected `,` or `}}` at byte {}",
                        p.pos
                    ));
                }
            }
        }

        p.skip_ws();
        if !p.is_eof() {
            return Err(format!(
                "E-DETERMINISM: trailing characters at byte {}",
                p.pos
            ));
        }

        let schema_version =
            schema_version.ok_or_else(|| "E-DETERMINISM: missing `schema_version`".to_string())?;
        if schema_version != SCHEMA_VERSION {
            return Err(format!(
                "E-DETERMINISM: unsupported schema_version {schema_version} (expected {SCHEMA_VERSION})"
            ));
        }
        let suite = suite.ok_or_else(|| "E-DETERMINISM: missing `suite`".to_string())?;
        if suite.is_empty() {
            return Err("E-DETERMINISM: `suite` must not be empty".to_string());
        }
        let aggregate_hash =
            aggregate_hash.ok_or_else(|| "E-DETERMINISM: missing `aggregate_hash`".to_string())?;
        let cases = cases.ok_or_else(|| "E-DETERMINISM: missing `cases`".to_string())?;
        if cases.is_empty() {
            return Err("E-DETERMINISM: `cases` must not be empty".to_string());
        }

        let expected_agg = compute_aggregate(schema_version, &suite, &cases);
        if aggregate_hash != expected_agg {
            return Err(format!(
                "E-DETERMINISM: aggregate_hash mismatch (file has `{aggregate_hash:016x}`, recomputed `{expected_agg:016x}`)"
            ));
        }

        let report = Self {
            schema_version,
            suite,
            cases,
            aggregate_hash,
        };

        let canonical = report.to_canonical_json();
        if canonical != input {
            let loc = first_diff_location(&canonical, input);
            return Err(format!(
                "E-DETERMINISM: hash JSON is not in canonical format (first difference at {loc})"
            ));
        }

        Ok(report)
    }
}

fn compute_aggregate(schema_version: u32, suite: &str, cases: &BTreeMap<String, u64>) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_u32(schema_version);
    h.write_u64(suite.len() as u64);
    h.write_bytes(suite.as_bytes());
    h.write_u64(cases.len() as u64);
    for (name, &digest) in cases {
        h.write_u64(name.len() as u64);
        h.write_bytes(name.as_bytes());
        h.write_u64(digest);
    }
    h.finish()
}

fn first_diff_location(a: &str, b: &str) -> String {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, (&x, &y)) in ab.iter().zip(bb.iter()).enumerate() {
        if x != y {
            return format!("byte {idx} (line {line}, col {col})");
        }
        if x == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    let idx = ab.len().min(bb.len());
    format!(
        "byte {idx} (line {line}, col {col}, length {} vs {})",
        ab.len(),
        bb.len()
    )
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn parse_hex_u64(s: &str, field: &str) -> Result<u64, String> {
    if s.len() != 16 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!(
            "E-DETERMINISM: `{field}` must be 16 lowercase hex chars, got `{s}`"
        ));
    }
    u64::from_str_radix(s, 16).map_err(|e| format!("E-DETERMINISM: invalid hex for `{field}`: {e}"))
}

struct JsonParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn expect_char(&mut self, expected: char) -> Result<(), String> {
        self.skip_ws();
        let start = self.pos;
        match self.bump() {
            Some(c) if c == expected => Ok(()),
            Some(c) => Err(format!(
                "E-DETERMINISM: expected `{expected}`, found `{c}` at byte {start}"
            )),
            None => Err(format!(
                "E-DETERMINISM: unexpected EOF waiting for `{expected}`"
            )),
        }
    }

    fn parse_u32(&mut self) -> Result<u32, String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!(
                "E-DETERMINISM: expected unsigned integer at byte {start}"
            ));
        }
        let digits = &self.src[start..self.pos];
        if digits.len() > 1 && digits.starts_with('0') {
            return Err(format!(
                "E-DETERMINISM: leading zeros are invalid JSON at byte {start}"
            ));
        }
        digits
            .parse::<u32>()
            .map_err(|e| format!("E-DETERMINISM: invalid u32 at byte {start}: {e}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_char('"')?;
        let mut out = String::new();
        while let Some(ch) = self.peek() {
            let ch_pos = self.pos;
            self.bump();
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc_pos = self.pos;
                    let esc = self
                        .bump()
                        .ok_or_else(|| "E-DETERMINISM: unterminated string escape".to_string())?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let hex_start = self.pos;
                            let hex = self.src.get(hex_start..hex_start + 4).ok_or_else(|| {
                                format!("E-DETERMINISM: truncated \\u escape at byte {esc_pos}")
                            })?;
                            if !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                                return Err(format!(
                                    "E-DETERMINISM: non-canonical \\u escape `\\u{hex}` at byte {esc_pos}"
                                ));
                            }
                            let code = u32::from_str_radix(hex, 16).map_err(|e| {
                                format!("E-DETERMINISM: invalid \\u escape at byte {esc_pos}: {e}")
                            })?;
                            // Only canonical control chars (< 0x20, excluding \n/\r/\t) use \u00xx.
                            if code >= 0x20 || matches!(code, 0x09 | 0x0a | 0x0d) {
                                return Err(format!(
                                    "E-DETERMINISM: non-canonical \\u escape `\\u{hex}` at byte {esc_pos}"
                                ));
                            }
                            self.pos += 4;
                            let decoded = char::from_u32(code).ok_or_else(|| {
                                format!("E-DETERMINISM: invalid Unicode scalar at byte {esc_pos}")
                            })?;
                            out.push(decoded);
                        }
                        other => {
                            return Err(format!(
                                "E-DETERMINISM: unsupported escape `\\{other}` at byte {esc_pos}"
                            ));
                        }
                    }
                }
                c if (c as u32) < 0x20 => {
                    return Err(format!(
                        "E-DETERMINISM: unescaped control character at byte {ch_pos}"
                    ));
                }
                c => out.push(c),
            }
        }
        Err("E-DETERMINISM: unterminated JSON string".to_string())
    }

    fn parse_cases_map(&mut self) -> Result<BTreeMap<String, u64>, String> {
        self.expect_char('{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.bump();
            return Ok(map);
        }
        loop {
            let name = self.parse_string()?;
            if name.is_empty() {
                return Err("E-DETERMINISM: case name must not be empty".to_string());
            }
            self.expect_char(':')?;
            let hex = self.parse_string()?;
            let digest = parse_hex_u64(&hex, &name)?;
            if map.insert(name.clone(), digest).is_some() {
                return Err(format!("E-DETERMINISM: duplicate case `{name}`"));
            }
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(format!(
                        "E-DETERMINISM: expected `,` or `}}` in `cases` at byte {}",
                        self.pos
                    ));
                }
            }
        }
        Ok(map)
    }
}

/// Runs the workspace cross-architecture determinism suite.
///
/// Milestones M1+ append math, ECS, replay, and fuzz cases here so CI
/// continuously asserts `x86_64 == arm64` bit-exact parity across `dev` and `release`.
pub fn run_suite() -> Result<HashReport, String> {
    let mut cases = BTreeMap::new();
    cases.insert("m0::fnv1a_le_u64".to_string(), case_fnv1a_le_u64());
    cases.insert(
        "m0::ieee754_canonical_floats".to_string(),
        case_ieee754_canonical_floats(),
    );
    cases.insert("m0::xoshiro256ss_10k".to_string(), case_xoshiro256ss_10k());
    cases.insert(
        "m1::dmath_transcendentals_100k".to_string(),
        case_m1_dmath_transcendentals_100k(),
    );
    cases.insert(
        "m1::spatial_transforms_20k".to_string(),
        case_m1_spatial_transforms_20k(),
    );
    cases.insert(
        "m1::rng_stats_colour_20k".to_string(),
        case_m1_rng_stats_colour_20k(),
    );
    cases.insert(
        "m2::reflect_codec_and_hash".to_string(),
        case_m2_reflect_codec_and_hash(),
    );
    cases.insert(
        "m2::world_ecs_and_events".to_string(),
        case_m2_world_ecs_and_events(),
    );
    cases.insert(
        "m2::sim_schedule_and_parallel".to_string(),
        case_m2_sim_schedule_and_parallel(),
    );
    cases.insert(
        "m2::monkey_fuzz_10k_and_replay".to_string(),
        case_m2_monkey_fuzz_10k_and_replay(),
    );
    cases.insert(
        "m4::render_ir_projection_and_hash".to_string(),
        case_m4_render_ir_projection_and_hash(),
    );
    cases.insert("render::loft".to_string(), case_render_loft());
    cases.insert(
        "m5::physics_deterministic_world_and_snapshot".to_string(),
        case_m5_physics_deterministic_world_and_snapshot(),
    );
    cases.insert(
        "m5::nav_mesh_pathfinding_crowd_and_snapshot".to_string(),
        case_m5_nav_mesh_pathfinding_crowd_and_snapshot(),
    );
    cases.insert(
        "m5::anim_skeleton_blend_ik_spring_and_snapshot".to_string(),
        case_m5_anim_skeleton_blend_ik_spring_and_snapshot(),
    );
    cases.insert(
        "m5::stream_chunk_residency_budgets_and_snapshot".to_string(),
        case_m5_stream_chunk_residency_budgets_and_snapshot(),
    );
    cases.insert(
        "m6::audio_dsp_voices_wav_and_snapshot".to_string(),
        case_m6_audio_dsp_voices_wav_and_snapshot(),
    );
    cases.insert(
        "m6::ui_layout_focus_raster_and_snapshot".to_string(),
        case_m6_ui_layout_focus_raster_and_snapshot(),
    );
    cases.insert(
        "m7::pbr_material_ir_hash".to_string(),
        case_m7_pbr_material_ir_hash(),
    );
    cases.insert("m7::post_fx_ir_hash".to_string(), case_m7_post_fx_ir_hash());
    cases.insert(
        "m7::sss_lut_and_postfx_quality_hash".to_string(),
        case_m7_sss_lut_and_postfx_quality_hash(),
    );
    cases.insert(
        "m7::instancing_and_skinning_ir_hash".to_string(),
        case_m7_instancing_and_skinning_ir_hash(),
    );
    cases.insert(
        "m7::ltc_area_lights_hash".to_string(),
        case_m7_ltc_area_lights_hash(),
    );
    cases.insert(
        "m8::anim_retarget_adapter_hash".to_string(),
        case_m8_anim_retarget_adapter_hash(),
    );
    cases.insert(
        "m8::sdf_constraints_and_fit_hash".to_string(),
        case_m8_sdf_constraints_and_fit_hash(),
    );
    cases.insert(
        "m8::anim_contact_solver_hash".to_string(),
        case_m8_anim_contact_solver_hash(),
    );
    cases.insert(
        "m8::soft_pad_and_hill_mtu_hash".to_string(),
        case_m8_soft_pad_and_hill_mtu_hash(),
    );
    cases.insert(
        "m8::dqs_skinning_and_contact_shading_hash".to_string(),
        case_m8_dqs_skinning_and_contact_shading_hash(),
    );
    cases.insert(
        "m8::soft_tissue_fem_hash".to_string(),
        case_m8_soft_tissue_fem_hash(),
    );
    cases.insert(
        "m8::gltf_importer_hash".to_string(),
        case_m8_gltf_importer_hash(),
    );
    cases.insert(
        "m8::render_ir_v2_extensions_hash".to_string(),
        case_m8_render_ir_v2_extensions_hash(),
    );
    cases.insert(
        "m8::physics_contact_impulse_trace_hash".to_string(),
        case_m8_physics_contact_impulse_trace_hash(),
    );
    cases.insert(
        "m8::prepared_skin_validation_hash".to_string(),
        case_m8_prepared_skin_validation_hash(),
    );
    cases.insert(
        "m8::gltf_jpeg_importer_hash".to_string(),
        case_m8_gltf_jpeg_importer_hash(),
    );
    cases.insert(
        "m8::scrim_kit_cross_crate_hash".to_string(),
        case_m8_scrim_kit_cross_crate_hash(),
    );
    cases.insert(
        "m8::render_ir_point_lights_32_hash".to_string(),
        case_m8_render_ir_point_lights_32_hash(),
    );
    cases.insert(
        "m8::render_ir_sun_shadow_cascade_hash".to_string(),
        case_m8_render_ir_sun_shadow_cascade_hash(),
    );
    cases.insert(
        "m8::render_ir_reflection_probe_hash".to_string(),
        case_m8_render_ir_reflection_probe_hash(),
    );
    cases.insert(
        "m8::physics_sweep_capsule_sphere_hash".to_string(),
        case_m8_physics_sweep_capsule_sphere_hash(),
    );
    cases.insert(
        "m8::render_ir_transmission_refraction_hash".to_string(),
        case_m8_render_ir_transmission_refraction_hash(),
    );
    cases.insert(
        "m8::anim_socket_pivot_ik_hash".to_string(),
        case_m8_anim_socket_pivot_ik_hash(),
    );
    cases.insert(
        "m8::render_ir_loft_concave_cap_hash".to_string(),
        case_m8_render_ir_loft_concave_cap_hash(),
    );
    cases.insert(
        "m8::ui_glyph_atlas_hash".to_string(),
        case_m8_ui_glyph_atlas_hash(),
    );
    cases.insert(
        "m8::render_ir_sun_light_filter_hash".to_string(),
        case_m8_render_ir_sun_light_filter_hash(),
    );
    cases.insert(
        "m8::render_ir_surface_field_hash".to_string(),
        case_m8_render_ir_surface_field_hash(),
    );
    cases.insert(
        "m8::render_ir_surface_shader_budget_hash".to_string(),
        case_m8_render_ir_surface_shader_budget_hash(),
    );
    cases.insert(
        "m8::physics_substep_contact_event_hash".to_string(),
        case_m8_physics_substep_contact_event_hash(),
    );
    cases.insert(
        "m8::render_ir_msaa_4x_hash".to_string(),
        case_m8_render_ir_msaa_4x_hash(),
    );
    cases.insert(
        "m8::physics_distance_constraint_hash".to_string(),
        case_m8_physics_distance_constraint_hash(),
    );
    cases.insert(
        "m8::anim_paired_socket_ik_hash".to_string(),
        case_m8_anim_paired_socket_ik_hash(),
    );
    cases.insert(
        "m8::core_plugin_order_edge_hash".to_string(),
        case_m8_core_plugin_order_edge_hash(),
    );
    cases.insert(
        "m8::render_ir_texture_mips_hash".to_string(),
        case_m8_render_ir_texture_mips_hash(),
    );
    cases.insert(
        "m8::anim_angular_motion_hash".to_string(),
        case_m8_anim_angular_motion_hash(),
    );
    cases.insert(
        "m8::core_snapshot_layout_id_hash".to_string(),
        case_m8_core_snapshot_layout_id_hash(),
    );
    cases.insert(
        "m8::nav_graceful_stop_hash".to_string(),
        case_m8_nav_graceful_stop_hash(),
    );
    cases.insert(
        "m8::nav_cylinder_tangent_repath_hash".to_string(),
        case_m8_nav_cylinder_tangent_repath_hash(),
    );
    cases.insert(
        "m8::render_ir_custom_mesh_budget_hash".to_string(),
        case_m8_render_ir_custom_mesh_budget_hash(),
    );
    cases.insert(
        "m8::render_ir_transmission_absorption_hash".to_string(),
        case_m8_render_ir_transmission_absorption_hash(),
    );
    cases.insert(
        "m8::anim_joint_angle_measurements_hash".to_string(),
        case_m8_anim_joint_angle_measurements_hash(),
    );
    cases.insert(
        "m8::nav_pinched_corner_clearance_hash".to_string(),
        case_m8_nav_pinched_corner_clearance_hash(),
    );
    cases.insert(
        "m8::kit_surface_authoring_hash".to_string(),
        case_m8_kit_surface_authoring_hash(),
    );
    cases.insert(
        "m8::anim_socket_swing_ik_hash".to_string(),
        case_m8_anim_socket_swing_ik_hash(),
    );
    cases.insert(
        "m8::nav_nearest_clear_point_hash".to_string(),
        case_m8_nav_nearest_clear_point_hash(),
    );
    cases.insert(
        "m8::nav_obstacle_filter_hash".to_string(),
        case_m8_nav_obstacle_filter_hash(),
    );
    HashReport::from_cases(SUITE_NAME, cases)
}

fn case_fnv1a_le_u64() -> u64 {
    let mut sm = SplitMix::new(0x5343_5249_4d5f_4d30); // "SCRIM_M0"
    let mut h = Fnv1a64::new();
    for _ in 0..1_024 {
        h.write_u64(sm.next_u64());
    }
    h.finish()
}

fn case_ieee754_canonical_floats() -> u64 {
    let mut h = Fnv1a64::new();
    let edge_f32 = [
        0.0_f32,
        -0.0_f32,
        -2.0_f32 * 0.0_f32,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0_f32,
        -1.0_f32,
        1.0_f32 / 3.0_f32,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_1234), // non-canonical qNaN
        f32::from_bits(0xffc0_9999), // negative qNaN
        f32::from_bits(0x7f80_0001), // signaling NaN
    ];
    for x in edge_f32 {
        h.write_f32(x);
    }

    let edge_f64 = [
        0.0_f64,
        -0.0_f64,
        -2.0_f64 * 0.0_f64,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0_f64 / 3.0_f64,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff8_1234_5678_9abc), // non-canonical qNaN
        f64::from_bits(0xfff8_abcd_0001_0002), // negative qNaN
        f64::from_bits(0x7ff0_0000_0000_0001), // signaling NaN
    ];
    for x in edge_f64 {
        h.write_f64(x);
    }

    // Strict non-fused IEEE-754 scalar arithmetic including non-dyadic division
    // and subnormal attenuation.
    let mut acc_f32 = 0.25_f32;
    let mut acc_f64 = 0.25_f64;
    let mut sub_f32 = f32::MIN_POSITIVE;
    for i in 1..=2_048u32 {
        let denom = (i as f32) + 0.3_f32;
        acc_f32 = (acc_f32 * 0.997_f32) + (1.0_f32 / denom) - 0.1_f32;
        sub_f32 *= 0.5_f32;
        h.write_f32(acc_f32);
        h.write_f32(sub_f32);

        let denom64 = f64::from(i) + 0.3_f64;
        acc_f64 = (acc_f64 * 0.997_f64) + (1.0_f64 / denom64) - 0.1_f64;
        h.write_f64(acc_f64);
    }
    h.finish()
}

fn case_xoshiro256ss_10k() -> u64 {
    let mut rng = Rng::from_seed(0x5343_5249_4d5f_4d30);
    let mut h = Fnv1a64::new();
    for _ in 0..10_000 {
        h.write_u64(rng.next_u64());
    }
    h.finish()
}

/// 110,000+ deterministic scalar math operations spanning every `dmath` function,
/// huge Payne-Hanek angles up to ±f32::MAX, subnormals, signed zeros, and signaling NaNs.
fn case_m1_dmath_transcendentals_100k() -> u64 {
    let mut sm = SplitMix::new(0x5343_5249_4d5f_4d31); // "SCRIM_M1"
    let mut h = Fnv1a64::new();

    // Exact raw-bit checks for signed-zero and signaling-NaN sensitivity across SSE/NEON.
    let snan32 = black_box(f32::from_bits(0xffa0_0020));
    let snan64 = black_box(f64::from_bits(0xfff0_0000_0000_0020));
    for raw in [
        dmath::sin(-0.0).to_bits(),
        dmath::cos(-0.0).to_bits(),
        dmath::tan(-0.0).to_bits(),
        dmath::atan(-0.0).to_bits(),
        dmath::atan2(-0.0, -1.0).to_bits(),
        dmath::atan2(-0.0, 0.0).to_bits(),
        dmath::atan2(f32::INFINITY, f32::NEG_INFINITY).to_bits(),
        dmath::cbrt(-0.0).to_bits(),
        dmath::powf(0.0, 0.0).to_bits(),
        dmath::powf(-0.0, 3.0).to_bits(),
        dmath::powf(-0.0, 4.0).to_bits(),
        dmath::powf(-0.0, -3.0).to_bits(),
        dmath::min(0.0, -0.0).to_bits(),
        dmath::min(-0.0, 0.0).to_bits(),
        dmath::max(0.0, -0.0).to_bits(),
        dmath::max(-0.0, 0.0).to_bits(),
        dmath::min(snan32, 1.0).to_bits(),
        dmath::min(1.0, snan32).to_bits(),
        dmath::max(snan32, -0.0).to_bits(),
        dmath::clamp(-0.0, 0.0, 1.0).to_bits(),
        dmath::powi(-1.0, i32::MIN).to_bits(),
        dmath::hypot(f32::INFINITY, snan32).to_bits(),
    ] {
        h.write_u32(raw);
    }
    h.write_u64(dmath::min_f64(0.0, -0.0).to_bits());
    h.write_u64(dmath::max_f64(0.0, -0.0).to_bits());
    h.write_u64(dmath::min_f64(snan64, 3.0).to_bits());
    h.write_u64(dmath::max_f64(3.0, snan64).to_bits());
    h.write_u64(dmath::clamp_f64(-0.0, 0.0, 1.0).to_bits());

    // 5,000 iterations × 21 scalar calls (23 hashed outputs) = 105,000+ operations.
    for i in 0..5_000u32 {
        let a = sm.range(-50.0, 50.0);
        let b = sm.range(-12.0, 12.0);
        let u = sm.range(-1.05, 1.05);

        // Cover every large Payne-Hanek exponent from 2^20 up to ±f32::MAX.
        let sign = (i & 1) << 31;
        let exp_big = 147u32 + (i % 108);
        let mant_big = (sm.next_u64() as u32) & 0x007f_ffff;
        let big = f32::from_bits(sign | (exp_big << 23) | mant_big);

        // Positive values spanning subnormals through 1e20.
        let pos = if (i & 63) == 0 {
            f32::from_bits(1 + (i % 1024))
        } else {
            let exp_pos = 60u32 + (i % 130);
            let mant_pos = (sm.next_u64() as u32) & 0x007f_ffff;
            f32::from_bits((exp_pos << 23) | mant_pos)
        };
        let n = ((i % 101) as i32) - 50;

        let (sa, ca) = dmath::sin_cos(a);
        let (sb, cb) = dmath::sin_cos(big);
        h.write_f32(sa);
        h.write_f32(ca);
        h.write_f32(dmath::tan(a));
        h.write_f32(sb);
        h.write_f32(cb);
        h.write_f32(dmath::atan(a));
        h.write_f32(dmath::atan2(a, b));
        h.write_f32(dmath::asin(u));
        h.write_f32(dmath::acos(u));
        h.write_f32(dmath::asin_clamped(u));
        h.write_f32(dmath::acos_clamped(u));
        h.write_f32(dmath::exp(b));
        h.write_f32(dmath::exp2(b));
        h.write_f32(dmath::ln(pos));
        h.write_f32(dmath::log2(pos));
        h.write_f32(dmath::log10(pos));
        h.write_f32(dmath::powf(a, b * 0.25));
        h.write_f32(dmath::powi(a * 0.1, n));
        h.write_f32(dmath::hypot(a, pos * 1e-10));
        h.write_f32(dmath::cbrt(a * 100.0));
        h.write_f32(dmath::min(a, b));
        h.write_f32(dmath::max(a, b));
        h.write_f32(dmath::clamp(a, -10.0, 10.0));
    }

    h.finish()
}

/// 20,000+ deterministic 3D spatial, quaternion, transform, and camera-picking operations.
fn case_m1_spatial_transforms_20k() -> u64 {
    let mut sm = SplitMix::new(0x5343_5249_4d5f_5350); // "SCRIM_SP"
    let mut h = Fnv1a64::new();

    for i in 0..2_000u32 {
        let ax = Vec3::new(
            sm.range(-1.0, 1.0),
            sm.range(-1.0, 1.0),
            sm.range(-1.0, 1.0),
        )
        .normalize_or(Vec3::Y);
        let bx = Vec3::new(
            sm.range(-1.0, 1.0),
            sm.range(-1.0, 1.0),
            sm.range(-1.0, 1.0),
        )
        .normalize_or(Vec3::X);
        let ang1 = sm.range(-10.0, 10.0);
        let ang2 = sm.range(-10.0, 10.0);
        let t = sm.f32();

        let qa = quat_from_axis_angle(ax, ang1);
        let qb = match i % 3 {
            0 => quat_from_rotation_x(ang2),
            1 => quat_from_rotation_y(ang2),
            _ => quat_from_rotation_z(ang2),
        };
        let qm = quat_mul(qa, qb);
        let qrot = quat_rotate_vec3(qa, bx);
        let qs = slerp(qa, qb, t);
        let qn = nlerp(qa, qb, t);
        let qarc = quat_from_rotation_arc(ax, bx);

        h.write_f32(dot4(qa, qb));
        h.write_f32(length4(qm));
        h.write_quat(normalize4(qm));
        h.write_quat(qs);
        h.write_quat(qn);
        h.write_f32(angle_between(qa, qb));
        h.write_quat(qarc);
        h.write_vec3(qrot);

        let v4a = Vec4::new(ax.x, ax.y, ax.z, ang1);
        let v4b = Vec4::new(bx.x, bx.y, bx.z, ang2);
        h.write_f32(dot4_vec(v4a, v4b));
        h.write_f32(length4_vec(v4a));
        h.write_vec4(normalize4_vec(v4a));

        let sq_a = SQuat::from_glam(qa);
        let sq_b = SQuat::from_glam(qb);
        let sq_s = sq_a.slerp_to(sq_b, t).normalized();
        h.write_vec3(sq_s.axis());
        h.write_f32(sq_s.angle());
        h.write_vec3(sq_s.rotate_vec3(bx));

        let m1 = axis_angle(ax, ang1);
        let m2 = looking_at(bx, Vec3::Y);
        let mr = rotation(orthonormalized(m1));
        let xf1 = Xform::new(m1, ax * 5.0);
        let xf2 = Xform::new(m2, bx * -3.0);
        let xf_mid = xf1.interpolate(&xf2, t);
        let xf_comp = xf1.then(&xf2);
        let (pq, po) = xf_mid.parts();
        h.write_quat(mr.to_glam());
        h.write_quat(pq);
        h.write_vec3(po);
        h.write_vec3(xf_comp.point(Vec3::new(1.0, -2.0, 3.0)));
        if let Some(inv) = xf1.try_inverse() {
            h.write_vec3(inv.point(ax * 5.0));
        }

        h.write_vec2(vec2_from_angle(ang1));
        h.write_f32(angle_to(ax, bx));
        h.write_f32(signed_angle_to(ax, bx, Vec3::Y));
        h.write_f32(move_toward(ang1, ang2, t));
        h.write_vec3(move_toward3(ax, bx, t));
        h.write_f32(wrap(ang1, -std::f32::consts::PI, std::f32::consts::PI));
        h.write_f32(smoothstep(-1.0, 1.0, u_from(t)));
        h.write_vec2(limit2(Vec2::new(ang1, ang2), 2.5));
        h.write_f32(lerp(ang1, ang2, t));

        if (i & 7) == 0 {
            let cam = PickCamera::new(
                Vec3::new(ax.x * 10.0, 15.0 + t * 5.0, 12.0),
                Vec3::new(bx.x * 2.0, 0.0, bx.z * 2.0),
                45.0,
                16.0 / 9.0,
            );
            let ray = cam.ray(t, 1.0 - t);
            h.write_vec3(ray.dir);
            if let Some(g) = ray.ground(0.0) {
                h.write_vec3(g);
            }
            if let Some(hf) = ray.heightfield(|x, z| 0.5 * dmath::sin(x * 0.2 + z * 0.2), 0.5, 80.0)
            {
                h.write_vec3(hf);
            }
            if let Some((pu, pv)) = cam.project(Vec3::new(bx.x, 0.0, bx.z)) {
                h.write_f32(pu);
                h.write_f32(pv);
            }
        }
    }

    h.finish()
}

#[inline]
fn u_from(t: f32) -> f32 {
    t * 2.0 - 1.0
}

/// 20,000+ deterministic RNG, order-statistics, luminance, and content-key operations.
fn case_m1_rng_stats_colour_20k() -> u64 {
    let mut h = Fnv1a64::new();
    let mut r_main = Rng::stream(0x5343_5249_4d5f_5247, "physics");
    let mut r_keyed = Rng::keyed(0x5343_5249_4d5f_5247, &[1, 42, 999]);
    let mut samples_f64 = [0.0f64; 32];
    let mut samples_f32 = [0.0f32; 32];

    for round in 0..500u32 {
        for slot in 0..32usize {
            let u = r_main.f32();
            let v = r_keyed.range(-100.0, 100.0);
            samples_f32[slot] = v;
            samples_f64[slot] = f64::from(u) * 1000.0 - f64::from(v);
        }
        let bounds = [1u32, 3, 7, 100, 1_000_003, u32::MAX];
        for &n in &bounds {
            h.write_u32(r_main.below(n));
        }
        h.write_bool(r_main.bool());
        h.write_bool(r_main.chance(0.37));

        if let Some(m) = median(&mut samples_f64) {
            h.write_f64(m);
        }
        if let Some(p95) = percentile(&samples_f64, 0.95) {
            h.write_f64(p95);
        }
        if let Some(mh32) = median_high(&mut samples_f32) {
            h.write_f32(mh32);
        }

        let r = (round & 0xff) as u8;
        let g = ((round.wrapping_mul(73)) & 0xff) as u8;
        let b = ((round.wrapping_mul(197)) & 0xff) as u8;
        h.write_u8(y_of(r, g, b));
        let rgb64 = [
            f64::from(r) / 255.0,
            f64::from(g) / 255.0,
            f64::from(b) / 255.0,
        ];
        let rgb32 = [
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
        ];
        h.write_f64(rec709(rgb64));
        h.write_f64(bt601(rgb64));
        h.write_f32(rec709_f32(rgb32));
        h.write_f32(bt601_f32(rgb32));
    }

    let ck = content_key(&[b"scrim-math", b"m1", &h.finish().to_le_bytes()]);
    h.write_str(&ck);
    h.finish()
}

reflect_enum! {
    enum M2Phase { Idle, Move, Act }
}

reflect! {
    struct M2Vital {
        pub hp: u32 ["hp"] [0..=1000] = 100,
        pub ratio: f32 [0.0..=1.0] = 0.7,
    }
}

reflect! {
    struct M2ActorRecord {
        pub id: u64 [0..=18_446_744_073_709_551_615],
        pub tick: i64 [-1_000_000..=1_000_000],
        pub pos: Vec3 ["m"] [-500.0..=500.0],
        pub orient: SQuat,
        pub xf: Xform,
        pub cell: IVec2 [-256..=256],
        pub tile: UVec2 [0..=256],
        pub phase: M2Phase,
        pub vital: M2Vital,
        pub weights: [f32; 3] [-10.0..=10.0],
        pub tags: Vec<u16> [0..=4095],
        pub note: Option<String>,
        pub active: bool,
    }
}

/// 5,000 deterministic reflection, JSON/binary round-trip, range validation, and
/// streaming canonical hash operations exercising `scrim-core` M2.1.
fn case_m2_reflect_codec_and_hash() -> u64 {
    let mut sm = SplitMix::new(0x5343_5249_4d5f_4d32); // "SCRIM_M2"
    let mut h = Fnv1a64::new();

    h.write_str(&M2ActorRecord::schema());

    for i in 0..5_000u32 {
        let mut rec = M2ActorRecord::default();
        let angle = sm.range(-std::f32::consts::PI, std::f32::consts::PI);
        let q = quat_from_rotation_y(angle);
        let xf = Xform::new(
            axis_angle(Vec3::Y, angle),
            Vec3::new(sm.range(-20.0, 20.0), 0.0, sm.range(-20.0, 20.0)),
        );
        let phase_name = M2Phase::VARIANTS[(i % 3) as usize];
        let note = if (i & 3) == 0 {
            json!(null)
        } else {
            json!(format!("actor_{i}"))
        };

        let patch = json!({
            "id": sm.next_u64(),
            "tick": (i as i64) - 2_500,
            "pos": [sm.range(-100.0, 100.0), sm.range(-50.0, 50.0), sm.range(-100.0, 100.0)],
            "orient": [q.x, q.y, q.z, q.w],
            "xf": xf.to_json(),
            "cell": [((i % 201) as i32) - 100, -((i % 97) as i32)],
            "tile": [i % 257, (i.wrapping_mul(7)) % 257],
            "phase": phase_name,
            "vital": { "hp": i % 1001, "ratio": if (i & 1) == 0 { 0.7_f32 } else { 0.3_f32 } },
            "weights": [sm.range(-10.0, 10.0), -0.0_f32, sm.range(-10.0, 10.0)],
            "tags": [(i % 4096) as u16, ((i.wrapping_mul(13)) % 4096) as u16],
            "note": note,
            "active": (i & 1) == 0,
        });
        set_object(&mut rec, &patch).expect("valid deterministic M2ActorRecord patch");
        assert!(rec.non_finite().is_none());
        assert!(rec.out_of_range().is_none());

        // Exercise binary lossless round-trip.
        let bytes = rec.to_bytes();
        let bin_rt = M2ActorRecord::from_bytes(&bytes).expect("binary round-trip");
        assert_eq!(bin_rt, rec);

        // Exercise JSON round-trip on every 10th record.
        if (i % 10) == 0 {
            let json_rt =
                M2ActorRecord::from_json(&Reflect::to_json(&rec)).expect("JSON round-trip");
            assert_eq!(json_rt, rec);

            // Confirm invalid nested range keeps E-RANGE and leaves record untouched.
            let err = rec
                .set("vital", &json!({ "hp": 1001, "ratio": 0.5 }))
                .unwrap_err();
            assert_eq!(err.code, "E-RANGE");
            assert_eq!(rec, bin_rt);
        }

        h.write_u64(rec.canonical_hash());
        h.write_u64(bytes.len() as u64);
    }

    h.finish()
}

reflect! {
    struct EcsPos {
        pub p: Vec3 ["m"] [-10_000.0..=10_000.0] = Vec3::ZERO,
    }
}

reflect! {
    struct EcsVel {
        pub v: Vec3 ["m/s"] [-500.0..=500.0] = Vec3::ZERO,
    }
}

reflect! {
    struct EcsHp {
        pub hp: u32 ["hp"] [0..=1000] = 100,
    }
}

reflect! {
    struct EcsRules {
        pub damping: f32 [0.5..=1.0] = 0.98,
        pub tick_damage: u32 [0..=50] = 3,
    }
}

reflect! {
    struct EcsHit {
        pub target: Entity,
        pub remaining: u32 [0..=1000] = 0,
    }
}

/// 1,000-tick deterministic ECS workload exercising sparse-set columns, LIFO
/// generational reuse, O(1)-hint `join_mut`/`join3_mut`, change stamps, namespaced
/// stores, opaque stores, event windows/cursors, atomic snapshots, and streaming hashes.
fn case_m2_world_ecs_and_events() -> u64 {
    let build_world = || {
        let mut w = World::new();
        w.register_component::<EcsPos>().unwrap();
        w.register_component::<EcsVel>().unwrap();
        w.register_component_in::<EcsHp>("combat").unwrap();
        w.register_resource_in("combat", EcsRules::default())
            .unwrap();
        w.register_event_in::<EcsHit>("combat").unwrap();
        w.register_opaque(
            "sim::checksum",
            0u64,
            Arc::new(|v: &u64| v.to_le_bytes().to_vec()),
            Arc::new(|b: &[u8]| {
                if b.len() != 8 {
                    return Err(Error::snapshot("expected 8 bytes for sim::checksum"));
                }
                Ok(u64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
            }),
        )
        .unwrap();
        w
    };

    let mut w = build_world();
    let mut w_cursor = build_world();
    let mut cur = w_cursor
        .event_cursor::<EcsHit>(Tail::Seconds(5.0), 0, 0.0, 60, 0)
        .unwrap();

    let mut rng = Rng::from_seed(0x5343_5249_4d5f_4d32);
    let mut h = Fnv1a64::new();
    let dt = 1.0_f64 / 60.0_f64;
    let dt32 = 1.0_f32 / 60.0_f32;
    let mut run_id = 1u64;

    for tick in 0..1_000u64 {
        let now = (tick as f64) * dt;
        w.new_tick(tick, now);
        w_cursor.new_tick(tick, now);

        // Spawn up to 48 live entities with deterministic initial kinematics.
        if w.live_entities() < 48 {
            let p = EcsPos {
                p: Vec3::new(rng.range(-50.0, 50.0), 0.0, rng.range(-50.0, 50.0)),
            };
            let v = EcsVel {
                v: Vec3::new(rng.range(-8.0, 8.0), 0.0, rng.range(-8.0, 8.0)),
            };
            let hp = EcsHp {
                hp: 30 + rng.below(120),
            };
            for target_w in [&mut w, &mut w_cursor] {
                target_w.set_now_all(run_id);
                let e = target_w.spawn();
                target_w.insert(e, p.clone());
                target_w.insert(e, v.clone());
                target_w.insert(e, hp.clone());
            }
            run_id += 1;
        }

        // Integrate positions (`join_mut`) and apply damping + damage (`join3_mut`).
        let (damping, dmg) = {
            let r = w.resource::<EcsRules>();
            (r.damping, r.tick_damage)
        };
        for target_w in [&mut w, &mut w_cursor] {
            target_w.set_now_all(run_id);
            {
                let vels = target_w.column::<EcsVel>();
                let mut poss = target_w.column_mut::<EcsPos>();
                for (_, vel, mut pos) in join_mut(&vels, &mut poss) {
                    pos.p += vel.v * dt32;
                }
            }
            let mut hits = Vec::new();
            let mut dead = Vec::new();
            {
                let poss = target_w.column::<EcsPos>();
                let vels = target_w.column::<EcsVel>();
                let mut hps = target_w.column_mut::<EcsHp>();
                for (ent, pos, vel, mut hp) in join3_mut(&poss, &vels, &mut hps) {
                    let speed_sq = vel.v.length_squared();
                    if pos.p.x > 0.0 || speed_sq > 10.0 {
                        hp.hp = hp.hp.saturating_sub(dmg);
                        hits.push(EcsHit {
                            target: ent,
                            remaining: hp.hp,
                        });
                        if hp.hp == 0 {
                            dead.push(ent);
                        }
                    }
                }
            }
            {
                let mut vels = target_w.column_mut::<EcsVel>();
                for (_, mut vel) in vels.iter_mut() {
                    vel.v *= damping;
                }
            }
            let changed_count = target_w.column::<EcsHp>().iter_changed(run_id - 1).count() as u64;
            {
                let mut acc = target_w.opaque_mut::<u64>();
                *acc = acc.wrapping_add(changed_count.wrapping_mul(31) ^ tick);
            }
            for hit in hits {
                target_w.send_event(tick, now, hit).unwrap();
            }
            for d in dead {
                target_w.despawn(d);
            }
        }
        run_id += 1;

        // Every 50 ticks: assert cursor hash invariance + atomic snapshot/tail round-trip parity.
        if tick % 50 == 49 {
            let h_main = w.canonical_hash();
            assert_eq!(h_main, w_cursor.canonical_hash());
            let _drained = w_cursor.events_since(&mut cur, now, 60, 0).unwrap();

            let snap = w_cursor.to_bytes();
            let tail = w_cursor.put_tail();
            let mut rt = build_world();
            rt.from_bytes(&snap).unwrap();
            assert_eq!(rt.canonical_hash(), h_main);
            if !tail.is_empty() {
                rt.take_tail_with(&tail, &mut DecodeCtx::default()).unwrap();
                assert_eq!(rt.canonical_hash(), h_main);
                assert_eq!(
                    rt.events::<EcsHit>().retained_len(),
                    w_cursor.events::<EcsHit>().retained_len()
                );
                let mut rt_cur = rt
                    .event_cursor::<EcsHit>(Tail::Seconds(5.0), tick, now, 60, 0)
                    .unwrap();
                let mut src_cur = w_cursor
                    .event_cursor::<EcsHit>(Tail::Seconds(5.0), tick, now, 60, 0)
                    .unwrap();
                assert_eq!(
                    rt.events_since(&mut rt_cur, now, 60, 0).unwrap(),
                    w_cursor.events_since(&mut src_cur, now, 60, 0).unwrap()
                );
            }
            h.write_u64(h_main);
            h.write_u64(rt.entity_hash());
        }
    }

    h.write_u64(w.canonical_hash());
    h.finish()
}

reflect! {
    struct SimAgent {
        pub vel: Vec3 ["m/s"] [-50.0..=50.0] = Vec3::ZERO,
        pub cd: Cooldown,
        pub energy: u32 [0..=1000] = 100,
    }
}

reflect! {
    struct SimPulse {
        pub who: Entity,
        pub energy: u32 [0..=1000] = 0,
    }
}

reflect! {
    struct SimOrder {
        pub boost: f32 [-5.0..=5.0] = 0.0,
    }
}

reflect! {
    struct SimStats {
        pub pulses: u32 = 0,
        pub beats: u32 = 0,
        pub spawns: u32 = 0,
        pub sub_steps: u32 = 0,
    }
}

/// 240-tick deterministic `App`/`Sim` workload exercising TOML schedules,
/// `.spawns()`, `substeps = 4`, `core::transforms` parent hierarchies,
/// `Cooldown`, `Ctx::every`, `Ctx::par_each_mut_min` + `RngKey`, `Command`s,
/// `Bindings`, and `drive_at`, asserting serial `steps` == parallel `drive_at`.
fn case_m2_sim_schedule_and_parallel() -> u64 {
    fn init_world(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let root = ctx.spawn()?;
        ctx.insert(root, Transform::from_translation(Vec3::new(1.0, 0.0, -1.0)))?;
        ctx.insert(
            root,
            SimAgent {
                vel: Vec3::new(0.5, 0.0, 0.25),
                cd: Cooldown::new(0.1),
                energy: 500,
            },
        )?;
        for i in 0..64u32 {
            let e = ctx.spawn()?;
            ctx.insert(
                e,
                Transform::from_translation(Vec3::new((i % 8) as f32, 0.0, (i / 8) as f32)),
            )?;
            if i % 4 == 0 {
                ctx.insert(e, Parent { entity: root })?;
            }
            ctx.insert(
                e,
                SimAgent {
                    vel: Vec3::new(dmath::sin(i as f32) * 2.0, 0.0, dmath::cos(i as f32) * 2.0),
                    cd: Cooldown::new(0.05 + ((i % 7) as f32) * 0.03),
                    energy: 100 + (i * 5),
                },
            )?;
        }
        Ok(())
    }

    fn steer_and_spawn(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let dt = ctx.dt();
        let steer = ctx.action("steer");
        let boost: f32 = ctx.commands::<SimOrder>()?.iter().map(|c| c.boost).sum();
        let key = ctx.rng_key();

        let mut agents = ctx.write::<SimAgent>()?;
        let (ents, vals) = agents.parts_mut();
        ctx.par_each_mut_min(vals, 8, |idx, agent| {
            let mut r = key.entity(ents[idx]);
            if agent.cd.advance(dt) {
                agent.vel.x =
                    dmath::clamp(agent.vel.x + steer * 0.4 + r.range(-0.5, 0.5), -20.0, 20.0);
                agent.vel.z =
                    dmath::clamp(agent.vel.z + boost * 0.2 + r.range(-0.5, 0.5), -20.0, 20.0);
                agent.energy = agent.energy.saturating_sub(1);
                agent.cd.start(0.08);
            }
        });
        let count = agents.len();
        drop(agents);

        if ctx.every(0.5, 99) {
            ctx.res_mut::<SimStats>()?.beats += 1;
            if count < 80 {
                let fresh = ctx.spawn()?;
                ctx.insert(fresh, Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)))?;
                ctx.insert(
                    fresh,
                    SimAgent {
                        vel: Vec3::new(1.0, 0.0, -1.0),
                        cd: Cooldown::new(0.1),
                        energy: 250,
                    },
                )?;
                ctx.res_mut::<SimStats>()?.spawns += 1;
                ctx.send(SimPulse {
                    who: fresh,
                    energy: 250,
                })?;
            }
        }
        Ok(())
    }

    fn sub_integrate(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let dt = ctx.dt();
        ctx.res_mut::<SimStats>()?.sub_steps += 1;
        let agents = ctx.read::<SimAgent>()?;
        let mut xforms = ctx.write::<Transform>()?;
        for (_, a, mut xf) in join_mut(&agents, &mut xforms) {
            xf.translation += a.vel * dt;
        }
        Ok(())
    }

    fn count_pulses(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let pulses = ctx.events::<SimPulse>()?;
        let _globals = ctx.read::<GlobalTransform>()?;
        ctx.res_mut::<SimStats>()?.pulses += pulses.len() as u32;
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<SimAgent>()
        .resource(SimStats::default())
        .event::<SimPulse>()
        .action("steer", "Steering axis")
        .command::<SimOrder>("Velocity boost order");
    app.system("sim::init", init_world)
        .writes::<Transform>()
        .writes::<Parent>()
        .writes::<SimAgent>();
    app.system("sim::steer", steer_and_spawn)
        .spawns()
        .writes::<Transform>()
        .writes::<SimAgent>()
        .writes::<SimStats>()
        .emits::<SimPulse>();
    app.system("sim::integrate", sub_integrate)
        .reads::<SimAgent>()
        .writes::<Transform>()
        .writes::<SimStats>();
    app.system("sim::pulses", count_pulses)
        .reads::<SimPulse>()
        .reads::<GlobalTransform>()
        .writes::<SimStats>();
    app.schedule(
        r#"
        startup = ["sim::init"]
        [[tick]]
        name = "sim::steer"
        [[tick]]
        name = "sim::integrate"
        after = ["sim::steer"]
        substeps = 4
        [[tick]]
        name = "core::transforms"
        after = ["sim::integrate"]
        [[tick]]
        name = "sim::pulses"
        after = ["core::transforms"]
        "#,
    )
    .unwrap();

    let cfg_base = Config {
        seed: 0x5343_5249_4d5f_4d33,
        inputs: vec![
            InputEvent {
                tick: 10,
                action: "steer".into(),
                value: 1.0,
            },
            InputEvent {
                tick: 80,
                action: "steer".into(),
                value: -0.75,
            },
            InputEvent {
                tick: 160,
                action: "steer".into(),
                value: 0.0,
            },
        ],
        commands: vec![
            Command {
                tick: 25,
                from: 0,
                name: "sim_order".into(),
                data: json!({ "boost": 2.5 }),
            },
            Command {
                tick: 120,
                from: 0,
                name: "sim_order".into(),
                data: json!({ "boost": -1.5 }),
            },
        ],
        ..Config::default()
    };

    let mut serial = app.build(&cfg_base).unwrap();
    let mut par_cfg = cfg_base;
    par_cfg.parallel = true;
    let mut parallel = app.build(&par_cfg).unwrap();

    // Feed an identical `Bindings` sequence into both sims at tick 0 before stepping.
    let bind_toml = r#"
        [action.steer]
        axes = [{ input = "Pad.LeftX", deadzone = 0.1, curve = 1.5 }]
        [command.sim_order]
        keys = ["Space"]
        data = { boost = 1.25 }
    "#;
    for s in [&mut serial, &mut parallel] {
        let mut b = Bindings::parse(bind_toml).unwrap();
        b.check(s).unwrap();
        b.axis(s, "Pad1.LeftX", 0.65).unwrap();
        b.press(s, "Space", true).unwrap();
    }

    let mut h = Fnv1a64::new();
    let mut par_ticks = 0u64;
    drive_at(&mut parallel, 240, 144.0, &mut |s| {
        par_ticks += 1;
        if s.tick() % 60 == 0 {
            h.write_u64(s.state_hash().unwrap());
        }
    })
    .unwrap();
    assert_eq!(par_ticks, 240);

    serial.steps(240).unwrap();
    let h_serial = serial.state_hash().unwrap();
    let h_par = parallel.state_hash().unwrap();
    assert_eq!(h_serial, h_par, "serial steps != parallel drive_at");
    h.write_u64(h_serial);
    h.finish()
}

/// 10,000-tick multi-system monkey fuzz run exercising `monkey::generate`,
/// `targets_from_commands`, `Checking` invariants, mid-run `Sim::snapshot` +
/// `Sim::restore` (with and without `EventCursor` tail), `Sim::record` +
/// `InputRecord::parse` + `Sim::replay`, and `Sim::diff` parity.
fn case_m2_monkey_fuzz_10k_and_replay() -> u64 {
    use scrim_core::monkey::{self, Params, Target};
    use scrim_core::{Checking, InputRecord, Invariant, Sim};
    use std::collections::BTreeSet;

    reflect_enum! {
        enum FuzzStance {
            Cruise,
            Sprint,
            Brake,
        }
    }
    reflect! {
        struct FuzzUnit {
            pub pos: Vec2 [-10_000.0..=10_000.0] = Vec2::ZERO,
            pub vel: Vec2 [-200.0..=200.0] = Vec2::ZERO,
            pub stance: FuzzStance = FuzzStance::Cruise,
            pub cd: Cooldown,
        }
    }
    reflect! {
        struct FuzzCounter {
            pub orders: u32 = 0,
            pub pings: u32 = 0,
        }
    }
    reflect! {
        struct FuzzPing {
            pub magnitude: f32 [0.0..=500.0] = 1.0,
        }
    }
    reflect! {
        struct FuzzOrder {
            pub stance: FuzzStance = FuzzStance::Cruise,
            pub thrust: f32 [-25.0..=25.0] = 0.0,
        }
    }

    fn init_units(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        for i in 0..8u32 {
            let e = ctx.spawn()?;
            let x = (i as f32) * 3.0 - 10.5;
            ctx.insert(
                e,
                FuzzUnit {
                    pos: Vec2::new(x, 0.5 * (i as f32)),
                    vel: Vec2::new(0.25, -0.1),
                    stance: FuzzStance::Cruise,
                    cd: Cooldown::new(0.1 + (i as f32) * 0.05),
                },
            )?;
            ctx.insert(e, Transform::from_translation(Vec3::new(x, 0.0, 0.0)))?;
        }
        Ok(())
    }

    fn step_units(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let dt = ctx.dt();
        let steer = ctx.action("steer");
        let boost = ctx.action("boost") > 0.5;
        let aim_x = ctx.action("aim_x");
        let nudge = ctx.action("nudge");
        let fire = ctx.pressed("fire");

        let mut cmd_thrust = 0.0_f32;
        let mut cmd_stance = None;
        let mut cnt = ctx.res_mut::<FuzzCounter>()?;
        for c in ctx.commands::<FuzzOrder>()? {
            cmd_thrust += c.thrust;
            cmd_stance = Some(c.stance);
            cnt.orders = cnt.orders.saturating_add(1);
        }
        if fire > 0 {
            cnt.pings = cnt.pings.saturating_add(fire);
        }
        drop(cnt);

        let key = ctx.rng_key();
        let mut units = ctx.write::<FuzzUnit>()?;
        let mut tfs = ctx.write::<Transform>()?;
        for (e, mut u) in units.iter_mut() {
            if let Some(st) = cmd_stance {
                u.stance = st;
            } else if boost {
                u.stance = FuzzStance::Sprint;
            }
            let mult = match u.stance {
                FuzzStance::Cruise => 1.0,
                FuzzStance::Sprint => 1.75,
                FuzzStance::Brake => 0.4,
            };
            let mut erng = key.entity(e);
            let angle = (aim_x - 0.5) * 2.0 + erng.range(-0.1, 0.1);
            let (s, c) = dmath::sin_cos(angle);
            let ax = (steer * 6.0 + cmd_thrust * 0.2 + nudge) * mult + c * 0.5;
            let ay = (if boost { 3.0 } else { -0.5 }) * mult + s * 0.5;
            u.vel.x = dmath::clamp(u.vel.x * 0.96 + ax * dt, -100.0, 100.0);
            u.vel.y = dmath::clamp(u.vel.y * 0.96 + ay * dt, -100.0, 100.0);
            u.pos.x = dmath::clamp(u.pos.x + u.vel.x * dt, -5_000.0, 5_000.0);
            u.pos.y = dmath::clamp(u.pos.y + u.vel.y * dt, -5_000.0, 5_000.0);
            if u.cd.advance(dt) {
                u.cd.start(0.35);
            }
            if let Some(mut tf) = tfs.get_mut(e) {
                tf.translation.x = u.pos.x;
                tf.translation.y = u.pos.y;
            }
        }
        for _ in 0..fire {
            ctx.send(FuzzPing {
                magnitude: dmath::clamp(10.0 + cmd_thrust.abs(), 0.0, 500.0),
            })?;
        }
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<FuzzUnit>()
        .resource(FuzzCounter::default())
        .event::<FuzzPing>()
        .action("fire", "Ping button")
        .action("boost", "Boost button")
        .action("steer", "Steering axis")
        .action("aim_x", "Cursor X")
        .action_delta("nudge", "Delta impulse")
        .command::<FuzzOrder>("Structured stance/thrust order");
    app.system("fuzz::init", init_units)
        .writes::<FuzzUnit>()
        .writes::<Transform>();
    app.system("fuzz::step", step_units)
        .writes::<FuzzUnit>()
        .writes::<Transform>()
        .writes::<FuzzCounter>()
        .emits::<FuzzPing>();
    app.schedule(
        r#"
        startup = ["fuzz::init"]
        [[tick]]
        name = "fuzz::step"
        [[tick]]
        name = "core::transforms"
        after = ["fuzz::step"]
        "#,
    )
    .unwrap();

    let desc = app.describe(&Default::default()).unwrap();
    let mut targets = vec![
        Target::Button("fire".into()),
        Target::Button("boost".into()),
        Target::Axis {
            action: "steer".into(),
            lo: -1.0,
            hi: 1.0,
        },
        Target::Cursor("aim_x".into()),
        Target::Delta {
            action: "nudge".into(),
            lo: -2.0,
            hi: 2.0,
        },
    ];
    targets.extend(monkey::targets_from_commands(
        desc["commands"].as_array().unwrap(),
        &BTreeSet::new(),
    ));

    let events = monkey::generate(
        &targets,
        0x5343_5249_4d5f_4d32,
        &Params {
            ticks: 10_000,
            tick_hz: 60,
            rate: 6.0,
            burst: 0.12,
        },
    );
    let script = monkey::expand(&events);

    let cfg = Config {
        seed: 0x004d_3234_face_b00c,
        inputs: script.inputs,
        commands: script.commands,
        ..Config::default()
    };
    let mut sim = app.build(&cfg).unwrap();
    let mut cursor = Some(sim.event_cursor::<FuzzPing>(Tail::Seconds(2.0)).unwrap());

    let mut inv_nan =
        Checking::new(Invariant::parse_arg("no_nan:every=50").unwrap(), &sim).unwrap();
    let mut inv_bounds = Checking::new(
        Invariant::parse_arg("in_bounds:path=fuzz_unit[*].pos[0],min=-5000,max=5000,every=50")
            .unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_ents = Checking::new(
        Invariant::parse_arg("bounded_entities:path=fuzz_unit,max=8,leak=0,every=50").unwrap(),
        &sim,
    )
    .unwrap();

    let mut h = Fnv1a64::new();
    let mut snap_4k: Option<Vec<u8>> = None;
    let mut snap_7500: Option<Vec<u8>> = None;

    for tick in 1..=10_000u64 {
        sim.step().unwrap();
        assert!(
            !inv_nan.check(&sim).unwrap(),
            "no_nan failed at tick {tick}"
        );
        assert!(
            !inv_bounds.check(&sim).unwrap(),
            "in_bounds failed at tick {tick}"
        );
        assert!(
            !inv_ents.check(&sim).unwrap(),
            "bounded_entities failed at tick {tick}"
        );
        if tick == 4_000 {
            let bytes = sim.try_snapshot().unwrap();
            assert!(bytes.starts_with(b"SCRSNPT2"));
            snap_4k = Some(bytes);
            cursor = None; // drop cursor so tick 7,500 takes a plain SCRSNAP2 snapshot
        }
        if tick == 7_500 {
            let bytes = sim.try_snapshot().unwrap();
            assert!(bytes.starts_with(b"SCRSNAP2"));
            snap_7500 = Some(bytes);
        }
        if tick % 2_500 == 0 {
            h.write_u64(sim.state_hash().unwrap());
        }
    }
    let _ = cursor;
    assert!(inv_nan.pass() && inv_bounds.pass() && inv_ents.pass());

    let final_hash = sim.state_hash().unwrap();

    // 1. Restore tick-4,000 tailed snapshot and finish to tick 10,000: MUST match bit-for-bit!
    let mut from_4k = app.build(&cfg).unwrap();
    from_4k.restore(snap_4k.as_ref().unwrap()).unwrap();
    from_4k.steps(6_000).unwrap();
    assert_eq!(from_4k.state_hash().unwrap(), final_hash);
    assert!(sim.diff(&from_4k).unwrap().is_none());

    // 2. Restore tick-7,500 plain snapshot and finish to tick 10,000: MUST match bit-for-bit!
    let mut from_7500 = app.build(&cfg).unwrap();
    from_7500.restore(snap_7500.as_ref().unwrap()).unwrap();
    from_7500.steps(2_500).unwrap();
    assert_eq!(from_7500.state_hash().unwrap(), final_hash);
    assert!(sim.diff(&from_7500).unwrap().is_none());

    // 3. Full JSON record -> parse -> replay from tick 0 to 10,000: MUST match bit-for-bit!
    let rec_json = serde_json::to_string(&sim.record()).unwrap();
    let parsed_rec = InputRecord::parse(&rec_json).unwrap();
    let replayed = Sim::replay(&app, &parsed_rec, Vec::new(), 10_000).unwrap();
    assert_eq!(replayed.state_hash().unwrap(), final_hash);
    assert!(sim.diff(&replayed).unwrap().is_none());

    h.write_u64(final_hash);
    h.finish()
}

fn case_render_loft() -> u64 {
    use scrim_render::{LoftOptions, LoftSection, LoftVMode, build_loft};
    let rings = [(0., 1.2), (0.25, 0.97), (1.25, 0.8), (1.33, 0.93)].map(|(y, r)| {
        std::array::from_fn::<_, 11, _>(|i| {
            let (s, c) = dmath::sin_cos(std::f32::consts::TAU * i as f32 / 11.);
            Vec3::new(r * c + 0.25 * y, y, -s * r * 0.75)
        })
    });
    let sections = std::array::from_fn::<_, 4, _>(|i| LoftSection {
        positions: &rings[i],
        hard_edge: i == 2,
    });
    let mut h = Fnv1a64::new();
    for v_mode in [LoftVMode::Uniform, LoftVMode::ArcLength] {
        let mesh = build_loft(
            &sections,
            LoftOptions {
                cap_start: true,
                cap_end: true,
                v_mode,
                flip_winding: v_mode == LoftVMode::Uniform,
                ..Default::default()
            },
        )
        .expect("loft");
        h.write_u64(mesh.vertices.len() as u64);
        for v in mesh.vertices {
            for x in v.position.into_iter().chain(v.normal).chain(v.uv) {
                h.write_f32(x);
            }
        }
        h.write_u64(mesh.indices.len() as u64);
        for i in mesh.indices {
            h.write_u32(i);
        }
    }
    h.finish()
}

fn case_m4_render_ir_projection_and_hash() -> u64 {
    use scrim_render::{
        Camera, ContactTile, DirectionalLight, Environment, Frame, FrameSample, Instance, Material,
        MeshData, PointLight, Primitive, RenderedImage, Vertex, VisualCheck, all_passed,
        contact_sheet, evaluate_clip_checks, generate_primitive,
    };

    let mut h = Fnv1a64::new();

    // 1. Deterministic procedural geometry across all 5 primitives.
    let prims = [
        Primitive::cube(1.25, 0.75, 0.5),
        Primitive::sphere(0.65),
        Primitive::cylinder(0.45, 1.1),
        Primitive::capsule(0.35, 0.5),
        Primitive::plane(18.0, 18.0),
    ];
    for prim in &prims {
        let mesh = generate_primitive(prim).expect("generate primitive");
        mesh.validate("xtask-prim").expect("valid primitive");
        h.write_u64(mesh.vertices.len() as u64);
        for v in &mesh.vertices {
            for c in v.position {
                h.write_f32(c);
            }
            for c in v.normal {
                h.write_f32(c);
            }
            for c in v.uv {
                h.write_f32(c);
            }
        }
        h.write_u64(mesh.indices.len() as u64);
        for &idx in &mesh.indices {
            h.write_u32(idx);
        }
    }

    let mut custom_meshes = BTreeMap::new();
    custom_meshes.insert(
        "fin".to_string(),
        MeshData {
            vertices: vec![
                Vertex::new([-0.3, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
                Vertex::new([0.3, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
                Vertex::new([0.0, 0.8, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0]),
            ],
            indices: vec![0, 1, 2],
        },
    );

    // 2. Render IR hash + near-plane clipped projection across 4 simulated camera/rover ticks.
    let mut frames = Vec::with_capacity(4);
    let mut images = Vec::with_capacity(4);
    for step in 0..4u64 {
        let t = (step as f32) * 0.5;
        let frame = Frame {
            tick: step * 15,
            elapsed_s: f64::from(t),
            camera: Camera {
                eye: Vec3::new(dmath::sin(t * 0.4) * 3.0, 6.5, 12.0),
                target: Vec3::new(0.0, 1.0, 0.0),
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.1,
                far: 150.0,
            },
            environment: Environment::default(),
            sun: DirectionalLight::default(),
            point_lights: vec![PointLight {
                position: Vec3::new(0.0, 3.0, -2.0),
                color: [0.3, 0.85, 1.0],
                intensity: 5.0,
                range: 10.0,
                casts_shadow: false,
            }],
            custom_meshes: custom_meshes.clone(),
            textures: Default::default(),
            instances: vec![
                Instance::new(
                    1,
                    "ground",
                    Primitive::plane(20.0, 20.0),
                    Vec3::ZERO,
                    Material::matte(0.2, 0.22, 0.2, 0.85),
                ),
                Instance::new(
                    2,
                    "rover_0",
                    Primitive::cube(0.6, 0.4, 0.5),
                    Vec3::new(-2.0 + t * 2.0, 0.4, 1.5),
                    Material::matte(0.85, 0.3, 0.2, 0.45),
                )
                .with_rotation(quat_from_rotation_y(t * 0.35)),
                Instance::new(
                    3,
                    "pillar",
                    Primitive::cylinder(0.5, 1.4),
                    Vec3::new(0.0, 1.4, -2.5),
                    Material::metal(0.7, 0.72, 0.78, 0.3),
                ),
                Instance::new(
                    4,
                    "beacon_fin",
                    Primitive::Custom("fin".to_string()),
                    Vec3::new(0.0, 2.8, -2.5),
                    Material::emissive(0.25, 0.85, 1.0, 1.5),
                ),
            ],
            post_fx: Default::default(),
            ..Default::default()
        };

        let ir_hex = frame.ir_hash().expect("ir_hash");
        h.write_str(&ir_hex);
        let projected = frame.project_instances(640, 360).expect("project");
        for p in &projected {
            h.write_u64(p.id);
            h.write_u8(u8::from(p.on_screen));
            h.write_u8(u8::from(p.clipped));
            h.write_f32(p.depth_min);
            h.write_f32(p.depth_max);
            h.write_f32(p.coverage_pct);
            if let Some(bb) = p.screen_bbox {
                for c in bb {
                    h.write_f32(c);
                }
            }
        }

        // Synthetic moving tile image for deterministic metrics/diff/PNG/contact-sheet hashing.
        let mut img = RenderedImage::filled(48, 32, [24, 34, 48, 255]).expect("filled");
        for y in 0..32u32 {
            for x in 0..48u32 {
                let r = (((x + (step as u32) * 7) * 5) % 256) as u8;
                let g = ((y * 7 + (step as u32) * 19) % 256) as u8;
                let b = (((x ^ y) * 3) % 256) as u8;
                img.set_pixel(x, y, [r, g, b, 255]);
            }
        }
        let metrics = img.metrics();
        h.write_str(&metrics.pixel_hash);
        h.write_f64(metrics.mean_luma);
        h.write_f64(metrics.luma_std);

        frames.push(frame);
        images.push(img);
    }

    // 3. Visual invariants, ImageDiff, contact sheet, and lossless PNG roundtrip (hash RGBA, not deflate stream).
    let samples: Vec<FrameSample<'_>> = frames
        .iter()
        .zip(&images)
        .map(|(frame, image)| FrameSample { frame, image })
        .collect();
    let results = evaluate_clip_checks(
        &samples,
        &[
            VisualCheck::not_blank(),
            VisualCheck::motion_detected(),
            VisualCheck::SubjectVisible {
                label: "rover*".to_string(),
                min_coverage_pct: 0.5,
                require_unclipped: true,
            },
            VisualCheck::Grounded {
                label: "rover*".to_string(),
                ground_y: 0.0,
                max_gap: 0.01,
                max_penetration: 0.01,
            },
            VisualCheck::NoAabbOverlap {
                label_a: "rover*".to_string(),
                label_b: "pillar".to_string(),
                margin: 0.0,
            },
        ],
    )
    .expect("evaluate clip checks");
    assert!(
        all_passed(&results),
        "M4 xtask visual checks failed: {results:#?}"
    );

    let diff = images[0].diff(&images[3]).expect("image diff");
    h.write_u64(diff.diff_pixels);
    h.write_f64(diff.mean_abs_error);
    h.write_f64(diff.rmse);
    if let Some(psnr) = diff.psnr_db {
        h.write_f64(psnr);
    }

    let tiles: Vec<ContactTile<'_>> = frames
        .iter()
        .zip(&images)
        .map(|(f, img)| ContactTile {
            label: format!("T={:03}", f.tick),
            image: img,
        })
        .collect();
    let sheet = contact_sheet(&tiles, 2, 4).expect("contact sheet");
    let png_bytes = sheet.encode_png().expect("encode png");
    let decoded = RenderedImage::decode_png(&png_bytes).expect("decode png");
    assert_eq!(decoded, sheet);
    h.write_u32(sheet.width());
    h.write_u32(sheet.height());
    h.write_bytes(sheet.rgba());

    h.finish()
}

/// Exercises `scrim-render` v2 extended PBR material channels (`TextureColorSpace::Srgb`
/// & `Linear`, normal/metallic-roughness/emissive maps, `alpha_cutoff`), JSON serde
/// round-trip parity, `ir_hash()` stability, and `to_inspect_json` projection.
fn case_m7_pbr_material_ir_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{Frame, Instance, Material, Primitive, TextureData};

    let mut h = Fnv1a64::new();
    let mut frame = Frame {
        tick: 12,
        elapsed_s: 0.2,
        ..Default::default()
    };
    frame.textures.insert(
        10,
        TextureData::from_rgba_srgb(
            2,
            2,
            [
                220, 180, 140, 255, 200, 160, 120, 255, 180, 140, 100, 0, 240, 200, 160, 255,
            ],
        )
        .expect("srgb base texture"),
    );
    frame.textures.insert(
        20,
        TextureData::from_rgba_linear(2, 1, [200, 140, 230, 255, 60, 128, 220, 255])
            .expect("linear normal texture"),
    );
    frame.textures.insert(
        30,
        TextureData::from_rgba_linear(1, 2, [0, 180, 40, 255, 0, 64, 240, 255])
            .expect("linear metallic-roughness texture"),
    );
    frame.textures.insert(
        40,
        TextureData::from_rgba_srgb(1, 1, [255, 190, 64, 255]).expect("srgb emissive texture"),
    );

    let full_mat = Material::matte(1.0, 1.0, 1.0, 0.85)
        .with_base_color_texture(10, [2.0, -1.0], [0.25, 1.0])
        .with_normal_texture(20, 0.75)
        .with_metallic_roughness_texture(30)
        .with_emissive_texture(40, [1.5, 1.0, 0.5])
        .with_alpha_cutoff(0.5);
    frame.instances.push(Instance::new(
        1,
        "pbr_panel",
        Primitive::plane(2.0, 2.0),
        Vec3::new(0.0, 0.0, 0.0),
        full_mat,
    ));
    frame.instances.push(Instance::new(
        2,
        "pbr_pillar",
        Primitive::cube(0.5, 1.2, 0.5),
        Vec3::new(1.5, 1.2, -1.0),
        Material::metal(0.8, 0.85, 0.9, 0.35)
            .with_normal_texture(20, 1.25)
            .with_uv_transform([3.0, 3.0], [0.0, 0.5]),
    ));

    let ir_hex = frame.ir_hash().expect("pbr ir_hash");
    let json_bytes = serde_json::to_vec(&frame).expect("pbr frame serde");
    let round: Frame = serde_json::from_slice(&json_bytes).expect("pbr frame round-trip");
    assert_eq!(round, frame);
    assert_eq!(round.ir_hash().expect("round ir_hash"), ir_hex);

    let inspect = frame.to_inspect_json(160, 90).expect("pbr to_inspect_json");
    assert_eq!(inspect["ir_hash"].as_str(), Some(ir_hex.as_str()));
    assert_eq!(inspect["texture_count"], 4);

    h.write_str(&ir_hex);
    h.write_u64(json_bytes.len() as u64);
    for inst in &frame.instances {
        h.write_u64(inst.id);
        h.write_f32(inst.material.normal_scale);
        if let Some(c) = inst.material.alpha_cutoff {
            h.write_f32(c);
        }
    }
    h.finish()
}

/// Exercises `scrim-render` v2 opt-in HDR + post-FX Render IR (`PostFxConfig`,
/// `BloomConfig`, `OutlineConfig`, `TonemapMode::{Aces, Reinhard, AgX}`), legacy
/// default-JSON backward compatibility, `ir_hash()` stability, and `to_inspect_json`.
fn case_m7_post_fx_ir_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        BloomConfig, Frame, Instance, Material, OutlineConfig, PostFxConfig, Primitive, TonemapMode,
    };

    let mut h = Fnv1a64::new();
    let base = Frame {
        tick: 24,
        elapsed_s: 0.4,
        instances: vec![
            Instance::new(
                1,
                "floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.3, 0.35, 0.4, 0.8),
            ),
            Instance::new(
                2,
                "beacon",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(0.0, 0.5, 0.0),
                Material::emissive(0.95, 0.45, 0.15, 6.0),
            ),
        ],
        ..Default::default()
    };

    // Default PostFxConfig must omit `post_fx` on the wire and round-trip identically.
    let default_hash = base.ir_hash().expect("default post_fx ir_hash");
    let legacy_val = serde_json::to_value(&base).expect("base json");
    assert!(
        !legacy_val
            .as_object()
            .expect("json obj")
            .contains_key("post_fx")
    );
    let legacy_decoded: Frame = serde_json::from_value(legacy_val).expect("legacy decode");
    assert_eq!(legacy_decoded.ir_hash().expect("legacy hash"), default_hash);
    h.write_str(&default_hash);

    for (idx, mode) in [TonemapMode::Aces, TonemapMode::Reinhard, TonemapMode::AgX]
        .into_iter()
        .enumerate()
    {
        let mut frame = base.clone();
        frame.post_fx = PostFxConfig {
            hdr_pipeline: true,
            tonemap: mode,
            exposure: 0.75 + (idx as f32) * 0.5,
            depth_fog: idx % 2 == 0,
            bloom: BloomConfig {
                enabled: true,
                threshold: 1.0 + (idx as f32) * 0.25,
                soft_knee: 0.5,
                intensity: 0.35,
                mip_levels: (3 + idx) as u8,
                ..BloomConfig::default()
            },
            outline: OutlineConfig {
                enabled: idx != 1,
                color: [0.05, 0.08, 0.12],
                strength: 0.8,
                depth_threshold: 0.08,
            },
            ..PostFxConfig::default()
        };
        let ir_hex = frame.ir_hash().expect("post_fx ir_hash");
        let bytes = serde_json::to_vec(&frame).expect("post_fx serde");
        let round: Frame = serde_json::from_slice(&bytes).expect("post_fx round-trip");
        assert_eq!(round, frame);
        assert_eq!(round.ir_hash().expect("round ir_hash"), ir_hex);

        let inspect = frame.to_inspect_json(160, 90).expect("post_fx inspect");
        assert_eq!(inspect["ir_hash"].as_str(), Some(ir_hex.as_str()));
        assert_eq!(inspect["post_fx"]["hdr_pipeline"], true);

        h.write_str(&ir_hex);
        h.write_u64(bytes.len() as u64);
    }

    h.finish()
}

/// Exercises `scrim-render` v2 PR 4a bit-exact Penner/d'Eon skin SSS LUT baking
/// (`build_sss_lut_rgba16f`, `eval_sss_delta`, `sss_lut_hash`), surface extensions
/// (`sss_strength`, `sss_curvature`, `fuzz_color`, `fuzz_strength`, `micro_detail_*`),
/// and quality Post-FX extensions (`contact_ao`, `ssgi`, `dof`, `spatial_aa`,
/// `tint_key`, `dither`) across serde round-trip, `ir_hash()`, and `to_inspect_json`.
fn case_m7_sss_lut_and_postfx_quality_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        ContactAoConfig, DofConfig, Frame, Instance, Material, PostFxConfig, Primitive,
        SpatialAaConfig, SsgiConfig, TextureData, TonemapMode, build_sss_lut_rgba16f,
        eval_sss_delta, sss_lut_hash,
    };

    let mut h = Fnv1a64::new();

    // 1. Cross-architecture bit-exact Penner/d'Eon 6-Gaussian skin SSS LUT bake.
    let lut_bytes = build_sss_lut_rgba16f();
    let lut_digest = sss_lut_hash();
    h.write_u64(lut_bytes.len() as u64);
    h.write_str(&lut_digest);
    for curv in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        for nl in [-0.5_f32, -0.1, 0.0, 0.1, 0.5, 1.0] {
            let delta = eval_sss_delta(nl, curv);
            for ch in delta {
                h.write_f32(ch);
            }
        }
    }

    // 2. Full PR 4a surface + post-FX quality Frame IR round-trip & inspection.
    let mut micro_rgba = Vec::with_capacity(4 * 4 * 4);
    for i in 0..16u8 {
        micro_rgba.extend_from_slice(&[112 + i * 2, 144 - i * 2, 224, 255]);
    }
    let mut frame = Frame {
        tick: 42,
        elapsed_s: 0.7,
        instances: vec![
            Instance::new(
                1,
                "skin_head",
                Primitive::Sphere {
                    radius: 0.5,
                    segments: 24,
                    rings: 12,
                },
                Vec3::new(0.0, 1.6, 0.0),
                Material::matte(0.84, 0.66, 0.56, 0.45)
                    .with_sss(0.9, 0.7)
                    .with_fuzz([0.96, 0.88, 0.82], 0.35)
                    .with_micro_detail_texture(11, 24.0, 0.65),
            ),
            Instance::new(
                2,
                "floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.45, 0.45, 0.48, 0.8),
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            exposure: 1.1,
            depth_fog: true,
            contact_ao: ContactAoConfig {
                enabled: true,
                radius_px: 14.0,
                world_radius: 0.9,
                bias: 0.02,
                strength: 1.15,
            },
            ssgi: SsgiConfig {
                enabled: true,
                radius_px: 18.0,
                intensity: 0.35,
                depth_falloff: 1.25,
            },
            dof: DofConfig {
                enabled: true,
                focus_dist: 3.5,
                focus_range: 4.5,
                max_blur_px: 5.0,
            },
            spatial_aa: SpatialAaConfig {
                enabled: true,
                strength: 0.8,
                edge_threshold: 0.1,
            },
            tint_key: [1.06, 1.0, 0.94],
            dither: true,
            ..PostFxConfig::default()
        },
        ..Default::default()
    };
    frame
        .textures
        .insert(11, TextureData::from_rgba_linear(4, 4, micro_rgba).unwrap());

    let ir_hex = frame.ir_hash().expect("pr4a ir_hash");
    let wire = serde_json::to_vec(&frame).expect("pr4a serde");
    let round: Frame = serde_json::from_slice(&wire).expect("pr4a round-trip");
    assert_eq!(round, frame);
    assert_eq!(round.ir_hash().expect("pr4a round ir_hash"), ir_hex);

    let inspect = frame.to_inspect_json(160, 90).expect("pr4a inspect");
    assert_eq!(inspect["ir_hash"].as_str(), Some(ir_hex.as_str()));
    assert_eq!(inspect["post_fx"]["dither"], true);
    assert_eq!(inspect["post_fx"]["contact_ao"]["enabled"], true);

    h.write_str(&ir_hex);
    h.write_u64(wire.len() as u64);
    h.finish()
}

/// Exercises M7c PR 3 + PR 4b deterministic skinning IR (`SkinPaletteData`,
/// `SkinInfluenceData`, `Instance::with_skin_palette`, deformed AABB/projection,
/// gated `scrim-render-ir-skin-ext-v1` `ir_hash()`, JSON round-trip) and
/// `compress_best_four` (`G = I`, correlated PSD Gram, active-set boundary, and
/// degenerate-Gram fallback).
fn case_m7_instancing_and_skinning_ir_hash() -> u64 {
    use scrim_core::glam::Mat4;
    use scrim_render::{
        Camera, Frame, Instance, Material, MeshData, Primitive, SkinInfluence, SkinInfluenceData,
        SkinPaletteData, Vertex, compress_best_four,
    };

    let mut h = Fnv1a64::new();

    // 1. compress_best_four: G = I with duplicate merging & N = 6 exact simplex projection.
    let id_merged = compress_best_four(&[(3, 0.3), (1, 0.5), (3, 0.2)], None, 8).unwrap();
    let id_six = compress_best_four(
        &[
            (0, 0.50),
            (1, 0.25),
            (2, 0.12),
            (3, 0.07),
            (4, 0.04),
            (5, 0.02),
        ],
        None,
        8,
    )
    .unwrap();
    for inf in [id_merged, id_six] {
        for j in inf.joints {
            h.write_u32(u32::from(j));
        }
        for w in inf.weights {
            h.write_f32(w);
        }
    }

    // 2. compress_best_four: correlated 6-bone PSD Gram + active-set boundary + zero fallback.
    let basis: [[f64; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, 0.6, 0.5],
        [0.61, 0.59, 0.50],
        [0.2, 0.8, 0.1],
    ];
    let mut gram = vec![0.0_f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            gram[i * 6 + j] =
                basis[i][0] * basis[j][0] + basis[i][1] * basis[j][1] + basis[i][2] * basis[j][2];
        }
    }
    let six_in = [
        (0u16, 0.30f32),
        (1, 0.22),
        (2, 0.16),
        (3, 0.12),
        (4, 0.11),
        (5, 0.09),
    ];
    let gram_res = compress_best_four(&six_in, Some(&gram), 8).unwrap();
    let zero_res = compress_best_four(&six_in, Some(&[0.0_f64; 36]), 8).unwrap();
    for inf in [gram_res, zero_res] {
        for j in inf.joints {
            h.write_u32(u32::from(j));
        }
        for w in inf.weights {
            h.write_f32(w);
        }
    }

    // 3. Skinned Frame IR with 2 distinct palettes sharing 1 custom mesh + deformed AABBs/projection.
    let mesh = MeshData {
        vertices: vec![
            Vertex::new([-0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([0.5, 1.2, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            Vertex::new([-0.5, 1.2, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    };
    let inf_stream = SkinInfluenceData::new(vec![
        SkinInfluence::rigid(0),
        SkinInfluence::rigid(0),
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
        SkinInfluence::rigid(1),
    ])
    .unwrap();
    let pal_a = SkinPaletteData::new(vec![
        Mat4::from_translation(Vec3::new(-2.0, 0.0, 0.0)).to_cols_array(),
        (Mat4::from_translation(Vec3::new(-2.0, 0.6, 0.0))
            * Mat4::from_quat(quat_from_rotation_z(-0.5))
            * Mat4::from_scale(Vec3::new(1.2, 0.85, 1.0))
            * Mat4::from_translation(Vec3::new(0.0, -0.6, 0.0)))
        .to_cols_array(),
    ])
    .unwrap();
    let pal_b = SkinPaletteData::new(vec![
        Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)).to_cols_array(),
        (Mat4::from_translation(Vec3::new(2.0, 0.6, 0.0))
            * Mat4::from_quat(quat_from_rotation_z(0.5))
            * Mat4::from_scale(Vec3::new(0.9, 1.15, 1.0))
            * Mat4::from_translation(Vec3::new(0.0, -0.6, 0.0)))
        .to_cols_array(),
    ])
    .unwrap();

    let mut frame = Frame {
        tick: 90,
        elapsed_s: 1.5,
        camera: Camera {
            eye: Vec3::new(0.0, 1.0, 9.0),
            target: Vec3::new(0.0, 0.6, 0.0),
            up: Vec3::Y,
            fov_y_deg: 48.0,
            near: 0.1,
            far: 80.0,
        },
        ..Default::default()
    };
    frame.custom_meshes.insert("rig_quad".into(), mesh);
    frame.skin_influences.insert("rig_quad".into(), inf_stream);
    frame.skin_palettes.insert(10, pal_a);
    frame.skin_palettes.insert(20, pal_b);
    frame.instances.push(
        Instance::new(
            1,
            "rig_left",
            Primitive::Custom("rig_quad".into()),
            Vec3::ZERO,
            Material::matte(0.8, 0.35, 0.25, 0.5),
        )
        .with_skin_palette(10),
    );
    frame.instances.push(
        Instance::new(
            2,
            "rig_right",
            Primitive::Custom("rig_quad".into()),
            Vec3::ZERO,
            Material::matte(0.25, 0.65, 0.85, 0.4),
        )
        .with_skin_palette(20),
    );

    let ir_hex = frame.ir_hash().expect("skin ir_hash");
    let wire = serde_json::to_vec(&frame).expect("skin serde");
    let round: Frame = serde_json::from_slice(&wire).expect("skin round-trip");
    assert_eq!(round, frame);
    assert_eq!(round.ir_hash().expect("skin round ir_hash"), ir_hex);

    let projected = frame.project_instances(320, 180).expect("skin project");
    for p in &projected {
        h.write_u64(p.id);
        for c in p.world_aabb.min.to_array() {
            h.write_f32(c);
        }
        for c in p.world_aabb.max.to_array() {
            h.write_f32(c);
        }
        if let Some(bb) = p.screen_bbox {
            for c in bb {
                h.write_f32(c);
            }
        }
    }
    h.write_str(&ir_hex);
    h.write_u64(wire.len() as u64);
    h.finish()
}

/// Exercises Issue #114 deterministic GGX LTC LUT baking (`build_ltc_lut_rgba16f`,
/// `eval_ltc_params`, `ltc_lut_hash`) and `AreaLight` IR serde round-trip, gated
/// `scrim-render-ir-area-lights-v1` `ir_hash()`, and `to_inspect_json` across all
/// CI architectures and `dev == release` profiles.
fn case_m7_ltc_area_lights_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_math::spatial::quat_from_rotation_x;
    use scrim_render::{
        AreaLight, Frame, Instance, Material, Primitive, build_ltc_lut_rgba16f, eval_ltc_params,
        ltc_lut_hash,
    };
    use std::f32::consts::FRAC_PI_2;

    let mut h = Fnv1a64::new();

    // 1. Cross-architecture bit-exact 64x128 Rgba16Float GGX LTC LUT bake.
    let lut_bytes = build_ltc_lut_rgba16f();
    let lut_digest = ltc_lut_hash();
    h.write_u64(lut_bytes.len() as u64);
    h.write_str(&lut_digest);
    for r in [0.04_f32, 0.15, 0.35, 0.65, 1.0] {
        for ndv in [0.02_f32, 0.2, 0.5, 0.85, 1.0] {
            let (m_inv, mag) = eval_ltc_params(r, ndv);
            for v in m_inv {
                h.write_f32(v);
            }
            for v in mag {
                h.write_f32(v);
            }
        }
    }

    // 2. AreaLight IR round-trip, gated ir_hash, and projected inspection.
    let frame = Frame {
        tick: 19,
        elapsed_s: 0.3125,
        instances: vec![Instance::new(
            1,
            "floor",
            Primitive::plane(10.0, 10.0),
            Vec3::ZERO,
            Material::matte(0.7, 0.7, 0.72, 0.25),
        )],
        area_lights: vec![
            AreaLight::new(
                Vec3::new(0.0, 2.2, -1.8),
                [2.0, 0.35],
                [1.0, 0.94, 0.86],
                7.5,
            )
            .with_rotation(quat_from_rotation_x(FRAC_PI_2)),
            AreaLight::new(
                Vec3::new(-1.5, 0.8, -2.5),
                [0.6, 1.2],
                [0.35, 0.75, 1.0],
                4.0,
            )
            .with_two_sided(true),
        ],
        ..Frame::default()
    };
    frame.validate().expect("valid area light frame");
    let ir_hex = frame.ir_hash().expect("area light ir_hash");
    let wire = serde_json::to_vec(&frame).expect("area light serde");
    let rt: Frame = serde_json::from_slice(&wire).expect("area light round-trip");
    assert_eq!(frame, rt);
    assert_eq!(rt.ir_hash().expect("rt ir_hash"), ir_hex);

    let inspect = frame.to_inspect_json(160, 90).expect("area light inspect");
    assert_eq!(inspect["ir_hash"].as_str(), Some(ir_hex.as_str()));
    assert_eq!(inspect["area_light_count"], 2);

    h.write_str(&ir_hex);
    h.write_u64(wire.len() as u64);
    h.finish()
}

/// Exercises `scrim-physics` cross-architecture determinism across rigid bodies
/// (Sphere, Box, Capsule), rotated OBB ramp, kinematic platform, sensor trigger,
/// swept character controller (curb step-up, wall slide, jump), spatial queries
/// (`raycast_world`, `overlap_aabb`, `overlap_sphere`), and mid-run snapshot/restore parity.
fn case_m5_physics_deterministic_world_and_snapshot() -> u64 {
    use scrim_physics::{
        Aabb3, CharacterController, Collider, ContactEvent, PhysicsConfig, PhysicsTelemetry,
        RigidBody, overlap_aabb, overlap_sphere, raycast_world,
    };

    fn setup_world(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        {
            let mut cfg = ctx.res_mut::<PhysicsConfig>()?;
            cfg.floor_y = Some(0.0);
            cfg.substeps = 2;
            cfg.solver_iterations = 6;
        }

        // Rotated OBB ramp
        let ramp = ctx.spawn()?;
        ctx.insert(
            ramp,
            Transform {
                translation: Vec3::new(-3.0, 0.7, 0.0),
                rotation: quat_from_rotation_z(-0.28),
                scale: Vec3::ONE,
            },
        )?;
        ctx.insert(ramp, RigidBody::static_body().with_friction(0.3))?;
        ctx.insert(ramp, Collider::cuboid(2.2, 0.15, 1.5))?;

        // Climbable curb (0.24 m <= default step_height 0.35 m)
        let curb = ctx.spawn()?;
        ctx.insert(curb, Transform::from_translation(Vec3::new(2.2, 0.12, 0.0)))?;
        ctx.insert(curb, Collider::cuboid(1.0, 0.12, 2.0))?;

        // Angled wall for character collide-and-slide
        let wall = ctx.spawn()?;
        ctx.insert(
            wall,
            Transform {
                translation: Vec3::new(3.8, 1.0, 0.5),
                rotation: quat_from_rotation_y(0.45),
                scale: Vec3::ONE,
            },
        )?;
        ctx.insert(wall, Collider::cuboid(0.25, 1.0, 2.5))?;

        // Sensor trigger zone
        let sensor = ctx.spawn()?;
        ctx.insert(
            sensor,
            Transform::from_translation(Vec3::new(1.5, 0.6, 0.0)),
        )?;
        ctx.insert(sensor, Collider::cuboid(0.6, 0.6, 1.5).as_sensor())?;

        // Dynamic bouncing sphere dropping onto the rotated ramp
        let ball = ctx.spawn()?;
        ctx.insert(ball, Transform::from_translation(Vec3::new(-3.4, 3.0, 0.1)))?;
        ctx.insert(
            ball,
            RigidBody::dynamic(1.5)
                .with_restitution(0.65)
                .with_friction(0.35),
        )?;
        ctx.insert(ball, Collider::sphere(0.35))?;

        // Dynamic box & capsule stack
        let crate_a = ctx.spawn()?;
        ctx.insert(
            crate_a,
            Transform::from_translation(Vec3::new(-1.0, 1.2, -0.5)),
        )?;
        ctx.insert(crate_a, RigidBody::dynamic(2.0).with_friction(0.6))?;
        ctx.insert(crate_a, Collider::cuboid(0.4, 0.4, 0.4))?;

        let cap = ctx.spawn()?;
        ctx.insert(
            cap,
            Transform {
                translation: Vec3::new(-0.9, 2.6, -0.45),
                rotation: quat_from_rotation_x(0.2),
                scale: Vec3::ONE,
            },
        )?;
        ctx.insert(
            cap,
            RigidBody::dynamic(1.2)
                .with_restitution(0.3)
                .with_friction(0.5),
        )?;
        ctx.insert(cap, Collider::capsule(0.25, 0.35))?;

        // Kinematic pusher sweeping across +Z
        let pusher = ctx.spawn()?;
        ctx.insert(
            pusher,
            Transform::from_translation(Vec3::new(-1.0, 0.4, -2.0)),
        )?;
        ctx.insert(
            pusher,
            RigidBody::kinematic().with_velocity(Vec3::new(0.0, 0.0, 1.6)),
        )?;
        ctx.insert(pusher, Collider::cuboid(0.5, 0.4, 0.25))?;

        // Swept capsule character controller walking onto the curb, sliding, and jumping
        let hero = ctx.spawn()?;
        ctx.insert(hero, Transform::from_translation(Vec3::new(0.3, 0.85, 0.0)))?;
        ctx.insert(hero, Collider::capsule(0.3, 0.5))?;
        ctx.insert(
            hero,
            CharacterController {
                desired_velocity: Vec3::new(2.8, 0.0, 0.2),
                step_height: 0.35,
                max_slope_deg: 45.0,
                ..CharacterController::default()
            },
        )?;

        Ok(())
    }

    fn drive_hero(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let tick = ctx.tick();
        let mut controllers = ctx.write::<CharacterController>()?;
        for (_e, mut cc) in controllers.iter_mut() {
            if tick == 45 {
                cc.request_jump(5.5);
            }
            if tick >= 75 {
                cc.desired_velocity = Vec3::new(1.5, 0.0, -1.8);
            }
        }
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_physics::PLUGIN);
    app.system("m5::setup", setup_world)
        .writes::<PhysicsConfig>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<Collider>()
        .writes::<CharacterController>();
    app.system("m5::drive_hero", drive_hero)
        .writes::<CharacterController>();
    app.schedule(
        r#"
        startup = ["m5::setup"]
        [[tick]]
        name = "m5::drive_hero"
        before = ["physics::step"]
        "#,
    )
    .expect("m5 physics schedule");

    let cfg = Config {
        seed: 0x5343_5249_4d5f_4d35,
        ..Config::default()
    };
    let mut sim = app.build(&cfg).expect("m5 sim");

    let mut h = Fnv1a64::new();
    let mut mid_snap: Option<Vec<u8>> = None;
    for t in 0..120u64 {
        sim.step().expect("m5 physics step");
        if t == 59 {
            mid_snap = Some(sim.try_snapshot().expect("m5 snapshot"));
        }
        if t % 15 == 14 {
            h.write_str(&sim.hash().expect("m5 sim hash"));
            let tel = sim
                .world
                .try_resource::<PhysicsTelemetry>()
                .expect("telemetry");
            h.write_u64(tel.steps);
            h.write_u32(tel.contact_count);
            h.write_f32(tel.max_penetration);
            let evs = sim.world.try_events::<ContactEvent>().expect("contacts");
            for ev in evs.iter_window() {
                h.write_u32(ev.a.index);
                h.write_u32(ev.a.generation);
                h.write_u8(u8::from(ev.b.is_some()));
                if let Some(b) = ev.b {
                    h.write_u32(b.index);
                    h.write_u32(b.generation);
                }
                h.write_vec3(ev.normal);
                h.write_vec3(ev.point);
                h.write_f32(ev.depth);
                h.write_f32(ev.normal_impulse);
                h.write_u8(u8::from(ev.sensor));
            }
        }
    }

    // Verify mid-run snapshot -> restore produces bit-exact final Sim::hash().
    let mut restored = app
        .build(&Config {
            seed: 999,
            ..Config::default()
        })
        .expect("restored sim");
    restored
        .restore(mid_snap.as_deref().expect("mid snapshot"))
        .expect("restore m5 snapshot");
    for _ in 60..120u64 {
        restored.step().expect("restored step");
    }
    let final_hash = sim.hash().expect("final m5 hash");
    assert_eq!(
        final_hash,
        restored.hash().expect("restored m5 hash"),
        "M5 physics snapshot/restore diverged"
    );

    // Deterministic spatial queries on final world state.
    let ray_hits = [
        raycast_world(
            &sim.world,
            Vec3::new(-5.0, 2.0, 0.0),
            Vec3::new(1.0, -0.3, 0.0),
            20.0,
            0xffff_ffff,
            false,
        )
        .expect("ray 1"),
        raycast_world(
            &sim.world,
            Vec3::new(0.0, 0.5, -4.0),
            Vec3::new(0.4, 0.0, 1.0),
            20.0,
            0xffff_ffff,
            true,
        )
        .expect("ray 2"),
    ];
    for hit in ray_hits {
        h.write_u8(u8::from(hit.is_some()));
        if let Some(rh) = hit {
            h.write_u32(rh.entity.index);
            h.write_f32(rh.toi);
            h.write_vec3(rh.point);
            h.write_vec3(rh.normal);
        }
    }

    let box_hits = overlap_aabb(
        &sim.world,
        Aabb3 {
            min: Vec3::new(-4.0, -0.5, -2.0),
            max: Vec3::new(4.0, 3.0, 2.0),
        },
        0xffff_ffff,
        true,
    )
    .expect("overlap_aabb");
    h.write_u64(box_hits.len() as u64);
    for e in box_hits {
        h.write_u32(e.index);
    }

    let sph_hits = overlap_sphere(&sim.world, Vec3::new(1.5, 0.6, 0.0), 1.8, 0xffff_ffff, true)
        .expect("overlap_sphere");
    h.write_u64(sph_hits.len() as u64);
    for e in sph_hits {
        h.write_u32(e.index);
    }

    h.write_str(&final_hash);
    h.finish()
}

/// Deterministic M5b navigation suite exercising multi-level 3D voxel `NavMeshBuilder`,
/// canonical binary `NavMesh` codec, admissible A* + funnel string-pulling, nav raycast,
/// wall-sliding surface clamp, dynamic rotated `NavObstacle` replanning, reciprocal
/// local avoidance, and mid-run opaque-mesh snapshot/restore bit-exact parity.
fn case_m5_nav_mesh_pathfinding_crowd_and_snapshot() -> u64 {
    use scrim_math::glam::Quat;
    use scrim_nav::{
        NavAgent, NavBuildConfig, NavEvent, NavMesh, NavMeshBuilder, NavObstacle, PathQuery,
        find_path, move_along_surface, nearest_point, raycast_nav,
    };

    let mut h = Fnv1a64::new();

    // 1. Multi-level courtyard navmesh with central pillar, 6-step staircase + 2.4 m bridge,
    //    low 1.0 m ceiling overhang, and 8x cost mud zone.
    let mut builder = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        cell_height: 0.1,
        agent_radius: 0.4,
        agent_height: 1.8,
        max_climb: 0.45,
        max_slope_deg: 45.0,
        max_cells: 65_536,
    });
    builder
        .add_ground_plane(0.0, 20.0, 0.0, 18.0, 0.0)
        .expect("ground");
    builder
        .add_box(
            Vec3::new(10.0, 1.5, 7.0),
            Vec3::new(2.0, 1.5, 2.0),
            Quat::IDENTITY,
        )
        .expect("pillar");
    for step in 0..6 {
        let sx = 9.0 + (step as f32) * 0.5 + 0.25;
        let top_y = (step as f32 + 1.0) * 0.4;
        builder
            .add_box(
                Vec3::new(sx, top_y * 0.5, 14.5),
                Vec3::new(0.25, top_y * 0.5, 1.5),
                Quat::IDENTITY,
            )
            .expect("stair");
    }
    builder
        .add_box(
            Vec3::new(15.5, 2.3, 14.5),
            Vec3::new(3.5, 0.1, 1.5),
            Quat::IDENTITY,
        )
        .expect("bridge");
    builder
        .add_box(
            Vec3::new(3.0, 1.2, 14.5),
            Vec3::new(2.0, 0.2, 1.5),
            Quat::IDENTITY,
        )
        .expect("overhang");
    builder
        .add_area_volume(Vec3::new(7.0, -0.5, 0.0), Vec3::new(13.0, 0.5, 5.0), 2, 8.0)
        .expect("mud");

    let mesh = builder.build().expect("build navmesh");
    let mesh_bytes = mesh.to_bytes();
    let mesh_rt = NavMesh::from_bytes(&mesh_bytes).expect("decode navmesh");
    assert_eq!(mesh_rt, mesh);
    h.write_u64(mesh_bytes.len() as u64);
    for &b in &mesh_bytes {
        h.write_u8(b);
    }

    // 2. Hash direct spatial queries (bridge climb, mud detour, raycast, surface clamp).
    let queries = [
        (Vec3::new(6.0, 0.0, 14.5), Vec3::new(17.0, 2.4, 14.5)),
        (Vec3::new(4.0, 0.0, 4.0), Vec3::new(16.0, 0.0, 4.0)),
    ];
    for (start, goal) in queries {
        let p = find_path(&mesh, start, goal, &PathQuery::default()).expect("find_path");
        h.write_u8(p.status as u8);
        h.write_u32(p.expansions);
        h.write_u64(p.waypoints.len() as u64);
        for wp in &p.waypoints {
            h.write_vec3(*wp);
        }
        for &pi in &p.poly_corridor {
            h.write_u32(pi);
        }
    }

    let start_np = nearest_point(&mesh, Vec3::new(4.0, 0.0, 10.0), 1.0, 0xffff_ffff)
        .expect("nearest")
        .expect("snapped");
    let rhit = raycast_nav(&mesh, start_np, Vec3::new(10.0, 0.0, 7.0), 0xffff_ffff).expect("ray");
    h.write_bool(rhit.hit_wall);
    h.write_f32(rhit.toi);
    h.write_vec3(rhit.point);
    h.write_vec3(rhit.normal);
    h.write_u32(rhit.poly);

    let slid =
        move_along_surface(&mesh, start_np, Vec3::new(10.0, 0.0, 7.0), 0xffff_ffff).expect("slide");
    h.write_vec3(slid.pos);
    h.write_u32(slid.poly);

    // 3. Multi-agent Sim with crossing paths + dynamic rotated obstacle + mid-run snapshot parity.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_nav::PLUGIN);

    let setup_sim = |s: &mut scrim_core::Sim| {
        s.world
            .try_opaque_mut::<NavMesh>()
            .expect("nav::mesh")
            .replace(mesh.clone());

        let pairs = [
            (Vec3::new(3.0, 0.0, 3.0), Vec3::new(17.0, 0.0, 10.5)),
            (Vec3::new(17.0, 0.0, 10.5), Vec3::new(3.0, 0.0, 3.0)),
            (Vec3::new(6.0, 0.0, 14.5), Vec3::new(17.0, 2.4, 14.5)),
            (Vec3::new(16.0, 0.0, 3.5), Vec3::new(4.0, 0.0, 10.5)),
        ];
        for (start, goal) in pairs {
            let e = s.world.spawn();
            s.world.insert(e, Transform::from_translation(start));
            s.world.insert(
                e,
                NavAgent::new(0.4, 4.5)
                    .with_target(goal)
                    .with_arrival_tolerance(0.3),
            );
        }

        let obs = s.world.spawn();
        s.world.insert(
            obs,
            Transform {
                translation: Vec3::new(10.0, 0.5, 11.2),
                rotation: quat_from_rotation_y(0.4),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(obs, NavObstacle::cuboid(0.6, 1.2, 0.8));
    };

    let mut full = app.build(&Config::default()).expect("full nav sim");
    setup_sim(&mut full);
    for _ in 0..160 {
        full.step().expect("full step");
        let evs = full.world.try_events::<NavEvent>().expect("nav events");
        for ev in evs.iter_window() {
            h.write_u32(ev.agent.index);
            h.write_u32(ev.agent.generation);
            h.write_u8(ev.kind as u8);
            h.write_vec3(ev.target);
            h.write_u32(ev.path_len);
            h.write_f32(ev.remaining_distance);
        }
    }
    let full_hash = full.hash().expect("full hash");

    let mut split = app.build(&Config::default()).expect("split nav sim");
    setup_sim(&mut split);
    split.steps(80).expect("split half 1");
    let snap = split.snapshot();
    let mut restored = app.build(&Config::default()).expect("restored nav sim");
    restored.restore(&snap).expect("restore nav snapshot");
    assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
    restored.steps(80).expect("split half 2");
    assert_eq!(
        restored.hash().unwrap(),
        full_hash,
        "M5b nav mid-run snapshot/restore diverged from uninterrupted run"
    );

    h.write_str(&full_hash);
    h.finish()
}

/// Deterministic M5c skeletal animation workload exercising topological `Skeleton` FK,
/// `SkinPalette`, `AnimClip` cross-fade + 1D locomotion blend + masked additive layer +
/// loop-aware root motion + timed markers, analytical 2-bone IK, clamped look-at,
/// fixed-substep spring bones, `AnimLibrary`/`AnimPoseStore` binary codecs, and
/// mid-run snapshot/restore parity.
fn case_m5_anim_skeleton_blend_ik_spring_and_snapshot() -> u64 {
    use scrim_anim::{
        AnimClip, AnimEvent, AnimLibrary, AnimLookAt, AnimPlayer, AnimPoseStore, AnimSpringBone,
        AnimTwoBoneIk, BlendCurve, BoneTrack, Keyframe, LoopMode, MotionAnalyzer, MotionFrame,
        Skeleton,
    };

    let mut h = Fnv1a64::new();

    // 1. Build canonical AnimLibrary with procedural biped skeleton + walk/run/idle/wave clips.
    let mut lib = AnimLibrary::new();
    let biped = Skeleton::humanoid_biped("biped");
    lib.add_skeleton(biped.clone()).expect("add biped");

    let walk = AnimClip::procedural_walk_cycle("walk", 1.0, 1.4, 0.45).expect("walk");
    let run = AnimClip::procedural_walk_cycle("run", 0.65, 2.2, 0.72).expect("run");
    let idle = AnimClip::procedural_idle("idle", 2.0).expect("idle");
    let wave = AnimClip::new(
        "wave",
        0.8,
        None,
        vec![BoneTrack::new("forearm_r").with_rotations(vec![
            Keyframe::new(0.0, quat_from_rotation_x(-0.3)),
            Keyframe::new(0.4, quat_from_rotation_x(-0.9)),
            Keyframe::new(0.8, quat_from_rotation_x(-0.3)),
        ])],
        Vec::new(),
    )
    .expect("wave");
    lib.add_clip(walk).expect("add walk");
    lib.add_clip(run).expect("add run");
    lib.add_clip(idle).expect("add idle");
    lib.add_clip(wave).expect("add wave");

    let lib_bytes = lib.to_bytes();
    let lib_rt = AnimLibrary::from_bytes(&lib_bytes).expect("decode AnimLibrary");
    assert_eq!(lib_rt, lib);
    h.write_u64(lib_bytes.len() as u64);
    for &b in &lib_bytes {
        h.write_u8(b);
    }

    // 2. Build deterministic 60 Hz Sim with 3 animated bipeds (cross-fade, 1D blend, additive,
    //    root motion, world-space rigid 2-bone IK, stretchy model-space 2-bone IK, clamped
    //    look-at, reverse ping-pong + spring bone, LoopMode::Once completion, and foot tracking).
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_anim::PLUGIN);

    let setup_sim = |s: &mut scrim_core::Sim| -> scrim_core::Entity {
        s.world
            .try_opaque_mut::<AnimLibrary>()
            .expect("anim::library")
            .replace(lib.clone());

        // Actor 0: walking biped with 1D run blend, upper-body additive wave, root motion,
        // world-space rigid 2-bone IK reach on rotated/translated actor, head look-at, and foot tracking.
        let a0 = s.world.spawn();
        s.world.insert(
            a0,
            Transform {
                translation: Vec3::new(1.5, 0.0, -0.5),
                rotation: quat_from_rotation_y(0.25),
                scale: Vec3::ONE,
            },
        );
        let mut p0 = AnimPlayer::new("biped", "idle")
            .with_blend_clip("run", 0.35)
            .with_additive("wave", 0.6, Some("chest"))
            .with_root_motion(true)
            .with_feet("foot_l", "foot_r");
        p0.transition_to("walk", 0.35, LoopMode::Loop, BlendCurve::Inertial);
        s.world.insert(a0, p0);
        s.world.insert(
            a0,
            AnimTwoBoneIk::new(
                "hand_l",
                Vec3::new(1.85, 1.25, 0.05),
                Vec3::new(1.95, 1.0, -0.8),
            )
            .in_world(true)
            .with_weight(0.85),
        );
        s.world.insert(
            a0,
            AnimLookAt::new("head", Vec3::new(3.0, 1.8, 5.0)).with_limits(65.0, 35.0),
        );

        // Actor 1: reverse ping-pong walker (`speed < 0`) with secondary-motion spring bone on `hand_r`.
        let a1 = s.world.spawn();
        s.world
            .insert(a1, Transform::from_translation(Vec3::new(-2.0, 0.0, 0.0)));
        let mut p1 = AnimPlayer::new("biped", "walk")
            .with_loop_mode(LoopMode::PingPong)
            .with_speed(-1.2)
            .with_root_motion(true);
        p1.time = 0.7;
        s.world.insert(a1, p1);
        s.world.insert(
            a1,
            AnimSpringBone::new("hand_r", Vec3::new(0.0, -0.25, 0.0)),
        );

        // Actor 2: LoopMode::Once walker with stretchy model-space 2-bone IK (`max_stretch = 1.15`).
        let a2 = s.world.spawn();
        s.world
            .insert(a2, Transform::from_translation(Vec3::new(3.0, 0.0, 1.0)));
        s.world.insert(
            a2,
            AnimPlayer::new("biped", "walk").with_loop_mode(LoopMode::Once),
        );
        let mut stretch_ik = AnimTwoBoneIk::new(
            "hand_r",
            Vec3::new(-0.2, 1.52, 0.65),
            Vec3::new(-0.4, 1.1, -0.3),
        )
        .in_world(false);
        stretch_ik.max_stretch = 1.15;
        s.world.insert(a2, stretch_ik);

        a0
    };

    let mut full = app.build(&Config::default()).expect("full anim sim");
    let a0 = setup_sim(&mut full);
    let mut ev_cursor = 0u64;
    let mut frames = Vec::with_capacity(120);
    for _ in 0..120 {
        full.step().expect("anim step");
        let evs = full.world.try_events::<AnimEvent>().expect("anim events");
        for ev in evs.read_from(&mut ev_cursor) {
            h.write_u32(ev.entity.index);
            h.write_u32(ev.entity.generation);
            h.write_u8(ev.kind as u8);
            h.write_str(&ev.clip);
            h.write_str(&ev.name);
            h.write_f32(ev.clip_time);
        }
        let poses = full
            .world
            .try_opaque::<AnimPoseStore>()
            .expect("anim::poses");
        let xf0 = full
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(a0)
            .unwrap()
            .clone();
        if let Some(st) = poses.get(a0) {
            frames.push(MotionFrame {
                dt: 1.0 / 60.0,
                body_pos: xf0.translation,
                body_rot: xf0.rotation,
                model_bones: st.model.bones.clone(),
                local_bones: Some(st.local.bones.clone()),
            });
        }
    }
    let summary = MotionAnalyzer::analyze(
        &frames,
        Some([
            biped.bone_index("foot_l").unwrap(),
            biped.bone_index("foot_r").unwrap(),
        ]),
        Some(&biped),
        1e-4,
    );
    h.write_f32(summary.body_speed);
    h.write_f32(summary.foot_swing);
    h.write_f32(summary.foot_lift);
    h.write_f32(summary.slide_ratio);
    h.write_f32(summary.cadence_hz);
    h.write_f32(summary.peak_bone_jerk);
    h.write_u64(summary.bind_pose_frames as u64);
    h.write_u32(summary.max_zigzag_jitter);

    let full_hash = full.hash().expect("full anim hash");

    // 3. Mid-run snapshot / restore at tick 60 must reproduce full_hash bit-for-bit.
    let mut split = app.build(&Config::default()).expect("split anim sim");
    setup_sim(&mut split);
    split.steps(60).expect("anim split 1");
    let snap = split.snapshot();
    let mut restored = app.build(&Config::default()).expect("restored anim sim");
    restored.restore(&snap).expect("restore anim snap");
    assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
    restored.steps(60).expect("anim split 2");
    assert_eq!(
        restored.hash().unwrap(),
        full_hash,
        "M5c anim mid-run snapshot/restore diverged from uninterrupted run"
    );

    h.write_str(&full_hash);
    h.finish()
}

fn case_m5_stream_chunk_residency_budgets_and_snapshot() -> u64 {
    use scrim_core::{App, Config, Transform};
    use scrim_math::glam::Vec3;
    use scrim_stream::{
        AnchorSample, CellId, ChunkStreamer, StreamAnchor, StreamConfig, StreamEvent,
        StreamQaBudgets, StreamQaRecorder, StreamStore,
    };

    let mut h = Fnv1a64::new();

    let make_payload = |c: CellId, len: usize| -> Vec<u8> {
        let mut v = vec![0u8; len];
        let seed = (c.x as u32).wrapping_mul(131).wrapping_add(c.z as u32);
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = (seed.wrapping_add((i as u32).wrapping_mul(17)) & 0xff) as u8;
        }
        v
    };

    let cfg = StreamConfig {
        cell_size_m: 32.0,
        visible_radius_m: 32.0,
        prefetch_radius_m: 64.0,
        evict_radius_m: 96.0,
        velocity_lookahead_s: 1.5,
        max_resident_bytes: 64 * 1024,
        max_commit_bytes_per_tick: 8 * 1024,
        max_inflight: 16,
        thrash_window_ticks: 40,
    };

    // 1. Standalone ChunkStreamer traversal + LRU pressure + binary checkpoint parity + QA report.
    let mut streamer = ChunkStreamer::new(cfg.clone()).expect("valid StreamConfig");
    let mut qa = StreamQaRecorder::new(StreamQaBudgets::from_config(&cfg));
    let mut pos = Vec3::new(16.0, 0.0, 16.0);
    let vel = Vec3::new(18.0, 0.0, 6.0);
    let dt = 1.0 / 30.0;
    for tick in 0..90u32 {
        pos += vel * dt;
        let a2 = AnchorSample::new(
            Vec3::new(-40.0 + (tick as f32) * 0.5, 0.0, 48.0),
            Vec3::ZERO,
        )
        .with_radius_scale(0.75);
        let stats = streamer
            .update(&[AnchorSample::new(pos, vel), a2], dt, 0.0)
            .expect("stream update");
        qa.record_tick(&stats);
        if tick < 85 {
            for req in streamer.take_pending_requests() {
                let bytes = 4096u64;
                streamer
                    .complete_load(req.cell, req.generation, bytes, make_payload(req.cell, 48))
                    .expect("complete load");
            }
        }
    }
    // Ticks 85..90 leave unfulfilled pending_requests AND queued completions:
    // verify full checkpoint round-trip covers both sections and drain_all leaves zero leaks.
    assert!(
        !streamer.pending_requests().is_empty(),
        "expected non-empty pending_requests for M5d checkpoint coverage"
    );
    let ckpt = streamer.to_bytes();
    let rt = ChunkStreamer::from_bytes(&ckpt).expect("decode checkpoint");
    assert_eq!(rt, streamer);
    h.write_u64(streamer.state_hash());
    streamer.drain_all();
    qa.check_drain(&streamer);
    let rep = qa.report();
    assert_eq!(rep.leaked_bytes, 0);
    h.write_u64(rep.ticks);
    h.write_u64(rep.hitch_count);
    h.write_u64(rep.popin_count);
    h.write_u64(rep.thrash_count);
    h.write_u64(rep.mem_violations);
    h.write_u64(rep.peak_resident_bytes);
    h.write_u64(rep.peak_commit_bytes);

    // 2. Full ECS Sim with StreamAnchor + StreamStore + deterministic loader + mid-run snapshot parity.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_stream::PLUGIN);

    let setup_sim = |s: &mut scrim_core::Sim| -> scrim_core::Entity {
        *s.world
            .try_resource_mut::<StreamConfig>()
            .expect("StreamConfig") = cfg.clone();
        let cam = s.world.spawn();
        s.world
            .insert(cam, Transform::from_translation(Vec3::new(16.0, 0.0, 16.0)));
        s.world.insert(
            cam,
            StreamAnchor::new().with_velocity(Vec3::new(15.0, 0.0, 5.0)),
        );
        cam
    };

    let drive = |s: &mut scrim_core::Sim,
                 cam: scrim_core::Entity,
                 ticks: u32,
                 hash_evs: Option<&mut Fnv1a64>| {
        let mut cursor = 0u64;
        let mut out_hash = hash_evs;
        for _ in 0..ticks {
            s.world
                .try_column_mut::<Transform>()
                .unwrap()
                .get_mut(cam)
                .unwrap()
                .translation += Vec3::new(15.0 / 60.0, 0.0, 5.0 / 60.0);
            s.step().expect("stream step");
            if let Some(ref mut hh) = out_hash {
                let evs = s.world.try_events::<StreamEvent>().expect("stream events");
                for ev in evs.read_from(&mut cursor) {
                    hh.write_u8(ev.kind as u8);
                    hh.write_u32(ev.cell_x as u32);
                    hh.write_u32(ev.cell_z as u32);
                    hh.write_u64(ev.generation);
                    hh.write_u64(ev.bytes);
                }
            }
            let mut store = s
                .world
                .try_opaque_mut::<StreamStore>()
                .expect("stream::state");
            for req in store.take_pending_requests() {
                store
                    .complete_load(req.cell, req.generation, 4096, make_payload(req.cell, 40))
                    .expect("complete load");
            }
        }
    };

    let mut full = app.build(&Config::default()).expect("full stream sim");
    let cam_full = setup_sim(&mut full);
    drive(&mut full, cam_full, 80, Some(&mut h));
    let full_hash = full.hash().expect("full stream hash");

    let mut split = app.build(&Config::default()).expect("split stream sim");
    let cam_split = setup_sim(&mut split);
    drive(&mut split, cam_split, 40, None);
    let snap = split.snapshot();
    let mut restored = app.build(&Config::default()).expect("restored stream sim");
    restored.restore(&snap).expect("restore stream snap");
    assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
    drive(&mut restored, cam_split, 40, None);
    assert_eq!(
        restored.hash().unwrap(),
        full_hash,
        "M5d stream mid-run snapshot/restore diverged from uninterrupted run"
    );

    h.write_str(&full_hash);
    h.finish()
}

/// Deterministic `scrim-audio` 48 kHz block mixer, spatial pan/attenuation/occlusion,
/// voice stealing with 5 ms declick tails, PCM16 LE WAV export, ITU-R BS.1770-4 LUFS,
/// 3-band spectral balance, hash-invisible `AudioCursor`, and mid-voice `SAUD` snapshot parity.
fn case_m6_audio_dsp_voices_wav_and_snapshot() -> u64 {
    use scrim_audio::{
        AdsrEnv, AudioBus, AudioConfig, AudioCursor, AudioEmitter, AudioListener, AudioQaBudgets,
        AudioStore, AudioTelemetry, ClipId, ClipMeta, Cue, SAMPLE_RATE_HZ, WavBufSink, Waveform,
        analyze_pcm, bench_mixer,
    };

    let build = || {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&scrim_audio::PLUGIN);
        let sim = app
            .build(&Config {
                seed: 0x5343_5249_4d5f_4d36, // "SCRIM_M6"
                ..Config::default()
            })
            .expect("build audio sim");
        (app, sim)
    };

    let (_, mut sim_a) = build();
    {
        let mut cfg = sim_a.world.resource_mut::<AudioConfig>();
        cfg.max_voices = 4;
        cfg.sfx_max_voices = 4;
        cfg.max_starts_per_block = 4;
    }
    {
        let mut store = sim_a.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "sine_lead",
                Waveform::Sine,
                440.0,
                2.0,
                AdsrEnv {
                    attack_s: 0.005,
                    decay_s: 0.02,
                    sustain: 0.85,
                    release_s: 0.02,
                },
                ClipMeta {
                    bus: AudioBus::Sfx,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .expect("register sine_lead");
        store
            .register_procedural(
                ClipId(2),
                "amb_noise",
                Waveform::Noise,
                440.0,
                2.0,
                AdsrEnv::default(),
                ClipMeta {
                    bus: AudioBus::Ambience,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .expect("register amb_noise");
        let pcm: Vec<f32> = (0..1024)
            .map(|n| {
                let p = (n as f32) * 330.0 / (SAMPLE_RATE_HZ as f32);
                0.35 * dmath::sin(p * std::f32::consts::TAU)
            })
            .collect();
        store
            .register_pcm(
                ClipId(3),
                "pcm_drone",
                SAMPLE_RATE_HZ,
                pcm,
                0,
                1024,
                ClipMeta {
                    bus: AudioBus::Music,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .expect("register pcm_drone");
    }

    let listener = sim_a.world.spawn();
    sim_a.world.insert(listener, Transform::default());
    sim_a.world.insert(listener, AudioListener::default());

    let em1 = sim_a.world.spawn();
    sim_a.world.insert(
        em1,
        Transform {
            translation: Vec3::new(-3.0, 0.0, -4.0),
            ..Transform::default()
        },
    );
    sim_a.world.insert(
        em1,
        AudioEmitter {
            clip_id: 1,
            bus: AudioBus::Sfx,
            playing: true,
            looping: true,
            gain: 0.28,
            occlusion: 0.25,
            priority: 100,
            ..AudioEmitter::default()
        },
    );

    let em2 = sim_a.world.spawn();
    sim_a.world.insert(
        em2,
        Transform {
            translation: Vec3::new(2.5, 0.0, -3.0),
            ..Transform::default()
        },
    );
    sim_a.world.insert(
        em2,
        AudioEmitter {
            clip_id: 3,
            bus: AudioBus::Music,
            playing: true,
            looping: true,
            gain: 0.22,
            priority: 180,
            ..AudioEmitter::default()
        },
    );

    {
        let mut store = sim_a.world.opaque_mut::<AudioStore>();
        let mut c_noise = Cue::new(2);
        c_noise.gain = 0.04;
        c_noise.priority = Some(50);
        c_noise.looping = Some(true);
        store.play(&c_noise).expect("play noise").expect("started");
    }

    // Step 20 ticks (1/3 s), moving emitter 1 smoothly across the stereo field.
    for t in 0..20u32 {
        sim_a
            .world
            .column_mut::<Transform>()
            .get_mut(em1)
            .expect("em1 xf")
            .translation
            .x = -3.0 + (t as f32) * 0.25;
        sim_a.step().expect("step pre-snapshot");
    }

    // Mid-voice SAUD snapshot + restore into a fresh Sim.
    let snap = sim_a.try_snapshot().expect("snapshot audio sim");
    let hash_mid = sim_a.hash().expect("hash mid");
    let (_, mut sim_b) = build();
    sim_b.restore(&snap).expect("restore audio sim");
    assert_eq!(sim_b.hash().expect("restored mid hash"), hash_mid);

    // Sync hash-invisible AudioCursors and trigger deterministic voice steals on both sims.
    let mut cur_a = AudioCursor::new();
    cur_a.sync_to_ring(sim_a.world.opaque::<AudioStore>().tap_ring());
    let mut cur_b = AudioCursor::new();
    cur_b.sync_to_ring(sim_b.world.opaque::<AudioStore>().tap_ring());
    let mut wav_a = WavBufSink::new();
    let mut wav_b = WavBufSink::new();

    for t in 0..25u32 {
        if t == 5 || t == 12 {
            let mut steal_cue = Cue::spatial(1, Vec3::new(0.0, 0.0, -2.0));
            steal_cue.gain = 0.18;
            steal_cue.priority = Some(220);
            steal_cue.pitch = 1.0 + 0.1 * (t as f32 / 12.0);
            sim_a
                .world
                .opaque_mut::<AudioStore>()
                .play(&steal_cue)
                .expect("play steal a");
            sim_b
                .world
                .opaque_mut::<AudioStore>()
                .play(&steal_cue)
                .expect("play steal b");
        }
        sim_a.step().expect("step a");
        sim_b.step().expect("step b");
        cur_a.drain_sim(&sim_a, &mut wav_a).expect("drain a");
        cur_b.drain_sim(&sim_b, &mut wav_b).expect("drain b");
        assert_eq!(
            sim_a.hash().expect("hash a"),
            sim_b.hash().expect("hash b"),
            "audio mid-voice snapshot divergence at post-restore tick {t}"
        );
    }

    let bytes_a = wav_a.into_wav_pcm16_le().expect("wav a");
    let bytes_b = wav_b.into_wav_pcm16_le().expect("wav b");
    assert_eq!(bytes_a, bytes_b, "post-restore WAV bytes must be identical");

    let qa = analyze_pcm(wav_a.samples(), &AudioQaBudgets::default()).expect("analyze_pcm");
    assert!(
        qa.passed(),
        "audio golden case QA failed: {:?}",
        qa.warnings
    );
    assert_eq!(qa.click_count, 0);

    let bench = bench_mixer(16, 16, 0x5343_5249_4d5f_4d36).expect("bench_mixer");
    let tel = sim_a.world.resource::<AudioTelemetry>().clone();
    assert!(
        tel.has_lufs,
        "expected gated ITU-R BS.1770-4 LUFS over 0.75 s"
    );

    let mut h = Fnv1a64::new();
    h.write_str(&sim_a.hash().expect("final hash"));
    h.write_bytes(&bytes_a);
    h.write_u64(tel.blocks_mixed);
    h.write_u64(tel.sample_clock);
    h.write_u64(tel.played);
    h.write_u64(tel.stolen);
    h.write_f32(tel.rms_dbfs);
    h.write_f32(tel.peak_dbfs);
    h.write_f32(tel.integrated_lufs);
    h.write_f32(tel.band_low);
    h.write_f32(tel.band_mid);
    h.write_f32(tel.band_high);
    h.write_u64(bench.output_hash);
    h.finish()
}

fn case_m6_ui_layout_focus_raster_and_snapshot() -> u64 {
    use scrim_core::{App, Config, Ctx, Error};
    use scrim_ui::{
        Align, FocusDir, Layout, NodeId, PLUGIN, SizeSpec, UiCanvasBuf, UiConfig, UiEngine,
        UiImageBuf, UiNode, UiQaBudgets, UiScriptOp, UiStore, UiTelemetry, UiTheme, WidgetKind,
        apply_script, decode_suid, encode_suid, evaluate_qa, hit_test, move_focus, rasterize_rgba8,
    };

    let theme = UiTheme::from_toml_str(
        r##"
        [spacing]
        pad_sm = 4.0
        pad_md = 6.0
        gap_sm = 4.0

        [palette]
        canvas_bg = "#12161c"
        surface = "#1c212a"
        text = "#ecf1f8"
        accent = "#3898e4"
        "##,
    )
    .expect("golden theme valid");

    let mut eng = UiEngine::new(320.0, 200.0, theme).expect("golden engine");
    let mut canvas = UiCanvasBuf::new(16, 16).expect("canvas");
    canvas.fill([36, 98, 178, 255]);
    canvas.set_pixel(4, 5, [250, 210, 60, 255]);
    eng.register_canvas(1, canvas).expect("register canvas");

    let mut img = vec![0u8; 8 * 8 * 4];
    for (i, px) in img.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let v = ((i as u32) * 3) as u8;
        *px = [64, v.wrapping_add(80), 180, 255];
    }
    eng.register_image(2, UiImageBuf::new(8, 8, img).expect("image"))
        .expect("register image");

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.key = "root".into();
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(320.0);
    root.height = SizeSpec::Fixed(200.0);
    root.padding = [6.0, 6.0, 6.0, 6.0];
    root.gap = 4.0;
    root.bg = Some(eng.theme.palette.surface);
    let root_id = eng.add_node(None, root).unwrap();

    // Row with Label, Chip, Progress
    let mut top = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    top.layout = Layout::Row;
    top.width = SizeSpec::Fixed(308.0);
    top.height = SizeSpec::Fixed(26.0);
    top.gap = 6.0;
    top.align = Align::Center;
    let top_id = eng.add_node(Some(root_id), top).unwrap();

    let mut lbl = UiNode::new(
        NodeId(0),
        Some(top_id),
        WidgetKind::Label {
            text: "HUD OK".into(),
            scale: 1,
            wrap: true,
        },
    );
    lbl.key = "lbl".into();
    lbl.width = SizeSpec::Fixed(80.0);
    eng.add_node(Some(top_id), lbl).unwrap();

    let mut chip = UiNode::new(
        NodeId(0),
        Some(top_id),
        WidgetKind::Chip {
            label: "ON".into(),
            selected: true,
            scale: 1,
        },
    );
    chip.key = "chip".into();
    chip.action = "ui.chip".into();
    chip.width = SizeSpec::Fixed(48.0);
    chip.height = SizeSpec::Fixed(24.0);
    let _chip_id = eng.add_node(Some(top_id), chip).unwrap();

    let mut prog = UiNode::new(NodeId(0), Some(top_id), WidgetKind::Progress { value: 0.6 });
    prog.width = SizeSpec::Fixed(90.0);
    prog.height = SizeSpec::Fixed(12.0);
    eng.add_node(Some(top_id), prog).unwrap();

    // 2x2 Grid: Button, Choice, Check, Slider
    let mut grid = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    grid.layout = Layout::Grid { columns: 2 };
    grid.width = SizeSpec::Fixed(308.0);
    grid.height = SizeSpec::Fixed(60.0);
    grid.gap = 4.0;
    let grid_id = eng.add_node(Some(root_id), grid).unwrap();

    let mut btn = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Button {
            label: "Go".into(),
            scale: 1,
        },
    );
    btn.key = "btn".into();
    btn.action = "ui.go".into();
    btn.width = SizeSpec::Fixed(120.0);
    btn.height = SizeSpec::Fixed(26.0);
    let btn_id = eng.add_node(Some(grid_id), btn).unwrap();

    let mut choice = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Choice {
            options: vec!["A".into(), "B".into(), "C".into()],
            selected: 0,
            scale: 1,
        },
    );
    choice.key = "choice".into();
    choice.action = "ui.choice".into();
    choice.width = SizeSpec::Fixed(120.0);
    choice.height = SizeSpec::Fixed(26.0);
    let choice_id = eng.add_node(Some(grid_id), choice).unwrap();

    let mut check = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Check {
            label: "SFX".into(),
            checked: false,
            scale: 1,
        },
    );
    check.key = "check".into();
    check.action = "ui.sfx".into();
    check.width = SizeSpec::Fixed(120.0);
    check.height = SizeSpec::Fixed(26.0);
    let check_id = eng.add_node(Some(grid_id), check).unwrap();

    let mut slider = UiNode::new(
        NodeId(0),
        Some(grid_id),
        WidgetKind::Slider {
            value: 0.4,
            min: 0.0,
            max: 1.0,
            step: 0.1,
        },
    );
    slider.key = "slider".into();
    slider.action = "ui.vol".into();
    slider.width = SizeSpec::Fixed(120.0);
    slider.height = SizeSpec::Fixed(26.0);
    let slider_id = eng.add_node(Some(grid_id), slider).unwrap();

    // Bottom Row: Stack(Radial + Canvas), Image, Scroll
    let mut bottom = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    bottom.layout = Layout::Row;
    bottom.width = SizeSpec::Fixed(308.0);
    bottom.height = SizeSpec::Fixed(80.0);
    bottom.gap = 6.0;
    let bottom_id = eng.add_node(Some(root_id), bottom).unwrap();

    let mut stack = UiNode::new(NodeId(0), Some(bottom_id), WidgetKind::Box);
    stack.layout = Layout::Stack;
    stack.width = SizeSpec::Fixed(52.0);
    stack.height = SizeSpec::Fixed(52.0);
    stack.align = Align::Center;
    let stack_id = eng.add_node(Some(bottom_id), stack).unwrap();

    let mut radial = UiNode::new(
        NodeId(0),
        Some(stack_id),
        WidgetKind::Radial {
            value: 0.72,
            start_angle_rad: 0.0,
            sweep_rad: core::f32::consts::TAU,
            thickness_px: 5.0,
        },
    );
    radial.width = SizeSpec::Fixed(48.0);
    radial.height = SizeSpec::Fixed(48.0);
    eng.add_node(Some(stack_id), radial).unwrap();

    let cnode = UiNode::new(
        NodeId(0),
        Some(stack_id),
        WidgetKind::Canvas {
            id: 1,
            width: 16,
            height: 16,
        },
    );
    eng.add_node(Some(stack_id), cnode).unwrap();

    let inode = UiNode::new(
        NodeId(0),
        Some(bottom_id),
        WidgetKind::Image {
            id: 2,
            width: 24,
            height: 24,
        },
    );
    eng.add_node(Some(bottom_id), inode).unwrap();

    let mut scroll = UiNode::new(
        NodeId(0),
        Some(bottom_id),
        WidgetKind::Scroll {
            content_w: 140.0,
            content_h: 120.0,
            offset_x: 0.0,
            offset_y: 0.0,
            show_bar: true,
        },
    );
    scroll.width = SizeSpec::Fixed(160.0);
    scroll.height = SizeSpec::Fixed(70.0);
    scroll.gap = 4.0;
    let scroll_id = eng.add_node(Some(bottom_id), scroll).unwrap();
    for i in 0..4u32 {
        let mut item = UiNode::new(
            NodeId(0),
            Some(scroll_id),
            WidgetKind::Button {
                label: format!("Row {i}"),
                scale: 1,
            },
        );
        item.action = format!("row.{i}");
        item.width = SizeSpec::Fixed(130.0);
        item.height = SizeSpec::Fixed(24.0);
        eng.add_node(Some(scroll_id), item).unwrap();
    }

    assert!(eng.update().expect("initial update"));
    assert!(!eng.update().expect("clean steady-state 1"));
    assert!(!eng.update().expect("clean steady-state 2"));

    // Focus, hit test, scripted edits, scroll clamp, in-place canvas paint-only update.
    eng.set_focus(Some(btn_id)).unwrap();
    let f1 = move_focus(&mut eng, FocusDir::Right).unwrap();
    let f2 = move_focus(&mut eng, FocusDir::Down).unwrap();
    let br = eng.rect_of(btn_id).unwrap();
    let hit = hit_test(&eng, br.center_x(), br.center_y(), true);
    let script_rep = apply_script(
        &mut eng,
        &[
            UiScriptOp::ToggleCheck { node: check_id.0 },
            UiScriptOp::SelectChoice {
                node: choice_id.0,
                index: 2,
            },
            UiScriptOp::SetSlider {
                node: slider_id.0,
                value: 0.8,
            },
            UiScriptOp::Scroll {
                node: scroll_id.0,
                dx: 0.0,
                dy: 18.0,
            },
        ],
    )
    .unwrap();

    let layouts_before_canvas = eng.stats().layout_passes;
    let paints_before_canvas = eng.stats().paint_passes;
    eng.mutate_canvas_in_place(1, |c| {
        c.set_pixel(8, 8, [255, 80, 120, 255]);
    })
    .unwrap();
    assert!(eng.update().unwrap());
    assert_eq!(eng.stats().layout_passes, layouts_before_canvas);
    assert_eq!(eng.stats().paint_passes, paints_before_canvas + 1);

    let mut rgba = vec![0u8; 320 * 200 * 4];
    let rstats = rasterize_rgba8(
        eng.display_list(),
        320,
        200,
        eng.theme.palette.canvas_bg,
        &eng.assets,
        &mut rgba,
    )
    .unwrap();

    let qa = evaluate_qa(&eng, UiQaBudgets::default());
    assert_eq!(qa.overlap_count, 0);
    assert_eq!(qa.clip_count, 0);
    assert_eq!(qa.out_of_bounds_count, 0);
    assert_eq!(qa.small_hit_count, 0);
    assert_eq!(qa.low_contrast_count, 0);
    assert_eq!(qa.unreachable_focus_count, 0);

    let suid = encode_suid(&eng).unwrap();
    let rt = decode_suid(&suid).unwrap();
    assert_eq!(rt, eng);

    // Full App + PLUGIN 3-tick sim snapshot/restore check.
    fn init_sim_ui(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut store = ctx.opaque_mut::<UiStore>()?;
        let eng = store.engine_mut();
        let mut r = UiNode::new(NodeId(0), None, WidgetKind::Box);
        r.width = SizeSpec::Fixed(320.0);
        r.height = SizeSpec::Fixed(200.0);
        r.bg = Some(eng.theme.palette.surface);
        let rid = eng.add_node(None, r)?;
        let mut b = UiNode::new(
            NodeId(0),
            Some(rid),
            WidgetKind::Button {
                label: "OK".into(),
                scale: 1,
            },
        );
        b.action = "ok".into();
        b.width = SizeSpec::Fixed(80.0);
        b.height = SizeSpec::Fixed(28.0);
        eng.add_node(Some(rid), b)?;
        Ok(())
    }

    let mut app = App::new();
    app.plugin(&PLUGIN);
    app.system("golden::init_ui", init_sim_ui)
        .writes_opaque::<UiStore>();
    app.schedule(r#"startup = ["golden::init_ui"]"#).unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    {
        let mut cfg = sim.world.try_resource_mut::<UiConfig>().unwrap();
        cfg.viewport_w = 320.0;
        cfg.viewport_h = 200.0;
    }
    sim.step().unwrap();
    sim.step().unwrap();
    let snap = sim.try_snapshot().unwrap();
    let sim_hash_2 = sim.hash().unwrap();
    sim.step().unwrap();
    let sim_hash_3 = sim.hash().unwrap();
    sim.restore(&snap).unwrap();
    assert_eq!(sim.hash().unwrap(), sim_hash_2);
    sim.step().unwrap();
    assert_eq!(sim.hash().unwrap(), sim_hash_3);
    let tel = sim.world.try_resource::<UiTelemetry>().unwrap().clone();

    let mut h = Fnv1a64::new();
    h.write_u32(f1.map_or(u32::MAX, |n| n.0));
    h.write_u32(f2.map_or(u32::MAX, |n| n.0));
    h.write_u32(hit.map_or(u32::MAX, |n| n.0));
    h.write_u32(script_rep.ops_applied);
    h.write_u32(rstats.batches_drawn);
    h.write_u32(rstats.quads_drawn);
    h.write_u64(rstats.pixels_shaded);
    h.write_bytes(&rgba);
    h.write_bytes(&suid);
    h.write_f32(qa.min_contrast_observed);
    h.write_u32(qa.text_checked_count);
    h.write_u64(tel.steps);
    h.write_bytes(sim_hash_3.as_bytes());
    h.finish()
}

/// M8.2a deterministic skeleton retargeting gate exercising `match_bone_names`,
/// `RetargetAdapter` (T-pose Mixamo with rotated local bind axes -> relaxed `humanoid_biped`),
/// proportional root translation scaling, `retarget_clip` (union + fixed-Hz + `strip_root_xz`),
/// and `enforce_hemisphere_continuity`.
fn case_m8_anim_retarget_adapter_hash() -> u64 {
    use scrim_anim::{
        AnimClip, AnimMarker, Bone, BoneMatchConfig, BoneTrack, Keyframe, RetargetAdapter,
        RetargetClipConfig, RetargetConfig, Skeleton, Trs, enforce_hemisphere_continuity,
        match_bone_names,
    };
    use scrim_math::glam::Quat;

    let rot_bind = quat_mul(quat_from_rotation_y(0.7), quat_from_rotation_z(-0.4));
    let inv_rot_bind = Quat::from_xyzw(-rot_bind.x, -rot_bind.y, -rot_bind.z, rot_bind.w);
    let mixamo = Skeleton::new(
        "m8_mixamo_src",
        vec![
            Bone::new(
                "mixamorig:Hips",
                None,
                Trs::from_translation(Vec3::new(0.0, 1.05, 0.0)),
            ),
            Bone::new(
                "mixamorig:Spine",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.24, 0.0)),
            ),
            Bone::new(
                "mixamorig:Chest",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.27, 0.0)),
            ),
            Bone::new(
                "mixamorig:Neck",
                Some(2),
                Trs::from_translation(Vec3::new(0.0, 0.18, 0.0)),
            ),
            Bone::new(
                "mixamorig:Head",
                Some(3),
                Trs::from_translation(Vec3::new(0.0, 0.14, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftArm",
                Some(2),
                Trs::from_tr(Vec3::new(0.22, 0.10, 0.0), rot_bind),
            ),
            Bone::new(
                "mixamorig:LeftForeArm",
                Some(5),
                Trs::from_translation(quat_rotate_vec3(inv_rot_bind, Vec3::new(0.32, 0.0, 0.0))),
            ),
            Bone::new(
                "mixamorig:LeftHand",
                Some(6),
                Trs::from_translation(quat_rotate_vec3(inv_rot_bind, Vec3::new(0.28, 0.0, 0.0))),
            ),
            Bone::new(
                "mixamorig:RightArm",
                Some(2),
                Trs::from_translation(Vec3::new(-0.22, 0.10, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightForeArm",
                Some(8),
                Trs::from_translation(Vec3::new(-0.32, 0.0, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightHand",
                Some(9),
                Trs::from_translation(Vec3::new(-0.28, 0.0, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftUpLeg",
                Some(0),
                Trs::from_translation(Vec3::new(0.12, -0.06, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftLeg",
                Some(11),
                Trs::from_translation(Vec3::new(0.0, -0.48, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftFoot",
                Some(12),
                Trs::from_translation(Vec3::new(0.0, -0.48, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightUpLeg",
                Some(0),
                Trs::from_translation(Vec3::new(-0.12, -0.06, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightLeg",
                Some(14),
                Trs::from_translation(Vec3::new(0.0, -0.48, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightFoot",
                Some(15),
                Trs::from_translation(Vec3::new(0.0, -0.48, 0.0)),
            ),
        ],
    )
    .unwrap();
    let biped = Skeleton::humanoid_biped("m8_biped_tgt");

    let rep = match_bone_names(&mixamo, &biped, &BoneMatchConfig::default()).unwrap();
    assert_eq!(rep.map.len(), 17);

    let adapter = RetargetAdapter::new(
        &mixamo,
        &biped,
        &RetargetConfig {
            root_translation_bone: Some("pelvis".into()),
            ..Default::default()
        },
    )
    .unwrap();

    let clip = AnimClip::new(
        "m8_retarget_demo",
        1.0,
        Some("mixamorig:Hips".into()),
        vec![
            BoneTrack::new("mixamorig:Hips")
                .with_translations(vec![
                    Keyframe::new(0.0, Vec3::new(0.0, 1.05, 0.0)),
                    Keyframe::new(0.5, Vec3::new(0.35, 1.25, 0.50)),
                    Keyframe::new(1.0, Vec3::new(0.70, 1.05, 1.00)),
                ])
                .with_rotations(vec![
                    Keyframe::new(0.0, quat_from_rotation_y(0.0)),
                    Keyframe::new(0.5, quat_from_rotation_y(1.8)),
                    Keyframe::new(1.0, quat_from_rotation_y(3.6)),
                ]),
            BoneTrack::new("mixamorig:LeftArm").with_rotations(vec![
                Keyframe::new(0.0, rot_bind),
                Keyframe::new(0.5, quat_mul(quat_from_axis_angle(Vec3::X, 0.85), rot_bind)),
                Keyframe::new(1.0, quat_mul(quat_from_rotation_z(0.65), rot_bind)),
            ]),
            BoneTrack::new("mixamorig:LeftForeArm").with_rotations(vec![
                Keyframe::new(0.0, Quat::IDENTITY),
                Keyframe::new(0.5, quat_from_rotation_y(-0.9)),
                Keyframe::new(1.0, Quat::IDENTITY),
            ]),
            BoneTrack::new("mixamorig:RightUpLeg").with_rotations(vec![
                Keyframe::new(0.0, Quat::IDENTITY),
                Keyframe::new(0.5, quat_from_rotation_x(-0.55)),
                Keyframe::new(1.0, Quat::IDENTITY),
            ]),
        ],
        vec![AnimMarker::new(0.5, "apex")],
    )
    .unwrap();

    let out_clip = adapter
        .retarget_clip(
            &clip,
            &RetargetClipConfig {
                sample_hz: Some(24.0),
                strip_root_xz: true,
                ..Default::default()
            },
        )
        .unwrap();

    let mut h = Fnv1a64::new();
    for (&s, &t) in &rep.map {
        h.write_u32(u32::from(s));
        h.write_u32(u32::from(t));
    }
    h.write_f32(adapter.root_translation_scale());

    let mut sample_local = biped.bind_local_pose();
    let mut sample_model = scrim_anim::ModelPose::default();
    let mut pelvis_rots = Vec::new();
    for step in 0..=12u32 {
        let time = (step as f32) / 12.0;
        out_clip.sample_into(&biped, time, false, &mut sample_local);
        biped.eval_model_pose(&sample_local, &mut sample_model);
        for (l, m) in sample_local.bones.iter().zip(sample_model.bones.iter()) {
            for v in [
                l.translation.x,
                l.translation.y,
                l.translation.z,
                l.rotation.x,
                l.rotation.y,
                l.rotation.z,
                l.rotation.w,
                m.translation.x,
                m.translation.y,
                m.translation.z,
                m.rotation.x,
                m.rotation.y,
                m.rotation.z,
                m.rotation.w,
            ] {
                h.write_f32(v);
            }
        }
        let mut q = sample_local.bones[1].rotation;
        if step % 2 == 1 {
            q = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
        }
        pelvis_rots.push(q);
    }
    enforce_hemisphere_continuity(&mut pelvis_rots).unwrap();
    for q in pelvis_rots {
        h.write_f32(q.x);
        h.write_f32(q.y);
        h.write_f32(q.z);
        h.write_f32(q.w);
    }
    h.finish()
}

/// Exercises M8.2b (`scrim-math::sdf`, `scrim-anim::retarget::constraints`,
/// `scrim-anim::retarget::fit`): analytical SDF trees + segment closest points,
/// all 4 `JointAxisKind` parameterizations/Jacobians/projections, linear couplings
/// with unilateral contact override, quantile capsule fitting, stateless lever-arm
/// SDF seating + self-collision clearance, and sign-flip-invariant windowed smoothing.
fn case_m8_sdf_constraints_and_fit_hash() -> u64 {
    use scrim_anim::{
        Bone, BoneCapsuleSpec, CouplingMode, JointAxisKind, JointFrame, JointLimitSpec,
        LeverArmSeatConfig, LinearJointCoupling, Skeleton, SmoothingKernel, Trs, WindowEdgeMode,
        WindowSmoothConfig, apply_couplings_q, coupling_residual_and_weight,
        fit_capsule_from_samples, seat_chain_lever_arm_sdf, smooth_quat_window, smooth_vec3_window,
        validate_coupling_system,
    };
    use scrim_math::glam::Quat;
    use scrim_math::sdf::{
        SdfNode, SdfPrimitive, closest_points_segment_segment_f32,
        closest_points_segment_segment_f64,
    };

    let mut h = Fnv1a64::new();

    // 1. Segment-segment closest points (skew + parallel) and composite analytical SDF tree.
    let seg_skew = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.4, -0.5, 0.3],
        [0.6, 0.7, 0.3],
    )
    .unwrap();
    let seg_par = closest_points_segment_segment_f32(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 0.25, 0.0),
        Vec3::new(1.5, 0.25, 0.0),
    )
    .unwrap();
    for v in [
        seg_skew.s,
        seg_skew.t,
        seg_skew.dist,
        seg_skew.c1[0],
        seg_skew.c1[1],
        seg_skew.c1[2],
        seg_skew.c2[0],
        seg_skew.c2[1],
        seg_skew.c2[2],
    ] {
        h.write_f64(v);
    }
    for v in [
        seg_par.0.x,
        seg_par.0.y,
        seg_par.0.z,
        seg_par.1.x,
        seg_par.1.y,
        seg_par.1.z,
    ] {
        h.write_f32(v);
    }

    let q_tilt = quat_from_axis_angle(Vec3::Z, 0.45);
    let sdf_tree = SdfNode::Union(vec![
        SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.35 }),
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Capsule {
                a: [0.0, -0.2, 0.0],
                b: [0.0, 0.2, 0.0],
                radius: 0.12,
            })),
            rotation_xyzw: [
                f64::from(q_tilt.x),
                f64::from(q_tilt.y),
                f64::from(q_tilt.z),
                f64::from(q_tilt.w),
            ],
            translation: [0.6, 0.1, -0.2],
        },
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::RoundedBox {
                half_extents: [0.2, 0.15, 0.1],
                radius: 0.04,
            })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-0.5, 0.2, 0.3],
        },
        SdfNode::Primitive(SdfPrimitive::Cylinder {
            half_height: 0.3,
            radius: 0.15,
        }),
        SdfNode::Primitive(SdfPrimitive::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: -0.4,
        }),
    ]);
    sdf_tree.validate().unwrap();
    for probe in [
        [0.0, 0.0, 0.0],
        [0.45, 0.15, -0.1],
        [-0.55, 0.32, 0.41],
        [0.1, -0.35, 0.05],
    ] {
        let q = sdf_tree.query(probe).unwrap();
        h.write_f64(q.signed_distance);
        for v in q.normal {
            h.write_f64(v);
        }
        for v in q.closest_point {
            h.write_f64(v);
        }
        h.write_f64(if q.min_curvature_radius.is_infinite() {
            -1.0
        } else {
            q.min_curvature_radius
        });
    }

    // 2. Joint limits, Jacobians, projections, and couplings across all 4 JointAxisKind variants.
    let frame = JointFrame {
        long_axis: Vec3::X,
        flex_axis: Vec3::Y,
        lateral_axis: Vec3::Z,
    };
    let (s55, c55) = dmath::sin_cos(55.0_f32.to_radians());
    let specs = vec![
        JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: quat_from_rotation_z(0.2),
            kind: JointAxisKind::Hinge1,
            primary_rad: [-0.5, 1.6],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.1, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 1,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.7,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-0.4, 1.5],
            secondary_rad: [-0.4, 0.4],
            preferred_rad: [0.0, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 2,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::ObliqueSaddle2 {
                axis_1: Vec3::Y,
                axis_2: Vec3::new(0.0, c55, s55),
                diag_slab: Some([1.0, 1.0, -0.6, 0.8]),
            },
            primary_rad: [-1.0, 1.0],
            secondary_rad: [-1.0, 1.0],
            preferred_rad: [0.0, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 3,
            frame,
            neutral_offset: quat_from_rotation_x(-0.15),
            kind: JointAxisKind::SphericalSwingTwist3 {
                twist_rad: [-1.1, 1.1],
                abd_narrow_k: 0.5,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-1.4, 1.4],
            secondary_rad: [-1.0, 1.0],
            preferred_rad: [0.0, 0.0, 0.0],
        },
    ];
    for (i, spec) in specs.iter().enumerate() {
        let probe_q = [0.85 - (i as f32) * 0.1, 0.55, -0.35];
        let clamped = spec.clamp_q(probe_q);
        let rot = spec.eval_local_rotation(clamped);
        let jac = spec.local_rotation_jacobian(clamped);
        let (proj_q, proj_r) = spec.project_local_rotation(rot).unwrap();
        for v in clamped.into_iter().chain(proj_q) {
            h.write_f32(v);
        }
        for v in [
            rot.x, rot.y, rot.z, rot.w, proj_r.x, proj_r.y, proj_r.z, proj_r.w,
        ] {
            h.write_f32(v);
        }
        h.write_u32(u32::from(jac.dof_count));
        for axis in jac.axes_parent {
            for v in axis {
                h.write_f64(v);
            }
        }
    }

    let couplings = vec![
        LinearJointCoupling {
            dst: (1, 0),
            bias_rad: 0.0,
            terms: vec![((0, 0), 0.75)],
            weight: 1.0,
            mode: CouplingMode::Hard,
        },
        LinearJointCoupling {
            dst: (2, 0),
            bias_rad: 0.0,
            terms: vec![((1, 0), 0.667)],
            weight: 1.5,
            mode: CouplingMode::UnilateralContactOverride {
                override_pad: 0,
                blocked_weight_fraction: 0.05,
            },
        },
    ];
    let dof_map = validate_coupling_system(&specs, &couplings, 4).unwrap();
    let mut q_vec = [1.1_f32, 0.2, 0.35, 0.1, 0.7, 0.4, -0.2, 0.3];
    apply_couplings_q(&specs, &couplings, 4, &mut q_vec).unwrap();
    for v in q_vec {
        h.write_f32(v);
    }
    let (res, w_eff) = coupling_residual_and_weight(
        &couplings[1],
        &dof_map,
        &[1.1, 0.825, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
        &[0.6],
    )
    .unwrap();
    h.write_f64(res);
    h.write_f64(w_eff);

    // 3. Quantile capsule fit, lever-arm SDF seating, and windowed smoothing.
    let mut pts = Vec::new();
    for i in 0..12 {
        let t = (i as f32) * 0.01;
        let (s, c) = dmath::sin_cos((i as f32) * 0.9);
        pts.push(Vec3::new(t, 0.018 * c, 0.018 * s));
    }
    pts.push(Vec3::new(4.0, 7.0, 0.0));
    let fitted = fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &pts, 0.90, 0.05, 6, 0.005).unwrap();
    for v in [
        fitted.a.x,
        fitted.a.y,
        fitted.a.z,
        fitted.b.x,
        fitted.b.y,
        fitted.b.z,
        fitted.radius,
    ] {
        h.write_f32(v);
    }

    let skel = Skeleton::new(
        "m8_seat",
        vec![
            Bone::new("hub", None, Trs::IDENTITY),
            Bone::new(
                "arm_a",
                Some(0),
                Trs::from_translation(Vec3::new(0.025, 0.0, 0.0)),
            ),
            Bone::new(
                "arm_b",
                Some(0),
                Trs::from_tr(
                    Vec3::new(-0.025, 0.0, 0.0),
                    quat_from_rotation_y(std::f32::consts::PI),
                ),
            ),
        ],
    )
    .unwrap();
    let seat_specs = vec![
        JointLimitSpec {
            bone_idx: 1,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.0,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-2.4, 2.4],
            secondary_rad: [-2.4, 2.4],
            preferred_rad: [0.0; 3],
        },
        JointLimitSpec {
            bone_idx: 2,
            frame,
            neutral_offset: quat_from_rotation_y(std::f32::consts::PI),
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.0,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-2.4, 2.4],
            secondary_rad: [-2.4, 2.4],
            preferred_rad: [0.0; 3],
        },
    ];
    let seat_caps = vec![
        BoneCapsuleSpec {
            bone_idx: 1,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.05, 0.0, 0.0),
            radius: 0.012,
        },
        BoneCapsuleSpec {
            bone_idx: 2,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.05, 0.0, 0.0),
            radius: 0.012,
        },
    ];
    let sphere_sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.035 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 0.045, 0.0],
    };
    let mut local_pose = skel.bind_local_pose();
    let mut seat_q = [0.0_f32, 2.05, 0.0, 2.05];
    let rep = seat_chain_lever_arm_sdf(
        &skel,
        &seat_specs,
        &[],
        &seat_caps,
        &[(1, 2)],
        &sphere_sdf,
        LeverArmSeatConfig {
            max_iters: 12,
            ..LeverArmSeatConfig::default()
        },
        &mut local_pose,
        &mut seat_q,
    )
    .unwrap();
    for v in seat_q {
        h.write_f32(v);
    }
    for v in [
        rep.initial_max_sdf_penetration,
        rep.final_max_sdf_penetration,
        rep.initial_max_self_penetration,
        rep.final_max_self_penetration,
    ] {
        h.write_f32(v);
    }

    let mut q_seq = Vec::new();
    let mut v_seq = Vec::new();
    for i in 0..11 {
        let ang = (155.0 + (i as f32) * 5.0).to_radians();
        let mut q = quat_from_rotation_y(ang);
        if i % 2 == 1 {
            q = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
        }
        q_seq.push(q);
        v_seq.push(Vec3::new(
            (i as f32) * 0.1,
            if i == 5 { 1.0 } else { 0.0 },
            -0.2,
        ));
    }
    let smooth_cfg = WindowSmoothConfig {
        half_window: 2,
        kernel: SmoothingKernel::Gaussian { sigma_samples: 1.2 },
        edge_mode: WindowEdgeMode::Reflect,
    };
    for q in smooth_quat_window(&q_seq, smooth_cfg).unwrap() {
        for v in [q.x, q.y, q.z, q.w] {
            h.write_f32(v);
        }
    }
    for p in smooth_vec3_window(&v_seq, smooth_cfg).unwrap() {
        for v in [p.x, p.y, p.z] {
            h.write_f32(v);
        }
    }

    h.finish()
}

/// Deterministic M8.2c hash exercising analytical SDF Hessians (`query_with_hessian`),
/// coupled multi-contact LM grasp/contact optimization (`cyl_power`, `slab_pinch` with
/// disabled pad & dorsal guard, and non-humanoid `claw_3jaw_gripper` with lever-arm warm start),
/// Coulomb friction-cone force equilibrium, Ferrari–Canny force closure (`ε`),
/// quarter-frame contact QA, and hemisphere-invariant clip-stitch continuity QA.
fn case_m8_anim_contact_solver_hash() -> u64 {
    use scrim_anim::{
        AnimClip, Bone, BoneCapsuleSpec, BoneTrack, ContactPadSpec, ContactSolverConfig,
        CouplingMode, DEFAULT_STITCH_DOT_TOL, JointAxisKind, JointFrame, JointLimitSpec, Keyframe,
        LeverArmSeatConfig, LinearJointCoupling, Skeleton, Trs, check_clip_stitch_continuity,
        evaluate_contact_objective, evaluate_ferrari_canny_epsilon, require_chain_bones,
        sample_quarter_frame_contacts, solve_multi_contact_lm,
    };
    use scrim_math::glam::Quat;
    use scrim_math::sdf::{SdfNode, SdfPrimitive};
    use scrim_math::spatial::{
        normalize4, quat_from_axis_angle, quat_from_rotation_x, quat_from_rotation_y, quat_mul,
    };

    let mut h = Fnv1a64::new();

    // 1. Analytical SDF Hessians across transformed primitives and Union.
    let q_tilt = quat_from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize(), 0.72);
    let sdf_tree = SdfNode::Union(vec![
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Capsule {
                a: [0.0, -0.05, 0.0],
                b: [0.0, 0.05, 0.0],
                radius: 0.02,
            })),
            rotation_xyzw: [
                f64::from(q_tilt.x),
                f64::from(q_tilt.y),
                f64::from(q_tilt.z),
                f64::from(q_tilt.w),
            ],
            translation: [0.15, 0.04, -0.06],
        },
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::RoundedBox {
                half_extents: [0.05, 0.04, 0.03],
                radius: 0.01,
            })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-0.12, 0.05, 0.04],
        },
        SdfNode::Primitive(SdfPrimitive::Cylinder {
            half_height: 0.08,
            radius: 0.032,
        }),
    ]);
    let prepared = sdf_tree.prepare().unwrap();
    for probe in [
        [0.045, 0.01, 0.02],
        [0.18, 0.06, -0.03],
        [-0.18, 0.09, 0.08],
        [0.02, 0.11, -0.01],
    ] {
        let (q, hess) = prepared.query_with_hessian(probe).unwrap();
        h.write_f64(q.signed_distance);
        for v in q.normal {
            h.write_f64(v);
        }
        for row in hess {
            for v in row {
                h.write_f64(v);
            }
        }
    }

    // 2. Coupled multi-contact LM on opposing articulated hand-like rig vs cylinder (with
    //    UnilateralContactOverride coupling & pairwise self-collision) + Ferrari-Canny ε.
    let frame = JointFrame {
        long_axis: Vec3::Y,
        flex_axis: Vec3::X,
        lateral_axis: Vec3::NEG_Z,
    };
    let thumb_rest = normalize4(quat_mul(
        quat_from_axis_angle(Vec3::Y, 0.95),
        quat_from_axis_angle(Vec3::X, 0.55),
    ));
    let hand = Skeleton::new(
        "m8_contact_hand",
        vec![
            Bone::new("palm", None, Trs::IDENTITY),
            Bone::new(
                "f0_p",
                Some(0),
                Trs::from_translation(Vec3::new(-0.024, 0.045, 0.0)),
            ),
            Bone::new(
                "f0_m",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.036, 0.0)),
            ),
            Bone::new(
                "f0_d",
                Some(2),
                Trs::from_translation(Vec3::new(0.0, 0.024, 0.0)),
            ),
            Bone::new(
                "f1_p",
                Some(0),
                Trs::from_translation(Vec3::new(0.012, 0.045, 0.0)),
            ),
            Bone::new(
                "f1_m",
                Some(4),
                Trs::from_translation(Vec3::new(0.0, 0.038, 0.0)),
            ),
            Bone::new(
                "f1_d",
                Some(5),
                Trs::from_translation(Vec3::new(0.0, 0.025, 0.0)),
            ),
            Bone::new(
                "th_cmc",
                Some(0),
                Trs::from_tr(Vec3::new(-0.038, 0.012, 0.028), thumb_rest),
            ),
            Bone::new(
                "th_mcp",
                Some(7),
                Trs::from_translation(Vec3::new(0.0, 0.032, 0.0)),
            ),
            Bone::new(
                "th_ip",
                Some(8),
                Trs::from_translation(Vec3::new(0.0, 0.025, 0.0)),
            ),
        ],
    )
    .unwrap();
    let req_ids = require_chain_bones(&hand, &["palm", "f0_d", "th_ip"]).unwrap();
    for id in req_ids {
        h.write_u32(u32::from(id));
    }

    let (s55, c55) = dmath::sin_cos(55.0_f32.to_radians());
    let hand_specs = vec![
        JointLimitSpec {
            bone_idx: 1,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.65,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-0.35, 1.65],
            secondary_rad: [-0.3, 0.3],
            preferred_rad: [0.3, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 2,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [0.0, 1.85],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.3, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 3,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-0.15, 1.5],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.2, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 4,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.65,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-0.35, 1.65],
            secondary_rad: [-0.3, 0.3],
            preferred_rad: [0.3, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 5,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [0.0, 1.85],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.3, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 6,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-0.15, 1.5],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.2, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 7,
            frame,
            neutral_offset: thumb_rest,
            kind: JointAxisKind::ObliqueSaddle2 {
                axis_1: Vec3::X,
                axis_2: Vec3::new(c55, 0.0, -s55),
                diag_slab: None,
            },
            primary_rad: [-1.1, 1.3],
            secondary_rad: [-1.1, 1.1],
            preferred_rad: [0.2, 0.1, 0.0],
        },
        JointLimitSpec {
            bone_idx: 8,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-0.2, 1.4],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.25, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 9,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-0.2, 1.4],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.2, 0.0, 0.0],
        },
    ];
    let hand_pads = vec![
        ContactPadSpec {
            bone_idx: 0,
            local_point: Vec3::new(0.0, 0.025, 0.01),
            local_normal: Vec3::Z,
            target_depth: -0.002,
            seat_weight: 100.0,
            pen_weight: 2_000.0,
            align_weight: 0.01,
            friction_mu: 0.7,
            opposition_strength: 0.35,
            contact_enabled: true,
        },
        ContactPadSpec {
            bone_idx: 3,
            local_point: Vec3::new(0.0, 0.018, 0.006),
            local_normal: Vec3::Z,
            target_depth: -0.0015,
            seat_weight: 500.0,
            pen_weight: 5_000.0,
            align_weight: 0.015,
            friction_mu: 0.7,
            opposition_strength: 0.6,
            contact_enabled: true,
        },
        ContactPadSpec {
            bone_idx: 6,
            local_point: Vec3::new(0.0, 0.019, 0.006),
            local_normal: Vec3::Z,
            target_depth: -0.0015,
            seat_weight: 500.0,
            pen_weight: 5_000.0,
            align_weight: 0.015,
            friction_mu: 0.7,
            opposition_strength: 0.6,
            contact_enabled: true,
        },
        ContactPadSpec {
            bone_idx: 9,
            local_point: Vec3::new(0.0, 0.022, -0.006),
            local_normal: Vec3::NEG_Z,
            target_depth: -0.0015,
            seat_weight: 600.0,
            pen_weight: 5_500.0,
            align_weight: 0.015,
            friction_mu: 0.7,
            opposition_strength: 1.0,
            contact_enabled: true,
        },
        // One-sided dorsal guard on f0_d (`seat_weight == 0.0`).
        ContactPadSpec {
            bone_idx: 3,
            local_point: Vec3::new(0.0, 0.010, -0.006),
            local_normal: Vec3::NEG_Z,
            target_depth: 0.001,
            seat_weight: 0.0,
            pen_weight: 5_000.0,
            align_weight: 0.0,
            friction_mu: 0.0,
            opposition_strength: 0.0,
            contact_enabled: true,
        },
    ];
    let hand_couplings = vec![
        LinearJointCoupling {
            dst: (3, 0),
            bias_rad: 0.0,
            terms: vec![((2, 0), 0.667)],
            weight: 0.01,
            mode: CouplingMode::UnilateralContactOverride {
                override_pad: 1,
                blocked_weight_fraction: 0.05,
            },
        },
        LinearJointCoupling {
            dst: (6, 0),
            bias_rad: 0.0,
            terms: vec![((5, 0), 0.667)],
            weight: 0.01,
            mode: CouplingMode::UnilateralContactOverride {
                override_pad: 2,
                blocked_weight_fraction: 0.05,
            },
        },
    ];
    let hand_caps = vec![
        BoneCapsuleSpec {
            bone_idx: 3,
            local_a: Vec3::new(0.0, 0.002, 0.0),
            local_b: Vec3::new(0.0, 0.018, 0.0),
            radius: 0.0055,
        },
        BoneCapsuleSpec {
            bone_idx: 6,
            local_a: Vec3::new(0.0, 0.002, 0.0),
            local_b: Vec3::new(0.0, 0.019, 0.0),
            radius: 0.0055,
        },
        BoneCapsuleSpec {
            bone_idx: 9,
            local_a: Vec3::new(0.0, 0.002, 0.0),
            local_b: Vec3::new(0.0, 0.022, 0.0),
            radius: 0.0065,
        },
    ];
    let hand_pairs = vec![(3, 6), (3, 9), (6, 9)];
    let q_cyl = quat_from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
    let cyl_sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
            half_height: 0.08,
            radius: 0.032,
        })),
        rotation_xyzw: [
            f64::from(q_cyl.x),
            f64::from(q_cyl.y),
            f64::from(q_cyl.z),
            f64::from(q_cyl.w),
        ],
        translation: [0.0, 0.055, 0.046],
    };
    let q_ref = [
        0.45_f32, 0.0, 0.45, 0.30, 0.45, 0.0, 0.45, 0.30, 0.35, 0.15, 0.40, 0.30,
    ];
    let mut q_cyl_sol = [
        0.65_f32, 0.0, 0.65, 0.45, 0.65, 0.0, 0.65, 0.45, 0.45, 0.20, 0.55, 0.40,
    ];
    let mut lp_hand = hand.bind_local_pose();
    let cfg_cyl = ContactSolverConfig {
        max_iters: 10,
        com_world: Vec3::new(0.0, 0.055, 0.046),
        characteristic_radius: 0.032,
        ..ContactSolverConfig::default()
    };
    let obj_sample = evaluate_contact_objective(
        &hand,
        &hand_specs,
        &hand_couplings,
        &hand_pads,
        &hand_caps,
        &hand_pairs,
        &cyl_sdf,
        &cfg_cyl,
        &q_ref,
        &lp_hand,
        &q_cyl_sol,
        0.0,
    )
    .unwrap();
    h.write_f64(obj_sample.energy);
    for g in &obj_sample.gradient {
        h.write_f64(*g);
    }

    let rep_cyl = solve_multi_contact_lm(
        &hand,
        &hand_specs,
        &hand_couplings,
        &hand_pads,
        &hand_caps,
        &hand_pairs,
        &cyl_sdf,
        &cfg_cyl,
        &q_ref,
        &mut lp_hand,
        &mut q_cyl_sol,
    )
    .unwrap();
    for v in q_cyl_sol {
        h.write_f32(v);
    }
    h.write_u32(rep_cyl.iterations);
    h.write_u32(rep_cyl.accepted_steps);
    h.write_f64(rep_cyl.final_energy);
    for v in [
        rep_cyl.max_seat_error,
        rep_cyl.max_guard_penetration,
        rep_cyl.max_self_penetration,
        rep_cyl.max_bone_stretch,
        rep_cyl.wrench_force_residual,
        rep_cyl.wrench_torque_residual,
    ] {
        h.write_f32(v);
    }
    for p in &rep_cyl.pads {
        for v in [
            p.signed_distance,
            p.normal_alignment_deg,
            p.engagement_alpha,
            p.normal_force,
            p.force_world.x,
            p.force_world.y,
            p.force_world.z,
        ] {
            h.write_f32(v);
        }
    }
    let mus: Vec<f32> = hand_pads.iter().map(|p| p.friction_mu).collect();
    let fc = evaluate_ferrari_canny_epsilon(&rep_cyl.pads, &mus, cfg_cyl.com_world, 0.032, 0.01)
        .unwrap();
    h.write_u8(u8::from(fc.is_force_closure));
    h.write_f64(fc.origin_simplex_distance);
    h.write_f64(fc.epsilon);
    for v in fc.worst_direction {
        h.write_f64(v);
    }

    // 3. Disabled-pad slab pinch (`contact_enabled = false` on f1_d).
    let mut pinch_pads = hand_pads.clone();
    pinch_pads[2].contact_enabled = false;
    let slab_sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Box {
            half_extents: [0.04, 0.03, 0.008],
        })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [-0.015, 0.070, 0.048],
    };
    let mut q_pinch = q_ref;
    let mut lp_pinch = hand.bind_local_pose();
    let rep_pinch = solve_multi_contact_lm(
        &hand,
        &hand_specs,
        &hand_couplings,
        &pinch_pads,
        &hand_caps,
        &hand_pairs,
        &slab_sdf,
        &ContactSolverConfig {
            max_iters: 8,
            com_world: Vec3::new(-0.015, 0.070, 0.048),
            characteristic_radius: 0.025,
            ..ContactSolverConfig::default()
        },
        &q_ref,
        &mut lp_pinch,
        &mut q_pinch,
    )
    .unwrap();
    for v in q_pinch {
        h.write_f32(v);
    }
    h.write_f64(rep_pinch.final_energy);

    // 4. Non-humanoid 3-jaw radial claw with lever-arm warm start + LM refinement.
    let claw_frame = JointFrame {
        long_axis: Vec3::X,
        flex_axis: Vec3::Z,
        lateral_axis: Vec3::NEG_Y,
    };
    let mut claw_bones = vec![Bone::new("hub", None, Trs::IDENTITY)];
    let mut claw_specs = Vec::new();
    let mut claw_pads = Vec::new();
    let mut claw_caps = Vec::new();
    for k in 0..3 {
        let ang = (k as f32) * (2.0 * std::f32::consts::PI / 3.0);
        let (s, c) = dmath::sin_cos(ang);
        let rot = quat_from_axis_angle(Vec3::Y, ang);
        let b_idx = claw_bones.len() as u16;
        claw_bones.push(Bone::new(
            format!("jaw_{k}"),
            Some(0),
            Trs::from_tr(Vec3::new(0.03 * c, 0.0, -0.03 * s), rot),
        ));
        claw_specs.push(JointLimitSpec {
            bone_idx: b_idx,
            frame: claw_frame,
            neutral_offset: rot,
            kind: JointAxisKind::Hinge1,
            primary_rad: [0.0, 2.2],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [1.0, 0.0, 0.0],
        });
        claw_pads.push(ContactPadSpec {
            bone_idx: b_idx,
            local_point: Vec3::new(0.055, 0.008, 0.0),
            local_normal: Vec3::Y,
            target_depth: 0.0,
            seat_weight: 500.0,
            pen_weight: 5_000.0,
            align_weight: 0.02,
            friction_mu: 0.8,
            opposition_strength: 1.0,
            contact_enabled: true,
        });
        claw_caps.push(BoneCapsuleSpec {
            bone_idx: b_idx,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.055, 0.0, 0.0),
            radius: 0.008,
        });
    }
    let claw = Skeleton::new("m8_claw3", claw_bones).unwrap();
    let sphere_sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.030 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 0.045, 0.0],
    };
    let mut q_claw = [1.5_f32, 1.5, 1.5];
    let mut lp_claw = claw.bind_local_pose();
    let rep_claw = solve_multi_contact_lm(
        &claw,
        &claw_specs,
        &[],
        &claw_pads,
        &claw_caps,
        &[(1, 2), (1, 3), (2, 3)],
        &sphere_sdf,
        &ContactSolverConfig {
            max_iters: 10,
            coarse_start_radius: 0.0,
            com_world: Vec3::new(0.0, 0.045, 0.0),
            characteristic_radius: 0.030,
            warm_start_lever_arm: Some(LeverArmSeatConfig::default()),
            ..ContactSolverConfig::default()
        },
        &[1.0_f32; 3],
        &mut lp_claw,
        &mut q_claw,
    )
    .unwrap();
    for v in q_claw {
        h.write_f32(v);
    }
    h.write_f64(rep_claw.final_energy);

    // 5. Quarter-frame sub-frame contact QA & clip-stitching continuity QA.
    let qa_skel = Skeleton::new(
        "m8_qa",
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "tip",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.05, 0.0)),
            ),
        ],
    )
    .unwrap();
    let clip_a = AnimClip::new(
        "m8_qa_a",
        0.2,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, Quat::IDENTITY),
            Keyframe::new(0.1, quat_from_rotation_x(0.45)),
            Keyframe::new(0.2, quat_from_rotation_y(0.3)),
        ])],
        vec![],
    )
    .unwrap();
    let clip_b = AnimClip::new(
        "m8_qa_b",
        0.2,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, -quat_from_rotation_y(0.3)),
            Keyframe::new(0.2, quat_from_rotation_y(0.6)),
        ])],
        vec![],
    )
    .unwrap();
    let plane_sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 0.0, -1.0],
        offset: -0.005,
    });
    let qf_rep = sample_quarter_frame_contacts(
        &qa_skel,
        &clip_a,
        10.0,
        &[ContactPadSpec {
            bone_idx: 1,
            local_point: Vec3::ZERO,
            local_normal: Vec3::Z,
            target_depth: 0.0,
            seat_weight: 1.0,
            pen_weight: 10.0,
            align_weight: 0.0,
            friction_mu: 0.7,
            opposition_strength: 0.5,
            contact_enabled: true,
        }],
        &[],
        &[],
        &plane_sdf,
        0.01,
    )
    .unwrap();
    h.write_u32(qf_rep.samples.len() as u32);
    h.write_f32(qf_rep.worst_penetration);
    h.write_f32(qf_rep.worst_seat_error);
    h.write_u32(qf_rep.worst_seat_sample_index as u32);
    let stitch = check_clip_stitch_continuity(
        &qa_skel,
        &clip_a,
        &clip_b,
        &[0, 1],
        DEFAULT_STITCH_DOT_TOL,
        1e-4,
    )
    .unwrap();
    h.write_u8(u8::from(stitch.passed));
    h.write_f32(stitch.min_observed_abs_dot4);
    h.write_f32(stitch.max_angle_deg);

    h.finish()
}

/// Deterministically hashes M8.3a viscoelastic soft-pad contact mechanics (Hertz effective
/// curvature sweep, exact implicit Hunt–Crossley bisection, dorsal backing, Ciocarlie
/// elliptic limit-surface projection, volume-conserving annular lateral bulge, palmar mask,
/// stateless clip-step `delta_dot`), 1D Hill musculotendon equilibrium across slack/active/
/// concentric/eccentric/steep-pennation regimes, and Layer 4 `ContactShadingChannels`.
fn case_m8_soft_pad_and_hill_mtu_hash() -> u64 {
    use scrim_anim::{
        Bone, HillMusclePathPoint, HillMuscleSpec, ModelPose, PadContactDiagnostic, Skeleton,
        SoftPadEvalInput, SoftPadMaterial, SoftPadMaterialSpec, Trs,
        build_contact_shading_channels, evaluate_hill_muscles, evaluate_soft_pad_clip_step,
        evaluate_soft_pads, pad_annular_bulge_profile, pad_palmar_mask, solve_hill_mtu_equilibrium,
    };

    let mut h = Fnv1a64::new();

    // 1. Material construction & Hunt–Crossley implicit restitution bisection (`ln_f64_pos`).
    let tip = SoftPadMaterial::fingertip_default();
    let palm = SoftPadMaterial::palm_default();
    let damped = SoftPadMaterial::new(SoftPadMaterialSpec {
        restitution: 0.45,
        ref_impact_speed: 0.8,
        ..SoftPadMaterialSpec::default()
    })
    .unwrap();
    let dead = SoftPadMaterial::new(SoftPadMaterialSpec {
        restitution: 0.0,
        ..SoftPadMaterialSpec::default()
    })
    .unwrap();
    for m in [&tip, &palm, &damped, &dead] {
        h.write_f64(m.effective_modulus_pa());
        h.write_f64(m.alpha_hc());
    }

    // 2. 4-pad curvature + Ciocarlie + dorsal-backing + palmar-mask sweep.
    let mk_diag = |pad_idx: u16, pen: f32, r2: f32, ft: Vec3| PadContactDiagnostic {
        pad_idx,
        bone_idx: pad_idx + 1,
        enabled: true,
        signed_distance: -pen,
        gap: 0.0,
        penetration: pen,
        target_error: 0.0,
        normal_alignment_deg: 2.5,
        engagement_alpha: 1.0,
        world_point: Vec3::new(0.01 * f32::from(pad_idx), 0.05, 0.02),
        world_normal: Vec3::NEG_Y,
        sdf_normal: Vec3::Y,
        min_curvature_radius: r2,
        force_world: Vec3::new(ft.x, -2.0, ft.z),
        normal_force: 2.0,
        tangent_force: ft,
    };
    let mats = [tip, tip, damped, palm];
    let inputs = [
        SoftPadEvalInput {
            contact: mk_diag(0, 0.0012, f32::INFINITY, Vec3::new(0.4, 0.0, 0.1)),
            friction_mu: 0.75,
            delta_dot: 0.12,
            spin_torque_nm: 0.004,
            tangent_force_override: None,
            dorsal_normal_world: Some(Vec3::Y),
        },
        SoftPadEvalInput {
            contact: mk_diag(1, 0.0018, 0.012, Vec3::new(3.0, 0.0, 2.0)),
            friction_mu: 0.65,
            delta_dot: 0.0,
            spin_torque_nm: 0.008,
            tangent_force_override: Some(Vec3::new(3.5, 1.5, 2.0)),
            dorsal_normal_world: None,
        },
        SoftPadEvalInput {
            contact: mk_diag(2, 0.0038, 0.0, Vec3::new(0.8, 0.0, -0.3)),
            friction_mu: 0.80,
            delta_dot: 0.35,
            spin_torque_nm: -0.002,
            tangent_force_override: None,
            dorsal_normal_world: Some(Vec3::new(0.95, 0.312_249_9, 0.0)),
        },
        SoftPadEvalInput {
            contact: mk_diag(3, 0.0024, -0.018, Vec3::new(0.2, 0.0, 0.2)),
            friction_mu: 0.70,
            delta_dot: -0.05,
            spin_torque_nm: 0.001,
            tangent_force_override: None,
            dorsal_normal_world: Some(Vec3::NEG_Y),
        },
    ];
    let pad_outs = evaluate_soft_pads(&mats, &inputs).unwrap();
    for out in &pad_outs {
        for v in [
            out.effective_radius,
            out.indentation,
            out.clamped_geom_indentation,
            out.hertz_stiffness,
            out.normal_force,
            out.backing_multiplier,
            out.patch_radius,
            out.geo_chord_radius,
            out.mean_pressure_pa,
            out.peak_pressure_pa,
            out.blanch_intensity,
            out.tangent_force.x,
            out.tangent_force.y,
            out.tangent_force.z,
            out.spin_torque_nm,
            out.max_spin_torque_nm,
            out.limit_surface_ratio,
            out.slip_ratio,
            out.bulge_inner_radius,
            out.bulge_outer_radius,
            out.peak_radial_bulge,
            out.displaced_volume,
            out.bulge_volume,
            out.palmar_mask,
        ] {
            h.write_f32(v);
        }
        h.write_u8(u8::from(out.is_slipping));
    }

    // 3. Stateless clip-step backward difference + bulge & palmar profile samples.
    let step_close = evaluate_soft_pad_clip_step(&tip, &inputs[0], 0.0005, 1.0 / 60.0).unwrap();
    let step_sep = evaluate_soft_pad_clip_step(&tip, &inputs[0], 0.0035, 1.0 / 60.0).unwrap();
    h.write_f32(step_close.normal_force);
    h.write_f32(step_sep.normal_force);
    for k in 0..5u32 {
        let u = (k as f32 + 0.5) / 5.0;
        let r = pad_outs[0].bulge_inner_radius
            + u * (pad_outs[0].bulge_outer_radius - pad_outs[0].bulge_inner_radius);
        h.write_f32(pad_annular_bulge_profile(
            r,
            pad_outs[0].bulge_inner_radius,
            pad_outs[0].bulge_outer_radius,
            pad_outs[0].peak_radial_bulge,
        ));
        h.write_f32(pad_palmar_mask(
            Vec3::new(1.0 - 2.0 * u, 0.25, u - 0.5),
            Vec3::Z,
        ));
    }

    // 4. 3-muscle Hill 1D MTU sweep across an articulated chain + edge regimes.
    let skel = Skeleton::new(
        "m8_hill_arm",
        vec![
            Bone::new("upper", None, Trs::IDENTITY),
            Bone::new("forearm", Some(0), Trs::from_translation(Vec3::ZERO)),
            Bone::new(
                "hand",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, -0.26, 0.0)),
            ),
        ],
    )
    .unwrap();
    let mut lp = skel.bind_local_pose();
    lp.bones[1].rotation = quat_from_rotation_x(-0.85);
    lp.bones[2].rotation = quat_from_rotation_x(-0.35);
    let mut mp = ModelPose::default();
    skel.eval_model_pose(&lp, &mut mp);

    let muscles = [
        HillMuscleSpec {
            muscle_id: 1,
            path: vec![
                HillMusclePathPoint {
                    bone_idx: 0,
                    local_point: Vec3::new(0.0, 0.24, 0.02),
                },
                HillMusclePathPoint {
                    bone_idx: 1,
                    local_point: Vec3::new(0.0, -0.04, 0.03),
                },
            ],
            max_isometric_force: 500.0,
            optimal_fiber_length: 0.12,
            tendon_slack_length: 0.16,
            rest_pennation_rad: 0.20,
            max_shortening_speed: 10.0,
            parallel_damping: 0.1,
            tendon_linear_stiffness: 37.5,
            tendon_toe_strain: 0.02,
            max_iters: 24,
        },
        HillMuscleSpec {
            muscle_id: 2,
            path: vec![
                HillMusclePathPoint {
                    bone_idx: 0,
                    local_point: Vec3::new(0.0, 0.22, -0.025),
                },
                HillMusclePathPoint {
                    bone_idx: 1,
                    local_point: Vec3::new(0.0, 0.02, -0.025),
                },
                HillMusclePathPoint {
                    bone_idx: 1,
                    local_point: Vec3::new(0.0, -0.05, -0.02),
                },
            ],
            max_isometric_force: 650.0,
            optimal_fiber_length: 0.11,
            tendon_slack_length: 0.15,
            rest_pennation_rad: 0.35,
            max_shortening_speed: 10.0,
            parallel_damping: 0.1,
            tendon_linear_stiffness: 37.5,
            tendon_toe_strain: 0.02,
            max_iters: 24,
        },
        HillMuscleSpec {
            muscle_id: 3,
            path: vec![
                HillMusclePathPoint {
                    bone_idx: 1,
                    local_point: Vec3::new(0.0, -0.06, 0.02),
                },
                HillMusclePathPoint {
                    bone_idx: 2,
                    local_point: Vec3::new(0.0, -0.04, 0.015),
                },
            ],
            max_isometric_force: 220.0,
            optimal_fiber_length: 0.07,
            tendon_slack_length: 0.14,
            rest_pennation_rad: 1.15,
            max_shortening_speed: 10.0,
            parallel_damping: 0.1,
            tendon_linear_stiffness: 37.5,
            tendon_toe_strain: 0.02,
            max_iters: 24,
        },
    ];
    let mut m_evals =
        evaluate_hill_muscles(&muscles, &mp, &[0.85, 0.30, 0.95], &[-0.25, 0.40, 0.0]).unwrap();
    // Add passive stretch + extreme stretch probes directly.
    m_evals.push(solve_hill_mtu_equilibrium(&muscles[0], 0.34, 0.0, 0.0).unwrap());
    m_evals.push(solve_hill_mtu_equilibrium(&muscles[0], 0.65, 1.0, 0.3).unwrap());
    for ev in &m_evals {
        for v in [
            ev.mtu_length,
            ev.fiber_length_norm,
            ev.tendon_length_norm,
            ev.pennation_rad,
            ev.active_force_norm,
            ev.passive_force_norm,
            ev.velocity_factor,
            ev.tendon_force_norm,
            ev.tendon_force_n,
            ev.bulge_ratio,
        ] {
            h.write_f32(v);
        }
        h.write_u8(u8::from(ev.is_slack));
        h.write_u8(u8::from(ev.is_clamped_min));
        h.write_f64(ev.residual);
        h.write_u32(ev.iterations);
    }

    // 5. Layer 4 ContactShadingChannels handoff.
    let channels =
        build_contact_shading_channels(&pad_outs, &m_evals, &[0.1, 0.4, 0.85, 0.25], 0.020)
            .unwrap();
    for pc in &channels.pads {
        for v in [
            pc.blanch_intensity,
            pc.shear_norm,
            pc.crease_darkening,
            pc.contact_ao_radius,
            pc.contact_ao_weight,
            pc.motion_fold_slope,
        ] {
            h.write_f32(v);
        }
    }
    for mc in &channels.muscles {
        for v in [mc.tension_norm, mc.bulge_ratio, mc.subcutaneous_contrast] {
            h.write_f32(v);
        }
    }

    h.finish()
}

/// Deterministically hashes M8.3b-A pure-`f64` Dual Quaternion Skinning (150 deg forearm twist),
/// Tier A analytical capsule crease clamping/bulge, soft-pad indentation & lateral annular bulge,
/// Hill muscle-belly radial bulge, tangent-frame FD normal recomputation, and Layer 4
/// `ContactShadingConfig` Render IR serde + `ir_hash()` stability.
fn case_m8_dqs_skinning_and_contact_shading_hash() -> u64 {
    use scrim_core::glam::{Mat4, Quat};
    use scrim_render::{
        CapsuleCreasePair, ContactShadingConfig, Frame, Instance, Material, MuscleBellyDeformSpec,
        Primitive, SkinInfluence, SoftPadDeformSpec, TierADeformParams, Vertex,
        skin_vertices_dqs_into,
    };

    let mut h = Fnv1a64::new();

    // 1. 150 deg forearm twist cylinder skinned via DQS + crease + soft-pad + muscle bulge.
    let rings = 6usize;
    let segs = 12usize;
    let r_cyl = 0.045_f32;
    let height = 0.20_f32;
    let mut verts = Vec::with_capacity((rings + 1) * segs);
    let mut infs = Vec::with_capacity((rings + 1) * segs);
    for r in 0..=rings {
        let vf = (r as f32) / (rings as f32);
        let y = vf * height;
        for s in 0..segs {
            let ang = std::f32::consts::TAU * (s as f32) / (segs as f32);
            let (sn, cs) = dmath::sin_cos(ang);
            verts.push(Vertex::new(
                [r_cyl * cs, y, r_cyl * sn],
                [cs, 0.0, sn],
                [(s as f32) / (segs as f32), vf],
            ));
            infs.push(SkinInfluence::from_two(0, 1.0 - vf, 1, vf).unwrap());
        }
    }
    let palette = [
        Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::IDENTITY, Vec3::ZERO)
            .to_cols_array(),
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.05),
            quat_from_rotation_y(150.0_f32.to_radians()) * quat_from_rotation_x(0.35),
            Vec3::new(0.01, 0.0, 0.02),
        )
        .to_cols_array(),
    ];
    let crease = CapsuleCreasePair {
        bone_a: 0,
        bone_b: 1,
        a_start: Vec3::new(0.0, 0.0, 0.0),
        a_end: Vec3::new(0.0, 0.09, 0.0),
        a_radius: 0.045,
        b_start: Vec3::new(0.0, 0.11, 0.0),
        b_end: Vec3::new(0.0, 0.20, 0.03),
        b_radius: 0.045,
        bend_angle_rad: 1.1,
        bulge_height: 0.004,
        crease_band: 0.25,
        dorsal_dir: Some(Vec3::NEG_Z),
    };
    let pad = SoftPadDeformSpec {
        bone_idx: Some(1),
        contact_center: Vec3::new(0.0, 0.16, 0.055),
        prop_normal: Vec3::NEG_Z,
        palmar_dir: Vec3::Z,
        indentation: 0.0025,
        patch_radius: 0.012,
        bulge_inner_radius: 0.012,
        bulge_outer_radius: 0.026,
        peak_radial_bulge: 0.0018,
        axial_flare: 0.15,
    };
    let muscle = MuscleBellyDeformSpec {
        bone_idx: Some(0),
        origin: Vec3::new(0.0, 0.01, 0.0),
        insertion: Vec3::new(0.0, 0.12, 0.0),
        belly_radius: 0.075,
        bulge_ratio: 0.22,
        tension_norm: 0.80,
        peak_displacement: 0.025,
    };
    let mut out = vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2]); verts.len()];
    skin_vertices_dqs_into(
        &verts,
        &infs,
        &palette,
        &TierADeformParams {
            crease_pairs: &[crease],
            soft_pads: &[pad],
            muscles: &[muscle],
            recompute_normals_fd: true,
        },
        &mut out,
    )
    .unwrap();
    for v in &out {
        for c in v.position.into_iter().chain(v.normal).chain(v.uv) {
            h.write_f32(c);
        }
    }

    // 2. Layer 4 ContactShadingConfig Render IR serde & ir_hash stability.
    let frame = Frame {
        tick: 77,
        elapsed_s: 1.25,
        instances: vec![
            Instance::new(
                1,
                "skin_hand",
                Primitive::sphere(0.25),
                Vec3::new(0.0, 0.5, 0.0),
                Material::matte(0.76, 0.44, 0.36, 0.45)
                    .with_sss(0.85, 0.65)
                    .with_contact_shading(ContactShadingConfig {
                        blanch_intensity: 0.68,
                        shear_norm: 0.42,
                        crease_darkening: 0.55,
                        motion_fold_slope: 0.60,
                        contact_ao_weight: 0.48,
                        tension_norm: 0.75,
                        subcutaneous_contrast: 0.52,
                        fold_frequency: 20.0,
                    }),
            ),
            Instance::new(
                2,
                "prop_cylinder",
                Primitive::cylinder(0.04, 0.12),
                Vec3::new(0.0, 0.5, 0.2),
                Material::metal(0.65, 0.68, 0.72, 0.3),
            ),
        ],
        ..Default::default()
    };
    let ir_hex = frame.ir_hash().unwrap();
    let json_bytes = serde_json::to_vec(&frame).unwrap();
    let round: Frame = serde_json::from_slice(&json_bytes).unwrap();
    assert_eq!(round, frame);
    assert_eq!(round.ir_hash().unwrap(), ir_hex);
    h.write_str(&ir_hex);
    h.write_u64(json_bytes.len() as u64);

    h.finish()
}

fn case_m8_soft_tissue_fem_hash() -> u64 {
    use scrim_math::sdf::{SdfNode, SdfPrimitive};
    use scrim_physics::{
        SoftTissueMaterial, SoftTissueSolveConfig, SoftTissueSolverKind, TetMesh, TetPinConstraint,
        TetPinKind, apply_barycentric_delta, bind_vertices_to_tet_mesh, signed_svd_3x3,
        snh_energy_and_pk1, snh_hessian_eigensystem, solve_soft_tissue_quasistatic,
    };

    let mut h = Fnv1a64::new();

    // 1. Signed SVD + SNH constitutive energy/PK1 + analytic 9x9 eigensystem at inverted J < 0.
    let f_inv = [
        [1.02, 0.18, -0.12],
        [0.07, 0.93, 0.21],
        [-0.06, 0.14, -0.31],
    ];
    let (u, s, v) = signed_svd_3x3(f_inv);
    for m in [u, v] {
        for col in m {
            for val in col {
                h.write_f64(val);
            }
        }
    }
    for val in s {
        h.write_f64(val);
    }

    let mat45 = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: 0.45,
        contact_stiffness: 250_000.0,
        ..Default::default()
    };
    let (mu, lambda, _) = mat45.lame_parameters().unwrap();
    let (psi, pk1, j_det) = snh_energy_and_pk1(f_inv, mu, lambda);
    h.write_f64(psi);
    h.write_f64(j_det);
    for col in pk1 {
        for val in col {
            h.write_f64(val);
        }
    }
    let eig = snh_hessian_eigensystem(f_inv, mu, lambda);
    for ev in eig.eigenvalues {
        h.write_f64(ev);
    }

    // 2. 3x2x3 Kuhn soft-pad cage under spherical SDF indentation (L-BFGS nu=0.45).
    let pad = TetMesh::box_grid(
        Vec3::new(-0.02, 0.0, -0.02),
        Vec3::new(0.02, 0.015, 0.02),
        3,
        2,
        3,
    )
    .unwrap();
    let mut pins = Vec::new();
    for (vi, &p) in pad.rest_positions().iter().enumerate() {
        if p.y >= 0.015 - 1.0e-5 {
            pins.push(TetPinConstraint {
                vertex: vi as u32,
                target: p,
                kind: TetPinKind::Hard,
            });
        }
    }
    let sphere_sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.015 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, -0.011, 0.0],
    };

    let rep_lbfgs = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &pins,
        Some(&sphere_sdf),
        mat45,
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 6,
                max_iters: 40,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .unwrap();
    h.write_u64(rep_lbfgs.iterations as u64);
    h.write_u64(rep_lbfgs.inverted_tets as u64);
    h.write_f64(rep_lbfgs.final_energy);
    h.write_f64(rep_lbfgs.min_det_f);
    h.write_f64(rep_lbfgs.total_deformed_volume);
    for p in &rep_lbfgs.positions {
        h.write_f32(p.x);
        h.write_f32(p.y);
        h.write_f32(p.z);
    }

    // 3. Projected Newton + PCG at near-incompressible nu=0.48 with lagged Coulomb friction + tether + gravity.
    let plane_sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 1.0, 0.0],
        offset: 0.002,
    });
    let sheared_pins: Vec<TetPinConstraint> = pins
        .iter()
        .enumerate()
        .map(|(k, pin)| TetPinConstraint {
            vertex: pin.vertex,
            target: pin.target + Vec3::new(0.0025, 0.0, 0.0),
            kind: if k % 3 == 0 {
                TetPinKind::Tether {
                    stiffness: 25_000.0,
                }
            } else {
                TetPinKind::Hard
            },
        })
        .collect();
    let rep_pn = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &sheared_pins,
        Some(&plane_sdf),
        SoftTissueMaterial {
            poisson_ratio: 0.48,
            contact_friction: 0.6,
            ..mat45
        },
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton: 8,
                pcg_iters: 32,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            ..Default::default()
        },
    )
    .unwrap();
    h.write_u64(rep_pn.iterations as u64);
    h.write_u64(rep_pn.pcg_total_iters as u64);
    h.write_f64(rep_pn.final_energy);
    h.write_f64(rep_pn.total_deformed_volume);
    for p in &rep_pn.positions {
        h.write_f32(p.x);
        h.write_f32(p.y);
        h.write_f32(p.z);
    }

    // 4. Barycentric binding (interior + exterior) and delta transfer.
    let surface_rest = [
        Vec3::new(0.0, 0.001, 0.0),
        Vec3::new(0.0, -0.0008, 0.0),
        Vec3::new(0.018, 0.004, -0.012),
    ];
    let binds = bind_vertices_to_tet_mesh(&pad, &surface_rest).unwrap();
    for b in &binds {
        h.write_u64(b.tet_index as u64);
        for w in b.weights {
            h.write_f32(w);
        }
        h.write_f32(b.exterior_distance);
    }
    let mut out_surface = [Vec3::ZERO; 3];
    apply_barycentric_delta(
        &pad,
        &binds,
        pad.rest_positions(),
        &rep_pn.positions,
        &surface_rest,
        &mut out_surface,
    )
    .unwrap();
    for p in &out_surface {
        h.write_f32(p.x);
        h.write_f32(p.y);
        h.write_f32(p.z);
    }

    h.finish()
}

/// Exercises M8.1 (`scrim-gltf`): GLB 2.0 container parsing (with unknown non-first
/// chunk skipping), interleaved vertex strides, smooth normal generation, PBR + PNG
/// texture decoding (`OPAQUE` alpha-strip vs. `BLEND` preservation & `Linear` maps),
/// non-topological skin DAG + matrix->TRS decomposition + explicit IBMs, 8-influence
/// weight compression (`compress_best_four`), `STEP`/`LINEAR`/`CUBICSPLINE` clips,
/// `data:` base64 URI decoding, and downstream `AnimClip` -> `SkinPalette` -> LBS/DQS
/// + `Frame::ir_hash()` parity.
fn case_m8_gltf_importer_hash() -> u64 {
    use scrim_anim::{LocalPose, ModelPose, SkinPalette};
    use scrim_gltf::{GltfImportConfig, load_glb_bytes, load_gltf_bytes};
    use scrim_render::{
        Frame, Instance, Primitive, SkinPaletteData, TierADeformParams, Vertex,
        skin_vertices_dqs_into, skin_vertices_into,
    };

    fn push_view(bin: &mut Vec<u8>, bytes: &[u8]) -> (usize, usize) {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        (offset, bytes.len())
    }

    fn f32s_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn u16s_le(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_b64(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        let mut i = 0;
        while i < input.len() {
            let b0 = input[i];
            let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
            let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
            let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if i + 1 < input.len() {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if i + 2 < input.len() {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
            i += 3;
        }
        out
    }

    fn pack_glb(json_val: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(json_val).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0x20);
        }
        let mut bin_padded = bin.to_vec();
        while !bin_padded.len().is_multiple_of(4) {
            bin_padded.push(0x00);
        }
        // Append an unknown non-first chunk ("TEST") to verify glTF 2.0 §4.4.2 skipping.
        let extra = [0xdeu8, 0xad, 0xbe, 0xef];
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin_padded.len() + 8 + extra.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        glb.extend_from_slice(&bin_padded);
        glb.extend_from_slice(&(extra.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x5453_4554u32.to_le_bytes()); // "TEST"
        glb.extend_from_slice(&extra);
        glb
    }

    let mut bin = Vec::new();

    // View 0: 2x2 RGBA8 PNG (partial alpha to test OPAQUE strip vs BLEND preserve).
    let png_bytes = scrim_ui::encode_png(
        2,
        2,
        &[
            200, 120, 60, 128, 80, 180, 240, 200, 40, 220, 100, 64, 250, 50, 150, 255,
        ],
    )
    .unwrap();
    let (v0_off, v0_len) = push_view(&mut bin, &png_bytes);

    // View 1: Interleaved static quad (stride 20 = vec3 pos + vec2 uv), missing NORMAL.
    let static_interleaved = f32s_le(&[
        -0.5, 0.0, 0.0, 0.0, 0.0, // v0
        0.5, 0.0, 0.0, 1.0, 0.0, // v1
        0.5, 1.0, 0.2, 1.0, 1.0, // v2
        -0.5, 1.0, -0.1, 0.0, 1.0, // v3
    ]);
    let (v1_off, v1_len) = push_view(&mut bin, &static_interleaved);
    // View 2: Static indices (2 triangles, split across OPAQUE & BLEND primitives).
    let (v2_off, v2_len) = push_view(&mut bin, &u16s_le(&[0, 1, 2, 0, 2, 3]));

    // View 3..8: Skinned triangle with 8 influences (u8+u16 joints, norm-u8+f32 weights).
    let (v3_off, v3_len) = push_view(
        &mut bin,
        &f32s_le(&[-0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.6, 0.0]),
    );
    let (v4_off, v4_len) = push_view(
        &mut bin,
        &f32s_le(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
    );
    let (v5_off, v5_len) = push_view(&mut bin, &u16s_le(&[0, 1, 2]));
    let (v6_off, v6_len) = push_view(&mut bin, &[0u8, 1, 2, 3, 2, 1, 0, 4, 0, 1, 2, 5]);
    let (v7_off, v7_len) = push_view(
        &mut bin,
        &[102u8, 77, 51, 13, 128, 64, 38, 13, 115, 64, 38, 25],
    );
    let (v8_off, v8_len) = push_view(&mut bin, &u16s_le(&[4, 5, 0, 1, 3, 5, 0, 1, 3, 4, 0, 1]));
    let (v9_off, v9_len) = push_view(
        &mut bin,
        &f32s_le(&[
            0.03, 0.02, 0.0, 0.0, // v0 extra
            0.03, 0.02, 0.0, 0.0, // v1 extra
            0.03, 0.02, 0.0, 0.0, // v2 extra
        ]),
    );

    // View 10: Explicit inverseBindMatrices for 6 joints in raw skin.joints order [0..6].
    let mut ibms = Vec::with_capacity(6 * 16);
    for j in 0..6u32 {
        let ty = -0.2 * (j as f32) + 0.05;
        let tx = 0.01 * (j as f32);
        ibms.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0, // c0
            0.0, 1.0, 0.0, 0.0, // c1
            0.0, 0.0, 1.0, 0.0, // c2
            tx, ty, 0.0, 1.0, // c3
        ]);
    }
    let (v10_off, v10_len) = push_view(&mut bin, &f32s_le(&ibms));

    // View 11..14: Animation times & STEP / LINEAR (hemisphere seam) / CUBICSPLINE values.
    let (v11_off, v11_len) = push_view(&mut bin, &f32s_le(&[0.0, 0.5, 1.0]));
    let (v12_off, v12_len) = push_view(
        &mut bin,
        &f32s_le(&[0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.8, 0.0]),
    );
    let q_neg170 = quat_from_rotation_y(-170.0_f32.to_radians());
    let q_pos170 = quat_from_rotation_y(170.0_f32.to_radians());
    let q_end = quat_from_rotation_y(150.0_f32.to_radians());
    let (v13_off, v13_len) = push_view(
        &mut bin,
        &f32s_le(&[
            q_neg170.x, q_neg170.y, q_neg170.z, q_neg170.w, // t=0.0
            q_pos170.x, q_pos170.y, q_pos170.z, q_pos170.w, // t=0.5 (seam!)
            q_end.x, q_end.y, q_end.z, q_end.w, // t=1.0
        ]),
    );
    // CUBICSPLINE triples: (in_tangent, value, out_tangent) * 3 keyframes.
    let (v14_off, v14_len) = push_view(
        &mut bin,
        &f32s_le(&[
            0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.4, 0.0, 0.0, // k0
            0.2, 0.1, 0.0, 0.5, 0.35, 0.1, 0.2, -0.1, 0.0, // k1
            0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, // k2
        ]),
    );

    // Matrix-encoded node 1 ("mid"): 45 deg Y rotation + translation (0, 0.2, 0).
    let (s45, c45) = dmath::sin_cos(45.0_f32.to_radians());
    let mid_mat = [
        c45, 0.0, -s45, 0.0, // c0
        0.0, 1.0, 0.0, 0.0, // c1
        s45, 0.0, c45, 0.0, // c2
        0.0, 0.2, 0.0, 1.0, // c3
    ];

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [2, 6, 7] }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": v0_off, "byteLength": v0_len },
            { "buffer": 0, "byteOffset": v1_off, "byteLength": v1_len, "byteStride": 20 },
            { "buffer": 0, "byteOffset": v2_off, "byteLength": v2_len },
            { "buffer": 0, "byteOffset": v3_off, "byteLength": v3_len },
            { "buffer": 0, "byteOffset": v4_off, "byteLength": v4_len },
            { "buffer": 0, "byteOffset": v5_off, "byteLength": v5_len },
            { "buffer": 0, "byteOffset": v6_off, "byteLength": v6_len },
            { "buffer": 0, "byteOffset": v7_off, "byteLength": v7_len },
            { "buffer": 0, "byteOffset": v8_off, "byteLength": v8_len },
            { "buffer": 0, "byteOffset": v9_off, "byteLength": v9_len },
            { "buffer": 0, "byteOffset": v10_off, "byteLength": v10_len },
            { "buffer": 0, "byteOffset": v11_off, "byteLength": v11_len },
            { "buffer": 0, "byteOffset": v12_off, "byteLength": v12_len },
            { "buffer": 0, "byteOffset": v13_off, "byteLength": v13_len },
            { "buffer": 0, "byteOffset": v14_off, "byteLength": v14_len }
        ],
        "accessors": [
            { "bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 1, "byteOffset": 12, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": 2, "byteOffset": 0, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 2, "byteOffset": 6, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 6, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 7, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC4" },
            { "bufferView": 8, "componentType": 5123, "count": 3, "type": "VEC4" },
            { "bufferView": 9, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 10, "componentType": 5126, "count": 6, "type": "MAT4" },
            { "bufferView": 11, "componentType": 5126, "count": 3, "type": "SCALAR" },
            { "bufferView": 12, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 13, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 14, "componentType": 5126, "count": 9, "type": "VEC3" }
        ],
        "images": [{ "bufferView": 0, "mimeType": "image/png" }],
        "textures": [{ "source": 0 }],
        "materials": [
            {
                "name": "opaque_pbr",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0 },
                    "metallicFactor": 0.35,
                    "roughnessFactor": 0.65,
                    "metallicRoughnessTexture": { "index": 0 }
                },
                "normalTexture": { "index": 0, "scale": 1.25 }
            },
            {
                "name": "blend_pbr",
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.8, 0.7, 0.6],
                    "baseColorTexture": { "index": 0 }
                }
            }
        ],
        "meshes": [
            {
                "name": "static_quad",
                "primitives": [
                    { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "indices": 2, "material": 0 },
                    { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "indices": 3, "material": 1 }
                ]
            },
            {
                "name": "skinned_tri",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 4,
                            "NORMAL": 5,
                            "JOINTS_0": 7,
                            "WEIGHTS_0": 8,
                            "JOINTS_1": 9,
                            "WEIGHTS_1": 10
                        },
                        "indices": 6,
                        "material": 0
                    }
                ]
            }
        ],
        "nodes": [
            { "name": "leaf", "translation": [0.0, 0.2, 0.0] },
            { "name": "mid", "matrix": mid_mat, "children": [0] },
            { "name": "root", "children": [1, 3, 4, 5] },
            { "name": "branch", "translation": [0.15, 0.1, 0.0] },
            { "name": "branch", "translation": [-0.15, 0.1, 0.0] },
            { "name": "", "translation": [0.0, 0.1, 0.15] },
            { "name": "static_holder", "mesh": 0 },
            { "name": "skinned_holder", "mesh": 1, "skin": 0 }
        ],
        "skins": [
            {
                "name": "rig",
                "skeleton": 2,
                "joints": [0, 1, 2, 3, 4, 5],
                "inverseBindMatrices": 11
            }
        ],
        "animations": [
            {
                "name": "demo_clip",
                "samplers": [
                    { "input": 12, "output": 13, "interpolation": "STEP" },
                    { "input": 12, "output": 14, "interpolation": "LINEAR" },
                    { "input": 12, "output": 15, "interpolation": "CUBICSPLINE" }
                ],
                "channels": [
                    { "sampler": 0, "target": { "node": 2, "path": "translation" } },
                    { "sampler": 1, "target": { "node": 1, "path": "rotation" } },
                    { "sampler": 2, "target": { "node": 0, "path": "translation" } }
                ]
            }
        ]
    });

    let glb = pack_glb(&doc, &bin);
    let asset = load_glb_bytes(&glb, &GltfImportConfig::default()).unwrap();

    let mut h = Fnv1a64::new();

    // Hash nodes.
    h.write_u64(asset.nodes.len() as u64);
    for n in &asset.nodes {
        h.write_str(&n.name);
        h.write_u64(n.parent.map_or(u64::MAX, |p| p as u64));
        for v in n.translation {
            h.write_f32(v);
        }
        for v in n.rotation_xyzw {
            h.write_f32(v);
        }
        for v in n.scale {
            h.write_f32(v);
        }
    }

    // Hash skin topology, IBMs, and skeleton bones.
    assert_eq!(asset.skins.len(), 1);
    let skin = &asset.skins[0];
    for &jn in &skin.joint_nodes {
        h.write_u64(jn as u64);
    }
    for &b in &skin.gltf_joint_to_bone {
        h.write_u64(u64::from(b));
    }
    for m in &skin.inverse_bind_mats {
        for &v in m {
            h.write_f32(v);
        }
    }
    for bone in skin.skeleton.bones() {
        h.write_str(&bone.name);
        h.write_u64(bone.parent.map_or(u64::MAX, u64::from));
    }

    // Hash decoded textures (including OPAQUE alpha-strip vs BLEND preservation).
    h.write_u64(asset.textures.len() as u64);
    for (&key, tex) in &asset.textures {
        h.write_u64(key);
        h.write_u32(tex.width());
        h.write_u32(tex.height());
        h.write_bytes(tex.rgba());
    }

    // Hash primitives, skin influences, and Frame::ir_hash() round-trip.
    let mut frame = Frame {
        textures: asset.textures.clone(),
        ..Frame::default()
    };
    for (idx, prim) in asset.primitives.iter().enumerate() {
        h.write_str(&prim.name);
        for v in &prim.mesh.vertices {
            for x in v.position {
                h.write_f32(x);
            }
            for x in v.normal {
                h.write_f32(x);
            }
            for x in v.uv {
                h.write_f32(x);
            }
        }
        for &ix in &prim.mesh.indices {
            h.write_u32(ix);
        }
        if let Some(infs) = &prim.skin_influences {
            for inf in infs.influences() {
                for j in inf.joints {
                    h.write_u64(u64::from(j));
                }
                for w in inf.weights {
                    h.write_f32(w);
                }
            }
            frame
                .skin_influences
                .insert(prim.name.clone(), infs.clone());
        }
        frame
            .custom_meshes
            .insert(prim.name.clone(), prim.mesh.clone());
        let mut inst = Instance::new(
            (idx + 1) as u64,
            prim.name.clone(),
            Primitive::Custom(prim.name.clone()),
            Vec3::new(idx as f32, 0.0, 0.0),
            prim.material,
        );
        if prim.skin_influences.is_some() {
            inst = inst.with_skin_palette(1);
        }
        frame.instances.push(inst);
    }

    // Sample clip across 5 times, run FK -> SkinPalette -> LBS & DQS skinning!
    assert_eq!(asset.clips.len(), 1);
    let clip = &asset.clips[0];
    let skinned_prim = asset
        .primitives
        .iter()
        .find(|p| p.skin_influences.is_some())
        .unwrap();
    let skinned_infs = skinned_prim.skin_influences.as_ref().unwrap().influences();
    let mut local = LocalPose::default();
    let mut model = ModelPose::default();
    let mut palette = SkinPalette::default();
    let mut out_lbs = vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2]); 3];
    let mut out_dqs = out_lbs.clone();
    let mut final_palette_mats = Vec::new();
    for &t in &[0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        clip.sample_into(&skin.skeleton, t, false, &mut local);
        skin.skeleton.eval_model_pose(&local, &mut model);
        skin.skeleton.eval_skin_palette(&model, &mut palette);
        skin_vertices_into(
            &skinned_prim.mesh.vertices,
            skinned_infs,
            &palette.matrices,
            &mut out_lbs,
        )
        .unwrap();
        skin_vertices_dqs_into(
            &skinned_prim.mesh.vertices,
            skinned_infs,
            &palette.matrices,
            &TierADeformParams::default(),
            &mut out_dqs,
        )
        .unwrap();
        for v in out_lbs.iter().chain(out_dqs.iter()) {
            for x in v.position {
                h.write_f32(x);
            }
            for x in v.normal {
                h.write_f32(x);
            }
        }
        final_palette_mats = palette.matrices.clone();
    }
    frame
        .skin_palettes
        .insert(1, SkinPaletteData::new(final_palette_mats).unwrap());
    frame.validate().unwrap();
    h.write_str(&frame.ir_hash().unwrap());

    // Also cover `data:` base64 URI decoding via `load_gltf_bytes`.
    let tri_bin = f32s_le(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let data_uri = format!(
        "data:application/octet-stream;base64,{}",
        encode_b64(&tri_bin)
    );
    let gltf_json = serde_json::to_vec(&json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": data_uri, "byteLength": tri_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": tri_bin.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
    }))
    .unwrap();
    let b64_asset =
        load_gltf_bytes(&gltf_json, &BTreeMap::new(), &GltfImportConfig::default()).unwrap();
    for v in &b64_asset.primitives[0].mesh.vertices {
        for x in v.position {
            h.write_f32(x);
        }
        for x in v.normal {
            h.write_f32(x);
        }
    }

    h.finish()
}

/// Exercises all seven Render IR v2 extension blocks not covered by earlier golden cases
/// (`planar_reflection` + `filter_mips`, `atmosphere` / `local_fog_volumes` / `sun_shafts`,
/// `bloom.spread`, `surface_shaders`, `prepared_meshes`, `lightmap_uvs` / `lightmap_texture`,
/// and `instance.diffuse_irradiance`), verifying `validate()`, JSON round-trip, `ir_hash()`,
/// `to_inspect_json`, `-0.0 == +0.0` canonicalization, per-block sensitivity, and empty-baseline
/// invariance across all CI architectures before `scrim-render-ir` extraction (#179).
fn case_m8_render_ir_v2_extensions_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        BloomConfig, DiffuseIrradianceL1, Frame, Instance, LightmapUvData, LocalFogVolume,
        Material, PlanarReflectionConfig, PostFxConfig, PreparedMesh, Primitive, SunShaftsConfig,
        SurfaceShaderData, TextureData, build_cube,
    };

    let mut h = Fnv1a64::new();

    let mut mesh = build_cube(Vec3::new(1.2, 0.8, 1.0));
    let pm = PreparedMesh::new(mesh.clone()).expect("prepared cube");
    let mut lm_uvs: Vec<[f32; 2]> = mesh
        .vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let t = (i as f32) / (mesh.vertices.len().max(1) as f32);
            [v.uv[0] * 0.5 + 0.125, v.uv[1] * 0.5 + 0.25 * t]
        })
        .collect();
    lm_uvs[0] = [0.0, 0.25];
    let lm_data = LightmapUvData::new(&lm_uvs).expect("valid lightmap uvs");
    let lm_tex = TextureData::from_rgba_linear(
        2,
        2,
        vec![
            180, 140, 100, 255, 160, 130, 110, 255, 150, 125, 115, 255, 190, 150, 120, 255,
        ],
    )
    .expect("valid linear lightmap tex");
    let shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    out.albedo = out.albedo * vec3f(0.95, 0.98, 1.0);\n    return out;\n}",
    )
    .expect("valid surface shader");
    let irr = DiffuseIrradianceL1::new(
        [0.12, -0.04, 0.08, 0.45],
        [0.05, 0.09, -0.02, 0.42],
        [0.0, 0.11, 0.06, 0.50],
    );

    let mut frame = Frame {
        tick: 41,
        elapsed_s: 0.6875,
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            fog_max_distance: Some(32.0),
            sun_shafts: SunShaftsConfig {
                enabled: true,
                intensity: 0.75,
                density: 0.12,
                anisotropy: 0.7,
                max_distance: 28.0,
                steps: 12,
            },
            bloom: BloomConfig {
                enabled: true,
                spread: 1.6,
                ..BloomConfig::default()
            },
            ..PostFxConfig::default()
        },
        planar_reflection: Some(
            PlanarReflectionConfig::new(0.0)
                .with_resolution_scale(0.5)
                .with_clip_bias(0.03)
                .with_distortion_scale(0.05)
                .with_filter_mips(3),
        ),
        local_fog_volumes: vec![LocalFogVolume::new(
            Vec3::new(0.0, 1.2, -1.5),
            Vec3::new(2.0, 1.0, 2.5),
            [0.55, 0.68, 0.82],
            0.35,
        )],
        instances: vec![
            Instance::new(
                1,
                "floor_reflective",
                Primitive::plane(8.0, 8.0),
                Vec3::new(0.0, 0.0, 0.0),
                Material::matte(0.45, 0.48, 0.52, 0.22).with_reflection_strength(0.75),
            ),
            Instance::new(
                2,
                "lit_prop",
                Primitive::Custom("prep_cube".to_string()),
                Vec3::new(0.0, 1.1, -1.2),
                Material::matte(0.72, 0.68, 0.64, 0.4)
                    .with_surface_shader(
                        17,
                        [
                            [0.0, 0.5, 0.25, 1.0],
                            [0.1, 0.2, 0.3, 0.4],
                            [0.0; 4],
                            [1.0, 0.0, 0.0, 0.0],
                        ],
                    )
                    .with_lightmap_texture(42, [0.5, 0.5], [0.25, 0.0])
                    .with_lightmap_intensity(1.25),
            )
            .with_diffuse_irradiance(irr),
        ],
        ..Frame::default()
    };
    frame.textures.insert(42, lm_tex);
    frame.surface_shaders.insert(17, shader);
    frame.prepared_meshes.insert("prep_cube".to_string(), pm);
    frame.lightmap_uvs.insert("prep_cube".to_string(), lm_data);

    frame.validate().expect("valid v2 extensions frame");
    let base_ir = frame.ir_hash().expect("v2 extensions ir_hash");
    let wire = serde_json::to_vec(&frame).expect("v2 extensions serde");
    let rt: Frame = serde_json::from_slice(&wire).expect("v2 extensions round-trip");
    assert_eq!(frame, rt);
    assert_eq!(rt.ir_hash().expect("rt ir_hash"), base_ir);

    let inspect = frame
        .to_inspect_json(160, 90)
        .expect("v2 extensions inspect");
    assert_eq!(inspect["ir_hash"].as_str(), Some(base_ir.as_str()));
    assert_eq!(inspect["custom_mesh_count"], 1);
    assert_eq!(inspect["lightmap_uv_count"], 1);
    assert_eq!(inspect["planar_reflection"]["filter_mips"], 3);
    assert_eq!(
        inspect["local_fog_volumes"].as_array().map(Vec::len),
        Some(1)
    );
    assert_eq!(inspect["post_fx"]["sun_shafts"]["steps"], 12);
    assert!((inspect["post_fx"]["bloom"]["spread"].as_f64().unwrap() - 1.6).abs() < 1e-5);
    assert!(inspect["instances"][1].get("diffuse_irradiance").is_some());

    // `-0.0 == +0.0` canonicalization across all 7 extension blocks (including PreparedMesh
    // position/normal/UV components and LightmapUvData streams).
    let mut neg_mesh = mesh.clone();
    for v in &mut neg_mesh.vertices {
        for c in &mut v.position {
            if *c == 0.0 {
                *c = -0.0;
            }
        }
        for c in &mut v.normal {
            if *c == 0.0 {
                *c = -0.0;
            }
        }
        for c in &mut v.uv {
            if *c == 0.0 {
                *c = -0.0;
            }
        }
    }
    // Verify the fixture actually exercised -0.0 vertex components.
    assert!(neg_mesh.vertices.iter().any(|v| {
        v.normal.iter().any(|c| c.to_bits() == (-0.0_f32).to_bits())
            && v.uv.iter().any(|c| c.to_bits() == (-0.0_f32).to_bits())
    }));
    let mut neg_lm_uvs = lm_uvs.clone();
    neg_lm_uvs[0] = [-0.0, 0.25];

    let mut neg_zero = frame.clone();
    neg_zero.planar_reflection.as_mut().unwrap().plane_y = -0.0;
    neg_zero.local_fog_volumes[0].center.x = -0.0;
    neg_zero.prepared_meshes.insert(
        "prep_cube".to_string(),
        PreparedMesh::new(neg_mesh).unwrap(),
    );
    neg_zero.lightmap_uvs.insert(
        "prep_cube".to_string(),
        LightmapUvData::new(&neg_lm_uvs).unwrap(),
    );
    neg_zero.instances[1].material.surface_params[0][0] = -0.0;
    neg_zero.instances[1].material.lightmap_uv_offset[1] = -0.0;
    neg_zero.instances[1].diffuse_irradiance = Some(DiffuseIrradianceL1::new(
        [0.12, -0.04, 0.08, 0.45],
        [0.05, 0.09, -0.02, 0.42],
        [-0.0, 0.11, 0.06, 0.50],
    ));
    assert_eq!(
        neg_zero.ir_hash().expect("neg_zero ir_hash"),
        base_ir,
        "-0.0 must canonicalize identically across all v2 extension IR blocks"
    );

    // Also verify -0.0 canonicalization for fields that are non-zero in the primary fixture.
    let mut zero_aux_pos = frame.clone();
    zero_aux_pos.planar_reflection.as_mut().unwrap().clip_bias = 0.0;
    zero_aux_pos
        .planar_reflection
        .as_mut()
        .unwrap()
        .distortion_scale = 0.0;
    zero_aux_pos.post_fx.sun_shafts.anisotropy = 0.0;
    let mut zero_aux_neg = zero_aux_pos.clone();
    zero_aux_neg.planar_reflection.as_mut().unwrap().clip_bias = -0.0;
    zero_aux_neg
        .planar_reflection
        .as_mut()
        .unwrap()
        .distortion_scale = -0.0;
    zero_aux_neg.post_fx.sun_shafts.anisotropy = -0.0;
    assert_eq!(
        zero_aux_neg.ir_hash().unwrap(),
        zero_aux_pos.ir_hash().unwrap()
    );

    h.write_str(&base_ir);
    h.write_u64(wire.len() as u64);

    // Per-block sensitivity: mutating every gated block (and registry contents / sub-fields)
    // must change `ir_hash()` and contribute to the cross-arch digest.
    let mut record_variant = |label: &str, mutator: &dyn Fn(&mut Frame)| {
        let mut f = frame.clone();
        mutator(&mut f);
        f.validate().expect(label);
        let digest = f.ir_hash().expect(label);
        assert_ne!(
            digest, base_ir,
            "mutating `{label}` must change Frame::ir_hash()"
        );
        h.write_str(label);
        h.write_str(&digest);
    };
    record_variant("planar_reflection.plane_y", &|f| {
        f.planar_reflection.as_mut().unwrap().plane_y = 0.35;
    });
    record_variant("planar_reflection.reflection_strength", &|f| {
        f.instances[0].material.reflection_strength = 0.5;
    });
    record_variant("planar_reflection.filter_mips", &|f| {
        f.planar_reflection.as_mut().unwrap().filter_mips = 0;
    });
    record_variant("atmosphere.fog_max_distance", &|f| {
        f.post_fx.fog_max_distance = Some(48.0);
    });
    record_variant("atmosphere.sun_shafts_steps", &|f| {
        f.post_fx.sun_shafts.steps = 8;
    });
    record_variant("atmosphere.local_fog_density", &|f| {
        f.local_fog_volumes[0].density = 0.5;
    });
    record_variant("bloom.spread", &|f| {
        f.post_fx.bloom.spread = 1.0;
    });
    record_variant("surface_shader.params", &|f| {
        f.instances[1].material.surface_params[0][1] = 0.75;
    });
    record_variant("surface_shader.source", &|f| {
        f.surface_shaders.insert(
            17,
            SurfaceShaderData::new(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    out.albedo = out.albedo * vec3f(0.85, 0.98, 1.0);\n    return out;\n}",
            )
            .unwrap(),
        );
    });
    mesh.vertices[0].position[1] += 0.05;
    let pm_alt = PreparedMesh::new(mesh).expect("alt prepared cube");
    record_variant("prepared_meshes.vertex", &|f| {
        f.prepared_meshes
            .insert("prep_cube".to_string(), pm_alt.clone());
    });
    record_variant("lightmap.intensity", &|f| {
        f.instances[1].material.lightmap_intensity = 0.8;
    });
    record_variant("lightmap.uvs", &|f| {
        let mut alt_uvs = lm_uvs.clone();
        alt_uvs[0] = [0.25, 0.25];
        f.lightmap_uvs.insert(
            "prep_cube".to_string(),
            LightmapUvData::new(&alt_uvs).unwrap(),
        );
    });
    record_variant("lightmap.texture_pixels", &|f| {
        f.textures.insert(
            42,
            TextureData::from_rgba_linear(
                2,
                2,
                vec![
                    200, 140, 100, 255, 160, 130, 110, 255, 150, 125, 115, 255, 190, 150, 120, 255,
                ],
            )
            .unwrap(),
        );
    });
    record_variant("instance.diffuse_irradiance", &|f| {
        f.instances[1].diffuse_irradiance = Some(DiffuseIrradianceL1::new(
            [0.20, -0.04, 0.08, 0.45],
            [0.05, 0.09, -0.02, 0.42],
            [0.0, 0.11, 0.06, 0.50],
        ));
    });

    // Empty-baseline invariance and isolated gate trigger check.
    let baseline = Frame {
        tick: 41,
        elapsed_s: 0.6875,
        instances: vec![Instance::new(
            1,
            "floor_reflective",
            Primitive::plane(8.0, 8.0),
            Vec3::new(0.0, 0.0, 0.0),
            Material::matte(0.45, 0.48, 0.52, 0.22),
        )],
        ..Frame::default()
    };
    let baseline_ir = baseline.ir_hash().expect("baseline ir_hash");
    let mut stripped = frame.clone();
    stripped.post_fx = PostFxConfig::default();
    stripped.planar_reflection = None;
    stripped.local_fog_volumes.clear();
    stripped.textures.clear();
    stripped.surface_shaders.clear();
    stripped.prepared_meshes.clear();
    stripped.lightmap_uvs.clear();
    stripped.instances.truncate(1);
    stripped.instances[0].material.reflection_strength = 0.0;
    assert_eq!(
        stripped.ir_hash().expect("stripped ir_hash"),
        baseline_ir,
        "unused v2 extension blocks must preserve baseline ir_hash bit-for-bit"
    );
    // Isolated trigger: reflection_strength > 0.0 alone must activate the planar-reflection tag.
    let mut refl_strength_only = baseline.clone();
    refl_strength_only.instances[0].material.reflection_strength = 0.25;
    assert_ne!(refl_strength_only.ir_hash().unwrap(), baseline_ir);
    h.write_str(&baseline_ir);

    h.finish()
}

/// Exercises Issue #135 hash-invisible `World` observers and `scrim-physics`
/// `ContactImpulseTrace` across both `PLUGIN` (`f32`) and `ANGULAR_PLUGIN` (`f64`),
/// verifying `hash(traced) == hash(untraced)`, `snapshot(traced) == snapshot(untraced)`,
/// mirrored ±25 rad/s spin symmetry, body-vs-body `r_a`/`r_b` and canonical `a < b`
/// ordering, sensor and `mu == 0` zero-impulse paths, and mid-run
/// `Sim::snapshot`/`restore` bit-exact trace parity.
fn case_m8_physics_contact_impulse_trace_hash() -> u64 {
    use scrim_physics::{
        ANGULAR_PLUGIN, AngularBody, Collider, PLUGIN, PhysicsConfig, RigidBody,
        attach_contact_impulse_trace, contact_impulse_trace,
    };

    let mut h = Fnv1a64::new();

    for (angular, omega_z, mu) in [
        (false, 25.0_f32, 0.5_f32),
        (true, 25.0_f32, 0.5_f32),
        (true, -25.0_f32, 0.5_f32),
        (true, 25.0_f32, 0.0_f32),
    ] {
        let build = || {
            let mut app = App::new();
            app.tick_hz = 120;
            if angular {
                app.plugin(&ANGULAR_PLUGIN);
            } else {
                app.plugin(&PLUGIN);
            }
            let mut sim = app.build(&Config::default()).expect("build physics sim");
            *sim.world
                .try_resource_mut::<PhysicsConfig>()
                .expect("physics config") = PhysicsConfig {
                gravity: Vec3::new(0.0, -9.81, 0.0),
                floor_y: Some(0.0),
                substeps: 4,
                solver_iterations: 16,
                ..PhysicsConfig::default()
            };
            let body = sim.world.spawn();
            sim.world.insert(
                body,
                Transform::from_translation(Vec3::new(0.0, 0.198, 0.0)),
            );
            let mut rb = RigidBody::dynamic(1.0)
                .with_friction(mu)
                .with_restitution(0.0)
                .with_damping(0.0);
            if !angular {
                rb.velocity = Vec3::new(omega_z * 0.2, 0.0, 0.0);
            }
            sim.world.insert(body, rb);
            if angular {
                let mut ab = AngularBody::solid_sphere(1.0, 0.2).with_angular_damping(0.0);
                ab.angular_velocity = Vec3::new(0.0, 0.0, omega_z);
                sim.world.insert(body, ab);
            }
            sim.world.insert(body, Collider::sphere(0.2));

            // Overlapping sensor at the same location must emit zero impulse samples.
            let sensor = sim.world.spawn();
            sim.world.insert(
                sensor,
                Transform::from_translation(Vec3::new(0.0, 0.2, 0.0)),
            );
            sim.world.insert(sensor, RigidBody::static_body());
            sim.world.insert(sensor, Collider::sphere(0.3).as_sensor());
            (sim, body, sensor)
        };

        let (mut untraced, _, _) = build();
        let (mut traced, body, sensor) = build();
        attach_contact_impulse_trace(&mut traced);

        let mut snap = Vec::new();
        let mut pre_restore_samples = Vec::new();
        for tick in 0..8 {
            if tick == 4 {
                snap = traced.snapshot();
                assert_eq!(snap, untraced.snapshot());
            }
            untraced.step().expect("untraced step");
            traced.step().expect("traced step");
            assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());
            let trace = contact_impulse_trace(&traced).unwrap();
            let tick_samples: Vec<_> = trace.last_tick_samples().copied().collect();
            assert_eq!(tick_samples.len(), 12);
            let mut solid_count = 0usize;
            let mut sensor_count = 0usize;
            for s in &tick_samples {
                if s.sensor {
                    sensor_count += 1;
                    assert_eq!(s.normal_impulse, 0.0);
                    assert_eq!(s.tangent_impulse_a, Vec3::ZERO);
                    assert!(s.impulse_for(sensor).is_some());
                } else {
                    solid_count += 1;
                    assert_eq!(s.a, body);
                    assert_eq!(s.b, None);
                    assert!(s.impulse_for(sensor).is_none());
                    assert!(s.impulse_for(body).is_some());
                }
                s.hash_into(&mut h);
            }
            assert_eq!(solid_count, 4);
            assert_eq!(sensor_count, 8);
            if tick >= 4 {
                pre_restore_samples.extend(tick_samples);
            }
        }

        traced.restore(&snap).expect("restore traced sim");
        assert!(contact_impulse_trace(&traced).unwrap().samples().is_empty());
        let mut post_restore_samples = Vec::new();
        for _ in 4..8 {
            traced.step().expect("post-restore step");
            post_restore_samples.extend(
                contact_impulse_trace(&traced)
                    .unwrap()
                    .last_tick_samples()
                    .copied(),
            );
        }
        assert_eq!(pre_restore_samples, post_restore_samples);
        h.write_str(&traced.hash().unwrap());
    }

    // Body-vs-body pair (`ANGULAR_PLUGIN`) verifying canonical `a < b`, non-zero
    // pre-Baumgarte `r_a` / `r_b`, and equal-and-opposite `impulse_for` / `angular_impulse_for`.
    {
        let mut app = App::new();
        app.tick_hz = 120;
        app.plugin(&ANGULAR_PLUGIN);
        let mut sim = app.build(&Config::default()).expect("build body-pair sim");
        *sim.world
            .try_resource_mut::<PhysicsConfig>()
            .expect("physics config") = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 2,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };
        let pad = sim.world.spawn();
        sim.world
            .insert(pad, Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)));
        let mut pad_rb = RigidBody::kinematic().with_friction(0.7);
        pad_rb.velocity = Vec3::new(0.0, 0.8, 0.0);
        sim.world.insert(pad, pad_rb);
        sim.world.insert(pad, Collider::cuboid(0.1, 0.25, 0.25));

        let prop = sim.world.spawn();
        sim.world.insert(
            prop,
            Transform::from_translation(Vec3::new(0.195, 0.04, 0.0)),
        );
        sim.world.insert(
            prop,
            RigidBody::dynamic(1.5)
                .with_friction(0.7)
                .with_restitution(0.0)
                .with_damping(0.0),
        );
        sim.world.insert(
            prop,
            AngularBody::solid_box(1.5, Vec3::new(0.1, 0.1, 0.1)).with_angular_damping(0.0),
        );
        sim.world.insert(prop, Collider::cuboid(0.1, 0.1, 0.1));

        attach_contact_impulse_trace(&mut sim);
        for _ in 0..4 {
            sim.step().expect("body-pair step");
        }
        let trace = contact_impulse_trace(&sim).unwrap();
        assert!(!trace.samples().is_empty());
        for s in trace.samples() {
            assert_eq!(s.a, pad);
            assert_eq!(s.b, Some(prop));
            let (jn_pad, jt_pad) = s.impulse_for(pad).expect("pad impulse");
            let (jn_prop, jt_prop) = s.impulse_for(prop).expect("prop impulse");
            assert_eq!(jn_pad, -jn_prop);
            assert_eq!(jt_pad, -jt_prop);
            let t_prop = s.angular_impulse_for(prop).expect("prop torque impulse");
            h.write_f32(t_prop.x);
            h.write_f32(t_prop.y);
            h.write_f32(t_prop.z);
            s.hash_into(&mut h);
        }
        h.write_str(&sim.hash().unwrap());
    }

    h.finish()
}

/// Exercises the prevalidated `PreparedMesh` + `SkinInfluenceData` + `SkinPaletteData`
/// skinning fast path and deterministic `PreparedSkinStats` telemetry (#186), verifying
/// bit-exact `Aabb` & `project_instances` parity against raw `custom_meshes` and
/// `skin_vertices_into`, exact shared-key vs distinct-pose counters, extreme-shear cofactor
/// fallback, and fail-loud rejection of short palettes, degenerate blends, collapsed normals,
/// and corrupted unvalidated bind vertices across all CI architectures.
fn case_m8_prepared_skin_validation_hash() -> u64 {
    use scrim_core::glam::{Mat4, Vec3};
    use scrim_render::{
        Frame, Instance, Material, MeshData, PreparedFrame, PreparedMesh, PreparedSkinStats,
        Primitive, SkinInfluence, SkinInfluenceData, SkinPaletteData, Vertex, skin_vertices_into,
    };

    let rot_z_translate = |angle: f32, tx: f32, ty: f32, tz: f32| -> [f32; 16] {
        let s = dmath::sin(angle);
        let c = dmath::cos(angle);
        [
            c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, tz, 1.0,
        ]
    };

    let n = 10u32;
    let mut vertices = Vec::with_capacity((n * n) as usize);
    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    let mut uniform_infs = Vec::with_capacity((n * n) as usize);
    let mut smooth_infs = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        for i in 0..n {
            let u = i as f32 / (n - 1) as f32;
            let v = j as f32 / (n - 1) as f32;
            vertices.push(Vertex::new([u, v, 0.0], [0.0, 0.0, 1.0], [u, v]));
            if i + 1 < n && j + 1 < n {
                let k = j * n + i;
                indices.extend([k, k + 1, k + n, k + n, k + 1, k + n + 1]);
            }
            uniform_infs.push(SkinInfluence::from_two(0, 0.25, 1, 0.75).unwrap());
            smooth_infs.push(
                SkinInfluence::try_normalized(
                    [0, 1, 2, 3],
                    [
                        (1.0 - u) * (1.0 - v) + 0.05,
                        u * (1.0 - v) + 0.05,
                        (1.0 - u) * v + 0.05,
                        u * v + 0.05,
                    ],
                )
                .unwrap(),
            );
        }
    }
    let mesh = MeshData { vertices, indices };
    let vcount = mesh.vertices.len() as u64;
    let pm = PreparedMesh::new(mesh.clone()).expect("prepared mesh");
    let uniform_stream = SkinInfluenceData::new(uniform_infs).expect("uniform stream");
    let smooth_stream = SkinInfluenceData::new(smooth_infs).expect("smooth stream");
    assert_eq!(uniform_stream.max_referenced_joint(), 1);
    assert_eq!(smooth_stream.max_referenced_joint(), 3);

    let make_palette = |p: u64| -> SkinPaletteData {
        let mut mats = Vec::with_capacity(4);
        for b in 0..4usize {
            let angle = 0.07 * p as f32 + 0.03 * b as f32;
            mats.push(rot_z_translate(
                angle,
                0.02 * b as f32,
                0.05 * p as f32,
                0.0,
            ));
        }
        SkinPaletteData::new(mats).expect("valid palette")
    };

    let mut h = Fnv1a64::new();

    // 1) Shared-key control (8 actors, 1 palette).
    let mut f_shared = Frame::default();
    f_shared.prepared_meshes.insert("grid".into(), pm.clone());
    f_shared
        .skin_influences
        .insert("grid".into(), uniform_stream.clone());
    f_shared.skin_palettes.insert(1, make_palette(1));
    for i in 0..8u64 {
        f_shared.instances.push(
            Instance::new(
                1 + i,
                "actor",
                Primitive::Custom("grid".into()),
                Vec3::X * i as f32,
                Material::default(),
            )
            .with_skin_palette(1),
        );
    }
    let p_shared = PreparedFrame::prepare(&f_shared).expect("prepare shared");
    assert_eq!(
        p_shared.skin_stats(),
        PreparedSkinStats {
            distinct_posed_pairs: 1,
            skinned_instances: 8,
            posed_vertices_walked: vcount,
            influence_blends_computed: 1,
            normal_cofactor_fallbacks: 0,
        }
    );
    let shared_aabb = p_shared.scene_aabb().expect("shared aabb");
    h.write_str(&p_shared.ir_hash());
    for c in shared_aabb
        .min
        .to_array()
        .into_iter()
        .chain(shared_aabb.max.to_array())
    {
        h.write_f32(c);
    }

    // 2) Distinct smooth 4-bone poses: exact parity between PreparedMesh, custom_meshes, and skin_vertices_into.
    let mut f_prep = Frame::default();
    f_prep.prepared_meshes.insert("grid".into(), pm.clone());
    f_prep
        .skin_influences
        .insert("grid".into(), smooth_stream.clone());
    let mut f_raw = Frame::default();
    f_raw.custom_meshes.insert("grid".into(), mesh.clone());
    f_raw
        .skin_influences
        .insert("grid".into(), smooth_stream.clone());
    for p in 1..=4u64 {
        let pal = make_palette(p);
        f_prep.skin_palettes.insert(p, pal.clone());
        f_raw.skin_palettes.insert(p, pal);
    }
    for i in 0..8u64 {
        let inst = Instance::new(
            1 + i,
            "actor",
            Primitive::Custom("grid".into()),
            Vec3::X * i as f32,
            Material::default(),
        )
        .with_skin_palette(i % 4 + 1);
        f_prep.instances.push(inst.clone());
        f_raw.instances.push(inst);
    }
    let p_prep = PreparedFrame::prepare(&f_prep).expect("prepare distinct");
    let p_raw = PreparedFrame::prepare(&f_raw).expect("prepare raw");
    let prep_aabb = p_prep.scene_aabb().expect("prep aabb");
    let raw_aabb = p_raw.scene_aabb().expect("raw aabb");
    assert_eq!(prep_aabb, raw_aabb);
    assert_eq!(
        p_prep.project_instances(640, 360).expect("proj prep"),
        p_raw.project_instances(640, 360).expect("proj raw")
    );
    let stats = p_prep.skin_stats();
    assert_eq!(
        stats,
        PreparedSkinStats {
            distinct_posed_pairs: 4,
            skinned_instances: 8,
            posed_vertices_walked: 4 * vcount,
            influence_blends_computed: 4 * vcount,
            normal_cofactor_fallbacks: 0,
        }
    );
    assert_eq!(p_raw.skin_stats(), stats);

    // Match palette 1 local bounds against full CPU `skin_vertices_into`.
    let mut skinned = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [0.0; 2]); mesh.vertices.len()];
    skin_vertices_into(
        &mesh.vertices,
        smooth_stream.influences(),
        f_prep.skin_palettes[&1].matrices(),
        &mut skinned,
    )
    .expect("skin_vertices_into");
    let mut s_min = Vec3::splat(f32::INFINITY);
    let mut s_max = Vec3::splat(f32::NEG_INFINITY);
    for v in &skinned {
        s_min.x = dmath::min(s_min.x, v.position[0]);
        s_min.y = dmath::min(s_min.y, v.position[1]);
        s_min.z = dmath::min(s_min.z, v.position[2]);
        s_max.x = dmath::max(s_max.x, v.position[0]);
        s_max.y = dmath::max(s_max.y, v.position[1]);
        s_max.z = dmath::max(s_max.z, v.position[2]);
    }
    let inst0_aabb = f_prep
        .instance_world_aabb(&f_prep.instances[0])
        .expect("inst0 aabb");
    assert_eq!(
        inst0_aabb.min.to_array().map(f32::to_bits),
        s_min.to_array().map(f32::to_bits)
    );
    assert_eq!(
        inst0_aabb.max.to_array().map(f32::to_bits),
        s_max.to_array().map(f32::to_bits)
    );

    h.write_str(&p_prep.ir_hash());
    h.write_u64(stats.distinct_posed_pairs);
    h.write_u64(stats.skinned_instances);
    h.write_u64(stats.posed_vertices_walked);
    h.write_u64(stats.influence_blends_computed);
    h.write_u64(stats.normal_cofactor_fallbacks);
    for c in prep_aabb
        .min
        .to_array()
        .into_iter()
        .chain(prep_aabb.max.to_array())
    {
        h.write_f32(c);
    }

    // 3) Extreme valid shear triggers deterministic non-zero cofactor fallback count.
    let x_mesh = MeshData {
        vertices: vec![
            Vertex::new([-0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex::new([0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex::new([0.5, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0]),
        ],
        indices: vec![0, 1, 2],
    };
    let mut f_shear = Frame::default();
    f_shear
        .prepared_meshes
        .insert("sx".into(), PreparedMesh::new(x_mesh).expect("shear mesh"));
    f_shear.skin_influences.insert(
        "sx".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 3]).expect("shear inf"),
    );
    f_shear.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_scale(Vec3::new(1e-7, 1e-7, 1e3)).to_cols_array(),
        ])
        .expect("shear pal"),
    );
    f_shear.instances.push(
        Instance::new(
            1,
            "sheared",
            Primitive::Custom("sx".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    let p_shear = PreparedFrame::prepare(&f_shear).expect("prepare valid shear");
    assert_eq!(p_shear.skin_stats().normal_cofactor_fallbacks, 3);
    let mut f_shear_raw = Frame::default();
    f_shear_raw
        .custom_meshes
        .insert("sx".into(), f_shear.prepared_meshes["sx"].mesh().clone());
    f_shear_raw.skin_influences = f_shear.skin_influences.clone();
    f_shear_raw.skin_palettes = f_shear.skin_palettes.clone();
    f_shear_raw.instances = f_shear.instances.clone();
    assert_eq!(
        p_shear.scene_aabb().expect("shear prep aabb"),
        PreparedFrame::prepare(&f_shear_raw)
            .expect("prepare raw shear")
            .scene_aabb()
            .expect("shear raw aabb")
    );
    h.write_u64(p_shear.skin_stats().normal_cofactor_fallbacks);

    // 4) Negative/boundary checks: short palette, degenerate blend, collapsed normal, and raw unvalidated bind vertex.
    let mut f_short = f_shared.clone();
    f_short.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).expect("short pal"),
    );
    let short_err = PreparedFrame::prepare(&f_short).unwrap_err();
    assert_eq!(short_err.code, "E-RENDER");
    assert!(short_err.message.contains("outside palette length 1"));

    let mut f_deg = f_shared.clone();
    f_deg.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::IDENTITY.to_cols_array(),
            rot_z_translate(std::f32::consts::PI, 0.0, 0.0, 0.0),
        ])
        .expect("deg pal"),
    );
    f_deg.skin_influences.insert(
        "grid".into(),
        SkinInfluenceData::new(vec![
            SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap();
            mesh.vertices.len()
        ])
        .expect("half inf"),
    );
    let deg_err = PreparedFrame::prepare(&f_deg).unwrap_err();
    assert_eq!(deg_err.code, "E-RENDER");
    assert!(deg_err.message.contains("positive determinant > 1e-12"));

    let mut f_collapsed = f_shear.clone();
    let z_mesh = MeshData {
        vertices: vec![
            Vertex::new([-0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([0.5, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
        ],
        indices: vec![0, 1, 2],
    };
    f_collapsed
        .prepared_meshes
        .insert("sx".into(), PreparedMesh::new(z_mesh).expect("z mesh"));
    let col_err = PreparedFrame::prepare(&f_collapsed).unwrap_err();
    assert_eq!(col_err.code, "E-RENDER");
    assert!(col_err.message.contains("degenerate transformed normal"));

    let mut bad_raw_mesh = mesh.clone();
    bad_raw_mesh.vertices[0].uv[0] = f32::NAN;
    let mut f_bad_raw = Frame::default();
    f_bad_raw.custom_meshes.insert("bad".into(), bad_raw_mesh);
    f_bad_raw
        .skin_influences
        .insert("bad".into(), uniform_stream);
    f_bad_raw.skin_palettes.insert(1, make_palette(1));
    let bad_inst = Instance::new(
        99,
        "bad",
        Primitive::Custom("bad".into()),
        Vec3::ZERO,
        Material::default(),
    )
    .with_skin_palette(1);
    let bad_raw_err = f_bad_raw.instance_world_aabb(&bad_inst).unwrap_err();
    assert_eq!(bad_raw_err.code, "E-RENDER");
    assert!(bad_raw_err.message.contains("invalid skin bind vertex[0]"));

    h.finish()
}

/// Exercises opt-in `scrim-gltf/jpeg` clean-room pure-scalar integer ITU-T T.81 JPEG decoding
/// across Baseline 4:4:4 RGB, Progressive 4:2:0 odd-dimension (`17x11`) RGB, and Baseline
/// Grayscale fixtures mapped to both `TextureColorSpace::Srgb` (`baseColorTexture`) and
/// `TextureColorSpace::Linear` (`metallicRoughnessTexture` / `normalTexture`), hashing all
/// decoded RGBA8 bytes and `Frame::ir_hash()` to guarantee bit-exact `x86_64 == arm64` parity.
fn case_m8_gltf_jpeg_importer_hash() -> u64 {
    use scrim_gltf::{GltfImportConfig, load_glb_bytes};
    use scrim_render::{Frame, Instance, Primitive, TextureColorSpace};

    const RGB_4X4_HEX: &str = concat!(
        "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504",
        "040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affdb0043010202",
        "02020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a",
        "0a0a0a0a0a0a0a0a0a0a0a0a0a0affc00011080004000403011100021101031101ffc4001f0000010501010101010100",
        "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221",
        "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a",
        "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899",
        "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1",
        "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100",
        "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015",
        "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869",
        "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4",
        "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00f2",
        "7f007ecf9f0c2d7c310430e87851d06e1e83dab9389b8e788f29cde786c355b416cb5ff3feb6564925f13c359ee65532",
        "884a53d4ffd9",
    );
    const PROG_420_17X11_HEX: &str = concat!(
        "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a07",
        "0706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb0043010304",
        "0405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414",
        "1414141414141414141414141414ffc2001108000b001103012200021101031101ffc400160001010100000000000000",
        "000000000000040500ffc400160101010100000000000000000000000000050203ffda000c0301000210031000000154",
        "f989d2ef67e01cffc4001b10000203000300000000000000000000000405000203011415ffda00080101000105020520",
        "a0df525558ff004d6456365cd128d94eae53ffc4001e1100010304030000000000000000000000010304210002119114",
        "3262ffda0008010301013f0170d824ddba2a2971c926303aee26b82d3d6ebfffc4002011000102050500000000000000",
        "00000000010211000312216114153153a2ffda0008010201013f0129d44f2898b343061850a9f0a6196e2e9b46f92fa3",
        "d18fffc400201000020202010501000000000000000000010200031112322333415192d2ffda0008010100063f0255be",
        "eaaa62338b1c2997f5cd96d675d5509db1ebc4ecdff2bfa88fa0d8ce027013ffc4001b10010100030003000000000000",
        "000000000111001041215161ffda0008010100013f21924e241ee2e4f500d13c51cec636374e9c5d0705f09aff00ffda",
        "000c0301000200030000001073dfffc400191101010100030000000000000000000000011131004161ffda0008010301",
        "013f10aaa61d3048895d6983b9e7c7ffc4001a1101010002030000000000000000000000011121610031f0ffda000801",
        "0201013f10ef368219005b1c0d0d42cad4f1ae7fffc4001c100100030002030000000000000000000001112131005110",
        "41f1ffda0008010100013f101dbc2b2680128a24f63d55087bd97a28a20d89257c4066796bd840acce4041e3593cf8dc",
        "ffd9",
    );
    const GRAY_4X4_HEX: &str = concat!(
        "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504",
        "040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affc0000b080004",
        "000401011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b51000020103",
        "03020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f024336272",
        "82090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475",
        "767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9",
        "cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00f23f807fb2bfc18f",
        "f856763ff14d7aff0010f41ed5ffd9",
    );

    fn decode_hex(s: &str) -> Vec<u8> {
        s.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let hi = (pair[0] as char).to_digit(16).unwrap() as u8;
                let lo = (pair[1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    fn pad4(v: &mut Vec<u8>) {
        while !v.len().is_multiple_of(4) {
            v.push(0);
        }
    }

    fn pack_glb(doc: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(doc).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0x20);
        }
        let mut bin_padded = bin.to_vec();
        pad4(&mut bin_padded);
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin_padded);
        out
    }

    let img_rgb = decode_hex(RGB_4X4_HEX);
    let img_prog = decode_hex(PROG_420_17X11_HEX);
    let img_gray = decode_hex(GRAY_4X4_HEX);
    let mut tri_pos = Vec::new();
    for x in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        tri_pos.extend_from_slice(&x.to_le_bytes());
    }
    let mut tri_uv = Vec::new();
    for u in [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0] {
        tri_uv.extend_from_slice(&u.to_le_bytes());
    }

    let mut bin = Vec::new();
    let mut append = |bytes: &[u8]| -> (usize, usize) {
        pad4(&mut bin);
        let off = bin.len();
        bin.extend_from_slice(bytes);
        (off, bytes.len())
    };
    let (i0_off, i0_len) = append(&img_rgb);
    let (i1_off, i1_len) = append(&img_prog);
    let (i2_off, i2_len) = append(&img_gray);
    let (p_off, p_len) = append(&tri_pos);
    let (u_off, u_len) = append(&tri_uv);

    let doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": i0_off, "byteLength": i0_len },
            { "buffer": 0, "byteOffset": i1_off, "byteLength": i1_len },
            { "buffer": 0, "byteOffset": i2_off, "byteLength": i2_len },
            { "buffer": 0, "byteOffset": p_off, "byteLength": p_len },
            { "buffer": 0, "byteOffset": u_off, "byteLength": u_len }
        ],
        "accessors": [
            { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC2" }
        ],
        "images": [
            { "bufferView": 0, "mimeType": "image/jpeg" },
            { "bufferView": 1, "mimeType": "image/jpeg" },
            { "bufferView": 2, "mimeType": "image/jpeg" }
        ],
        "textures": [
            { "source": 0 },
            { "source": 1 },
            { "source": 2 }
        ],
        "materials": [{
            "name": "jpeg_pbr",
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 1 },
                "metallicRoughnessTexture": { "index": 2 }
            },
            "normalTexture": { "index": 0, "scale": 1.0 },
            "emissiveFactor": [0.2, 0.2, 0.2],
            "emissiveTexture": { "index": 0 }
        }],
        "meshes": [{
            "name": "jpeg_tri",
            "primitives": [{
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                "material": 0
            }]
        }]
    });

    let glb = pack_glb(&doc, &bin);
    let asset = load_glb_bytes(&glb, &GltfImportConfig::default()).expect("import JPEG GLB");
    assert_eq!(asset.textures.len(), 4);

    let mat = &asset.materials[0];
    assert_eq!(
        asset.textures[&mat.base_color_texture.unwrap()].color_space(),
        TextureColorSpace::Srgb
    );
    assert_eq!(
        asset.textures[&mat.emissive_texture.unwrap()].color_space(),
        TextureColorSpace::Srgb
    );
    assert_eq!(
        asset.textures[&mat.metallic_roughness_texture.unwrap()].color_space(),
        TextureColorSpace::Linear
    );
    assert_eq!(
        asset.textures[&mat.normal_texture.unwrap()].color_space(),
        TextureColorSpace::Linear
    );

    let mut h = Fnv1a64::new();
    h.write_u64(asset.textures.len() as u64);
    for (&key, tex) in &asset.textures {
        h.write_u64(key);
        h.write_u32(tex.width());
        h.write_u32(tex.height());
        h.write_u8(match tex.color_space() {
            TextureColorSpace::Srgb => 1,
            TextureColorSpace::Linear => 2,
        });
        h.write_bytes(tex.rgba());
    }

    let mut frame = Frame {
        textures: asset.textures.clone(),
        ..Frame::default()
    };
    let prim = &asset.primitives[0];
    frame
        .custom_meshes
        .insert(prim.name.clone(), prim.mesh.clone());
    frame.instances.push(Instance::new(
        1,
        prim.name.clone(),
        Primitive::Custom(prim.name.clone()),
        Vec3::ZERO,
        prim.material,
    ));
    frame.validate().unwrap();
    h.write_str(&frame.ir_hash().unwrap());

    h.finish()
}

fn case_m8_scrim_kit_cross_crate_hash() -> u64 {
    use scrim_anim::{Bone, ModelPose, Skeleton, SkinPalette, Trs};
    use scrim_core::glam::Quat;
    use scrim_kit::handoff::{
        HandoffMode, PropHandoffState, ReleaseConfig, WorldPoseSample, bone_world_pose,
        finite_difference_twist, record_attached_sample, release_attached_body,
        world_point_velocity,
    };
    use scrim_kit::rig::{LandmarkSurfaceSpec, audit_contact_pads_against_landmarks};
    use scrim_kit::sdf_qa::PointSdfClearanceAccumulator;
    use scrim_kit::surface_presets::{
        BrushedMetalParams, ForgeGlowParams, TurbulentWaterParams, WetStoneParams,
        brushed_metal_shader, forge_glow_shader, turbulent_water_shader, wet_stone_shader,
    };
    use scrim_math::sdf::{SdfNode, SdfPrimitive};
    use scrim_physics::{
        ANGULAR_PLUGIN, AngularBody, BodyKind, Collider, PhysicsConfig, RigidBody,
    };
    use scrim_render::{
        BloomConfig, Frame, Instance, Material, PlanarReflectionConfig, PostFxConfig, Primitive,
        SkinInfluence, TierADeformParams, TonemapMode, Vertex, skin_vertices_dqs_into,
    };

    const DT: f64 = 1.0 / 60.0;
    const RELEASE_TICK: u64 = 4;

    fn arm_skel() -> Skeleton {
        Skeleton::new(
            "kit_arm",
            vec![
                Bone::new("shoulder", None, Trs::IDENTITY),
                Bone::new(
                    "wrist",
                    Some(0),
                    Trs::from_translation(Vec3::new(0.35, 0.0, 0.0)),
                ),
            ],
        )
        .expect("arm skeleton")
    }

    fn eval_arm_pose(tick: u64) -> (Vec3, Quat, ModelPose, SkinPalette) {
        let t = (tick as f64) * DT;
        let p_pos = Vec3::new(1.0 + 1.2 * (t as f32), 1.1 + 0.2 * (t as f32), -0.4);
        let p_rot = quat_from_axis_angle(Vec3::Y, (2.0 * t) as f32);
        let skel = arm_skel();
        let mut local = skel.bind_local_pose();
        local.bones[1].rotation = quat_from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let mut model = ModelPose::default();
        let mut palette = SkinPalette::default();
        skel.eval_model_pose(&local, &mut model);
        skel.eval_skin_palette(&model, &mut palette);
        (p_pos, p_rot, model, palette)
    }

    fn kit_handoff_sys(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let tick = ctx.tick();
        let (p_pos, p_rot, model, _) = eval_arm_pose(tick);
        let grip_offset = Vec3::new(0.06, 0.12, -0.04);
        let grip_rot = quat_from_axis_angle(Vec3::Z, 0.3);
        let (w_pos, w_rot) = bone_world_pose(p_pos, p_rot, model.bones[1], grip_offset, grip_rot)?;

        let mut states = ctx.write::<PropHandoffState>()?;
        let mut tfs = ctx.write::<Transform>()?;
        let mut rbs = ctx.write::<RigidBody>()?;
        let mut angs = ctx.write::<AngularBody>()?;

        for (e, mut st) in states.iter_mut() {
            if st.mode == HandoffMode::Attached {
                record_attached_sample(&mut st, tick, w_pos, w_rot)?;
                if let Some(mut tf) = tfs.get_mut(e) {
                    tf.translation = w_pos;
                    tf.rotation = w_rot;
                    tf.scale = Vec3::ONE;
                }
            }
            if tick >= RELEASE_TICK
                && let (Some(mut tf), Some(mut rb), Some(mut ang)) =
                    (tfs.get_mut(e), rbs.get_mut(e), angs.get_mut(e))
            {
                let cfg = ReleaseConfig {
                    mass: 1.2,
                    gravity_scale: 1.0,
                    extra_impulse: Some((
                        Vec3::new(0.0, 0.4, 0.0),
                        w_pos + Vec3::new(0.12, 0.0, 0.0),
                    )),
                };
                let _ = release_attached_body(&mut st, tick, DT, &mut tf, &mut rb, &mut ang, &cfg)?;
            }
        }
        Ok(())
    }

    let mut h = Fnv1a64::new();

    // 1. Cross-crate animation -> physics handoff + snapshot/rollback parity (#124, #181).
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN);
    app.component::<PropHandoffState>();
    app.system("kit::hash_handoff", kit_handoff_sys)
        .writes::<PropHandoffState>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<AngularBody>();
    app.schedule(
        r#"
        [[tick]]
        name = "kit::hash_handoff"
        before = ["physics::step"]
        "#,
    )
    .unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(-5.0);

    let prop = sim.world.spawn();
    sim.world.insert(prop, Transform::default());
    sim.world.insert(prop, RigidBody::kinematic());
    sim.world
        .insert(prop, AngularBody::solid_cylinder_y(1.2, 0.03, 0.35));
    sim.world.insert(prop, Collider::cylinder(0.03, 0.35));
    sim.world.insert(prop, PropHandoffState::default());

    for _ in 0..4 {
        sim.step().unwrap();
    }
    let pre_snap = sim.snapshot();
    for _ in 0..4 {
        sim.step().unwrap();
    }
    let post_hash = sim.hash().unwrap();
    sim.restore(&pre_snap).unwrap();
    for _ in 0..4 {
        sim.step().unwrap();
    }
    assert_eq!(sim.hash().unwrap(), post_hash);
    let released_rb = sim
        .world
        .try_column::<RigidBody>()
        .unwrap()
        .get(prop)
        .unwrap()
        .clone();
    assert_eq!(released_rb.kind, BodyKind::Dynamic);
    h.write_str(&post_hash);

    // Direct finite-difference twist + antipodal parity + off-axis tip velocity.
    let (p3, r3, m3, _) = eval_arm_pose(3);
    let (p4, r4, m4, pal4) = eval_arm_pose(4);
    let grip_offset = Vec3::new(0.06, 0.12, -0.04);
    let grip_rot = quat_from_axis_angle(Vec3::Z, 0.3);
    let (w3, q3) = bone_world_pose(p3, r3, m3.bones[1], grip_offset, grip_rot).unwrap();
    let (w4, q4) = bone_world_pose(p4, r4, m4.bones[1], grip_offset, grip_rot).unwrap();
    let twist = finite_difference_twist(
        &WorldPoseSample {
            tick: 3,
            translation: w3,
            rotation: q3,
        },
        &WorldPoseSample {
            tick: 4,
            translation: w4,
            rotation: q4,
        },
        DT,
    )
    .unwrap();
    let tip_world = w4 + quat_rotate_vec3(q4, Vec3::new(0.0, 0.6, 0.0));
    let tip_vel = world_point_velocity(twist, w4, tip_world);
    for c in [
        twist.linear.x,
        twist.linear.y,
        twist.linear.z,
        twist.angular.x,
        twist.angular.y,
        twist.angular.z,
        tip_vel.x,
        tip_vel.y,
        tip_vel.z,
    ] {
        h.write_f32(c);
    }

    // 2. Deformed DQS vertices + TwoSum large-coord point-SDF QA (#143).
    let bind_verts = vec![
        Vertex::new([0.35, 0.04, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
        Vertex::new([0.35, 0.04, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
    ];
    let infs = vec![
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
        SkinInfluence::rigid(1),
    ];
    let mut deformed = bind_verts.clone();
    skin_vertices_dqs_into(
        &bind_verts,
        &infs,
        &pal4.matrices,
        &TierADeformParams::default(),
        &mut deformed,
    )
    .unwrap();
    let obs_node = SdfNode::Transform {
        translation: [0.34, 0.05, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.045 })),
    };
    let obs_sdf = obs_node.prepare().unwrap();
    let mut qa = PointSdfClearanceAccumulator::new(0.001).unwrap();
    qa.push_deformed_vertices(
        0,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::ONE,
        &deformed,
        &obs_sdf,
    )
    .unwrap();
    let far_node = SdfNode::Transform {
        translation: [10_000.0, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 })),
    };
    let far_sdf = far_node.prepare().unwrap();
    let far_vert = [Vertex::new([0.996, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0])];
    qa.push_deformed_vertices(
        1,
        Vec3::new(10_000.0, 0.0, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
        &far_vert,
        &far_sdf,
    )
    .unwrap();
    let qa_rep = qa.finish();
    assert_eq!(qa_rep.evaluated_samples, 3);
    assert!(qa_rep.violation_count >= 1);
    h.write_u64(qa_rep.evaluated_samples as u64);
    h.write_u64(qa_rep.violation_count as u64);
    let worst = qa_rep.worst.expect("worst sample");
    h.write_u64(worst.frame_index as u64);
    h.write_u32(worst.sample_id);
    h.write_f64(worst.signed_distance_m);
    for c in worst.world_position {
        h.write_f64(c);
    }
    for c in worst.closest_point {
        h.write_f64(c);
    }

    // 3. Rig landmark-to-pad derivation & stale-pad drift audit (#134).
    let lm_a = LandmarkSurfaceSpec {
        bone_idx: 1,
        local_anchor: Vec3::new(0.04, 0.0, 0.0),
        local_outward_normal: Vec3::new(0.0, -1.0, 0.0),
        surface_thickness_m: 0.007,
        target_depth_m: -0.001,
        seat_weight: 10.0,
        pen_weight: 20.0,
        align_weight: 2.0,
        friction_mu: 0.7,
        opposition_strength: 1.0,
        contact_enabled: true,
    };
    let pad_a = lm_a.to_contact_pad().unwrap();
    let lm_b = LandmarkSurfaceSpec {
        surface_thickness_m: 0.012,
        ..lm_a
    };
    let audit = audit_contact_pads_against_landmarks(&[pad_a], &[lm_b], 0.0005, 2.0).unwrap();
    assert_eq!(audit.stale_count, 1);
    h.write_u64(audit.stale_count as u64);
    h.write_f64(audit.max_drift_m);
    h.write_f64(audit.max_normal_drift_deg);
    h.write_f64(audit.diagnostics[0].normal_drift_m);
    h.write_f64(audit.diagnostics[0].tangential_drift_m);

    // 4. All 4 validated surface-shader presets packed into a Frame IR hash (#181).
    let mut frame = Frame {
        elapsed_s: 0.75,
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            bloom: BloomConfig {
                enabled: true,
                threshold: 1.0,
                soft_knee: 0.5,
                intensity: 0.4,
                mip_levels: 4,
                spread: 1.0,
            },
            ..PostFxConfig::default()
        },
        planar_reflection: Some(
            PlanarReflectionConfig::new(0.0)
                .with_resolution_scale(0.5)
                .with_filter_mips(2),
        ),
        ..Frame::default()
    };
    frame.surface_shaders.insert(1, wet_stone_shader());
    frame.surface_shaders.insert(2, turbulent_water_shader());
    frame.surface_shaders.insert(3, brushed_metal_shader());
    frame.surface_shaders.insert(4, forge_glow_shader());

    let mut wet_mat = WetStoneParams::default()
        .apply_to_material(Material::matte(0.5, 0.5, 0.48, 0.8), 1)
        .unwrap();
    wet_mat.reflection_strength = 1.0;
    let mut water_mat = TurbulentWaterParams::default()
        .apply_to_material(Material::matte(0.04, 0.12, 0.18, 0.08), 2)
        .unwrap();
    water_mat.reflection_strength = 1.0;
    let metal_mat = BrushedMetalParams::default()
        .apply_to_material(Material::metal(0.75, 0.77, 0.80, 0.35), 3)
        .unwrap();
    let forge_mat = ForgeGlowParams::default()
        .apply_to_material(Material::matte(0.2, 0.15, 0.13, 0.85), 4)
        .unwrap();

    frame.instances.push(Instance::new(
        1,
        "wet_stone",
        Primitive::cube(1.0, 0.1, 1.0),
        Vec3::new(-1.5, 0.0, 0.0),
        wet_mat,
    ));
    frame.instances.push(Instance::new(
        2,
        "water",
        Primitive::cube(1.0, 0.1, 1.0),
        Vec3::new(0.0, 0.0, 0.0),
        water_mat,
    ));
    frame.instances.push(Instance::new(
        3,
        "metal",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(1.5, 0.5, 0.0),
        metal_mat,
    ));
    frame.instances.push(Instance::new(
        4,
        "forge",
        Primitive::cube(0.6, 0.6, 0.2),
        Vec3::new(0.0, 0.8, -1.2),
        forge_mat,
    ));
    frame.validate().unwrap();
    h.write_str(&frame.ir_hash().unwrap());

    h.finish()
}

/// M8.5: 32-light transient point-light capacity (`MAX_POINT_LIGHTS = 32`,
/// `MAX_SHADOWED_POINT_LIGHTS = 4`) — exercises 9-light impact frame, full
/// 32-light frame with sparse high-index shadowed lights (`0, 11, 23, 31`),
/// JSON serde round-trip, `to_inspect_json`, `-0.0` canonicalization, order
/// sensitivity, and boundary rejections (`33` lights / `5` shadowed lights).
fn case_m8_render_ir_point_lights_32_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{Frame, MAX_POINT_LIGHTS, MAX_SHADOWED_POINT_LIGHTS, PointLight};

    assert_eq!(MAX_POINT_LIGHTS, 32);
    assert_eq!(MAX_SHADOWED_POINT_LIGHTS, 4);

    let mut h = Fnv1a64::new();
    h.write_str("m8-point-lights-32-v1");

    // 1. 9-light frame (8 steady + 1 transient impact flash) validates and hashes cleanly.
    let mut nine = Frame::default();
    for i in 0..9usize {
        nine.point_lights.push(PointLight {
            position: Vec3::new((i as f32) * 0.5, 1.0, if i == 8 { -0.0 } else { 0.25 }),
            color: [0.9, 0.7, 0.4],
            intensity: 1.5,
            range: 2.5,
            casts_shadow: i < 2,
        });
    }
    let h_nine = nine.ir_hash().unwrap();
    h.write_str(&h_nine);

    // -0.0 canonicalization parity on position.
    let mut nine_pos_zero = nine.clone();
    nine_pos_zero.point_lights[8].position.z = 0.0;
    assert_eq!(h_nine, nine_pos_zero.ir_hash().unwrap());

    // 2. Full 32-light frame with 4 sparse shadowed lights spanning high indices.
    let mut full = Frame::default();
    for i in 0..MAX_POINT_LIGHTS {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        full.point_lights.push(PointLight {
            position: Vec3::new(sign * (i as f32) * 0.375, 1.25, (i as f32) * 0.125),
            color: [
                0.25 + ((i % 4) as f32) * 0.2,
                0.30 + (((i / 4) % 4) as f32) * 0.15,
                0.90 - ((i % 3) as f32) * 0.2,
            ],
            intensity: if i == 17 {
                0.0
            } else {
                1.0 + (i as f32) * 0.125
            },
            range: 1.5 + ((i % 5) as f32) * 0.75,
            casts_shadow: matches!(i, 0 | 11 | 23 | 31),
        });
    }
    let h_full = full.ir_hash().unwrap();
    h.write_str(&h_full);

    // JSON round-trip preserves exact ir_hash and inspect count.
    let raw_json = serde_json::to_string(&full).unwrap();
    let rt: Frame = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(rt.ir_hash().unwrap(), h_full);
    let inspect = full.to_inspect_json(640, 360).unwrap();
    assert_eq!(inspect["point_light_count"], 32);
    h.write_str(&serde_json::to_string(&inspect).unwrap());

    // Order sensitivity: swapping two lights changes ir_hash.
    let mut swapped = full.clone();
    swapped.point_lights.swap(7, 31);
    let h_swapped = swapped.ir_hash().unwrap();
    assert_ne!(h_swapped, h_full);
    h.write_str(&h_swapped);

    // Boundary rejections: 33 lights and 5 shadowed lights fail with E-RENDER.
    let mut overflow = full.clone();
    overflow.point_lights.push(PointLight {
        position: Vec3::Y,
        color: [1.0; 3],
        intensity: 1.0,
        range: 2.0,
        casts_shadow: false,
    });
    let err_overflow = overflow.validate().unwrap_err();
    assert_eq!(err_overflow.code, "E-RENDER");
    h.write_str(err_overflow.code);

    let mut too_many_shadowed = full;
    too_many_shadowed.point_lights[16].casts_shadow = true;
    let err_shadowed = too_many_shadowed.validate().unwrap_err();
    assert_eq!(err_shadowed.code, "E-RENDER");
    h.write_str(err_shadowed.code);

    h.finish()
}

/// Deterministic Render IR gate for opt-in 2-split directional CSM (`#161`):
/// default `None` preservation, valid boundary configs, `-0.0` canonicalization,
/// serde round-trip, conditional `to_inspect_json` emission, and `E-RENDER` rejections.
fn case_m8_render_ir_sun_shadow_cascade_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        Aabb, DirectionalShadowBias, DirectionalShadowCascadeConfig, Frame, Instance, Material,
        Primitive,
    };

    let mut h = Fnv1a64::new();
    h.write_str("m8-sun-shadow-cascade-v1");

    let mut base = Frame::default();
    base.sun.shadow_bounds = Some(Aabb {
        min: Vec3::splat(-6.0),
        max: Vec3::splat(6.0),
    });
    base.sun.shadow_bias = Some(DirectionalShadowBias::texel_default());
    base.instances.push(Instance::new(
        1,
        "workbench",
        Primitive::plane(0.4, 0.4),
        Vec3::ZERO,
        Material::matte(0.58, 0.58, 0.58, 0.9),
    ));
    let h_base = base.ir_hash().unwrap();
    let inspect_base = base.to_inspect_json(960, 540).unwrap();
    assert!(inspect_base["sun"].get("shadow_cascade").is_none());
    h.write_str(&h_base);

    // 1. Default blend_fraction (0.15) cascade hashes distinctly from None and round-trips via JSON.
    let mut csm = base.clone();
    csm.sun = csm
        .sun
        .with_shadow_cascade(DirectionalShadowCascadeConfig::new(0.8));
    let h_csm = csm.ir_hash().unwrap();
    assert_ne!(h_csm, h_base);
    h.write_str(&h_csm);

    let rt: Frame = serde_json::from_str(&serde_json::to_string(&csm).unwrap()).unwrap();
    assert_eq!(rt.ir_hash().unwrap(), h_csm);

    let inspect_csm = csm.to_inspect_json(960, 540).unwrap();
    assert!(inspect_csm["sun"].get("shadow_cascade").is_some());
    h.write_str(&serde_json::to_string(&inspect_csm).unwrap());

    // 2. -0.0 blend_fraction canonicalizes to +0.0, while distinct blend_fraction changes ir_hash.
    let mut zero_pos = base.clone();
    zero_pos.sun = zero_pos
        .sun
        .with_shadow_cascade(DirectionalShadowCascadeConfig::new(0.8).with_blend_fraction(0.0));
    let mut zero_neg = base.clone();
    zero_neg.sun = zero_neg
        .sun
        .with_shadow_cascade(DirectionalShadowCascadeConfig::new(0.8).with_blend_fraction(-0.0));
    let h_zero = zero_pos.ir_hash().unwrap();
    assert_eq!(h_zero, zero_neg.ir_hash().unwrap());
    assert_ne!(h_zero, h_csm);
    h.write_str(&h_zero);

    // 3. Inclusive boundary extremes validate cleanly; out-of-range fails with E-RENDER.
    let mut max_cfg = base.clone();
    max_cfg.sun = max_cfg.sun.with_shadow_cascade(
        DirectionalShadowCascadeConfig::new(
            DirectionalShadowCascadeConfig::MAX_NEAR_SPLIT_DISTANCE_M,
        )
        .with_blend_fraction(DirectionalShadowCascadeConfig::MAX_BLEND_FRACTION),
    );
    h.write_str(&max_cfg.ir_hash().unwrap());

    let mut bad = base;
    bad.sun.shadow_cascade = Some(DirectionalShadowCascadeConfig::new(0.04));
    let err_dist = bad.validate().unwrap_err();
    assert_eq!(err_dist.code, "E-RENDER");
    h.write_str(err_dist.code);

    bad.sun.shadow_cascade =
        Some(DirectionalShadowCascadeConfig::new(1.0).with_blend_fraction(0.6));
    let err_blend = bad.validate().unwrap_err();
    assert_eq!(err_blend.code, "E-RENDER");
    h.write_str(err_blend.code);

    h.finish()
}

/// Deterministic Render IR gate for opt-in stateless baked 2D octahedral HDR reflection probes (`#146`):
/// CPU Hammersley GGX prefiltering, 6-face shared basis projection, octahedral border wrapping,
/// `f16` `-0.0` canonicalization, box-projection config, serde round-trip, conditional `to_inspect_json`,
/// and `E-RENDER` rejections.
fn case_m8_render_ir_reflection_probe_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        Aabb, Frame, Instance, Material, Primitive, ReflectionProbeBakeSpec, ReflectionProbeConfig,
        ReflectionProbeData, octahedral_wrap_texel,
    };

    let mut h = Fnv1a64::new();
    h.write_str("m8-reflection-probe-v1");

    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "curved_brass",
        Primitive::Sphere {
            radius: 0.8,
            segments: 24,
            rings: 16,
        },
        Vec3::new(0.0, 0.8, 0.0),
        Material::metal(0.88, 0.88, 0.88, 0.065),
    ));
    let h_base = base.ir_hash().unwrap();
    let inspect_base = base.to_inspect_json(640, 360).unwrap();
    assert!(inspect_base.get("reflection_probe").is_none());
    h.write_str(&h_base);

    // 1. Deterministic CPU GGX prefiltered octahedral HDR probe (32x32, 4 mips).
    let env_probe = ReflectionProbeData::from_linear_env_fn(32, 4, |d| {
        if d.x > 0.88 && d.y.abs() < 0.45 && d.z.abs() < 0.45 {
            [6.0, 0.38, 0.05]
        } else if d.y > 0.0 {
            [0.12, 0.18, 0.32]
        } else {
            [0.05, 0.04, 0.04]
        }
    })
    .unwrap();
    for word in env_probe.content_hash() {
        h.write_u64(word);
    }
    let sharp = env_probe.sample_linear(Vec3::X, 0.04);
    let rough = env_probe.sample_linear(Vec3::X, 0.85);
    assert!(sharp[0] > rough[0] && rough[0] > 0.05);
    for c in sharp.into_iter().chain(rough) {
        h.write_f32(c);
    }

    // 2. Deterministic 6-face projection with shared basis table.
    let face_px = 16usize * 16usize;
    let faces = [
        vec![[4.0_f32, 0.5, 0.1]; face_px],
        vec![[0.1_f32, 0.2, 0.8]; face_px],
        vec![[0.3_f32, 0.4, 0.6]; face_px],
        vec![[0.05_f32, 0.05, 0.05]; face_px],
        vec![[0.2_f32, 0.6, 0.2]; face_px],
        vec![[0.5_f32, 0.2, 0.5]; face_px],
    ];
    let face_refs: [&[[f32; 3]]; 6] = [
        &faces[0], &faces[1], &faces[2], &faces[3], &faces[4], &faces[5],
    ];
    let cube_probe = ReflectionProbeData::from_cube_faces_linear(16, &face_refs, 16, 3).unwrap();
    for word in cube_probe.content_hash() {
        h.write_u64(word);
    }
    let (wx, wy) = octahedral_wrap_texel(-1, -1, 16);
    h.write_u32(wx);
    h.write_u32(wy);

    // 3. Unbounded vs box-projected ReflectionProbeConfig, -0.0 canonicalization, serde, inspect JSON.
    let room = Aabb {
        min: Vec3::new(-7.0, 0.0, -6.0),
        max: Vec3::new(7.0, 4.0, 6.0),
    };
    let mut probed = base.clone();
    probed.reflection_probe = Some(
        ReflectionProbeConfig::new(Vec3::new(0.0, 0.8, 0.0), env_probe.clone())
            .with_box_bounds(room)
            .with_intensity(1.25),
    );
    let h_probed = probed.ir_hash().unwrap();
    assert_ne!(h_probed, h_base);
    h.write_str(&h_probed);

    let rt: Frame = serde_json::from_str(&serde_json::to_string(&probed).unwrap()).unwrap();
    assert_eq!(rt.ir_hash().unwrap(), h_probed);

    let inspect_probed = probed.to_inspect_json(640, 360).unwrap();
    assert_eq!(inspect_probed["reflection_probe"]["base_size"], json!(32));
    h.write_str(&serde_json::to_string(&inspect_probed).unwrap());

    let mut zero_pos = base.clone();
    zero_pos.reflection_probe =
        Some(ReflectionProbeConfig::new(Vec3::ZERO, cube_probe.clone()).with_intensity(0.0));
    let mut zero_neg = base.clone();
    zero_neg.reflection_probe =
        Some(ReflectionProbeConfig::new(Vec3::ZERO, cube_probe).with_intensity(-0.0));
    let h_zero = zero_pos.ir_hash().unwrap();
    assert_eq!(h_zero, zero_neg.ir_hash().unwrap());
    assert_ne!(h_zero, h_base);
    h.write_str(&h_zero);

    // 4. E-RENDER negative boundary checks (NaN f16, position outside box, invalid bake spec).
    let mut nan_bytes = vec![0u8; 16 * 16 * 8];
    nan_bytes[0] = 0x00;
    nan_bytes[1] = 0x7E;
    let err_nan = ReflectionProbeData::from_rgba16f_mips(16, 1, nan_bytes).unwrap_err();
    assert_eq!(err_nan.code, "E-RENDER");
    h.write_str(err_nan.code);

    let err_outside = ReflectionProbeConfig::new(Vec3::new(9.0, 1.0, 0.0), env_probe)
        .with_box_bounds(room)
        .validate()
        .unwrap_err();
    assert_eq!(err_outside.code, "E-RENDER");
    h.write_str(err_outside.code);

    let err_spec = ReflectionProbeBakeSpec::new(Vec3::ZERO)
        .with_face_size(8)
        .validate()
        .unwrap_err();
    assert_eq!(err_spec.code, "E-RENDER");
    h.write_str(err_spec.code);

    h.finish()
}

/// Exercises Issue #208 continuous moving-capsule-vs-sphere TOI queries across
/// fast tunneling passes, offset misses, initial overlaps, zero-length and
/// collapsing segments, tip-only rotating sweeps, exact & rotated tangents,
/// invalid inputs, and 128 seeded 3D twisting sweeps.
fn case_m8_physics_sweep_capsule_sphere_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_math::{rng::Rng, spatial};
    use scrim_physics::geometry::{CapsuleSphereSweepHit, sweep_capsule_sphere};

    let mut h = Fnv1a64::new();
    let write_opt_hit = |h: &mut Fnv1a64, hit: Option<CapsuleSphereSweepHit>| match hit {
        Some(hit) => {
            h.write_u8(1);
            h.write_f32(hit.t);
            h.write_f32(hit.u);
            h.write_vec3(hit.point);
            h.write_vec3(hit.segment_point);
            h.write_vec3(hit.normal);
            h.write_f32(hit.depth);
        }
        None => h.write_u8(0),
    };

    // 1. Issue #208 fast tunneling pass (t=0.42, u=0.5) & 31 mm miss.
    let pass = sweep_capsule_sphere(
        Vec3::new(-0.45, 0.0, -0.5),
        Vec3::new(-0.45, 0.0, 0.5),
        Vec3::new(0.55, 0.0, -0.5),
        Vec3::new(0.55, 0.0, 0.5),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("issue 208 fast pass hit");
    assert!((pass.t - 0.42).abs() < 1e-6 && (pass.u - 0.5).abs() < 1e-6);
    write_opt_hit(&mut h, Some(pass));

    let miss = sweep_capsule_sphere(
        Vec3::new(-0.45, 0.031, -0.5),
        Vec3::new(-0.45, 0.031, 0.5),
        Vec3::new(0.55, 0.031, -0.5),
        Vec3::new(0.55, 0.031, 0.5),
        0.01,
        Vec3::ZERO,
        0.02,
    );
    assert!(miss.is_none());
    write_opt_hit(&mut h, miss);

    // 2. Initial overlap, zero-length tool, mid-sweep collapse, tip-only rotating sweep.
    let overlap = sweep_capsule_sphere(
        Vec3::new(0.01, 0.0, -0.5),
        Vec3::new(0.01, 0.0, 0.5),
        Vec3::new(1.01, 0.0, -0.5),
        Vec3::new(1.01, 0.0, 0.5),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("initial overlap");
    assert_eq!(overlap.t, 0.0);
    assert!(overlap.depth > 0.0);
    write_opt_hit(&mut h, Some(overlap));

    let zero_len = sweep_capsule_sphere(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        0.1,
        Vec3::ZERO,
        0.3,
    )
    .expect("zero-length tool");
    assert_eq!(zero_len.u, 0.0);
    write_opt_hit(&mut h, Some(zero_len));

    let collapse_miss = sweep_capsule_sphere(
        Vec3::new(10.0, -1.0, 0.0),
        Vec3::new(10.0, 1.0, 0.0),
        Vec3::new(10.0, 1.0, 0.0),
        Vec3::new(10.0, -1.0, 0.0),
        0.05,
        Vec3::ZERO,
        0.05,
    );
    assert!(collapse_miss.is_none());
    write_opt_hit(&mut h, collapse_miss);

    let tip_rot = sweep_capsule_sphere(
        Vec3::ZERO,
        Vec3::new(1.0, -1.0, 0.0),
        Vec3::ZERO,
        Vec3::new(1.0, 1.0, 0.0),
        0.02,
        Vec3::new(0.8, 0.0, 0.0),
        0.03,
    )
    .expect("tip-only rotating sweep");
    write_opt_hit(&mut h, Some(tip_rot));

    // 3. Axis-aligned and 45-degree rotated grazing tangents + invalid rejection.
    let q = spatial::quat_from_rotation_z(std::f32::consts::FRAC_PI_4);
    let rot = |v: Vec3| spatial::quat_rotate_vec3(q, v);
    let tan_rot = sweep_capsule_sphere(
        rot(Vec3::new(-0.5, 0.03, -0.5)),
        rot(Vec3::new(-0.5, 0.03, 0.5)),
        rot(Vec3::new(0.5, 0.03, -0.5)),
        rot(Vec3::new(0.5, 0.03, 0.5)),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("rotated tangent");
    assert_eq!(tan_rot.depth, 0.0);
    write_opt_hit(&mut h, Some(tan_rot));

    assert!(
        sweep_capsule_sphere(
            Vec3::ZERO,
            Vec3::X,
            Vec3::ZERO,
            Vec3::X,
            -0.1,
            Vec3::ZERO,
            0.1
        )
        .is_none()
    );

    // 4. 128 seeded 3D twisting sweeps (non-vacuous hit & miss counts).
    let mut rng = Rng::stream(0x5357_4545_5032_3038, "m8-sweep-capsule-sphere");
    let mut hits = 0u32;
    let mut misses = 0u32;
    for _ in 0..128 {
        let rv = |rng: &mut Rng, lo: f32, hi: f32| {
            Vec3::new(rng.range(lo, hi), rng.range(lo, hi), rng.range(lo, hi))
        };
        let a0 = rv(&mut rng, -1.2, 1.2);
        let b0 = rv(&mut rng, -1.2, 1.2);
        let a1 = rv(&mut rng, -1.2, 1.2);
        let b1 = rv(&mut rng, -1.2, 1.2);
        let cap_r = rng.range(0.01, 0.15);
        let center = rv(&mut rng, -0.4, 0.4);
        let sphere_r = rng.range(0.01, 0.15);
        let hit = sweep_capsule_sphere(a0, b0, a1, b1, cap_r, center, sphere_r);
        if hit.is_some() {
            hits += 1;
        } else {
            misses += 1;
        }
        write_opt_hit(&mut h, hit);
    }
    assert!(
        hits >= 15 && misses >= 30,
        "unexpected hit/miss split: {hits}/{misses}"
    );
    h.write_u32(hits);
    h.write_u32(misses);

    h.finish()
}

/// Deterministic Render IR gate for opt-in depth-aware screen-space refraction (`#168`):
/// `TransmissionConfig` bounds, `-0.0` canonicalization, gated `ir_hash` (preserving default
/// frames bit-identical), serde round-trip, conditional `to_inspect_json`, `alpha_cutoff`
/// rejection, and `SurfaceShader` internal symbol reservation.
fn case_m8_render_ir_transmission_refraction_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        Frame, Instance, MAX_TRANSMISSION_IOR, MAX_TRANSMISSION_THICKNESS, Material, PostFxConfig,
        Primitive, SurfaceShaderData, TonemapMode, TransmissionConfig,
    };

    let mut h = Fnv1a64::new();
    h.write_str("m8-transmission-refraction-v1");

    let mut base = Frame {
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    base.instances.push(Instance::new(
        1,
        "bg_card",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.001),
        },
        Vec3::new(0.0, 0.0, 0.0),
        Material::emissive(1.0, 0.0, 0.0, 1.0),
    ));
    let mut sheet = Material::matte(0.0, 0.0, 0.0, 0.1);
    sheet.albedo[3] = 0.34;
    base.instances.push(Instance::new(
        2,
        "water_sheet",
        Primitive::Cube {
            half_extents: Vec3::new(0.175, 0.104, 0.001),
        },
        Vec3::new(0.0, 0.0, 0.176),
        sheet,
    ));

    let h_base = base.ir_hash().unwrap();
    let inspect_base = base.to_inspect_json(640, 360).unwrap();
    assert!(inspect_base.get("transmission_instances").is_none());
    h.write_str(&h_base);

    // Active water transmission + Issue #168 SurfaceShader normal perturbation.
    let mut refr = base.clone();
    refr.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.normal_offset = vec3f(in.params[0].x, 0.0, 0.0); return o; }",
        )
        .unwrap(),
    );
    refr.instances[1].material = refr.instances[1].material.with_transmission(
        TransmissionConfig::new(0.95, 1.333, 0.18).with_attenuation_color([0.75, 0.92, 1.0]),
    );
    refr.instances[1].material.surface_shader = Some(1);
    refr.instances[1].material.surface_params[0][0] = 0.8;

    let h_refr = refr.ir_hash().unwrap();
    assert_ne!(h_refr, h_base);
    h.write_str(&h_refr);

    // Canonical serde JSON round-trip preserves exact IR digest.
    let rt: Frame = serde_json::from_str(&serde_json::to_string(&refr).unwrap()).unwrap();
    assert_eq!(rt.ir_hash().unwrap(), h_refr);

    let inspect_refr = refr.to_inspect_json(640, 360).unwrap();
    assert_eq!(inspect_refr["transmission_instances"].as_u64(), Some(1));
    h.write_u64(inspect_refr["transmission_instances"].as_u64().unwrap());

    // -0.0 canonicalization: thickness = -0.0 must match +0.0 bit-exact.
    let mut f_pos0 = refr.clone();
    f_pos0.instances[1].material.transmission.thickness = 0.0;
    let mut f_neg0 = f_pos0.clone();
    f_neg0.instances[1].material.transmission.thickness = -0.0;
    let h_zero = f_pos0.ir_hash().unwrap();
    assert_eq!(f_neg0.ir_hash().unwrap(), h_zero);
    h.write_str(&h_zero);

    // Clearing transmission and shader restores baseline digest bit-exact.
    let mut cleared = refr.clone();
    cleared.instances[1].material.transmission = TransmissionConfig::DEFAULT;
    cleared.instances[1].material.surface_shader = None;
    cleared.instances[1].material.surface_params[0][0] = 0.0;
    cleared.surface_shaders.clear();
    assert_eq!(cleared.ir_hash().unwrap(), h_base);

    // Deterministic negative validation checks (E-RENDER).
    let mut rejects = 0u32;
    let bad_list = [
        TransmissionConfig::new(-0.01, 1.5, 0.1),
        TransmissionConfig::new(1.01, 1.5, 0.1),
        TransmissionConfig::new(0.5, 0.99, 0.1),
        TransmissionConfig::new(0.5, MAX_TRANSMISSION_IOR + 0.1, 0.1),
        TransmissionConfig::new(0.5, 1.5, -0.01),
        TransmissionConfig::new(0.5, 1.5, MAX_TRANSMISSION_THICKNESS + 0.1),
        TransmissionConfig::new(0.5, 1.5, 0.1).with_attenuation_color([-0.1, 1.0, 1.0]),
        TransmissionConfig::new(0.5, 1.5, 0.1).with_attenuation_color([1.0, 1.1, 1.0]),
    ];
    for bad in bad_list {
        let err = bad.validate("gate").unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        rejects += 1;
    }
    let mut cutout_trans =
        Material::default().with_transmission(TransmissionConfig::new(0.5, 1.5, 0.1));
    cutout_trans.alpha_cutoff = Some(0.5);
    assert_eq!(cutout_trans.validate("gate").unwrap_err().code, "E-RENDER");
    rejects += 1;
    for sym in [
        "opaque_color_tex",
        "opaque_depth_tex",
        "sample_refraction",
        "eval_dielectric_fresnel",
    ] {
        let src = format!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ let x = {sym}; return surface_output_from_input(in); }}"
        );
        assert_eq!(SurfaceShaderData::new(&src).unwrap_err().code, "E-RENDER");
        rejects += 1;
    }
    assert_eq!(rejects, 13);
    h.write_u32(rejects);

    h.finish()
}

fn case_m8_anim_socket_pivot_ik_hash() -> u64 {
    use core::f32::consts::PI;
    use scrim_anim::{
        ModelPose, Skeleton, SocketIkTarget, Trs, WristTwistLimit, solve_two_bone_socket_ik,
        solve_two_bone_socket_pivot_ik,
    };
    use scrim_math::glam::Quat;

    let mut h = Fnv1a64::new();
    let s = Skeleton::humanoid_biped("arm");
    let mut fresh = ModelPose::default();
    s.eval_model_pose(&s.bind_local_pose(), &mut fresh);
    let end = 11usize;
    let shoulder = fresh.bones[9].translation;

    let hash_pose_and_result = |h: &mut Fnv1a64,
                                local: &scrim_anim::LocalPose,
                                model: &ModelPose,
                                r: &scrim_anim::SocketIkResult| {
        for bone in &local.bones {
            for v in bone
                .translation
                .to_array()
                .into_iter()
                .chain(bone.rotation.to_array())
                .chain(bone.scale.to_array())
            {
                h.write_f32(v);
            }
        }
        for v in model.bones[end]
            .translation
            .to_array()
            .into_iter()
            .chain(model.bones[end].rotation.to_array())
            .chain(r.reachable_socket.translation.to_array())
            .chain(r.reachable_socket.rotation.to_array())
        {
            h.write_f32(v);
        }
        h.write_f32(r.position_error);
        h.write_f32(r.angle_error_rad);
        h.write_f32(r.stretch_error);
        h.write_u8(u8::from(r.reach_limited));
        h.write_u8(u8::from(r.twist_limited));
    };

    // 1. Issue #211 angles (0.00, 0.50 feasible -> bit-exact parity; 0.90 -> pivots to <0.1 mm).
    let contact = shoulder + 0.90 * Vec3::Z;
    for angle in [0.0_f32, 0.50, 0.90] {
        let cfg = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
            target_model: Trs::from_tr(contact, quat_from_rotation_y(angle)),
            pole_model: shoulder + Vec3::NEG_Y,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let (mut lp, mut mp) = (s.bind_local_pose(), fresh.clone());
        let rp =
            solve_two_bone_socket_pivot_ik(&s, &mut lp, &mut mp, end, &cfg).expect("pivot solve");
        assert!(!rp.reach_limited && rp.position_error < 1e-4 && rp.stretch_error < 1e-5);
        if angle <= 0.50 {
            let (mut lf, mut mf) = (s.bind_local_pose(), fresh.clone());
            let rf =
                solve_two_bone_socket_ik(&s, &mut lf, &mut mf, end, &cfg).expect("fixed solve");
            assert_eq!(rp, rf);
        } else {
            assert!(rp.angle_error_rad > 0.20);
        }
        hash_pose_and_result(&mut h, &lp, &mp, &rp);
    }

    // 2. Inner dead-zone, collinear antiparallel, unreachable far span, and WristTwistLimit.
    let cases = [
        (
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(shoulder + Vec3::Z * 0.71, Quat::IDENTITY),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: None,
            },
            false,
            false,
        ),
        (
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(contact, quat_from_rotation_y(PI)),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: None,
            },
            false,
            false,
        ),
        (
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(shoulder + Vec3::Z * 1.50, quat_from_rotation_y(1.2)),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: None,
            },
            true,
            false,
        ),
        (
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(contact, quat_from_rotation_y(0.90)),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 0.5,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: None,
            },
            false,
            false,
        ),
        (
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(
                    contact,
                    quat_mul(quat_from_rotation_y(0.95), quat_from_rotation_z(1.4)),
                ),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 0.5,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: Some(WristTwistLimit {
                    axis_local: Vec3::Z,
                    max_angle_rad: 0.25,
                    preferred_angle_rad: 0.0,
                }),
            },
            false,
            true,
        ),
        (
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(
                    contact,
                    quat_mul(quat_from_rotation_y(0.95), quat_from_rotation_z(1.4)),
                ),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: Some(WristTwistLimit {
                    axis_local: Vec3::Z,
                    max_angle_rad: 0.25,
                    preferred_angle_rad: 0.0,
                }),
            },
            false,
            true,
        ),
    ];
    for (cfg, expect_reach_lim, expect_twist_lim) in cases {
        let (mut lp, mut mp) = (s.bind_local_pose(), fresh.clone());
        let rp =
            solve_two_bone_socket_pivot_ik(&s, &mut lp, &mut mp, end, &cfg).expect("pivot case");
        assert_eq!(rp.reach_limited, expect_reach_lim);
        assert_eq!(rp.twist_limited, expect_twist_lim);
        hash_pose_and_result(&mut h, &lp, &mp, &rp);
    }

    h.finish()
}

fn case_m8_render_ir_loft_concave_cap_hash() -> u64 {
    use scrim_render::{
        LoftCapMode, LoftOptions, LoftSection, LoftVMode, build_loft, build_loft_with_provenance,
    };

    let mut h = Fnv1a64::new();
    let hash_mesh = |h: &mut Fnv1a64, mesh: &scrim_render::MeshData| {
        h.write_u64(mesh.vertices.len() as u64);
        for v in &mesh.vertices {
            for x in v.position.into_iter().chain(v.normal).chain(v.uv) {
                h.write_f32(x);
            }
        }
        h.write_u64(mesh.indices.len() as u64);
        for &i in &mesh.indices {
            h.write_u32(i);
        }
    };

    // 1. Issue #153 U-channel (both caps, Uniform & ArcLength, normal & flipped winding, provenance).
    let u_lo = [
        (0., 0.),
        (3., 0.),
        (3., 3.),
        (2., 3.),
        (2., 1.),
        (1., 1.),
        (1., 3.),
        (0., 3.),
    ]
    .map(|(x, z)| Vec3::new(x, 0., -z));
    let u_hi = u_lo.map(|v| v + Vec3::Y);
    let u_sections = [
        LoftSection {
            positions: &u_lo,
            hard_edge: false,
        },
        LoftSection {
            positions: &u_hi,
            hard_edge: false,
        },
    ];
    for (v_mode, flip_winding) in [(LoftVMode::Uniform, false), (LoftVMode::ArcLength, true)] {
        let opts = LoftOptions {
            cap_start: true,
            cap_end: true,
            flip_winding,
            v_mode,
            cap_mode: LoftCapMode::EarClip,
        };
        let (mesh, prov) = build_loft_with_provenance(&u_sections, opts).expect("u-channel loft");
        assert_eq!(mesh.vertices.len(), prov.vertices.len());
        assert_eq!(mesh.indices.len(), 48 + 36);
        hash_mesh(&mut h, &mesh);
        for src in &prov.vertices {
            h.write_u32(src.section);
            h.write_u32(src.spoke.unwrap_or(u32::MAX));
            h.write_u8(u8::from(src.seam_copy));
            h.write_u8(src.role as u8);
        }
    }

    // 2. Concave chevron with vertex 0 at centroid + 12-point star.
    let chev_lo = [(0., 0.), (2., -1.), (0., 2.), (-2., -1.)].map(|(x, z)| Vec3::new(x, 0., -z));
    let chev_hi = chev_lo.map(|v| v + Vec3::Y);
    let chev_mesh = build_loft(
        &[
            LoftSection {
                positions: &chev_lo,
                hard_edge: false,
            },
            LoftSection {
                positions: &chev_hi,
                hard_edge: false,
            },
        ],
        LoftOptions {
            cap_start: true,
            cap_end: true,
            cap_mode: LoftCapMode::EarClip,
            ..Default::default()
        },
    )
    .expect("chevron loft");
    hash_mesh(&mut h, &chev_mesh);

    let star_lo: Vec<Vec3> = (0..12)
        .map(|k| {
            let r = if k % 2 == 0 { 2.0_f32 } else { 0.45_f32 };
            let (s, c) = dmath::sin_cos(k as f32 * std::f32::consts::TAU / 12.0);
            Vec3::new(r * c, 0., -r * s)
        })
        .collect();
    let star_mid: Vec<Vec3> = star_lo.iter().map(|&p| p * 0.8 + Vec3::Y * 0.5).collect();
    let star_hi: Vec<Vec3> = star_lo.iter().map(|&p| p + Vec3::Y).collect();
    let star_mesh = build_loft(
        &[
            LoftSection {
                positions: &star_lo,
                hard_edge: false,
            },
            LoftSection {
                positions: &star_mid,
                hard_edge: true,
            },
            LoftSection {
                positions: &star_hi,
                hard_edge: false,
            },
        ],
        LoftOptions {
            cap_start: true,
            cap_end: true,
            v_mode: LoftVMode::ArcLength,
            cap_mode: LoftCapMode::EarClip,
            ..Default::default()
        },
    )
    .expect("star loft");
    hash_mesh(&mut h, &star_mesh);

    h.finish()
}

/// M8.8 deterministic `scrim-ui` authored `R8` [`scrim_ui::GlyphAtlas`] gate (`#166`):
/// exercises proportional `i`/`W`/`g`/`•`/`É`/fallback metrics at non-integer scale `1.5`,
/// warm `TextWrapCache` invalidation on atlas swap (updating widths, fallback, and focus bounds),
/// clipped bilinear `R8` coverage rasterization, and `SUID` v2 encode/decode + font-hash validation.
fn case_m8_ui_glyph_atlas_hash() -> u64 {
    use scrim_ui::{
        GlyphAtlas, GlyphAtlasDesc, GlyphMetrics, Layout, NodeId, QuadKind, SizeSpec, UiEngine,
        UiNode, UiTheme, WidgetKind, decode_suid_with_font, encode_suid,
    };

    let build_atlas = |rev: u64, base_scale: f32, i_adv: f32, map_bullet: bool| -> GlyphAtlas {
        let aw = 48u32;
        let ah = 24u32;
        let mut bytes = vec![0u8; (aw * ah) as usize];
        let mut fill = |rect: [u32; 4], lo: u8, hi: u8| {
            let [rx, ry, rw, rh] = rect;
            for y in 0..rh {
                for x in 0..rw {
                    let v = if (x + y) % 2 == 0 { hi } else { lo };
                    bytes[((ry + y) * aw + (rx + x)) as usize] = v;
                }
            }
        };
        fill([1, 1, 2, 10], 128, 192);
        fill([5, 1, 11, 10], 160, 255);
        fill([18, 1, 6, 11], 192, 255);
        fill([26, 1, 4, 4], 200, 240);
        fill([32, 1, 6, 10], 180, 255);
        fill([1, 14, 6, 8], 96, 224);

        let glyphs = vec![
            GlyphMetrics::space(1, 4.0),
            GlyphMetrics::from_atlas_rect(10, [1, 1, 2, 10], i_adv, 1.0, 10.0),
            GlyphMetrics::from_atlas_rect(20, [5, 1, 11, 10], 12.0, 0.5, 10.0),
            GlyphMetrics::from_atlas_rect(30, [18, 1, 6, 11], 7.0, 0.5, 7.0),
            GlyphMetrics::from_atlas_rect(40, [26, 1, 4, 4], 6.0, 1.0, 7.0),
            GlyphMetrics::from_atlas_rect(50, [32, 1, 6, 10], 8.0, 1.0, 10.0),
            GlyphMetrics::from_atlas_rect(999, [1, 14, 6, 8], 7.0, 0.5, 9.0),
        ];
        let mut cmap = BTreeMap::new();
        cmap.insert(' ', 1);
        cmap.insert('i', 10);
        cmap.insert('W', 20);
        cmap.insert('g', 30);
        if map_bullet {
            cmap.insert('•', 40);
        }
        cmap.insert('É', 50);

        GlyphAtlas::new(GlyphAtlasDesc {
            width: aw,
            height: ah,
            bytes,
            line_height_px: 14.0,
            baseline_px: 10.0,
            base_scale,
            revision: rev,
            fallback_glyph_id: 999,
            glyphs,
            cmap,
        })
        .expect("golden GlyphAtlas")
    };

    let atlas_a = build_atlas(1, 1.5, 4.0, true);
    let atlas_b = build_atlas(2, 1.25, 10.0, false);

    let mut eng = UiEngine::new(160.0, 110.0, UiTheme::default()).expect("golden ui engine");
    eng.set_glyph_atlas(Some(atlas_a.clone()));

    let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
    root.layout = Layout::Column;
    root.width = SizeSpec::Fixed(160.0);
    root.height = SizeSpec::Fixed(110.0);
    root.padding = [4.0; 4];
    root.gap = 4.0;
    let root_id = eng.add_node(None, root).unwrap();

    let mut lbl = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Label {
            text: "iiii WWWW g•ÉΩ".into(),
            scale: 1,
            wrap: true,
        },
    );
    lbl.width = SizeSpec::Fixed(76.0);
    let lbl_id = eng.add_node(Some(root_id), lbl).unwrap();

    let mut clip_box = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
    clip_box.width = SizeSpec::Fixed(32.0);
    clip_box.height = SizeSpec::Fixed(22.0);
    clip_box.clip_children = true;
    let clip_id = eng.add_node(Some(root_id), clip_box).unwrap();
    let clipped = UiNode::new(
        NodeId(0),
        Some(clip_id),
        WidgetKind::Label {
            text: "WWWW".into(),
            scale: 1,
            wrap: false,
        },
    );
    eng.add_node(Some(clip_id), clipped).unwrap();

    let mut btn = UiNode::new(
        NodeId(0),
        Some(root_id),
        WidgetKind::Button {
            label: "iiii •".into(),
            scale: 1,
        },
    );
    btn.action = "ui.ok".into();
    let btn_id = eng.add_node(Some(root_id), btn).unwrap();
    eng.set_focus(Some(btn_id)).unwrap();
    assert!(eng.update().unwrap());

    let mut rgba_a = vec![0u8; 160 * 110 * 4];
    let stats_a = eng
        .rasterize_rgba8(160, 110, eng.theme.palette.canvas_bg, &mut rgba_a)
        .unwrap();
    let suid_a = encode_suid(&eng).unwrap();
    let rt_a = decode_suid_with_font(&suid_a, Some(&atlas_a)).unwrap();
    assert_eq!(rt_a, eng);

    let mut h = Fnv1a64::new();
    h.write_u64(atlas_a.content_hash());
    h.write_u64(atlas_b.content_hash());
    h.write_u32(stats_a.quads_drawn);
    h.write_u64(stats_a.pixels_shaded);
    h.write_bytes(&rgba_a);
    h.write_bytes(&suid_a);

    // Warm-cache swap to atlas_b: updates label height, fallback glyph, and focused button bounds.
    let btn_w_a = eng.rect_of(btn_id).unwrap().w;
    eng.set_glyph_atlas(Some(atlas_b.clone()));
    assert!(eng.update().unwrap());
    let btn_w_b = eng.rect_of(btn_id).unwrap().w;
    assert!(btn_w_b > btn_w_a);
    let lbl_r_b = eng.rect_of(lbl_id).unwrap();

    let mut rgba_b = vec![0u8; 160 * 110 * 4];
    let stats_b = eng
        .rasterize_rgba8(160, 110, eng.theme.palette.canvas_bg, &mut rgba_b)
        .unwrap();
    let suid_b = encode_suid(&eng).unwrap();
    let rt_b = decode_suid_with_font(&suid_b, Some(&atlas_b)).unwrap();
    assert_eq!(rt_b, eng);

    h.write_f32(lbl_r_b.w);
    h.write_f32(lbl_r_b.h);
    h.write_f32(btn_w_b);
    for q in eng
        .display_list()
        .quads
        .iter()
        .filter(|q| q.kind == QuadKind::Glyph)
    {
        h.write_f32(q.rect.x);
        h.write_f32(q.rect.y);
        h.write_f32(q.rect.w);
        h.write_f32(q.rect.h);
        h.write_f32(q.param0);
        h.write_f32(q.param1);
    }
    h.write_u64(stats_b.pixels_shaded);
    h.write_bytes(&rgba_b);
    h.write_bytes(&suid_b);
    h.finish()
}

fn case_m8_render_ir_sun_light_filter_hash() -> u64 {
    use scrim_render::{DirectionalLightFilter, Frame, Instance, Material, Primitive, TextureData};

    let mut h = Fnv1a64::new();
    h.write_str("m8-sun-light-filter-v1");

    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "floor",
        Primitive::Cube {
            half_extents: Vec3::new(6.0, 0.1, 6.0),
        },
        Vec3::new(0.0, -0.1, -2.0),
        Material::matte(0.9, 0.9, 0.9, 0.85),
    ));
    let h_base = base.ir_hash().unwrap();
    let inspect_base = base.to_inspect_json(640, 360).unwrap();
    assert!(inspect_base["sun"].get("light_filter").is_none());
    h.write_str(&h_base);

    let mut filtered = base.clone();
    filtered.sun.direction = Vec3::new(0.0, -1.0, -1.0);
    filtered.textures.insert(
        42,
        TextureData::from_rgba_srgb(
            2,
            2,
            vec![
                255, 24, 24, 255, 24, 48, 255, 255, 255, 196, 32, 255, 32, 224, 96, 255,
            ],
        )
        .unwrap(),
    );
    let aperture = DirectionalLightFilter::new(
        42,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    );
    filtered.sun = filtered.sun.with_light_filter(aperture);

    let h_one = filtered.ir_hash().unwrap();
    assert_ne!(h_one, h_base);
    h.write_str(&h_one);

    // Canonical serde JSON round-trip & -0.0 invariance.
    let rt: Frame = serde_json::from_str(&serde_json::to_string(&filtered).unwrap()).unwrap();
    assert_eq!(rt.ir_hash().unwrap(), h_one);
    let mut neg_zero = filtered.clone();
    neg_zero.sun.light_filter = Some(DirectionalLightFilter::new(
        42,
        Vec3::new(-0.0, 2.0, -0.0),
        Vec3::new(4.0, -0.0, -0.0),
        Vec3::new(-0.0, 2.0, -0.0),
    ));
    assert_eq!(neg_zero.ir_hash().unwrap(), h_one);

    let inspect_one = filtered.to_inspect_json(640, 360).unwrap();
    assert_eq!(
        inspect_one["sun"]["light_filter"]["texture"].as_u64(),
        Some(42)
    );
    h.write_bool(
        inspect_one["sun"]["light_filter"]["one_sided"]
            .as_bool()
            .unwrap(),
    );

    // Two-sided mode + Linear texture color space hash distinctly.
    let mut two_sided = filtered.clone();
    two_sided.sun.light_filter = Some(aperture.with_one_sided(false));
    let h_two = two_sided.ir_hash().unwrap();
    assert_ne!(h_two, h_one);
    h.write_str(&h_two);

    let mut linear = filtered.clone();
    linear.textures.insert(
        42,
        TextureData::from_rgba_linear(
            2,
            2,
            vec![
                255, 24, 24, 255, 24, 48, 255, 255, 255, 196, 32, 255, 32, 224, 96, 255,
            ],
        )
        .unwrap(),
    );
    let h_lin = linear.ir_hash().unwrap();
    assert_ne!(h_lin, h_one);
    h.write_str(&h_lin);

    // Deterministic f64-derived projection rows & CPU ray-plane queries across upright and sheared apertures.
    let proj = aperture.projection_rows(filtered.sun.direction).unwrap();
    for row in [proj.u_row, proj.v_row, proj.t_row] {
        for v in row {
            h.write_f32(v);
        }
    }
    for p in [
        Vec3::new(-1.0, 0.0, -2.0),
        Vec3::new(1.0, 0.0, -2.0),
        Vec3::new(0.0, 0.0, -3.0),
        Vec3::new(0.0, 4.0, 2.0),
        Vec3::new(3.0, 0.0, -2.0),
    ] {
        let ([u, v], t) = proj.eval_uv_t(p);
        h.write_f32(u);
        h.write_f32(v);
        h.write_f32(t);
        h.write_bool(proj.sample_uv(p).is_some());
    }
    assert!(proj.sample_uv(Vec3::new(0.0, 4.0, 2.0)).is_none());
    assert!(
        aperture
            .with_one_sided(false)
            .projection_rows(filtered.sun.direction)
            .unwrap()
            .sample_uv(Vec3::new(0.0, 4.0, 2.0))
            .is_some()
    );
    assert!(aperture.projection_rows(Vec3::new(1.0, 0.0, 0.0)).is_err());

    let sheared = DirectionalLightFilter::new(
        42,
        Vec3::new(1.25, 2.5, -0.5),
        Vec3::new(2.0, 0.5, 0.25),
        Vec3::new(0.5, 2.0, -0.25),
    );
    let s_proj = sheared
        .projection_rows(Vec3::new(-0.25, -0.75, -0.5))
        .unwrap();
    for row in [s_proj.u_row, s_proj.v_row, s_proj.t_row] {
        for v in row {
            h.write_f32(v);
        }
    }

    h.finish()
}

fn case_m8_render_ir_surface_field_hash() -> u64 {
    use scrim_render::{Frame, Instance, Material, Primitive, SurfaceFieldConfig, TextureData};

    let mut h = Fnv1a64::new();
    h.write_str("m8-surface-field-v1");

    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "stone",
        Primitive::Cube {
            half_extents: Vec3::new(2.0, 0.1, 2.0),
        },
        Vec3::new(0.0, -0.1, 0.0),
        Material::matte(0.85, 0.85, 0.85, 0.75),
    ));
    let h_base = base.ir_hash().unwrap();
    let inspect_base = base.to_inspect_json(640, 360).unwrap();
    assert!(inspect_base.get("surface_field").is_none());
    h.write_str(&h_base);

    let mut framed = base.clone();
    // Linear RGBA8 field with A = 0 (pure simulation channel, must remain valid & opaque).
    framed.textures.insert(
        17,
        TextureData::from_rgba_linear(
            2,
            2,
            vec![
                255, 128, 32, 0, // (0,0)
                192, 96, 64, 0, // (1,0)
                64, 192, 128, 240, // (0,1)
                32, 240, 255, 255, // (1,1)
            ],
        )
        .unwrap(),
    );
    let field = SurfaceFieldConfig::world_xz(17, [-4.0, -2.0], [4.0, 6.0]);
    framed.surface_field = Some(field);

    let h_field = framed.ir_hash().unwrap();
    assert_ne!(h_field, h_base);
    h.write_str(&h_field);

    // Canonical serde JSON round-trip and -0.0 invariance.
    let rt: Frame = serde_json::from_str(&serde_json::to_string(&framed).unwrap()).unwrap();
    assert_eq!(rt.ir_hash().unwrap(), h_field);
    let mut neg_zero = framed.clone();
    neg_zero.surface_field = Some(SurfaceFieldConfig::new(
        17,
        Vec3::new(-4.0, -0.0, -2.0),
        Vec3::new(8.0, -0.0, -0.0),
        Vec3::new(-0.0, -0.0, 8.0),
    ));
    assert_eq!(neg_zero.ir_hash().unwrap(), h_field);

    let inspect = framed.to_inspect_json(640, 360).unwrap();
    assert_eq!(inspect["surface_field"]["texture"].as_u64(), Some(17));
    h.write_u64(inspect["surface_field"]["texture"].as_u64().unwrap());

    // Shifted and reversed-Z bounds produce distinct hashes.
    let mut shifted = framed.clone();
    shifted.surface_field = Some(SurfaceFieldConfig::world_xz(17, [-2.0, -2.0], [6.0, 6.0]));
    let h_shifted = shifted.ir_hash().unwrap();
    assert_ne!(h_shifted, h_field);
    h.write_str(&h_shifted);

    let mut flip_z = framed.clone();
    flip_z.surface_field = Some(SurfaceFieldConfig::world_xz(17, [-4.0, 6.0], [4.0, -2.0]));
    let h_flip_z = flip_z.ir_hash().unwrap();
    assert_ne!(h_flip_z, h_field);
    h.write_str(&h_flip_z);

    // Srgb texture is rejected cleanly in validation.
    let mut bad_srgb = framed.clone();
    bad_srgb.textures.insert(
        17,
        TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap(),
    );
    assert!(bad_srgb.validate().is_err());

    // Deterministic f64-derived projection rows and CPU queries across world_xz and tilted 3D domains.
    let proj = field.projection_rows().unwrap();
    for row in [proj.u_row, proj.v_row] {
        for v in row {
            h.write_f32(v);
        }
    }
    for p in [
        Vec3::new(-4.0, 0.0, -2.0),
        Vec3::new(0.0, 5.25, 2.0),
        Vec3::new(4.0, -3.5, 6.0),
        Vec3::new(-10.0, 0.0, 12.0),
        Vec3::new(12.0, 0.0, -10.0),
    ] {
        let [u, v] = proj.eval_uv(p);
        h.write_f32(u);
        h.write_f32(v);
        let clamped = proj.sample_uv_clamped(p).unwrap();
        h.write_f32(clamped[0]);
        h.write_f32(clamped[1]);
    }

    let tilted = SurfaceFieldConfig::new(
        17,
        Vec3::new(1.5, -0.5, 2.0),
        Vec3::new(3.0, 0.8, 0.5),
        Vec3::new(0.9, -0.4, 2.5),
    );
    let t_proj = tilted.projection_rows().unwrap();
    for row in [t_proj.u_row, t_proj.v_row] {
        for v in row {
            h.write_f32(v);
        }
    }
    let [tu, tv] = t_proj.eval_uv(Vec3::new(2.75, 0.1, 3.8));
    h.write_f32(tu);
    h.write_f32(tv);

    h.finish()
}

/// Issue #228 golden determinism gate: exercises two-tier registered vs. referenced
/// `SurfaceShader` budgets (`MAX_SURFACE_SHADERS = 64`, `MAX_REGISTERED_SURFACE_SHADER_BYTES = 512 KiB`,
/// `MAX_FRAME_SURFACE_SHADERS = 16`), read-only `Frame::surface_shader_budget()`, conditional
/// `to_inspect_json()` surface-shader metadata, explicit opt-in `Frame::retain_referenced_surface_shaders()`,
/// bounded serde rejections, and zero-hot-path-cost diagnostic errors.
fn case_m8_render_ir_surface_shader_budget_hash() -> u64 {
    use scrim_math::glam::Vec3;
    use scrim_render::{
        Frame, Instance, MAX_FRAME_SURFACE_SHADERS, MAX_REGISTERED_SURFACE_SHADER_BYTES,
        MAX_SURFACE_SHADER_BYTES, MAX_SURFACE_SHADERS, Material, Primitive, SurfaceShaderData,
    };

    assert_eq!(MAX_SURFACE_SHADERS, 64);
    assert_eq!(MAX_REGISTERED_SURFACE_SHADER_BYTES, 512 * 1024);
    assert_eq!(MAX_FRAME_SURFACE_SHADERS, 16);

    let mut h = Fnv1a64::new();
    h.write_str("m8::render_ir_surface_shader_budget_hash");
    h.write_u64(MAX_SURFACE_SHADERS as u64);
    h.write_u64(MAX_REGISTERED_SURFACE_SHADER_BYTES as u64);
    h.write_u64(MAX_FRAME_SURFACE_SHADERS as u64);

    let make_shader = |id: u64| {
        SurfaceShaderData::new(format!(
            "fn eval_surface(i:SurfaceInput)->SurfaceOutput{{var o=surface_output_from_input(i);o.roughness={id}./32.;return o;}}"
        ))
        .expect("valid surface shader")
    };

    // Baseline frame omits conditional surface-shader inspect keys.
    let baseline = Frame::default();
    let base_inspect = baseline.to_inspect_json(64, 64).expect("baseline inspect");
    assert!(base_inspect.get("surface_shaders").is_none());
    assert!(base_inspect.get("surface_shader_count").is_none());

    // Issue #228 repro: 17 registered (0..=16), 16 referenced (1..=16), key 0 unused.
    let mut repro = Frame::default();
    for id in 0..=16u64 {
        repro.surface_shaders.insert(id, make_shader(id));
        if id > 0 {
            repro.instances.push(Instance::new(
                id,
                "mat",
                Primitive::cube(1.0, 0.1, 1.0),
                Vec3::X * id as f32,
                Material::matte_srgb(1.0, 1.0, 1.0, 0.5).with_surface_shader(id, [[0.0; 4]; 4]),
            ));
        }
    }
    repro
        .validate()
        .expect("17 registered / 16 referenced validates");
    let untrimmed_ir = repro.ir_hash().expect("untrimmed ir_hash");
    h.write_str(&untrimmed_ir);

    let budget = repro.surface_shader_budget();
    assert_eq!(budget.registered, 17);
    assert_eq!(budget.referenced, 16);
    assert_eq!(budget.unreferenced_keys, vec![0]);
    assert!(budget.missing_keys.is_empty());
    assert!(budget.is_within_limits());
    h.write_u64(budget.registered as u64);
    h.write_u64(budget.registered_bytes as u64);
    h.write_u64(budget.referenced as u64);
    for &k in &budget.unreferenced_keys {
        h.write_u64(k);
    }

    let inspect = repro.to_inspect_json(64, 64).expect("repro inspect");
    assert_eq!(inspect["surface_shader_count"], 17);
    assert_eq!(inspect["referenced_surface_shader_count"], 16);
    assert_eq!(inspect["max_surface_shaders"], MAX_SURFACE_SHADERS);
    assert_eq!(
        inspect["max_frame_surface_shaders"],
        MAX_FRAME_SURFACE_SHADERS
    );
    assert_eq!(inspect["surface_shaders"][0]["referenced"], false);
    assert_eq!(inspect["surface_shaders"][1]["referenced"], true);
    assert_eq!(inspect["instances"][0]["surface_shader"], 1);

    let removed = repro.retain_referenced_surface_shaders();
    assert_eq!(removed, 1);
    let trimmed_ir = repro.ir_hash().expect("trimmed ir_hash");
    assert_eq!(trimmed_ir, "550dbc51180f08ab");
    assert_ne!(trimmed_ir, untrimmed_ir);
    assert_eq!(repro.retain_referenced_surface_shaders(), 0);
    h.write_str(&trimmed_ir);

    // Full 64-entry persistent catalog with 16 distinct referenced keys (32 instances) + serde parity.
    let mut full = Frame::default();
    for id in 0..(MAX_SURFACE_SHADERS as u64) {
        full.surface_shaders.insert(id, make_shader(id));
    }
    for idx in 0..32u64 {
        let key = (idx % 16) + 1;
        full.instances.push(Instance::new(
            idx + 1,
            format!("m_{idx}"),
            Primitive::cube(0.2, 0.2, 0.2),
            Vec3::X * idx as f32,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(key, [[0.0; 4]; 4]),
        ));
    }
    let full_ir = full.ir_hash().expect("full catalog ir_hash");
    let rt: Frame = serde_json::from_slice(&serde_json::to_vec(&full).expect("serde encode"))
        .expect("serde decode");
    assert_eq!(rt.ir_hash().expect("rt ir_hash"), full_ir);
    h.write_str(&full_ir);

    // Negative boundaries: > MAX_SURFACE_SHADERS, > MAX_FRAME_SURFACE_SHADERS, > MAX_REGISTERED_SURFACE_SHADER_BYTES.
    let mut over_reg = full.clone();
    over_reg.surface_shaders.insert(999, make_shader(999));
    let reg_err = over_reg.validate().unwrap_err();
    assert!(reg_err.message.contains("unreferenced 49"), "{reg_err}");
    assert!(
        reg_err
            .message
            .contains("retain_referenced_surface_shaders()"),
        "{reg_err}"
    );
    assert!(
        serde_json::from_str::<Frame>(&serde_json::to_string(&over_reg).unwrap())
            .unwrap_err()
            .to_string()
            .contains("MAX_SURFACE_SHADERS")
    );

    let mut over_ref = Frame::default();
    for id in 1..=17u64 {
        over_ref.surface_shaders.insert(id, make_shader(id));
        over_ref.instances.push(Instance::new(
            id,
            format!("r_{id}"),
            Primitive::cube(0.2, 0.2, 0.2),
            Vec3::X * id as f32,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(id, [[0.0; 4]; 4]),
        ));
    }
    let ref_err = over_ref.validate().unwrap_err();
    assert!(
        ref_err
            .message
            .contains("references 17 distinct surface shaders"),
        "{ref_err}"
    );
    assert!(
        ref_err.message.contains("Material::surface_params"),
        "{ref_err}"
    );

    let prefix = "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n//";
    let suffix = "\nreturn surface_output_from_input(in);\n}";
    let max_shader = SurfaceShaderData::new(format!(
        "{prefix}{}{suffix}",
        "a".repeat(MAX_SURFACE_SHADER_BYTES - prefix.len() - suffix.len())
    ))
    .unwrap();
    let mut over_bytes = Frame::default();
    for id in 0..33u64 {
        over_bytes.surface_shaders.insert(id, max_shader.clone());
    }
    assert!(over_bytes.validate().is_err());
    assert!(
        serde_json::from_str::<Frame>(&serde_json::to_string(&over_bytes).unwrap())
            .unwrap_err()
            .to_string()
            .contains("MAX_REGISTERED_SURFACE_SHADER_BYTES")
    );

    h.finish()
}

/// 47th golden gate (Issue #233): opt-in replay-safe `SubstepContactEvent` +
/// `SUBSTEP_CONTACTS_PLUGIN` across both `PLUGIN` (`f32`) and `ANGULAR_PLUGIN` (`f64`),
/// verifying the two-bounce thin-sensor repro (`-12 m/s` incoming velocity at substeps 1 & 2),
/// replay-safe gameplay mutation + `Sim::snapshot`/`restore` + `Sim::replay` parity,
/// moving kinematic & spinning angular strikes, oblique floor tangential speed,
/// swapped spawn-order bit-exactness, and `ContactImpulseTrace` hash invisibility.
fn case_m8_physics_substep_contact_event_hash() -> u64 {
    use scrim_core::Sim;
    use scrim_physics::{
        ANGULAR_PLUGIN, AngularBody, Collider, PLUGIN, PhysicsConfig, RigidBody,
        SUBSTEP_CONTACTS_PLUGIN, SubstepContactEvent, attach_contact_impulse_trace,
    };

    reflect! {
        struct SubstepGateHits {
            pub events: u32 = 0,
            pub sensor_hits: u32 = 0,
            pub broken: bool = false,
            pub max_closing: f32 = 0.0,
        }
    }

    fn hash_substep_event(h: &mut Fnv1a64, ev: &SubstepContactEvent) {
        h.write_u32(ev.substep);
        h.write_u32(ev.a.index);
        h.write_u32(ev.a.generation);
        match ev.b {
            Some(eb) => {
                h.write_u8(1);
                h.write_u32(eb.index);
                h.write_u32(eb.generation);
            }
            None => h.write_u8(0),
        }
        for c in [
            ev.normal.x,
            ev.normal.y,
            ev.normal.z,
            ev.point.x,
            ev.point.y,
            ev.point.z,
            ev.depth,
            ev.relative_velocity.x,
            ev.relative_velocity.y,
            ev.relative_velocity.z,
            ev.normal_velocity,
            ev.normal_impulse,
            ev.closing_speed(),
            ev.tangent_speed(),
        ] {
            h.write_f32(c);
        }
        let vt = ev.tangent_velocity();
        h.write_f32(vt.x);
        h.write_f32(vt.y);
        h.write_f32(vt.z);
        h.write_u8(u8::from(ev.sensor));
    }

    fn consume_hits(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let evs = ctx.events::<SubstepContactEvent>()?;
        let mut hits = ctx.res_mut::<SubstepGateHits>()?;
        for ev in evs {
            hits.events += 1;
            let cs = ev.closing_speed();
            if cs > hits.max_closing {
                hits.max_closing = cs;
            }
            if ev.sensor {
                hits.sensor_hits += 1;
            } else if cs >= 10.0 {
                hits.broken = true;
            }
        }
        Ok(())
    }

    fn setup_two_bounce<const ANGULAR: bool>(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        *ctx.res_mut::<PhysicsConfig>()? = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            baumgarte: 1.0,
            ..PhysicsConfig::default()
        };
        let ball = ctx.spawn()?;
        ctx.insert(ball, Transform::default())?;
        ctx.insert(ball, Collider::sphere(0.08))?;
        if ANGULAR {
            ctx.insert(ball, AngularBody::solid_sphere(1.0, 0.08))?;
        }
        ctx.insert(
            ball,
            RigidBody::dynamic(1.0)
                .with_velocity(Vec3::X * 12.0)
                .with_damping(0.0)
                .with_restitution(1.0),
        )?;
        let right = ctx.spawn()?;
        ctx.insert(right, Transform::from_translation(Vec3::X * 0.115))?;
        ctx.insert(right, Collider::cuboid(0.01, 1.0, 1.0))?;
        ctx.insert(right, RigidBody::static_body().with_restitution(1.0))?;
        let left = ctx.spawn()?;
        ctx.insert(left, Transform::from_translation(Vec3::X * -0.115))?;
        ctx.insert(left, Collider::cuboid(0.01, 1.0, 1.0))?;
        ctx.insert(left, RigidBody::static_body().with_restitution(1.0))?;
        let sensor = ctx.spawn()?;
        ctx.insert(sensor, Transform::from_translation(Vec3::X * -0.087))?;
        ctx.insert(sensor, Collider::cuboid(0.005, 1.0, 1.0).as_sensor())?;
        Ok(())
    }

    let mut h = Fnv1a64::new();

    // 1. Two-bounce + thin sensor repro across both PLUGIN and ANGULAR_PLUGIN.
    for angular in [false, true] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(if angular { &ANGULAR_PLUGIN } else { &PLUGIN })
            .plugin(&SUBSTEP_CONTACTS_PLUGIN)
            .resource(SubstepGateHits::default());
        let setup_sys = if angular {
            app.system("gate::setup", setup_two_bounce::<true>)
                .writes::<AngularBody>()
        } else {
            app.system("gate::setup", setup_two_bounce::<false>)
        };
        setup_sys
            .writes::<PhysicsConfig>()
            .writes::<Transform>()
            .writes::<Collider>()
            .writes::<RigidBody>()
            .spawns();
        app.system("gate::hits", consume_hits)
            .reads::<SubstepContactEvent>()
            .writes::<SubstepGateHits>();
        app.schedule(
            r#"
            startup = ["gate::setup"]

            [[tick]]
            name = "gate::hits"
            after = ["physics::step"]
            "#,
        )
        .expect("schedule");

        let mut sim = app.build(&Config::default()).expect("build");
        let snap0 = sim.snapshot();
        let mut cur = sim
            .event_cursor::<SubstepContactEvent>(Tail::Seconds(1.0))
            .expect("cursor");
        sim.step().expect("step");
        let evs: Vec<_> = sim
            .events_since(&mut cur)
            .expect("drain")
            .into_iter()
            .map(|s| s.event)
            .collect();
        assert_eq!(evs.len(), 4);
        assert!(evs[1].sensor && (evs[1].closing_speed() - 12.0).abs() < 1e-4);
        assert!(evs[3].sensor && (evs[3].closing_speed() - 12.0).abs() < 1e-4);
        assert_eq!(evs[1].normal_impulse, 0.0);
        assert_eq!(evs[3].normal_impulse, 0.0);

        let hits = sim.world.resource::<SubstepGateHits>().clone();
        assert_eq!((hits.events, hits.sensor_hits, hits.broken), (4, 2, true));

        let hash1 = sim.hash().expect("hash");
        let rec = sim.record();

        // Restore parity.
        sim.restore(&snap0).expect("restore");
        sim.step().expect("re-step");
        assert_eq!(sim.hash().expect("re-hash"), hash1);

        // Full Sim::replay parity (no host trace attached).
        let replayed = Sim::replay(&app, &rec, Vec::new(), 1).expect("replay");
        assert_eq!(replayed.hash().expect("replay hash"), hash1);

        // Tooling-only ContactImpulseTrace stays strictly hash-invisible.
        let mut traced = app.build(&Config::default()).expect("build traced");
        attach_contact_impulse_trace(&mut traced);
        traced.step().expect("traced step");
        assert_eq!(traced.hash().expect("traced hash"), hash1);

        h.write_u8(u8::from(angular));
        h.write_str(&hash1);
        for ev in &evs {
            hash_substep_event(&mut h, ev);
        }
    }

    // 2. Spinning angular bar tip strike + oblique floor tangential speed + swapped spawn invariance.
    {
        let mut app = App::new();
        app.tick_hz = 120;
        app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
        let mut sim = app.build(&Config::default()).expect("build angular");
        *sim.world
            .try_resource_mut::<PhysicsConfig>()
            .expect("config") = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: Some(0.0),
            substeps: 4,
            ..PhysicsConfig::default()
        };

        let bar = sim.world.spawn();
        sim.world
            .insert(bar, Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)));
        sim.world.insert(bar, Collider::cuboid(0.02, 0.3, 0.02));
        sim.world
            .insert(bar, RigidBody::dynamic(1.0).with_damping(0.0));
        sim.world.insert(
            bar,
            AngularBody::solid_box(1.0, Vec3::new(0.02, 0.3, 0.02))
                .with_angular_velocity(Vec3::new(0.0, 0.0, -20.0))
                .with_angular_damping(0.0),
        );
        let sensor = sim.world.spawn();
        sim.world.insert(
            sensor,
            Transform::from_translation(Vec3::new(0.035, 2.29, 0.0)),
        );
        sim.world
            .insert(sensor, Collider::cuboid(0.01, 0.02, 0.1).as_sensor());

        let puck = sim.world.spawn();
        sim.world
            .insert(puck, Transform::from_translation(Vec3::new(4.0, 0.09, 0.0)));
        sim.world.insert(puck, Collider::sphere(0.1));
        sim.world.insert(
            puck,
            RigidBody::dynamic(1.0)
                .with_velocity(Vec3::new(5.0, -3.0, 4.0))
                .with_damping(0.0)
                .with_friction(0.5),
        );

        let mut cur = sim
            .event_cursor::<SubstepContactEvent>(Tail::Seconds(1.0))
            .expect("cursor");
        sim.step().expect("step");
        let evs: Vec<_> = sim
            .events_since(&mut cur)
            .expect("drain")
            .into_iter()
            .map(|s| s.event)
            .collect();
        let bar_hit = evs
            .iter()
            .find(|e| e.involves(bar) && e.sensor)
            .expect("bar tip sensor hit");
        assert!((bar_hit.closing_speed() - 6.0).abs() < 0.4);
        assert_eq!(bar_hit.normal_impulse, 0.0);

        let floor_hit = evs
            .iter()
            .find(|e| e.a == puck && e.b.is_none())
            .expect("puck floor hit");
        assert!((floor_hit.closing_speed() - 3.0).abs() < 1e-4);
        assert!((floor_hit.tangent_speed() - (41.0_f64).sqrt() as f32).abs() < 1e-4);

        h.write_str(&sim.hash().expect("hash"));
        for ev in &evs {
            hash_substep_event(&mut h, ev);
        }
    }

    // 3. Swapped spawn-order bit-exactness on kinematic sensor vs dynamic ball.
    {
        let run_order = |ball_first: bool| {
            let mut app = App::new();
            app.tick_hz = 60;
            app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
            let mut sim = app.build(&Config::default()).expect("build");
            *sim.world.try_resource_mut::<PhysicsConfig>().expect("cfg") = PhysicsConfig {
                gravity: Vec3::ZERO,
                floor_y: None,
                substeps: 2,
                ..PhysicsConfig::default()
            };
            let spawn_b = |s: &mut Sim| {
                let b = s.world.spawn();
                s.world
                    .insert(b, Transform::from_translation(Vec3::new(-0.08, 0.0, 0.0)));
                s.world.insert(b, Collider::sphere(0.1));
                s.world.insert(b, AngularBody::solid_sphere(1.0, 0.1));
                s.world.insert(
                    b,
                    RigidBody::dynamic(1.0)
                        .with_velocity(Vec3::new(7.0, 3.0, 2.0))
                        .with_damping(0.0),
                );
                b
            };
            let spawn_s = |s: &mut Sim| {
                let sen = s.world.spawn();
                s.world
                    .insert(sen, Transform::from_translation(Vec3::new(0.08, 0.0, 0.0)));
                s.world.insert(sen, Collider::sphere(0.1).as_sensor());
                s.world.insert(
                    sen,
                    RigidBody::kinematic().with_velocity(Vec3::new(-2.0, -1.0, 0.0)),
                );
                sen
            };
            let ball = if ball_first {
                let b = spawn_b(&mut sim);
                let _ = spawn_s(&mut sim);
                b
            } else {
                let _ = spawn_s(&mut sim);
                spawn_b(&mut sim)
            };
            let mut cur = sim
                .event_cursor::<SubstepContactEvent>(Tail::Seconds(1.0))
                .expect("cur");
            sim.step().expect("step");
            let evs: Vec<_> = sim
                .events_since(&mut cur)
                .expect("drain")
                .into_iter()
                .map(|s| s.event)
                .collect();
            (ball, evs)
        };
        let (b1, evs1) = run_order(true);
        let (b2, evs2) = run_order(false);
        assert!(!evs1.is_empty());
        assert_eq!(evs1.len(), evs2.len());
        for (e1, e2) in evs1.iter().zip(&evs2) {
            assert_eq!(e1.normal_velocity.to_bits(), e2.normal_velocity.to_bits());
            assert_eq!(e1.closing_speed().to_bits(), e2.closing_speed().to_bits());
            assert_eq!(e1.tangent_speed().to_bits(), e2.tangent_speed().to_bits());
            assert_eq!(e1.normal_impulse.to_bits(), e2.normal_impulse.to_bits());
            assert_eq!(e1.relative_velocity_of(b1), e2.relative_velocity_of(b2));
            hash_substep_event(&mut h, e1);
        }
    }

    h.finish()
}

/// 48th golden gate (Issue #156): opt-in stateless 4× hardware MSAA Render IR hash gating,
/// verifying `msaa_samples == 1` preserves default wire omission and `ir_hash`,
/// `msaa_samples == 4` validates cleanly across HDR/SDR and perturbs `ir_hash` deterministically,
/// and invalid sample counts fail loudly with `E-RENDER`.
fn case_m8_render_ir_msaa_4x_hash() -> u64 {
    use scrim_render::{Frame, Instance, Material, Primitive};

    let mut h = Fnv1a64::new();

    let mut frame = Frame::default();
    frame.post_fx.hdr_pipeline = true;
    frame.instances.push(Instance::new(
        1,
        "lead_bar",
        Primitive::cube(0.01, 1.0, 0.01),
        Vec3::new(0.0, 0.5, 0.0),
        Material::matte(0.2, 0.25, 0.3, 0.5),
    ));
    frame.validate().expect("1x frame validates");
    let ir_hash_1x = frame.ir_hash().expect("1x ir_hash");
    let json_1x = serde_json::to_string(&frame).expect("serialize 1x frame");
    assert!(
        !json_1x.contains("msaa_samples"),
        "default msaa_samples=1 must be omitted from canonical JSON"
    );

    let mut frame_4x = frame.clone();
    frame_4x.post_fx.msaa_samples = 4;
    frame_4x.validate().expect("4x HDR frame validates");
    let ir_hash_4x = frame_4x.ir_hash().expect("4x HDR ir_hash");
    assert_ne!(ir_hash_1x, ir_hash_4x);
    let rt_4x: Frame =
        serde_json::from_str(&serde_json::to_string(&frame_4x).expect("serialize 4x"))
            .expect("deserialize 4x");
    assert_eq!(rt_4x.ir_hash().expect("round-trip 4x ir_hash"), ir_hash_4x);

    let mut sdr_4x = frame_4x.clone();
    sdr_4x.post_fx.hdr_pipeline = false;
    sdr_4x.validate().expect("4x SDR frame validates");
    let ir_hash_sdr_4x = sdr_4x.ir_hash().expect("4x SDR ir_hash");
    assert_ne!(ir_hash_sdr_4x, ir_hash_4x);

    let mut bad = frame.clone();
    bad.post_fx.msaa_samples = 2;
    let err = bad.validate().expect_err("msaa_samples=2 must fail");
    assert_eq!(err.code, "E-RENDER");

    h.write_str(&ir_hash_1x);
    h.write_str(&ir_hash_4x);
    h.write_str(&ir_hash_sdr_4x);
    h.write_str(err.code);
    h.finish()
}

/// 49th golden gate (Issue #240 PR 2): opt-in deterministic `DistanceConstraint` /
/// `CONSTRAINTS_PLUGIN` solver coverage across moving `Kinematic` payout with off-center
/// `anchor_local` + `floor_y` joint contact/constraint PGS, mid-payout `snapshot()`/`restore()`,
/// hash-invisible `ConstraintTrace`, compliant + rigid `last_tension` (N), `FixedLength`
/// dynamic-dynamic rod, 3-DOF pin (`length = 0.0`), detaching (`enabled = false`) with
/// bit-exact free-step parity, and off-diagonal ill-conditioned 3-DOF pin fallback.
fn case_m8_physics_distance_constraint_hash() -> u64 {
    use scrim_core::Sim;
    use scrim_physics::{
        ANGULAR_PLUGIN, AngularBody, BodyKind, CONSTRAINTS_PLUGIN, Collider, DistanceConstraint,
        PhysicsConfig, PhysicsTelemetry, RigidBody, attach_constraint_trace, constraint_trace,
    };

    reflect! {
        struct PayoutTag {
            pub active: bool = true,
        }
    }

    fn ramp_payout(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let base = 0.78 + (ctx.tick() as f32) * 0.02;
        let tags = ctx.read::<PayoutTag>()?;
        let mut cons = ctx.write::<DistanceConstraint>()?;
        for (e, _) in tags.iter() {
            if let Some(mut con) = cons.get_mut(e) {
                con.length_start = base;
                con.length_end = base + 0.02;
            }
        }
        Ok(())
    }

    let mut h = Fnv1a64::new();

    // 1. Moving Kinematic socket paying out rigid + compliant MaxLength tethers with off-center
    //    anchor_local while dynamic spheres contact floor_y = 0.0 (joint contact + constraint PGS),
    //    plus mid-payout snapshot/restore parity and hash-invisible ConstraintTrace.
    {
        let build_payout_sim = || {
            let mut app = App::new();
            app.tick_hz = 60;
            app.plugin(&ANGULAR_PLUGIN)
                .plugin(&CONSTRAINTS_PLUGIN)
                .component::<PayoutTag>();
            app.system("gate::payout", ramp_payout)
                .reads::<PayoutTag>()
                .writes::<DistanceConstraint>();
            app.schedule(
                r#"
                [[tick]]
                name = "gate::payout"
                before = ["physics::step"]
                "#,
            )
            .expect("schedule");

            let mut sim = app.build(&Config::default()).expect("build payout");
            *sim.world.try_resource_mut::<PhysicsConfig>().expect("cfg") = PhysicsConfig {
                floor_y: Some(0.0),
                substeps: 4,
                ..PhysicsConfig::default()
            };

            let spawn_lane = |s: &mut Sim, z: f32, compliance: f32, damping: f32| {
                let socket = s.world.spawn();
                s.world.insert(
                    socket,
                    Transform::from_translation(Vec3::new(0.45, 0.85, z)),
                );
                s.world.insert(socket, Collider::sphere(0.05));
                s.world.insert(
                    socket,
                    RigidBody::kinematic().with_velocity(Vec3::new(1.5, 0.0, 0.0)),
                );
                assert_eq!(
                    s.world
                        .try_column::<RigidBody>()
                        .expect("rb col")
                        .get(socket)
                        .expect("socket rb")
                        .kind,
                    BodyKind::Kinematic
                );

                let ball = s.world.spawn();
                s.world
                    .insert(ball, Transform::from_translation(Vec3::new(0.0, 0.115, z)));
                s.world.insert(ball, Collider::sphere(0.12));
                s.world.insert(ball, AngularBody::solid_sphere(1.0, 0.12));
                s.world.insert(
                    ball,
                    RigidBody::dynamic(1.0)
                        .with_friction(0.5)
                        .with_damping(0.05),
                );
                s.world.insert(ball, PayoutTag { active: true });
                s.world.insert(
                    ball,
                    DistanceConstraint::new_max_length(0.78)
                        .with_target_entity(socket)
                        .with_anchor_local(Vec3::new(-0.08, 0.08, 0.0))
                        .with_compliance(compliance)
                        .with_damping(damping),
                );
                ball
            };

            let rigid_ball = spawn_lane(&mut sim, 0.0, 0.0, 0.0);
            let soft_ball = spawn_lane(&mut sim, 2.0, 0.02, 1.5);
            (sim, rigid_ball, soft_ball)
        };

        let (mut sim, rigid_ball, soft_ball) = build_payout_sim();
        let mut saw_floor_contact = false;
        let mut snap_mid = None;
        for step in 0..6 {
            sim.step().expect("payout step");
            if sim
                .world
                .try_resource::<PhysicsTelemetry>()
                .expect("tel")
                .contact_count
                > 0
            {
                saw_floor_contact = true;
            }
            if step == 2 {
                snap_mid = Some(sim.snapshot());
            }
        }
        assert!(saw_floor_contact, "expected joint floor contact");
        let h_untraced = sim.hash().expect("untraced hash");
        let rigid_tension = sim
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(rigid_ball)
            .expect("rigid con")
            .last_tension;
        let soft_tension = sim
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(soft_ball)
            .expect("soft con")
            .last_tension;
        assert!(rigid_tension > 0.0 && rigid_tension.is_finite());
        assert!(soft_tension > 0.0 && soft_tension.is_finite());

        // Mid-payout snapshot/restore parity.
        sim.restore(snap_mid.as_ref().expect("mid snapshot"))
            .expect("restore mid");
        for _ in 0..3 {
            sim.step().expect("restored step");
        }
        assert_eq!(sim.hash().expect("restored hash"), h_untraced);

        // Hash-invisible ConstraintTrace parity and restore clear.
        let (mut traced, _, _) = build_payout_sim();
        attach_constraint_trace(&mut traced);
        let mut snap_traced_mid = None;
        for step in 0..6 {
            traced.step().expect("traced step");
            if step == 2 {
                snap_traced_mid = Some(traced.snapshot());
            }
        }
        assert_eq!(traced.hash().expect("traced hash"), h_untraced);
        let samples: Vec<_> = constraint_trace(&traced)
            .expect("trace attached")
            .samples()
            .iter()
            .copied()
            .collect();
        assert!(!samples.is_empty());
        assert!(samples.iter().any(|s| s.active && s.tension > 0.0));
        assert!(samples.iter().any(|s| !s.is_pin));

        traced
            .restore(snap_traced_mid.as_ref().expect("traced mid snap"))
            .expect("restore traced");
        assert!(
            constraint_trace(&traced)
                .expect("trace still attached")
                .samples()
                .is_empty()
        );

        h.write_str(&h_untraced);
        h.write_f32(rigid_tension);
        h.write_f32(soft_tension);
        for s in &samples {
            s.hash_into(&mut h);
        }
    }

    // 2. FixedLength dynamic-dynamic rod with off-center anchors.
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).expect("build rod");
        *sim.world.try_resource_mut::<PhysicsConfig>().expect("cfg") = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };

        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(-0.5, 0.0, 0.0)));
        sim.world.insert(a, Collider::sphere(0.1));
        sim.world.insert(a, AngularBody::solid_sphere(1.0, 0.1));
        sim.world.insert(
            a,
            RigidBody::dynamic(1.0)
                .with_velocity(Vec3::new(2.0, 1.0, 0.0))
                .with_damping(0.0),
        );

        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(0.5, 0.0, 0.0)));
        sim.world.insert(b, Collider::sphere(0.1));
        sim.world.insert(b, AngularBody::solid_sphere(2.0, 0.1));
        sim.world.insert(
            b,
            RigidBody::dynamic(2.0)
                .with_velocity(Vec3::new(-1.0, 0.0, 0.5))
                .with_damping(0.0),
        );

        sim.world.insert(
            a,
            DistanceConstraint::new_fixed_length(1.0)
                .with_target_entity(b)
                .with_anchor_local(Vec3::new(0.0, 0.05, 0.0))
                .with_target_anchor_local(Vec3::new(0.0, -0.05, 0.0)),
        );

        attach_constraint_trace(&mut sim);
        for _ in 0..8 {
            sim.step().expect("rod step");
        }
        let tension = sim
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(a)
            .expect("rod con")
            .last_tension;
        assert!(tension > 0.0 && tension.is_finite());
        let samples: Vec<_> = constraint_trace(&sim)
            .expect("trace")
            .samples()
            .iter()
            .copied()
            .collect();
        assert!(samples.iter().any(|s| s.active && !s.is_pin));

        h.write_str(&sim.hash().expect("rod hash"));
        h.write_f32(tension);
        for s in &samples {
            s.hash_into(&mut h);
        }
    }

    // 3. 3-DOF ball-socket pin (target_length == 0.0) solved via Cholesky.
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).expect("build pin");
        *sim.world.try_resource_mut::<PhysicsConfig>().expect("cfg") = PhysicsConfig {
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };

        let anchor = sim.world.spawn();
        sim.world.insert(
            anchor,
            Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        sim.world.insert(anchor, Collider::sphere(0.05));
        sim.world.insert(anchor, RigidBody::static_body());

        let arm = sim.world.spawn();
        sim.world
            .insert(arm, Transform::from_translation(Vec3::new(0.3, 1.0, 0.0)));
        sim.world.insert(arm, Collider::cuboid(0.3, 0.06, 0.06));
        sim.world
            .insert(arm, AngularBody::solid_box(1.5, Vec3::new(0.3, 0.06, 0.06)));
        sim.world
            .insert(arm, RigidBody::dynamic(1.5).with_damping(0.0));
        sim.world.insert(
            arm,
            DistanceConstraint::pin_to_entity(anchor, Vec3::new(-0.3, 0.0, 0.0), Vec3::ZERO),
        );

        attach_constraint_trace(&mut sim);
        for _ in 0..10 {
            sim.step().expect("pin step");
        }
        let tension = sim
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(arm)
            .expect("pin con")
            .last_tension;
        assert!(tension > 0.0 && tension.is_finite());
        let samples: Vec<_> = constraint_trace(&sim)
            .expect("trace")
            .samples()
            .iter()
            .copied()
            .collect();
        assert!(
            samples
                .iter()
                .any(|s| s.is_pin && s.active && s.tension > 0.0 && !s.used_fallback)
        );

        h.write_str(&sim.hash().expect("pin hash"));
        h.write_f32(tension);
        for s in &samples {
            s.hash_into(&mut h);
        }
    }

    // 4. Detaching (`enabled = false`) clears last_tension and preserves bit-exact free-step parity.
    {
        let mut detached_app = App::new();
        detached_app.tick_hz = 60;
        detached_app
            .plugin(&ANGULAR_PLUGIN)
            .plugin(&CONSTRAINTS_PLUGIN);
        let mut detached = detached_app
            .build(&Config::default())
            .expect("build detached");
        *detached
            .world
            .try_resource_mut::<PhysicsConfig>()
            .expect("cfg") = PhysicsConfig {
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };

        let body_d = detached.world.spawn();
        detached.world.insert(body_d, Transform::default());
        detached.world.insert(body_d, Collider::sphere(0.1));
        detached
            .world
            .insert(body_d, AngularBody::solid_sphere(1.0, 0.1));
        detached
            .world
            .insert(body_d, RigidBody::dynamic(1.0).with_damping(0.0));
        detached.world.insert(
            body_d,
            DistanceConstraint::new_max_length(1.0).with_target_point(Vec3::new(0.0, 1.0, 0.0)),
        );

        detached.step().expect("taut tick");
        let taut_tension = detached
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(body_d)
            .expect("con")
            .last_tension;
        assert!(taut_tension > 0.0 && taut_tension.is_finite());

        let tf0 = detached
            .world
            .try_column::<Transform>()
            .expect("tf")
            .get(body_d)
            .expect("tf d")
            .clone();
        let rb0 = detached
            .world
            .try_column::<RigidBody>()
            .expect("rb")
            .get(body_d)
            .expect("rb d")
            .clone();
        let ang0 = detached
            .world
            .try_column::<AngularBody>()
            .expect("ang")
            .get(body_d)
            .expect("ang d")
            .clone();

        detached
            .world
            .try_column_mut::<DistanceConstraint>()
            .expect("con mut")
            .get_mut(body_d)
            .expect("con")
            .enabled = false;

        let mut free_app = App::new();
        free_app.tick_hz = 60;
        free_app.plugin(&ANGULAR_PLUGIN);
        let mut free = free_app.build(&Config::default()).expect("build free");
        *free.world.try_resource_mut::<PhysicsConfig>().expect("cfg") = PhysicsConfig {
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };
        let body_f = free.world.spawn();
        free.world.insert(body_f, tf0);
        free.world.insert(body_f, Collider::sphere(0.1));
        free.world.insert(body_f, ang0);
        free.world.insert(body_f, rb0);

        for _ in 0..5 {
            detached.step().expect("detached step");
            free.step().expect("free step");
        }

        let detached_tension = detached
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(body_d)
            .expect("con")
            .last_tension;
        assert_eq!(detached_tension.to_bits(), 0.0_f32.to_bits());

        let tf_d = detached
            .world
            .try_column::<Transform>()
            .expect("tf")
            .get(body_d)
            .expect("tf d")
            .clone();
        let tf_f = free
            .world
            .try_column::<Transform>()
            .expect("tf")
            .get(body_f)
            .expect("tf f")
            .clone();
        let rb_d = detached
            .world
            .try_column::<RigidBody>()
            .expect("rb")
            .get(body_d)
            .expect("rb d")
            .clone();
        let rb_f = free
            .world
            .try_column::<RigidBody>()
            .expect("rb")
            .get(body_f)
            .expect("rb f")
            .clone();
        let ang_d = detached
            .world
            .try_column::<AngularBody>()
            .expect("ang")
            .get(body_d)
            .expect("ang d")
            .clone();
        let ang_f = free
            .world
            .try_column::<AngularBody>()
            .expect("ang")
            .get(body_f)
            .expect("ang f")
            .clone();

        for (a, b) in [
            (tf_d.translation.x, tf_f.translation.x),
            (tf_d.translation.y, tf_f.translation.y),
            (tf_d.translation.z, tf_f.translation.z),
            (tf_d.rotation.x, tf_f.rotation.x),
            (tf_d.rotation.y, tf_f.rotation.y),
            (tf_d.rotation.z, tf_f.rotation.z),
            (tf_d.rotation.w, tf_f.rotation.w),
            (rb_d.velocity.x, rb_f.velocity.x),
            (rb_d.velocity.y, rb_f.velocity.y),
            (rb_d.velocity.z, rb_f.velocity.z),
            (ang_d.angular_velocity.x, ang_f.angular_velocity.x),
            (ang_d.angular_velocity.y, ang_f.angular_velocity.y),
            (ang_d.angular_velocity.z, ang_f.angular_velocity.z),
        ] {
            assert_eq!(a.to_bits(), b.to_bits(), "detached must match free step");
        }

        h.write_str(&detached.hash().expect("detached hash"));
        h.write_str(&free.hash().expect("free hash"));
        h.write_f32(taut_tension);
        h.write_f32(detached_tension);
    }

    // 5. Off-diagonal ill-conditioned 3-DOF pin fallback (Schur-complement cancellation guard).
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).expect("build ill pin");
        *sim.world.try_resource_mut::<PhysicsConfig>().expect("cfg") = PhysicsConfig {
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };

        let anchor = Vec3::new(10_000.0, 1.0, 0.0);
        let body = sim.world.spawn();
        sim.world.insert(body, Transform::default());
        sim.world.insert(body, Collider::sphere(0.1));
        sim.world
            .insert(body, AngularBody::new(Vec3::splat(1.0e-9)));
        sim.world
            .insert(body, RigidBody::dynamic(50_000.0).with_damping(0.0));
        sim.world
            .insert(body, DistanceConstraint::pin_to_point(anchor, anchor));

        attach_constraint_trace(&mut sim);
        for _ in 0..4 {
            sim.step().expect("ill pin step");
        }
        let tension = sim
            .world
            .try_column::<DistanceConstraint>()
            .expect("col")
            .get(body)
            .expect("ill pin con")
            .last_tension;
        assert!(tension > 0.0 && tension.is_finite());
        let samples: Vec<_> = constraint_trace(&sim)
            .expect("trace")
            .samples()
            .iter()
            .copied()
            .collect();
        assert!(!samples.is_empty());
        assert!(
            samples
                .iter()
                .any(|s| s.is_pin && s.active && s.used_fallback && s.tension > 0.0)
        );

        h.write_str(&sim.hash().expect("ill pin hash"));
        h.write_f32(tension);
        for s in &samples {
            s.hash_into(&mut h);
        }
    }

    h.finish()
}

/// Deterministic gate for `solve_two_bone_paired_socket_ik` and `TwoSocketIkResult` (Issue #246):
/// covers the two-hand 292 mm 1-active outer rigid-grip shift, 0-active parity with
/// `solve_two_bone_socket_ik`, 1-active inner cavity, non-collinear 2-active outer-outer (Heron +
/// BAC-CAB), collinear 2-active outer-inner tie, disjoint separated-outer / nested-cavity /
/// concentric (`D == 0`) midpoints, binding `WristTwistLimit` residual reporting, and bit-exact
/// `(a, b) <-> (b, a)` order symmetry.
fn case_m8_anim_paired_socket_ik_hash() -> u64 {
    use scrim_anim::{
        Bone, LocalPose, ModelPose, Skeleton, SocketIkTarget, Trs, WristTwistLimit,
        solve_two_bone_paired_socket_ik, solve_two_bone_socket_ik,
    };
    let bits = |t: &Trs| {
        let (p, q, s) = (
            t.translation.to_array(),
            t.rotation.to_array(),
            t.scale.to_array(),
        );
        [p[0], p[1], p[2], q[0], q[1], q[2], q[3], s[0], s[1], s[2]].map(f32::to_bits)
    };
    let h_trs = |h: &mut Fnv1a64, t: &Trs| bits(t).into_iter().for_each(|b| h.write_u32(b));
    let h_sr = |h: &mut Fnv1a64, r: &scrim_anim::SocketIkResult| {
        h_trs(h, &r.reachable_socket);
        [r.position_error, r.angle_error_rad, r.stretch_error]
            .into_iter()
            .for_each(|v| h.write_f32(v));
        h.write_u8(u8::from(r.reach_limited));
        h.write_u8(u8::from(r.twist_limited));
    };
    let eq_p = |a: &[Trs], b: &[Trs]| {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(bits(x), bits(y), "bone {i}");
        }
    };
    let mut h = Fnv1a64::new();
    let mut sym = |s: &Skeleton,
                   bl: &LocalPose,
                   bm: &ModelPose,
                   ea,
                   ta: &SocketIkTarget,
                   eb,
                   tb: &SocketIkTarget| {
        let (mut la, mut ma, mut lb, mut mb) = (bl.clone(), bm.clone(), bl.clone(), bm.clone());
        let rab = solve_two_bone_paired_socket_ik(s, &mut la, &mut ma, ea, ta, eb, tb).expect("ab");
        let rba = solve_two_bone_paired_socket_ik(s, &mut lb, &mut mb, eb, tb, ea, ta).expect("ba");
        for v in rab
            .common_translation
            .to_array()
            .into_iter()
            .chain([rab.reach_gap_m, rab.spacing_error_m])
        {
            assert!(v.is_finite() && v.to_bits() != (-0.0_f32).to_bits());
        }
        assert_eq!(
            rab.common_translation.to_array().map(f32::to_bits),
            rba.common_translation.to_array().map(f32::to_bits)
        );
        assert_eq!(
            (
                rab.reach_sets_intersect,
                rab.reach_gap_m.to_bits(),
                rab.spacing_error_m.to_bits()
            ),
            (
                rba.reach_sets_intersect,
                rba.reach_gap_m.to_bits(),
                rba.spacing_error_m.to_bits()
            )
        );
        assert_eq!((rab.first, rab.second), (rba.second, rba.first));
        eq_p(&la.bones, &lb.bones);
        eq_p(&ma.bones, &mb.bones);
        rab.common_translation
            .to_array()
            .into_iter()
            .for_each(|v| h.write_f32(v));
        h.write_u8(u8::from(rab.reach_sets_intersect));
        h.write_f32(rab.reach_gap_m);
        h.write_f32(rab.spacing_error_m);
        h_sr(&mut h, &rab.first);
        h_sr(&mut h, &rab.second);
        ma.bones.iter().for_each(|b| h_trs(&mut h, b));
        rab
    };
    let st = |socket_local, target_model, pole_model, twist_limit| SocketIkTarget {
        socket_local,
        target_model,
        pole_model,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit,
    };
    let s = Skeleton::humanoid_biped("handle");
    let (bl, mut bm) = (s.bind_local_pose(), ModelPose::default());
    s.eval_model_pose(&bl, &mut bm);
    let (pl, pr, z) = (
        Vec3::new(0.56, 1.0, 0.0),
        Vec3::new(-0.56, 1.0, 0.0),
        [0.0; 3],
    );
    let (palm, half) = (Vec3::Z * 0.082, Vec3::X * 0.146);
    let p0 = Trs::from_translation(palm);
    // 1. Reachable 1-active outer rigid-grip shift (two-hand 292 mm handle repro).
    let mid = (bm.bones[6].translation + bm.bones[9].translation) * 0.5
        + Vec3::new(0.265, -0.1, 0.491)
        + palm;
    let r1 = sym(
        &s,
        &bl,
        &bm,
        8,
        &st(p0, Trs::from_translation(mid + half), pl, None),
        11,
        &st(p0, Trs::from_translation(mid - half), pr, None),
    );
    assert!(r1.reach_sets_intersect && r1.reach_gap_m.to_bits() == 0 && r1.spacing_error_m < 1e-4);
    assert!(r1.common_translation.length() > 0.03 && r1.common_translation.length() < 0.04);
    assert!(r1.first.position_error < 1e-4 && r1.second.position_error < 1e-4);
    assert!(r1.first.stretch_error < 1e-5 && r1.second.stretch_error < 1e-5);
    assert!(
        (r1.first
            .reachable_socket
            .translation
            .distance(r1.second.reachable_socket.translation)
            - 0.292)
            .abs()
            < 1e-4
    );
    // 2. 0-active feasible pose: zero shift and bit-exact parity with socket IK.
    let tf = |x, y, z, q| Trs::from_tr(Vec3::new(x, y, z), q);
    let tz_a = st(
        Trs::from_tr(palm, quat_from_rotation_z(0.21)),
        tf(0.146, 1.22, 0.313, quat_from_rotation_x(-0.17)),
        pl,
        None,
    );
    let tz_b = st(
        Trs::from_tr(palm, quat_from_rotation_z(-0.19)),
        tf(-0.146, 1.22, 0.313, quat_from_rotation_x(-0.17)),
        pr,
        None,
    );
    let r0 = sym(&s, &bl, &bm, 8, &tz_a, 11, &tz_b);
    assert!(r0.reach_sets_intersect && r0.spacing_error_m < 1e-5);
    assert_eq!(r0.common_translation.to_array().map(f32::to_bits), [0; 3]);
    let (mut il, mut im) = (bl.clone(), bm.clone());
    assert_eq!(
        r0.first,
        solve_two_bone_socket_ik(&s, &mut il, &mut im, 8, &tz_a).expect("a")
    );
    assert_eq!(
        r0.second,
        solve_two_bone_socket_ik(&s, &mut il, &mut im, 11, &tz_b).expect("b")
    );
    // 3. Binding WristTwistLimit reports honest post-solve residuals.
    let lim = Some(WristTwistLimit {
        axis_local: Vec3::NEG_Y,
        max_angle_rad: 0.24,
        preferred_angle_rad: 0.06,
    });
    let tw = sym(
        &s,
        &bl,
        &bm,
        8,
        &st(p0, tf(0.18, 1.32, 0.48, quat_from_rotation_y(1.6)), pl, lim),
        11,
        &st(
            p0,
            tf(-0.14, 1.32, 0.48, quat_from_rotation_y(-1.6)),
            pr,
            lim,
        ),
    );
    assert!(tw.first.twist_limited || tw.second.twist_limited);
    let mut rp = |d: [f32; 4], pa: [f32; 3], pb: [f32; 3], pole: Vec3| {
        let b = |n, p, y| Bone::new(n, p, Trs::from_translation(Vec3::new(0.0, y, 0.0)));
        let sk = Skeleton::new(
            "g",
            vec![
                b("r", None, 0.0),
                b("ua", Some(0), 0.0),
                b("ma", Some(1), -d[0]),
                b("ea", Some(2), -d[1]),
                b("ub", Some(0), 0.0),
                b("mb", Some(4), -d[2]),
                b("eb", Some(5), -d[3]),
            ],
        )
        .expect("sk");
        let (l, mut m) = (sk.bind_local_pose(), ModelPose::default());
        sk.eval_model_pose(&l, &mut m);
        let (ta, tb) = (
            st(Trs::IDENTITY, Trs::from_translation(pa.into()), pole, None),
            st(Trs::IDENTITY, Trs::from_translation(pb.into()), pole, None),
        );
        sym(&sk, &l, &m, 3, &ta, 6, &tb)
    };
    // 4. 2-active outer-outer (Heron + BAC-CAB), 5. outer-inner tie, 6. 1-active inner cavity.
    let oo = rp(
        [0.35, 0.15, 0.35, 0.15],
        [0.55, 0.0, 0.0],
        [0.0, 0.55, 0.0],
        Vec3::Y,
    );
    assert!(oo.reach_sets_intersect && oo.spacing_error_m < 1e-4);
    assert!(((Vec3::new(0.55, 0.0, 0.0) + oo.common_translation).length() - 0.4999).abs() < 1e-5);
    assert!(((Vec3::new(0.0, 0.55, 0.0) + oo.common_translation).length() - 0.4999).abs() < 1e-5);
    let oi = rp(
        [0.55, 0.05, 0.25, 0.05],
        [-0.1, 0.0, 0.0],
        [-0.5, 0.0, 0.0],
        Vec3::Y,
    );
    assert!(oi.reach_sets_intersect && oi.spacing_error_m < 1e-4);
    assert!(((Vec3::new(-0.1, 0.0, 0.0) + oi.common_translation).length() - 0.5001).abs() < 1e-5);
    assert!(((Vec3::new(-0.5, 0.0, 0.0) + oi.common_translation).length() - 0.2999).abs() < 1e-5);
    let ri = rp(
        [0.4, 0.2, 0.4, 0.4],
        [0.0, 0.0, 0.05],
        [0.0, 0.0, 0.4],
        Vec3::Z,
    );
    assert!(
        ri.reach_sets_intersect
            && ri.common_translation.distance(Vec3::new(0.0, 0.0, 0.1501)) < 1e-5
    );
    // 7. Disjoint separated-outer, 8. nested inner cavity & D == 0 concentric.
    for (d, pa, pb, g, c) in [
        ([0.1, 0.1, 0.2, 0.2], z, [1.0, 0.0, 0.0], 0.4002, false),
        ([0.1, 0.1, 0.7, 0.1], [0.1, 0.0, 0.0], z, 0.3002, false),
        ([0.1, 0.1, 0.7, 0.1], z, z, 0.4002, true),
    ] {
        let r = rp(d, pa, pb, Vec3::Z);
        assert!(!r.reach_sets_intersect && r.reach_gap_m > 0.0 && (r.reach_gap_m - g).abs() < 1e-5);
        assert!(
            (r.first.position_error - 0.5 * g).abs() < 1e-4
                && (r.second.position_error - 0.5 * g).abs() < 1e-4
        );
        if c {
            assert!((r.spacing_error_m - g).abs() < 1e-4);
        }
    }
    h.finish()
}

fn case_m8_core_plugin_order_edge_hash() -> u64 {
    use scrim_nav::{NavAgent, NavBuildConfig, NavMesh, NavMeshBuilder, NavTelemetry};
    use scrim_stream::{CellId, StreamAnchor, StreamConfig, StreamStore, StreamTelemetry};

    const TICKS: u64 = 6;

    let mut builder = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        cell_height: 0.1,
        agent_radius: 0.4,
        agent_height: 1.8,
        max_climb: 0.45,
        max_slope_deg: 45.0,
        max_cells: 16_384,
    });
    builder
        .add_ground_plane(0.0, 20.0, 0.0, 10.0, 0.0)
        .expect("ground");
    let mesh = builder.build().expect("build navmesh");

    let base_app = || {
        let mut app = App::new();
        app.tick_hz = 20;
        app.plugin(&scrim_nav::PLUGIN).plugin(&scrim_stream::PLUGIN);
        app
    };

    // 1. Unordered fails with prescriptive E-SCHEDULE pointing to [[order]] / order_tick.
    let err = base_app().build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("[[order]]"), "{}", err.message);
    assert!(err.message.contains("order_tick"), "{}", err.message);

    // 2. Duplicate [[tick]] still fails loudly.
    let mut dup_app = base_app();
    dup_app
        .schedule("[[tick]]\nname = \"stream::step\"\nafter = [\"nav::step\"]\n")
        .unwrap();
    let dup_err = dup_app.build(&Config::default()).unwrap_err();
    assert_eq!(dup_err.code, "E-SCHEDULE");
    assert!(
        dup_err.message.contains("in the tick schedule twice"),
        "{}",
        dup_err.message
    );

    let run_with = |app: &App| -> (u64, u64, bool, Vec<String>) {
        let mut sim = app.build(&Config::default()).expect("build ordered sim");
        sim.world
            .try_opaque_mut::<NavMesh>()
            .expect("nav mesh")
            .replace(mesh.clone());
        *sim.world
            .try_resource_mut::<StreamConfig>()
            .expect("stream cfg") = StreamConfig {
            cell_size_m: 10.0,
            visible_radius_m: 1.0,
            prefetch_radius_m: 1.0,
            evict_radius_m: 2.0,
            velocity_lookahead_s: 0.0,
            ..StreamConfig::default()
        };
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(Vec3::new(8.95, 0.0, 5.0)));
        sim.world.insert(
            e,
            NavAgent {
                max_accel: 200.0,
                ..NavAgent::new(0.4, 10.0)
            }
            .with_target(Vec3::new(14.0, 0.0, 5.0)),
        );
        sim.world.insert(e, StreamAnchor::new());

        let names: Vec<String> = sim.schedule()["tick"]
            .as_array()
            .expect("tick array")
            .iter()
            .map(|row| row["name"].as_str().expect("name").to_string())
            .collect();

        sim.step().expect("tick 1");
        let h1 = sim.state_hash().expect("hash tick 1");
        let saw_cell_1_0 = sim
            .world
            .try_opaque::<StreamStore>()
            .expect("stream store")
            .pending_requests()
            .iter()
            .any(|req| req.cell == CellId { x: 1, z: 0 });
        assert!(
            sim.world
                .try_column::<Transform>()
                .expect("xfs")
                .get(e)
                .expect("xf")
                .translation
                .x
                > 9.0,
            "agent must cross x=9.0 on tick 1"
        );

        sim.steps(TICKS - 1).expect("remaining ticks");
        let h_end = sim.state_hash().expect("hash end");
        assert_eq!(
            sim.world.try_resource::<NavTelemetry>().expect("nav").steps,
            TICKS
        );
        assert_eq!(
            sim.world
                .try_resource::<StreamTelemetry>()
                .expect("stream")
                .steps,
            TICKS
        );
        (h1, h_end, saw_cell_1_0, names)
    };

    // 3. `app.order_tick` and `[[order]]` produce bit-identical state and same-tick observation.
    let mut api_app = base_app();
    api_app.order_tick("nav::step", "stream::step");
    let (api_h1, api_hend, api_saw, api_names) = run_with(&api_app);

    let mut toml_app = base_app();
    toml_app
        .schedule("[[order]]\nfirst = \"nav::step\"\nthen = \"stream::step\"\n")
        .unwrap();
    let (toml_h1, toml_hend, toml_saw, toml_names) = run_with(&toml_app);

    assert_eq!(api_names, vec!["nav::step", "stream::step"]);
    assert_eq!(toml_names, api_names);
    assert_eq!(api_h1, toml_h1);
    assert_eq!(api_hend, toml_hend);
    assert!(
        api_saw && toml_saw,
        "stream::step must observe post-nav::step Transform on tick 1"
    );

    // 4. Reverse order does NOT see cell (1, 0) on tick 1 (proving causal ordering).
    let mut rev_app = base_app();
    rev_app.order_tick("stream::step", "nav::step");
    let (rev_h1, _rev_hend, rev_saw, rev_names) = run_with(&rev_app);
    assert_eq!(rev_names, vec!["stream::step", "nav::step"]);
    assert!(
        !rev_saw,
        "stream::step before nav::step must see pre-move x=8.95 on tick 1"
    );
    assert_ne!(api_h1, rev_h1);

    let mut h = Fnv1a64::new();
    h.write_u64(api_h1);
    h.write_u64(api_hend);
    h.write_u64(rev_h1);
    h.finish()
}

/// Issue #256 golden determinism gate: exercises opt-in `TextureData::with_mips(true)`,
/// exact `mip_level_count()` & `resident_byte_size()` across 1D/NPOT/1x1 textures,
/// backward-compatible serde round-tripping, gated `Frame::ir_hash()` separation,
/// `Frame::texture_budget()` resident-byte accounting, and conditional `to_inspect_json()` fields.
fn case_m8_render_ir_texture_mips_hash() -> u64 {
    use scrim_math::glam::Vec3;
    use scrim_render::{Frame, Instance, Material, Primitive, TextureData};

    let mut stripe_rgba = Vec::with_capacity(512 * 4);
    for x in 0..512u32 {
        let v = if x % 2 == 0 { 255u8 } else { 0u8 };
        stripe_rgba.extend_from_slice(&[v, v, v, 255]);
    }
    let stripe_off = TextureData::from_rgba_srgb(512, 1, stripe_rgba).expect("512x1 sRGB");
    let stripe_on = stripe_off.clone().with_mips(true);
    assert_eq!(stripe_off.mip_level_count(), 1);
    assert_eq!(stripe_off.resident_byte_size(), 2_048);
    assert_eq!(stripe_on.mip_level_count(), 10);
    assert_eq!(stripe_on.resident_byte_size(), 4_092);

    let npot_lin = TextureData::from_rgba_linear(3, 5, vec![128; 3 * 5 * 4])
        .expect("3x5 linear")
        .with_mips(true);
    assert_eq!(npot_lin.mip_level_count(), 3);
    assert_eq!(npot_lin.resident_byte_size(), 72);

    let dot_on = TextureData::from_rgba_srgb(1, 1, [188, 188, 188, 255])
        .expect("1x1 sRGB")
        .with_mips(true);
    assert_eq!(dot_on.mip_level_count(), 1);
    assert_eq!(dot_on.resident_byte_size(), 4);

    let mut f_off = Frame::default();
    f_off.textures.insert(1, stripe_off);
    f_off.instances.push(Instance::new(
        1,
        "plane",
        Primitive::plane(2.0, 2.0),
        Vec3::ZERO,
        Material::matte(1.0, 1.0, 1.0, 0.9).with_base_color_texture(1, [1.0; 2], [0.0; 2]),
    ));
    let ir_off = f_off.ir_hash().expect("unmipped ir_hash");
    let insp_off = f_off.to_inspect_json(64, 64).expect("unmipped inspect");
    assert!(insp_off["textures"][0].get("generate_mips").is_none());

    let mut f_on = f_off;
    f_on.textures.insert(1, stripe_on);
    f_on.textures.insert(2, npot_lin);
    f_on.textures.insert(3, dot_on);
    f_on.instances[0].material = f_on.instances[0].material.with_normal_texture(2, 1.0);
    let ir_on = f_on.ir_hash().expect("mipped ir_hash");
    assert_ne!(ir_on, ir_off);

    let budget = f_on.texture_budget();
    assert!(budget.is_within_limits());
    assert_eq!(budget.registered_count, 3);
    assert_eq!(budget.registered_bytes, 4_092 + 72 + 4);
    assert_eq!(budget.referenced_count, 2);
    assert_eq!(budget.referenced_bytes, 4_092 + 72);
    assert_eq!(budget.largest_referenced[0].key, 1);
    assert_eq!(budget.largest_referenced[0].bytes, 4_092);
    assert_eq!(budget.largest_referenced[1].key, 2);
    assert_eq!(budget.largest_referenced[1].bytes, 72);

    let rt: Frame = serde_json::from_str(&serde_json::to_string(&f_on).expect("ser")).expect("de");
    assert_eq!(rt, f_on);
    assert_eq!(rt.ir_hash().expect("rt ir_hash"), ir_on);

    let insp_on = f_on.to_inspect_json(64, 64).expect("mipped inspect");
    assert_eq!(insp_on["textures"][0]["generate_mips"], true);
    assert_eq!(insp_on["textures"][0]["mip_level_count"], 10);
    assert_eq!(insp_on["textures"][0]["resident_byte_size"], 4_092);
    assert_eq!(insp_on["textures"][1]["mip_level_count"], 3);
    assert_eq!(insp_on["textures"][1]["resident_byte_size"], 72);
    assert_eq!(insp_on["textures"][2]["mip_level_count"], 1);
    assert_eq!(insp_on["textures"][2]["resident_byte_size"], 4);

    let mut h = Fnv1a64::new();
    h.write_str("m8::render_ir_texture_mips_hash");
    h.write_str(&ir_off);
    h.write_str(&ir_on);
    h.write_u64(budget.registered_bytes);
    h.write_u64(budget.referenced_bytes);
    h.write_u32(f_on.textures[&1].mip_level_count());
    h.write_u32(f_on.textures[&2].mip_level_count());
    h.write_u32(f_on.textures[&3].mip_level_count());
    h.finish()
}

fn case_m8_anim_angular_motion_hash() -> u64 {
    use scrim_anim::{MotionAnalyzer, MotionFrame, Trs};
    use scrim_math::glam::{Quat, Vec3};
    use scrim_math::spatial as sp;

    let frame = |dt: f32, body_rot: Quat, b0: Quat, b1: Quat| MotionFrame {
        dt,
        body_pos: Vec3::ZERO,
        body_rot,
        model_bones: vec![
            Trs::from_tr(Vec3::Y * 1.5, b0),
            Trs::from_tr(Vec3::X * 0.2, b1),
        ],
        local_bones: None,
    };

    let q_tiny = Quat::from_xyzw(0.0, 5e-9, 0.0, 1.0);
    let q_30 = sp::quat_from_rotation_y(30.0_f32.to_radians());
    let q_60 = sp::quat_from_rotation_y(60.0_f32.to_radians());
    let q_90 = Quat::from_xyzw(
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    );
    let q_135 = sp::quat_from_rotation_x(135.0_f32.to_radians());
    let q_170 = sp::quat_from_rotation_y(170.0_f32.to_radians());
    let q_neg170 = sp::quat_from_rotation_y((-170.0_f32).to_radians());
    let q_neg150 = sp::quat_from_rotation_y((-150.0_f32).to_radians());
    let q_neg179 = sp::quat_from_rotation_y((-179.0_f32).to_radians());
    let half_y = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
    let q_neg179_half = sp::quat_mul(half_y, q_neg179);
    let q_basis = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_z(0.55),
        sp::quat_from_rotation_y(-0.37),
    ));

    // Six focused traces so every branch (`prev == curr` sign-flip, `SMALL_SIN_RATIO`,
    // `y < x`, `r = 1.0` boundary of `y <= x`, `y > x`, exact `x == 0` half-turn,
    // `w < 0.0` shortest-arc seam crossing, `norm_plus < norm_minus` half-turn pairing,
    // unequal `dt`, and `body * model` composition) directly contributes to the digest:
    let traces: [Vec<MotionFrame>; 6] = [
        // 1. `prev == curr` double-cover sign flip + `SMALL_SIN_RATIO` (`v_len = 5e-9`).
        vec![
            frame(0.0, Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY),
            frame(0.02, -Quat::IDENTITY, q_tiny, -Quat::IDENTITY),
            frame(0.03, Quat::IDENTITY, -Quat::IDENTITY, Quat::IDENTITY),
        ],
        // 2. `y < x` (`30 deg` unequal `dt`) with alternating quaternion signs + counter-rotation.
        vec![
            frame(0.0, Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY),
            frame(0.05, -q_30, q_30.conjugate(), q_30),
            frame(0.02, q_60, -q_60.conjugate(), Quat::IDENTITY),
        ],
        // 3. `r = 1.0` boundary (`90 deg` body & model) composing to exact `x == 0` (`180 deg` world half-turn).
        vec![
            frame(0.0, Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY),
            frame(0.1, q_90, q_90, -q_90),
            frame(0.1, Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY),
        ],
        // 4. `y > x` (`135 deg`) + non-commuting `body * model` reversal (`world_b1` peak).
        vec![
            frame(0.0, q_basis, Quat::IDENTITY, q_30),
            frame(
                0.04,
                sp::normalize4(sp::quat_mul(q_135, q_basis)),
                q_135,
                -q_60,
            ),
            frame(0.03, -q_basis, -Quat::IDENTITY, q_30),
        ],
        // 5. `w < 0.0` shortest-arc seam crossing (`+170 -> -170 -> -150 deg`, `dot ≈ -0.985` on step 1).
        vec![
            frame(0.0, q_170, q_170, Quat::IDENTITY),
            frame(0.05, q_neg170, q_neg170, q_30),
            frame(0.05, q_neg150, q_neg150, q_60),
        ],
        // 6. `-179 deg` then exact un-renormalized `180 deg` half-turn (`norm_plus < norm_minus` pairing).
        vec![
            frame(0.0, Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY),
            frame(0.08, q_neg179, q_neg179, Quat::IDENTITY),
            frame(0.12, q_neg179_half, q_neg179_half, Quat::IDENTITY),
        ],
    ];

    let mut h = Fnv1a64::new();
    h.write_str("m8::anim_angular_motion_hash");

    let hash_body_ev = |h: &mut Fnv1a64, ev: Option<scrim_anim::AngularPeakEvent>| {
        if let Some(e) = ev {
            h.write_u8(1);
            h.write_u64(e.frame_index as u64);
            h.write_f32(e.value);
        } else {
            h.write_u8(0);
        }
    };
    let hash_bone_ev = |h: &mut Fnv1a64, ev: Option<scrim_anim::BoneAngularPeakEvent>| {
        if let Some(e) = ev {
            h.write_u8(1);
            h.write_u64(e.frame_index as u64);
            h.write_u64(e.bone_index as u64);
            h.write_f32(e.value);
        } else {
            h.write_u8(0);
        }
    };

    for trace in &traces {
        let rep = MotionAnalyzer::analyze_angular_motion(trace, &[1, 0, 1])
            .expect("angular motion golden stream is valid");
        h.write_u64(rep.total_frames as u64);
        h.write_u64(rep.speed_steps as u64);
        h.write_u64(rep.accel_steps as u64);
        for peak in [
            rep.body.peak_speed_rad_s,
            rep.body.peak_vel_change_rad_s,
            rep.body.peak_accel_rad_s2,
            rep.model_bones.peak_speed_rad_s,
            rep.model_bones.peak_vel_change_rad_s,
            rep.model_bones.peak_accel_rad_s2,
            rep.world_bones.peak_speed_rad_s,
            rep.world_bones.peak_vel_change_rad_s,
            rep.world_bones.peak_accel_rad_s2,
        ] {
            h.write_f32(peak.expect("angular golden trace has >= 3 frames and bones"));
        }
        hash_body_ev(&mut h, rep.body.worst_speed);
        hash_body_ev(&mut h, rep.body.worst_vel_change);
        hash_body_ev(&mut h, rep.body.worst_accel);
        hash_bone_ev(&mut h, rep.model_bones.worst_speed);
        hash_bone_ev(&mut h, rep.model_bones.worst_vel_change);
        hash_bone_ev(&mut h, rep.model_bones.worst_accel);
        hash_bone_ev(&mut h, rep.world_bones.worst_speed);
        hash_bone_ev(&mut h, rep.world_bones.worst_vel_change);
        hash_bone_ev(&mut h, rep.world_bones.worst_accel);
    }
    h.finish()
}

fn case_m8_core_snapshot_layout_id_hash() -> u64 {
    use scrim_core::{App, Config, Ctx, Error, Tail};

    mod v1 {
        use super::*;
        reflect_enum! {
            pub enum Mode {
                Idle,
                Active,
            }
        }
        reflect! {
            pub struct Inner {
                pub pos: Vec3 = Vec3::ZERO,
                pub mode: Mode = Mode::Idle,
            }
        }
        reflect! {
            pub struct Holder {
                pub inner: Inner,
                pub weight: f32 = 1.0,
            }
        }
        reflect! {
            pub struct PingEvent {
                pub inner: Inner,
            }
        }
        reflect! {
            pub struct PingCmd {
                pub inner: Inner,
            }
        }
    }

    mod v2 {
        use super::*;
        reflect_enum! {
            pub enum Mode {
                Idle,
                Active,
            }
        }
        reflect! {
            pub struct Inner {
                pub pos: Vec3 = Vec3::ZERO,
                pub prev_origin: Vec3 = Vec3::ZERO,
                pub mode: Mode = Mode::Idle,
            }
        }
        reflect! {
            pub struct Holder {
                pub inner: Inner,
                pub weight: f32 = 1.0,
            }
        }
        reflect! {
            pub struct PingEvent {
                pub inner: Inner,
            }
        }
        reflect! {
            pub struct PingCmd {
                pub inner: Inner,
            }
        }
    }

    fn step_v1(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut hs = ctx.write::<v1::Holder>()?;
        for (_, mut h) in hs.iter_mut() {
            h.weight += ctx.dt();
        }
        Ok(())
    }

    fn step_v2(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut hs = ctx.write::<v2::Holder>()?;
        for (_, mut h) in hs.iter_mut() {
            h.weight += ctx.dt();
        }
        Ok(())
    }

    let mut app_v1 = App::new();
    app_v1.tick_hz = 60;
    app_v1
        .component::<v1::Holder>()
        .event::<v1::PingEvent>()
        .action("go", "Go")
        .command::<v1::PingCmd>("Ping");
    app_v1.system("g::step", step_v1).writes::<v1::Holder>();
    app_v1
        .schedule("[[tick]]\nname = \"g::step\"\n")
        .expect("v1 schedule");

    let mut app_v2 = App::new();
    app_v2.tick_hz = 60;
    app_v2
        .component::<v2::Holder>()
        .event::<v2::PingEvent>()
        .action("go", "Go")
        .command::<v2::PingCmd>("Ping");
    app_v2.system("g::step", step_v2).writes::<v2::Holder>();
    app_v2
        .schedule("[[tick]]\nname = \"g::step\"\n")
        .expect("v2 schedule");

    let mut sim_v1 = app_v1.build(&Config::default()).expect("build v1");
    let mut sim_v2 = app_v2.build(&Config::default()).expect("build v2");
    let _cur = sim_v1
        .event_cursor::<v1::PingEvent>(Tail::Seconds(5.0))
        .expect("cursor");
    let e = sim_v1.world.spawn();
    sim_v1.world.insert(e, v1::Holder::default());
    sim_v1.command(v1::PingCmd::default()).expect("cmd");
    sim_v1.steps(3).expect("steps");
    sim_v1.command(v1::PingCmd::default()).expect("pending cmd");

    let snap_v1 = sim_v1.try_snapshot().expect("snapshot v1");
    assert!(snap_v1.starts_with(b"SCRSNPT2"));

    let mut rt_v1 = app_v1.build(&Config::default()).expect("rt v1");
    rt_v1.restore(&snap_v1).expect("same-layout restore");
    assert_eq!(rt_v1.hash().unwrap(), sim_v1.hash().unwrap());

    let pre_v2 = sim_v2.state_hash().unwrap();
    let err_drift = sim_v2.restore(&snap_v1).unwrap_err();
    assert_eq!(err_drift.code, "E-SNAPSHOT");
    assert!(err_drift.message.contains("schema mismatch"));
    assert_eq!(sim_v2.state_hash().unwrap(), pre_v2);

    let err_legacy = sim_v1.restore(b"SCRSNAP1legacy").unwrap_err();
    assert_eq!(err_legacy.code, "E-SNAPSHOT");
    assert!(err_legacy.message.contains("SCRSNAP1/SCRSNPT1"));

    let mut h = Fnv1a64::new();
    h.write_str("m8::core_snapshot_layout_id_hash");
    h.write_u64(sim_v1.schema_hash());
    h.write_u64(sim_v2.schema_hash());
    h.write_u64(sim_v1.world.schema_hash());
    h.write_u64(sim_v2.world.schema_hash());
    h.write_str(&sim_v1.layout_id());
    h.write_str(&sim_v2.layout_id());
    h.write_u64(sim_v1.world.info()[sim_v1.world.index_by_name("holder").unwrap()].schema_hash());
    h.write_u64(sim_v2.world.info()[sim_v2.world.index_by_name("holder").unwrap()].schema_hash());
    h.write_u64(rt_v1.state_hash().unwrap());
    h.finish()
}

/// Exercises Issue #286 controlled mid-route braking (`NavAgent::request_stop` /
/// `NavAgentStatus::Stopping`): unobstructed 30 Hz braking + `Sim::layout_id()`,
/// giant-obstacle `f64` rear-half-disk `project_stopping_steer` deflection,
/// `Stopping`-vs-`Moving` and two-`Stopping` (`factor = 0.5` & `1.0`, `avoidance_weight = 0.0`,
/// and final-tick `cap == 0.0`) avoidance, repath-starved mid-brake `set_target()` resume,
/// and mid-`Stopping` `Sim::try_snapshot()` / `Sim::restore()` bit-identical parity.
fn case_m8_nav_graceful_stop_hash() -> u64 {
    use scrim_nav::{
        NavAgent, NavAgentStatus, NavConfig, NavEvent, NavMesh, NavObstacle, NavTelemetry,
        PolyInput,
    };

    let build_flat = || {
        let verts = vec![
            Vec3::new(-12.0, 0.0, -12.0),
            Vec3::new(-12.0, 0.0, 12.0),
            Vec3::new(12.0, 0.0, 12.0),
            Vec3::new(12.0, 0.0, -12.0),
        ];
        NavMesh::from_polys(
            verts,
            &[PolyInput {
                verts: vec![0, 1, 2, 3],
                area_mask: 1,
                cost_mul: 1.0,
            }],
        )
        .expect("flat mesh")
    };
    let make_app = || {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        app
    };

    let mut h = Fnv1a64::new();
    h.write_str("m8::nav_graceful_stop_hash");

    // 1. Exact #286 unobstructed 30 Hz braking + layout_id + zero NavEvents.
    let app = make_app();
    let mut sim1 = app.build(&Config::default()).expect("sim1");
    sim1.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(build_flat());
    let e1 = sim1.world.spawn();
    sim1.world
        .insert(e1, Transform::from_translation(Vec3::new(-5.0, 0.0, 0.0)));
    let mut ag1 = NavAgent::new(0.4, 1.2).with_target(Vec3::new(5.0, 0.0, 0.0));
    ag1.max_accel = 2.4;
    sim1.world.insert(e1, ag1);
    sim1.steps(30).unwrap();
    let mut ev_cursor = 0u64;
    let _ = sim1
        .world
        .try_events::<NavEvent>()
        .unwrap()
        .read_from(&mut ev_cursor)
        .len();
    let x_before_stop = sim1
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(e1)
        .unwrap()
        .translation
        .x;
    let v_before_stop = sim1
        .world
        .try_column::<NavAgent>()
        .unwrap()
        .get(e1)
        .unwrap()
        .velocity
        .x;
    assert!(
        (v_before_stop - 1.2).abs() < 1e-4,
        "expected full cruise speed 1.2 m/s before request_stop, got {v_before_stop}"
    );
    sim1.world
        .try_column_mut::<NavAgent>()
        .unwrap()
        .get_mut(e1)
        .unwrap()
        .request_stop();
    let mut snap_mid: Option<Vec<u8>> = None;
    for tick in 1..=20 {
        sim1.step().unwrap();
        if tick == 7 {
            assert_eq!(
                sim1.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(e1)
                    .unwrap()
                    .status,
                NavAgentStatus::Stopping
            );
            snap_mid = Some(sim1.try_snapshot().expect("mid-stopping snapshot"));
        }
        h.write_u64(sim1.state_hash().unwrap());
    }
    let ag1_end = sim1
        .world
        .try_column::<NavAgent>()
        .unwrap()
        .get(e1)
        .unwrap()
        .clone();
    let x_after_stop = sim1
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(e1)
        .unwrap()
        .translation
        .x;
    assert_eq!(ag1_end.status, NavAgentStatus::Idle);
    assert_eq!(ag1_end.velocity, Vec3::ZERO);
    assert_eq!(ag1_end.max_speed, 1.2);
    assert!(
        ((x_after_stop - x_before_stop) - 0.28).abs() < 1e-3,
        "expected ~0.28 m discrete braking travel, got {}",
        x_after_stop - x_before_stop
    );
    assert_eq!(
        sim1.world
            .try_events::<NavEvent>()
            .unwrap()
            .read_from(&mut ev_cursor)
            .len(),
        0
    );

    // Mid-Stopping snapshot/restore bit-identical parity.
    let mut sim1_rt = app.build(&Config::default()).expect("sim1_rt");
    sim1_rt
        .restore(snap_mid.as_ref().expect("mid snapshot"))
        .expect("restore mid-stopping");
    sim1_rt.steps(13).unwrap();
    assert_eq!(sim1_rt.hash().unwrap(), sim1.hash().unwrap());
    h.write_u64(sim1.schema_hash());
    h.write_str(&sim1.layout_id());
    h.write_u64(sim1_rt.state_hash().unwrap());

    // 2. Giant behind-shoulder obstacle + lateral obstacle on 45-degree velocity with
    //    `integrate_transforms = false` so `f64` `project_stopping_steer` fires on every braking tick.
    let mut sim2 = app.build(&Config::default()).expect("sim2");
    sim2.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(build_flat());
    sim2.world
        .try_resource_mut::<NavConfig>()
        .unwrap()
        .integrate_transforms = false;
    let e2 = sim2.world.spawn();
    sim2.world
        .insert(e2, Transform::from_translation(Vec3::ZERO));
    let mut ag2 = NavAgent::new(0.4, 2.0);
    ag2.max_accel = 3.0;
    ag2.velocity = Vec3::new(1.0, 0.0, 1.0);
    ag2.request_stop();
    sim2.world.insert(e2, ag2);
    let giant_obs = sim2.world.spawn();
    sim2.world.insert(
        giant_obs,
        Transform::from_translation(Vec3::new(-10.0, 0.0, -10.0)),
    );
    sim2.world
        .insert(giant_obs, NavObstacle::cylinder(1000.0, 2.0));
    let side_obs = sim2.world.spawn();
    sim2.world.insert(
        side_obs,
        Transform::from_translation(Vec3::new(-0.4, 0.0, 0.4)),
    );
    sim2.world.insert(side_obs, NavObstacle::cylinder(0.5, 2.0));
    let mut prev_s = (2.0_f32).sqrt();
    for tick in 1..=25 {
        sim2.step().unwrap();
        let cur = sim2
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e2)
            .unwrap()
            .clone();
        let s = (cur.velocity.x * cur.velocity.x + cur.velocity.z * cur.velocity.z).sqrt();
        if tick == 1 {
            assert_ne!(
                cur.velocity.x, cur.velocity.z,
                "tick 1 must deflect laterally via non-zero project_stopping_steer, got {:?}",
                cur.velocity
            );
        }
        if prev_s > 0.0 {
            assert!(
                s < prev_s,
                "tick {tick}: giant-obstacle braking speed must strictly decrease (prev={prev_s}, cur={s})"
            );
        } else {
            assert_eq!(s, 0.0);
        }
        prev_s = s;
        h.write_u64(sim2.state_hash().unwrap());
    }
    assert_eq!(
        sim2.world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e2)
            .unwrap()
            .status,
        NavAgentStatus::Idle
    );

    // 3. Multi-agent braking crowd: Stopping vs Moving, head-on two-Stopping (factor = 0.5),
    //    same-direction overtaking two-Stopping (factor = 1.0), avoidance_weight = 0.0, and cap == 0.
    let mut sim3 = app.build(&Config::default()).expect("sim3");
    sim3.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(build_flat());
    let spawn_agent = |sim: &mut scrim_core::Sim,
                       pos: Vec3,
                       vel: Vec3,
                       max_speed: f32,
                       max_accel: f32,
                       weight: f32,
                       target: Option<Vec3>| {
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(pos));
        let mut ag = NavAgent::new(0.4, max_speed);
        ag.max_accel = max_accel;
        ag.avoidance_weight = weight;
        ag.velocity = vel;
        if let Some(t) = target {
            ag.set_target(t);
        } else {
            ag.request_stop();
        }
        sim.world.insert(e, ag);
        e
    };
    let s_head_a = spawn_agent(
        &mut sim3,
        Vec3::new(-0.9, 0.0, -3.0),
        Vec3::new(1.8, 0.0, 0.0),
        2.0,
        2.0,
        1.0,
        None,
    );
    let s_head_b = spawn_agent(
        &mut sim3,
        Vec3::new(0.9, 0.0, -3.0),
        Vec3::new(-1.8, 0.0, 0.0),
        2.0,
        2.0,
        0.0,
        None,
    );
    let s_over_trail = spawn_agent(
        &mut sim3,
        Vec3::new(-1.3, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        2.0,
        2.0,
        1.0,
        None,
    );
    let s_over_lead = spawn_agent(
        &mut sim3,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        2.0,
        10.0,
        1.0,
        None,
    );
    let s_mov = spawn_agent(
        &mut sim3,
        Vec3::new(1.4, 0.0, 3.0),
        Vec3::new(-1.5, 0.0, 0.0),
        1.5,
        12.0,
        1.0,
        Some(Vec3::new(-3.5, 0.0, 3.0)),
    );
    let s_cap0 = spawn_agent(
        &mut sim3,
        Vec3::new(-0.4, 0.0, 3.0),
        Vec3::new(0.05, 0.0, 0.0),
        2.0,
        2.4,
        1.0,
        None,
    );
    for _ in 0..180 {
        sim3.step().unwrap();
        h.write_u64(sim3.state_hash().unwrap());
    }
    let agents3 = sim3.world.try_column::<NavAgent>().unwrap();
    for e in [s_head_a, s_head_b, s_over_trail, s_over_lead, s_cap0] {
        assert_eq!(agents3.get(e).unwrap().status, NavAgentStatus::Idle);
    }
    assert_eq!(agents3.get(s_mov).unwrap().status, NavAgentStatus::Arrived);
    let tel3 = sim3.world.try_resource::<NavTelemetry>().unwrap();
    assert!(
        tel3.peak_agent_overlap <= 1e-3,
        "crowd braking peak overlap too large: {}",
        tel3.peak_agent_overlap
    );

    // 4. Repath-starved mid-brake `set_target()` resume (`max_repaths_per_tick = 1`):
    //    reset `repath_cursor = 0` so `e_low` consumes tick 2's sole repath slot while
    //    `e_hi` remains `Stopping` and keeps braking smoothly until tick 3 opens a slot.
    let mut sim4 = app.build(&Config::default()).expect("sim4");
    sim4.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(build_flat());
    sim4.world
        .try_resource_mut::<NavConfig>()
        .unwrap()
        .max_repaths_per_tick = 1;
    let e_low = spawn_agent(
        &mut sim4,
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::ZERO,
        1.5,
        4.0,
        1.0,
        Some(Vec3::new(4.0, 0.0, 4.0)),
    );
    let e_hi = spawn_agent(
        &mut sim4,
        Vec3::new(-4.0, 0.0, -4.0),
        Vec3::new(1.5, 0.0, 0.0),
        1.5,
        2.4,
        1.0,
        None,
    );
    sim4.step().unwrap();
    let v_hi_tick1 = sim4
        .world
        .try_column::<NavAgent>()
        .unwrap()
        .get(e_hi)
        .unwrap()
        .velocity
        .x;
    sim4.world
        .try_resource_mut::<NavTelemetry>()
        .unwrap()
        .repath_cursor = 0;
    sim4.world
        .try_column_mut::<NavAgent>()
        .unwrap()
        .get_mut(e_low)
        .unwrap()
        .set_target(Vec3::new(-4.0, 0.0, 4.0));
    sim4.world
        .try_column_mut::<NavAgent>()
        .unwrap()
        .get_mut(e_hi)
        .unwrap()
        .set_target(Vec3::new(4.0, 0.0, -4.0));
    // Tick 2: e_low takes the 1 repath slot; e_hi must stay Stopping and brake further.
    sim4.step().unwrap();
    h.write_u64(sim4.state_hash().unwrap());
    {
        let a4 = sim4.world.try_column::<NavAgent>().unwrap();
        let low = a4.get(e_low).unwrap();
        let hi = a4.get(e_hi).unwrap();
        assert_eq!(low.status, NavAgentStatus::Moving);
        assert_eq!(hi.status, NavAgentStatus::Stopping);
        assert!(
            hi.velocity.x < v_hi_tick1,
            "repath-starved Stopping agent must keep braking on tick 2 ({} vs {v_hi_tick1})",
            hi.velocity.x
        );
    }
    // Tick 3: e_hi receives its repath slot and transitions to Moving.
    sim4.step().unwrap();
    h.write_u64(sim4.state_hash().unwrap());
    assert_eq!(
        sim4.world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_hi)
            .unwrap()
            .status,
        NavAgentStatus::Moving
    );
    for _ in 0..220 {
        sim4.step().unwrap();
        h.write_u64(sim4.state_hash().unwrap());
    }
    let agents4 = sim4.world.try_column::<NavAgent>().unwrap();
    assert_eq!(agents4.get(e_low).unwrap().status, NavAgentStatus::Arrived);
    assert_eq!(agents4.get(e_hi).unwrap().status, NavAgentStatus::Arrived);

    h.finish()
}

/// Cross-architecture determinism golden for exact `f64` zero-trig cylinder tangent detour corners
/// (#293): covers 30 Hz periodic `2.0 s` replanning around a fixed cylinder with `back == 0.0` and
/// mid-shoulder snapshot/restore parity, direct shoulder & exact grazing rim queries, wall-blocked
/// `>180°`/`>270°` far-wraps, and large-coordinate (`10_000 m`) grazing rim queries.
fn case_m8_nav_cylinder_tangent_repath_hash() -> u64 {
    use scrim_math::glam::Quat;
    use scrim_nav::{
        NavAgent, NavAgentStatus, NavMesh, NavObstacle, ObstacleFootprint, ObstacleShape,
        PathQuery, PathStatus, PolyInput, find_path,
    };

    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let quad_mesh = NavMesh::from_polys(
        vec![p(-12.0, -8.0), p(-12.0, 8.0), p(12.0, 8.0), p(12.0, -8.0)],
        &[PolyInput {
            verts: vec![0, 1, 2, 3],
            area_mask: 1,
            cost_mul: 1.0,
        }],
    )
    .expect("quad mesh");

    let mut h = Fnv1a64::new();
    h.write_str("m8::nav_cylinder_tangent_repath_hash");

    // 1. Exact #293 30 Hz periodic `repath_interval = 2.0 s` repro + mid-shoulder snapshot parity.
    let mut app = App::new();
    app.tick_hz = 30;
    app.plugin(&scrim_nav::PLUGIN);
    let mut sim = app.build(&Config::default()).expect("sim");
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(quad_mesh.clone());
    let obs_e = sim.world.spawn();
    sim.world
        .insert(obs_e, Transform::from_translation(Vec3::ZERO));
    sim.world.insert(obs_e, NavObstacle::cylinder(2.0, 1.5));
    let ag_e = sim.world.spawn();
    let mut ag = NavAgent::new(0.35, 4.0).with_target(p(9.0, 0.0));
    ag.max_accel = 8.0;
    ag.repath_interval = 2.0;
    sim.world
        .insert(ag_e, Transform::from_translation(p(-9.0, 0.0)));
    sim.world.insert(ag_e, ag);

    let mut prev_x = -9.0_f32;
    let mut back = 0.0_f32;
    let mut min_d = f32::INFINITY;
    let mut arrived_tick = None;
    let mut snap_mid: Option<Vec<u8>> = None;
    for tick in 1..=200_u32 {
        sim.step().unwrap();
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(ag_e)
            .unwrap()
            .translation;
        let cur = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(ag_e)
            .unwrap()
            .clone();
        if prev_x > pos.x {
            back += prev_x - pos.x;
        }
        prev_x = pos.x;
        let d = (pos.x * pos.x + pos.z * pos.z).sqrt();
        if d < min_d {
            min_d = d;
        }
        h.write_u64(sim.state_hash().unwrap());
        if tick == 90 {
            snap_mid = Some(sim.try_snapshot().expect("mid-shoulder snapshot"));
        }
        if cur.status == NavAgentStatus::Arrived {
            arrived_tick = Some(tick);
            break;
        }
    }
    let ticks = arrived_tick.expect("agent must arrive within 200 ticks");
    assert_eq!(back, 0.0, "expected zero backwards travel, got {back}");
    assert!(
        (91..=165).contains(&ticks),
        "expected timely arrival in 91..=165 ticks, got {ticks}"
    );
    assert!(min_d >= 2.35 - 1e-4, "clearance violated: {min_d}");
    h.write_u32(ticks);

    // Mid-shoulder snapshot/restore parity across periodic replan ticks.
    let mut sim_rt = app.build(&Config::default()).expect("sim_rt");
    sim_rt
        .restore(snap_mid.as_ref().expect("mid snapshot"))
        .expect("restore mid-shoulder");
    sim_rt.steps((ticks - 90) as u64).unwrap();
    assert_eq!(sim_rt.hash().unwrap(), sim.hash().unwrap());
    h.write_u64(sim_rt.state_hash().unwrap());

    // 2. Direct shoulder & exact grazing rim queries (including exact dyadic r = 2.5).
    let cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.0, 1.5, 2.0),
        true,
    );
    let r_rim = 2.35_f32.next_up();
    let pq = PathQuery {
        agent_radius: 0.35,
        obstacles: std::slice::from_ref(&cyl),
        ..Default::default()
    };
    for start in [p(-0.15, 2.38), p(-0.15, -2.38), p(0.0, r_rim)] {
        let r = find_path(&quad_mesh, start, p(9.0, 0.0), &pq).expect("shoulder path");
        assert_eq!(r.status, PathStatus::Complete);
        assert!(r.waypoints.len() >= 2);
        assert!(r.waypoints[1].x > start.x);
        h.write_u64(r.waypoints.len() as u64);
        for &w in &r.waypoints {
            h.write_vec3(w);
        }
    }
    let pq_dyadic = PathQuery {
        agent_radius: 0.5,
        obstacles: std::slice::from_ref(&cyl),
        ..Default::default()
    };
    let r_dy = find_path(&quad_mesh, p(0.0, 2.5), p(9.0, 0.0), &pq_dyadic).expect("dyadic rim");
    assert_eq!(r_dy.status, PathStatus::Complete);
    assert!(r_dy.waypoints.len() >= 2);
    assert!(r_dy.waypoints[1].x > 0.0);
    h.write_u64(r_dy.waypoints.len() as u64);
    for &w in &r_dy.waypoints {
        h.write_vec3(w);
    }

    // 3. Wall-blocked >180° and >270° far-wraps around the north-sealed cylinder.
    let wall_north = ObstacleFootprint::from_pose(
        Vec3::new(0.6, 0.0, 5.2),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.3, 1.5, 3.0),
        true,
    );
    let obs_pair = [cyl, wall_north];
    let pq_wrap = PathQuery {
        agent_radius: 0.35,
        obstacles: &obs_pair,
        ..Default::default()
    };
    for (start, goal) in [(p(-0.15, 2.38), p(9.0, 0.0)), (p(-0.8, 2.25), p(1.6, 1.80))] {
        let rw = find_path(&quad_mesh, start, goal, &pq_wrap).expect("far wrap");
        assert_eq!(rw.status, PathStatus::Complete);
        assert!(rw.waypoints.iter().any(|w| w.z < -2.35));
        h.write_u64(rw.waypoints.len() as u64);
        for &w in &rw.waypoints {
            h.write_vec3(w);
        }
    }

    // 4. Large-coordinate (`10_000 m`) grazing-rim shoulder query.
    let base_x = 10_000.0_f32;
    let base_z = -10_000.0_f32;
    let big_mesh = NavMesh::from_polys(
        vec![
            p(base_x - 12.0, base_z - 8.0),
            p(base_x - 12.0, base_z + 8.0),
            p(base_x + 12.0, base_z + 8.0),
            p(base_x + 12.0, base_z - 8.0),
        ],
        &[PolyInput {
            verts: vec![0, 1, 2, 3],
            area_mask: 1,
            cost_mul: 1.0,
        }],
    )
    .expect("big mesh");
    let big_cyl = ObstacleFootprint::from_pose(
        p(base_x, base_z),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.0, 1.5, 2.0),
        true,
    );
    let mut big_z = base_z + 2.35;
    while big_cyl.push_out_xz(p(base_x, big_z), 0.35).is_some() {
        big_z = big_z.next_up();
    }
    let r_big = find_path(
        &big_mesh,
        p(base_x, big_z),
        p(base_x + 9.0, base_z),
        &PathQuery {
            agent_radius: 0.35,
            obstacles: std::slice::from_ref(&big_cyl),
            ..Default::default()
        },
    )
    .expect("big rim");
    assert_eq!(r_big.status, PathStatus::Complete);
    assert!(r_big.waypoints.len() >= 2);
    assert!(r_big.waypoints[1].x > base_x);
    h.write_u64(r_big.waypoints.len() as u64);
    for &w in &r_big.waypoints {
        h.write_vec3(w);
    }

    h.finish()
}

fn case_m8_render_ir_custom_mesh_budget_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        CustomMeshBudget, CustomMeshTrim, Frame, Instance, LightmapUvData,
        MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES, MAX_CUSTOM_MESHES, Material, MeshData, PreparedMesh,
        Primitive, SkinInfluence, SkinInfluenceData, Vertex,
    };
    assert_eq!(MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES, 16);

    let mut h = Fnv1a64::new();
    h.write_str("m8::render_ir_custom_mesh_budget_hash");

    let tri = MeshData {
        vertices: [Vec3::ZERO, Vec3::X, Vec3::Y]
            .into_iter()
            .map(|p| Vertex::new(p.to_array(), [0.0, 0.0, 1.0], [0.0, 0.0]))
            .collect(),
        indices: vec![0, 1, 2],
    };
    let tri_pm = PreparedMesh::new(tri.clone()).expect("prepared tri");
    let skin = SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 3]).expect("skin3");
    let lm = LightmapUvData::new([[0.0, 0.0]; 3]).expect("lm3");

    // 1. Exact #297 over-cap reproduction: 1,025 prepared meshes + 1 used + unused streams.
    let mut repro = Frame::default();
    for i in 0..=MAX_CUSTOM_MESHES {
        repro.prepared_meshes.insert(i.to_string(), tri_pm.clone());
    }
    repro.instances.push(Instance::new(
        1,
        "used",
        Primitive::Custom("0".into()),
        Vec3::ZERO,
        Material::matte(1.0, 1.0, 1.0, 1.0),
    ));
    repro.skin_influences.insert("1".into(), skin.clone());
    repro.lightmap_uvs.insert("2".into(), lm.clone());

    let b_before = repro.custom_mesh_budget();
    assert_eq!(b_before.registered_prepared, MAX_CUSTOM_MESHES + 1);
    assert_eq!(b_before.referenced, 1);
    assert_eq!(b_before.unused_total, MAX_CUSTOM_MESHES);
    assert!(!b_before.is_within_limits());
    let cap_err = repro.validate().unwrap_err();
    assert!(cap_err.message.contains("1 referenced, 1024 unused"));
    h.write_str(&serde_json::to_string(&b_before).expect("budget json"));

    let trim = repro.retain_referenced_custom_meshes();
    assert_eq!(
        trim,
        CustomMeshTrim {
            custom_meshes: 0,
            prepared_meshes: MAX_CUSTOM_MESHES,
            skin_influences: 1,
            lightmap_uvs: 1,
        }
    );
    assert_eq!(
        repro.retain_referenced_custom_meshes(),
        CustomMeshTrim::default()
    );
    let repro_ir = repro.ir_hash().expect("trimmed repro ir_hash");
    h.write_str(&serde_json::to_string(&trim).expect("trim json"));
    h.write_str(&repro_ir);

    // 2. Mixed raw + prepared + offscreen caster + retained streams + duplicate/missing telemetry.
    let mut mixed = Frame::default();
    mixed.custom_meshes.insert("raw_a".into(), tri.clone());
    mixed.custom_meshes.insert("raw_drop".into(), tri.clone());
    mixed.custom_meshes.insert("dup_drop".into(), tri.clone());
    mixed
        .prepared_meshes
        .insert("dup_drop".into(), tri_pm.clone());
    mixed
        .prepared_meshes
        .insert("prep_a".into(), tri_pm.clone());
    mixed
        .prepared_meshes
        .insert("caster_b".into(), tri_pm.clone());
    mixed.skin_influences.insert("raw_a".into(), skin.clone());
    mixed.skin_influences.insert("raw_drop".into(), skin);
    mixed.lightmap_uvs.insert("prep_a".into(), lm.clone());
    mixed.lightmap_uvs.insert("orphan_lm".into(), lm);
    mixed.instances.push(Instance::new(
        10,
        "a1",
        Primitive::Custom("raw_a".into()),
        Vec3::ZERO,
        Material::default(),
    ));
    mixed.instances.push(Instance::new(
        11,
        "a2",
        Primitive::Custom("raw_a".into()),
        Vec3::X,
        Material::default(),
    ));
    mixed.instances.push(Instance::new(
        12,
        "p1",
        Primitive::Custom("prep_a".into()),
        Vec3::Y,
        Material::default(),
    ));
    mixed.instances.push(Instance::new(
        13,
        "offscreen_caster",
        Primitive::Custom("caster_b".into()),
        Vec3::new(0.0, 2.0, 150.0),
        Material::default(),
    ));

    let mb: CustomMeshBudget = mixed.custom_mesh_budget();
    assert_eq!(mb.duplicate_count, 1);
    assert_eq!(mb.orphan_lightmap_uv_count, 1);
    let mt = mixed.retain_referenced_custom_meshes();
    assert_eq!(
        mt,
        CustomMeshTrim {
            custom_meshes: 2,
            prepared_meshes: 1,
            skin_influences: 1,
            lightmap_uvs: 1,
        }
    );
    let mixed_ir = mixed.ir_hash().expect("trimmed mixed ir_hash");
    assert!(mixed.custom_mesh_budget().is_within_limits());
    h.write_str(&serde_json::to_string(&mb).expect("mixed budget json"));
    h.write_str(&serde_json::to_string(&mt).expect("mixed trim json"));
    h.write_str(&mixed_ir);

    // 3. Dangling + duplicate referenced names stay rejected after trim.
    let mut strict = Frame::default();
    strict.custom_meshes.insert("ambig".into(), tri);
    strict.prepared_meshes.insert("ambig".into(), tri_pm);
    strict.instances.push(Instance::new(
        1,
        "ambig",
        Primitive::Custom("ambig".into()),
        Vec3::ZERO,
        Material::default(),
    ));
    strict.instances.push(Instance::new(
        2,
        "ghost",
        Primitive::Custom("ghost".into()),
        Vec3::X,
        Material::default(),
    ));
    assert!(strict.retain_referenced_custom_meshes().is_empty());
    let sb = strict.custom_mesh_budget();
    assert_eq!(sb.duplicate_count, 1);
    assert_eq!(sb.missing_count, 1);
    assert!(strict.validate().is_err());
    h.write_str(&serde_json::to_string(&sb).expect("strict budget json"));

    h.finish()
}

/// Cross-architecture determinism golden for opt-in Beer–Lambert transmission depth absorption
/// (#298): covers gated `ir_hash` preservation when `attenuation_distance == None`, active &
/// inactive `Some(distance)` canonical hashing, serde omission & legacy-JSON compatibility,
/// exact `[MIN, MAX]` bounds, `-0.0`/non-finite/out-of-range `E-RENDER` rejection, and
/// `SurfaceShader` internal symbol reservation (`RefractionSample`, `eval_beer_lambert*`).
fn case_m8_render_ir_transmission_absorption_hash() -> u64 {
    use scrim_core::glam::Vec3;
    use scrim_render::{
        Frame, Instance, MAX_TRANSMISSION_ATTENUATION_DISTANCE,
        MIN_TRANSMISSION_ATTENUATION_DISTANCE, Material, PostFxConfig, Primitive,
        SurfaceShaderData, TonemapMode, TransmissionConfig,
    };

    let mut h = Fnv1a64::new();
    h.write_str("m8-transmission-absorption-v1");

    let mut base = Frame {
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    base.instances.push(Instance::new(
        1,
        "submerged_card",
        Primitive::cube(4.0, 4.0, 0.01),
        Vec3::new(0.0, 0.0, -2.0),
        Material::emissive(1.0, 1.0, 1.0, 1.0),
    ));
    let mut water_mat = Material::matte(0.0, 0.0, 0.0, 0.09).with_transmission(
        TransmissionConfig::new(0.86, 1.333, 0.04).with_attenuation_color([0.19, 0.54, 0.87]),
    );
    water_mat.albedo[3] = 0.34;
    base.instances.push(
        Instance::new(
            2,
            "water_sheet",
            Primitive::cube(1.5, 1.0, 0.01),
            Vec3::ZERO,
            water_mat,
        )
        .with_cast_shadow(false),
    );

    // 1. Constant-tint baseline (`attenuation_distance = None`) omits the wire field and matches
    //    clearing `attenuation_distance` back to `None`.
    let h_const = base.ir_hash().unwrap();
    let wire_const = serde_json::to_string(&base).unwrap();
    assert!(!wire_const.contains("attenuation_distance"));
    h.write_str(&h_const);

    // 2. Opt-in `attenuation_distance = Some(d)` changes `ir_hash`, survives JSON round-trip,
    //    and differentiates distinct distances & exact boundary constants.
    let mut prev_h = h_const.clone();
    for dist in [
        MIN_TRANSMISSION_ATTENUATION_DISTANCE,
        0.5_f32,
        2.0,
        MAX_TRANSMISSION_ATTENUATION_DISTANCE,
    ] {
        let mut f = base.clone();
        f.instances[1].material.transmission = f.instances[1]
            .material
            .transmission
            .with_attenuation_distance(dist);
        let hd = f.ir_hash().unwrap();
        assert_ne!(hd, h_const);
        assert_ne!(hd, prev_h);
        let json = serde_json::to_string(&f).unwrap();
        assert!(json.contains("attenuation_distance"));
        let rt: Frame = serde_json::from_str(&json).unwrap();
        assert_eq!(rt.ir_hash().unwrap(), hd);
        h.write_f32(dist);
        h.write_str(&hd);
        prev_h = hd;
    }

    // Clearing back to None restores exact constant-tint hash.
    let mut cleared = base.clone();
    cleared.instances[1].material.transmission = cleared.instances[1]
        .material
        .transmission
        .with_attenuation_distance(2.0);
    cleared.instances[1]
        .material
        .transmission
        .attenuation_distance = None;
    assert_eq!(cleared.ir_hash().unwrap(), h_const);

    // 3. Inactive (`factor = 0.0`) with valid `attenuation_distance` hashes distinctly from DEFAULT
    //    yet still rejects invalid distances in `Frame::validate()`.
    let mut inactive = base.clone();
    inactive.instances[1].material.transmission = TransmissionConfig::DEFAULT;
    let h_default = inactive.ir_hash().unwrap();
    inactive.instances[1].material.transmission =
        TransmissionConfig::DEFAULT.with_attenuation_distance(2.0);
    let h_inactive_dist = inactive.ir_hash().unwrap();
    assert_ne!(h_inactive_dist, h_default);
    h.write_str(&h_default);
    h.write_str(&h_inactive_dist);

    // 4. Deterministic negative `E-RENDER` validation across active & inactive factor.
    let mut rejects = 0u32;
    for factor in [0.86_f32, 0.0] {
        for bad_dist in [
            0.0_f32,
            -0.0,
            -1.5,
            MIN_TRANSMISSION_ATTENUATION_DISTANCE * 0.5,
            MAX_TRANSMISSION_ATTENUATION_DISTANCE + 0.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let mut bad = base.clone();
            bad.instances[1].material.transmission = TransmissionConfig::new(factor, 1.333, 0.04)
                .with_attenuation_color([0.19, 0.54, 0.87])
                .with_attenuation_distance(bad_dist);
            let err = bad.validate().unwrap_err();
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("attenuation_distance"));
            rejects += 1;
        }
    }
    h.write_u32(rejects);

    // 5. Reserved WGSL Beer-Lambert helper symbols rejected at preflight.
    let mut reserved_rejects = 0u32;
    for sym in [
        "RefractionSample",
        "eval_beer_lambert_channel",
        "eval_beer_lambert",
    ] {
        let src = format!(
            "fn {sym}() -> f32 {{ return 0.0; }}\nfn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ return surface_output_from_input(in); }}"
        );
        let err = SurfaceShaderData::new(src).unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        reserved_rejects += 1;
    }
    h.write_u32(reserved_rejects);

    h.finish()
}

/// Cross-architecture determinism golden for read-only `MotionAnalyzer::measure_joint_angles`
/// (#295): covers `BoneParent` & `FlexionPlane` (`flip_normal` false/true), `neutral_offset`,
/// `EffectorOverride`, bit-exact parity with `analyze_joint_angles`, in-range pose-conditioned
/// coupled bounds, all 3 `AmbiguousReason` variants, quaternion double-cover invariance,
/// exact `+180°` / near-half-turn seams, empty inputs, and `E-ANIM` validation parity.
fn case_m8_anim_joint_angle_measurements_hash() -> u64 {
    use scrim_anim::{
        AmbiguousReason, EffectorOverride, JointAngleLimit, JointAngleMeasurementReport,
        JointFrame, JointReference, MotionAnalyzer, MotionFrame, Trs,
    };
    use scrim_math::glam::Quat;

    let mut h = Fnv1a64::new();
    h.write_str("m8-anim-joint-angle-measurements-v1");

    let base_frame = || {
        let mut model_bones = vec![Trs::IDENTITY; 3];
        model_bones[0].translation = Vec3::Y * 0.3;
        model_bones[2].translation = Vec3::Z * 0.26;
        MotionFrame {
            dt: 1.0 / 60.0,
            body_pos: Vec3::ZERO,
            body_rot: Quat::IDENTITY,
            model_bones,
            local_bones: None,
        }
    };
    let l_parent = JointAngleLimit {
        reference: JointReference::BoneParent {
            parent: 1,
            child: 2,
        },
        frame: JointFrame {
            long_axis: Vec3::Z,
            flex_axis: Vec3::X,
            lateral_axis: Vec3::Y,
        },
        neutral_offset: Quat::IDENTITY,
        twist_deg: [-45.0, 45.0],
        flex_deg: [-18.0, 32.0],
        lateral_deg: [-20.0, 20.0],
        twist_singularity_eps: 1e-5,
    };
    let l_offset = JointAngleLimit {
        neutral_offset: quat_from_rotation_y(0.47),
        ..l_parent
    };
    let l_plane = JointAngleLimit {
        reference: JointReference::FlexionPlane {
            proximal: 0,
            mid: 1,
            distal: 2,
            child: 2,
            min_bend_deg: 5.0,
            flip_normal: false,
        },
        frame: JointFrame {
            long_axis: Vec3::Z,
            flex_axis: Vec3::Y,
            lateral_axis: Vec3::NEG_X,
        },
        ..l_parent
    };
    let l_plane_flip = JointAngleLimit {
        reference: JointReference::FlexionPlane {
            proximal: 0,
            mid: 1,
            distal: 2,
            child: 2,
            min_bend_deg: 5.0,
            flip_normal: true,
        },
        ..l_plane
    };
    let limits = [l_parent, l_offset, l_plane, l_plane_flip];

    // 1. Multi-frame recording covering in-range, violating, collinear, degenerate, half-turn,
    //    near-half-turn, and override samples.
    let mut f0 = base_frame();
    f0.model_bones[2].rotation = quat_mul(
        quat_from_rotation_z(28.0_f32.to_radians()),
        quat_from_rotation_x(90.0_f32.to_radians()),
    );
    let mut f1 = base_frame();
    f1.model_bones[1].rotation = quat_from_rotation_x(0.29);
    f1.model_bones[2].rotation = quat_mul(
        quat_mul(f1.model_bones[1].rotation, l_offset.neutral_offset),
        quat_mul(
            quat_from_rotation_z(90.0_f32.to_radians()),
            quat_from_rotation_x(40.0_f32.to_radians()),
        ),
    );
    let mut f2 = base_frame();
    f2.model_bones[0].translation = Vec3::NEG_Z; // CollinearFlexionPlane
    f2.model_bones[2].rotation = Quat::from_xyzw(0.0, 0.0, -1.0, 1e-8); // near -180°
    let mut f3 = base_frame();
    f3.model_bones[1].translation = f3.model_bones[2].translation; // DegenerateLink
    f3.model_bones[2].rotation = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0); // TwistSingularity on l_parent
    let mut f4 = base_frame();
    f4.model_bones[2].rotation = Quat::from_xyzw(0.0, 0.0, -1.0, -0.0); // exact +180° half turn

    let frames = [f0, f1, f2, f3, f4];
    let ov = EffectorOverride {
        limit_index: 0,
        rotation_model: quat_mul(
            quat_from_rotation_z(-22.0_f32.to_radians()),
            quat_from_rotation_y(14.0_f32.to_radians()),
        ),
    };
    let overrides: [&[EffectorOverride]; 5] = [&[ov], &[], &[], &[], &[]];

    let analyzed = MotionAnalyzer::analyze_joint_angles(&frames, &limits, &overrides).unwrap();
    let measured = MotionAnalyzer::measure_joint_angles(&frames, &limits, &overrides).unwrap();
    assert_eq!(measured.total_frames, analyzed.total_frames);
    assert_eq!(measured.skipped_frames, analyzed.skipped_frames);
    assert_eq!(measured.valid_samples, analyzed.valid_samples);
    assert_eq!(measured.ambiguous_samples, analyzed.ambiguous_samples);
    assert_eq!(measured.ambiguous, analyzed.ambiguous);
    assert_eq!(measured.samples.len(), measured.valid_samples);
    assert_eq!(
        measured.valid_samples + measured.ambiguous_samples,
        frames.len() * limits.len()
    );
    for v in &analyzed.violations {
        let s = measured
            .samples
            .iter()
            .find(|s| s.frame_index == v.frame_index && s.limit_index == v.limit_index)
            .unwrap();
        assert_eq!(s.axis_deg(v.axis).to_bits(), v.measured_deg.to_bits());
    }

    // Double-cover `-q` invariance on poses & overrides.
    let mut frames_neg = frames.clone();
    frames_neg[1].model_bones[1].rotation = -frames_neg[1].model_bones[1].rotation;
    frames_neg[1].model_bones[2].rotation = -frames_neg[1].model_bones[2].rotation;
    let ov_neg = EffectorOverride {
        rotation_model: -ov.rotation_model,
        ..ov
    };
    let measured_neg = MotionAnalyzer::measure_joint_angles(
        &frames_neg,
        &limits,
        &[&[ov_neg], &[], &[], &[], &[]],
    )
    .unwrap();
    assert_eq!(measured, measured_neg);
    for (a, b) in measured.samples.iter().zip(&measured_neg.samples) {
        assert_eq!(a.twist_deg.to_bits(), b.twist_deg.to_bits());
        assert_eq!(a.flex_deg.to_bits(), b.flex_deg.to_bits());
        assert_eq!(a.lateral_deg.to_bits(), b.lateral_deg.to_bits());
    }

    h.write_u64(measured.total_frames as u64);
    h.write_u64(measured.skipped_frames as u64);
    h.write_u64(measured.valid_samples as u64);
    h.write_u64(measured.ambiguous_samples as u64);
    for s in &measured.samples {
        h.write_u64(s.frame_index as u64);
        h.write_u64(s.limit_index as u64);
        h.write_u64(s.joint as u64);
        h.write_u32(s.twist_deg.to_bits());
        h.write_u32(s.flex_deg.to_bits());
        h.write_u32(s.lateral_deg.to_bits());
    }
    for a in &measured.ambiguous {
        h.write_u64(a.frame_index as u64);
        h.write_u64(a.limit_index as u64);
        h.write_u64(a.joint as u64);
        h.write_u8(match a.reason {
            AmbiguousReason::DegenerateLink => 1,
            AmbiguousReason::CollinearFlexionPlane => 2,
            AmbiguousReason::TwistSingularity => 3,
        });
    }

    // 2. Pose-conditioned coupled-bound observability on in-range box poses + mixed measurable /
    //    skipped frames (`0 < skipped_frames < total_frames`) + empty inputs + validation parity.
    let knee_box = JointAngleLimit {
        twist_deg: [-35.0, 35.0],
        flex_deg: [0.0, 135.0],
        lateral_deg: [-10.0, 10.0],
        ..l_parent
    };
    let mut f_locked_knee = base_frame();
    f_locked_knee.model_bones[2].rotation = quat_mul(
        quat_from_rotation_z(28.0_f32.to_radians()),
        quat_from_rotation_x(5.0_f32.to_radians()),
    );
    assert!(
        MotionAnalyzer::analyze_joint_angles(&frames[..1], &[knee_box], &[])
            .unwrap()
            .violations
            .is_empty()
    );
    assert!(
        MotionAnalyzer::analyze_joint_angles(
            std::slice::from_ref(&f_locked_knee),
            &[knee_box],
            &[]
        )
        .unwrap()
        .violations
        .is_empty()
    );
    let max_tibial_twist =
        |flex_deg: f32| 5.0 + 30.0 * scrim_math::dmath::clamp(flex_deg / 90.0, 0.0, 1.0);
    let s_flexed = MotionAnalyzer::measure_joint_angles(&frames[..1], &[knee_box], &[])
        .unwrap()
        .samples[0];
    let s_locked = MotionAnalyzer::measure_joint_angles(
        std::slice::from_ref(&f_locked_knee),
        &[knee_box],
        &[],
    )
    .unwrap()
    .samples[0];
    assert!(s_flexed.twist_deg.abs() <= max_tibial_twist(s_flexed.flex_deg));
    assert!(s_locked.twist_deg.abs() > max_tibial_twist(s_locked.flex_deg));

    let mixed_frames = [base_frame(), frames[3].clone(), base_frame()];
    let mixed_a = MotionAnalyzer::analyze_joint_angles(&mixed_frames, &[l_parent], &[]).unwrap();
    let mixed_m = MotionAnalyzer::measure_joint_angles(&mixed_frames, &[l_parent], &[]).unwrap();
    assert_eq!(
        (
            mixed_m.total_frames,
            mixed_m.skipped_frames,
            mixed_m.valid_samples,
            mixed_m.ambiguous_samples,
        ),
        (3, 1, 2, 1)
    );
    assert_eq!(mixed_m.skipped_frames, mixed_a.skipped_frames);
    assert_eq!(mixed_m.ambiguous, mixed_a.ambiguous);

    assert_eq!(
        MotionAnalyzer::measure_joint_angles(&[], &limits, &[]).unwrap(),
        JointAngleMeasurementReport::default()
    );
    let empty_limits = MotionAnalyzer::measure_joint_angles(&frames[..2], &[], &[]).unwrap();
    assert_eq!(empty_limits.skipped_frames, 2);
    let mut bad_l = l_parent;
    bad_l.twist_deg = [10.0, -10.0];
    let err_a = MotionAnalyzer::analyze_joint_angles(&frames[..1], &[bad_l], &[]).unwrap_err();
    let err = MotionAnalyzer::measure_joint_angles(&frames[..1], &[bad_l], &[]).unwrap_err();
    assert_eq!(err.code, "E-ANIM");
    assert_eq!(err.code, err_a.code);
    assert_eq!(err.message, err_a.message);
    h.write_str(err.code);

    h.finish()
}

/// Deterministic M8 regression digest for `scrim-nav` walkable-LOS intermediate corner guarding
/// and corridor-side clearance steering (#311): exercises the exact Issue #311 pinched dead-end
/// spur repro (periodic + disabled replanning, rotated polygon winding, spur at polygon index 0,
/// direct pinched-vertex spawn), asserts zero spur intrusion and `Arrived` completion, and
/// verifies bit-exact mid-corner tick-85 `Sim::try_snapshot()` / `restore()` parity.
fn case_m8_nav_pinched_corner_clearance_hash() -> u64 {
    use scrim_nav::{NavAgent, NavAgentStatus, NavMesh, PolyInput};

    let verts: Vec<Vec3> = [
        (0.0, 0.0),
        (0.0, 6.0),
        (6.0, 6.0),
        (6.0, 0.0),
        (12.0, 6.0),
        (12.0, 0.0),
        (6.0, -6.0),
        (12.0, -6.0),
        (1.0, -5.0),
        (5.0, -5.0),
    ]
    .into_iter()
    .map(|(x, z)| Vec3::new(x, 0.0, z))
    .collect();

    let from = Vec3::new(9.0, 0.0, 0.04);
    let to = Vec3::new(4.5, 0.0, -4.0);
    let mut h = Fnv1a64::new();
    h.write_str("m8::nav_pinched_corner_clearance_hash");

    let scenarios: [(&str, Vec<Vec<u32>>, Vec3, bool); 4] = [
        (
            "spur_periodic",
            vec![
                vec![0, 1, 2, 3],
                vec![3, 2, 4, 5],
                vec![8, 0, 3, 9],
                vec![6, 3, 5, 7],
            ],
            from,
            true,
        ),
        (
            "spur_rotated_no_repath",
            vec![
                vec![0, 1, 2, 3],
                vec![5, 3, 2, 4],
                vec![8, 0, 3, 9],
                vec![6, 3, 5, 7],
            ],
            from,
            false,
        ),
        (
            "spur_poly0_no_repath",
            vec![
                vec![6, 3, 5, 7],
                vec![0, 1, 2, 3],
                vec![5, 3, 2, 4],
                vec![8, 0, 3, 9],
            ],
            from,
            false,
        ),
        (
            "spur_poly0_vertex_spawn",
            vec![
                vec![6, 3, 5, 7],
                vec![0, 1, 2, 3],
                vec![5, 3, 2, 4],
                vec![8, 0, 3, 9],
            ],
            Vec3::new(6.0, 0.0, 0.0),
            false,
        ),
    ];

    for (label, cells, start, periodic) in scenarios {
        let polys: Vec<PolyInput> = cells.into_iter().map(PolyInput::new).collect();
        let mesh = NavMesh::from_polys(verts.clone(), &polys).expect(label);

        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).expect("sim");
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(start));
        let mut a = NavAgent::new(0.32, 1.0).with_target(to);
        if !periodic {
            a.repath_interval = 0.0;
        }
        sim.world.insert(e, a);

        let mut arrived_tick = None;
        let mut snap_85: Option<Vec<u8>> = None;
        for tick in 1..=320_u32 {
            sim.step().unwrap();
            let pos = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation;
            assert!(
                !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                "{label} tick {tick}: leaked into dead-end spur at {pos:?}"
            );
            h.write_u64(sim.state_hash().unwrap());
            if label == "spur_rotated_no_repath" && tick == 85 {
                let ag_col = sim.world.try_column::<NavAgent>().unwrap();
                let ag_mid = ag_col.get(e).unwrap();
                let cdx = pos.x - 6.0;
                let cdz = pos.z;
                assert_eq!(ag_mid.status, NavAgentStatus::Moving);
                assert_eq!(ag_mid.waypoint_index, 1);
                assert!(
                    (cdx * cdx + cdz * cdz).sqrt() <= 0.5,
                    "tick 85 must be mid-corner near (6, 0), got {pos:?}"
                );
                snap_85 = Some(sim.try_snapshot().expect("tick 85 snapshot"));
            }
            if sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status
                == NavAgentStatus::Arrived
            {
                arrived_tick = Some(tick);
                break;
            }
        }
        let ticks = arrived_tick.expect("pinched-corner agent must arrive within 320 ticks");
        h.write_u32(ticks);
        let final_hash = sim.state_hash().unwrap();
        h.write_u64(final_hash);

        if label == "spur_rotated_no_repath" {
            let snap = snap_85.expect("spur_rotated_no_repath must capture tick-85 snapshot");
            let mut restored = app.build(&Config::default()).expect("restored sim");
            restored.restore(&snap).expect("restore tick 85 snapshot");
            restored.steps((ticks - 85) as u64).unwrap();
            assert_eq!(
                restored.state_hash().unwrap(),
                final_hash,
                "mid-corner tick-85 snapshot/restore diverged"
            );
        }
    }

    h.finish()
}

/// 61st canonical cross-architecture determinism golden (`#312`): exercises
/// `scrim_kit::surface_authoring` across Issue `#312`'s 140-band `18,370 B` annotated WGSL
/// repro, multi-fragment compaction with nested block comments / CRLF / UTF-8 comments /
/// tricky token-fusion pairs (`/ *p`, `- -b`, hex floats), exact `(line, col, end_col)`
/// `SurfaceSourceMap` span remapping, oversized per-fragment ranking, and preflight origin
/// annotation without modifying `scrim-render-ir`.
fn case_m8_kit_surface_authoring_hash() -> u64 {
    use scrim_kit::surface_authoring::{
        SurfaceShaderFragment, build_surface_shader, build_surface_shader_from_fragments,
        compact_surface_fragments,
    };
    use scrim_render::{MAX_SURFACE_SHADER_BYTES, SurfaceDiagnosticSpanRole, SurfaceShaderData};

    let mut h = Fnv1a64::new();
    h.write_str("m8::kit_surface_authoring_hash");

    // 1. Issue #312 exact 140-band annotated repro (18,370 B raw > 16,384 B cap).
    let mut wgsl_140 = String::from(
        "fn eval_surface(in:SurfaceInput)->SurfaceOutput{\n    var out=surface_output_from_input(in);\n",
    );
    for i in 0..140 {
        wgsl_140.push_str(&format!(
            "    // band {i:03} starts here and continues up to the next threshold\n    if in.params[0].x > {i}.0 {{ out.roughness = {i}.0 / 160.0; }}\n"
        ));
    }
    wgsl_140.push_str("    return out;\n}\n");
    assert_eq!(wgsl_140.len(), 18_370);
    assert!(SurfaceShaderData::new(&wgsl_140).is_err());

    let built_140 = build_surface_shader("bands.wgsl", &wgsl_140).expect("140-band shader fits");
    assert!(built_140.report.is_within_budget());
    assert!(built_140.report.compact_bytes < 8_000);
    assert_eq!(built_140.shader.byte_size(), built_140.report.compact_bytes);
    h.write_u64(built_140.report.raw_bytes as u64);
    h.write_u64(built_140.report.normalized_bytes as u64);
    h.write_u64(built_140.report.compact_bytes as u64);
    h.write_u64(built_140.report.remaining_bytes as u64);
    h.write_u64(built_140.report.excess_bytes as u64);
    h.write_u64(built_140.shader.content_hash()[0]);
    h.write_u64(built_140.shader.content_hash()[1]);
    h.write_u64(built_140.source_map.compact_line_count() as u64);
    let band_120_loc = built_140
        .source_map
        .remap_location(123, 1)
        .expect("band 120 line remaps");
    h.write_str(&band_120_loc.fragment_name);
    h.write_u32(band_120_loc.line);
    h.write_u32(band_120_loc.col);

    // 2. Multi-fragment compaction with comment-only header, nested comments, CRLF, UTF-8,
    // and tricky WGSL token-fusion pairs (`- -`, hex floats, offline `/ *`) + span remapping.
    let license = "/* header /* nested */ end */\r\n// comment only\r\n";
    let helpers = concat!(
        "// Helper αβγ\r\n",
        "fn safe_div(d: f32) -> f32 {\r\n",
        "    /* δ */ return 1.0 / /* safe */ max(d, 0.5);\r\n",
        "}\r\n",
    );
    let main_src = concat!(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
        "    var out = surface_output_from_input(in);\n",
        "    let d = 2.0;\n",
        "    /* λμ */ let v = 0x1.fp-2f + .25e+0f + 1. - -safe_div(d);\n",
        "    out.roughness = clamp(v * 0.25, 0.05, 0.95);\n",
        "    return /* keep */ out;\n",
        "}\n",
    );
    let multi = build_surface_shader_from_fragments(&[
        SurfaceShaderFragment::new("license.wgsl", license),
        SurfaceShaderFragment::new("helpers.wgsl", helpers),
        SurfaceShaderFragment::new("main.wgsl", main_src),
    ])
    .expect("multi-fragment shader builds");
    assert_eq!(multi.report.inter_fragment_bytes, 1);
    assert!(multi.compact_source().contains("- -safe_div(d)"));
    let div_star = compact_surface_fragments(&[SurfaceShaderFragment::new(
        "div_star.wgsl",
        "let q = a / /* deref */ *p;\n",
    )])
    .expect("offline div-star compaction");
    assert_eq!(div_star.compact_source, "let q=a/ *p;");
    h.write_str(&div_star.compact_source);
    h.write_u64(multi.report.inter_fragment_bytes as u64);
    h.write_u64(multi.report.compact_bytes as u64);
    h.write_u64(multi.shader.content_hash()[0]);
    h.write_u64(multi.shader.content_hash()[1]);
    for f in &multi.report.fragments {
        h.write_str(&f.name);
        h.write_u64(f.raw_bytes as u64);
        h.write_u64(f.normalized_bytes as u64);
        h.write_u64(f.compact_bytes as u64);
        h.write_u64(f.non_empty_lines as u64);
    }

    // Synthetic multi-span Naga error matching `parse_surface_diagnostic_spans` format.
    let synthetic_err = concat!(
        "surface shader compile error\n",
        "spans: [",
        "{\"role\":\"primary\",\"line\":2,\"col\":1,\"end\":14},",
        "{\"role\":\"secondary\",\"line\":7,\"col\":1,\"end\":27},",
        "{\"role\":\"enclosing_function\",\"line\":4,\"col\":1}",
        "]\n"
    );
    let remapped = multi.source_map.remap_error_message(synthetic_err);
    assert_eq!(remapped.len(), 3);
    assert_eq!(remapped[0].role, SurfaceDiagnosticSpanRole::Primary);
    assert_eq!(remapped[0].origin.fragment_name, "helpers.wgsl");
    assert_eq!(remapped[0].origin.line, 3);
    assert_eq!(remapped[1].origin.fragment_name, "main.wgsl");
    assert_eq!(remapped[1].origin.line, 4);
    assert_eq!(remapped[2].origin.fragment_name, "main.wgsl");
    assert_eq!(remapped[2].origin.line, 1);
    for span in &remapped {
        h.write_str(&span.origin.fragment_name);
        h.write_u64(span.origin.fragment_index as u64);
        h.write_u32(span.origin.line);
        h.write_u32(span.origin.col);
        h.write_u32(span.end_col.unwrap_or(0));
    }

    // 3. Oversized compacted shader reports exact excess bytes and deterministic fragment ranking.
    let mut huge = String::from(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n",
    );
    for i in 0..380 {
        huge.push_str(&format!(
            "    if in.params[0].x > {i}.0 {{ out.roughness = {i}.0 / 400.0; }}\n"
        ));
    }
    huge.push_str("    return out;\n}\n");
    let oversized_frags = [
        SurfaceShaderFragment::new("small.wgsl", helpers),
        SurfaceShaderFragment::new("huge_bands.wgsl", &huge),
    ];
    let compacted_big = compact_surface_fragments(&oversized_frags).expect("compacts offline");
    assert!(!compacted_big.report.is_within_budget());
    assert_eq!(
        compacted_big.report.excess_bytes,
        compacted_big.report.compact_bytes - MAX_SURFACE_SHADER_BYTES
    );
    let top = compacted_big.report.largest_fragments(2);
    assert_eq!(top[0].name, "huge_bands.wgsl");
    h.write_u64(compacted_big.report.excess_bytes as u64);
    for f in top {
        h.write_str(&f.name);
        h.write_u64(f.compact_bytes as u64);
    }
    let big_err = build_surface_shader_from_fragments(&oversized_frags)
        .expect_err("oversized compact output must fail build");
    assert_eq!(big_err.code, "E-RENDER");
    h.write_str(&big_err.message);

    // 4. Preflight failure in a secondary fragment annotates original fragment + line.
    let bad_preflight = build_surface_shader_from_fragments(&[
        SurfaceShaderFragment::new("helpers.wgsl", helpers),
        SurfaceShaderFragment::new(
            "bad_main.wgsl",
            "// comment\nfn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    discard;\n}\n",
        ),
    ])
    .expect_err("forbidden discard must fail preflight");
    assert!(bad_preflight.message.contains("[origin bad_main.wgsl:3]"));
    h.write_str(&bad_preflight.message);

    h.finish()
}

/// 62nd cross-architecture determinism golden: exercises `solve_two_bone_socket_swing_ik` across
/// the exact #322 repro (0.35 rad cone with/without ±0.05 rad twist and already-feasible 3.21 rad
/// bit-exact parity), collinear & non-collinear simultaneous swing+twist bounds, outer-reach
/// bisection, inner-reach bending, sideways-offset & wide-cone azimuth/interior scans, unreachable
/// rigid vs. `max_stretch > 1.0`, cancelling-offset stretch, non-`-Y` `axis_local`, partial
/// `pos_weight`, and non-uniform bone scale.
fn case_m8_anim_socket_swing_ik_hash() -> u64 {
    use core::f32::consts::FRAC_PI_2;
    use scrim_anim::{
        Bone, EndSwingLimit, LocalPose, ModelPose, Skeleton, SocketIkTarget, SocketSwingIkResult,
        Trs, WristTwistLimit, solve_two_bone_socket_ik, solve_two_bone_socket_swing_ik,
    };
    use scrim_math::glam::Vec3;
    use scrim_math::spatial::{
        normalize4, quat_from_rotation_x as rx, quat_from_rotation_y as ry,
        quat_from_rotation_z as rz, quat_mul,
    };

    let bits = |t: &Trs| {
        let (p, q, s) = (
            t.translation.to_array(),
            t.rotation.to_array(),
            t.scale.to_array(),
        );
        [p[0], p[1], p[2], q[0], q[1], q[2], q[3], s[0], s[1], s[2]].map(f32::to_bits)
    };
    let h_trs = |h: &mut Fnv1a64, t: &Trs| bits(t).into_iter().for_each(|b| h.write_u32(b));
    let h_res = |h: &mut Fnv1a64, r: &SocketSwingIkResult, l: &LocalPose, m: &ModelPose| {
        for v in [
            r.socket.position_error,
            r.socket.angle_error_rad,
            r.socket.stretch_error,
            r.swing_angle_rad,
        ] {
            assert!(v.is_finite() && v.to_bits() != (-0.0_f32).to_bits());
            h.write_f32(v);
        }
        h_trs(h, &r.socket.reachable_socket);
        h.write_u8(u8::from(r.socket.reach_limited));
        h.write_u8(u8::from(r.socket.twist_limited));
        h.write_u8(u8::from(r.swing_limited));
        l.bones.iter().for_each(|b| h_trs(h, b));
        m.bones.iter().for_each(|b| h_trs(h, b));
    };

    let arm = Skeleton::new(
        "arm",
        vec![
            Bone::new("a", None, Trs::IDENTITY),
            Bone::new("b", Some(0), Trs::from_translation(-Vec3::Y * 0.30)),
            Bone::new("c", Some(1), Trs::from_translation(-Vec3::Y * 0.25)),
        ],
    )
    .expect("arm");
    let point = Vec3::new(0.0, 0.125, -0.175);
    let pole = Vec3::new(0.0, -0.30, -0.20);
    let twist = WristTwistLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.05,
        preferred_angle_rad: 0.0,
    };
    let sw35 = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.35,
    };
    let mut h = Fnv1a64::new();

    // 1. Exact #322 repro (with & without twist) + already-feasible 3.21 rad bit-exact parity.
    for (angle, with_twist) in [(FRAC_PI_2, false), (FRAC_PI_2, true), (3.21_f32, true)] {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 0.10),
            target_model: Trs::from_tr(point, rx(angle)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: with_twist.then_some(twist),
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw35).expect("repro");
        assert!(r.socket.position_error < 1e-6);
        assert!(r.swing_angle_rad <= 0.35);
        if (angle - 3.21).abs() < 1e-3 {
            assert!(!r.swing_limited);
            let mut l_ref = arm.bind_local_pose();
            let mut m_ref = ModelPose::default();
            arm.eval_model_pose(&l_ref, &mut m_ref);
            let r_ref = solve_two_bone_socket_ik(&arm, &mut l_ref, &mut m_ref, 2, &t).expect("ref");
            assert_eq!(r.socket, r_ref);
            for (x, y) in l.bones.iter().zip(&l_ref.bones) {
                assert_eq!(bits(x), bits(y));
            }
            for (x, y) in m.bones.iter().zip(&m_ref.bones) {
                assert_eq!(bits(x), bits(y));
            }
        } else {
            assert!(r.swing_limited && !r.socket.reach_limited && !r.socket.twist_limited);
        }
        h_res(&mut h, &r, &l, &m);
    }

    // 2. Simultaneous swing + binding twist, outer bisection, inner reach, sideways azimuth,
    //    unreachable rigid vs stretch, partial weight, non-uniform scale, wide cone,
    //    cancelling-offset stretch, and non-`-Y` `axis_local`.
    let cases = [
        (
            Trs::from_translation(-Vec3::Y * 0.10),
            Trs::from_tr(point, normalize4(quat_mul(rx(FRAC_PI_2), ry(1.4)))),
            1.0_f32,
            1.0_f32,
            Some(WristTwistLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: 0.20,
                preferred_angle_rad: 0.05,
            }),
            sw35,
            Vec3::ONE,
            false,
            true,
        ),
        (
            Trs::from_translation(-Vec3::Y * 0.10),
            Trs::from_tr(Vec3::new(0.0, -0.648, 0.0), rx(FRAC_PI_2)),
            1.0,
            1.0,
            None,
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: 0.50,
            },
            Vec3::ONE,
            false,
            false,
        ),
        (
            Trs::from_translation(-Vec3::Y * 0.10),
            Trs::from_tr(Vec3::new(0.0, -0.045, 0.0), rx(FRAC_PI_2)),
            1.0,
            1.0,
            None,
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: 0.50,
            },
            Vec3::ONE,
            false,
            false,
        ),
        (
            Trs::from_translation(Vec3::X * 0.10),
            Trs::from_tr(Vec3::new(0.0, -0.595, 0.0), rz(-FRAC_PI_2)),
            1.0,
            1.0,
            Some(twist),
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: 0.45,
            },
            Vec3::ONE,
            false,
            true,
        ),
        (
            Trs::from_translation(-Vec3::Y * 0.10),
            Trs::from_tr(Vec3::new(0.0, -0.75, 0.0), rx(FRAC_PI_2)),
            1.0,
            1.0,
            None,
            sw35,
            Vec3::ONE,
            true,
            false,
        ),
        (
            Trs::from_translation(-Vec3::Y * 0.10),
            Trs::from_tr(Vec3::new(0.0, -0.75, 0.0), rx(FRAC_PI_2)),
            1.0,
            1.3,
            None,
            sw35,
            Vec3::ONE,
            false,
            false,
        ),
        (
            Trs::from_translation(-Vec3::Y * 0.10),
            Trs::from_tr(point, rx(FRAC_PI_2)),
            0.5,
            1.0,
            Some(twist),
            sw35,
            Vec3::new(1.0, 1.2, 0.8),
            false,
            false,
        ),
        (
            Trs::from_translation(Vec3::X * 0.10),
            Trs::from_tr(Vec3::new(0.0, -0.645, 0.0), rz(-3.0)),
            1.0,
            1.0,
            None,
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: 2.5,
            },
            Vec3::ONE,
            false,
            false,
        ),
        (
            Trs::from_translation(Vec3::Y * 0.25),
            Trs::from_tr(Vec3::new(0.0, -0.50, 0.0), rx(FRAC_PI_2)),
            1.0,
            1.5,
            None,
            sw35,
            Vec3::ONE,
            false,
            false,
        ),
        (
            Trs::from_translation(Vec3::X * 0.10),
            Trs::from_tr(point, normalize4(quat_mul(rx(FRAC_PI_2), ry(0.9)))),
            1.0,
            1.0,
            Some(WristTwistLimit {
                axis_local: Vec3::X,
                max_angle_rad: 0.20,
                preferred_angle_rad: 0.0,
            }),
            EndSwingLimit {
                axis_local: Vec3::X,
                max_angle_rad: 0.35,
            },
            Vec3::ONE,
            false,
            true,
        ),
    ];
    for (
        idx,
        (
            socket_local,
            target_model,
            pos_weight,
            max_stretch,
            twist_limit,
            sw,
            scale_mid,
            expect_reach_limited,
            expect_twist_limited,
        ),
    ) in cases.into_iter().enumerate()
    {
        let mut l = arm.bind_local_pose();
        l.bones[1].scale = scale_mid;
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let init_a = m.bones[1].translation.distance(m.bones[0].translation);
        let init_b = m.bones[2].translation.distance(m.bones[1].translation);
        let t = SocketIkTarget {
            socket_local,
            target_model,
            pole_model: pole,
            pos_weight,
            rot_weight: 1.0,
            max_stretch,
            twist_limit,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw).expect("case");
        assert!(
            r.swing_limited && r.swing_angle_rad <= sw.max_angle_rad,
            "case {idx}: {r:?}"
        );
        assert_eq!(
            r.socket.reach_limited, expect_reach_limited,
            "case {idx}: {r:?}"
        );
        assert_eq!(
            r.socket.twist_limited, expect_twist_limited,
            "case {idx}: {r:?}"
        );
        if pos_weight >= 1.0 && !expect_reach_limited {
            assert!(r.socket.position_error < 1e-5, "case {idx}: {r:?}");
        }
        let upper_ratio = m.bones[1].translation.distance(m.bones[0].translation) / init_a;
        let lower_ratio = m.bones[2].translation.distance(m.bones[1].translation) / init_b;
        assert!(
            upper_ratio <= max_stretch + 1e-5 && lower_ratio <= max_stretch + 1e-5,
            "case {idx}: stretch cap exceeded upper={upper_ratio}, lower={lower_ratio}"
        );
        h_res(&mut h, &r, &l, &m);
    }

    h.finish()
}

/// Deterministic bounded obstacle-clearance destination query (`nearest_clear_point`, #349):
/// exercises the exact two-post `[a, b]` / `[b, a]` repro (`0.2 m` reject vs `0.5 m` find with
/// bit-exact permutation invariance and `find_path_with_diagnostics` `Complete`), rotated box +
/// cylinder intersection, wall-clipped corridor exit, disconnected height layers, and sloped ramp
/// vertical-band exit.
fn case_m8_nav_nearest_clear_point_hash() -> u64 {
    use scrim_math::glam::Quat;
    use scrim_math::spatial::quat_from_rotation_y;
    use scrim_nav::{
        NavMesh, NavPoint, ObstacleFootprint, ObstacleShape, PathQuery, PathStatus, PolyInput,
        find_path_with_diagnostics, nearest_clear_point,
    };

    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let mut h = Fnv1a64::new();
    h.write_str("m8::nav_nearest_clear_point_hash");

    let hash_opt = |h: &mut Fnv1a64, np: Option<NavPoint>| match np {
        None => h.write_u8(0),
        Some(pt) => {
            h.write_u8(1);
            h.write_u32(pt.poly);
            h.write_vec3(pt.pos);
            h.write_f32(pt.dist_sq);
        }
    };

    // 1. Exact Issue #349 two-post repro + permutation invariance.
    let quad = NavMesh::from_polys(
        vec![p(-5.0, -5.0), p(-5.0, 5.0), p(5.0, 5.0), p(5.0, -5.0)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .expect("quad");
    let a = ObstacleFootprint::from_pose(
        p(-0.7, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let b = ObstacleFootprint::from_pose(
        p(0.7, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let q_ab = PathQuery {
        obstacles: &[a, b],
        agent_radius: 0.3,
        ..Default::default()
    };
    let q_ba = PathQuery {
        obstacles: &[b, a],
        agent_radius: 0.3,
        ..Default::default()
    };
    let rej = nearest_clear_point(&quad, Vec3::ZERO, 0.2, &q_ab).expect("rej");
    assert!(rej.is_none());
    hash_opt(&mut h, rej);

    let r_ab = nearest_clear_point(&quad, Vec3::ZERO, 0.5, &q_ab)
        .expect("r_ab")
        .expect("clear");
    let r_ba = nearest_clear_point(&quad, Vec3::ZERO, 0.5, &q_ba)
        .expect("r_ba")
        .expect("clear");
    assert_eq!(r_ab.poly, r_ba.poly);
    assert_eq!(r_ab.pos.x.to_bits(), r_ba.pos.x.to_bits());
    assert_eq!(r_ab.pos.y.to_bits(), r_ba.pos.y.to_bits());
    assert_eq!(r_ab.pos.z.to_bits(), r_ba.pos.z.to_bits());
    assert_eq!(r_ab.dist_sq.to_bits(), r_ba.dist_sq.to_bits());
    let (path, why) =
        find_path_with_diagnostics(&quad, p(0.0, 3.0), r_ab.pos, &q_ab).expect("path");
    assert_eq!(path.status, PathStatus::Complete);
    assert!(why.is_none());
    hash_opt(&mut h, Some(r_ab));

    // 2. Rotated box + cylinder in corridor & wall-clipped exit.
    let corridor = NavMesh::from_polys(
        vec![p(-0.5, -4.0), p(-0.5, 4.0), p(0.5, 4.0), p(0.5, -4.0)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .expect("corridor");
    let center_post = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let q_wall = PathQuery {
        obstacles: &[center_post],
        agent_radius: 0.3,
        ..Default::default()
    };
    let r_wall = nearest_clear_point(&corridor, p(0.45, 0.0), 0.65, &q_wall)
        .expect("wall")
        .expect("wall exit");
    assert!(center_post.push_out_xz(r_wall.pos, 0.3).is_none());
    let (pw, ww) =
        find_path_with_diagnostics(&corridor, p(0.0, -3.0), r_wall.pos, &q_wall).expect("pw");
    assert_eq!(pw.status, PathStatus::Complete);
    assert!(ww.is_none());
    hash_opt(&mut h, Some(r_wall));

    let b_rot = ObstacleFootprint::from_pose(
        p(-0.5, 0.2),
        quat_from_rotation_y(0.610_865_24),
        ObstacleShape::Box,
        Vec3::new(0.6, 1.0, 0.35),
        true,
    );
    let c_off = ObstacleFootprint::from_pose(
        p(0.55, -0.15),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let q_mix = PathQuery {
        obstacles: &[b_rot, c_off],
        agent_radius: 0.3,
        ..Default::default()
    };
    let r_mix = nearest_clear_point(&quad, Vec3::ZERO, 2.0, &q_mix)
        .expect("mix")
        .expect("mix clear");
    assert!(b_rot.push_out_xz(r_mix.pos, 0.3).is_none());
    assert!(c_off.push_out_xz(r_mix.pos, 0.3).is_none());
    let (pm, wm) = find_path_with_diagnostics(&quad, p(0.0, 4.0), r_mix.pos, &q_mix).expect("pm");
    assert_eq!(pm.status, PathStatus::Complete);
    assert!(wm.is_none());
    hash_opt(&mut h, Some(r_mix));

    // 3. Disconnected height layers + sloped ramp vertical-band exit.
    let decks = NavMesh::from_polys(
        vec![
            Vec3::new(-4.0, 0.0, -4.0),
            Vec3::new(-4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, -4.0),
            Vec3::new(-4.0, 1.2, -4.0),
            Vec3::new(-4.0, 1.2, 4.0),
            Vec3::new(4.0, 1.2, 4.0),
            Vec3::new(4.0, 1.2, -4.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![4, 5, 6, 7]),
        ],
    )
    .expect("decks");
    let low_cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.5, 0.2, 2.5),
        true,
    );
    let q_decks = PathQuery {
        obstacles: &[low_cyl],
        agent_radius: 0.3,
        max_vertical_snap: 2.0,
        ..Default::default()
    };
    let r_deck_none = nearest_clear_point(&decks, Vec3::ZERO, 1.0, &q_decks).expect("deck none");
    assert!(r_deck_none.is_none());
    hash_opt(&mut h, r_deck_none);
    let r_deck_some = nearest_clear_point(&decks, Vec3::ZERO, 3.0, &q_decks)
        .expect("deck some")
        .expect("lower deck clear exit within 3.0 m");
    assert_eq!(r_deck_some.poly, 0);
    assert_eq!(r_deck_some.pos.y, 0.0);
    assert!(low_cyl.push_out_xz(r_deck_some.pos, 0.3).is_none());
    hash_opt(&mut h, Some(r_deck_some));

    let ramp = NavMesh::from_polys(
        vec![
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(4.0, 4.0, 2.0),
            Vec3::new(4.0, 4.0, -2.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .expect("ramp");
    let low_block = ObstacleFootprint::from_pose(
        Vec3::new(2.0, 0.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(10.0, 0.5, 10.0),
        true,
    );
    let tall_post = ObstacleFootprint::from_pose(
        Vec3::new(1.0, 1.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.3, 2.0, 0.3),
        true,
    );
    let q_ramp = PathQuery {
        obstacles: &[low_block, tall_post],
        agent_radius: 0.3,
        ..Default::default()
    };
    let r_ramp = nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 1.0, &q_ramp)
        .expect("ramp")
        .expect("ramp clear");
    assert!(low_block.push_out_xz(r_ramp.pos, 0.3).is_none());
    assert!(tall_post.push_out_xz(r_ramp.pos, 0.3).is_none());
    let (pr, wr) = find_path_with_diagnostics(&ramp, Vec3::new(3.5, 3.5, 0.0), r_ramp.pos, &q_ramp)
        .expect("pr");
    assert_eq!(pr.status, PathStatus::Complete);
    assert!(wr.is_none());
    hash_opt(&mut h, Some(r_ramp));

    h.finish()
}

/// Exercises Issue #358 per-agent `NavObstacle` layer/mask filtering:
/// 1. Exact 2-lane reproduction (area-3 polygon, walkable masks 1 & 2, `blocks_path = false` gate
///    affecting lane 1 vs swapped lane 2 vs dual-direction `agent_layer = 4` / `obstacle_mask = !4`),
///    verifying bit-exact parity against disabled/enabled baselines and `peak_agent_overlap == 0.0`.
/// 2. Mid-run `Sim::snapshot()` / `Sim::restore()` while the excluded agent sits strictly inside
///    the obstacle footprint, asserting bit-exact `Sim::state_hash()` continuation + `Sim::layout_id()`.
/// 3. `blocks_path = true` runtime filter-toggle priority replanning with `NavUnreachableTrace`
///    `obstacle_entity` index remapping.
fn case_m8_nav_obstacle_filter_hash() -> u64 {
    use scrim_core::glam::{Quat, Vec3};
    use scrim_core::{App, Config, Transform};
    use scrim_nav::{
        NavAgent, NavAgentStatus, NavMesh, NavObstacle, NavTelemetry, ObstacleFootprint,
        ObstacleShape, PolyInput, UnreachableReason, attach_nav_unreachable_trace,
        nav_unreachable_trace,
    };

    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let make_arena = || {
        NavMesh::from_polys(
            vec![p(-8.0, -8.0), p(-8.0, 8.0), p(8.0, 8.0), p(8.0, -8.0)],
            &[PolyInput::new(vec![0, 1, 2, 3]).with_area(3, 1.0)],
        )
        .expect("arena")
    };

    let mut h = Fnv1a64::new();
    h.write_str("m8::nav_obstacle_filter_hash");

    // 1. Two-lane selective filter, swap, and mid-footprint snapshot/restore parity.
    let run_lanes = |obs_layer: u32,
                     obs_mask: u32,
                     a1_lm: (u32, u32),
                     a2_lm: (u32, u32),
                     check_mid_snapshot: bool|
     -> (u64, String, Vec3, Vec3) {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).expect("build");
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let gate = sim.world.spawn();
        sim.world.insert(gate, Transform::default());
        let mut barrier =
            NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(obs_layer, obs_mask);
        barrier.blocks_path = false;
        sim.world.insert(gate, barrier);
        let barrier_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.25, 1.0, 4.0),
            false,
        );

        let e1 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(p(-4.0, -2.0)));
        sim.world.insert(
            e1,
            NavAgent::new(0.34, 2.0)
                .with_mask(1)
                .with_obstacle_layer_mask(a1_lm.0, a1_lm.1)
                .with_target(p(4.0, -2.0)),
        );
        let e2 = sim.world.spawn();
        sim.world
            .insert(e2, Transform::from_translation(p(-4.0, 2.0)));
        sim.world.insert(
            e2,
            NavAgent::new(0.34, 2.0)
                .with_mask(2)
                .with_obstacle_layer_mask(a2_lm.0, a2_lm.1)
                .with_target(p(4.0, 2.0)),
        );

        let mut snap = None;
        let mut snap_tick = 0usize;
        for step_idx in 0..90 {
            sim.step().expect("step");
            assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
            if check_mid_snapshot && snap.is_none() {
                let q2 = sim.world.column::<Transform>().get(e2).unwrap().translation;
                if q2.x.abs() < 0.10 && barrier_fp.push_out_xz(q2, 0.34).is_some() {
                    snap = Some(sim.snapshot());
                    snap_tick = step_idx + 1;
                }
            }
        }
        let end_hash = sim.state_hash().expect("hash");
        let layout = sim.layout_id();
        let q1 = sim.world.column::<Transform>().get(e1).unwrap().translation;
        let q2 = sim.world.column::<Transform>().get(e2).unwrap().translation;
        assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
        if check_mid_snapshot {
            let snap = snap.expect("excluded lane-2 agent must enter barrier footprint");
            sim.restore(&snap).expect("restore");
            sim.steps((90 - snap_tick) as u64).expect("resume");
            assert_eq!(sim.state_hash().expect("restored hash"), end_hash);
            assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
        }
        (end_hash, layout, q1, q2)
    };

    let (h_l1, lay_l1, q1_l1, q2_l1) = run_lanes(1, 1, (1, u32::MAX), (2, u32::MAX), true);
    let (h_l2, lay_l2, q1_l2, q2_l2) = run_lanes(1, 2, (1, u32::MAX), (2, u32::MAX), false);
    let (h_dl, _, q1_dl, q2_dl) = run_lanes(4, u32::MAX, (1, u32::MAX), (1, !4), false);
    assert_eq!(lay_l1, lay_l2);
    assert!((q1_l1.x - (-0.62)).abs() < 0.05 && (q2_l1.x - 1.95).abs() < 0.05);
    assert!((q1_l2.x - 1.95).abs() < 0.05 && (q2_l2.x - (-0.62)).abs() < 0.05);
    assert_eq!(q1_dl, q1_l1);
    assert_eq!(q2_dl, q2_l1);
    h.write_str(&lay_l1);
    h.write_u64(h_l1);
    h.write_u64(h_l2);
    h.write_u64(h_dl);

    // 2. `blocks_path = true` + `NavUnreachableTrace` remapping + runtime filter-toggle wake.
    let mut app = App::new();
    app.tick_hz = 30;
    app.plugin(&scrim_nav::PLUGIN);
    let mut sim = app.build(&Config::default()).expect("build");
    sim.world.opaque_mut::<NavMesh>().replace(make_arena());
    assert!(attach_nav_unreachable_trace(&mut sim).is_none());
    let obs_0 = sim.world.spawn();
    sim.world
        .insert(obs_0, Transform::from_translation(p(4.0, 2.0)));
    sim.world.insert(
        obs_0,
        NavObstacle::cylinder(1.0, 1.0).with_agent_layer_mask(1, 1),
    );
    let obs_1 = sim.world.spawn();
    sim.world
        .insert(obs_1, Transform::from_translation(p(4.0, 2.0)));
    sim.world.insert(
        obs_1,
        NavObstacle::cylinder(1.0, 1.0).with_agent_layer_mask(1, 2),
    );
    let a = sim.world.spawn();
    sim.world
        .insert(a, Transform::from_translation(p(-3.0, 2.0)));
    let mut ag = NavAgent::new(0.35, 3.0)
        .with_obstacle_layer_mask(2, u32::MAX)
        .with_target(p(4.0, 2.0));
    ag.repath_interval = 0.0;
    sim.world.insert(a, ag);
    sim.step().expect("tick 1");
    assert_eq!(
        sim.world.column::<NavAgent>().get(a).unwrap().status,
        NavAgentStatus::Unreachable
    );
    {
        let trace = nav_unreachable_trace(&sim).expect("trace");
        let s = trace.samples().front().expect("sample");
        assert!(matches!(
            s.reason,
            UnreachableReason::GoalObstructed {
                obstacle_index: 0,
                ..
            }
        ));
        assert_eq!(s.obstacle_entity, Some(obs_1));
        s.hash_into(&mut h);
    }
    sim.world
        .column_mut::<NavObstacle>()
        .get_mut(obs_1)
        .unwrap()
        .agent_mask = 1;
    sim.steps(120).expect("arrive after filter toggle");
    assert_eq!(
        sim.world.column::<NavAgent>().get(a).unwrap().status,
        NavAgentStatus::Arrived
    );
    h.write_u64(sim.state_hash().expect("final hash"));

    h.finish()
}

pub fn diff_reports(left: &HashReport, right: &HashReport) -> Result<(), String> {
    if left.schema_version != right.schema_version {
        return Err(format!(
            "E-DETERMINISM: schema_version mismatch ({} vs {})",
            left.schema_version, right.schema_version
        ));
    }
    if left.suite != right.suite {
        return Err(format!(
            "E-DETERMINISM: suite mismatch (`{}` vs `{}`)",
            left.suite, right.suite
        ));
    }

    let mut diffs = Vec::new();
    for (name, &va) in &left.cases {
        match right.cases.get(name) {
            Some(&vb) if va == vb => {}
            Some(&vb) => diffs.push(format!("  {name}: left={va:016x} right={vb:016x}")),
            None => diffs.push(format!("  {name}: left={va:016x} right=<missing>")),
        }
    }
    for (name, &vb) in &right.cases {
        if !left.cases.contains_key(name) {
            diffs.push(format!("  {name}: left=<missing> right={vb:016x}"));
        }
    }

    if !diffs.is_empty() {
        return Err(format!(
            "E-DETERMINISM: hash divergence detected:\n{}",
            diffs.join("\n")
        ));
    }

    if left.aggregate_hash != right.aggregate_hash {
        return Err(format!(
            "E-DETERMINISM: aggregate_hash mismatch (left={:016x} right={:016x})",
            left.aggregate_hash, right.aggregate_hash
        ));
    }
    Ok(())
}

pub fn diff_files(path_a: &Path, path_b: &Path) -> Result<HashReport, String> {
    let raw_a = fs::read_to_string(path_a)
        .map_err(|e| format!("E-DETERMINISM: failed to read `{}`: {e}", path_a.display()))?;
    let raw_b = fs::read_to_string(path_b)
        .map_err(|e| format!("E-DETERMINISM: failed to read `{}`: {e}", path_b.display()))?;

    let rep_a = HashReport::parse_canonical_json(&raw_a)
        .map_err(|e| format!("invalid hash file `{}`: {e}", path_a.display()))?;
    let rep_b = HashReport::parse_canonical_json(&raw_b)
        .map_err(|e| format!("invalid hash file `{}`: {e}", path_b.display()))?;

    diff_reports(&rep_a, &rep_b)?;

    if raw_a != raw_b {
        let loc = first_diff_location(&raw_a, &raw_b);
        return Err(format!(
            "E-DETERMINISM: parsed hashes match, but canonical JSON bytes differed at {loc}"
        ));
    }

    Ok(rep_a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scrim_math::bits::{
        CANONICAL_F32_NAN, CANONICAL_F64_NAN, canonical_f32_bits, canonical_f64_bits,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "scrim-xtask-hash-{tag}-{}-{nanos}-{seq}",
                std::process::id()
            ));
            fs::create_dir(&path).expect("create unique temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn canonical_zero_and_nan_bits_collapse() {
        assert_eq!(canonical_f32_bits(0.0_f32), 0);
        assert_eq!(canonical_f32_bits(-0.0_f32), 0);
        assert_eq!(canonical_f32_bits(-2.0_f32 * 0.0_f32), 0);
        assert_eq!(canonical_f32_bits(f32::NAN), CANONICAL_F32_NAN);
        assert_eq!(canonical_f32_bits(-f32::NAN), CANONICAL_F32_NAN);
        assert_eq!(
            canonical_f32_bits(f32::from_bits(0x7fc0_1234)),
            CANONICAL_F32_NAN
        );
        assert_eq!(
            canonical_f32_bits(f32::from_bits(0xffc0_9999)),
            CANONICAL_F32_NAN
        );
        assert_eq!(
            canonical_f32_bits(f32::from_bits(0x7f80_0001)),
            CANONICAL_F32_NAN
        );

        assert_eq!(canonical_f64_bits(0.0_f64), 0);
        assert_eq!(canonical_f64_bits(-0.0_f64), 0);
        assert_eq!(canonical_f64_bits(-2.0_f64 * 0.0_f64), 0);
        assert_eq!(canonical_f64_bits(f64::NAN), CANONICAL_F64_NAN);
        assert_eq!(canonical_f64_bits(-f64::NAN), CANONICAL_F64_NAN);
        assert_eq!(
            canonical_f64_bits(f64::from_bits(0x7ff8_abcd_0001_0002)),
            CANONICAL_F64_NAN
        );
        assert_eq!(
            canonical_f64_bits(f64::from_bits(0xfff8_abcd_0001_0002)),
            CANONICAL_F64_NAN
        );
        assert_eq!(
            canonical_f64_bits(f64::from_bits(0x7ff0_0000_0000_0001)),
            CANONICAL_F64_NAN
        );
    }

    #[test]
    fn from_cases_rejects_empty_suite_and_empty_case_names() {
        let mut cases = BTreeMap::new();
        assert!(HashReport::from_cases("ok", cases.clone()).is_err());

        cases.insert("case_a".to_string(), 1);
        assert!(HashReport::from_cases("", cases.clone()).is_err());

        cases.insert(String::new(), 2);
        assert!(HashReport::from_cases("ok", cases).is_err());
    }

    #[test]
    fn canonical_json_round_trips_escapes_and_control_chars() {
        let mut cases = BTreeMap::new();
        cases.insert(
            "quote\"slash\\nl\ncr\rtab\t".to_string(),
            0x0123_4567_89ab_cdef,
        );
        cases.insert("ctrl\x00\x08\x1b".to_string(), 0xfedc_ba98_7654_3210);
        let rep = HashReport::from_cases("suite\"\\\x08", cases).unwrap();
        let json = rep.to_canonical_json();
        let parsed = HashReport::parse_canonical_json(&json).unwrap();
        assert_eq!(parsed, rep);
        assert_eq!(parsed.to_canonical_json(), json);
    }

    #[test]
    fn suite_round_trips_and_is_repeatable() {
        let a = run_suite().unwrap();
        let b = run_suite().unwrap();
        assert_eq!(a, b);
        let json = a.to_canonical_json();
        let parsed = HashReport::parse_canonical_json(&json).unwrap();
        assert_eq!(parsed, a);
        assert_eq!(parsed.to_canonical_json(), json);
    }

    #[test]
    fn golden_m0_m1_m2_m4_m5_digests_are_stable() {
        let report = run_suite().unwrap();
        assert_eq!(
            report.cases.get("m0::fnv1a_le_u64"),
            Some(&0x0346_e222_26f7_d013)
        );
        assert_eq!(
            report.cases.get("m0::ieee754_canonical_floats"),
            Some(&0x6a68_1b3b_40d0_0558)
        );
        assert_eq!(
            report.cases.get("m0::xoshiro256ss_10k"),
            Some(&0x9b5b_4f91_a4ec_b1e6)
        );
        assert_eq!(
            report.cases.get("m1::dmath_transcendentals_100k"),
            Some(&0x41bd_1558_1265_adcc)
        );
        assert_eq!(
            report.cases.get("m1::rng_stats_colour_20k"),
            Some(&0x6286_3b03_9f30_060c)
        );
        assert_eq!(
            report.cases.get("m1::spatial_transforms_20k"),
            Some(&0x193d_59a3_d62d_a2a2)
        );
        assert_eq!(
            report.cases.get("m2::reflect_codec_and_hash"),
            Some(&0xd715_5da4_8201_3baf)
        );
        assert_eq!(
            report.cases.get("m2::world_ecs_and_events"),
            Some(&0x9ac2_ff9c_239c_5cec)
        );
        assert_eq!(
            report.cases.get("m2::sim_schedule_and_parallel"),
            Some(&0x53d3_2435_2390_02b5)
        );
        assert_eq!(
            report.cases.get("m2::monkey_fuzz_10k_and_replay"),
            Some(&0x8cb3_de4e_7d0b_e54d)
        );
        assert_eq!(
            report.cases.get("m4::render_ir_projection_and_hash"),
            Some(&0x7c50_5079_cb09_9607)
        );
        assert_eq!(
            report
                .cases
                .get("m5::physics_deterministic_world_and_snapshot"),
            // Updated for #338 coupled stateless f64 SymNAPGS positional depenetration on multi-body stacks (dev == release bit-identical).
            Some(&0xff84_f0a8_ca42_8ccc)
        );
        assert_eq!(
            report
                .cases
                .get("m5::nav_mesh_pathfinding_crowd_and_snapshot"),
            // Updated for #358 reflected NavAgent::{obstacle_layer, obstacle_mask} & NavObstacle::{agent_layer, agent_mask} SCRSNAP2 schema fields (dev == release bit-identical).
            Some(&0x5e0b_50a3_af73_92fd)
        );
        assert_eq!(
            report
                .cases
                .get("m5::anim_skeleton_blend_ik_spring_and_snapshot"),
            // Updated for #283 moving-pivot AnimSpringBone tip_vel rod-constraint projection + snapshot-persisted prev_origin/tip_rel (dev == release bit-identical).
            Some(&0x66c3_e677_7fa4_c84e)
        );
        assert_eq!(
            report
                .cases
                .get("m5::stream_chunk_residency_budgets_and_snapshot"),
            Some(&0xc03b_0859_c64d_6885)
        );
        assert_eq!(
            report.cases.get("m6::audio_dsp_voices_wav_and_snapshot"),
            Some(&0x76fe_cb58_3917_2093)
        );
        assert_eq!(
            report.cases.get("render::loft"),
            Some(&0xf021_01df_c375_a6e5)
        );
        assert_eq!(
            report.cases.get("m6::ui_layout_focus_raster_and_snapshot"),
            // Updated for #378 scrollbar thumb overlay (paints after descendants clipped to
            // `clip.intersect(rect)`; with `padding == 0`, `thumb_clip == child_clip` and `Row 3`'s
            // glyphs at y=174.5 are culled below y=170 by #374, so the thumb coalesces into `Row 3`'s
            // `TextureRef::None` batch for 1 fewer batch (`19 -> 18`); `quads_drawn`, `pixels_shaded`,
            // RGBA pixels, SUID, and QA remain bit-identical).
            Some(&0x3390_f5aa_36c1_e102)
        );
        assert_eq!(
            report.cases.get("m7::pbr_material_ir_hash"),
            Some(&0x497e_65f4_614b_5237)
        );
        assert_eq!(
            report.cases.get("m7::post_fx_ir_hash"),
            Some(&0xc706_cfda_0341_8e2a)
        );
        assert_eq!(
            report.cases.get("m7::sss_lut_and_postfx_quality_hash"),
            Some(&0xd8f0_79d2_17a5_929e)
        );
        assert_eq!(
            report.cases.get("m7::instancing_and_skinning_ir_hash"),
            Some(&0x66eb_7075_a57e_f36b)
        );
        assert_eq!(
            report.cases.get("m7::ltc_area_lights_hash"),
            Some(&0xf487_a664_1238_c73e)
        );
        assert_eq!(
            report.cases.get("m8::anim_retarget_adapter_hash"),
            Some(&0x2fa6_5867_b97b_2c74)
        );
        assert_eq!(
            report.cases.get("m8::sdf_constraints_and_fit_hash"),
            Some(&0xd3c4_17fb_2131_43d3)
        );
        assert_eq!(
            report.cases.get("m8::anim_contact_solver_hash"),
            Some(&0xddd8_b91c_1dba_3a5c)
        );
        assert_eq!(
            report.cases.get("m8::soft_pad_and_hill_mtu_hash"),
            Some(&0xe64c_8aea_9d24_3772)
        );
        assert_eq!(
            report
                .cases
                .get("m8::dqs_skinning_and_contact_shading_hash"),
            Some(&0xaf4d_61a6_199f_4c65)
        );
        assert_eq!(
            report.cases.get("m8::soft_tissue_fem_hash"),
            Some(&0xce3a_7c9f_99b2_c165)
        );
        assert_eq!(
            report.cases.get("m8::gltf_importer_hash"),
            Some(&0xb2d6_9a31_c41c_34f7)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_v2_extensions_hash"),
            Some(&0xf360_4ef0_35bb_d08f)
        );
        assert_eq!(
            report.cases.get("m8::physics_contact_impulse_trace_hash"),
            Some(&0xc6c9_b48b_4f1a_0d51)
        );
        assert_eq!(
            report.cases.get("m8::prepared_skin_validation_hash"),
            Some(&0xea11_0206_3034_33c1)
        );
        assert_eq!(
            report.cases.get("m8::gltf_jpeg_importer_hash"),
            Some(&0x5040_2537_9c10_6a19)
        );
        assert_eq!(
            report.cases.get("m8::scrim_kit_cross_crate_hash"),
            Some(&0x9329_852b_42a6_b37e)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_point_lights_32_hash"),
            Some(&0xb973_7029_16bf_6ded)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_sun_shadow_cascade_hash"),
            Some(&0xed9d_4053_aacd_da09)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_reflection_probe_hash"),
            Some(&0xd913_ca4f_bb4b_c450)
        );
        assert_eq!(
            report.cases.get("m8::physics_sweep_capsule_sphere_hash"),
            Some(&0xcb25_ed7d_0745_d4a8)
        );
        assert_eq!(
            report
                .cases
                .get("m8::render_ir_transmission_refraction_hash"),
            Some(&0x6ec4_92b1_104f_8255)
        );
        assert_eq!(
            report.cases.get("m8::anim_socket_pivot_ik_hash"),
            Some(&0x2dc4_3998_162f_7781)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_loft_concave_cap_hash"),
            Some(&0xa824_9586_37dc_4d8d)
        );
        assert_eq!(
            report.cases.get("m8::ui_glyph_atlas_hash"),
            // Updated for #374 scissor-envelope quad culling (culls 2 fully-clipped 'W' glyphs in
            // clip_box; RGBA pixels, pixels_shaded, and SUID bytes remain bit-identical).
            Some(&0xbcb0_7280_ea53_99fa)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_sun_light_filter_hash"),
            Some(&0x2418_11fa_3710_c53b)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_surface_field_hash"),
            Some(&0x2f55_fb91_c8ea_2bda)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_surface_shader_budget_hash"),
            Some(&0xc1b8_12c8_55b9_33f4)
        );
        assert_eq!(
            report.cases.get("m8::physics_substep_contact_event_hash"),
            Some(&0x9627_db7d_3bb1_e702)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_msaa_4x_hash"),
            Some(&0x0bca_af0e_6669_4b6c)
        );
        assert_eq!(
            report.cases.get("m8::physics_distance_constraint_hash"),
            Some(&0x3510_3714_fcf4_b85f)
        );
        assert_eq!(
            report.cases.get("m8::anim_paired_socket_ik_hash"),
            Some(&0xf6c3_5ceb_bf3d_d6dd)
        );
        assert_eq!(
            report.cases.get("m8::core_plugin_order_edge_hash"),
            // Updated for #358 reflected NavAgent/NavObstacle schema fields (case registers &scrim_nav::PLUGIN; dev == release bit-identical).
            Some(&0x8eea_a31c_8124_cf4e)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_texture_mips_hash"),
            Some(&0xa625_34a7_5b16_b525)
        );
        assert_eq!(
            report.cases.get("m8::anim_angular_motion_hash"),
            Some(&0x34af_9bb8_187c_4b6d)
        );
        assert_eq!(
            report.cases.get("m8::core_snapshot_layout_id_hash"),
            Some(&0xdde1_cb93_2820_8b26)
        );
        assert_eq!(
            report.cases.get("m8::nav_graceful_stop_hash"),
            // Updated for #358 reflected NavAgent/NavObstacle schema fields (dev == release bit-identical).
            Some(&0xbad7_4f2c_f1ce_b8be)
        );
        assert_eq!(
            report.cases.get("m8::nav_cylinder_tangent_repath_hash"),
            // Updated for #358 reflected NavAgent/NavObstacle schema fields (dev == release bit-identical).
            Some(&0x3f7d_5579_0002_86a1)
        );
        assert_eq!(
            report.cases.get("m8::render_ir_custom_mesh_budget_hash"),
            Some(&0xceb3_3aa0_293f_59e9)
        );
        assert_eq!(
            report
                .cases
                .get("m8::render_ir_transmission_absorption_hash"),
            Some(&0x98a3_5225_7bc8_ef18)
        );
        assert_eq!(
            report.cases.get("m8::anim_joint_angle_measurements_hash"),
            Some(&0xee53_7240_1aa2_2a69)
        );
        assert_eq!(
            report.cases.get("m8::nav_pinched_corner_clearance_hash"),
            // Updated for #358 reflected NavAgent/NavObstacle schema fields (dev == release bit-identical).
            Some(&0xdb0f_dfcc_ebc4_c1a0)
        );
        assert_eq!(
            report.cases.get("m8::kit_surface_authoring_hash"),
            Some(&0x2b44_dfd3_0ac5_6e17)
        );
        assert_eq!(
            report.cases.get("m8::anim_socket_swing_ik_hash"),
            Some(&0xe3a2_b474_6cc8_d075)
        );
        assert_eq!(
            report.cases.get("m8::nav_nearest_clear_point_hash"),
            Some(&0x479a_a7b1_4365_a578)
        );
        assert_eq!(
            report.cases.get("m8::nav_obstacle_filter_hash"),
            Some(&0x4089_a551_aff4_d8b0)
        );
        assert_eq!(report.aggregate_hash, 0xd11e_ae1a_aab5_ea1b);
    }

    #[test]
    fn parser_rejects_invalid_and_non_canonical_inputs() {
        assert!(HashReport::parse_canonical_json("").is_err());
        assert!(HashReport::parse_canonical_json("{}").is_err());

        let valid = run_suite().unwrap();
        let valid_json = valid.to_canonical_json();

        // Tampered aggregate_hash.
        let tampered_agg = valid_json.replacen(
            &format!("{:016x}", valid.aggregate_hash),
            "0000000000000000",
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&tampered_agg)
                .unwrap_err()
                .contains("aggregate_hash mismatch")
        );

        // Tampered suite name (must fail aggregate_hash check).
        let tampered_suite = valid_json.replacen(SUITE_NAME, "other-suite", 1);
        assert!(
            HashReport::parse_canonical_json(&tampered_suite)
                .unwrap_err()
                .contains("aggregate_hash mismatch")
        );

        // Leading zero in schema_version (`01`).
        let leading_zero = valid_json.replacen(": 1,", ": 01,", 1);
        assert!(
            HashReport::parse_canonical_json(&leading_zero)
                .unwrap_err()
                .contains("leading zeros")
        );

        // Unsupported / overflowing / negative schema_version.
        assert!(HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": 2,", 1)).is_err());
        assert!(HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": 0,", 1)).is_err());
        assert!(
            HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": 4294967296,", 1))
                .is_err()
        );
        assert!(
            HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": -1,", 1)).is_err()
        );

        // Non-canonical CRLF formatting.
        let crlf = valid_json.replace('\n', "\r\n");
        assert!(
            HashReport::parse_canonical_json(&crlf)
                .unwrap_err()
                .contains("not in canonical format")
        );

        // Non-canonical `\/` and `\uXXXX` escapes.
        let escaped_slash = valid_json.replacen("scrim-determinism", "scrim\\/determinism", 1);
        assert!(HashReport::parse_canonical_json(&escaped_slash).is_err());
        for bad_u in ["\\u0041", "\\u000A", "\\u000a", "\\u00"] {
            let injected = valid_json.replacen("scrim-determinism", bad_u, 1);
            assert!(
                HashReport::parse_canonical_json(&injected).is_err(),
                "expected `{bad_u}` to be rejected"
            );
        }

        // Uppercase hex digest rejected.
        let first_hex = format!("{:016x}", valid.cases["m0::fnv1a_le_u64"]);
        let upper_hex = first_hex.to_ascii_uppercase();
        assert_ne!(upper_hex, first_hex);
        assert!(
            HashReport::parse_canonical_json(&valid_json.replacen(&first_hex, &upper_hex, 1))
                .is_err()
        );

        // Duplicate top-level key rejected.
        let dup_top = valid_json.replacen(
            "\"schema_version\": 1,",
            "\"schema_version\": 1,\n  \"schema_version\": 1,",
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&dup_top)
                .unwrap_err()
                .contains("duplicate")
        );

        // Unknown top-level key rejected.
        let unknown_key = valid_json.replacen(
            "\"schema_version\": 1,",
            "\"schema_version\": 1,\n  \"extra\": 0,",
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&unknown_key)
                .unwrap_err()
                .contains("unexpected JSON key")
        );

        // Duplicate case key rejected.
        let dup_case = valid_json.replacen(
            &format!("\"m0::fnv1a_le_u64\": \"{first_hex}\","),
            &format!(
                "\"m0::fnv1a_le_u64\": \"{first_hex}\",\n    \"m0::fnv1a_le_u64\": \"{first_hex}\","
            ),
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&dup_case)
                .unwrap_err()
                .contains("duplicate case")
        );

        // Unsorted keys rejected by canonical equality check.
        let mut small_cases = BTreeMap::new();
        small_cases.insert("case_a".to_string(), 0x1111_2222_3333_4444);
        small_cases.insert("case_b".to_string(), 0x5555_6666_7777_8888);
        let small = HashReport::from_cases(SUITE_NAME, small_cases).unwrap();
        let unsorted = format!(
            "{{\n  \"suite\": \"{SUITE_NAME}\",\n  \"schema_version\": 1,\n  \"aggregate_hash\": \"{:016x}\",\n  \"cases\": {{\n    \"case_a\": \"1111222233334444\",\n    \"case_b\": \"5555666677778888\"\n  }}\n}}\n",
            small.aggregate_hash,
        );
        assert!(
            HashReport::parse_canonical_json(&unsorted)
                .unwrap_err()
                .contains("not in canonical format")
        );

        // Trailing garbage rejected.
        assert!(HashReport::parse_canonical_json(&format!("{valid_json}extra")).is_err());
    }

    #[test]
    fn diff_files_checks_parity_suite_missing_cases_and_invalid_files() {
        let dir = TempDir::new("diff");
        let report = run_suite().unwrap();
        let a_path = dir.0.join("a.json");
        let b_path = dir.0.join("b.json");

        fs::write(&a_path, report.to_canonical_json()).unwrap();
        fs::write(&b_path, report.to_canonical_json()).unwrap();
        assert_eq!(diff_files(&a_path, &b_path).unwrap(), report);

        // Single-bit divergence in one case.
        let mut mutated_cases = report.cases.clone();
        *mutated_cases.get_mut("m0::fnv1a_le_u64").unwrap() ^= 1;
        let mutated = HashReport::from_cases(SUITE_NAME, mutated_cases).unwrap();
        fs::write(&b_path, mutated.to_canonical_json()).unwrap();
        let err = diff_files(&a_path, &b_path).unwrap_err();
        assert!(err.contains("m0::fnv1a_le_u64"));
        assert!(err.contains("divergence"));

        // Missing case on right & extra case on right.
        let mut subset = report.cases.clone();
        subset.remove("m0::xoshiro256ss_10k");
        let rep_sub = HashReport::from_cases(SUITE_NAME, subset).unwrap();
        fs::write(&b_path, rep_sub.to_canonical_json()).unwrap();
        assert!(
            diff_files(&a_path, &b_path)
                .unwrap_err()
                .contains("<missing>")
        );
        assert!(
            diff_files(&b_path, &a_path)
                .unwrap_err()
                .contains("<missing>")
        );

        // Suite mismatch.
        let other_suite = HashReport::from_cases("other-suite", report.cases.clone()).unwrap();
        fs::write(&b_path, other_suite.to_canonical_json()).unwrap();
        assert!(
            diff_files(&a_path, &b_path)
                .unwrap_err()
                .contains("suite mismatch")
        );

        // Identical non-canonical CRLF files must BOTH be rejected.
        let crlf = report.to_canonical_json().replace('\n', "\r\n");
        fs::write(&a_path, &crlf).unwrap();
        fs::write(&b_path, &crlf).unwrap();
        assert!(diff_files(&a_path, &b_path).is_err());

        // Non-UTF-8 file must fail cleanly.
        fs::write(&b_path, [0xffu8, 0xfe, 0x00]).unwrap();
        assert!(diff_files(&a_path, &b_path).is_err());
    }
}
