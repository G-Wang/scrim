//! glTF 2.0 animation conversion (`LINEAR`, `STEP`, and `CUBICSPLINE`) into
//! deterministic `scrim_anim::AnimClip`s (`#[cfg(feature = "anim")]`).

use std::collections::{BTreeMap, BTreeSet};

use scrim_anim::retarget::enforce_hemisphere_continuity;
use scrim_anim::{
    AnimClip, BoneTrack, Keyframe, MAX_ANIM_COORD, MAX_BONE_SCALE, MAX_CLIP_TRACKS, MAX_TRACK_KEYS,
    MIN_BONE_SCALE, MIN_CLIP_DURATION,
};
use scrim_core::Error;
use scrim_math::bits::canonical_f32;
use scrim_math::dmath::{max_f64, min_f64};
use scrim_math::glam::{Quat, Vec3};

use crate::accessor::{
    read_scalars_f32, read_vec3_f32, read_vec4_f32, validate_scalar_f32_layout,
    validate_vec3_f32_layout, validate_vec4_f32_layout,
};
use crate::node_dag::disambiguate_name;
use crate::schema::GltfRoot;
use crate::{
    GltfImportConfig, GltfNodeInfo, MAX_KEYFRAMES, MAX_TOTAL_ANIM_KEYFRAMES, asset_err,
    push_warning,
};

const MAX_CLIP_DURATION: f32 = 10_000.0;
const _: () = assert!(MAX_KEYFRAMES <= MAX_TRACK_KEYS);

#[inline]
fn c0(x: f32) -> f32 {
    canonical_f32(x)
}

#[inline]
fn canon_vec3_checked(v: [f32; 3], label: &str, lo: f32, hi: f32) -> Result<Vec3, Error> {
    for &c in &v {
        if !c.is_finite() || c < lo || c > hi {
            return Err(asset_err(format!(
                "{label} component {c} outside [{lo}, {hi}]"
            )));
        }
    }
    Ok(Vec3::new(c0(v[0]), c0(v[1]), c0(v[2])))
}

#[inline]
fn normalize_quat_f64_checked(raw: [f64; 4], label: &str) -> Result<Quat, Error> {
    if raw.iter().any(|x| !x.is_finite()) {
        return Err(asset_err(format!(
            "{label} rotation quaternion is non-finite"
        )));
    }
    let l2 = (raw[0] * raw[0] + raw[1] * raw[1]) + (raw[2] * raw[2] + raw[3] * raw[3]);
    if !l2.is_finite() || l2 <= 1.0e-12 {
        return Err(asset_err(format!(
            "{label} rotation quaternion has zero length"
        )));
    }
    let inv = 1.0 / l2.sqrt();
    Ok(Quat::from_xyzw(
        c0((raw[0] * inv) as f32),
        c0((raw[1] * inv) as f32),
        c0((raw[2] * inv) as f32),
        c0((raw[3] * inv) as f32),
    ))
}

/// Evaluates glTF 2.0 Appendix C cubic Hermite spline in pure `f64`.
#[inline]
fn eval_hermite_f64(vk: f64, bk: f64, vk1: f64, ak1: f64, dt: f64, s: f64) -> f64 {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    (h00 * vk + h10 * (dt * bk)) + (h01 * vk1 + h11 * (dt * ak1))
}

fn validate_times(times: &[f32], anim_idx: usize, ch_idx: usize) -> Result<(), Error> {
    if times.is_empty() || times.len() > MAX_KEYFRAMES {
        return Err(asset_err(format!(
            "glTF animation[{anim_idx}] channel[{ch_idx}] keyframe count {} must be in 1..={MAX_KEYFRAMES}",
            times.len()
        )));
    }
    let mut prev = -1.0_f32;
    for (i, &t) in times.iter().enumerate() {
        if !t.is_finite() || t < 0.0 || t > MAX_CLIP_DURATION {
            return Err(asset_err(format!(
                "glTF animation[{anim_idx}] channel[{ch_idx}] time[{i}]={t} must be finite in [0.0, {MAX_CLIP_DURATION}]"
            )));
        }
        if i > 0 && t < prev {
            return Err(asset_err(format!(
                "glTF animation[{anim_idx}] channel[{ch_idx}] timestamps are not monotonic ({t} < {prev} at index {i})"
            )));
        }
        prev = t;
    }
    Ok(())
}

/// Converts a `LINEAR`, `STEP`, or `CUBICSPLINE` `Vec3` channel into `scrim-anim` keyframes.
///
/// For `STEP`, emits exact hold pairs `(t_i, v_i)` and `(t_{i+1} - step_eps, v_i)`
/// so `AnimClip`'s linear sampler (`dt <= 1e-7 => k1.value`) preserves exact step holds.
#[allow(clippy::too_many_arguments)]
fn convert_vec3_channel(
    times: &[f32],
    raw: &[[f32; 3]],
    interp: &str,
    resample_hz: f32,
    lo: f32,
    hi: f32,
    remaining_total_keys: usize,
    label: &str,
) -> Result<Vec<Keyframe<Vec3>>, Error> {
    let total_err = || {
        asset_err(format!(
            "{label}: total animation keyframe count exceeds MAX_TOTAL_ANIM_KEYFRAMES={MAX_TOTAL_ANIM_KEYFRAMES}"
        ))
    };
    match interp {
        "LINEAR" => {
            if raw.len() != times.len() {
                return Err(asset_err(format!(
                    "{label}: output count {} != input count {}",
                    raw.len(),
                    times.len()
                )));
            }
            if times.len() > remaining_total_keys {
                return Err(total_err());
            }
            let mut keys = Vec::with_capacity(times.len());
            for (&t, &v) in times.iter().zip(raw.iter()) {
                keys.push(Keyframe::new(c0(t), canon_vec3_checked(v, label, lo, hi)?));
            }
            Ok(keys)
        }
        "STEP" => {
            if raw.len() != times.len() {
                return Err(asset_err(format!(
                    "{label}: STEP output count {} != input count {}",
                    raw.len(),
                    times.len()
                )));
            }
            let mut keys = Vec::with_capacity(
                times
                    .len()
                    .saturating_mul(2)
                    .saturating_sub(1)
                    .min(MAX_TRACK_KEYS)
                    .min(remaining_total_keys),
            );
            for i in 0..times.len() {
                if keys.len() >= MAX_TRACK_KEYS {
                    return Err(asset_err(format!(
                        "{label}: expanded STEP keyframe count exceeds MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                    )));
                }
                if keys.len() >= remaining_total_keys {
                    return Err(total_err());
                }
                let t0 = c0(times[i]);
                let v0 = canon_vec3_checked(raw[i], label, lo, hi)?;
                keys.push(Keyframe::new(t0, v0));
                if i + 1 < times.len() {
                    let dt = (times[i + 1] as f64) - (t0 as f64);
                    if dt > 2.0e-4 {
                        let step_eps = min_f64(1.0e-4, 0.25 * dt);
                        let mut t_hold = c0(((times[i + 1] as f64) - step_eps) as f32);
                        if t_hold >= times[i + 1] {
                            t_hold = c0(times[i + 1].next_down());
                        }
                        if t_hold > t0 && t_hold < times[i + 1] {
                            if keys.len() >= MAX_TRACK_KEYS {
                                return Err(asset_err(format!(
                                    "{label}: expanded STEP keyframe count exceeds MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                                )));
                            }
                            if keys.len() >= remaining_total_keys {
                                return Err(total_err());
                            }
                            keys.push(Keyframe::new(t_hold, v0));
                        }
                    }
                }
            }
            Ok(keys)
        }
        "CUBICSPLINE" => {
            if raw.len() != times.len() * 3 {
                return Err(asset_err(format!(
                    "{label}: CUBICSPLINE output count {} != 3 * input count {}",
                    raw.len(),
                    times.len()
                )));
            }
            let mut keys = Vec::new();
            let hz = resample_hz as f64;
            if times.len() == 1 {
                if remaining_total_keys == 0 {
                    return Err(total_err());
                }
                let v = canon_vec3_checked(raw[1], label, lo, hi)?;
                keys.push(Keyframe::new(c0(times[0]), v));
                return Ok(keys);
            }
            for i in 0..(times.len() - 1) {
                let t0 = times[i] as f64;
                let t1 = times[i + 1] as f64;
                let dt = t1 - t0;
                let vk = raw[i * 3 + 1];
                let bk = raw[i * 3 + 2];
                let ak1 = raw[(i + 1) * 3];
                let vk1 = raw[(i + 1) * 3 + 1];

                if i == 0 {
                    if remaining_total_keys == 0 {
                        return Err(total_err());
                    }
                    keys.push(Keyframe::new(
                        c0(times[0]),
                        canon_vec3_checked(vk, label, lo, hi)?,
                    ));
                }
                if dt > 0.0 {
                    let steps = max_f64(1.0, (dt * hz).ceil()) as usize;
                    if keys.len().saturating_add(steps) > MAX_TRACK_KEYS {
                        return Err(asset_err(format!(
                            "{label}: resampled CUBICSPLINE keyframes exceed MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                        )));
                    }
                    if keys.len().saturating_add(steps) > remaining_total_keys {
                        return Err(total_err());
                    }
                    for st in 1..=steps {
                        let s = (st as f64) / (steps as f64);
                        let ts = if st == steps { t1 } else { t0 + dt * s };
                        let sampled = [
                            eval_hermite_f64(
                                vk[0] as f64,
                                bk[0] as f64,
                                vk1[0] as f64,
                                ak1[0] as f64,
                                dt,
                                s,
                            ) as f32,
                            eval_hermite_f64(
                                vk[1] as f64,
                                bk[1] as f64,
                                vk1[1] as f64,
                                ak1[1] as f64,
                                dt,
                                s,
                            ) as f32,
                            eval_hermite_f64(
                                vk[2] as f64,
                                bk[2] as f64,
                                vk1[2] as f64,
                                ak1[2] as f64,
                                dt,
                                s,
                            ) as f32,
                        ];
                        keys.push(Keyframe::new(
                            c0(ts as f32),
                            canon_vec3_checked(sampled, label, lo, hi)?,
                        ));
                    }
                } else {
                    if keys.len() + 1 > MAX_TRACK_KEYS {
                        return Err(asset_err(format!(
                            "{label}: resampled CUBICSPLINE keyframes exceed MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                        )));
                    }
                    if keys.len() + 1 > remaining_total_keys {
                        return Err(total_err());
                    }
                    keys.push(Keyframe::new(
                        c0(times[i + 1]),
                        canon_vec3_checked(vk1, label, lo, hi)?,
                    ));
                }
            }
            Ok(keys)
        }
        other => Err(asset_err(format!(
            "{label}: unsupported glTF interpolation `{other}`"
        ))),
    }
}

fn convert_quat_channel(
    times: &[f32],
    raw: &[[f32; 4]],
    interp: &str,
    resample_hz: f32,
    remaining_total_keys: usize,
    label: &str,
) -> Result<Vec<Keyframe<Quat>>, Error> {
    let total_err = || {
        asset_err(format!(
            "{label}: total animation keyframe count exceeds MAX_TOTAL_ANIM_KEYFRAMES={MAX_TOTAL_ANIM_KEYFRAMES}"
        ))
    };
    let mut keys = match interp {
        "LINEAR" => {
            if raw.len() != times.len() {
                return Err(asset_err(format!(
                    "{label}: output count {} != input count {}",
                    raw.len(),
                    times.len()
                )));
            }
            if times.len() > remaining_total_keys {
                return Err(total_err());
            }
            let mut out = Vec::with_capacity(times.len());
            for (&t, &q) in times.iter().zip(raw.iter()) {
                let qn = normalize_quat_f64_checked(
                    [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64],
                    label,
                )?;
                out.push(Keyframe::new(c0(t), qn));
            }
            out
        }
        "STEP" => {
            if raw.len() != times.len() {
                return Err(asset_err(format!(
                    "{label}: STEP output count {} != input count {}",
                    raw.len(),
                    times.len()
                )));
            }
            let mut out = Vec::with_capacity(
                times
                    .len()
                    .saturating_mul(2)
                    .saturating_sub(1)
                    .min(MAX_TRACK_KEYS)
                    .min(remaining_total_keys),
            );
            for i in 0..times.len() {
                if out.len() >= MAX_TRACK_KEYS {
                    return Err(asset_err(format!(
                        "{label}: expanded STEP rotation keyframes exceed MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                    )));
                }
                if out.len() >= remaining_total_keys {
                    return Err(total_err());
                }
                let t0 = c0(times[i]);
                let q0 = normalize_quat_f64_checked(
                    [
                        raw[i][0] as f64,
                        raw[i][1] as f64,
                        raw[i][2] as f64,
                        raw[i][3] as f64,
                    ],
                    label,
                )?;
                out.push(Keyframe::new(t0, q0));
                if i + 1 < times.len() {
                    let dt = (times[i + 1] as f64) - (t0 as f64);
                    if dt > 2.0e-4 {
                        let step_eps = min_f64(1.0e-4, 0.25 * dt);
                        let mut t_hold = c0(((times[i + 1] as f64) - step_eps) as f32);
                        if t_hold >= times[i + 1] {
                            t_hold = c0(times[i + 1].next_down());
                        }
                        if t_hold > t0 && t_hold < times[i + 1] {
                            if out.len() >= MAX_TRACK_KEYS {
                                return Err(asset_err(format!(
                                    "{label}: expanded STEP rotation keyframes exceed MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                                )));
                            }
                            if out.len() >= remaining_total_keys {
                                return Err(total_err());
                            }
                            out.push(Keyframe::new(t_hold, q0));
                        }
                    }
                }
            }
            out
        }
        "CUBICSPLINE" => {
            // Follows glTF 2.0 Appendix C component-wise cubic Hermite interpolation followed by
            // unit normalization. Exporters are expected to supply hemisphere-consistent quaternion
            // control points; `enforce_hemisphere_continuity` runs over the resampled track below.
            if raw.len() != times.len() * 3 {
                return Err(asset_err(format!(
                    "{label}: CUBICSPLINE output count {} != 3 * input count {}",
                    raw.len(),
                    times.len()
                )));
            }
            let mut out = Vec::new();
            let hz = resample_hz as f64;
            if times.len() == 1 {
                if remaining_total_keys == 0 {
                    return Err(total_err());
                }
                let q = raw[1];
                let qn = normalize_quat_f64_checked(
                    [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64],
                    label,
                )?;
                out.push(Keyframe::new(c0(times[0]), qn));
                return Ok(out);
            }
            for i in 0..(times.len() - 1) {
                let t0 = times[i] as f64;
                let t1 = times[i + 1] as f64;
                let dt = t1 - t0;
                let vk = raw[i * 3 + 1];
                let bk = raw[i * 3 + 2];
                let ak1 = raw[(i + 1) * 3];
                let vk1 = raw[(i + 1) * 3 + 1];

                if i == 0 {
                    if remaining_total_keys == 0 {
                        return Err(total_err());
                    }
                    let q0 = normalize_quat_f64_checked(
                        [vk[0] as f64, vk[1] as f64, vk[2] as f64, vk[3] as f64],
                        label,
                    )?;
                    out.push(Keyframe::new(c0(times[0]), q0));
                }
                if dt > 0.0 {
                    let steps = max_f64(1.0, (dt * hz).ceil()) as usize;
                    if out.len().saturating_add(steps) > MAX_TRACK_KEYS {
                        return Err(asset_err(format!(
                            "{label}: resampled CUBICSPLINE rotation keyframes exceed MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                        )));
                    }
                    if out.len().saturating_add(steps) > remaining_total_keys {
                        return Err(total_err());
                    }
                    for st in 1..=steps {
                        let s = (st as f64) / (steps as f64);
                        let ts = if st == steps { t1 } else { t0 + dt * s };
                        let sampled = [
                            eval_hermite_f64(
                                vk[0] as f64,
                                bk[0] as f64,
                                vk1[0] as f64,
                                ak1[0] as f64,
                                dt,
                                s,
                            ),
                            eval_hermite_f64(
                                vk[1] as f64,
                                bk[1] as f64,
                                vk1[1] as f64,
                                ak1[1] as f64,
                                dt,
                                s,
                            ),
                            eval_hermite_f64(
                                vk[2] as f64,
                                bk[2] as f64,
                                vk1[2] as f64,
                                ak1[2] as f64,
                                dt,
                                s,
                            ),
                            eval_hermite_f64(
                                vk[3] as f64,
                                bk[3] as f64,
                                vk1[3] as f64,
                                ak1[3] as f64,
                                dt,
                                s,
                            ),
                        ];
                        let qn = normalize_quat_f64_checked(sampled, label)?;
                        out.push(Keyframe::new(c0(ts as f32), qn));
                    }
                } else {
                    if out.len() + 1 > MAX_TRACK_KEYS {
                        return Err(asset_err(format!(
                            "{label}: resampled CUBICSPLINE rotation keyframes exceed MAX_TRACK_KEYS={MAX_TRACK_KEYS}"
                        )));
                    }
                    if out.len() + 1 > remaining_total_keys {
                        return Err(total_err());
                    }
                    let q1 = normalize_quat_f64_checked(
                        [vk1[0] as f64, vk1[1] as f64, vk1[2] as f64, vk1[3] as f64],
                        label,
                    )?;
                    out.push(Keyframe::new(c0(times[i + 1]), q1));
                }
            }
            out
        }
        other => {
            return Err(asset_err(format!(
                "{label}: unsupported glTF interpolation `{other}`"
            )));
        }
    };

    // Enforce shortest-hemisphere double-cover continuity across the entire rotation track.
    let mut quats: Vec<Quat> = keys.iter().map(|k| k.value).collect();
    let _ = enforce_hemisphere_continuity(&mut quats);
    for (k, q) in keys.iter_mut().zip(quats) {
        k.value = q;
    }
    Ok(keys)
}

/// Converts all glTF `animations[]` entries into validated `scrim_anim::AnimClip`s.
pub(crate) fn build_animations(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    nodes: &[GltfNodeInfo],
    config: &GltfImportConfig,
    warnings: &mut Vec<String>,
) -> Result<Vec<AnimClip>, Error> {
    const PATH_TRANSLATION: u8 = 1 << 0;
    const PATH_ROTATION: u8 = 1 << 1;
    const PATH_SCALE: u8 = 1 << 2;

    // Pass 1 (O(total_channels), zero buffer reads): validate every animation's channel bounds,
    // supported paths/interpolations, duplicate `(node, path)` targets, `MAX_CLIP_TRACKS`,
    // `O(1)` sampler input/output accessor layouts & count ratios, and cumulative
    // `MAX_TOTAL_ANIM_KEYFRAMES` across ALL animations BEFORE decoding any keyframe buffer.
    let mut predecode_total_keyframes = 0usize;
    for (ai, anim) in doc.animations.iter().enumerate() {
        let mut seen_channels: BTreeMap<usize, u8> = BTreeMap::new();
        for (ci, ch) in anim.channels.iter().enumerate() {
            let Some(node_idx) = ch.target.node else {
                continue;
            };
            if node_idx >= nodes.len() {
                return Err(asset_err(format!(
                    "glTF animation[{ai}] channel[{ci}] target.node {node_idx} out of bounds for {} nodes",
                    nodes.len()
                )));
            }
            let sampler = anim.samplers.get(ch.sampler).ok_or_else(|| {
                asset_err(format!(
                    "glTF animation[{ai}] channel[{ci}] sampler {} out of bounds for {} samplers",
                    ch.sampler,
                    anim.samplers.len()
                ))
            })?;
            if ch.target.path == "weights" {
                continue;
            }
            let path_bit: u8 = match ch.target.path.as_str() {
                "translation" => PATH_TRANSLATION,
                "rotation" => PATH_ROTATION,
                "scale" => PATH_SCALE,
                other => {
                    return Err(asset_err(format!(
                        "glTF animation[{ai}] channel[{ci}] unsupported target.path `{other}`"
                    )));
                }
            };
            let interp = sampler.interpolation.as_deref().unwrap_or("LINEAR");
            if !matches!(interp, "LINEAR" | "STEP" | "CUBICSPLINE") {
                return Err(asset_err(format!(
                    "glTF animation[{ai}] channel[{ci}] ({}): unsupported glTF interpolation `{interp}`",
                    ch.target.path
                )));
            }
            if let Some(mask) = seen_channels.get_mut(&node_idx) {
                if (*mask & path_bit) != 0 {
                    return Err(asset_err(format!(
                        "glTF animation[{ai}] has duplicate {} channel for node[{node_idx}]",
                        ch.target.path
                    )));
                }
                *mask |= path_bit;
            } else {
                if seen_channels.len() >= MAX_CLIP_TRACKS {
                    return Err(asset_err(format!(
                        "glTF animation[{ai}] track count exceeds MAX_CLIP_TRACKS={MAX_CLIP_TRACKS} at channel[{ci}] (node[{node_idx}])"
                    )));
                }
                seen_channels.insert(node_idx, path_bit);
            }

            let in_count = validate_scalar_f32_layout(doc, buffers, sampler.input, MAX_KEYFRAMES)?;
            let max_output = if interp == "CUBICSPLINE" {
                MAX_KEYFRAMES * 3
            } else {
                MAX_KEYFRAMES
            };
            let out_count = match path_bit {
                PATH_ROTATION => {
                    validate_vec4_f32_layout(doc, buffers, sampler.output, max_output, false)?
                }
                _ => validate_vec3_f32_layout(doc, buffers, sampler.output, max_output, false)?,
            };
            let expected_out = if interp == "CUBICSPLINE" {
                in_count.saturating_mul(3)
            } else {
                in_count
            };
            if out_count != expected_out {
                let label = format!("glTF animation[{ai}] channel[{ci}] ({})", ch.target.path);
                return Err(asset_err(if interp == "CUBICSPLINE" {
                    format!(
                        "{label}: CUBICSPLINE output count {out_count} != 3 * input count {in_count}"
                    )
                } else {
                    format!("{label}: {interp} output count {out_count} != input count {in_count}")
                }));
            }
            predecode_total_keyframes = predecode_total_keyframes.saturating_add(in_count);
            if predecode_total_keyframes > MAX_TOTAL_ANIM_KEYFRAMES {
                return Err(asset_err(format!(
                    "glTF animation[{ai}] channel[{ci}] total animation keyframe count exceeds MAX_TOTAL_ANIM_KEYFRAMES={MAX_TOTAL_ANIM_KEYFRAMES}"
                )));
            }
        }
    }

    // Pass 2: decode and convert validated channels while enforcing `MAX_TOTAL_ANIM_KEYFRAMES`
    // across `STEP` hold-key expansion and `CUBICSPLINE` resampling.
    let mut used_clip_names = BTreeSet::new();
    let mut clips_out = Vec::with_capacity(doc.animations.len());
    let mut total_decoded_keyframes = 0usize;

    for (ai, anim) in doc.animations.iter().enumerate() {
        let clip_name = disambiguate_name(anim.name.as_deref(), "clip", ai, &mut used_clip_names);
        let mut tracks_by_node: BTreeMap<usize, BoneTrack> = BTreeMap::new();
        let mut max_time = 0.0_f32;

        for (ci, ch) in anim.channels.iter().enumerate() {
            let Some(node_idx) = ch.target.node else {
                push_warning(
                    warnings,
                    format!("animation[{ai}] channel[{ci}] omitted target.node (skipped)"),
                );
                continue;
            };
            if ch.target.path == "weights" {
                push_warning(
                    warnings,
                    format!("animation[{ai}] channel[{ci}] targets morph `weights` (ignored)"),
                );
                continue;
            }
            let node = &nodes[node_idx];
            let sampler = &anim.samplers[ch.sampler];
            let remaining_total_keys =
                MAX_TOTAL_ANIM_KEYFRAMES.saturating_sub(total_decoded_keyframes);
            // `input.count` is a strict lower bound on emitted keyframes across LINEAR/STEP/CUBICSPLINE,
            // so reject before reading channel buffers whenever remaining budget cannot fit it.
            if doc.accessors[sampler.input].count > remaining_total_keys {
                return Err(asset_err(format!(
                    "glTF animation[{ai}] channel[{ci}] ({}): total animation keyframe count exceeds MAX_TOTAL_ANIM_KEYFRAMES={MAX_TOTAL_ANIM_KEYFRAMES}",
                    ch.target.path
                )));
            }
            let interp = sampler.interpolation.as_deref().unwrap_or("LINEAR");
            let times = read_scalars_f32(doc, buffers, sampler.input, MAX_KEYFRAMES)?;
            validate_times(&times, ai, ci)?;
            if let Some(&last_t) = times.last()
                && last_t > max_time
            {
                max_time = last_t;
            }

            let label = format!("glTF animation[{ai}] channel[{ci}] ({})", ch.target.path);
            let max_output = if interp == "CUBICSPLINE" {
                MAX_KEYFRAMES * 3
            } else {
                MAX_KEYFRAMES
            };

            match ch.target.path.as_str() {
                "translation" => {
                    let raw = read_vec3_f32(doc, buffers, sampler.output, max_output, false)?;
                    let keys = convert_vec3_channel(
                        &times,
                        &raw,
                        interp,
                        config.cubic_resample_hz,
                        -MAX_ANIM_COORD,
                        MAX_ANIM_COORD,
                        remaining_total_keys,
                        &label,
                    )?;
                    total_decoded_keyframes = total_decoded_keyframes.saturating_add(keys.len());
                    let track = tracks_by_node
                        .entry(node_idx)
                        .or_insert_with(|| BoneTrack::new(node.name.clone()));
                    track.translations = keys;
                }
                "rotation" => {
                    let raw = read_vec4_f32(doc, buffers, sampler.output, max_output, false)?;
                    let keys = convert_quat_channel(
                        &times,
                        &raw,
                        interp,
                        config.cubic_resample_hz,
                        remaining_total_keys,
                        &label,
                    )?;
                    total_decoded_keyframes = total_decoded_keyframes.saturating_add(keys.len());
                    let track = tracks_by_node
                        .entry(node_idx)
                        .or_insert_with(|| BoneTrack::new(node.name.clone()));
                    track.rotations = keys;
                }
                "scale" => {
                    let raw = read_vec3_f32(doc, buffers, sampler.output, max_output, false)?;
                    let keys = convert_vec3_channel(
                        &times,
                        &raw,
                        interp,
                        config.cubic_resample_hz,
                        MIN_BONE_SCALE,
                        MAX_BONE_SCALE,
                        remaining_total_keys,
                        &label,
                    )?;
                    total_decoded_keyframes = total_decoded_keyframes.saturating_add(keys.len());
                    let track = tracks_by_node
                        .entry(node_idx)
                        .or_insert_with(|| BoneTrack::new(node.name.clone()));
                    track.scales = keys;
                }
                other => {
                    return Err(asset_err(format!(
                        "glTF animation[{ai}] channel[{ci}] unsupported target.path `{other}`"
                    )));
                }
            }
        }

        let duration = if max_time < MIN_CLIP_DURATION {
            MIN_CLIP_DURATION
        } else {
            c0(max_time)
        };
        let tracks: Vec<BoneTrack> = tracks_by_node.into_values().collect();
        let clip = AnimClip::new(clip_name, duration, None, tracks, Vec::new()).map_err(|e| {
            asset_err(format!(
                "glTF animation[{ai}] AnimClip validation failed: {e}"
            ))
        })?;
        clips_out.push(clip);
    }

    Ok(clips_out)
}
