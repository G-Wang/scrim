//! Deterministic `anim::step` ECS system: clip stepping, cross-fade / inertialized
//! transitions, 1D phase-synced blending, masked additive layers, root-motion extraction,
//! analytical 2-bone IK, clamped look-at, fixed-substep spring bones, and motion telemetry.

use std::collections::BTreeSet;

use scrim_core::{Ctx, Entity, Error, Transform};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::quat_rotate_vec3;

use crate::anim_err;
use crate::clip::{
    AnimLibrary, advance_cursor, collect_crossed_markers, eval_blend_curve, fold_sample_time,
};
use crate::ik::{solve_look_at, solve_two_bone_ik, step_spring_bone};
use crate::metrics::{
    AnimPoseStore, EntityPoseState, MAX_POSE_COORD, MAX_POSE_SCALE, MIN_POSE_SCALE, horiz_len,
};
use crate::skeleton::{LocalPose, ModelPose, SkinPalette, Trs, quat_conjugate, vec3_len};
use crate::types::{
    AnimConfig, AnimEvent, AnimEventKind, AnimLookAt, AnimPlayer, AnimSpringBone, AnimTelemetry,
    AnimTwoBoneIk, LoopMode, MAX_ANIM_COORD, canon_f32, canon_vec3, validate_anim_transform,
    vec3_in_range,
};

struct PlayerWork {
    entity: Entity,
    has_transform: bool,
    old_pos: Vec3,
    pos: Vec3,
    rot: Quat,
    old_player: AnimPlayer,
    player: AnimPlayer,
    old_ik: Option<AnimTwoBoneIk>,
    ik: Option<AnimTwoBoneIk>,
    look_at: Option<AnimLookAt>,
    old_spring: Option<AnimSpringBone>,
    spring: Option<AnimSpringBone>,
}

/// Deterministic fixed-timestep skeletal animation system scheduled as `anim::step`.
pub fn step_anim(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    if !dt.is_finite() || dt < 0.0 {
        return Err(anim_err(format!("anim::step received invalid dt={dt}")));
    }

    let cfg = ctx.res::<AnimConfig>()?.clone();
    cfg.validate()?;

    let lib = ctx.opaque::<AnimLibrary>()?.clone();

    // 1. Validate all animation components, paired transforms, and referenced AnimLibrary assets,
    // bones, and IK ancestry in canonical order BEFORE the `dt == 0.0` pause early return.
    let mut work: Vec<PlayerWork> = Vec::new();
    let mut player_entities: BTreeSet<Entity> = BTreeSet::new();
    {
        let players = ctx.read::<AnimPlayer>()?;
        let iks = ctx.read::<AnimTwoBoneIk>()?;
        let look_ats = ctx.read::<AnimLookAt>()?;
        let springs = ctx.read::<AnimSpringBone>()?;
        let xfs = ctx.read::<Transform>()?;

        for (ent, pl) in players.iter() {
            pl.validate(ent)?;
            let ik = match iks.get(ent) {
                Some(v) => {
                    v.validate(ent)?;
                    Some(v.clone())
                }
                None => None,
            };
            let look_at = match look_ats.get(ent) {
                Some(v) => {
                    v.validate(ent)?;
                    Some(v.clone())
                }
                None => None,
            };
            let spring = match springs.get(ent) {
                Some(v) => {
                    v.validate(ent)?;
                    Some(v.clone())
                }
                None => None,
            };

            let needs_world_xf = pl.apply_root_motion
                || ik.as_ref().is_some_and(|v| v.enabled && v.target_in_world)
                || look_at
                    .as_ref()
                    .is_some_and(|v| v.enabled && v.target_in_world)
                || spring.as_ref().is_some_and(|v| v.enabled);

            let (has_transform, pos, rot) = match xfs.get(ent) {
                Some(xf) => {
                    let q = validate_anim_transform(ent, xf)?;
                    (true, xf.translation, q)
                }
                None => {
                    if needs_world_xf {
                        return Err(anim_err(format!(
                            "entity {}:{} requires Transform for apply_root_motion, world-space IK/look-at, or AnimSpringBone",
                            ent.index, ent.generation
                        )));
                    }
                    (false, Vec3::ZERO, Quat::IDENTITY)
                }
            };

            player_entities.insert(ent);
            work.push(PlayerWork {
                entity: ent,
                has_transform,
                old_pos: pos,
                pos,
                rot,
                old_player: pl.clone(),
                player: pl.clone(),
                old_ik: ik.clone(),
                ik,
                look_at,
                old_spring: spring.clone(),
                spring,
            });
        }

        // Reject orphan modifier components loudly so agent mistakes surface immediately.
        for (ent, ik) in iks.iter() {
            ik.validate(ent)?;
            if !player_entities.contains(&ent) {
                return Err(anim_err(format!(
                    "entity {}:{} has AnimTwoBoneIk without AnimPlayer",
                    ent.index, ent.generation
                )));
            }
        }
        for (ent, la) in look_ats.iter() {
            la.validate(ent)?;
            if !player_entities.contains(&ent) {
                return Err(anim_err(format!(
                    "entity {}:{} has AnimLookAt without AnimPlayer",
                    ent.index, ent.generation
                )));
            }
        }
        for (ent, sb) in springs.iter() {
            sb.validate(ent)?;
            if !player_entities.contains(&ent) {
                return Err(anim_err(format!(
                    "entity {}:{} has AnimSpringBone without AnimPlayer",
                    ent.index, ent.generation
                )));
            }
        }
    }
    work.sort_unstable_by_key(|w| w.entity);

    // Validate all AnimLibrary skeleton/clip/bone/IK-chain references upfront so paused
    // scenes (`dt == 0.0`) reject invalid setups identically to running scenes.
    for pw in &work {
        let skel = lib.skeleton(&pw.player.skeleton).ok_or_else(|| {
            anim_err(format!(
                "entity {}:{} references unknown skeleton `{}`",
                pw.entity.index, pw.entity.generation, pw.player.skeleton
            ))
        })?;
        if lib.clip(&pw.player.clip).is_none() {
            return Err(anim_err(format!(
                "entity {}:{} references unknown clip `{}`",
                pw.entity.index, pw.entity.generation, pw.player.clip
            )));
        }
        if let Some(ref b_name) = pw.player.blend_clip
            && lib.clip(b_name).is_none()
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.blend_clip `{b_name}` not found in AnimLibrary",
                pw.entity.index, pw.entity.generation
            )));
        }
        if let Some(ref prev_name) = pw.player.prev_clip
            && pw.player.blend_duration > 0.0
            && lib.clip(prev_name).is_none()
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.prev_clip `{prev_name}` not found in AnimLibrary",
                pw.entity.index, pw.entity.generation
            )));
        }
        if let Some(ref a_name) = pw.player.additive_clip
            && lib.clip(a_name).is_none()
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.additive_clip `{a_name}` not found in AnimLibrary",
                pw.entity.index, pw.entity.generation
            )));
        }
        if let Some(ref root_name) = pw.player.additive_mask_root
            && skel.bone_index(root_name).is_none()
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.additive_mask_root `{root_name}` not found in skeleton `{}`",
                pw.entity.index,
                pw.entity.generation,
                skel.name()
            )));
        }
        if let (Some(l), Some(r)) = (&pw.player.left_foot_bone, &pw.player.right_foot_bone) {
            if skel.bone_index(l).is_none() {
                return Err(anim_err(format!(
                    "entity {}:{} AnimPlayer.left_foot_bone `{l}` not found in skeleton `{}`",
                    pw.entity.index,
                    pw.entity.generation,
                    skel.name()
                )));
            }
            if skel.bone_index(r).is_none() {
                return Err(anim_err(format!(
                    "entity {}:{} AnimPlayer.right_foot_bone `{r}` not found in skeleton `{}`",
                    pw.entity.index,
                    pw.entity.generation,
                    skel.name()
                )));
            }
        }
        if cfg.enable_ik
            && let Some(ref ik) = pw.ik
            && ik.enabled
        {
            let end_idx = skel.bone_index(&ik.end_bone).ok_or_else(|| {
                anim_err(format!(
                    "entity {}:{} AnimTwoBoneIk.end_bone `{}` not found in skeleton `{}`",
                    pw.entity.index,
                    pw.entity.generation,
                    ik.end_bone,
                    skel.name()
                ))
            })?;
            let bones = skel.bones();
            let mid_idx = bones[end_idx].parent.ok_or_else(|| {
                anim_err(format!(
                    "entity {}:{} AnimTwoBoneIk.end_bone `{}` has no parent bone",
                    pw.entity.index, pw.entity.generation, ik.end_bone
                ))
            })? as usize;
            if bones[mid_idx].parent.is_none() {
                return Err(anim_err(format!(
                    "entity {}:{} AnimTwoBoneIk mid bone `{}` has no root parent bone",
                    pw.entity.index, pw.entity.generation, bones[mid_idx].name
                )));
            }
        }
        if cfg.enable_look_at
            && let Some(ref la) = pw.look_at
            && la.enabled
            && skel.bone_index(&la.bone).is_none()
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt.bone `{}` not found in skeleton `{}`",
                pw.entity.index,
                pw.entity.generation,
                la.bone,
                skel.name()
            )));
        }
        if cfg.enable_springs
            && let Some(ref sb) = pw.spring
            && sb.enabled
            && skel.bone_index(&sb.bone).is_none()
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.bone `{}` not found in skeleton `{}`",
                pw.entity.index,
                pw.entity.generation,
                sb.bone,
                skel.name()
            )));
        }
    }

    // Pause preservation: all validation already ran above; do not mutate state when `dt == 0.0`.
    if dt == 0.0 {
        return Ok(());
    }

    let mut poses = ctx.opaque::<AnimPoseStore>()?.clone();
    // Prune despawned or non-player entities so snapshots stay strictly bounded.
    poses.retain(|ent, _| player_entities.contains(ent));

    let mut events: Vec<AnimEvent> = Vec::new();
    let mut marker_scratch: Vec<usize> = Vec::with_capacity(8);
    let mut local_pose = LocalPose::default();
    let mut blend_pose = LocalPose::default();
    let mut prev_pose = LocalPose::default();
    let mut add_pose = LocalPose::default();
    let mut model_pose = ModelPose::default();
    let mut skin_palette = SkinPalette::default();

    let mut clips_eval_delta = 0u64;
    let mut active_ik_solves = 0u32;
    let mut active_look_ats = 0u32;
    let mut active_springs = 0u32;
    let mut tracked_foot_players = 0u32;
    let mut bind_flashes_delta = 0u64;
    let mut jerk_samples_delta = 0u64;
    let mut foot_slide_samples_delta = 0u64;
    let mut max_bone_jerk = 0.0_f32;
    let mut max_foot_slide = 0.0_f32;
    let mut max_ik_target_error = 0.0_f32;
    let mut max_ik_stretch = 0.0_f32;

    // 2. Evaluate every AnimPlayer in canonical `Entity` order.
    for pw in &mut work {
        let skel = lib
            .skeleton(&pw.player.skeleton)
            .expect("validated skeleton");
        let primary_clip = lib.clip(&pw.player.clip).expect("validated primary clip");

        let foot_indices = match (&pw.player.left_foot_bone, &pw.player.right_foot_bone) {
            (Some(l), Some(r)) => {
                let li = skel.bone_index(l).expect("validated left_foot_bone");
                let ri = skel.bone_index(r).expect("validated right_foot_bone");
                tracked_foot_players += 1;
                Some((li, ri))
            }
            _ => None,
        };

        let delta_t = if pw.player.playing {
            dt * pw.player.speed
        } else {
            0.0
        };
        let cur_before = pw.player.time;
        let step = advance_cursor(
            cur_before,
            delta_t,
            primary_clip.duration(),
            pw.player.loop_mode,
        );
        pw.player.time = step.new_cursor;

        // Emit crossed timed clip markers and Once-finished events.
        collect_crossed_markers(
            primary_clip,
            cur_before,
            delta_t,
            pw.player.loop_mode,
            step,
            &mut marker_scratch,
        );
        for &mi in &marker_scratch {
            let m = &primary_clip.markers()[mi];
            events.push(AnimEvent {
                entity: pw.entity,
                kind: AnimEventKind::Marker,
                clip: primary_clip.name().to_string(),
                name: m.name.clone(),
                clip_time: m.time,
            });
        }
        if step.finished {
            events.push(AnimEvent {
                entity: pw.entity,
                kind: AnimEventKind::ClipFinished,
                clip: primary_clip.name().to_string(),
                name: String::new(),
                clip_time: step.sample_time,
            });
        }

        let apply_rm = cfg.apply_root_motion && pw.player.apply_root_motion;
        let mut local_rm = primary_clip.root_motion_delta(step);

        // 2a. Sample primary clip.
        primary_clip.sample_into(skel, step.sample_time, apply_rm, &mut local_pose);
        clips_eval_delta += 1;

        // 2b. Optional phase-synchronized 1D secondary blend clip.
        if let Some(ref b_name) = pw.player.blend_clip {
            let b_clip = lib.clip(b_name).expect("validated blend_clip");
            let bw = pw.player.blend_weight;
            if bw > 0.0 {
                let norm = step.sample_time / primary_clip.duration();
                let prev_norm = step.prev_sample_time / primary_clip.duration();
                let bt = dmath::clamp(norm * b_clip.duration(), 0.0, b_clip.duration());
                let prev_bt = dmath::clamp(prev_norm * b_clip.duration(), 0.0, b_clip.duration());
                let b_step = crate::clip::CursorStep {
                    new_cursor: bt,
                    prev_sample_time: prev_bt,
                    sample_time: bt,
                    wraps: step.wraps,
                    finished: false,
                };
                let b_rm = b_clip.root_motion_delta(b_step);
                local_rm = local_rm * (1.0 - bw) + b_rm * bw;

                b_clip.sample_into(skel, bt, apply_rm, &mut blend_pose);
                clips_eval_delta += 1;
                for i in 0..skel.bone_count() {
                    local_pose.bones[i] = Trs::blend(local_pose.bones[i], blend_pose.bones[i], bw);
                }
            }
        }

        // 2c. Optional active cross-fade / inertialized transition from `prev_clip`.
        if let Some(prev_name) = pw.player.prev_clip.clone() {
            if pw.player.blend_duration <= 0.0 {
                pw.player.prev_clip = None;
                pw.player.prev_time = 0.0;
                pw.player.blend_elapsed = 0.0;
            } else {
                let p_clip = lib.clip(&prev_name).expect("validated prev_clip");
                let p_step = advance_cursor(
                    pw.player.prev_time,
                    delta_t,
                    p_clip.duration(),
                    pw.player.prev_loop_mode,
                );
                pw.player.prev_time = p_step.new_cursor;
                if pw.player.playing {
                    pw.player.blend_elapsed =
                        dmath::min(pw.player.blend_elapsed + dt, pw.player.blend_duration);
                }
                let u = dmath::clamp(pw.player.blend_elapsed / pw.player.blend_duration, 0.0, 1.0);
                let alpha = eval_blend_curve(pw.player.blend_curve, u);
                if alpha < 1.0 {
                    let p_rm = p_clip.root_motion_delta(p_step);
                    local_rm = p_rm * (1.0 - alpha) + local_rm * alpha;
                    p_clip.sample_into(skel, p_step.sample_time, apply_rm, &mut prev_pose);
                    clips_eval_delta += 1;
                    for i in 0..skel.bone_count() {
                        local_pose.bones[i] =
                            Trs::blend(prev_pose.bones[i], local_pose.bones[i], alpha);
                    }
                }
                if pw.player.playing && pw.player.blend_elapsed >= pw.player.blend_duration {
                    pw.player.prev_clip = None;
                    pw.player.prev_time = 0.0;
                    pw.player.blend_elapsed = 0.0;
                    pw.player.blend_duration = 0.0;
                    events.push(AnimEvent {
                        entity: pw.entity,
                        kind: AnimEventKind::TransitionComplete,
                        clip: primary_clip.name().to_string(),
                        name: prev_name,
                        clip_time: step.sample_time,
                    });
                }
            }
        }

        // 2d. Optional masked additive overlay clip.
        if let Some(ref a_name) = pw.player.additive_clip {
            let a_clip = lib.clip(a_name).expect("validated additive_clip");
            let mask = pw.player.additive_mask_root.as_ref().map(|root_name| {
                let ri = skel
                    .bone_index(root_name)
                    .expect("validated additive_mask_root");
                skel.subtree_mask(ri)
            });
            let a_delta = if pw.player.playing { dt } else { 0.0 };
            let a_step = advance_cursor(
                pw.player.additive_time,
                a_delta,
                a_clip.duration(),
                LoopMode::Loop,
            );
            pw.player.additive_time = a_step.new_cursor;
            if pw.player.additive_weight > 0.0 {
                let sample_t =
                    fold_sample_time(a_step.new_cursor, a_clip.duration(), LoopMode::Loop);
                a_clip.sample_into(skel, sample_t, false, &mut add_pose);
                clips_eval_delta += 1;
                let bones = skel.bones();
                for (i, bone) in bones.iter().enumerate() {
                    if mask.as_ref().is_none_or(|m| m[i]) {
                        local_pose.bones[i] = Trs::apply_additive(
                            local_pose.bones[i],
                            add_pose.bones[i],
                            bone.bind_local,
                            pw.player.additive_weight,
                        );
                    }
                }
            }
        }

        // 2e. Planar XZ root-motion world delta & optional Transform integration.
        // Vertical Y bob stays on the root bone inside `sample_into`, so zero `local_rm.y`
        // to avoid double-translating vertical motion onto `Transform.translation`.
        let planar_rm = Vec3::new(local_rm.x, 0.0, local_rm.z);
        let world_rm = canon_vec3(quat_rotate_vec3(pw.rot, planar_rm));
        pw.player.root_motion_delta = Vec3::new(
            dmath::clamp(world_rm.x, -1000.0, 1000.0),
            dmath::clamp(world_rm.y, -1000.0, 1000.0),
            dmath::clamp(world_rm.z, -1000.0, 1000.0),
        );
        if apply_rm && pw.has_transform {
            pw.pos = canon_vec3(Vec3::new(
                dmath::clamp(pw.pos.x + world_rm.x, -MAX_ANIM_COORD, MAX_ANIM_COORD),
                dmath::clamp(pw.pos.y + world_rm.y, -MAX_ANIM_COORD, MAX_ANIM_COORD),
                dmath::clamp(pw.pos.z + world_rm.z, -MAX_ANIM_COORD, MAX_ANIM_COORD),
            ));
        }

        // 2f. Flat forward kinematics pass (`LocalPose -> ModelPose`).
        skel.eval_model_pose(&local_pose, &mut model_pose);

        // 2g. Optional clean-room analytical 2-bone IK.
        if cfg.enable_ik
            && let Some(ref mut ik) = pw.ik
            && ik.enabled
        {
            let end_idx = skel
                .bone_index(&ik.end_bone)
                .expect("validated ik.end_bone");
            let (t_model, p_model) = if ik.target_in_world {
                let inv_r = quat_conjugate(pw.rot);
                (
                    quat_rotate_vec3(inv_r, ik.target - pw.pos),
                    quat_rotate_vec3(inv_r, ik.pole - pw.pos),
                )
            } else {
                (ik.target, ik.pole)
            };
            let res = solve_two_bone_ik(
                skel,
                &mut local_pose,
                &mut model_pose,
                end_idx,
                t_model,
                p_model,
                ik.weight,
                ik.max_stretch,
            )?;
            ik.last_error = canon_f32(dmath::clamp(res.target_error, 0.0, MAX_ANIM_COORD));
            ik.last_stretch_error = canon_f32(dmath::clamp(res.stretch_error, 0.0, MAX_ANIM_COORD));
            if ik.weight > 0.0 {
                active_ik_solves += 1;
                max_ik_target_error = dmath::max(max_ik_target_error, ik.last_error);
                max_ik_stretch = dmath::max(max_ik_stretch, ik.last_stretch_error);
            }
        }

        // 2h. Optional clamped yaw/pitch look-at constraint.
        if cfg.enable_look_at
            && let Some(ref la) = pw.look_at
            && la.enabled
        {
            let bone_idx = skel.bone_index(&la.bone).expect("validated look_at.bone");
            let t_model = if la.target_in_world {
                quat_rotate_vec3(quat_conjugate(pw.rot), la.target - pw.pos)
            } else {
                la.target
            };
            solve_look_at(
                skel,
                &mut local_pose,
                &mut model_pose,
                bone_idx,
                t_model,
                la.forward_axis,
                la.up_axis,
                la.max_yaw_deg,
                la.max_pitch_deg,
                la.weight,
            )?;
            if la.weight > 0.0 {
                active_look_ats += 1;
            }
        }

        // 2i. Optional fixed-substep secondary-motion spring bone.
        if cfg.enable_springs
            && let Some(ref mut sb) = pw.spring
            && sb.enabled
        {
            let bone_idx = skel.bone_index(&sb.bone).expect("validated spring.bone");
            step_spring_bone(
                skel,
                &mut local_pose,
                &mut model_pose,
                bone_idx,
                pw.pos,
                pw.rot,
                sb,
                dt,
                cfg.spring_substeps,
            )?;
            active_springs += 1;
        }

        // 2j. Canonicalize and validate poses against AnimPoseStore snapshot codec invariants,
        // then evaluate column-major skinning palette.
        for (bi, b) in local_pose.bones.iter_mut().enumerate() {
            *b = b
                .validated_with_bounds(
                    MAX_POSE_COORD,
                    MIN_POSE_SCALE,
                    MAX_POSE_SCALE,
                    &format!(
                        "entity {}:{} local_pose[{bi}]",
                        pw.entity.index, pw.entity.generation
                    ),
                )?
                .canonicalized();
        }
        for (bi, b) in model_pose.bones.iter_mut().enumerate() {
            *b = b
                .validated_with_bounds(
                    MAX_POSE_COORD,
                    MIN_POSE_SCALE,
                    MAX_POSE_SCALE,
                    &format!(
                        "entity {}:{} model_pose[{bi}]",
                        pw.entity.index, pw.entity.generation
                    ),
                )?
                .canonicalized();
        }
        skel.eval_skin_palette(&model_pose, &mut skin_palette);
        if skin_palette
            .matrices
            .iter()
            .any(|m| m.iter().any(|x| !x.is_finite()))
        {
            return Err(anim_err(format!(
                "entity {}:{} produced non-finite skinning matrix",
                pw.entity.index, pw.entity.generation
            )));
        }

        // 2k. Per-entity motion quality telemetry (bind flash, 1-frame bone jerk, planted foot slide & FootPlant).
        if pw.player.playing
            && primary_clip.has_non_bind_motion(skel, cfg.bind_flash_eps)
            && skel.max_deviation_from_bind(&local_pose) <= cfg.bind_flash_eps
        {
            bind_flashes_delta += 1;
        }

        let cur_positions: Vec<Vec3> = model_pose
            .bones
            .iter()
            .map(|b| canon_vec3(b.translation))
            .collect();
        let prev_state = poses.get(pw.entity).cloned();
        let same_skel = prev_state.as_ref().is_some_and(|st| {
            st.skeleton == skel.name() && st.prev_model_positions.len() == cur_positions.len()
        });

        let (next_frame_count, next_vels) = if same_skel && dt > 1e-6 {
            let prev = prev_state.as_ref().expect("checked same_skel");
            let mut cur_vels = Vec::with_capacity(cur_positions.len());
            for i in 0..cur_positions.len() {
                let raw_v = (cur_positions[i] - prev.prev_model_positions[i]) / dt;
                let v = canon_vec3(Vec3::new(
                    dmath::clamp(raw_v.x, -MAX_POSE_COORD, MAX_POSE_COORD),
                    dmath::clamp(raw_v.y, -MAX_POSE_COORD, MAX_POSE_COORD),
                    dmath::clamp(raw_v.z, -MAX_POSE_COORD, MAX_POSE_COORD),
                ));
                cur_vels.push(v);
            }
            if prev.frame_count >= 2 && prev.prev_model_velocities.len() == cur_vels.len() {
                jerk_samples_delta = jerk_samples_delta.saturating_add(1);
                for i in 0..cur_vels.len() {
                    let jerk = vec3_len(cur_vels[i] - prev.prev_model_velocities[i]);
                    if jerk.is_finite() {
                        max_bone_jerk = dmath::max(max_bone_jerk, jerk);
                    }
                }
            }
            (prev.frame_count.saturating_add(1).min(2), cur_vels)
        } else {
            (1u8, Vec::new())
        };

        let (lf_world, rf_world, next_left_lower) = if let Some((li, ri)) = foot_indices {
            let lf_model = model_pose.bones[li].translation;
            let rf_model = model_pose.bones[ri].translation;
            let lf = canon_vec3(pw.pos + quat_rotate_vec3(pw.rot, lf_model));
            let rf = canon_vec3(pw.pos + quat_rotate_vec3(pw.rot, rf_model));
            if !vec3_in_range(lf, -MAX_POSE_COORD, MAX_POSE_COORD)
                || !vec3_in_range(rf, -MAX_POSE_COORD, MAX_POSE_COORD)
            {
                return Err(anim_err(format!(
                    "entity {}:{} world foot coordinates exceed AnimPoseStore bounds",
                    pw.entity.index, pw.entity.generation
                )));
            }

            let prev_ll = if same_skel {
                prev_state.as_ref().and_then(|s| s.prev_left_lower)
            } else {
                None
            };
            let ll = match prev_ll {
                None => lf.y <= rf.y,
                Some(was_left) => {
                    let dy = lf.y - rf.y;
                    if was_left && dy > 0.02 {
                        events.push(AnimEvent {
                            entity: pw.entity,
                            kind: AnimEventKind::FootPlant,
                            clip: primary_clip.name().to_string(),
                            name: "right".to_string(),
                            clip_time: step.sample_time,
                        });
                        false
                    } else if !was_left && dy < -0.02 {
                        events.push(AnimEvent {
                            entity: pw.entity,
                            kind: AnimEventKind::FootPlant,
                            clip: primary_clip.name().to_string(),
                            name: "left".to_string(),
                            clip_time: step.sample_time,
                        });
                        true
                    } else {
                        was_left
                    }
                }
            };

            if same_skel
                && dt > 1e-6
                && let Some(ref prev) = prev_state
                && let (Some(prev_lf), Some(prev_rf)) =
                    (prev.prev_left_foot_world, prev.prev_right_foot_world)
            {
                foot_slide_samples_delta = foot_slide_samples_delta.saturating_add(1);
                let l_spd = horiz_len(lf - prev_lf) / dt;
                let r_spd = horiz_len(rf - prev_rf) / dt;
                // Only classify a foot as planted if the lower foot is near its bind-pose ground plane
                // (avoids false positives during airborne jump/tuck frames where both feet are lifted).
                let bind_floor_y = dmath::min(
                    skel.bind_model()[li].translation.y,
                    skel.bind_model()[ri].translation.y,
                );
                let min_model_y = dmath::min(lf_model.y, rf_model.y);
                let grounded = min_model_y <= bind_floor_y + cfg.foot_plant_height_eps;
                let slide_spd = if grounded {
                    let min_y = dmath::min(lf.y, rf.y);
                    let l_planted = lf.y <= min_y + cfg.foot_plant_height_eps;
                    let r_planted = rf.y <= min_y + cfg.foot_plant_height_eps;
                    match (l_planted, r_planted) {
                        (true, true) => dmath::min(l_spd, r_spd),
                        (true, false) => l_spd,
                        (false, true) => r_spd,
                        (false, false) => 0.0,
                    }
                } else {
                    0.0
                };
                if slide_spd.is_finite() {
                    max_foot_slide = dmath::max(max_foot_slide, slide_spd);
                }
            }

            (Some(lf), Some(rf), Some(ll))
        } else {
            (None, None, None)
        };

        // Sanity-check all ECS outputs stay finite and within reflected validation ranges before storing.
        if !vec3_in_range(pw.pos, -MAX_ANIM_COORD, MAX_ANIM_COORD)
            || !vec3_in_range(pw.player.root_motion_delta, -1000.0, 1000.0)
        {
            return Err(anim_err(format!(
                "entity {}:{} produced out-of-range animated pose/root motion",
                pw.entity.index, pw.entity.generation
            )));
        }

        poses.insert(
            pw.entity,
            EntityPoseState {
                skeleton: skel.name().to_string(),
                local: local_pose.clone(),
                model: model_pose.clone(),
                skin: skin_palette.clone(),
                frame_count: next_frame_count,
                prev_model_positions: cur_positions,
                prev_model_velocities: next_vels,
                prev_left_foot_world: lf_world,
                prev_right_foot_world: rf_world,
                prev_left_lower: next_left_lower,
            },
        );
    }

    // 3. Write back ONLY modified ECS rows so change stamps stay clean.
    {
        let mut xfs = ctx.write::<Transform>()?;
        for pw in &work {
            if pw.has_transform
                && pw.pos != pw.old_pos
                && let Some(mut xf) = xfs.get_mut(pw.entity)
            {
                xf.translation = pw.pos;
            }
        }
    }
    {
        let mut pls = ctx.write::<AnimPlayer>()?;
        for pw in &work {
            if pw.player != pw.old_player
                && let Some(mut dst) = pls.get_mut(pw.entity)
            {
                *dst = pw.player.clone();
            }
        }
    }
    {
        let mut iks = ctx.write::<AnimTwoBoneIk>()?;
        for pw in &work {
            if pw.ik != pw.old_ik
                && let Some(ref src) = pw.ik
                && let Some(mut dst) = iks.get_mut(pw.entity)
            {
                *dst = src.clone();
            }
        }
    }
    {
        let mut sbs = ctx.write::<AnimSpringBone>()?;
        for pw in &work {
            if pw.spring != pw.old_spring
                && let Some(ref src) = pw.spring
                && let Some(mut dst) = sbs.get_mut(pw.entity)
            {
                *dst = src.clone();
            }
        }
    }

    // 4. Persist updated `AnimPoseStore`, update `AnimTelemetry`, and emit events.
    *ctx.opaque_mut::<AnimPoseStore>()? = poses;

    let emitted = events.len() as u64;
    {
        let mut tel = ctx.res_mut::<AnimTelemetry>()?;
        let jerk = if max_bone_jerk.is_finite() {
            canon_f32(max_bone_jerk)
        } else {
            0.0
        };
        let slide = if max_foot_slide.is_finite() {
            canon_f32(max_foot_slide)
        } else {
            0.0
        };
        let ik_err = if max_ik_target_error.is_finite() {
            canon_f32(max_ik_target_error)
        } else {
            0.0
        };
        let ik_str = if max_ik_stretch.is_finite() {
            canon_f32(max_ik_stretch)
        } else {
            0.0
        };

        tel.steps = tel.steps.saturating_add(1);
        tel.active_players = work.len() as u32;
        tel.clips_evaluated = tel.clips_evaluated.saturating_add(clips_eval_delta);
        tel.active_ik_solves = active_ik_solves;
        tel.active_look_ats = active_look_ats;
        tel.active_springs = active_springs;
        tel.tracked_foot_players = tracked_foot_players;
        tel.events_emitted = tel.events_emitted.saturating_add(emitted);
        tel.bind_pose_frames = tel.bind_pose_frames.saturating_add(bind_flashes_delta);
        tel.jerk_samples = tel.jerk_samples.saturating_add(jerk_samples_delta);
        tel.foot_slide_samples = tel
            .foot_slide_samples
            .saturating_add(foot_slide_samples_delta);
        tel.max_bone_jerk = jerk;
        tel.peak_bone_jerk = dmath::max(tel.peak_bone_jerk, jerk);
        tel.max_foot_slide = slide;
        tel.peak_foot_slide = dmath::max(tel.peak_foot_slide, slide);
        tel.max_ik_target_error = ik_err;
        tel.max_ik_stretch = ik_str;
        tel.peak_ik_stretch = dmath::max(tel.peak_ik_stretch, ik_str);
    }

    for ev in events {
        ctx.send(ev)?;
    }

    Ok(())
}
