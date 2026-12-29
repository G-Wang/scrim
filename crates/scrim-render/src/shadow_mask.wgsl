// Clean-room Scrim alpha-cutout directional shadow shader (WGSL).
// Uses contiguous bind groups @group(0) (frame + instances) and @group(1)
// (shared material bind group layout) with zero sparse None holes.

struct PointLightGpu {
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
}

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_top: vec4<f32>,
    sky_horizon: vec4<f32>,
    ground_color: vec4<f32>,
    fog_color: vec4<f32>,
    point_lights: array<PointLightGpu, 32>,
    refl_params: vec4<f32>,
    time_params: vec4<f32>,  // x = elapsed_s, y = reserved (0.0), z = sun_shadow_normal_bias, w = sun_shadow_depth_bias
    cascade_light_view_proj: mat4x4<f32>,
    cascade_params: vec4<f32>,
    cascade_atlas: vec4<f32>,
    probe_pos_intensity: vec4<f32>,
    probe_box_min_flags: vec4<f32>,
    probe_box_max_mips: vec4<f32>,
    refraction_params: vec4<f32>,
    sun_filter_u_row: vec4<f32>,
    sun_filter_v_row: vec4<f32>,
    sun_filter_t_row: vec4<f32>,
    sun_filter_params: vec4<f32>,
    surface_field_u_row: vec4<f32>,
    surface_field_v_row: vec4<f32>,
    surface_field_params: vec4<f32>,
}

struct InstanceGpu {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    albedo: vec4<f32>,
    pbr: vec4<f32>,
    emissive: vec4<f32>,
    uv_transform: vec4<f32>,
    pbr_ext: vec4<f32>, // x = normal_scale, y = alpha_cutoff (-1 if None), z = has_normal_tex, w = has_uv_tex
    surface_sss: vec4<f32>,
    surface_fuzz: vec4<f32>,
    contact_shading: vec4<f32>,
    contact_shading_ext: vec4<f32>,
    billboard: vec4<f32>, // x = mode (0 = mesh, 1 = upright billboard), y = half_x, z = half_y, w = is_translucent
    surface_params: array<vec4<f32>, 4>,
    lightmap_uv_transform: vec4<f32>,
    lightmap_params: vec4<f32>,
    diffuse_irradiance_r: vec4<f32>,
    diffuse_irradiance_g: vec4<f32>,
    diffuse_irradiance_b: vec4<f32>,
    transmission_params: vec4<f32>,
    transmission_tint: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<storage, read> instances: array<InstanceGpu>;

@group(1) @binding(0)
var base_color_tex: texture_2d<f32>;

@group(1) @binding(1)
var material_sampler: sampler;

@group(2) @binding(0)
var<uniform> skin_mats: array<mat4x4<f32>, 256>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

struct SkinIn {
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
}

struct ShadowMaskOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) inst_idx: u32,
}

fn eval_upright_billboard_shadow(
    local_xy: vec2<f32>,
    center: vec3<f32>,
    half_xy: vec2<f32>,
    sun_xz: vec2<f32>,
) -> vec3<f32> {
    let m = max(abs(sun_xz.x), abs(sun_xz.y));
    let finite = (bitcast<u32>(m) & 0x7F800000u) != 0x7F800000u;
    var fwd_xz = vec2<f32>(0.0, 1.0);
    if m > 1e-4 && finite {
        let s = sun_xz / m;
        fwd_xz = s * inverseSqrt(dot(s, s));
    }
    let right = vec3<f32>(fwd_xz.y, 0.0, -fwd_xz.x);
    let up = vec3<f32>(0.0, 1.0, 0.0);
    return center + right * (local_xy.x * half_xy.x) + up * (local_xy.y * half_xy.y);
}

@vertex
fn vs_shadow_mask(v: VertexIn, @builtin(instance_index) inst_idx: u32) -> ShadowMaskOut {
    let inst = instances[inst_idx];
    var world_pos: vec3<f32>;
    if inst.billboard.x > 0.5 {
        world_pos = eval_upright_billboard_shadow(
            v.position.xy,
            inst.model[3].xyz,
            inst.billboard.yz,
            frame.sun_dir.xz,
        );
    } else {
        world_pos = (inst.model * vec4<f32>(v.position, 1.0)).xyz;
    }
    var out: ShadowMaskOut;
    out.clip_pos = frame.light_view_proj * vec4<f32>(world_pos, 1.0);
    // Untextured custom meshes may carry arbitrary finite UVs; zero them before interpolation.
    out.uv = select(vec2<f32>(0.0), v.uv, inst.pbr_ext.w > 0.5);
    out.inst_idx = inst_idx;
    return out;
}

@vertex
fn vs_shadow_mask_skin(
    v: VertexIn,
    skin: SkinIn,
    @builtin(instance_index) inst_idx: u32,
) -> ShadowMaskOut {
    let inst = instances[inst_idx];
    let m = (skin_mats[skin.joints.x] * skin.weights.x + skin_mats[skin.joints.y] * skin.weights.y)
        + (skin_mats[skin.joints.z] * skin.weights.z + skin_mats[skin.joints.w] * skin.weights.w);
    let pos_skin = (m * vec4<f32>(v.position, 1.0)).xyz;
    let world_pos = inst.model * vec4<f32>(pos_skin, 1.0);
    var out: ShadowMaskOut;
    out.clip_pos = frame.light_view_proj * world_pos;
    out.uv = select(vec2<f32>(0.0), v.uv, inst.pbr_ext.w > 0.5);
    out.inst_idx = inst_idx;
    return out;
}

@fragment
fn fs_shadow_mask(in: ShadowMaskOut) {
    let inst = instances[in.inst_idx];
    let tex_uv = in.uv * inst.uv_transform.xy + inst.uv_transform.zw;
    // Sample unconditionally before discard to preserve uniform control flow.
    let texel = textureSample(base_color_tex, material_sampler, tex_uv);
    let alpha = inst.albedo.w * texel.a;
    if inst.pbr_ext.y >= 0.0 && alpha < inst.pbr_ext.y {
        discard;
    }
}
