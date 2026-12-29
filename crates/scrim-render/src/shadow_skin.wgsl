// Clean-room Scrim skinned directional shadow depth shader (WGSL).
// Uses contiguous bind groups @group(0) (frame + instances) and @group(1)
// (dynamic uniform skin matrix palette) with zero sparse None holes.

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
    pbr_ext: vec4<f32>,
    surface_sss: vec4<f32>,
    surface_fuzz: vec4<f32>,
    contact_shading: vec4<f32>,
    contact_shading_ext: vec4<f32>,
    billboard: vec4<f32>,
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

@vertex
fn vs_shadow_skin(
    v: VertexIn,
    skin: SkinIn,
    @builtin(instance_index) inst_idx: u32,
) -> @builtin(position) vec4<f32> {
    let inst = instances[inst_idx];
    let m = (skin_mats[skin.joints.x] * skin.weights.x + skin_mats[skin.joints.y] * skin.weights.y)
        + (skin_mats[skin.joints.z] * skin.weights.z + skin_mats[skin.joints.w] * skin.weights.w);
    let pos_skin = (m * vec4<f32>(v.position, 1.0)).xyz;
    let world_pos = inst.model * vec4<f32>(pos_skin, 1.0);
    return frame.light_view_proj * world_pos;
}
