// Clean-room Scrim PBR/Lit + 3x3 PCF Shadow + Sky Backdrop + Fog shader (WGSL).
// Renders linear HDR lighting, applies ACES-like filmic tonemapping, and encodes
// sRGB once, in WGSL for Unorm targets or by the attachment for sRGB targets.

struct PointLightGpu {
    pos_range: vec4<f32>,       // xyz = world pos, w = range (> 0)
    color_intensity: vec4<f32>, // xyz = linear rgb, w = intensity
}

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = world eye, w = fog_density
    cam_right: vec4<f32>,    // xyz = right * aspect * tan(fov/2), w = skip_inline_fog (1 when hdr_pipeline && depth_fog)
    cam_up: vec4<f32>,       // xyz = up * tan(fov/2), w = planar_reflection_active (1 when Pass 1 samples @group(1) @binding(5))
    cam_fwd: vec4<f32>,      // xyz = forward (unit), w = hdr_linear_output (1 when hdr_pipeline or planar reflection pass)
    sun_dir: vec4<f32>,      // xyz = unit vector TOWARD sun, w = casts_shadow (0 or 1)
    sun_color: vec4<f32>,    // xyz = linear rgb, w = intensity
    sky_top: vec4<f32>,      // xyz = linear rgb, w = ambient_intensity
    sky_horizon: vec4<f32>,  // xyz = linear rgb, w = shadow_texel_size
    ground_color: vec4<f32>, // xyz = linear rgb, w = hardware sRGB conversion
    fog_color: vec4<f32>,    // xyz = linear rgb, w = point_light_count
    point_lights: array<PointLightGpu, 32>,
    refl_params: vec4<f32>,  // x = plane_y, y = clip_bias, z = clip_side (+1/-1 in Pass 0r, 0 in Pass 1), w = distortion_scale
    time_params: vec4<f32>,  // x = elapsed_s, y = reserved (0.0), z = sun_shadow_normal_bias, w = sun_shadow_depth_bias
    cascade_light_view_proj: mat4x4<f32>, // Split 0 near-cascade light view-proj (zero when inactive)
    cascade_params: vec4<f32>, // x = near_split_end_m (0 = disabled), y = blend_start_m, z = near_normal_bias, w = near_depth_bias
    cascade_atlas: vec4<f32>,  // x = far_u_offset (0 or 0.5), y = u_scale (1 or 0.5), z = 1 / atlas_w, w = 1 / atlas_h
    probe_pos_intensity: vec4<f32>, // xyz = probe world pos, w = intensity (0 = disabled)
    probe_box_min_flags: vec4<f32>, // xyz = box min, w = 1.0 if box projection enabled else 0.0
    probe_box_max_mips: vec4<f32>,  // xyz = box max, w = max mip index (mip_levels - 1)
    refraction_params: vec4<f32>,   // x = active (1 in Pass 1b when HDR refraction snapshots are bound), y = near, z = far, w = 0
    sun_filter_u_row: vec4<f32>,    // dot(vec4(world_pos, 1.0), sun_filter_u_row) -> aperture u in [0, 1]
    sun_filter_v_row: vec4<f32>,    // dot(vec4(world_pos, 1.0), sun_filter_v_row) -> aperture v in [0, 1]
    sun_filter_t_row: vec4<f32>,    // dot(vec4(world_pos, 1.0), sun_filter_t_row) -> ray distance t toward sun
    sun_filter_params: vec4<f32>,   // x = active (0/1), y = one_sided (0/1), zw = 0
    surface_field_u_row: vec4<f32>, // dot(vec4(world_pos, 1.0), surface_field_u_row) -> field u in [0, 1]
    surface_field_v_row: vec4<f32>, // dot(vec4(world_pos, 1.0), surface_field_v_row) -> field v in [0, 1]
    surface_field_params: vec4<f32>,// x = active (0/1), yzw = 0
}

struct InstanceGpu {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    albedo: vec4<f32>,   // linear rgba
    pbr: vec4<f32>,      // x = metallic, y = roughness, z = checker_scale, w = has_micro_detail_tex
    emissive: vec4<f32>, // xyz = linear emissive rgb, w = reflection_strength (0..=1)
    uv_transform: vec4<f32>, // xy = scale, zw = offset
    pbr_ext: vec4<f32>,  // x = normal_scale, y = alpha_cutoff (-1 if None), z = has_normal_tex, w = has_uv_tex_or_surface_shader
    surface_sss: vec4<f32>,  // x = sss_strength, y = sss_curvature, z = micro_detail_scale, w = micro_detail_strength
    surface_fuzz: vec4<f32>, // xyz = fuzz_color (linear), w = fuzz_strength
    contact_shading: vec4<f32>,     // x = blanch_intensity, y = shear_norm, z = crease_darkening, w = motion_fold_slope
    contact_shading_ext: vec4<f32>, // x = contact_ao_weight, y = tension_norm, z = subcutaneous_contrast, w = fold_frequency
    billboard: vec4<f32>,           // x = mode (0 = mesh, 1 = upright billboard), y = half_x, z = half_y, w = is_translucent
    surface_params: array<vec4<f32>, 4>,
    lightmap_uv_transform: vec4<f32>, // xy = scale, zw = offset
    lightmap_params: vec4<f32>,       // x = effective_intensity (0 if none), y = has_lm_uv1 (0/1), zw = 0
    diffuse_irradiance_r: vec4<f32>,  // linear L1 [nx, ny, nz, c] red irradiance
    diffuse_irradiance_g: vec4<f32>,  // linear L1 [nx, ny, nz, c] green irradiance
    diffuse_irradiance_b: vec4<f32>,  // linear L1 [nx, ny, nz, c] blue irradiance
    transmission_params: vec4<f32>,   // x = factor (0..=1), y = ior (1..=3), z = thickness (0..=16), w = 0
    transmission_tint: vec4<f32>,     // xyz = linear attenuation_color, w = inv_attenuation_distance (0 = constant tint)
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<storage, read> instances: array<InstanceGpu>;

struct PointShadowLight {
    face_vp: array<mat4x4<f32>, 6>,
    block_uv: vec4<f32>, // xy = block origin in atlas UV, zw = single-face tile size in atlas UV
    params: vec4<f32>,   // x = point_light_index, y = range, z = shadow_weight, w = near_clip
}

struct PointShadowUniforms {
    atlas_params: vec4<f32>,     // x = active_count (0..=4), y = 1 / atlas_w, z = 1 / atlas_h, w = normal_bias_world
    slot_table: vec4<u32>,       // x = 32-bit shadow mask, y = 2-bit slots [0..16), z = 2-bit slots [16..32), w = 0
    lights: array<PointShadowLight, 4>,
}

@group(1) @binding(0)
var shadow_map: texture_depth_2d;

@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

@group(1) @binding(2)
var pbr_lut_tex: texture_2d<f32>;

@group(1) @binding(3)
var point_shadow_atlas: texture_depth_2d;

@group(1) @binding(4)
var<uniform> point_shadows: PointShadowUniforms;

@group(1) @binding(5)
var planar_reflection_tex: texture_2d<f32>;

struct AreaLightGpu {
    center_two_sided: vec4<f32>, // xyz = world center, w = 1.0 if two_sided else 0.0
    right_hx: vec4<f32>,         // xyz = unit right * half_width, w = half_width (reserved metadata)
    up_hy: vec4<f32>,            // xyz = unit up * half_height, w = half_height (reserved metadata)
    normal_pad: vec4<f32>,       // xyz = unit emitting normal (+Z rotated), w = 0.0
    color_intensity: vec4<f32>,  // xyz = linear rgb, w = intensity
}

struct AreaLightUniforms {
    params: vec4<f32>,           // x = active_count (0..=8), yzw = 0
    lights: array<AreaLightGpu, 8>,
}

@group(1) @binding(6)
var surface_field_tex: texture_2d<f32>;

@group(1) @binding(7)
var<uniform> area_lights: AreaLightUniforms;

@group(1) @binding(8)
var reflection_probe_tex: texture_2d<f32>;

@group(1) @binding(9)
var opaque_color_tex: texture_2d<f32>;

@group(1) @binding(10)
var opaque_depth_tex: texture_depth_2d;

@group(1) @binding(11)
var sun_light_filter_tex: texture_2d<f32>;

@group(2) @binding(0)
var base_color_tex: texture_2d<f32>;

@group(2) @binding(1)
var material_sampler: sampler;

@group(2) @binding(2)
var normal_tex: texture_2d<f32>;

@group(2) @binding(3)
var metallic_roughness_tex: texture_2d<f32>;

@group(2) @binding(4)
var emissive_tex: texture_2d<f32>;

@group(2) @binding(5)
var micro_detail_tex: texture_2d<f32>;

@group(2) @binding(6)
var lightmap_tex: texture_2d<f32>;

@group(2) @binding(7)
var lightmap_sampler: sampler;

@group(3) @binding(0)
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

struct LightmapUvIn {
    @location(5) lightmap_uv: vec2<f32>,
}

struct BillboardBasis {
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
}

fn safe_normalize_xz(v: vec2<f32>, eps: f32) -> vec3<f32> {
    let m = max(abs(v.x), abs(v.y));
    let finite = (bitcast<u32>(m) & 0x7F800000u) != 0x7F800000u;
    if !(m > eps) || !finite {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let s = v / m;
    let n = s * inverseSqrt(dot(s, s));
    return vec3<f32>(n.x, n.y, 1.0);
}

fn eval_upright_billboard(
    local_xy: vec2<f32>,
    center: vec3<f32>,
    half_xy: vec2<f32>,
    target_xz: vec2<f32>,
    fallback_right_xz: vec2<f32>,
) -> BillboardBasis {
    var fwd_xz: vec2<f32>;
    let primary = safe_normalize_xz(target_xz, 1e-4);
    if primary.z > 0.5 {
        fwd_xz = primary.xy;
    } else {
        // Pole fallback: align card horizontal right (+X) with camera horizontal right (+cam_right.xz).
        let fb = safe_normalize_xz(fallback_right_xz, 1e-4);
        if fb.z > 0.5 {
            fwd_xz = vec2<f32>(-fb.y, fb.x);
        } else {
            fwd_xz = vec2<f32>(0.0, 1.0);
        }
    }
    let right = vec3<f32>(fwd_xz.y, 0.0, -fwd_xz.x);
    let up = vec3<f32>(0.0, 1.0, 0.0);
    var out: BillboardBasis;
    out.world_pos = center + right * (local_xy.x * half_xy.x) + up * (local_xy.y * half_xy.y);
    out.world_normal = vec3<f32>(fwd_xz.x, 0.0, fwd_xz.y);
    return out;
}

// ---------- Pass 0: Directional Shadow Map ----------

@vertex
fn vs_shadow(v: VertexIn, @builtin(instance_index) inst_idx: u32) -> @builtin(position) vec4<f32> {
    let inst = instances[inst_idx];
    var world_pos: vec3<f32>;
    if inst.billboard.x > 0.5 {
        // Shadow passes orient upright billboards toward the directional sun (camera-independent).
        let b = eval_upright_billboard(
            v.position.xy,
            inst.model[3].xyz,
            inst.billboard.yz,
            frame.sun_dir.xz,
            vec2<f32>(0.0, 0.0),
        );
        world_pos = b.world_pos;
    } else {
        world_pos = (inst.model * vec4<f32>(v.position, 1.0)).xyz;
    }
    return frame.light_view_proj * vec4<f32>(world_pos, 1.0);
}

// ---------- Pass 1a: Full-Screen Sky Backdrop ----------

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vid];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(p, 0.999999, 1.0);
    out.ndc = p;
    return out;
}

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let clean = select(vec3<f32>(0.0), c, c >= vec3<f32>(0.0));
    return clamp(clean, vec3<f32>(0.0), vec3<f32>(65504.0));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let v = sanitize_hdr(x);
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((v * (a * v + b)) / (v * (c * v + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let cl = clamp(c, 0.0, 1.0);
    if cl <= 0.0031308 {
        return cl * 12.92;
    }
    return 1.055 * pow(cl, 1.0 / 2.4) - 0.055;
}

fn encode_target(rgb: vec3<f32>) -> vec3<f32> {
    if frame.ground_color.w > 0.5 {
        return rgb;
    }
    return vec3<f32>(
        linear_to_srgb_channel(rgb.x),
        linear_to_srgb_channel(rgb.y),
        linear_to_srgb_channel(rgb.z),
    );
}

fn eval_sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    let up_t = clamp(dir.y, 0.0, 1.0);
    let down_t = clamp(-dir.y, 0.0, 1.0);
    let up_curve = select(0.0, pow(max(up_t, 1e-6), 0.6), up_t > 0.0);
    let down_curve = sqrt(down_t);
    var sky = mix(frame.sky_horizon.xyz, frame.sky_top.xyz, up_curve);
    sky = mix(sky, frame.ground_color.xyz, down_curve);
    return sky;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let dir = normalize(
        frame.cam_fwd.xyz + in.ndc.x * frame.cam_right.xyz + in.ndc.y * frame.cam_up.xyz
    );
    let sky = eval_sky_radiance(dir);

    // Subtle sun disk & atmospheric halo via repeated squaring (zero-safe, cross-GPU consistent)
    let sun_dot = max(dot(dir, frame.sun_dir.xyz), 0.0);
    let s2 = sun_dot * sun_dot;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;
    let s32 = s16 * s16;
    let s64 = s32 * s32;
    let s128 = s64 * s64;
    let s256 = s128 * s128;
    let halo = s32 * 0.25 + s256 * 0.9;
    let hdr = sanitize_hdr(sky + frame.sun_color.xyz * halo * min(frame.sun_color.w, 3.0) * 0.35);
    if frame.cam_fwd.w > 0.5 {
        return vec4<f32>(hdr, 1.0);
    }
    return vec4<f32>(encode_target(tonemap_aces(hdr)), 1.0);
}

// ---------- Pass 1b: Main Lit PBR + 3x3 PCF Shadows ----------

struct MainOut {
    // The selected-depth and opaque pipelines must agree at zero threshold.
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) inst_idx: u32,
    @location(4) local_pos: vec3<f32>,
    @location(5) lightmap_uv: vec2<f32>,
}

fn safe_normalize_normal(n_raw: vec3<f32>) -> vec3<f32> {
    let n_max = max(abs(n_raw.x), max(abs(n_raw.y), abs(n_raw.z)));
    let n_scaled = n_raw / max(n_max, 1e-37);
    let n_scaled_len = length(n_scaled);
    return select(
        vec3<f32>(0.0, 1.0, 0.0),
        n_scaled / max(n_scaled_len, 1e-6),
        n_max > 0.0 && n_scaled_len > 1e-6,
    );
}

@vertex
fn vs_main(
    v: VertexIn,
    lm: LightmapUvIn,
    @builtin(instance_index) inst_idx: u32,
) -> MainOut {
    let inst = instances[inst_idx];
    var world_pos: vec3<f32>;
    var world_n: vec3<f32>;
    var local_pos: vec3<f32>;
    if inst.billboard.x > 0.5 {
        let center = inst.model[3].xyz;
        let b = eval_upright_billboard(
            v.position.xy,
            center,
            inst.billboard.yz,
            frame.camera_pos.xz - center.xz,
            frame.cam_right.xz,
        );
        world_pos = b.world_pos;
        world_n = b.world_normal;
        local_pos = vec3<f32>(v.position.xy * inst.billboard.yz, 0.0);
    } else {
        world_pos = (inst.model * vec4<f32>(v.position, 1.0)).xyz;
        let n_raw = (inst.normal_mat * vec4<f32>(v.normal, 0.0)).xyz;
        world_n = safe_normalize_normal(n_raw);
        local_pos = v.position;
    }
    var out: MainOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    // Untextured custom meshes may have arbitrary finite UVs. Keep such
    // varyings out of interpolation and sampling even for neutral fallbacks.
    out.uv = select(vec2<f32>(0.0), v.uv, inst.pbr_ext.w > 0.5);
    out.inst_idx = inst_idx;
    out.local_pos = local_pos;
    let raw_lm_uv = select(v.uv, lm.lightmap_uv, inst.lightmap_params.y > 0.5);
    out.lightmap_uv = select(
        vec2<f32>(0.0),
        raw_lm_uv * inst.lightmap_uv_transform.xy + inst.lightmap_uv_transform.zw,
        inst.lightmap_params.x > 0.0,
    );
    return out;
}

@vertex
fn vs_main_skin(
    v: VertexIn,
    skin: SkinIn,
    lm: LightmapUvIn,
    @builtin(instance_index) inst_idx: u32,
) -> MainOut {
    let inst = instances[inst_idx];
    // Pairwise blend matching CPU mesh::skin::blend.
    let m = (skin_mats[skin.joints.x] * skin.weights.x + skin_mats[skin.joints.y] * skin.weights.y)
        + (skin_mats[skin.joints.z] * skin.weights.z + skin_mats[skin.joints.w] * skin.weights.w);
    let pos_skin = (m * vec4<f32>(v.position, 1.0)).xyz;

    // Exact cofactor of the blended 3x3 linear part: columns are c1 x c2, c2 x c0, c0 x c1.
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let cof0 = cross(c1, c2);
    let cof1 = cross(c2, c0);
    let cof2 = cross(c0, c1);
    let n_cof = cof0 * v.normal.x + cof1 * v.normal.y + cof2 * v.normal.z;
    let n_skin = safe_normalize_normal(n_cof);

    let world_pos = (inst.model * vec4<f32>(pos_skin, 1.0)).xyz;
    let world_n = safe_normalize_normal((inst.normal_mat * vec4<f32>(n_skin, 0.0)).xyz);
    var out: MainOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    out.uv = select(vec2<f32>(0.0), v.uv, inst.pbr_ext.w > 0.5);
    out.inst_idx = inst_idx;
    out.local_pos = v.position;
    let raw_lm_uv = select(v.uv, lm.lightmap_uv, inst.lightmap_params.y > 0.5);
    out.lightmap_uv = select(
        vec2<f32>(0.0),
        raw_lm_uv * inst.lightmap_uv_transform.xy + inst.lightmap_uv_transform.zw,
        inst.lightmap_params.x > 0.0,
    );
    return out;
}

const SCRIM_PI: f32 = 3.14159265359;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(SCRIM_PI * denom * denom, 1e-10);
}

fn geometry_schlick_ggx(n_dot_x: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = clamp(1.0 - cos_theta, 0.0, 1.0);
    let f2 = f * f;
    let f5 = f2 * f2 * f;
    return f0 + (vec3<f32>(1.0) - f0) * f5;
}

// Karis (2014) analytic split-sum specular IBL BRDF approximation (adapted from
// gokayfem/glsl-studies fn-189, MIT; see THIRD_PARTY.md).
fn env_brdf_approx(roughness: f32, n_dot_v: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

// Exact ClampToEdge 4-tap bilinear lookup into rows [0, 65) x cols [0, 129) of the
// packed 129x193 Rgba16Float PBR LUT (pre-integrated skin SSS delta) using textureLoad
// (zero extra sampler, valid in non-uniform flow, works identically regardless of f16 filterability).
fn sample_sss_delta(n_dot_l: f32, curvature: f32) -> vec3<f32> {
    let max_x = 128;
    let max_y = 64;
    let u = clamp(n_dot_l * 0.5 + 0.5, 0.0, 1.0) * f32(max_x);
    let v = clamp(curvature, 0.0, 1.0) * f32(max_y);
    let x0 = clamp(i32(floor(u)), 0, max_x);
    let y0 = clamp(i32(floor(v)), 0, max_y);
    let x1 = min(x0 + 1, max_x);
    let y1 = min(y0 + 1, max_y);
    let fx = clamp(u - f32(x0), 0.0, 1.0);
    let fy = clamp(v - f32(y0), 0.0, 1.0);
    let c00 = textureLoad(pbr_lut_tex, vec2<i32>(x0, y0), 0).rgb;
    let c10 = textureLoad(pbr_lut_tex, vec2<i32>(x1, y0), 0).rgb;
    let c01 = textureLoad(pbr_lut_tex, vec2<i32>(x0, y1), 0).rgb;
    let c11 = textureLoad(pbr_lut_tex, vec2<i32>(x1, y1), 0).rgb;
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

// Tapered quadratic-Gaussian crease/tendon relief slope with pixel-footprint
// anti-aliasing widening (adapted from azakhary/humanoit, MIT; see THIRD_PARTY.md).
fn motion_fold_slope(p: vec2<f32>, half_len: f32, width: f32, depth: f32, footprint: f32) -> vec2<f32> {
    let inv_hl = 1.0 / max(half_len, 1e-4);
    let u = clamp(p.x * inv_hl, -1.0, 1.0);
    let end_taper = max(1.0 - u * u, 0.0);
    let end_taper_dx = -2.0 * u * inv_hl * select(0.0, 1.0, abs(p.x) < half_len);
    let aa_w = max(sqrt(width * width + footprint * footprint), 1e-4);
    let y_norm = p.y / aa_w;
    let exponent = -0.5 * y_norm * y_norm;
    if exponent <= -80.0 {
        return vec2<f32>(0.0);
    }
    let gauss = exp(exponent);
    let sx = depth * end_taper_dx * gauss;
    let sy = -depth * end_taper * (y_norm / aa_w) * gauss;
    return vec2<f32>(sx, sy);
}

fn eval_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let vl = v + l;
    let vl_len = length(vl);
    let h = select(n, vl / max(vl_len, 1e-6), vl_len > 1e-6);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let ndf = distribution_ggx(n_dot_h, roughness);
    let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fres = fresnel_schlick(v_dot_h, f0);

    let spec = (ndf * geom * fres) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = (vec3<f32>(1.0) - fres) * (1.0 - metallic);
    let diff = kd * albedo / SCRIM_PI;
    return (diff + spec) * radiance * n_dot_l;
}

fn eval_light_with_sss(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    radiance: vec3<f32>,
    sss_strength: f32,
    sss_curvature: f32,
) -> vec3<f32> {
    var contrib = eval_brdf(n, v, l, albedo, metallic, roughness, f0, radiance);
    if sss_strength > 0.0 {
        let delta = sample_sss_delta(dot(n, l), sss_curvature);
        let sss_term = albedo * (1.0 - metallic) * (delta / SCRIM_PI) * sss_strength * radiance;
        contrib = max(contrib + sss_term, vec3<f32>(0.0));
    }
    return contrib;
}

fn perturb_normal(
    geo_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    normal_texel: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    // glTF 2.0 §3.9.3 tangent-space normal map: +X right (+∇U), +Y up (-∇V), +Z out.
    // Guard outward hemisphere so malformed/uninitialized texels (B <= 127) never flip
    // the shading normal inside-out.
    let raw_z = normal_texel.z * 2.0 - 1.0;
    if raw_z <= 0.0 {
        return geo_n;
    }
    // Cap effective scale well below FTZ subnormal reciprocal limits while preserving
    // arbitrarily steep grazing normal perturbations without Inf/NaN.
    let raw_xy = normal_texel.xy * 2.0 - vec2<f32>(1.0);
    let eff_scale = min(normal_scale, 1e18);
    let ts_raw = vec3<f32>(raw_xy * eff_scale, raw_z);
    let ts_max = max(abs(ts_raw.x), max(abs(ts_raw.y), abs(ts_raw.z)));
    let ts_scaled = ts_raw / max(ts_max, 1e-30);
    let ts_len = length(ts_scaled);
    let ts_n = select(
        vec3<f32>(0.0, 0.0, 1.0),
        ts_scaled / max(ts_len, 1e-6),
        ts_max > 0.0 && ts_len > 1e-6,
    );

    // Christian Schüler cotangent frame from screen-space derivatives.
    // In WebGPU/WGSL, dpdx = screen +right and dpdy = screen +down, so
    // dot(cross(dp2, dp1), geo_n) > 0 for front-facing triangles.
    // dp2perp = cross(geo_n, dp2), dp1perp = cross(dp1, geo_n) align t with +∇U
    // and negate b so +G points toward -∇V (up in top-left-origin texture space).
    let dp2perp = cross(geo_n, dp2);
    let dp1perp = cross(dp1, geo_n);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = -(dp2perp * duv1.y + dp1perp * duv2.y);

    let max_len_sq = max(dot(t, t), dot(b, b));
    if !(max_len_sq > 1e-20 && max_len_sq < 1e30) {
        return geo_n;
    }
    let scale = inverseSqrt(max_len_sq);
    let perturbed = t * (scale * ts_n.x) + b * (scale * ts_n.y) + geo_n * ts_n.z;
    let p_len = length(perturbed);
    return select(geo_n, perturbed / max(p_len, 1e-6), p_len > 1e-6);
}

struct ShadowTileEval {
    visibility: f32,
    in_bounds: bool,
}

fn eval_shadow_tile_pcf(
    light_vp: mat4x4<f32>,
    world_pos: vec3<f32>,
    world_n: vec3<f32>,
    normal_bias: f32,
    depth_bias: f32,
    u_offset: f32,
    u_scale: f32,
    bounds_margin: f32,
) -> ShadowTileEval {
    let biased_pos = world_pos + world_n * normal_bias;
    let light_clip = light_vp * vec4<f32>(biased_pos, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-6);
    let ndc = light_clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let z = ndc.z;

    let lo_b = bounds_margin;
    let hi_b = 1.0 - bounds_margin;
    let in_bounds = uv.x >= lo_b && uv.x <= hi_b
        && uv.y >= lo_b && uv.y <= hi_b
        && z >= 0.0 && z <= 1.0;

    let texel = frame.cascade_atlas.zw;
    // Half-texel clamp inside the active atlas tile prevents bilinear cross-split bleed
    // across the Split 0 / Split 1 seam (u = 0.5) while keeping single-map [0, 1] exact.
    let half_u = select(0.0, 0.5 * texel.x, u_scale < 0.75);
    let u_min = u_offset + half_u;
    let u_max = u_offset + u_scale - half_u;
    let atlas_uv = vec2<f32>(
        clamp(u_offset + clamp(uv.x, 0.0, 1.0) * u_scale, u_min, u_max),
        clamp(uv.y, 0.0, 1.0),
    );
    let safe_z = clamp(z - depth_bias, 0.0, 1.0);

    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_uv = vec2<f32>(
                clamp(atlas_uv.x + f32(dx) * texel.x, u_min, u_max),
                clamp(atlas_uv.y + f32(dy) * texel.y, 0.0, 1.0),
            );
            sum = sum + textureSampleCompareLevel(
                shadow_map,
                shadow_sampler,
                tap_uv,
                safe_z,
            );
        }
    }
    return ShadowTileEval(sum / 9.0, in_bounds);
}

// Opt-in world-space projected RGB filter ("cookie" / "gobo", Issue #222).
// Returns (1, 1, 1) outside the bounded aperture, sunward of one-sided apertures,
// on non-finite coordinates, or when inactive (`sun_filter_params.x < 0.5`).
fn sample_sun_light_filter(world_pos: vec3<f32>) -> vec3<f32> {
    if frame.sun_filter_params.x < 0.5 {
        return vec3<f32>(1.0);
    }
    let p = vec4<f32>(world_pos, 1.0);
    let u = dot(p, frame.sun_filter_u_row);
    let v = dot(p, frame.sun_filter_v_row);
    let t = dot(p, frame.sun_filter_t_row);
    let in_side = frame.sun_filter_params.y <= 0.5 || t >= 0.0;
    if !(in_side && u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
        return vec3<f32>(1.0);
    }
    return clamp(
        textureSampleLevel(sun_light_filter_tex, lightmap_sampler, vec2<f32>(u, v), 0.0).rgb,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

// Opt-in world-space linear simulation field exposed via `SurfaceInput.field` (Issue #224).
// Returns `vec4(0.0)` when inactive (`surface_field_params.x < 0.5`) or on non-finite UVs;
// otherwise projects `world_pos` orthogonally onto the planar domain and samples
// `@group(1) @binding(6)` with bilinear `ClampToEdge` filtering (`lightmap_sampler`).
fn sample_surface_field(world_pos: vec3<f32>) -> vec4<f32> {
    if frame.surface_field_params.x < 0.5 {
        return vec4<f32>(0.0);
    }
    let p = vec4<f32>(world_pos, 1.0);
    let u = dot(p, frame.surface_field_u_row);
    let v = dot(p, frame.surface_field_v_row);
    let u_fin = (bitcast<u32>(u) & 0x7F800000u) != 0x7F800000u;
    let v_fin = (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
    if !(u_fin && v_fin) {
        return vec4<f32>(0.0);
    }
    let uv = clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(surface_field_tex, lightmap_sampler, uv, 0.0);
}

fn sample_shadow_pcf(world_pos: vec3<f32>, world_n: vec3<f32>) -> f32 {
    if frame.sun_dir.w <= 0.5 {
        return 1.0;
    }
    let near_end = frame.cascade_params.x;
    if near_end > 0.0 {
        let view_z = dot(world_pos - frame.camera_pos.xyz, frame.cam_fwd.xyz);
        if view_z >= 0.0 && view_z <= near_end {
            // Inset Split 0 bounds by 1.5 split texels so border fragments fall back cleanly to Split 1.
            let near_margin = min(1.5 * frame.cascade_atlas.w, 0.25);
            let near_eval = eval_shadow_tile_pcf(
                frame.cascade_light_view_proj,
                world_pos,
                world_n,
                frame.cascade_params.z,
                frame.cascade_params.w,
                0.0,
                frame.cascade_atlas.y,
                near_margin,
            );
            if near_eval.in_bounds {
                let blend_start = frame.cascade_params.y;
                if view_z > blend_start && near_end > blend_start {
                    let far_eval = eval_shadow_tile_pcf(
                        frame.light_view_proj,
                        world_pos,
                        world_n,
                        frame.time_params.z,
                        frame.time_params.w,
                        frame.cascade_atlas.x,
                        frame.cascade_atlas.y,
                        0.0,
                    );
                    let far_vis = select(1.0, far_eval.visibility, far_eval.in_bounds);
                    let t = clamp((view_z - blend_start) / (near_end - blend_start), 0.0, 1.0);
                    return mix(near_eval.visibility, far_vis, t);
                }
                return near_eval.visibility;
            }
        }
    }
    let far_eval = eval_shadow_tile_pcf(
        frame.light_view_proj,
        world_pos,
        world_n,
        frame.time_params.z,
        frame.time_params.w,
        frame.cascade_atlas.x,
        frame.cascade_atlas.y,
        0.0,
    );
    return select(1.0, far_eval.visibility, far_eval.in_bounds);
}

// Headroom Z. Prime only unmasked, opaque geometry. Mirror clipping must
// use the actual interpolated height like fs_main. A CPU world bound can
// lose the scale of cancelling terms in the model transform. Skip marginal
// fragments as well, including the scale of the inputs in the safety gap.
@fragment
fn scrim_hook_fs_bound(in: MainOut) -> @builtin(frag_depth) f32 {
    if abs(frame.refl_params.z) > 0.5 {
        let signed_dist = (in.world_pos.y - frame.refl_params.x) * frame.refl_params.z;
        let model = instances[in.inst_idx].model;
        let row = vec4<f32>(model[0].y, model[1].y, model[2].y, model[3].y);
        let scale = dot(abs(row), vec4<f32>(abs(in.local_pos), 1.0)) +
            abs(in.world_pos.y) + abs(frame.refl_params.x);
        if !(signed_dist + frame.refl_params.y > 0.0001 + 0.000008 * scale) {
            return 1.0;
        }
    }
    // A tie would fail the original strict Less test. Leave the depth at
    // clear if rounding eats the gap. See proofs/Headroom.lean.
    let z = in.clip_pos.z;
    let trial = min(1.0, z + 0.00001);
    return select(1.0, trial, z >= 0.0 && trial > z);
}

// Same coverage and vertex path as the opaque pass. There is no
// lighting or color attachment when resolving a selected silhouette.
@fragment
fn fs_selected_depth(in: MainOut) {
    let inst = instances[in.inst_idx];
    let uv = in.uv * inst.uv_transform.xy + inst.uv_transform.zw;
    let alpha = inst.albedo.w * textureSample(base_color_tex, material_sampler, uv).a;
    if inst.pbr_ext.y >= 0.0 && alpha < inst.pbr_ext.y {
        discard;
    }
}

fn sample_point_shadow_pcf(
    ps_slot: u32,
    world_pos: vec3<f32>,
    world_n: vec3<f32>,
    light_pos: vec3<f32>,
    dist: f32,
) -> f32 {
    // World-space normal offset scales gently with distance; perspective depth stays near-exact
    // without reusing the sun's large orthographic NDC bias.
    let bias_scale = point_shadows.atlas_params.w + 0.005 * dist;
    let biased_pos = world_pos + world_n * bias_scale;
    let d = biased_pos - light_pos;
    let ad = abs(d);
    var face: u32 = 4u;
    if ad.x >= ad.y && ad.x >= ad.z {
        face = select(1u, 0u, d.x >= 0.0);
    } else if ad.y >= ad.z {
        face = select(3u, 2u, d.y >= 0.0);
    } else {
        face = select(5u, 4u, d.z >= 0.0);
    }

    let clip = point_shadows.lights[ps_slot].face_vp[face] * vec4<f32>(biased_pos, 1.0);
    if clip.w <= 1e-6 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if ndc.z < 0.0 || ndc.z > 1.0 || local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 {
        return 1.0;
    }

    let local_col = f32(face % 3u);
    let local_row = f32(face / 3u);
    let block_uv = point_shadows.lights[ps_slot].block_uv;
    let tile_size = block_uv.zw;
    let tile_origin = block_uv.xy + vec2<f32>(local_col, local_row) * tile_size;
    let texel = point_shadows.atlas_params.yz;
    let half_tex = texel * 0.5;
    let tile_min = tile_origin + half_tex;
    let tile_max = tile_origin + tile_size - half_tex;
    let base_uv = tile_origin + local_uv * tile_size;
    let safe_z = clamp(ndc.z - 0.0001, 0.0, 1.0);

    // `textureSampleCompareLevel` is legal inside non-uniform per-light control flow.
    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let sample_uv = clamp(base_uv + vec2<f32>(f32(dx), f32(dy)) * texel, tile_min, tile_max);
            sum = sum + textureSampleCompareLevel(
                point_shadow_atlas,
                shadow_sampler,
                sample_uv,
                safe_z,
            );
        }
    }
    let vis = sum / 9.0;
    let weight = clamp(point_shadows.lights[ps_slot].params.z, 0.0, 1.0);
    return mix(1.0, vis, weight);
}

// Manual 4-tap bilinear fetch on non-filterable Rgba16Float planar reflection target
// (zero extra samplers, WebGPU downlevel_defaults compatible without FLOAT32_FILTERABLE).
fn sample_planar_reflection_mip(uv: vec2<f32>, mip: i32) -> vec3<f32> {
    let dims = textureDimensions(planar_reflection_tex, mip);
    let max_coord = vec2<i32>(max(i32(dims.x) - 1, 0), max(i32(dims.y) - 1, 0));
    let fcoord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(dims) - vec2<f32>(0.5);
    let c0 = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(c0), vec2<f32>(0.0), vec2<f32>(1.0));
    let p00 = clamp(c0, vec2<i32>(0), max_coord);
    let p10 = clamp(c0 + vec2<i32>(1, 0), vec2<i32>(0), max_coord);
    let p01 = clamp(c0 + vec2<i32>(0, 1), vec2<i32>(0), max_coord);
    let p11 = clamp(c0 + vec2<i32>(1, 1), vec2<i32>(0), max_coord);
    let s00 = textureLoad(planar_reflection_tex, p00, mip).rgb;
    let s10 = textureLoad(planar_reflection_tex, p10, mip).rgb;
    let s01 = textureLoad(planar_reflection_tex, p01, mip).rgb;
    let s11 = textureLoad(planar_reflection_tex, p11, mip).rgb;
    return mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
}

fn sample_planar_reflection(uv: vec2<f32>, roughness: f32) -> vec3<f32> {
    let levels = textureNumLevels(planar_reflection_tex);
    if levels <= 1u {
        return sample_planar_reflection_mip(uv, 0);
    }
    let max_mip = i32(levels - 1u);
    let r_norm = clamp((roughness - 0.04) / 0.96, 0.0, 1.0);
    let lod = r_norm * sqrt(r_norm) * f32(max_mip);
    let mip0 = clamp(i32(floor(lod)), 0, max_mip);
    let t = clamp(lod - f32(mip0), 0.0, 1.0);
    let c0 = sample_planar_reflection_mip(uv, mip0);
    if t <= 1e-4 || mip0 >= max_mip {
        return c0;
    }
    let c1 = sample_planar_reflection_mip(uv, mip0 + 1);
    return mix(c0, c1, t);
}

// ---------- Opt-in Stateless Baked 2D Octahedral Reflection Probe (Issue #146) ----------

// +Y-up octahedral projection (Cigolle et al., JCGT 2014) matching `octahedral_encode` in Rust.
fn oct_encode(dir: vec3<f32>) -> vec2<f32> {
    let l1 = abs(dir.x) + abs(dir.y) + abs(dir.z);
    if !(l1 > 1e-12) || (bitcast<u32>(l1) & 0x7F800000u) == 0x7F800000u {
        return vec2<f32>(0.5, 0.5);
    }
    var ox = dir.x / l1;
    var oz = dir.z / l1;
    if dir.y < 0.0 {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sz = select(-1.0, 1.0, oz >= 0.0);
        let nx = (1.0 - abs(oz)) * sx;
        let nz = (1.0 - abs(ox)) * sz;
        ox = nx;
        oz = nz;
    }
    return clamp(vec2<f32>(ox, oz) * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

// Seamless octahedral border wrap across all four edges and all four -Y-pole corners.
fn oct_wrap_texel(coord: vec2<i32>, size: i32) -> vec2<i32> {
    let last = max(size - 1, 0);
    var c = coord;
    if c.x < 0 {
        c.x = 0;
        c.y = last - c.y;
    } else if c.x > last {
        c.x = last;
        c.y = last - c.y;
    }
    if c.y < 0 {
        c.y = 0;
        c.x = last - c.x;
    } else if c.y > last {
        c.y = last;
        c.x = last - c.x;
    }
    return clamp(c, vec2<i32>(0), vec2<i32>(last));
}

// Lagarde (2012) parallax-corrected box projection inside `box_bounds` with graceful
// fallback to unprojected `refl_dir` for fragments outside the box or on degenerate hits.
fn box_project_probe_dir(world_pos: vec3<f32>, refl_dir: vec3<f32>) -> vec3<f32> {
    if frame.probe_box_min_flags.w < 0.5 {
        return refl_dir;
    }
    let bmin = frame.probe_box_min_flags.xyz;
    let bmax = frame.probe_box_max_mips.xyz;
    let eps = vec3<f32>(1e-3);
    if any(world_pos < bmin - eps) || any(world_pos > bmax + eps) {
        return refl_dir;
    }
    var tx = 1e30;
    if abs(refl_dir.x) > 1e-6 {
        tx = max((bmin.x - world_pos.x) / refl_dir.x, (bmax.x - world_pos.x) / refl_dir.x);
    }
    var ty = 1e30;
    if abs(refl_dir.y) > 1e-6 {
        ty = max((bmin.y - world_pos.y) / refl_dir.y, (bmax.y - world_pos.y) / refl_dir.y);
    }
    var tz = 1e30;
    if abs(refl_dir.z) > 1e-6 {
        tz = max((bmin.z - world_pos.z) / refl_dir.z, (bmax.z - world_pos.z) / refl_dir.z);
    }
    let t_hit = min(tx, min(ty, tz));
    if !(t_hit > 0.0) || t_hit >= 1e29 || (bitcast<u32>(t_hit) & 0x7F800000u) == 0x7F800000u {
        return refl_dir;
    }
    let hit_pos = world_pos + refl_dir * t_hit;
    let corr = hit_pos - frame.probe_pos_intensity.xyz;
    let corr_len_sq = dot(corr, corr);
    if !(corr_len_sq > 1e-12) || (bitcast<u32>(corr_len_sq) & 0x7F800000u) == 0x7F800000u {
        return refl_dir;
    }
    return corr * inverseSqrt(corr_len_sq);
}

fn sample_reflection_probe_mip(uv: vec2<f32>, mip: i32) -> vec3<f32> {
    let dims = textureDimensions(reflection_probe_tex, mip);
    let size = i32(dims.x);
    let fcoord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(dims) - vec2<f32>(0.5);
    let c0 = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(c0), vec2<f32>(0.0), vec2<f32>(1.0));
    let p00 = oct_wrap_texel(c0, size);
    let p10 = oct_wrap_texel(c0 + vec2<i32>(1, 0), size);
    let p01 = oct_wrap_texel(c0 + vec2<i32>(0, 1), size);
    let p11 = oct_wrap_texel(c0 + vec2<i32>(1, 1), size);
    let s00 = textureLoad(reflection_probe_tex, p00, mip).rgb;
    let s10 = textureLoad(reflection_probe_tex, p10, mip).rgb;
    let s01 = textureLoad(reflection_probe_tex, p01, mip).rgb;
    let s11 = textureLoad(reflection_probe_tex, p11, mip).rgb;
    return mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
}

fn sample_reflection_probe(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let uv = oct_encode(dir);
    let levels = textureNumLevels(reflection_probe_tex);
    if levels <= 1u {
        return sample_reflection_probe_mip(uv, 0);
    }
    let tex_max_mip = i32(levels - 1u);
    let max_mip = clamp(i32(frame.probe_box_max_mips.w + 0.5), 0, tex_max_mip);
    let r_norm = clamp((roughness - 0.04) / 0.96, 0.0, 1.0);
    let lod = r_norm * f32(max_mip);
    let mip0 = clamp(i32(floor(lod)), 0, max_mip);
    let t = clamp(lod - f32(mip0), 0.0, 1.0);
    let c0 = sample_reflection_probe_mip(uv, mip0);
    if t <= 1e-4 || mip0 >= max_mip {
        return c0;
    }
    let c1 = sample_reflection_probe_mip(uv, mip0 + 1);
    return mix(c0, c1, t);
}

// ---------- Opt-in Unrolled Horizon-Clipped LTC Rectangular Area Lights (Issue #114) ----------

// Branchless orthonormal tangent vector perpendicular to unit normal `n` (Duff et al., JCGT 2017).
fn duff_tangent_x(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
}

// Overflow-safe unit direction helper for arbitrary world scales.
fn ltc_safe_unit(v: vec3<f32>) -> vec3<f32> {
    let peak = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if !(peak > 0.0) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let s = v / peak;
    let len = length(s);
    return select(vec3<f32>(0.0, 0.0, 1.0), s / max(len, 1e-6), len > 1e-6);
}

// Manual ClampToEdge 4-tap bilinear fetch within one 64x64 band of the packed 129x193
// Rgba16Float PBR LUT (`band_y = 65` for M^-1 [m00, m02, m20, m22]; `band_y = 129`
// for [norm, fresnel, 0, 1]). Uses `textureLoad` so it needs zero extra samplers, works
// in non-uniform control flow (zero fetches when `area_lights.params.x == 0`), and stays
// identical regardless of f16 filterability.
fn sample_ltc_band(roughness: f32, n_dot_v: f32, band_y: i32) -> vec4<f32> {
    let u = clamp((roughness - 0.04) / 0.96, 0.0, 1.0) * 63.0;
    let v = sqrt(clamp(1.0 - clamp(n_dot_v, 0.0, 1.0), 0.0, 1.0)) * 63.0;
    let x0 = clamp(i32(floor(u)), 0, 63);
    let y0 = clamp(i32(floor(v)), 0, 63);
    let x1 = min(x0 + 1, 63);
    let y1 = min(y0 + 1, 63);
    let fx = clamp(u - f32(x0), 0.0, 1.0);
    let fy = clamp(v - f32(y0), 0.0, 1.0);
    let c00 = textureLoad(pbr_lut_tex, vec2<i32>(x0, band_y + y0), 0);
    let c10 = textureLoad(pbr_lut_tex, vec2<i32>(x1, band_y + y0), 0);
    let c01 = textureLoad(pbr_lut_tex, vec2<i32>(x0, band_y + y1), 0);
    let c11 = textureLoad(pbr_lut_tex, vec2<i32>(x1, band_y + y1), 0);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

// Exact z-component of the spherical-polygon edge integral (Heitz et al., SIGGRAPH 2016;
// Hill & Heitz cubic rational fit, BSD-3-Clause), hardened against f32 cancellation on
// grazing antiparallel edges without transcendental `atan2` or branch overhead (#163, #170).
// Using `u = (v1 - v2) x (v1 + v2) == 2 * (v1 x v2)` keeps both `u.z` and `||u||^2 = 4 * sin^2(theta)`
// well-conditioned near `dot(v1, v2) = ±1`, while `0.5 * u.z * (inverseSqrt(dot(u, u)) - v)`
// replaces the unstable `1 - dot^2` term with a single branchless `inverseSqrt`.
fn ltc_integrate_edge_z(v1: vec3<f32>, v2: vec3<f32>) -> f32 {
    let u = cross(v1 - v2, v1 + v2);
    let x = clamp(dot(v1, v2), -1.0, 1.0);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let u2 = dot(u, u);
    let neg_term = select(0.0, inverseSqrt(max(u2, 4e-14)) - v, u2 > 4e-14);
    let theta_sintheta = select(neg_term, v, x > 0.0);
    return (0.5 * u.z) * theta_sintheta;
}

fn ltc_clip_horizon_edge(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let denom = a.z - b.z;
    if abs(denom) < 1e-30 {
        return vec3<f32>(a.x, a.y, 0.0);
    }
    let t = clamp(a.z / denom, 0.0, 1.0);
    let p = mix(a, b, t);
    return vec3<f32>(p.x, p.y, 0.0);
}

struct LtcClippedPentagon {
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    v3: vec3<f32>,
    v4: vec3<f32>,
    valid: u32,
}

// Horizon Ring. Rotate the visible run of a quad clipped against z > 0.
// Preserve the directed cuts and the final repeats used by both LTC integrals.
fn clip_quad_horizon_unrolled(
    q0: vec3<f32>,
    q1: vec3<f32>,
    q2: vec3<f32>,
    q3: vec3<f32>,
) -> LtcClippedPentagon {
    let mask = select(0u, 1u, q0.z > 0.0)
        | select(0u, 2u, q1.z > 0.0)
        | select(0u, 4u, q2.z > 0.0)
        | select(0u, 8u, q3.z > 0.0);
    if mask == 0u || mask == 5u || mask == 10u {
        return LtcClippedPentagon(
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            0u,
        );
    }

    if mask == 15u {
        return LtcClippedPentagon(q0, q1, q2, q3, q3, 1u);
    }

    // The four bitsets encode a two-stage rotation and the visible run length.
    // Derive them from the original directed cases in proofs/HorizonRing.lean.
    let bit = 1u << mask;
    let by_two = (bit & 15120u) != 0u;
    let by_one = (bit & 19268u) != 0u;
    let single = (bit & 278u) != 0u;
    let triple = (bit & 26752u) != 0u;
    let r0 = select(q0, q2, by_two);
    let r1 = select(q1, q3, by_two);
    let r2 = select(q2, q0, by_two);
    let r3 = select(q3, q1, by_two);
    let a = select(r0, r1, by_one);
    let b = select(r1, r2, by_one);
    let c = select(r2, r3, by_one);
    let d = select(r3, r0, by_one);

    let entry = ltc_clip_horizon_edge(d, a);
    let src = select(select(b, c, triple), a, single);
    let dst = select(select(c, d, triple), b, single);
    let leave = ltc_clip_horizon_edge(src, dst);
    return LtcClippedPentagon(
        a, select(b, leave, single), select(select(leave, c, triple), entry, single),
        select(entry, leave, triple), entry, 1u,
    );
}

fn eval_ltc_pentagon_unclipped(
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    v3: vec3<f32>,
    v4: vec3<f32>,
    two_sided: bool,
) -> f32 {
    let u0 = ltc_safe_unit(v0);
    let u1 = ltc_safe_unit(v1);
    let u2 = ltc_safe_unit(v2);
    let u3 = ltc_safe_unit(v3);
    let u4 = ltc_safe_unit(v4);

    let sum = ltc_integrate_edge_z(u0, u1)
        + ltc_integrate_edge_z(u1, u2)
        + ltc_integrate_edge_z(u2, u3)
        + ltc_integrate_edge_z(u3, u4)
        + ltc_integrate_edge_z(u4, u0);
    let form = select(max(sum, 0.0), abs(sum), two_sided);
    return clamp(form, 0.0, 1.0);
}

struct LtcClipAccum {
    first_u: vec3<f32>,
    prev_u: vec3<f32>,
    sum: f32,
    count: u32,
}

fn ltc_accum_push(acc: LtcClipAccum, p: vec3<f32>) -> LtcClipAccum {
    let u = ltc_safe_unit(p);
    var out = acc;
    if out.count == 0u {
        out.first_u = u;
    } else {
        out.sum = out.sum + ltc_integrate_edge_z(out.prev_u, u);
    }
    out.prev_u = u;
    out.count = out.count + 1u;
    return out;
}

fn ltc_accum_clip_edge(acc: LtcClipAccum, a: vec3<f32>, b: vec3<f32>) -> LtcClipAccum {
    let in_a = a.z > 0.0;
    let in_b = b.z > 0.0;
    var out = acc;
    if in_a != in_b {
        out = ltc_accum_push(out, ltc_clip_horizon_edge(a, b));
    }
    if in_b {
        out = ltc_accum_push(out, b);
    }
    return out;
}

// Streaming, array-free Sutherland-Hodgman clipper for a 3..5 vertex convex polygon against q.z > 0
// No fixed output buffer. Arbitrary rounded signs can emit seven vertices.
fn eval_ltc_pentagon_clipped(
    q0: vec3<f32>,
    q1: vec3<f32>,
    q2: vec3<f32>,
    q3: vec3<f32>,
    q4: vec3<f32>,
    two_sided: bool,
) -> f32 {
    if max(max(max(q0.z, q1.z), max(q2.z, q3.z)), q4.z) <= 0.0 {
        return 0.0;
    }
    var acc = LtcClipAccum(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0u);
    acc = ltc_accum_clip_edge(acc, q0, q1);
    acc = ltc_accum_clip_edge(acc, q1, q2);
    acc = ltc_accum_clip_edge(acc, q2, q3);
    acc = ltc_accum_clip_edge(acc, q3, q4);
    acc = ltc_accum_clip_edge(acc, q4, q0);
    if acc.count < 3u {
        return 0.0;
    }
    let sum = acc.sum + ltc_integrate_edge_z(acc.prev_u, acc.first_u);
    let form = select(max(sum, 0.0), abs(sum), two_sided);
    return clamp(form, 0.0, 1.0);
}

fn eval_ltc_area_light(
    al: AreaLightGpu,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    t1: vec3<f32>,
    t2: vec3<f32>,
    m_inv: vec4<f32>,
    spec_scale: vec3<f32>,
    kd_albedo: vec3<f32>,
) -> vec3<f32> {
    let center = al.center_two_sided.xyz;
    let two_sided = al.center_two_sided.w > 0.5;
    if !two_sided && dot(world_pos - center, al.normal_pad.xyz) <= 0.0 {
        return vec3<f32>(0.0);
    }

    let rx = al.right_hx.xyz;
    let uy = al.up_hy.xyz;
    // Corners in CCW order when viewed from the shading point looking toward the emitting (+Z) face.
    let d0 = (center - rx - uy) - world_pos;
    let d1 = (center - rx + uy) - world_pos;
    let d2 = (center + rx + uy) - world_pos;
    let d3 = (center + rx - uy) - world_pos;

    // Transform into shading tangent frame (T1, T2, N).
    let l0 = vec3<f32>(dot(d0, t1), dot(d0, t2), dot(d0, n));
    let l1 = vec3<f32>(dot(d1, t1), dot(d1, t2), dot(d1, n));
    let l2 = vec3<f32>(dot(d2, t1), dot(d2, t2), dot(d2, n));
    let l3 = vec3<f32>(dot(d3, t1), dot(d3, t2), dot(d3, n));

    // Clip to the physical surface upper hemisphere (l.z > 0) BEFORE applying M^-1 so
    // underground light geometry can never leak into specular when m20 < 0.
    let clipped = clip_quad_horizon_unrolled(l0, l1, l2, l3);
    if clipped.valid == 0u {
        return vec3<f32>(0.0);
    }

    let diff_form = eval_ltc_pentagon_unclipped(
        clipped.v0,
        clipped.v1,
        clipped.v2,
        clipped.v3,
        clipped.v4,
        two_sided,
    );

    // Apply sparse inverse LTC matrix M^-1 = [[m00, 0, m02], [0, 1, 0], [m20, 0, m22]]
    // to the surface-clipped polygon, then clip against the warped cosine horizon (q.z > 0).
    let p0 = clipped.v0;
    let p1 = clipped.v1;
    let p2 = clipped.v2;
    let p3 = clipped.v3;
    let p4 = clipped.v4;
    let q0 = vec3<f32>(m_inv.x * p0.x + m_inv.y * p0.z, p0.y, m_inv.z * p0.x + m_inv.w * p0.z);
    let q1 = vec3<f32>(m_inv.x * p1.x + m_inv.y * p1.z, p1.y, m_inv.z * p1.x + m_inv.w * p1.z);
    let q2 = vec3<f32>(m_inv.x * p2.x + m_inv.y * p2.z, p2.y, m_inv.z * p2.x + m_inv.w * p2.z);
    let q3 = vec3<f32>(m_inv.x * p3.x + m_inv.y * p3.z, p3.y, m_inv.z * p3.x + m_inv.w * p3.z);
    let q4 = vec3<f32>(m_inv.x * p4.x + m_inv.y * p4.z, p4.y, m_inv.z * p4.x + m_inv.w * p4.z);
    let spec_form = eval_ltc_pentagon_clipped(q0, q1, q2, q3, q4, two_sided);

    // Sanitize radiance before multiplying by possibly-zero diffuse/specular channels (prevents Inf * 0 = NaN).
    let rad = sanitize_hdr(al.color_intensity.xyz * al.color_intensity.w);
    return rad * (kd_albedo * diff_form + spec_scale * spec_form);
}

// ---------- Opt-in Depth-Aware Screen-Space Refraction (Issue #168) ----------

// Exact unpolarized dielectric Fresnel reflectance for air (n1 = 1.0) -> medium (n2 = ior >= 1.0).
// Returns 0.0 across all angles when ior <= 1.0001 and approaches 1.0 at grazing incidence.
fn eval_dielectric_fresnel(cos_theta: f32, ior: f32) -> f32 {
    if ior <= 1.0001 {
        return 0.0;
    }
    let c = clamp(cos_theta, 0.0, 1.0);
    let g2 = ior * ior - 1.0 + c * c;
    if g2 <= 0.0 {
        return 1.0;
    }
    let g = sqrt(g2);
    let a = (g - c) / max(g + c, 1e-6);
    let b = (c * (g + c) - 1.0) / max(c * (g - c) + 1.0, 1e-6);
    return clamp(0.5 * a * a * (1.0 + b * b), 0.0, 1.0);
}

struct RefractionSample {
    rgb: vec3<f32>,
    tint: vec3<f32>,
}

fn eval_beer_lambert_channel(c: f32, exponent: f32) -> f32 {
    if exponent <= 0.0 || c >= 1.0 {
        return 1.0;
    }
    if c <= 0.0 {
        return 0.0;
    }
    return clamp(exp(max(log(c) * exponent, -80.0)), 0.0, 1.0);
}

fn eval_beer_lambert(color: vec3<f32>, dz: f32, inv_cos_view: f32, inv_dist: f32) -> vec3<f32> {
    let path_m = min(max(dz, 0.0), 1e15) * inv_cos_view;
    let exponent = path_m * inv_dist;
    if exponent <= 0.0 {
        return vec3<f32>(1.0);
    }
    return vec3<f32>(
        eval_beer_lambert_channel(color.r, exponent),
        eval_beer_lambert_channel(color.g, exponent),
        eval_beer_lambert_channel(color.b, exponent),
    );
}

// World-space Snell refraction into the Pass 1a linear HDR opaque color snapshot with
// 4-tap non-filterable textureLoad bilinear filtering, per-tap opaque depth foreground
// rejection, and optional Beer-Lambert depth-based absorption (`inv_att_dist > 0.0`).
fn sample_refraction(
    world_pos: vec3<f32>,
    clip_pos: vec4<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    ior: f32,
    thickness: f32,
    tint_color: vec3<f32>,
    inv_att_dist: f32,
) -> RefractionSample {
    let dims_u = textureDimensions(opaque_color_tex, 0);
    let dims = vec2<f32>(f32(max(dims_u.x, 1u)), f32(max(dims_u.y, 1u)));
    let max_coord = vec2<i32>(max(i32(dims_u.x) - 1, 0), max(i32(dims_u.y) - 1, 0));
    let base_coord = clamp(vec2<i32>(floor(clip_pos.xy)), vec2<i32>(0), max_coord);

    var inv_cos_view = 1.0;
    if inv_att_dist > 0.0 {
        let cam_fwd_len = length(frame.cam_fwd.xyz);
        let cam_fwd = select(
            vec3<f32>(0.0, 0.0, -1.0),
            frame.cam_fwd.xyz / max(cam_fwd_len, 1e-6),
            cam_fwd_len > 1e-6,
        );
        inv_cos_view = 1.0 / max(dot(-v, cam_fwd), 0.05);
    }

    if thickness <= 1e-6 || ior <= 1.0001 {
        let base_rgb = sanitize_hdr(textureLoad(opaque_color_tex, base_coord, 0).rgb);
        if inv_att_dist > 0.0 {
            let near = max(frame.refraction_params.y, 1e-6);
            let far = max(frame.refraction_params.z, near * 1.001);
            let ratio = near / far;
            let frag_z = clamp(near / max((1.0 - clip_pos.z) + clip_pos.z * ratio, 1e-30), near, far);
            let d_base = textureLoad(opaque_depth_tex, base_coord, 0);
            let z_base = clamp(near / max((1.0 - d_base) + d_base * ratio, 1e-30), near, far);
            let t_base = eval_beer_lambert(tint_color, z_base - frag_z, inv_cos_view, inv_att_dist);
            return RefractionSample(base_rgb * t_base, t_base);
        }
        return RefractionSample(base_rgb * tint_color, tint_color);
    }

    let half_tex = vec2<f32>(0.5) / dims;
    let base_uv = clamp(clip_pos.xy / dims, half_tex, vec2<f32>(1.0) - half_tex);

    // Ensure the refracting normal faces the camera without flipping lateral slope sign.
    let n_push = min(dot(n, v) - 0.05, 0.0);
    let n_cand = n - v * n_push;
    let n_cand_len = length(n_cand);
    let n_refr = select(v, n_cand / max(n_cand_len, 1e-6), n_cand_len > 1e-6);

    let r_raw = refract(-v, n_refr, 1.0 / ior);
    let r_len = length(r_raw);
    let refr_dir = select(-v, r_raw / max(r_len, 1e-6), r_len > 1e-4);

    let refr_world = world_pos + refr_dir * thickness;
    let refr_clip = frame.view_proj * vec4<f32>(refr_world, 1.0);
    var refr_uv = base_uv;
    if refr_clip.w > 1e-4 {
        let refr_ndc = refr_clip.xy / refr_clip.w;
        let cand_uv = vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5);
        if (bitcast<u32>(cand_uv.x) & 0x7F800000u) != 0x7F800000u
            && (bitcast<u32>(cand_uv.y) & 0x7F800000u) != 0x7F800000u
        {
            // Smoothly shorten screen-space displacement along each axis as a refracted
            // sample approaches the viewport edge in its travel direction: C^1 border strip
            // over headroom in [0, 3 * |delta|] (0.5x linear ramp on [0, |delta|], quadratic
            // knee on [|delta|, 3 * |delta|]) keeps interior refraction bit-exact for
            // headroom >= 3 * |delta| while maintaining >= 0.5x screen-space sampling slope
            // at the border for fixed delta so edge rows never flatten into a stretched band.
            let delta = clamp(cand_uv, vec2<f32>(-1e4), vec2<f32>(1e4)) - base_uv;
            let disp_abs = abs(delta);
            let headroom = max(
                select(
                    base_uv - half_tex,
                    (vec2<f32>(1.0) - half_tex) - base_uv,
                    delta >= vec2<f32>(0.0),
                ),
                vec2<f32>(0.0),
            );
            let x = headroom / max(2.0 * disp_abs, vec2<f32>(1e-7));
            let knee = max(vec2<f32>(0.5) - abs(x - vec2<f32>(1.0)), vec2<f32>(0.0));
            let edge_scale = select(
                vec2<f32>(0.0),
                clamp(min(x, vec2<f32>(1.0)) - 0.5 * knee * knee, vec2<f32>(0.0), vec2<f32>(1.0)),
                disp_abs > vec2<f32>(1e-7),
            );
            let adj_uv = select(base_uv + delta * edge_scale, cand_uv, headroom >= 3.0 * disp_abs);
            refr_uv = clamp(adj_uv, half_tex, vec2<f32>(1.0) - half_tex);
        }
    }

    let fcoord = refr_uv * dims - vec2<f32>(0.5);
    let c0 = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(c0), vec2<f32>(0.0), vec2<f32>(1.0));
    let p00 = clamp(c0, vec2<i32>(0), max_coord);
    let p10 = clamp(c0 + vec2<i32>(1, 0), vec2<i32>(0), max_coord);
    let p01 = clamp(c0 + vec2<i32>(0, 1), vec2<i32>(0), max_coord);
    let p11 = clamp(c0 + vec2<i32>(1, 1), vec2<i32>(0), max_coord);

    // Reject foreground opaque texels strictly closer than this refracting fragment in
    // view-space linear meters (overflow-safe form matching `post_fx.wgsl`) so near
    // foreground objects never bleed into the sheet even under mid/far clip-depth compression.
    let near = max(frame.refraction_params.y, 1e-6);
    let far = max(frame.refraction_params.z, near * 1.001);
    let ratio = near / far;
    let frag_z = clamp(near / max((1.0 - clip_pos.z) + clip_pos.z * ratio, 1e-30), near, far);
    let z_thresh = frag_z - max(frag_z * 1e-4, 1e-4);

    let d00 = textureLoad(opaque_depth_tex, p00, 0);
    let d10 = textureLoad(opaque_depth_tex, p10, 0);
    let d01 = textureLoad(opaque_depth_tex, p01, 0);
    let d11 = textureLoad(opaque_depth_tex, p11, 0);
    let z00 = clamp(near / max((1.0 - d00) + d00 * ratio, 1e-30), near, far);
    let z10 = clamp(near / max((1.0 - d10) + d10 * ratio, 1e-30), near, far);
    let z01 = clamp(near / max((1.0 - d01) + d01 * ratio, 1e-30), near, far);
    let z11 = clamp(near / max((1.0 - d11) + d11 * ratio, 1e-30), near, far);

    let w00 = select(0.0, (1.0 - frac.x) * (1.0 - frac.y), z00 >= z_thresh);
    let w10 = select(0.0, frac.x * (1.0 - frac.y), z10 >= z_thresh);
    let w01 = select(0.0, (1.0 - frac.x) * frac.y, z01 >= z_thresh);
    let w11 = select(0.0, frac.x * frac.y, z11 >= z_thresh);
    let w_sum = w00 + w10 + w01 + w11;
    if w_sum <= 1e-4 {
        let base_rgb = sanitize_hdr(textureLoad(opaque_color_tex, base_coord, 0).rgb);
        if inv_att_dist > 0.0 {
            let d_base = textureLoad(opaque_depth_tex, base_coord, 0);
            let z_base = clamp(near / max((1.0 - d_base) + d_base * ratio, 1e-30), near, far);
            let t_base = eval_beer_lambert(tint_color, z_base - frag_z, inv_cos_view, inv_att_dist);
            return RefractionSample(base_rgb * t_base, t_base);
        }
        return RefractionSample(base_rgb * tint_color, tint_color);
    }
    if inv_att_dist > 0.0 {
        let t00 = eval_beer_lambert(tint_color, z00 - frag_z, inv_cos_view, inv_att_dist);
        let t10 = eval_beer_lambert(tint_color, z10 - frag_z, inv_cos_view, inv_att_dist);
        let t01 = eval_beer_lambert(tint_color, z01 - frag_z, inv_cos_view, inv_att_dist);
        let t11 = eval_beer_lambert(tint_color, z11 - frag_z, inv_cos_view, inv_att_dist);
        let rgb = sanitize_hdr(textureLoad(opaque_color_tex, p00, 0).rgb) * (t00 * w00)
            + sanitize_hdr(textureLoad(opaque_color_tex, p10, 0).rgb) * (t10 * w10)
            + sanitize_hdr(textureLoad(opaque_color_tex, p01, 0).rgb) * (t01 * w01)
            + sanitize_hdr(textureLoad(opaque_color_tex, p11, 0).rgb) * (t11 * w11);
        let tint_eff = clamp(
            (t00 * w00 + t10 * w10 + t01 * w01 + t11 * w11) / w_sum,
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
        return RefractionSample(sanitize_hdr(rgb / w_sum), tint_eff);
    }
    let rgb = textureLoad(opaque_color_tex, p00, 0).rgb * w00
        + textureLoad(opaque_color_tex, p10, 0).rgb * w10
        + textureLoad(opaque_color_tex, p01, 0).rgb * w01
        + textureLoad(opaque_color_tex, p11, 0).rgb * w11;
    return RefractionSample(sanitize_hdr(rgb / w_sum) * tint_color, tint_color);
}

struct MainSurfaceIn {
    world_pos: vec3<f32>,
    local_pos: vec3<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    inst_idx: u32,
}

struct MainSurfaceEval {
    geo_n: vec3<f32>,
    v: vec3<f32>,
    n: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    sss_strength: f32,
    sss_curvature: f32,
    emissive: vec3<f32>,
    alpha: f32,
}

// __SCRIM_SURFACE_HOOK_DECL__
fn eval_main_surface(in: MainSurfaceIn) -> MainSurfaceEval {
    let inst = instances[in.inst_idx];
    let n_len = length(in.world_normal);
    let geo_n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal / max(n_len, 1e-6), n_len > 1e-6);
    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let cam_len = length(to_cam);
    let v = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / max(cam_len, 1e-6), cam_len > 1e-6);

    // Evaluate all implicit-derivative operations (textureSample, dpdx/dpdy/fwidth)
    // unconditionally BEFORE any discard for strict WGSL uniformity.
    let tex_uv = in.uv * inst.uv_transform.xy + inst.uv_transform.zw;
    let base_texel = textureSample(base_color_tex, material_sampler, tex_uv);
    let normal_texel = textureSample(normal_tex, material_sampler, tex_uv);
    let mr_texel = textureSample(metallic_roughness_tex, material_sampler, tex_uv);
    let emissive_texel = textureSample(emissive_tex, material_sampler, tex_uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(tex_uv);
    let duv2 = dpdy(tex_uv);
    let footprint = length(fwidth(in.world_pos));

    // __SCRIM_SURFACE_EARLY_DISCARD_BEGIN__
    // Planar reflection clip-plane discard (strictly after all implicit-derivative ops).
    if abs(frame.refl_params.z) > 0.5 {
        let signed_dist = (in.world_pos.y - frame.refl_params.x) * frame.refl_params.z;
        if signed_dist + frame.refl_params.y < 0.0 {
            discard;
        }
    }

    var alpha = inst.albedo.w * base_texel.a;
    if inst.pbr_ext.y >= 0.0 && alpha < inst.pbr_ext.y {
        discard;
    }
    // __SCRIM_SURFACE_EARLY_DISCARD_END__

    let perturbed_n = perturb_normal(
        geo_n,
        dp1,
        dp2,
        duv1,
        duv2,
        normal_texel.rgb,
        inst.pbr_ext.x,
    );
    var n = select(geo_n, perturbed_n, inst.pbr_ext.z > 0.5 && inst.pbr_ext.x > 0.0);

    var albedo = inst.albedo.xyz * base_texel.rgb;
    let checker_scale = inst.pbr.z;
    if checker_scale > 0.0 {
        let cx = floor(in.world_pos.x * checker_scale);
        let cz = floor(in.world_pos.z * checker_scale);
        let parity = abs(cx + cz) - 2.0 * floor(abs(cx + cz) * 0.5);
        let factor = select(0.76, 1.12, parity > 0.5);
        albedo = clamp(albedo * factor, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // glTF 2.0 metallic-roughness packing: G = roughness, B = metallic.
    var metallic = clamp(inst.pbr.x * mr_texel.b, 0.0, 1.0);
    var roughness = clamp(inst.pbr.y * mr_texel.g, 0.04, 1.0);

    // Optional footprint-fading triplanar micro-detail + variance-to-roughness folding
    // (Toksvig / Olano & Baker; adapted from azakhary/humanoit, MIT; see THIRD_PARTY.md).
    var micro_cavity = 1.0;
    let micro_strength = inst.surface_sss.w;
    if inst.pbr.w > 0.5 && micro_strength > 0.0 {
        let micro_scale = max(inst.surface_sss.z, 1e-4);
        let m_dims = vec2<f32>(textureDimensions(micro_detail_tex, 0));
        let texel_world = 1.0 / max(micro_scale * max(m_dims.x, m_dims.y), 1e-4);
        let fade = clamp(1.0 - smoothstep(texel_world * 0.5, texel_world * 4.0, footprint), 0.0, 1.0);
        if fade > 0.001 {
            let aw = abs(geo_n);
            let w2 = aw * aw;
            let w4 = w2 * w2;
            let tri_w = w4 / max(w4.x + w4.y + w4.z, 1e-6);
            let p_sc = in.world_pos * micro_scale;
            // Explicit LOD 0.0 is valid inside non-uniform control flow so zoomed-out pixels skip fetches.
            let tx = textureSampleLevel(micro_detail_tex, material_sampler, p_sc.zy, 0.0).rgb;
            let ty = textureSampleLevel(micro_detail_tex, material_sampler, p_sc.xz, 0.0).rgb;
            let tz = textureSampleLevel(micro_detail_tex, material_sampler, p_sc.xy, 0.0).rgb;
            let sx = tx.xy * 2.0 - vec2<f32>(1.0);
            let sy = ty.xy * 2.0 - vec2<f32>(1.0);
            let sz = tz.xy * 2.0 - vec2<f32>(1.0);
            let sign_x = select(-1.0, 1.0, geo_n.x >= 0.0);
            let sign_y = select(-1.0, 1.0, geo_n.y >= 0.0);
            let sign_z = select(-1.0, 1.0, geo_n.z >= 0.0);
            let world_perturb =
                vec3<f32>(0.0, sx.y, -sx.x * sign_x) * tri_w.x
                + vec3<f32>(sy.x * sign_y, 0.0, sy.y) * tri_w.y
                + vec3<f32>(sz.x * sign_z, sz.y, 0.0) * tri_w.z;
            let tangent_perturb = world_perturb - n * dot(world_perturb, n);
            let n_micro = n + tangent_perturb * (fade * micro_strength);
            let nm_len = length(n_micro);
            n = select(n, n_micro / max(nm_len, 1e-6), nm_len > 1e-6);
            let cav = tx.z * tri_w.x + ty.z * tri_w.y + tz.z * tri_w.z;
            micro_cavity = mix(1.0, clamp(cav, 0.0, 1.0), fade * clamp(micro_strength, 0.0, 1.0) * 0.5);
        }
        // Fold unresolved micro-slope variance into GGX roughness so distant specular lobes widen smoothly.
        let r2 = roughness * roughness;
        let var_slope = (1.0 - fade) * micro_strength * micro_strength * 0.25;
        roughness = clamp(sqrt(sqrt(r2 * r2 + 2.0 * var_slope)), 0.04, 1.0);
    }
    albedo = albedo * micro_cavity;

    var sss_strength = inst.surface_sss.x;
    let sss_curvature = inst.surface_sss.y;

    // Optional Layer 4 contact-driven skin shading (M8.3b-A): capillary blanching,
    // crease/contact AO darkening, subcutaneous tension contrast, and motion_fold_slope relief.
    // Strictly gated off at default zero parameters so non-contact renders stay bit-identical.
    let cs = inst.contact_shading;
    let cs_ext = inst.contact_shading_ext;
    let cs_active = (cs.x + cs.y + cs.z + cs.w + cs_ext.x + cs_ext.y + cs_ext.z) > 0.0;
    if cs_active {
        let blanch = clamp(cs.x, 0.0, 1.0);
        let shear = clamp(cs.y, 0.0, 1.0);
        let crease = clamp(cs.z, 0.0, 1.0);
        let fold_w = clamp(cs.w, 0.0, 1.0);
        let ao_w = clamp(cs_ext.x, 0.0, 1.0);
        let tension = clamp(cs_ext.y, 0.0, 1.0);
        let sub_contrast = clamp(cs_ext.z, 0.0, 1.0);
        let fold_freq = max(cs_ext.w, 1e-3);

        // Capillary blood-blanching: shift pressed skin toward pale ivory and attenuate red SSS.
        if blanch > 0.0 {
            let pale = clamp(
                albedo * vec3<f32>(1.12, 1.18, 1.22) + vec3<f32>(0.08, 0.10, 0.12),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            albedo = mix(albedo, pale, blanch * 0.55);
            sss_strength = sss_strength * (1.0 - 0.65 * blanch);
        }

        // Localized skin-crease and contact-footprint cavity darkening.
        let contact_cavity = clamp(1.0 - 0.35 * crease - 0.25 * ao_w, 0.35, 1.0);
        albedo = albedo * contact_cavity;

        // Subcutaneous tendon tension lift & micro-tightening / shear roughness modulation.
        if tension > 0.0 {
            let taut = clamp(albedo * 1.08 + vec3<f32>(0.02), vec3<f32>(0.0), vec3<f32>(1.0));
            albedo = mix(albedo, taut, tension * 0.20);
        }
        roughness = clamp(
            roughness * (1.0 - 0.18 * sub_contrast) + 0.08 * shear,
            0.04,
            1.0,
        );

        // Wire existing footprint-AA motion_fold_slope relief via seamless world-space triplanar
        // coordinates with far-distance footprint fade to prevent distant high-frequency aliasing.
        if fold_w > 0.0 {
            let fp = footprint * fold_freq;
            let fold_fade = clamp(1.0 - smoothstep(0.25, 1.5, fp), 0.0, 1.0);
            if fold_fade > 0.001 {
                let aw = abs(geo_n);
                let w2 = aw * aw;
                let w4 = w2 * w2;
                let tri_w = w4 / max(w4.x + w4.y + w4.z, 1e-6);
                let p_sc = in.world_pos * fold_freq;
                let depth = 0.35 * fold_w * fold_fade;
                let sx = motion_fold_slope(fract(p_sc.zy) - vec2<f32>(0.5), 0.42, 0.12, depth, fp);
                let sy = motion_fold_slope(fract(p_sc.xz) - vec2<f32>(0.5), 0.42, 0.12, depth, fp);
                let sz = motion_fold_slope(fract(p_sc.xy) - vec2<f32>(0.5), 0.42, 0.12, depth, fp);
                let sign_x = select(-1.0, 1.0, geo_n.x >= 0.0);
                let sign_y = select(-1.0, 1.0, geo_n.y >= 0.0);
                let sign_z = select(-1.0, 1.0, geo_n.z >= 0.0);
                let fold_world =
                    vec3<f32>(0.0, sx.y, -sx.x * sign_x) * tri_w.x
                    + vec3<f32>(sy.x * sign_y, 0.0, sy.y) * tri_w.y
                    + vec3<f32>(sz.x * sign_z, sz.y, 0.0) * tri_w.z;
                let fold_tan = fold_world - n * dot(fold_world, n);
                let n_fold = n + fold_tan;
                let nf_len = length(n_fold);
                n = select(n, n_fold / max(nf_len, 1e-6), nf_len > 1e-6);
            }
        }
    }

    var emissive = inst.emissive.xyz * emissive_texel.rgb;
    // __SCRIM_SURFACE_HOOK_CALL__

    return MainSurfaceEval(
        geo_n,
        v,
        n,
        albedo,
        metallic,
        roughness,
        sss_strength,
        sss_curvature,
        emissive,
        alpha,
    );
}

@fragment
fn fs_pick_base(in: MainOut) -> @location(0) vec2<u32> {
    let inst = instances[in.inst_idx];
    let tex_uv = in.uv * inst.uv_transform.xy + inst.uv_transform.zw;
    let base_texel = textureSample(base_color_tex, material_sampler, tex_uv);
    let alpha = inst.albedo.w * base_texel.a;
    if inst.pbr_ext.y >= 0.0 && alpha < inst.pbr_ext.y {
        discard;
    }
    return vec2<u32>(in.inst_idx + 1u, bitcast<u32>(in.clip_pos.z));
}

@fragment
fn fs_pick(in: MainOut) -> @location(0) vec2<u32> {
    _ = eval_main_surface(MainSurfaceIn(
        in.world_pos,
        in.local_pos,
        in.world_normal,
        in.uv,
        in.inst_idx,
    ));
    return vec2<u32>(in.inst_idx + 1u, bitcast<u32>(in.clip_pos.z));
}

@fragment
fn fs_main(in: MainOut) -> @location(0) vec4<f32> {
    let inst = instances[in.inst_idx];
    let surf = eval_main_surface(MainSurfaceIn(
        in.world_pos,
        in.local_pos,
        in.world_normal,
        in.uv,
        in.inst_idx,
    ));
    let geo_n = surf.geo_n;
    let v = surf.v;
    let n = surf.n;
    let albedo = surf.albedo;
    let metallic = surf.metallic;
    let roughness = surf.roughness;
    let sss_strength = surf.sss_strength;
    let sss_curvature = surf.sss_curvature;
    let emissive = surf.emissive;
    let alpha = surf.alpha;

    let t_factor = clamp(inst.transmission_params.x, 0.0, 1.0);
    // Early exit on exact zero coverage for eligible blended (non-cutout, non-transmissive)
    // fragments strictly AFTER all implicit-derivative operations and `eval_surface` (#229).
    // Blended pipelines disable depth writes and use SrcAlpha / OneMinusSrcAlpha color blending
    // (with Zero/One or One/OneMinusSrcAlpha alpha blending), so `alpha <= 0.0` is an exact
    // no-op on color and alpha targets; discarding skips shadow PCF, LTC area lights, IBL/probe/
    // planar reflection fetches, fog, tonemapping, and ROP blend traffic while leaving opaque,
    // alpha-cutout, transmissive, and nonzero near-transparent pixels bit-identical.
    if inst.billboard.w > 0.5 && inst.pbr_ext.y < 0.0 && t_factor <= 0.0 && alpha <= 0.0 {
        discard;
    }

    let refr_active = t_factor > 0.0 && frame.refraction_params.x > 0.5;
    let out_alpha_base = select(alpha, 1.0, inst.pbr_ext.y >= 0.0);
    let refr_cov = smoothstep(0.0, 0.05, out_alpha_base);
    let refr_w = t_factor * refr_cov;
    let eff_alpha_trans = clamp(out_alpha_base + (1.0 - out_alpha_base) * refr_w, 0.0, 1.0);
    let surf_alpha_scale = select(
        1.0,
        out_alpha_base / max(eff_alpha_trans, 1e-4),
        t_factor > 0.0 && out_alpha_base > 1e-4,
    );
    var f0_base = vec3<f32>(0.04);
    var diff_albedo = albedo;
    if t_factor > 0.0 {
        let t_ior_f0 = max(inst.transmission_params.y, 1.0);
        let ior_r = (t_ior_f0 - 1.0) / (t_ior_f0 + 1.0);
        f0_base = vec3<f32>(mix(0.04, ior_r * ior_r, t_factor));
        diff_albedo = albedo * ((1.0 - t_factor) * surf_alpha_scale);
    }
    let f0 = mix(f0_base, albedo, metallic);

    // Directional sun + 3x3 PCF shadow (+ optional pre-integrated skin SSS + optional light filter).
    // Evaluated after all early discards using explicit-LOD `textureSampleCompareLevel` and the
    // geometric normal for receiver bias to avoid acne on steep normal-map ridges.
    let shadow = sample_shadow_pcf(in.world_pos, geo_n);
    let sun_filter = sample_sun_light_filter(in.world_pos);
    let sun_radiance = frame.sun_color.xyz * frame.sun_color.w * sun_filter;
    var lo = eval_light_with_sss(
        n,
        v,
        frame.sun_dir.xyz,
        diff_albedo,
        metallic,
        roughness,
        f0,
        sun_radiance,
        sss_strength,
        sss_curvature,
    ) * shadow;

    // Local point lights (+ O(1) bitmask/slot cube-atlas shadows when active_count > 0)
    let pl_count = u32(clamp(frame.fog_color.w + 0.5, 0.0, 32.0));
    let ps_count = u32(clamp(point_shadows.atlas_params.x + 0.5, 0.0, 4.0));
    let ps_mask = select(0u, point_shadows.slot_table.x, ps_count > 0u);
    for (var i: u32 = 0u; i < pl_count; i = i + 1u) {
        let pl = frame.point_lights[i];
        if pl.color_intensity.w <= 0.0 {
            continue;
        }
        let to_light = pl.pos_range.xyz - in.world_pos;
        let dist_sq = dot(to_light, to_light);
        let range = max(pl.pos_range.w, 1e-4);
        if dist_sq < range * range {
            let dist = sqrt(max(dist_sq, 1e-6));
            let l = to_light / dist;
            let ratio = dist / range;
            let ratio2 = ratio * ratio;
            let window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
            let atten = (window * window) / max(dist_sq + 0.25, 0.25);
            var pl_shadow = 1.0;
            if (ps_mask & (1u << i)) != 0u {
                let slot_word = select(point_shadows.slot_table.y, point_shadows.slot_table.z, i >= 16u);
                let slot = (slot_word >> ((i & 15u) * 2u)) & 3u;
                if slot < ps_count {
                    pl_shadow = sample_point_shadow_pcf(
                        slot,
                        in.world_pos,
                        geo_n,
                        pl.pos_range.xyz,
                        dist,
                    );
                }
            }
            let rad = pl.color_intensity.xyz * pl.color_intensity.w * atten * pl_shadow;
            lo = lo + eval_light_with_sss(
                n,
                v,
                l,
                diff_albedo,
                metallic,
                roughness,
                f0,
                rad,
                sss_strength,
                sss_curvature,
            );
        }
    }

    // Opt-in rectangular area lights via Linearly Transformed Cosines (zero cost when count == 0)
    let al_count = u32(clamp(area_lights.params.x + 0.5, 0.0, 8.0));
    if al_count > 0u {
        let al_ndv = max(dot(n, v), 0.0);
        let m_inv = sample_ltc_band(roughness, al_ndv, 65);
        let ltc2 = sample_ltc_band(roughness, al_ndv, 129);
        let v_tan = v - n * dot(v, n);
        let v_tan_sq = dot(v_tan, v_tan);
        let t1 = select(
            duff_tangent_x(n),
            v_tan * inverseSqrt(max(v_tan_sq, 1e-12)),
            v_tan_sq > 1e-8,
        );
        let t2 = cross(n, t1);
        let spec_scale = f0 * ltc2.x + (vec3<f32>(1.0) - f0) * ltc2.y;
        let kd_albedo = clamp(vec3<f32>(1.0) - spec_scale, vec3<f32>(0.0), vec3<f32>(1.0))
            * (1.0 - metallic)
            * diff_albedo;
        for (var ai: u32 = 0u; ai < al_count; ai = ai + 1u) {
            lo = lo + eval_ltc_area_light(
                area_lights.lights[ai],
                in.world_pos,
                n,
                t1,
                t2,
                m_inv,
                spec_scale,
                kd_albedo,
            );
        }
    }

    // Hemisphere ambient lighting + Karis envBRDFApprox analytic sky specular IBL (zero external cubemaps)
    let n_dot_v = max(dot(n, v), 0.0);
    let brdf_env = env_brdf_approx(roughness, n_dot_v);
    var spec_env_fresnel = f0 * brdf_env.x + vec3<f32>(brdf_env.y);
    if t_factor > 0.0 {
        let t_ior_env = max(inst.transmission_params.y, 1.0);
        let ior_r_env = (t_ior_env - 1.0) / (t_ior_env + 1.0);
        let ior_f0 = ior_r_env * ior_r_env;
        // Karis env_brdf_approx assumes f0 >= 0.02; scale brdf_env.y smoothly to 0 as ior -> 1.0
        // so index-matched clear surfaces never emit a spurious grazing mirror rim, and weight the
        // opaque (1 - t_factor) dielectric share by surf_alpha_scale for sub-1.0 alpha parity.
        let dielec_scale = clamp(ior_f0 / 0.04, 0.0, 1.0);
        let sef_opaque = vec3<f32>(0.04) * brdf_env.x + vec3<f32>(brdf_env.y);
        let sef_trans = vec3<f32>(ior_f0) * brdf_env.x + vec3<f32>(brdf_env.y * dielec_scale);
        let sef_dielec = (1.0 - t_factor) * surf_alpha_scale * sef_opaque + t_factor * sef_trans;
        spec_env_fresnel = mix(sef_dielec, albedo * brdf_env.x + vec3<f32>(brdf_env.y), metallic);
    }
    let hemi_t = n.y * 0.5 + 0.5;
    let sky_avg = mix(frame.sky_horizon.xyz, frame.sky_top.xyz, 0.45);
    let ambient_color = mix(frame.ground_color.xyz, sky_avg, hemi_t);
    let kd_env = clamp(vec3<f32>(1.0) - spec_env_fresnel, vec3<f32>(0.0), vec3<f32>(1.0)) * (1.0 - metallic);
    let diffuse_ibl = ambient_color * diff_albedo * kd_env * frame.sky_top.w;

    // Opt-in baked static diffuse lightmap irradiance (Issue #149): gated strictly on
    // lightmap_params.x > 0.0 so unlightmapped surfaces remain bit-identical. Sampled in linear
    // space with ClampToEdge at mip 0 (uniform-flow-safe inside per-instance branch) after
    // SurfaceShader evaluation, leaving specular, planar reflections, direct lights, and emission intact.
    var lightmap_diffuse = vec3<f32>(0.0);
    if inst.lightmap_params.x > 0.0 {
        let lm_uv = clamp(in.lightmap_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        let lm_rgb = sanitize_hdr(textureSampleLevel(lightmap_tex, lightmap_sampler, lm_uv, 0.0).rgb);
        lightmap_diffuse = lm_rgb * diff_albedo * kd_env * inst.lightmap_params.x;
    }

    // Opt-in per-instance L1 directional diffuse irradiance (Issue #165): evaluated on the
    // final perturbed unit world normal `n` (post normal-map, micro-detail, contact shading,
    // and SurfaceShader) using exact PBR diffuse/AO semantics in both main and reflection passes.
    let l1_n = vec4<f32>(n, 1.0);
    let l1_rgb = sanitize_hdr(max(
        vec3<f32>(
            dot(l1_n, inst.diffuse_irradiance_r),
            dot(l1_n, inst.diffuse_irradiance_g),
            dot(l1_n, inst.diffuse_irradiance_b),
        ),
        vec3<f32>(0.0),
    ));
    let total_diffuse_ibl = diffuse_ibl + lightmap_diffuse + l1_rgb * diff_albedo * kd_env;

    let refl_dir = reflect(-v, n);
    let env_raw = mix(refl_dir, n, roughness * roughness);
    let env_len = length(env_raw);
    let env_dir = select(n, env_raw / max(env_len, 1e-6), env_len > 1e-6);
    let env_sky = eval_sky_radiance(env_dir);
    var spec_env_rgb = env_sky * frame.sky_top.w;
    if frame.probe_pos_intensity.w > 0.0 {
        let probe_dir = box_project_probe_dir(in.world_pos, refl_dir);
        let probe_rgb = sanitize_hdr(sample_reflection_probe(probe_dir, roughness));
        spec_env_rgb = probe_rgb * frame.probe_pos_intensity.w;
    }
    let smoothness = 1.0 - roughness;
    let smoothness2 = smoothness * smoothness;

    // Shadowed specular sky glint near sun direction via zero-safe repeated squaring,
    // gated on front-facing sun incidence and ambient intensity so backlit or unlit surfaces never leak.
    let n_dot_sun = max(dot(n, frame.sun_dir.xyz), 0.0);
    let sun_facing = smoothstep(0.0, 0.15, n_dot_sun);
    let refl_sun = max(dot(refl_dir, frame.sun_dir.xyz), 0.0);
    let r2 = refl_sun * refl_sun;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let r16 = r8 * r8;
    let sun_ibl = frame.sun_color.xyz
        * sun_filter
        * (r16 * 0.35 * smoothness)
        * min(frame.sun_color.w, 3.0)
        * shadow
        * sun_facing
        * frame.sky_top.w;
    let specular_ibl = spec_env_rgb * spec_env_fresnel
        + sun_ibl * spec_env_fresnel * smoothness2;
    var ambient = total_diffuse_ibl + specular_ibl;

    // Optional horizontal planar reflection (Issue #66): strictly gated off when inactive
    // or reflection_strength == 0 so non-reflective surfaces remain bit-identical.
    var planar_refl_occ = 0.0;
    let refl_strength = clamp(inst.emissive.w, 0.0, 1.0);
    if frame.cam_up.w > 0.5 && refl_strength > 0.0 {
        let clip_pos = frame.view_proj * vec4<f32>(in.world_pos, 1.0);
        if clip_pos.w > 1e-6 {
            let ndc = clip_pos.xy / clip_pos.w;
            let base_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            let cam_r_len = max(length(frame.cam_right.xyz), 1e-6);
            let cam_u_len = max(length(frame.cam_up.xyz), 1e-6);
            let cam_r = frame.cam_right.xyz / cam_r_len;
            let cam_u = frame.cam_up.xyz / cam_u_len;
            let plane_side = select(-1.0, 1.0, frame.camera_pos.y >= frame.refl_params.x);
            let dn = n - vec3<f32>(0.0, plane_side, 0.0);
            let uv_perturb = vec2<f32>(dot(dn, cam_r), -dot(dn, cam_u)) * frame.refl_params.w;
            let refl_uv = clamp(base_uv + uv_perturb, vec2<f32>(0.0), vec2<f32>(1.0));
            let planar_rgb = sanitize_hdr(sample_planar_reflection(refl_uv, roughness));

            let refl_tint = mix(vec3<f32>(1.0), albedo, metallic);
            let g1 = clamp(1.0 - n_dot_v, 0.0, 1.0);
            let g3 = g1 * g1 * g1;
            let base_refl = mix(0.25, 0.95, g3) * smoothness;
            let refl_f = max(spec_env_fresnel, vec3<f32>(base_refl)) * refl_strength * smoothness;
            planar_refl_occ = max(refl_f.r, max(refl_f.g, refl_f.b));
            let kd_planar = clamp(vec3<f32>(1.0) - refl_f, vec3<f32>(0.0), vec3<f32>(1.0));
            ambient = total_diffuse_ibl * kd_planar
                + spec_env_rgb * spec_env_fresnel * kd_planar
                + sun_ibl * spec_env_fresnel * smoothness2
                + planar_rgb * refl_tint * refl_f;
        }
    }

    // Optional grazing-angle fuzz / velvet sheen (adapted from azakhary/humanoit, MIT).
    var fuzz = vec3<f32>(0.0);
    if inst.surface_fuzz.w > 0.0 {
        let rim1 = clamp(1.0 - n_dot_v, 0.0, 1.0);
        let rim2 = rim1 * rim1;
        let rim4 = rim2 * rim2;
        let fuzz_light = ambient_color * frame.sky_top.w
            + sun_radiance * shadow * max(dot(n, frame.sun_dir.xyz), 0.15);
        fuzz = inst.surface_fuzz.xyz * inst.surface_fuzz.w * rim4 * (1.0 - metallic) * fuzz_light;
        if t_factor > 0.0 {
            fuzz = fuzz * ((1.0 - t_factor) * surf_alpha_scale);
        }
    }

    let emissive_final = select(emissive, emissive * surf_alpha_scale, t_factor > 0.0);
    var hdr = sanitize_hdr(ambient + lo + fuzz + emissive_final);

    // Inline exponential distance fog (skipped when HDR post-pass depth_fog owns fog).
    let fog_density = frame.camera_pos.w;
    let inline_fog_on = fog_density > 0.0 && frame.cam_right.w < 0.5;
    var inline_fog_f = 0.0;
    var inline_fog_rgb = vec3<f32>(0.0);
    if inline_fog_on {
        let cam_dist = length(frame.camera_pos.xyz - in.world_pos);
        inline_fog_f = clamp(1.0 - exp(max(-cam_dist * fog_density, -80.0)), 0.0, 1.0);
        inline_fog_rgb = sanitize_hdr(frame.fog_color.xyz);
    }

    var out_alpha = out_alpha_base;
    // Opt-in depth-aware screen-space refraction (Issue #168): strictly gated off when
    // transmission.factor == 0 so non-refractive frames remain bit-identical.
    if refr_active && out_alpha > 1e-4 {
        let t_ior = max(inst.transmission_params.y, 1.0);
        let t_thickness = max(inst.transmission_params.z, 0.0);
        let refr = sample_refraction(
            in.world_pos,
            in.clip_pos,
            n,
            v,
            t_ior,
            t_thickness,
            inst.transmission_tint.xyz,
            inst.transmission_tint.w,
        );
        let refr_tinted = refr.rgb;
        let fresnel_d = eval_dielectric_fresnel(n_dot_v, t_ior);
        let spec_occ = max(spec_env_fresnel.r, max(spec_env_fresnel.g, spec_env_fresnel.b));
        let comb_refl_occ = spec_occ * (1.0 - planar_refl_occ) + planar_refl_occ;
        let reflect_occ = max(fresnel_d, comb_refl_occ);
        let trans_atten = clamp(1.0 - reflect_occ, 0.0, 1.0) * (1.0 - metallic);
        let refr_gain = refr_w / max(eff_alpha_trans, 1e-4);
        let refr_share = clamp(trans_atten * refr_gain, 0.0, 1.0);
        if inline_fog_on {
            // `refr_tinted` already carries Pass 1a inline fog from camera to background; only fog
            // `hdr` (surface reflection/diffuse/emissive) and add foreground air inscatter for
            // the non-transmitted or tint-absorbed share `(1 - effective_tint * refr_share)`.
            let fog_inscatter_w = clamp(
                vec3<f32>(1.0) - refr.tint * refr_share,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            hdr = sanitize_hdr(
                hdr * (1.0 - inline_fog_f)
                    + refr_tinted * (trans_atten * refr_gain)
                    + inline_fog_rgb * (inline_fog_f * fog_inscatter_w),
            );
        } else {
            hdr = sanitize_hdr(hdr + refr_tinted * (trans_atten * refr_gain));
        }
        out_alpha = eff_alpha_trans;
    } else {
        if inline_fog_on {
            hdr = mix(hdr, inline_fog_rgb, inline_fog_f);
        }
        if t_factor > 0.0 && out_alpha > 1e-4 {
            // Non-refractive passes (SDR, Pass 0r planar reflections, reflection probe bakes):
            // match Pass 1b's exact total background transmittance
            // (`1 - out_alpha == refr_w * trans_atten + (1 - eff_alpha_trans)`) so `alpha == 1.0`
            // glass stays transparent while `metallic == 1.0` and grazing dielectrics preserve
            // full coverage even when `alpha < 1.0`.
            let fresnel_fb = eval_dielectric_fresnel(n_dot_v, max(inst.transmission_params.y, 1.0));
            let spec_occ_fb = max(spec_env_fresnel.r, max(spec_env_fresnel.g, spec_env_fresnel.b));
            let comb_refl_occ_fb = spec_occ_fb * (1.0 - planar_refl_occ) + planar_refl_occ;
            let reflect_occ_fb = max(fresnel_fb, comb_refl_occ_fb);
            let trans_atten_fb = clamp(1.0 - reflect_occ_fb, 0.0, 1.0) * (1.0 - metallic);
            out_alpha = clamp(eff_alpha_trans - refr_w * trans_atten_fb, 0.0, 1.0);
        }
    }

    if frame.cam_fwd.w > 0.5 {
        return vec4<f32>(sanitize_hdr(hdr), out_alpha);
    }
    let ldr = encode_target(tonemap_aces(hdr));
    return vec4<f32>(ldr, out_alpha);
}
