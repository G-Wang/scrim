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
    cam_up: vec4<f32>,       // xyz = up * tan(fov/2), w = 0
    cam_fwd: vec4<f32>,      // xyz = forward (unit), w = hdr_linear_output (1 when hdr_pipeline)
    sun_dir: vec4<f32>,      // xyz = unit vector TOWARD sun, w = casts_shadow (0 or 1)
    sun_color: vec4<f32>,    // xyz = linear rgb, w = intensity
    sky_top: vec4<f32>,      // xyz = linear rgb, w = ambient_intensity
    sky_horizon: vec4<f32>,  // xyz = linear rgb, w = shadow_texel_size
    ground_color: vec4<f32>, // xyz = linear rgb, w = hardware sRGB conversion
    fog_color: vec4<f32>,    // xyz = linear rgb, w = point_light_count
    point_lights: array<PointLightGpu, 8>,
}

struct InstanceGpu {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    albedo: vec4<f32>,   // linear rgba
    pbr: vec4<f32>,      // x = metallic, y = roughness, z = checker_scale, w = reserved (0)
    emissive: vec4<f32>, // xyz = linear emissive rgb, w = 0
    uv_transform: vec4<f32>, // xy = scale, zw = offset
    pbr_ext: vec4<f32>,  // x = normal_scale, y = alpha_cutoff (-1 if None), z = has_normal_tex, w = has_any_tex
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<storage, read> instances: array<InstanceGpu>;

@group(1) @binding(0)
var shadow_map: texture_depth_2d;

@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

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

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

// ---------- Pass 0: Directional Shadow Map ----------

@vertex
fn vs_shadow(v: VertexIn, @builtin(instance_index) inst_idx: u32) -> @builtin(position) vec4<f32> {
    let inst = instances[inst_idx];
    let world_pos = inst.model * vec4<f32>(v.position, 1.0);
    return frame.light_view_proj * world_pos;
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
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) inst_idx: u32,
}

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst_idx: u32) -> MainOut {
    let inst = instances[inst_idx];
    let world_pos = (inst.model * vec4<f32>(v.position, 1.0)).xyz;
    let n_raw = (inst.normal_mat * vec4<f32>(v.normal, 0.0)).xyz;
    let n_max = max(abs(n_raw.x), max(abs(n_raw.y), abs(n_raw.z)));
    let n_scaled = n_raw / max(n_max, 1e-37);
    let n_scaled_len = length(n_scaled);
    let world_n = select(
        vec3<f32>(0.0, 1.0, 0.0),
        n_scaled / max(n_scaled_len, 1e-6),
        n_max > 0.0 && n_scaled_len > 1e-6,
    );
    var out: MainOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    // Untextured custom meshes may have arbitrary finite UVs. Keep such
    // varyings out of interpolation and sampling even for neutral fallbacks.
    out.uv = select(vec2<f32>(0.0), v.uv, inst.pbr_ext.w > 0.5);
    out.inst_idx = inst_idx;
    return out;
}

const PI: f32 = 3.14159265359;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-10);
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
    let diff = kd * albedo / PI;
    return (diff + spec) * radiance * n_dot_l;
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

fn sample_shadow_pcf(world_pos: vec3<f32>, world_n: vec3<f32>) -> f32 {
    // Small normal offset reduces self-shadowing artifacts on grazing surfaces.
    let biased_pos = world_pos + world_n * 0.02;
    let light_clip = frame.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-6);
    let ndc = light_clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let z = ndc.z;

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && z >= 0.0 && z <= 1.0;
    let safe_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let safe_z = clamp(z - 0.0015, 0.0, 1.0);
    let texel = frame.sky_horizon.w;

    // Called unconditionally in uniform control flow for strict WGSL compliance.
    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            sum = sum + textureSampleCompare(
                shadow_map,
                shadow_sampler,
                clamp(safe_uv + offset, vec2<f32>(0.0), vec2<f32>(1.0)),
                safe_z,
            );
        }
    }
    let visibility = sum / 9.0;
    let use_shadow = in_bounds && (frame.sun_dir.w > 0.5);
    return select(1.0, visibility, use_shadow);
}

@fragment
fn fs_main(in: MainOut) -> @location(0) vec4<f32> {
    let inst = instances[in.inst_idx];
    let n_len = length(in.world_normal);
    let geo_n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal / max(n_len, 1e-6), n_len > 1e-6);
    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let cam_len = length(to_cam);
    let v = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / max(cam_len, 1e-6), cam_len > 1e-6);

    // Evaluate all implicit-derivative operations (textureSample, textureSampleCompare,
    // dpdx/dpdy) unconditionally BEFORE any alpha-cutoff discard for strict WGSL uniformity.
    let tex_uv = in.uv * inst.uv_transform.xy + inst.uv_transform.zw;
    let base_texel = textureSample(base_color_tex, material_sampler, tex_uv);
    let normal_texel = textureSample(normal_tex, material_sampler, tex_uv);
    let mr_texel = textureSample(metallic_roughness_tex, material_sampler, tex_uv);
    let emissive_texel = textureSample(emissive_tex, material_sampler, tex_uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(tex_uv);
    let duv2 = dpdy(tex_uv);
    // Use geometric normal for shadow receiver bias to avoid acne on steep normal-map ridges.
    let shadow = sample_shadow_pcf(in.world_pos, geo_n);

    let alpha = inst.albedo.w * base_texel.a;
    if inst.pbr_ext.y >= 0.0 && alpha < inst.pbr_ext.y {
        discard;
    }

    let perturbed_n = perturb_normal(
        geo_n,
        dp1,
        dp2,
        duv1,
        duv2,
        normal_texel.rgb,
        inst.pbr_ext.x,
    );
    let n = select(geo_n, perturbed_n, inst.pbr_ext.z > 0.5 && inst.pbr_ext.x > 0.0);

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
    let metallic = clamp(inst.pbr.x * mr_texel.b, 0.0, 1.0);
    let roughness = clamp(inst.pbr.y * mr_texel.g, 0.04, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Directional sun + 3x3 PCF shadow
    let sun_radiance = frame.sun_color.xyz * frame.sun_color.w;
    var lo = eval_brdf(n, v, frame.sun_dir.xyz, albedo, metallic, roughness, f0, sun_radiance) * shadow;

    // Local point lights
    let pl_count = u32(clamp(frame.fog_color.w + 0.5, 0.0, 8.0));
    for (var i: u32 = 0u; i < pl_count; i = i + 1u) {
        let pl = frame.point_lights[i];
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
            let rad = pl.color_intensity.xyz * pl.color_intensity.w * atten;
            lo = lo + eval_brdf(n, v, l, albedo, metallic, roughness, f0, rad);
        }
    }

    // Hemisphere ambient lighting + analytic sky specular reflection (zero external cubemaps)
    let n_dot_v = max(dot(n, v), 0.0);
    let fresnel_env = fresnel_schlick(n_dot_v, f0);
    let hemi_t = n.y * 0.5 + 0.5;
    let sky_avg = mix(frame.sky_horizon.xyz, frame.sky_top.xyz, 0.45);
    let ambient_color = mix(frame.ground_color.xyz, sky_avg, hemi_t);
    let kd_env = (vec3<f32>(1.0) - fresnel_env) * (1.0 - metallic);
    let diffuse_ibl = ambient_color * albedo * kd_env * frame.sky_top.w;

    let refl_dir = reflect(-v, n);
    let env_raw = mix(refl_dir, n, roughness * roughness);
    let env_len = length(env_raw);
    let env_dir = select(n, env_raw / max(env_len, 1e-6), env_len > 1e-6);
    let env_sky = eval_sky_radiance(env_dir);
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
        * (r16 * 0.35 * smoothness)
        * min(frame.sun_color.w, 3.0)
        * shadow
        * sun_facing
        * frame.sky_top.w;
    let specular_ibl = env_sky * fresnel_env * frame.sky_top.w * (0.25 + 0.75 * smoothness2)
        + sun_ibl * fresnel_env * smoothness2;
    let ambient = diffuse_ibl + specular_ibl;

    let emissive = inst.emissive.xyz * emissive_texel.rgb;
    var hdr = sanitize_hdr(ambient + lo + emissive);

    // Exponential distance fog (skipped when HDR post-pass depth_fog owns fog).
    let fog_density = frame.camera_pos.w;
    if fog_density > 0.0 && frame.cam_right.w < 0.5 {
        let cam_dist = length(frame.camera_pos.xyz - in.world_pos);
        let fog_factor = 1.0 - exp(max(-cam_dist * fog_density, -80.0));
        let fog_rgb = sanitize_hdr(frame.fog_color.xyz);
        hdr = mix(hdr, fog_rgb, clamp(fog_factor, 0.0, 1.0));
    }

    let out_alpha = select(alpha, 1.0, inst.pbr_ext.y >= 0.0);
    if frame.cam_fwd.w > 0.5 {
        return vec4<f32>(sanitize_hdr(hdr), out_alpha);
    }
    let ldr = encode_target(tonemap_aces(hdr));
    return vec4<f32>(ldr, out_alpha);
}
