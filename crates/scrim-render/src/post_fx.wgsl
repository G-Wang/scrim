// Clean-room Scrim HDR Post-FX shader (WGSL):
// - Pass 2a: Soft-knee bloom bright-pass extract + half-res downsample
// - Pass 2b: Progressive 4-tap box bloom downsample
// - Pass 2c: Additive 4-tap tent bloom upsample
// - Pass 3:  Composite (linear HDR + bloom + reconstructed depth fog + depth outline
//            + exposure + ACES / Reinhard / AgX tonemapping + single sRGB encode)

struct PostFxUniforms {
    cam_right: vec4<f32>,             // xyz = right * aspect * tan(fov/2), w = unused
    cam_up: vec4<f32>,                // xyz = up * tan(fov/2), w = unused
    cam_fwd: vec4<f32>,               // xyz = forward (unit), w = unused
    fog_color_density: vec4<f32>,     // xyz = linear fog rgb, w = fog_density
    outline_color_strength: vec4<f32>,// xyz = linear outline rgb, w = strength
    params0: vec4<f32>,               // x = exposure, y = near, z = far, w = tonemap_id (0=Aces, 1=Reinhard, 2=AgX)
    params1: vec4<f32>,               // x = bloom_threshold, y = bloom_soft_knee, z = bloom_intensity, w = outline_depth_threshold
    flags: vec4<f32>,                 // x = depth_fog, y = bloom_enabled, z = outline_enabled, w = hardware_srgb
}

@group(0) @binding(0)
var<uniform> post: PostFxUniforms;

// Bloom passes bind (src_tex, linear_sampler) at bindings 1 and 4 on `bloom_bgl`.
// Composite pass binds (scene_hdr, scene_depth, bloom_tex, linear_sampler) at bindings 1..4 on `composite_bgl`.
// Sharing binding 1 (float 2D texture) and binding 4 (sampler) across both layouts lets all
// entry points live in one WGSL module with zero conflicting resource declarations.

@group(0) @binding(1)
var hdr_or_src_tex: texture_2d<f32>;

@group(0) @binding(2)
var scene_depth_tex: texture_depth_2d;

@group(0) @binding(3)
var bloom_tex: texture_2d<f32>;

@group(0) @binding(4)
var linear_sampler: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) ndc: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vid];
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    out.ndc = p;
    return out;
}

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    // NaN >= 0.0 is false -> replaced with 0.0; +Inf clamps to max finite f16 (65504.0).
    let clean = select(vec3<f32>(0.0), c, c >= vec3<f32>(0.0));
    return clamp(clean, vec3<f32>(0.0), vec3<f32>(65504.0));
}

fn sample_box4(tex: texture_2d<f32>, samp: sampler, uv: vec2<f32>, radius: f32) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let off = vec2<f32>(radius) / max(dims, vec2<f32>(1.0));
    let c0 = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-off.x, -off.y), 0.0).rgb);
    let c1 = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(off.x, -off.y), 0.0).rgb);
    let c2 = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-off.x, off.y), 0.0).rgb);
    let c3 = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(off.x, off.y), 0.0).rgb);
    return (c0 + c1 + c2 + c3) * 0.25;
}

@fragment
fn fs_bloom_extract(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c = sample_box4(hdr_or_src_tex, linear_sampler, in.uv, 0.5);
    let threshold = post.params1.x;
    let soft_knee = post.params1.y;
    let luma = max(c.r, max(c.g, c.b));
    let knee = threshold * soft_knee + 1e-5;
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let soft_c = (soft * soft) / (4.0 * knee);
    let contrib = max(soft_c, luma - threshold) / max(luma, 1e-5);
    // Cap extract output at 1024.0 so up to 5 additive upsamples cannot overflow f16 (65504.0).
    let extracted = clamp(c * max(contrib, 0.0), vec3<f32>(0.0), vec3<f32>(1024.0));
    return vec4<f32>(extracted, 1.0);
}

@fragment
fn fs_bloom_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c = sample_box4(hdr_or_src_tex, linear_sampler, in.uv, 0.5);
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1024.0)), 1.0);
}

@fragment
fn fs_bloom_upsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    // 4-tap bilinear tent with gentle scatter falloff (additive blended onto target mip).
    let c = sample_box4(hdr_or_src_tex, linear_sampler, in.uv, 0.5) * 0.85;
    return vec4<f32>(sanitize_hdr(c), 1.0);
}

fn linear_depth(d: f32, near: f32, far: f32) -> f32 {
    // Overflow-safe form: avoids `near * far` overflowing f32 on huge-scale cameras.
    let ratio = near / far;
    let denom = max((1.0 - d) + d * ratio, 1e-30);
    return clamp(near / denom, near, far);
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

fn tonemap_reinhard(x: vec3<f32>) -> vec3<f32> {
    let v = sanitize_hdr(x);
    return clamp(v / (vec3<f32>(1.0) + v), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_agx(x: vec3<f32>) -> vec3<f32> {
    // Analytical AgX approximation (MIT-licensed constants from Benjamin Wrensch / IOLITE;
    // see THIRD_PARTY.md): inset -> log2 -> 6th-order sigmoid -> outset -> pow(2.2).
    // Column-major mat3x3<f32> matching Rec.709 inset and outset transforms.
    let inset = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687901, -0.05289685, -0.05297164),
        vec3<f32>(-0.09802088, 1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118, 1.15107367),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = inset * sanitize_hdr(x);
    v = clamp(
        (log2(max(v, vec3<f32>(1e-10))) - min_ev) / (max_ev - min_ev),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let v2 = v * v;
    let v4 = v2 * v2;
    v = clamp(
        15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4
            - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    v = max(outset * v, vec3<f32>(0.0));
    // Convert display-encoded AgX output back to linear so encode_target applies sRGB once.
    let lin = select(
        vec3<f32>(0.0),
        pow(max(v, vec3<f32>(1e-6)), vec3<f32>(2.2)),
        v > vec3<f32>(0.0),
    );
    return clamp(lin, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let cl = clamp(c, 0.0, 1.0);
    if cl <= 0.0031308 {
        return cl * 12.92;
    }
    return 1.055 * pow(cl, 1.0 / 2.4) - 0.055;
}

fn encode_target(rgb: vec3<f32>) -> vec3<f32> {
    if post.flags.w > 0.5 {
        return rgb;
    }
    return vec3<f32>(
        linear_to_srgb_channel(rgb.x),
        linear_to_srgb_channel(rgb.y),
        linear_to_srgb_channel(rgb.z),
    );
}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(hdr_or_src_tex, 0));
    let max_coord = max(dims - vec2<i32>(1), vec2<i32>(0));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), max_coord);

    var hdr = sanitize_hdr(textureLoad(hdr_or_src_tex, coord, 0).rgb);

    // Sample bloom unconditionally in uniform control flow, then gate contribution.
    let bloom_sample = sanitize_hdr(textureSampleLevel(bloom_tex, linear_sampler, in.uv, 0.0).rgb);
    if post.flags.y > 0.5 {
        hdr = sanitize_hdr(hdr + bloom_sample * post.params1.z);
    }

    let near = post.params0.y;
    let far = post.params0.z;
    let d_center = textureLoad(scene_depth_tex, coord, 0);
    let view_z = linear_depth(d_center, near, far);

    // Optional post-pass exponential fog using true reconstructed Euclidean ray distance.
    // Sky pixels never write depth (`depth_write_enabled = false`), so cleared depth == 1.0 exactly.
    let fog_density = post.fog_color_density.w;
    if post.flags.x > 0.5 && fog_density > 0.0 && d_center < 1.0 {
        let ray = post.cam_fwd.xyz + in.ndc.x * post.cam_right.xyz + in.ndc.y * post.cam_up.xyz;
        let world_dist = view_z * length(ray);
        let fog_factor = clamp(1.0 - exp(max(-world_dist * fog_density, -80.0)), 0.0, 1.0);
        let fog_rgb = sanitize_hdr(post.fog_color_density.xyz);
        hdr = mix(hdr, fog_rgb, fog_factor);
    }

    // Optional depth-discontinuity silhouette outline.
    let outline_strength = post.outline_color_strength.w;
    if post.flags.z > 0.5 && outline_strength > 0.0 {
        let dl = linear_depth(
            textureLoad(scene_depth_tex, clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), max_coord), 0),
            near,
            far,
        );
        let dr = linear_depth(
            textureLoad(scene_depth_tex, clamp(coord + vec2<i32>(1, 0), vec2<i32>(0), max_coord), 0),
            near,
            far,
        );
        let du = linear_depth(
            textureLoad(scene_depth_tex, clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), max_coord), 0),
            near,
            far,
        );
        let dd = linear_depth(
            textureLoad(scene_depth_tex, clamp(coord + vec2<i32>(0, 1), vec2<i32>(0), max_coord), 0),
            near,
            far,
        );
        let rl = abs(dl - view_z) / max(min(view_z, dl), near);
        let rr = abs(dr - view_z) / max(min(view_z, dr), near);
        let ru = abs(du - view_z) / max(min(view_z, du), near);
        let rd = abs(dd - view_z) / max(min(view_z, dd), near);
        let max_rel = max(max(rl, rr), max(ru, rd));
        let thresh = max(post.params1.w, 1e-4);
        let high = max(thresh * 1.5, thresh + 1e-6);
        let edge = smoothstep(thresh, high, max_rel);
        let outline_rgb = sanitize_hdr(post.outline_color_strength.xyz);
        hdr = mix(hdr, outline_rgb, edge * outline_strength);
    }

    let exposed = sanitize_hdr(hdr * post.params0.x);
    let mode = u32(post.params0.w + 0.5);
    var ldr: vec3<f32>;
    if mode == 1u {
        ldr = tonemap_reinhard(exposed);
    } else if mode == 2u {
        ldr = tonemap_agx(exposed);
    } else {
        ldr = tonemap_aces(exposed);
    }
    return vec4<f32>(encode_target(ldr), 1.0);
}
