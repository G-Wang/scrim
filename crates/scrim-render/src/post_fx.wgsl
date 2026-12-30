// Clean-room Scrim HDR Post-FX shader (WGSL):
// - Pass 2a: Soft-knee bloom bright-pass extract + Jimenez (2014) 13-tap half-res downsample
// - Pass 2b: Progressive Jimenez (2014) 13-tap checkerboard bloom downsample
// - Pass 2c: Additive 3x3 bilinear tent bloom upsample with tunable coarse-mip spread
// - Pass 2d: Optional half-res 12-tap IGN-rotated zero-spill SSA trimmed SSGI gather
// - Pass 3:  Composite (linear HDR + DoF with small-CoC 3x3 fallback + AO + continuous R=2 half-res depth-bilateral SSGI
//            + bloom + atmosphere fog/shafts + depth outline + exposure + ACES/Reinhard/AgX + sRGB)

struct LocalFogVolumeGpu {
    center_density: vec4<f32>, // xyz = world center, w = extinction density (1/m)
    radii_falloff: vec4<f32>,  // xyz = positive half-axes (m), w = falloff blend [0..1]
    color_pad: vec4<f32>,      // xyz = linear RGB in-scatter color, w = 0
}

struct PostFxUniforms {
    cam_right: vec4<f32>,             // xyz = right * aspect * tan(fov/2), w = unused
    cam_up: vec4<f32>,                // xyz = up * tan(fov/2), w = unused
    cam_fwd: vec4<f32>,               // xyz = forward (unit), w = unused
    fog_color_density: vec4<f32>,     // xyz = linear fog rgb, w = fog_density
    outline_color_strength: vec4<f32>,// xyz = linear outline rgb, w = strength
    params0: vec4<f32>,               // x = exposure, y = near, z = far, w = tonemap_id (0=Aces, 1=Reinhard, 2=AgX)
    params1: vec4<f32>,               // x = bloom_threshold, y = bloom_soft_knee, z = bloom_intensity, w = outline_depth_threshold
    flags: vec4<f32>,                 // x = depth_fog, y = bloom_enabled, z = outline_enabled, w = hardware_srgb
    ao_params: vec4<f32>,             // x = radius_px, y = world_radius, z = bias, w = strength
    ssgi_params: vec4<f32>,           // x = radius_px, y = intensity, z = depth_falloff, w = ssgi_enabled
    dof_params: vec4<f32>,            // x = focus_dist, y = focus_range, z = max_blur_px, w = dof_enabled
    aa_params: vec4<f32>,             // x = strength, y = edge_threshold, z = spatial_aa_enabled, w = dither_enabled
    tint_key: vec4<f32>,              // xyz = linear tint_key multipliers, w = contact_ao_enabled
    camera_pos_fog_max: vec4<f32>,    // xyz = world camera eye, w = fog max distance clamp
    light_view_proj: mat4x4<f32>,     // directional sun shadow view-projection matrix
    sun_dir_shafts: vec4<f32>,        // xyz = unit vector TOWARD sun, w = sun_shafts_active (0/1)
    sun_color_intensity: vec4<f32>,   // xyz = linear sun rgb, w = sun intensity
    shaft_params: vec4<f32>,          // x = intensity, y = density, z = anisotropy g, w = max_distance
    vol_meta: vec4<f32>,              // x = local_fog_count (0..=8), y = shaft_steps (0..=32), z = bloom_spread ([0.25..=4.0]), w = 2-split shadow inv_atlas_w (0 when single-map)
    fog_volumes: array<LocalFogVolumeGpu, 8>,
}

@group(0) @binding(0)
var<uniform> post: PostFxUniforms;

// Bloom passes bind (src_tex, linear_sampler) at bindings 1 and 4 on `bloom_bgl`.
// SSGI gather binds (scene_hdr, scene_depth) at bindings 1 and 2 on `ssgi_bgl` (pure textureLoad).
// Composite pass binds (scene_hdr, scene_depth, bloom_tex, linear_sampler, ssgi_tex) at bindings 1..5
// on `composite_bgl`, plus directional sun shadow map + comparison sampler at @group(1) bindings 0..1.
// Sharing non-overlapping bindings lets all entry points live in one WGSL module cleanly.

@group(0) @binding(1)
var hdr_or_src_tex: texture_2d<f32>;

@group(0) @binding(2)
var scene_depth_tex: texture_depth_2d;

@group(0) @binding(3)
var bloom_tex: texture_2d<f32>;

@group(0) @binding(4)
var linear_sampler: sampler;

@group(0) @binding(5)
var ssgi_tex: texture_2d<f32>;

@group(1) @binding(0)
var sun_shadow_map: texture_depth_2d;

@group(1) @binding(1)
var sun_shadow_sampler: sampler_comparison;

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

fn extract_bloom_bright(c: vec3<f32>, threshold: f32, soft_knee: f32) -> vec3<f32> {
    let luma = max(c.r, max(c.g, c.b));
    let knee = threshold * soft_knee + 1e-5;
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let soft_c = (soft * soft) / (4.0 * knee);
    let contrib = max(soft_c, luma - threshold) / max(luma, 1e-5);
    // Cap extract output at 1024.0 so up to 5 additive upsamples cannot overflow f16 (65504.0).
    return clamp(c * max(contrib, 0.0), vec3<f32>(0.0), vec3<f32>(1024.0));
}

fn sample_jimenez13_extract(
    tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    threshold: f32,
    soft_knee: f32,
) -> vec3<f32> {
    // Jorge Jimenez (SIGGRAPH 2014) 13-tap checkerboard downsample with per-tap soft-knee
    // threshold extraction so single-pixel HDR glints survive downsampling smoothly without
    // pre-threshold dilution or blocky 2x2 hot-square aliasing on mip 0.
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let t = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let a = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-2.0 * t.x, -2.0 * t.y), 0.0).rgb), threshold, soft_knee);
    let b = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 0.0,       -2.0 * t.y), 0.0).rgb), threshold, soft_knee);
    let c = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 2.0 * t.x, -2.0 * t.y), 0.0).rgb), threshold, soft_knee);
    let d = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-2.0 * t.x,  0.0      ), 0.0).rgb), threshold, soft_knee);
    let e = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv,                                    0.0).rgb), threshold, soft_knee);
    let f = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 2.0 * t.x,  0.0      ), 0.0).rgb), threshold, soft_knee);
    let g = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-2.0 * t.x,  2.0 * t.y), 0.0).rgb), threshold, soft_knee);
    let h = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 0.0,        2.0 * t.y), 0.0).rgb), threshold, soft_knee);
    let i = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 2.0 * t.x,  2.0 * t.y), 0.0).rgb), threshold, soft_knee);
    let j = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x, -t.y), 0.0).rgb), threshold, soft_knee);
    let k = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x, -t.y), 0.0).rgb), threshold, soft_knee);
    let l = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x,  t.y), 0.0).rgb), threshold, soft_knee);
    let m = extract_bloom_bright(sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x,  t.y), 0.0).rgb), threshold, soft_knee);
    return (e + j + k + l + m) * 0.125
        + (b + d + f + h) * 0.0625
        + (a + c + g + i) * 0.03125;
}

fn sample_jimenez13(tex: texture_2d<f32>, samp: sampler, uv: vec2<f32>) -> vec3<f32> {
    // Jorge Jimenez (SIGGRAPH 2014) 13-tap checkerboard-weighted downsample:
    //   center + 4 inner (+/-1 texel): 0.125 each (5 * 0.125 = 0.625)
    //   4 axis midpoints (+/-2 texel): 0.0625 each (4 * 0.0625 = 0.250)
    //   4 outer corners (+/-2 texel):  0.03125 each (4 * 0.03125 = 0.125)
    // Exact power-of-two weights summing to 1.000.
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let t = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let a = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-2.0 * t.x, -2.0 * t.y), 0.0).rgb);
    let b = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 0.0,       -2.0 * t.y), 0.0).rgb);
    let c = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 2.0 * t.x, -2.0 * t.y), 0.0).rgb);
    let d = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-2.0 * t.x,  0.0      ), 0.0).rgb);
    let e = sanitize_hdr(textureSampleLevel(tex, samp, uv,                                    0.0).rgb);
    let f = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 2.0 * t.x,  0.0      ), 0.0).rgb);
    let g = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-2.0 * t.x,  2.0 * t.y), 0.0).rgb);
    let h = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 0.0,        2.0 * t.y), 0.0).rgb);
    let i = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 2.0 * t.x,  2.0 * t.y), 0.0).rgb);
    let j = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x, -t.y), 0.0).rgb);
    let k = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x, -t.y), 0.0).rgb);
    let l = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x,  t.y), 0.0).rgb);
    let m = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x,  t.y), 0.0).rgb);
    return (e + j + k + l + m) * 0.125
        + (b + d + f + h) * 0.0625
        + (a + c + g + i) * 0.03125;
}

fn sample_tent9(tex: texture_2d<f32>, samp: sampler, uv: vec2<f32>, spread: f32) -> vec3<f32> {
    // Jorge Jimenez (SIGGRAPH 2014) 3x3 bilinear tent ([1,2,1; 2,4,2; 1,2,1] / 16).
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let t = vec2<f32>(spread) / max(dims, vec2<f32>(1.0));
    let tl = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x, -t.y), 0.0).rgb);
    let tc = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 0.0, -t.y), 0.0).rgb);
    let tr = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x, -t.y), 0.0).rgb);
    let ml = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x,  0.0), 0.0).rgb);
    let mc = sanitize_hdr(textureSampleLevel(tex, samp, uv,                         0.0).rgb);
    let mr = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x,  0.0), 0.0).rgb);
    let bl = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>(-t.x,  t.y), 0.0).rgb);
    let bc = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( 0.0,  t.y), 0.0).rgb);
    let br = sanitize_hdr(textureSampleLevel(tex, samp, uv + vec2<f32>( t.x,  t.y), 0.0).rgb);
    return (mc * 4.0 + (tc + ml + mr + bc) * 2.0 + (tl + tr + bl + br)) * 0.0625;
}

@fragment
fn fs_bloom_extract(in: FullscreenOut) -> @location(0) vec4<f32> {
    let extracted = sample_jimenez13_extract(
        hdr_or_src_tex,
        linear_sampler,
        in.uv,
        post.params1.x,
        post.params1.y,
    );
    return vec4<f32>(clamp(extracted, vec3<f32>(0.0), vec3<f32>(1024.0)), 1.0);
}

@fragment
fn fs_bloom_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c = sample_jimenez13(hdr_or_src_tex, linear_sampler, in.uv);
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1024.0)), 1.0);
}

@fragment
fn fs_bloom_upsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    // 3x3 bilinear tent with tunable coarse-mip spread and gentle scatter falloff
    // (additive blended onto target mip).
    let spread = clamp(post.vol_meta.z, 0.25, 4.0);
    let c = sample_tent9(hdr_or_src_tex, linear_sampler, in.uv, spread) * 0.85;
    return vec4<f32>(sanitize_hdr(c), 1.0);
}

fn linear_depth(d: f32, near: f32, far: f32) -> f32 {
    // Overflow-safe form: avoids `near * far` overflowing f32 on huge-scale cameras.
    let ratio = near / far;
    let denom = max((1.0 - d) + d * ratio, 1e-30);
    return clamp(near / denom, near, far);
}

fn view_pos_from_depth(c: vec2<i32>, d: f32, dims_f: vec2<f32>, near: f32, far: f32) -> vec4<f32> {
    let z = linear_depth(d, near, far);
    let uv = (vec2<f32>(c) + vec2<f32>(0.5)) / max(dims_f, vec2<f32>(1.0));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ray = post.cam_fwd.xyz + ndc.x * post.cam_right.xyz + ndc.y * post.cam_up.xyz;
    return vec4<f32>(ray * z, z);
}

fn view_pos_at(c: vec2<i32>, dims_f: vec2<f32>, near: f32, far: f32) -> vec4<f32> {
    let d = textureLoad(scene_depth_tex, c, 0);
    return view_pos_from_depth(c, d, dims_f, near, far);
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let peak = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if !(peak > 0.0) {
        return fallback;
    }
    let s = v / peak;
    let len = length(s);
    return select(fallback, s / max(len, 1e-6), len > 1e-6);
}

fn estimate_normal(
    coord: vec2<i32>,
    max_coord: vec2<i32>,
    dims_f: vec2<f32>,
    center_pos: vec4<f32>,
    near: f32,
    far: f32,
) -> vec3<f32> {
    let cl = clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), max_coord);
    let cr = clamp(coord + vec2<i32>(1, 0), vec2<i32>(0), max_coord);
    let cu = clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), max_coord);
    let cd = clamp(coord + vec2<i32>(0, 1), vec2<i32>(0), max_coord);

    let pl = view_pos_at(cl, dims_f, near, far);
    let pr = view_pos_at(cr, dims_f, near, far);
    let pu = view_pos_at(cu, dims_f, near, far);
    let pd = view_pos_at(cd, dims_f, near, far);

    // Avoid choosing clamped self-taps at viewport borders so all 4 frame edges keep true normals.
    let use_r = (cl.x == coord.x)
        || (cr.x != coord.x && abs(pr.w - center_pos.w) < abs(pl.w - center_pos.w));
    let use_d = (cu.y == coord.y)
        || (cd.y != coord.y && abs(pd.w - center_pos.w) < abs(pu.w - center_pos.w));
    let inv_z = 1.0 / max(center_pos.w, 1e-30);
    let dx = select(center_pos.xyz - pl.xyz, pr.xyz - center_pos.xyz, use_r) * inv_z;
    let dy = select(center_pos.xyz - pu.xyz, pd.xyz - center_pos.xyz, use_d) * inv_z;
    var n = safe_normalize(cross(dy, dx), -post.cam_fwd.xyz);
    // Guarantee outward normal faces toward the camera without overflowing on large-scale cameras.
    let to_cam = safe_normalize(-center_pos.xyz, -post.cam_fwd.xyz);
    if dot(n, to_cam) < 0.0 {
        n = -n;
    }
    return n;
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

fn apply_tint_and_tonemap(hdr_in: vec3<f32>, mode: u32) -> vec3<f32> {
    var exposed = sanitize_hdr(hdr_in * post.params0.x);
    let tk = post.tint_key.xyz;
    if tk.x != 1.0 || tk.y != 1.0 || tk.z != 1.0 {
        let tinted = sanitize_hdr(exposed * tk);
        let l_in = dot(exposed, vec3<f32>(0.2126, 0.7152, 0.0722));
        let l_out = dot(tinted, vec3<f32>(0.2126, 0.7152, 0.0722));
        exposed = select(tinted, sanitize_hdr(tinted * (l_in / max(l_out, 1e-6))), l_out > 1e-6);
    }
    if mode == 1u {
        return tonemap_reinhard(exposed);
    } else if mode == 2u {
        return tonemap_agx(exposed);
    }
    return tonemap_aces(exposed);
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let cl = clamp(c, 0.0, 1.0);
    if cl <= 0.0031308 {
        return cl * 12.92;
    }
    return 1.055 * pow(cl, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let cl = clamp(c, 0.0, 1.0);
    if cl <= 0.04045 {
        return cl / 12.92;
    }
    return pow((cl + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(rgb.x),
        linear_to_srgb_channel(rgb.y),
        linear_to_srgb_channel(rgb.z),
    );
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(rgb.x),
        srgb_to_linear_channel(rgb.y),
        srgb_to_linear_channel(rgb.z),
    );
}

fn encode_target(rgb: vec3<f32>) -> vec3<f32> {
    if post.flags.w > 0.5 {
        return rgb;
    }
    return linear_to_srgb(rgb);
}

// Deterministic integer PCG/Wang pixel hash -> monochrome TPDF ±1-LSB dither
// (adapted from gokayfem/glsl-studies fn-282, MIT; zero temporal frame jitter).
fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn tpdf_dither_srgb(pixel: vec2<u32>) -> f32 {
    let seed = pixel.x * 1973u ^ pixel.y * 9277u ^ 0x9E3779B9u;
    let h0 = pcg_hash(seed);
    let h1 = pcg_hash(h0 ^ 0x85EBCA6Bu);
    let u0 = f32(h0 & 0x00FFFFFFu) * (1.0 / 16777216.0);
    let u1 = f32(h1 & 0x00FFFFFFu) * (1.0 / 16777216.0);
    return (u0 + u1 - 1.0) / 255.0;
}

const GOLDEN_ANGLE: f32 = 2.39996323;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

// Shared single-extinction atmosphere helper combining global HDR `depth_fog` with
// analytical world-space ellipsoid `local_fog_volumes` (cancellation-free closest-approach
// + midpoint integral, exact at large world offsets). Used identically by `fs_composite`
// and `eval_aa_neighbor_ldr`.
fn apply_atmosphere_fog(
    hdr_in: vec3<f32>,
    nd: f32,
    nz: f32,
    ray_raw: vec3<f32>,
) -> vec3<f32> {
    let fog_density = post.fog_color_density.w;
    let want_global = post.flags.x > 0.5 && fog_density > 0.0 && nd < 1.0;
    let vol_count = u32(clamp(post.vol_meta.x + 0.5, 0.0, 8.0));
    if !want_global && vol_count == 0u {
        return hdr_in;
    }

    let ray_len = max(length(ray_raw), 1e-6);
    let ray_dir = ray_raw / ray_len;
    let explicit_cap = post.camera_pos_fog_max.w;
    let has_cap = explicit_cap > 0.0;
    let raw_dist = nz * ray_len;
    // Preserve pre-#67 unclamped Euclidean distance for global `depth_fog` when
    // `fog_max_distance == None` (wide-FOV screen corners can exceed `camera.far`),
    // while bounding sky-ray (`nd == 1.0`) local fog integration at `camera.far`.
    let global_dist = select(raw_dist, min(raw_dist, explicit_cap), has_cap);
    let local_sky_cap = select(post.params0.z, explicit_cap, has_cap);
    let local_dist = select(local_sky_cap, global_dist, nd < 1.0);

    var tau_total = 0.0;
    var weighted_color = vec3<f32>(0.0);
    if want_global {
        let tau_global = min(global_dist * fog_density, 80.0);
        tau_total = tau_total + tau_global;
        weighted_color = weighted_color + sanitize_hdr(post.fog_color_density.xyz) * tau_global;
    }

    let eye = post.camera_pos_fog_max.xyz;
    for (var i: u32 = 0u; i < vol_count; i = i + 1u) {
        let vol = post.fog_volumes[i];
        let v_density = vol.center_density.w;
        if !(v_density > 0.0) || !is_finite_f32(v_density) {
            continue;
        }
        let inv_radii = vec3<f32>(1.0) / max(vol.radii_falloff.xyz, vec3<f32>(1e-6));
        let delta_s = (vol.center_density.xyz - eye) * inv_radii;
        if !is_finite_f32(delta_s.x) || !is_finite_f32(delta_s.y) || !is_finite_f32(delta_s.z) {
            continue;
        }
        let rd_s = ray_dir * inv_radii;
        let a = dot(rd_s, rd_s);
        if !(a > 1e-30) || !is_finite_f32(a) {
            continue;
        }
        let t_c = dot(delta_s, rd_s) / a;
        if !is_finite_f32(t_c) {
            continue;
        }
        let perp = delta_s - rd_s * t_c;
        let perp_sq = dot(perp, perp);
        if !is_finite_f32(perp_sq) {
            continue;
        }
        let h2 = 1.0 - perp_sq;
        if !(h2 > 0.0) || !is_finite_f32(h2) {
            continue;
        }
        let half_len = sqrt(h2 / a);
        if !is_finite_f32(half_len) {
            continue;
        }
        let t0 = max(t_c - half_len, 0.0);
        let t1 = min(t_c + half_len, local_dist);
        let dt = t1 - t0;
        if !(dt > 0.0) || !is_finite_f32(dt) {
            continue;
        }
        let s = 0.5 * (t0 + t1) - t_c;
        let i_quad = 1.5 * a * dt * max(0.0, (half_len * half_len - s * s) - (dt * dt) / 12.0);
        let eff_len = mix(dt, i_quad, clamp(vol.radii_falloff.w, 0.0, 1.0));
        if !(eff_len > 0.0) || !is_finite_f32(eff_len) {
            continue;
        }
        let tau_k = min(v_density * eff_len, 80.0);
        if !(tau_k > 0.0) || !is_finite_f32(tau_k) {
            continue;
        }
        tau_total = tau_total + tau_k;
        weighted_color = weighted_color + sanitize_hdr(vol.color_pad.xyz) * tau_k;
    }

    if !(tau_total > 0.0) || !is_finite_f32(tau_total) {
        return hdr_in;
    }
    let inscatter = sanitize_hdr(weighted_color / max(tau_total, 1e-6));
    let transmittance = exp(max(-tau_total, -80.0));
    return sanitize_hdr(hdr_in * transmittance + inscatter * (1.0 - transmittance));
}

// Opt-in shadowed directional sun shafts: bounded shadow-map raymarch clamped at opaque depth
// with stateless spatial PCG pixel-hash jitter (bit-exact across direct timeline seeks).
fn eval_sun_shafts(
    coord: vec2<i32>,
    nd: f32,
    nz: f32,
    ray_raw: vec3<f32>,
) -> vec3<f32> {
    let steps = u32(clamp(post.vol_meta.y + 0.5, 0.0, 32.0));
    if post.sun_dir_shafts.w <= 0.5 || steps == 0u {
        return vec3<f32>(0.0);
    }
    let intensity = post.shaft_params.x;
    let density = post.shaft_params.y;
    if intensity <= 0.0 || density <= 0.0 {
        return vec3<f32>(0.0);
    }

    let ray_len = max(length(ray_raw), 1e-6);
    let ray_dir = ray_raw / ray_len;
    let max_dist = select(
        post.shaft_params.w,
        min(nz * ray_len, post.shaft_params.w),
        nd < 1.0,
    );
    if max_dist <= 1e-4 {
        return vec3<f32>(0.0);
    }

    let step_len = max_dist / f32(steps);
    let seed = u32(coord.x) * 1973u ^ u32(coord.y) * 9277u ^ 0x517CC1B7u;
    let u_jitter = f32(pcg_hash(seed) & 0x00FFFFFFu) * (1.0 / 16777216.0);

    let g = clamp(post.shaft_params.z, -0.95, 0.95);
    let cos_theta = clamp(dot(ray_dir, post.sun_dir_shafts.xyz), -1.0, 1.0);
    let hg_denom = max(1.0 + g * g - 2.0 * g * cos_theta, 1e-4);
    // Unit-sphere-normalized Henyey-Greenstein phase p(cos_theta, g) = (1 - g^2) / (4*pi * (1 + g^2 - 2g*cos_theta)^(3/2)).
    const INV_FOUR_PI: f32 = 0.07957747;
    let phase = INV_FOUR_PI * (1.0 - g * g) / (hg_denom * sqrt(hg_denom));

    let eye = post.camera_pos_fog_max.xyz;
    var accum = 0.0;
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let t = (f32(i) + u_jitter) * step_len;
        let p = eye + ray_dir * t;
        let lc = post.light_view_proj * vec4<f32>(p, 1.0);
        let inv_w = 1.0 / max(lc.w, 1e-6);
        let ndc = lc.xyz * inv_w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        let in_bounds = lc.w > 1e-6
            && uv.x >= 0.0 && uv.x <= 1.0
            && uv.y >= 0.0 && uv.y <= 1.0
            && ndc.z >= 0.0 && ndc.z <= 1.0;
        let inv_atlas_w = post.vol_meta.w;
        var sample_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
        if inv_atlas_w > 0.0 {
            let half_u = 0.5 * inv_atlas_w;
            sample_uv.x = clamp(0.5 + sample_uv.x * 0.5, 0.5 + half_u, 1.0 - half_u);
        }
        let vis = textureSampleCompareLevel(
            sun_shadow_map,
            sun_shadow_sampler,
            sample_uv,
            clamp(ndc.z - 0.002, 0.0, 1.0),
        );
        let lit = select(0.0, vis, in_bounds);
        let tr = exp(max(-density * t, -40.0));
        accum = accum + lit * step_len * tr;
    }

    let sun_rad = sanitize_hdr(post.sun_color_intensity.xyz) * post.sun_color_intensity.w;
    return sanitize_hdr(sun_rad * phase * intensity * density * accum);
}

fn eval_aa_neighbor_ldr(
    sc: vec2<i32>,
    dims_f: vec2<f32>,
    near: f32,
    far: f32,
    mode: u32,
    ao_factor: f32,
    ssgi_add: vec3<f32>,
    bloom_add: vec3<f32>,
    sun_shafts_add: vec3<f32>,
    center_view_z: f32,
) -> vec3<f32> {
    var nh = sanitize_hdr(textureLoad(hdr_or_src_tex, sc, 0).rgb);
    let nd = textureLoad(scene_depth_tex, sc, 0);
    let nz = linear_depth(nd, near, far);
    if nd < 1.0 {
        let rel_dz = abs(nz - center_view_z) / max(min(nz, center_view_z), near);
        if rel_dz < 0.15 {
            nh = sanitize_hdr(nh * ao_factor + ssgi_add);
        }
    }
    nh = sanitize_hdr(nh + bloom_add);
    let uv = (vec2<f32>(sc) + vec2<f32>(0.5)) / max(dims_f, vec2<f32>(1.0));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ray = post.cam_fwd.xyz + ndc.x * post.cam_right.xyz + ndc.y * post.cam_up.xyz;
    nh = apply_atmosphere_fog(nh, nd, nz, ray);
    // Intentionally reuse the center pixel's `sun_shafts_add` across the 4 spatial AA
    // neighbor taps rather than running 4x redundant bounded shadow-map raymarches.
    nh = sanitize_hdr(nh + sun_shafts_add);
    return apply_tint_and_tonemap(nh, mode);
}

// Precomputed 12-tap golden-angle Vogel disk offsets (unit radius) so `fs_ssgi_gather`
// computes `cos(rot)` / `sin(rot)` only once per half-res pixel instead of 12 times.
const SSGI_RADIANCE_CEIL: f32 = 4.0;
const SSGI_TRIM_ALPHA: f32 = 0.20;
const SSGI_TAP_00: vec2<f32> = vec2<f32>(0.20412415, 0.00000000);
const SSGI_TAP_01: vec2<f32> = vec2<f32>(-0.26069927, 0.23882188);
const SSGI_TAP_02: vec2<f32> = vec2<f32>(0.03990420, -0.45468779);
const SSGI_TAP_03: vec2<f32> = vec2<f32>(0.32859454, 0.42859339);
const SSGI_TAP_04: vec2<f32> = vec2<f32>(-0.60301140, -0.10666423);
const SSGI_TAP_05: vec2<f32> = vec2<f32>(0.57122503, -0.36336661);
const SSGI_TAP_06: vec2<f32> = vec2<f32>(-0.19106360, 0.71074705);
const SSGI_TAP_07: vec2<f32> = vec2<f32>(-0.36437900, -0.70158959);
const SSGI_TAP_08: vec2<f32> = vec2<f32>(0.79055667, 0.28871003);
const SSGI_TAP_09: vec2<f32> = vec2<f32>(-0.82244249, 0.33949230);
const SSGI_TAP_10: vec2<f32> = vec2<f32>(0.39647162, -0.84723683);
const SSGI_TAP_11: vec2<f32> = vec2<f32>(0.29298245, 0.93407420);

fn ssgi_tap_offset(cs: vec2<f32>, tap: vec2<f32>, radius_px: f32) -> vec2<i32> {
    let rot_dir = vec2<f32>(tap.x * cs.x - tap.y * cs.y, tap.x * cs.y + tap.y * cs.x);
    return vec2<i32>(round(rot_dir * radius_px));
}

fn ssgi_eval_tap(
    coord: vec2<i32>,
    max_coord: vec2<i32>,
    dims_f: vec2<f32>,
    center_pos: vec4<f32>,
    n_est: vec3<f32>,
    near: f32,
    far: f32,
    inv_falloff: f32,
    radius_px: f32,
    cs: vec2<f32>,
    tap: vec2<f32>,
) -> vec4<f32> {
    let off = ssgi_tap_offset(cs, tap, radius_px);
    if off.x == 0 && off.y == 0 {
        return vec4<f32>(0.0);
    }
    let sc = coord + off;
    if sc.x < 0 || sc.y < 0 || sc.x > max_coord.x || sc.y > max_coord.y {
        return vec4<f32>(0.0);
    }
    let ds = textureLoad(scene_depth_tex, sc, 0);
    if ds >= 1.0 {
        return vec4<f32>(0.0);
    }
    let sp = view_pos_from_depth(sc, ds, dims_f, near, far);
    let dz = abs(sp.w - center_pos.w);
    let depth_w = exp(max(-dz * inv_falloff, -40.0));
    let diff = sp.xyz - center_pos.xyz;
    let diff_dir = safe_normalize(diff, n_est);
    let facing = clamp(dot(diff_dir, n_est) * 0.5 + 0.5, 0.1, 1.0);
    let w = depth_w * facing;

    let raw = sanitize_hdr(textureLoad(hdr_or_src_tex, sc, 0).rgb);
    let raw_peak = max(raw.r, max(raw.g, raw.b));
    let compressed = raw / (1.0 + raw_peak / SSGI_RADIANCE_CEIL);
    return vec4<f32>(compressed, w);
}

fn ssgi_accum_kept_tap(
    coord: vec2<i32>,
    max_coord: vec2<i32>,
    radius_px: f32,
    cs: vec2<f32>,
    tap: vec2<f32>,
    kw: f32,
) -> vec3<f32> {
    if kw <= 0.0 {
        return vec3<f32>(0.0);
    }
    let sc = clamp(coord + ssgi_tap_offset(cs, tap, radius_px), vec2<i32>(0), max_coord);
    let raw = sanitize_hdr(textureLoad(hdr_or_src_tex, sc, 0).rgb);
    let raw_peak = max(raw.r, max(raw.g, raw.b));
    let compressed = raw / (1.0 + raw_peak / SSGI_RADIANCE_CEIL);
    return compressed * kw;
}

// Shared 12-tap IGN-rotated golden-angle SSGI gather with zero-spill SSA upper-20%
// continuous trimming and an exact flat-surface fast path. Called at half-res in
// `fs_ssgi_gather` and as an inline fallback in `fs_composite_ssgi` only for orphan
// full-res pixels (e.g. 1 px odd-column/row silhouettes) whose bilateral support drops to zero.
fn eval_ssgi_at(
    coord: vec2<i32>,
    hash_coord: vec2<i32>,
    dims_f: vec2<f32>,
    max_coord: vec2<i32>,
    d_center: f32,
    near: f32,
    far: f32,
) -> vec3<f32> {
    const TWO_PI: f32 = 6.2831853;

    let radius_px = post.ssgi_params.x;
    let intensity = post.ssgi_params.y;
    let inv_falloff = 1.0 / max(post.ssgi_params.z, 1e-4);

    let center_pos = view_pos_from_depth(coord, d_center, dims_f, near, far);
    let n_est = estimate_normal(coord, max_coord, dims_f, center_pos, near, far);

    // Deterministic stateless interleaved gradient noise rotation (zero flicker).
    let rot = fract(52.9829189 * fract(dot(vec2<f32>(hash_coord), vec2<f32>(0.06711056, 0.00583715)))) * TWO_PI;
    let cs = vec2<f32>(cos(rot), sin(rot));

    // Unrolled 12-tap gather storing weights and peak magnitudes strictly in 6 SSA vec4 registers
    // (0 bytes of local arrays / zero thread-local memory spills).
    var flat_bounce = vec3<f32>(0.0);
    var lo_mag = SSGI_RADIANCE_CEIL;
    var lo_rgb = vec3<f32>(SSGI_RADIANCE_CEIL);
    var hi_rgb = vec3<f32>(0.0);

    let t00 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_00);
    let mg00 = max(t00.r, max(t00.g, t00.b));
    flat_bounce = flat_bounce + t00.rgb * t00.w;
    if t00.w > 0.0 { lo_mag = min(lo_mag, mg00); lo_rgb = min(lo_rgb, t00.rgb); hi_rgb = max(hi_rgb, t00.rgb); }

    let t01 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_01);
    let mg01 = max(t01.r, max(t01.g, t01.b));
    flat_bounce = flat_bounce + t01.rgb * t01.w;
    if t01.w > 0.0 { lo_mag = min(lo_mag, mg01); lo_rgb = min(lo_rgb, t01.rgb); hi_rgb = max(hi_rgb, t01.rgb); }

    let t02 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_02);
    let mg02 = max(t02.r, max(t02.g, t02.b));
    flat_bounce = flat_bounce + t02.rgb * t02.w;
    if t02.w > 0.0 { lo_mag = min(lo_mag, mg02); lo_rgb = min(lo_rgb, t02.rgb); hi_rgb = max(hi_rgb, t02.rgb); }

    let t03 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_03);
    let mg03 = max(t03.r, max(t03.g, t03.b));
    flat_bounce = flat_bounce + t03.rgb * t03.w;
    if t03.w > 0.0 { lo_mag = min(lo_mag, mg03); lo_rgb = min(lo_rgb, t03.rgb); hi_rgb = max(hi_rgb, t03.rgb); }

    let t04 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_04);
    let mg04 = max(t04.r, max(t04.g, t04.b));
    flat_bounce = flat_bounce + t04.rgb * t04.w;
    if t04.w > 0.0 { lo_mag = min(lo_mag, mg04); lo_rgb = min(lo_rgb, t04.rgb); hi_rgb = max(hi_rgb, t04.rgb); }

    let t05 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_05);
    let mg05 = max(t05.r, max(t05.g, t05.b));
    flat_bounce = flat_bounce + t05.rgb * t05.w;
    if t05.w > 0.0 { lo_mag = min(lo_mag, mg05); lo_rgb = min(lo_rgb, t05.rgb); hi_rgb = max(hi_rgb, t05.rgb); }

    let t06 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_06);
    let mg06 = max(t06.r, max(t06.g, t06.b));
    flat_bounce = flat_bounce + t06.rgb * t06.w;
    if t06.w > 0.0 { lo_mag = min(lo_mag, mg06); lo_rgb = min(lo_rgb, t06.rgb); hi_rgb = max(hi_rgb, t06.rgb); }

    let t07 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_07);
    let mg07 = max(t07.r, max(t07.g, t07.b));
    flat_bounce = flat_bounce + t07.rgb * t07.w;
    if t07.w > 0.0 { lo_mag = min(lo_mag, mg07); lo_rgb = min(lo_rgb, t07.rgb); hi_rgb = max(hi_rgb, t07.rgb); }

    let t08 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_08);
    let mg08 = max(t08.r, max(t08.g, t08.b));
    flat_bounce = flat_bounce + t08.rgb * t08.w;
    if t08.w > 0.0 { lo_mag = min(lo_mag, mg08); lo_rgb = min(lo_rgb, t08.rgb); hi_rgb = max(hi_rgb, t08.rgb); }

    let t09 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_09);
    let mg09 = max(t09.r, max(t09.g, t09.b));
    flat_bounce = flat_bounce + t09.rgb * t09.w;
    if t09.w > 0.0 { lo_mag = min(lo_mag, mg09); lo_rgb = min(lo_rgb, t09.rgb); hi_rgb = max(hi_rgb, t09.rgb); }

    let t10 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_10);
    let mg10 = max(t10.r, max(t10.g, t10.b));
    flat_bounce = flat_bounce + t10.rgb * t10.w;
    if t10.w > 0.0 { lo_mag = min(lo_mag, mg10); lo_rgb = min(lo_rgb, t10.rgb); hi_rgb = max(hi_rgb, t10.rgb); }

    let t11 = ssgi_eval_tap(coord, max_coord, dims_f, center_pos, n_est, near, far, inv_falloff, radius_px, cs, SSGI_TAP_11);
    let mg11 = max(t11.r, max(t11.g, t11.b));
    flat_bounce = flat_bounce + t11.rgb * t11.w;
    if t11.w > 0.0 { lo_mag = min(lo_mag, mg11); lo_rgb = min(lo_rgb, t11.rgb); hi_rgb = max(hi_rgb, t11.rgb); }

    let ws0 = vec4<f32>(t00.w, t01.w, t02.w, t03.w);
    let ws1 = vec4<f32>(t04.w, t05.w, t06.w, t07.w);
    let ws2 = vec4<f32>(t08.w, t09.w, t10.w, t11.w);
    let m0 = vec4<f32>(mg00, mg01, mg02, mg03);
    let m1 = vec4<f32>(mg04, mg05, mg06, mg07);
    let m2 = vec4<f32>(mg08, mg09, mg10, mg11);

    let ones4 = vec4<f32>(1.0);
    let w_sum = dot(ws0, ones4) + dot(ws1, ones4) + dot(ws2, ones4);
    var hi = max(hi_rgb.r, max(hi_rgb.g, hi_rgb.b));
    if w_sum <= 1e-4 || hi <= 1e-6 {
        return vec3<f32>(0.0);
    }

    // Per-channel near-uniform fast path: `rgb_spread` strictly subsumes `hi - lo_mag`
    // and bounds any fast-path vs upper-20% trimmed-mean difference per channel by
    // `<= 0.2 * min(w_sum, 1.0) * rgb_spread` (`<= max(0.004 * hi, 2e-5)` at this threshold),
    // preventing mixed-hue jumps when distinct hues share similar peak magnitudes.
    let rgb_diff = hi_rgb - lo_rgb;
    let rgb_spread = max(rgb_diff.r, max(rgb_diff.g, rgb_diff.b));
    if rgb_spread <= max(hi * 0.02, 1e-4) {
        return sanitize_hdr((flat_bounce / max(w_sum, 1.0)) * intensity);
    }

    // Non-uniform contour / glint neighborhood: 8-step branchless vec4 SSA bisection
    // over `[lo_mag, hi]` (bracket width <= (hi - lo_mag) / 256) in pure registers.
    // Note: scalar-peak rank-order trimming still transitions when distinct hues cross in peak.
    let z4 = vec4<f32>(0.0);
    let trim_budget = SSGI_TRIM_ALPHA * w_sum;
    var lo = lo_mag;
    for (var step_idx: i32 = 0; step_idx < 8; step_idx = step_idx + 1) {
        let mid = 0.5 * (lo + hi);
        let v_mid = vec4<f32>(mid);
        let above_w = dot(select(z4, ws0, m0 > v_mid), ones4)
            + dot(select(z4, ws1, m1 > v_mid), ones4)
            + dot(select(z4, ws2, m2 > v_mid), ones4);
        if above_w > trim_budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let tau = 0.5 * (lo + hi);
    let band = max((hi - lo) * 2.0, 1e-6);
    let v_hi = vec4<f32>(tau + band);
    let v_lo = vec4<f32>(tau - band);

    let drop_w = dot(select(z4, ws0, m0 > v_hi), ones4)
        + dot(select(z4, ws1, m1 > v_hi), ones4)
        + dot(select(z4, ws2, m2 > v_hi), ones4);
    let tie_w = dot(select(z4, ws0, (m0 <= v_hi) & (m0 >= v_lo)), ones4)
        + dot(select(z4, ws1, (m1 <= v_hi) & (m1 >= v_lo)), ones4)
        + dot(select(z4, ws2, (m2 <= v_hi) & (m2 >= v_lo)), ones4);
    let keep_scale = 1.0 - clamp((trim_budget - drop_w) / max(tie_w, 1e-6), 0.0, 1.0);

    let kw0 = select(ws0, select(ws0 * keep_scale, z4, m0 > v_hi), m0 >= v_lo);
    let kw1 = select(ws1, select(ws1 * keep_scale, z4, m1 > v_hi), m1 >= v_lo);
    let kw2 = select(ws2, select(ws2 * keep_scale, z4, m2 > v_hi), m2 >= v_lo);
    let keep_w = dot(kw0, ones4) + dot(kw1, ones4) + dot(kw2, ones4);

    // Re-fetch already L1-cached HDR radiance only for kept taps (`kw > 0.0`).
    var bounce = vec3<f32>(0.0);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_00, kw0.x);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_01, kw0.y);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_02, kw0.z);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_03, kw0.w);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_04, kw1.x);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_05, kw1.y);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_06, kw1.z);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_07, kw1.w);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_08, kw2.x);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_09, kw2.y);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_10, kw2.z);
    bounce = bounce + ssgi_accum_kept_tap(coord, max_coord, radius_px, cs, SSGI_TAP_11, kw2.w);

    let denom = select(keep_w, max(keep_w, 1.0 - SSGI_TRIM_ALPHA), w_sum < 1.0);
    return sanitize_hdr((bounce / max(denom, 1e-4)) * intensity);
}

// Pass 2d: Optional half-resolution SSGI gather evaluating representatives at `(2x, 2y)`.
@fragment
fn fs_ssgi_gather(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(hdr_or_src_tex, 0));
    let dims_f = vec2<f32>(dims);
    let max_coord = max(dims - vec2<i32>(1), vec2<i32>(0));
    // Map each half-res output texel to its representative full-res pixel `hcoord * 2`.
    let hcoord = max(vec2<i32>(in.clip_pos.xy), vec2<i32>(0));
    let coord = min(hcoord * 2, max_coord);

    let d_center = textureLoad(scene_depth_tex, coord, 0);
    if d_center >= 1.0 {
        return vec4<f32>(0.0);
    }

    let near = post.params0.y;
    let far = post.params0.z;
    let ssgi_rgb = eval_ssgi_at(coord, hcoord, dims_f, max_coord, d_center, near, far);
    return vec4<f32>(ssgi_rgb, 1.0);
}

struct CompositePre {
    hdr: vec3<f32>,
    bloom_sample: vec3<f32>,
    coord: vec2<i32>,
    dims_f: vec2<f32>,
    max_coord: vec2<i32>,
    d_center: f32,
    view_z: f32,
    ao_factor: f32,
    blur_r: f32,
};

fn composite_pre(in: FullscreenOut) -> CompositePre {
    let dims = vec2<i32>(textureDimensions(hdr_or_src_tex, 0));
    let dims_f = vec2<f32>(dims);
    let max_coord = max(dims - vec2<i32>(1), vec2<i32>(0));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), max_coord);

    var hdr = sanitize_hdr(textureLoad(hdr_or_src_tex, coord, 0).rgb);

    // Sample bloom unconditionally in uniform control flow, then gate contribution.
    let bloom_sample = sanitize_hdr(textureSampleLevel(bloom_tex, linear_sampler, in.uv, 0.0).rgb);

    let near = post.params0.y;
    let far = post.params0.z;
    let d_center = textureLoad(scene_depth_tex, coord, 0);
    let view_z = linear_depth(d_center, near, far);

    let want_ao = post.tint_key.w > 0.5 && post.ao_params.w > 0.0 && d_center < 1.0;

    var center_pos = vec4<f32>(0.0);
    var n_est = -post.cam_fwd.xyz;
    if want_ao {
        center_pos = view_pos_at(coord, dims_f, near, far);
        n_est = estimate_normal(coord, max_coord, dims_f, center_pos, near, far);
    }

    // Optional Depth-of-Field bokeh blur in linear HDR:
    // - 0.15 < blur_r < 1.6 px: variance-matched 3x3 separable filter (avoids integer-rounding
    //   pops in the focus transition zone while preserving the near-field bleed guard).
    // - blur_r >= 1.6 px: 12-tap Vogel disk with near-field bleed guard (adapted from
    //   azakhary/humanoit, MIT).
    var center_coc = 0.0;
    var blur_r = 0.0;
    if post.dof_params.w > 0.5 && post.dof_params.z > 0.0 {
        let focus_dist = post.dof_params.x;
        let focus_range = max(post.dof_params.y, 1e-4);
        let max_blur_px = post.dof_params.z;
        center_coc = clamp((view_z - focus_dist) / focus_range, -1.0, 1.0);
        blur_r = abs(center_coc) * max_blur_px;
        if blur_r > 0.15 && blur_r < 1.6 {
            // 1D kernel [a, 1 - 2a, a] has variance 2a; matching uniform disk variance blur_r^2 / 4
            // yields a = blur_r^2 / 8, saturating at the uniform 3x3 ceiling a = 1/3 near sqrt(8/3) ~= 1.633 px.
            // Scaling by smoothstep(0.15, 0.30, blur_r) makes entry from sharp C1 continuous at 0.15 px.
            let a = clamp(blur_r * blur_r * 0.125, 0.0, 1.0 / 3.0) * smoothstep(0.15, 0.30, blur_r);
            let c_w = 1.0 - 2.0 * a;
            let w_center = c_w * c_w;
            let w_card = a * c_w;
            let w_diag = a * a;
            var acc = hdr * w_center;
            var w_sum = w_center;
            for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
                for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let sc = coord + vec2<i32>(dx, dy);
                    if sc.x < 0 || sc.y < 0 || sc.x > max_coord.x || sc.y > max_coord.y {
                        continue;
                    }
                    let ds = textureLoad(scene_depth_tex, sc, 0);
                    let zs = linear_depth(ds, near, far);
                    let coc_s = clamp((zs - focus_dist) / focus_range, -1.0, 1.0);
                    // Near-field bleed guard: reject sharp foreground taps bleeding into blurred background.
                    if zs < view_z - 0.1 && abs(coc_s) < abs(center_coc) * 0.5 {
                        continue;
                    }
                    let w = select(w_diag, w_card, dx == 0 || dy == 0);
                    let sample_c = sanitize_hdr(textureLoad(hdr_or_src_tex, sc, 0).rgb);
                    acc = acc + sample_c * w;
                    w_sum = w_sum + w;
                }
            }
            hdr = sanitize_hdr(acc / w_sum);
        } else if blur_r >= 1.6 {
            var acc = hdr;
            var w_sum = 1.0;
            for (var i: i32 = 0; i < 12; i = i + 1) {
                let fi = f32(i);
                let r = sqrt((fi + 0.5) / 12.0) * blur_r;
                let ang = fi * GOLDEN_ANGLE;
                let off = vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * r));
                if off.x == 0 && off.y == 0 {
                    continue;
                }
                let sc = coord + off;
                if sc.x < 0 || sc.y < 0 || sc.x > max_coord.x || sc.y > max_coord.y {
                    continue;
                }
                let ds = textureLoad(scene_depth_tex, sc, 0);
                let zs = linear_depth(ds, near, far);
                let coc_s = clamp((zs - focus_dist) / focus_range, -1.0, 1.0);
                // Near-field bleed guard: reject sharp foreground taps bleeding into blurred background.
                if zs < view_z - 0.1 && abs(coc_s) < abs(center_coc) * 0.5 {
                    continue;
                }
                let sample_c = sanitize_hdr(textureLoad(hdr_or_src_tex, sc, 0).rgb);
                acc = acc + sample_c;
                w_sum = w_sum + 1.0;
            }
            hdr = sanitize_hdr(acc / w_sum);
        }
    }

    // Optional 15-tap golden-angle depth-buffer contact AO (adapted from kevintngo/handcraft, MIT).
    var ao_factor = 1.0;
    if want_ao {
        let radius_px = post.ao_params.x;
        let world_r = max(post.ao_params.y, 1e-4);
        let bias = post.ao_params.z;
        let strength = post.ao_params.w;
        var occ = 0.0;
        var valid_taps = 0.0;
        for (var i: i32 = 0; i < 15; i = i + 1) {
            let fi = f32(i);
            let r = sqrt((fi + 0.5) / 15.0) * radius_px;
            let ang = fi * GOLDEN_ANGLE;
            let off = vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * r));
            if off.x == 0 && off.y == 0 {
                continue;
            }
            let sc = coord + off;
            if sc.x < 0 || sc.y < 0 || sc.x > max_coord.x || sc.y > max_coord.y {
                continue;
            }
            let ds = textureLoad(scene_depth_tex, sc, 0);
            if ds >= 1.0 {
                continue;
            }
            valid_taps = valid_taps + 1.0;
            let sp = view_pos_at(sc, dims_f, near, far);
            let diff = sp.xyz - center_pos.xyz;
            // Reject out-of-range taps by L_inf norm first so `length(diff)` never overflows on huge cameras.
            let peak = max(abs(diff.x), max(abs(diff.y), abs(diff.z)));
            if peak <= world_r {
                let dist = length(diff);
                if dist > 1e-4 && dist < world_r {
                    let horiz = dot(diff, n_est);
                    if horiz > bias {
                        let range_w = clamp(1.0 - dist / world_r, 0.0, 1.0);
                        let sin_h = clamp((horiz - bias) / dist, 0.0, 1.0);
                        occ = occ + range_w * sin_h;
                    }
                }
            }
        }
        let ao_ratio = occ / max(valid_taps, 1.0);
        ao_factor = clamp(1.0 - ao_ratio * strength * 2.0, 0.0, 1.0);
        hdr = sanitize_hdr(hdr * ao_factor);
    }

    return CompositePre(hdr, bloom_sample, coord, dims_f, max_coord, d_center, view_z, ao_factor, blur_r);
}

fn composite_post(
    in: FullscreenOut,
    pre: CompositePre,
    hdr_in: vec3<f32>,
    ssgi_add: vec3<f32>,
) -> vec4<f32> {
    let near = post.params0.y;
    let far = post.params0.z;
    let coord = pre.coord;
    let dims_f = pre.dims_f;
    let max_coord = pre.max_coord;
    let d_center = pre.d_center;
    let view_z = pre.view_z;
    let ao_factor = pre.ao_factor;
    let blur_r = pre.blur_r;
    var hdr = hdr_in;

    var bloom_add = vec3<f32>(0.0);
    if post.flags.y > 0.5 {
        bloom_add = sanitize_hdr(pre.bloom_sample * post.params1.z);
        hdr = sanitize_hdr(hdr + bloom_add);
    }

    // Unified single-extinction atmosphere (global depth_fog + analytical local fog volumes)
    // followed by optional shadowed directional sun shafts, both clipped cleanly to opaque depth.
    let center_ray = post.cam_fwd.xyz + in.ndc.x * post.cam_right.xyz + in.ndc.y * post.cam_up.xyz;
    hdr = apply_atmosphere_fog(hdr, d_center, view_z, center_ray);
    let sun_shafts_add = eval_sun_shafts(coord, d_center, view_z, center_ray);
    hdr = sanitize_hdr(hdr + sun_shafts_add);

    // Optional depth-discontinuity silhouette outline.
    var outline_blend = 0.0;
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
        outline_blend = edge * outline_strength;
        let outline_rgb = sanitize_hdr(post.outline_color_strength.xyz);
        hdr = mix(hdr, outline_rgb, outline_blend);
    }

    let mode = u32(post.params0.w + 0.5);
    var ldr = apply_tint_and_tonemap(hdr, mode);

    // Optional single-pass edge-aware spatial AA (skipped when pixel is DoF-blurred
    // or touched by a silhouette outline; adapted from azakhary/humanoit, MIT).
    if post.aa_params.z > 0.5 && post.aa_params.x > 0.0 && blur_r <= 0.15 && outline_blend < 0.01 {
        let cl = clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), max_coord);
        let cr = clamp(coord + vec2<i32>(1, 0), vec2<i32>(0), max_coord);
        let cu = clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), max_coord);
        let cd = clamp(coord + vec2<i32>(0, 1), vec2<i32>(0), max_coord);
        let rgb_l = eval_aa_neighbor_ldr(cl, dims_f, near, far, mode, ao_factor, ssgi_add, bloom_add, sun_shafts_add, view_z);
        let rgb_r = eval_aa_neighbor_ldr(cr, dims_f, near, far, mode, ao_factor, ssgi_add, bloom_add, sun_shafts_add, view_z);
        let rgb_u = eval_aa_neighbor_ldr(cu, dims_f, near, far, mode, ao_factor, ssgi_add, bloom_add, sun_shafts_add, view_z);
        let rgb_d = eval_aa_neighbor_ldr(cd, dims_f, near, far, mode, ao_factor, ssgi_add, bloom_add, sun_shafts_add, view_z);
        let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
        let lc = dot(ldr, luma_w);
        let ll = dot(rgb_l, luma_w);
        let lr = dot(rgb_r, luma_w);
        let lu = dot(rgb_u, luma_w);
        let ld = dot(rgb_d, luma_w);
        let l_min = min(lc, min(min(ll, lr), min(lu, ld)));
        let l_max = max(lc, max(max(ll, lr), max(lu, ld)));
        let contrast = l_max - l_min;
        let thresh = max(post.aa_params.y, 1e-4);
        if contrast > thresh {
            let horiz_edge = abs(lu + ld - 2.0 * lc);
            let vert_edge = abs(ll + lr - 2.0 * lc);
            // Smooth C¹ transition near equal directional scores (5:3 ratio = ±0.25) with
            // a contrast-scaled denominator floor prevents discontinuous tie flips on both
            // monochrome crosses and near-zero-curvature chromatic crosses while keeping
            // clear edges (>= 5:3) purely directional (#238).
            let dir_denom = max(vert_edge + horiz_edge, max(contrast * 0.25, 1e-6));
            let dir_diff = clamp((vert_edge - horiz_edge) / dir_denom, -1.0, 1.0);
            let w_lr = smoothstep(-0.25, 0.25, dir_diff);
            let neighbor_avg = mix((rgb_u + rgb_d) * 0.5, (rgb_l + rgb_r) * 0.5, w_lr);
            let blend = smoothstep(thresh, thresh * 2.0, contrast) * post.aa_params.x * 0.5;
            ldr = mix(ldr, neighbor_avg, blend);
        }
    }

    if post.aa_params.w > 0.5 {
        let tri = tpdf_dither_srgb(vec2<u32>(coord));
        let srgb_dithered = clamp(linear_to_srgb(ldr) + vec3<f32>(tri), vec3<f32>(0.0), vec3<f32>(1.0));
        if post.flags.w > 0.5 {
            return vec4<f32>(srgb_to_linear(srgb_dithered), 1.0);
        }
        return vec4<f32>(srgb_dithered, 1.0);
    }

    return vec4<f32>(encode_target(ldr), 1.0);
}

// Pass 3 (SSGI disabled): zero SSGI call-graph or register overhead on non-SSGI HDR frames.
@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let pre = composite_pre(in);
    return composite_post(in, pre, pre.hdr, vec3<f32>(0.0));
}

// Pass 3 (SSGI active): continuous subpixel R=2.0 depth-bilateral tent upsample of half-res
// Pass 2d SSGI gather, with an exact inline full-res fallback (`eval_ssgi_at`) when all
// surrounding even-coordinate representatives are depth-rejected (e.g. 1 px odd-column/row
// silhouettes, Issue #160).
@fragment
fn fs_composite_ssgi(in: FullscreenOut) -> @location(0) vec4<f32> {
    let pre = composite_pre(in);
    let near = post.params0.y;
    let far = post.params0.z;
    var hdr = pre.hdr;
    var ssgi_add = vec3<f32>(0.0);

    if post.ssgi_params.w > 0.5 && post.ssgi_params.y > 0.0 && pre.d_center < 1.0 {
        let half_dims = vec2<i32>(textureDimensions(ssgi_tex, 0));
        let fx = 0.5 * f32(pre.coord.x);
        let fy = 0.5 * f32(pre.coord.y);
        let cx0 = pre.coord.x >> 1u;
        let cy0 = pre.coord.y >> 1u;
        var acc = vec3<f32>(0.0);
        var w_sum = 0.0;
        for (var dy: i32 = -1; dy <= 2; dy = dy + 1) {
            let hy = cy0 + dy;
            if hy < 0 || hy >= half_dims.y {
                continue;
            }
            let wy = max(0.0, 2.0 - abs(fy - f32(hy)));
            if wy <= 0.0 {
                continue;
            }
            let rep_y = min(hy * 2, pre.max_coord.y);
            for (var dx: i32 = -1; dx <= 2; dx = dx + 1) {
                let hx = cx0 + dx;
                if hx < 0 || hx >= half_dims.x {
                    continue;
                }
                let wx = max(0.0, 2.0 - abs(fx - f32(hx)));
                if wx <= 0.0 {
                    continue;
                }
                let d_coord = vec2<i32>(min(hx * 2, pre.max_coord.x), rep_y);
                let ds = textureLoad(scene_depth_tex, d_coord, 0);
                if ds >= 1.0 {
                    continue;
                }
                let zs = linear_depth(ds, near, far);
                let rel_dz = abs(zs - pre.view_z) / max(min(zs, pre.view_z), near);
                let dw = 1.0 - smoothstep(0.02, 0.15, rel_dz);
                let w = wx * wy * dw;
                if w > 0.0 {
                    let s = sanitize_hdr(textureLoad(ssgi_tex, vec2<i32>(hx, hy), 0).rgb);
                    acc = acc + s * w;
                    w_sum = w_sum + w;
                }
            }
        }
        if w_sum > 1e-4 {
            ssgi_add = sanitize_hdr(acc / w_sum);
        } else {
            ssgi_add = eval_ssgi_at(
                pre.coord,
                pre.coord,
                pre.dims_f,
                pre.max_coord,
                pre.d_center,
                near,
                far,
            );
        }
        hdr = sanitize_hdr(hdr + ssgi_add);
    }

    return composite_post(in, pre, hdr, ssgi_add);
}
