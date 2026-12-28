// Clean-room Scrim planar reflection mip-chain downsample shader (Issue #159).
//
// Evaluates an exact energy-conserving 13-tap Jimenez (SIGGRAPH 2014) checkerboard
// downsample with power-of-two weights summing to 1.000:
//   - center + 4 inner (+/-1 texel): 0.125 each (5 * 0.125 = 0.625)
//   - 4 axis midpoints (+/-2 texel): 0.0625 each (4 * 0.0625 = 0.250)
//   - 4 outer corners (+/-2 texel):  0.03125 each (4 * 0.03125 = 0.125)
//
// Two fragment entry points share the module so adapters with filterable Rgba16Float
// use hardware ClampToEdge bilinear sampling (`fs_planar_downsample_linear`) while
// strict WebGPU downlevel adapters without filterable HDR fall back cleanly to manual
// clamped bilinear `textureLoad` (`fs_planar_downsample_load`) with zero extra samplers.

@group(0) @binding(0)
var src_tex: texture_2d<f32>;

@group(0) @binding(1)
var src_sampler: sampler;

struct BlurOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_planar_blur(@builtin(vertex_index) vid: u32) -> BlurOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vid];
    var out: BlurOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let clean = select(vec3<f32>(0.0), c, c >= vec3<f32>(0.0));
    return clamp(clean, vec3<f32>(0.0), vec3<f32>(65504.0));
}

fn sample_linear_clamped(uv: vec2<f32>) -> vec3<f32> {
    let cuv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    return sanitize_hdr(textureSampleLevel(src_tex, src_sampler, cuv, 0.0).rgb);
}

fn sample_load_bilinear(uv: vec2<f32>, dims: vec2<u32>) -> vec3<f32> {
    let max_coord = vec2<i32>(max(i32(dims.x) - 1, 0), max(i32(dims.y) - 1, 0));
    let fcoord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(dims) - vec2<f32>(0.5);
    let c0 = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(c0), vec2<f32>(0.0), vec2<f32>(1.0));
    let p00 = clamp(c0, vec2<i32>(0), max_coord);
    let p10 = clamp(c0 + vec2<i32>(1, 0), vec2<i32>(0), max_coord);
    let p01 = clamp(c0 + vec2<i32>(0, 1), vec2<i32>(0), max_coord);
    let p11 = clamp(c0 + vec2<i32>(1, 1), vec2<i32>(0), max_coord);
    let s00 = sanitize_hdr(textureLoad(src_tex, p00, 0).rgb);
    let s10 = sanitize_hdr(textureLoad(src_tex, p10, 0).rgb);
    let s01 = sanitize_hdr(textureLoad(src_tex, p01, 0).rgb);
    let s11 = sanitize_hdr(textureLoad(src_tex, p11, 0).rgb);
    return mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
}

@fragment
fn fs_planar_downsample_linear(in: BlurOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let t = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let uv = in.uv;
    let a = sample_linear_clamped(uv + vec2<f32>(-2.0 * t.x, -2.0 * t.y));
    let b = sample_linear_clamped(uv + vec2<f32>(0.0, -2.0 * t.y));
    let c = sample_linear_clamped(uv + vec2<f32>(2.0 * t.x, -2.0 * t.y));
    let d = sample_linear_clamped(uv + vec2<f32>(-2.0 * t.x, 0.0));
    let e = sample_linear_clamped(uv);
    let f = sample_linear_clamped(uv + vec2<f32>(2.0 * t.x, 0.0));
    let g = sample_linear_clamped(uv + vec2<f32>(-2.0 * t.x, 2.0 * t.y));
    let h = sample_linear_clamped(uv + vec2<f32>(0.0, 2.0 * t.y));
    let i = sample_linear_clamped(uv + vec2<f32>(2.0 * t.x, 2.0 * t.y));
    let j = sample_linear_clamped(uv + vec2<f32>(-t.x, -t.y));
    let k = sample_linear_clamped(uv + vec2<f32>(t.x, -t.y));
    let l = sample_linear_clamped(uv + vec2<f32>(-t.x, t.y));
    let m = sample_linear_clamped(uv + vec2<f32>(t.x, t.y));
    let rgb = (e + j + k + l + m) * 0.125
        + (b + d + f + h) * 0.0625
        + (a + c + g + i) * 0.03125;
    return vec4<f32>(sanitize_hdr(rgb), 1.0);
}

@fragment
fn fs_planar_downsample_load(in: BlurOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(src_tex, 0);
    let t = vec2<f32>(1.0) / max(vec2<f32>(dims), vec2<f32>(1.0));
    let uv = in.uv;
    let a = sample_load_bilinear(uv + vec2<f32>(-2.0 * t.x, -2.0 * t.y), dims);
    let b = sample_load_bilinear(uv + vec2<f32>(0.0, -2.0 * t.y), dims);
    let c = sample_load_bilinear(uv + vec2<f32>(2.0 * t.x, -2.0 * t.y), dims);
    let d = sample_load_bilinear(uv + vec2<f32>(-2.0 * t.x, 0.0), dims);
    let e = sample_load_bilinear(uv, dims);
    let f = sample_load_bilinear(uv + vec2<f32>(2.0 * t.x, 0.0), dims);
    let g = sample_load_bilinear(uv + vec2<f32>(-2.0 * t.x, 2.0 * t.y), dims);
    let h = sample_load_bilinear(uv + vec2<f32>(0.0, 2.0 * t.y), dims);
    let i = sample_load_bilinear(uv + vec2<f32>(2.0 * t.x, 2.0 * t.y), dims);
    let j = sample_load_bilinear(uv + vec2<f32>(-t.x, -t.y), dims);
    let k = sample_load_bilinear(uv + vec2<f32>(t.x, -t.y), dims);
    let l = sample_load_bilinear(uv + vec2<f32>(-t.x, t.y), dims);
    let m = sample_load_bilinear(uv + vec2<f32>(t.x, t.y), dims);
    let rgb = (e + j + k + l + m) * 0.125
        + (b + d + f + h) * 0.0625
        + (a + c + g + i) * 0.03125;
    return vec4<f32>(sanitize_hdr(rgb), 1.0);
}
