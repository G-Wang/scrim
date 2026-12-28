// One pass after all post effects. The two surfaces have identical
// rasterization and camera transforms, including for skinned triangles.
struct Cue {
    tint: vec4<f32>,
    // near, far, minimum separation in metres, native sRGB attachment
    params: vec4<f32>,
}
@group(0) @binding(0) var<uniform> cue: Cue;
@group(0) @binding(1) var scene: texture_depth_2d;
@group(0) @binding(2) var selected: texture_depth_2d;

@vertex
fn vs_fullscreen(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// Factor z(s) - z(d) before evaluating it. Subtracting two rounded
// view positions can erase small separations far from the camera.
fn separation(s: f32, d: f32) -> f32 {
    let ratio = cue.params.x / cue.params.y;
    let selected_z = min(cue.params.y, cue.params.x / ((1.0 - s) + s * ratio));
    return selected_z * (((s - d) * (1.0 - ratio)) / ((1.0 - d) + d * ratio));
}

@fragment
fn fs_cue(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let s = textureLoad(selected, p, 0);
    let d = textureLoad(scene, p, 0);
    // Nearest selected depth only. Visible fingers, armor, etc. suppress
    // selected surfaces behind them, even with a zero depth threshold.
    if s >= 1.0 || s <= d {
        discard;
    }
    if cue.params.z > 0.0 && separation(s, d) <= cue.params.z {
        discard;
    }
    // Hardware blends linear RGB on *UnormSrgb attachments. Plain
    // *Unorm attachments already hold sRGB-encoded scene colors, so
    // encode the tint first and blend in that same space.
    let rgb = cue.tint.rgb;
    if cue.params.w > 0.5 {
        return cue.tint;
    }
    // select evaluates both paths, including the power at black.
    let curved = pow(max(rgb, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4));
    let encoded = select(1.055 * curved - 0.055,
                         rgb * 12.92, rgb <= vec3<f32>(0.0031308));
    return vec4<f32>(encoded, cue.tint.a);
}
