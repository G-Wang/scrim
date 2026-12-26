//! Deterministic luminance and video luma calculations.
//!
//! All floating-point weights are evaluated in explicit left-to-right order so
//! results agree bit-for-bit across architectures.

/// Rec. 709 luminance weighted sum of `[r, g, b]`.
#[inline]
pub fn rec709([r, g, b]: [f64; 3]) -> f64 {
    ((0.2126 * r) + (0.7152 * g)) + (0.0722 * b)
}

/// Rec. 709 luminance weighted sum in `f32`.
#[inline]
pub fn rec709_f32([r, g, b]: [f32; 3]) -> f32 {
    ((0.2126 * r) + (0.7152 * g)) + (0.0722 * b)
}

/// BT.601 luma weighted sum of `[r, g, b]`.
#[inline]
pub fn bt601([r, g, b]: [f64; 3]) -> f64 {
    ((0.299 * r) + (0.587 * g)) + (0.114 * b)
}

/// BT.601 luma weighted sum in `f32`.
#[inline]
pub fn bt601_f32([r, g, b]: [f32; 3]) -> f32 {
    ((0.299 * r) + (0.587 * g)) + (0.114 * b)
}

/// Limited-range BT.601 Y' luma (`16..=235`) of an sRGB-encoded 8-bit pixel,
/// matching `yuv420p` video encoding (exact integer arithmetic).
#[inline]
pub const fn y_of(r: u8, g: u8, b: u8) -> u8 {
    (((66 * r as u32 + 129 * g as u32 + 25 * b as u32 + 128) >> 8) as u8) + 16
}
