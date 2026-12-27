//! Neutral, agent-inspectable TOML theme tokens (`UiTheme`) and strict color
//! parsing / validation for `scrim-ui`.

use scrim_core::Error;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::{canon_f32, ui_err};

/// Maximum TOML theme file size read from disk (`1 MiB`).
pub const MAX_THEME_FILE_BYTES: usize = 1024 * 1024;

/// Spacing tokens (pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemeSpacing {
    pub unit_px: f32,
    pub pad_sm: f32,
    pub pad_md: f32,
    pub pad_lg: f32,
    pub gap_sm: f32,
    pub gap_md: f32,
    pub gap_lg: f32,
    pub border_px: f32,
    pub scrollbar_px: f32,
}

impl Default for ThemeSpacing {
    fn default() -> Self {
        Self {
            unit_px: 4.0,
            pad_sm: 6.0,
            pad_md: 10.0,
            pad_lg: 16.0,
            gap_sm: 6.0,
            gap_md: 10.0,
            gap_lg: 16.0,
            border_px: 1.0,
            scrollbar_px: 8.0,
        }
    }
}

/// Corner radii tokens (pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemeRadii {
    pub none: f32,
    pub sm: f32,
    pub md: f32,
    pub lg: f32,
    pub pill: f32,
}

impl Default for ThemeRadii {
    fn default() -> Self {
        Self {
            none: 0.0,
            sm: 3.0,
            md: 6.0,
            lg: 10.0,
            pill: 999.0,
        }
    }
}

/// Bitmap typography scale tokens (integer scale multipliers on the built-in 5×7 font).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemeTypography {
    pub scale_sm: u8,
    pub scale_md: u8,
    pub scale_lg: u8,
    pub line_gap_px: f32,
    pub letter_gap_px: f32,
}

impl Default for ThemeTypography {
    fn default() -> Self {
        Self {
            scale_sm: 1,
            scale_md: 2,
            scale_lg: 3,
            line_gap_px: 3.0,
            letter_gap_px: 1.0,
        }
    }
}

/// Neutral high-contrast slate/gray sRGB RGBA8 palette tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemePalette {
    #[serde(deserialize_with = "de_color_rgba")]
    pub canvas_bg: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub surface: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub surface_alt: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub control_bg: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub control_hover: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub control_active: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub accent: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub accent_fg: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub text: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub text_muted: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub border: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub track_bg: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub track_fill: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub danger: [u8; 4],
    #[serde(deserialize_with = "de_color_rgba")]
    pub ok: [u8; 4],
}

impl Default for ThemePalette {
    fn default() -> Self {
        // Carefully chosen neutral slate defaults exceeding WCAG 2.1 AA (>= 7:1 primary text).
        Self {
            canvas_bg: [18, 22, 28, 255],
            surface: [28, 33, 42, 255],
            surface_alt: [38, 45, 57, 255],
            control_bg: [46, 55, 70, 255],
            control_hover: [58, 70, 88, 255],
            control_active: [70, 86, 108, 255],
            accent: [56, 152, 228, 255],
            accent_fg: [12, 16, 22, 255],
            text: [236, 241, 248, 255],
            text_muted: [168, 180, 198, 255],
            border: [86, 98, 118, 255],
            track_bg: [22, 27, 35, 255],
            track_fill: [74, 174, 244, 255],
            danger: [226, 84, 84, 255],
            ok: [66, 196, 134, 255],
        }
    }
}

/// Focus ring styling tokens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemeFocus {
    #[serde(deserialize_with = "de_color_rgba")]
    pub ring_color: [u8; 4],
    pub ring_width_px: f32,
    pub ring_offset_px: f32,
}

impl Default for ThemeFocus {
    fn default() -> Self {
        Self {
            ring_color: [110, 206, 255, 255],
            ring_width_px: 2.0,
            ring_offset_px: 1.0,
        }
    }
}

/// WCAG 2.1 contrast thresholds embedded in the theme.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemeContrast {
    pub min_normal: f32,
    pub min_large: f32,
    pub large_scale_threshold: u8,
}

impl Default for ThemeContrast {
    fn default() -> Self {
        Self {
            min_normal: 4.5,
            min_large: 3.0,
            large_scale_threshold: 3,
        }
    }
}

/// Complete deterministic UI design token set (`UiTheme`), deserializable from TOML.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiTheme {
    pub spacing: ThemeSpacing,
    pub radii: ThemeRadii,
    pub typography: ThemeTypography,
    pub palette: ThemePalette,
    pub focus: ThemeFocus,
    pub contrast: ThemeContrast,
}

impl UiTheme {
    /// Parses a [`UiTheme`] from a TOML string and runs strict validation.
    pub fn from_toml_str(src: &str) -> Result<Self, Error> {
        if src.len() > MAX_THEME_FILE_BYTES {
            return Err(ui_err(format!(
                "theme TOML length {} exceeds limit ({MAX_THEME_FILE_BYTES} bytes)",
                src.len()
            )));
        }
        let mut theme: Self =
            toml::from_str(src).map_err(|e| ui_err(format!("invalid UiTheme TOML: {e}")))?;
        theme.canonicalize();
        theme.validate()?;
        Ok(theme)
    }

    /// Reads and validates a [`UiTheme`] TOML file from disk, rejecting symlink leaves,
    /// non-regular files, and files exceeding [`MAX_THEME_FILE_BYTES`].
    pub fn from_toml_file(path: &Path) -> Result<Self, Error> {
        let lmeta = std::fs::symlink_metadata(path).map_err(|e| {
            ui_err(format!(
                "failed to stat theme file `{}`: {e}",
                path.display()
            ))
        })?;
        if lmeta.file_type().is_symlink() {
            return Err(ui_err(format!(
                "theme path `{}` must not be a symlink",
                path.display()
            )));
        }
        if !lmeta.file_type().is_file() {
            return Err(ui_err(format!(
                "theme path `{}` is not a regular file",
                path.display()
            )));
        }
        if lmeta.len() > (MAX_THEME_FILE_BYTES as u64) {
            return Err(ui_err(format!(
                "theme file `{}` exceeds {} byte limit",
                path.display(),
                MAX_THEME_FILE_BYTES
            )));
        }
        let file = File::open(path).map_err(|e| {
            ui_err(format!(
                "failed to open theme file `{}`: {e}",
                path.display()
            ))
        })?;
        let fmeta = file.metadata().map_err(|e| {
            ui_err(format!(
                "failed to stat opened theme file `{}`: {e}",
                path.display()
            ))
        })?;
        if !fmeta.file_type().is_file() {
            return Err(ui_err(format!(
                "theme path `{}` is not a regular file",
                path.display()
            )));
        }
        if fmeta.len() > (MAX_THEME_FILE_BYTES as u64) {
            return Err(ui_err(format!(
                "theme file `{}` exceeds {} byte limit",
                path.display(),
                MAX_THEME_FILE_BYTES
            )));
        }
        let mut buf = Vec::new();
        let cap = (MAX_THEME_FILE_BYTES + 1) as u64;
        file.take(cap).read_to_end(&mut buf).map_err(|e| {
            ui_err(format!(
                "failed to read theme file `{}`: {e}",
                path.display()
            ))
        })?;
        if buf.len() > MAX_THEME_FILE_BYTES {
            return Err(ui_err(format!(
                "theme file `{}` exceeds {} byte limit",
                path.display(),
                MAX_THEME_FILE_BYTES
            )));
        }
        let text = String::from_utf8(buf).map_err(|e| {
            ui_err(format!(
                "theme file `{}` is not valid UTF-8: {e}",
                path.display()
            ))
        })?;
        Self::from_toml_str(&text)
    }

    /// Normalizes `-0.0` floats to `+0.0` for bit-exact serialization and hashing.
    pub fn canonicalize(&mut self) {
        self.spacing.unit_px = canon_f32(self.spacing.unit_px);
        self.spacing.pad_sm = canon_f32(self.spacing.pad_sm);
        self.spacing.pad_md = canon_f32(self.spacing.pad_md);
        self.spacing.pad_lg = canon_f32(self.spacing.pad_lg);
        self.spacing.gap_sm = canon_f32(self.spacing.gap_sm);
        self.spacing.gap_md = canon_f32(self.spacing.gap_md);
        self.spacing.gap_lg = canon_f32(self.spacing.gap_lg);
        self.spacing.border_px = canon_f32(self.spacing.border_px);
        self.spacing.scrollbar_px = canon_f32(self.spacing.scrollbar_px);
        self.radii.none = canon_f32(self.radii.none);
        self.radii.sm = canon_f32(self.radii.sm);
        self.radii.md = canon_f32(self.radii.md);
        self.radii.lg = canon_f32(self.radii.lg);
        self.radii.pill = canon_f32(self.radii.pill);
        self.typography.line_gap_px = canon_f32(self.typography.line_gap_px);
        self.typography.letter_gap_px = canon_f32(self.typography.letter_gap_px);
        self.focus.ring_width_px = canon_f32(self.focus.ring_width_px);
        self.focus.ring_offset_px = canon_f32(self.focus.ring_offset_px);
        self.contrast.min_normal = canon_f32(self.contrast.min_normal);
        self.contrast.min_large = canon_f32(self.contrast.min_large);
    }

    /// Strictly validates all spacing, radii, typography, focus, and contrast ranges.
    pub fn validate(&self) -> Result<(), Error> {
        let check_nonneg = |name: &str, v: f32, max: f32| -> Result<(), Error> {
            if !v.is_finite() || v < 0.0 || v > max {
                return Err(ui_err(format!(
                    "theme.{name} = {v} out of range [0.0..={max}]"
                )));
            }
            Ok(())
        };
        let check_pos = |name: &str, v: f32, max: f32| -> Result<(), Error> {
            if !v.is_finite() || v <= 0.0 || v > max {
                return Err(ui_err(format!(
                    "theme.{name} = {v} out of range (0.0..={max}]"
                )));
            }
            Ok(())
        };

        check_pos("spacing.unit_px", self.spacing.unit_px, 64.0)?;
        check_nonneg("spacing.pad_sm", self.spacing.pad_sm, 256.0)?;
        check_nonneg("spacing.pad_md", self.spacing.pad_md, 256.0)?;
        check_nonneg("spacing.pad_lg", self.spacing.pad_lg, 256.0)?;
        check_nonneg("spacing.gap_sm", self.spacing.gap_sm, 256.0)?;
        check_nonneg("spacing.gap_md", self.spacing.gap_md, 256.0)?;
        check_nonneg("spacing.gap_lg", self.spacing.gap_lg, 256.0)?;
        check_nonneg("spacing.border_px", self.spacing.border_px, 32.0)?;
        check_pos("spacing.scrollbar_px", self.spacing.scrollbar_px, 64.0)?;

        check_nonneg("radii.none", self.radii.none, 1024.0)?;
        check_nonneg("radii.sm", self.radii.sm, 1024.0)?;
        check_nonneg("radii.md", self.radii.md, 1024.0)?;
        check_nonneg("radii.lg", self.radii.lg, 1024.0)?;
        check_nonneg("radii.pill", self.radii.pill, 4096.0)?;

        for (name, sc) in [
            ("typography.scale_sm", self.typography.scale_sm),
            ("typography.scale_md", self.typography.scale_md),
            ("typography.scale_lg", self.typography.scale_lg),
        ] {
            if sc == 0 || sc > 16 {
                return Err(ui_err(format!("theme.{name} = {sc} out of range [1..=16]")));
            }
        }
        check_nonneg("typography.line_gap_px", self.typography.line_gap_px, 64.0)?;
        check_nonneg(
            "typography.letter_gap_px",
            self.typography.letter_gap_px,
            32.0,
        )?;

        check_nonneg("focus.ring_width_px", self.focus.ring_width_px, 32.0)?;
        check_nonneg("focus.ring_offset_px", self.focus.ring_offset_px, 32.0)?;

        if !self.contrast.min_normal.is_finite()
            || self.contrast.min_normal < 1.0
            || self.contrast.min_normal > 21.0
        {
            return Err(ui_err(format!(
                "theme.contrast.min_normal = {} out of range [1.0..=21.0]",
                self.contrast.min_normal
            )));
        }
        if !self.contrast.min_large.is_finite()
            || self.contrast.min_large < 1.0
            || self.contrast.min_large > 21.0
        {
            return Err(ui_err(format!(
                "theme.contrast.min_large = {} out of range [1.0..=21.0]",
                self.contrast.min_large
            )));
        }
        if self.contrast.large_scale_threshold == 0 || self.contrast.large_scale_threshold > 16 {
            return Err(ui_err(format!(
                "theme.contrast.large_scale_threshold = {} out of range [1..=16]",
                self.contrast.large_scale_threshold
            )));
        }
        Ok(())
    }
}

/// Parses an sRGB RGBA8 color from `#rrggbb` or `#rrggbbaa` hex text.
pub fn parse_color_rgba(input: &str) -> Result<[u8; 4], Error> {
    let s = input.trim();
    let hex = s
        .strip_prefix('#')
        .ok_or_else(|| ui_err(format!("color `{input}` must be `#rrggbb` or `#rrggbbaa`")))?;
    if !hex.is_ascii() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ui_err(format!(
            "invalid hex color `{input}`: expected 6 or 8 ASCII hex digits"
        )));
    }
    let parse_byte = |pair: &str| -> Result<u8, Error> {
        u8::from_str_radix(pair, 16).map_err(|_| ui_err(format!("invalid hex color `{input}`")))
    };
    match hex.len() {
        6 => Ok([
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            255,
        ]),
        8 => Ok([
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            parse_byte(&hex[6..8])?,
        ]),
        _ => Err(ui_err(format!(
            "hex color `{input}` must have 6 or 8 hex digits"
        ))),
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ColorRepr {
    Arr([u8; 4]),
    Hex(String),
}

fn de_color_rgba<'de, D>(deserializer: D) -> Result<[u8; 4], D::Error>
where
    D: serde::Deserializer<'de>,
{
    match ColorRepr::deserialize(deserializer)? {
        ColorRepr::Arr(arr) => Ok(arr),
        ColorRepr::Hex(s) => parse_color_rgba(&s).map_err(serde::de::Error::custom),
    }
}
