//! Prescriptive error catalog, JSON/TOML conversion helpers, and atomic file I/O.

use scrim_core::{Error, MAX_JSON_DEPTH, Value};
use scrim_math::hash::Fnv1a64;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;

/// Machine-readable catalog of Scrim's stable `E-*` error codes (emitted by `scrim describe errors`).
pub const ERROR_CODES: &[(&str, &str)] = &[
    (
        "E-USAGE",
        "Invalid CLI subcommand, unknown flag, missing argument, or malformed flag value",
    ),
    (
        "E-IO",
        "Filesystem read/write failure when loading or writing a scenario, game.toml, snapshot, recording, trace, metrics store, CSV/TSV, SVG, or PNG",
    ),
    (
        "E-SCENARIO",
        "Invalid scenario or game.toml schema, unknown key, missing plugin, or invalid determinism config",
    ),
    (
        "E-SCENE",
        "Invalid declarative TOML scene/prefab schema, extends cycle/depth/symlink violation, duplicate/dangling symbolic entity ref, or Parent cycle",
    ),
    (
        "E-CONTROL",
        "Live control protocol (TCP JSON-RPC / MCP / ctl / attach) bind, framing, method, or snapshot slot error",
    ),
    (
        "E-RUNNER",
        "Failed to resolve, build, or execute a game's delegated runner binary",
    ),
    (
        "E-PATH",
        "Unknown store/field/channel/command path, invalid literal, or mismatched JSON value type",
    ),
    (
        "E-RANGE",
        "Numeric value outside a reflected field's declared `[lo..=hi]` range",
    ),
    (
        "E-ACCESS",
        "System attempted to read/write a store not declared in its schedule access manifest",
    ),
    (
        "E-SCHEDULE",
        "Schedule resolution failure: unknown system, cycle, conflicting parallel access, or faulted App (use `[[order]]` / `order_tick` or `[[schedule.order]]` to order already-scheduled plugins)",
    ),
    (
        "E-SNAPSHOT",
        "Corrupt, truncated, incompatible, or out-of-budget binary snapshot or recording",
    ),
    (
        "E-DETERMINISM",
        "Determinism check failed: divergence across rates, serial/parallel, replay, or snapshot restore",
    ),
    (
        "E-INVARIANT",
        "Built-in invariant, detector, expectation, or plugin assertion failed (including 0-sample checks)",
    ),
    (
        "E-SYSTEM",
        "Domain error returned from a user simulation system or plugin method",
    ),
    (
        "E-MATH",
        "Deterministic math domain error or invalid numeric invariant violation",
    ),
    (
        "E-PHYSICS",
        "Deterministic physics validation error: non-finite pose/config, missing Transform/Collider, or invalid body/controller combination",
    ),
    (
        "E-NAV",
        "Deterministic navigation validation error: invalid NavMesh/builder geometry, missing Transform, non-unit scale, or invalid NavAgent/NavObstacle/NavConfig/query input",
    ),
    (
        "E-ANIM",
        "Deterministic animation validation error: invalid Skeleton/AnimClip/AnimLibrary, missing skeleton/clip/bone, orphan IK/LookAt/Spring component, non-unit scale, or invalid pose/config input",
    ),
    (
        "E-STREAM",
        "Deterministic streaming validation error: invalid StreamConfig/hysteresis rings/ring size cap, missing Transform on StreamAnchor, non-unit scale, cell_size_m change while cells/queued loads/thrash history exist, or invalid complete_load payload/size",
    ),
    (
        "E-AUDIO",
        "Deterministic audio validation error: invalid AudioBank/Clip/Cue/Listener/AudioConfig/AudioEmitter/AudioListener, missing Transform, non-unit scale, unsupported sample rate, or invalid WAV/spectrogram/QA parameters",
    ),
    (
        "E-UI",
        "Deterministic UI validation error: invalid UiTheme/UiTree/UiNode/WidgetKind/UiConfig/viewport, asset dimension or byte budget overflow, cyclic/deep tree, invalid focus/scroll/script op, or PNG raster codec error",
    ),
    (
        "E-RENDER",
        "Render IR validation failure, GPU/Lavapipe adapter error, PNG codec failure, or visual check error",
    ),
    (
        "E-ASSET",
        "Deterministic asset import validation error: invalid glTF/GLB container, schema, buffer bounds, URI/path traversal, codec, skin, or animation data",
    ),
    (
        "E-IP-CHECK",
        "Clean-room / IP scanner detected forbidden reference tokens, markers, or symlinks",
    ),
];

/// Constructs an `E-USAGE` error.
#[inline]
pub fn usage(msg: impl Into<String>) -> Error {
    Error::new("E-USAGE", msg)
}

/// Constructs an `E-IO` error.
#[inline]
pub fn io_err(msg: impl Into<String>) -> Error {
    Error::new("E-IO", msg)
}

/// Constructs an `E-SCENARIO` error.
#[inline]
pub fn scenario_err(msg: impl Into<String>) -> Error {
    Error::new("E-SCENARIO", msg)
}

/// Constructs an `E-CONTROL` error.
#[inline]
pub fn control_err(msg: impl Into<String>) -> Error {
    Error::new("E-CONTROL", msg)
}

/// Constructs an `E-RUNNER` error.
#[inline]
pub fn runner_err(msg: impl Into<String>) -> Error {
    Error::new("E-RUNNER", msg)
}

/// Converts a `toml::Value` into a `serde_json::Value` strictly, rejecting
/// non-finite floats, TOML datetimes, and excessive nesting depth.
pub fn toml_to_json(v: &toml::Value, path: &str) -> Result<Value, Error> {
    toml_to_json_inner(v, path, MAX_JSON_DEPTH)
}

fn toml_to_json_inner(v: &toml::Value, path: &str, depth: usize) -> Result<Value, Error> {
    if depth == 0 {
        return Err(scenario_err(format!(
            "{path}: TOML value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    match v {
        toml::Value::String(s) => Ok(Value::String(s.clone())),
        toml::Value::Integer(i) => Ok(serde_json::json!(*i)),
        toml::Value::Float(f) => {
            if !f.is_finite() {
                return Err(scenario_err(format!(
                    "{path}: non-finite float `{f}` is not allowed"
                )));
            }
            let clean = if *f == 0.0 { 0.0 } else { *f };
            serde_json::Number::from_f64(clean)
                .map(Value::Number)
                .ok_or_else(|| scenario_err(format!("{path}: float `{f}` cannot encode to JSON")))
        }
        toml::Value::Boolean(b) => Ok(Value::Bool(*b)),
        toml::Value::Datetime(dt) => Err(scenario_err(format!(
            "{path}: TOML datetime `{dt}` is not a supported simulation value (use seconds or string)"
        ))),
        toml::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                out.push(toml_to_json_inner(
                    item,
                    &format!("{path}[{idx}]"),
                    depth - 1,
                )?);
            }
            Ok(Value::Array(out))
        }
        toml::Value::Table(tbl) => {
            let mut map = serde_json::Map::with_capacity(tbl.len());
            for (k, val) in tbl {
                map.insert(
                    k.clone(),
                    toml_to_json_inner(val, &format!("{path}.{k}"), depth - 1)?,
                );
            }
            Ok(Value::Object(map))
        }
    }
}

pub(crate) fn canonicalize_json_zeros(v: Value) -> Value {
    match v {
        Value::Number(n) => {
            if n.is_f64()
                && let Some(f) = n.as_f64()
                && f == 0.0
                && f.is_sign_negative()
                && let Some(pos_zero) = serde_json::Number::from_f64(0.0)
            {
                return Value::Number(pos_zero);
            }
            Value::Number(n)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(canonicalize_json_zeros).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, val)| (k, canonicalize_json_zeros(val)))
                .collect(),
        ),
        other => other,
    }
}

/// Parses a CLI `--set path=value` value token as JSON, falling back to a bare
/// string for unquoted enum variants or identifiers (e.g. `mode=Boost`).
pub fn parse_cli_value(raw: &str) -> Result<Value, Error> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(usage("empty value in `--set path=value`"));
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(canonicalize_json_zeros(v));
    }
    let lower = trimmed.to_ascii_lowercase();
    let looks_malformed_literal = trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.starts_with('"')
        || trimmed.starts_with('\'')
        || trimmed.starts_with('-')
        || trimmed.starts_with('+')
        || trimmed.starts_with('.')
        || trimmed.as_bytes()[0].is_ascii_digit()
        || matches!(lower.as_str(), "nan" | "inf" | "infinity");
    if looks_malformed_literal {
        return Err(usage(format!(
            "invalid JSON value `{trimmed}` in `--set path=value` (quote strings with `\"...\"` if a literal string was intended)"
        )));
    }
    Ok(Value::String(trimmed.to_string()))
}

/// Validates a CLI output file path argument before running expensive work,
/// rejecting empty paths, trailing slashes, existing directories, and invalid
/// file names with `E-USAGE`.
pub fn validate_output_file_arg(path: &Path, flag: &str) -> Result<(), Error> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(usage(format!("`{flag}` path must not be empty")));
    }
    if path.is_dir() || raw.ends_with(b"/") || raw.ends_with(b"\\") {
        return Err(usage(format!(
            "`{flag}` path `{}` must be a file path, not a directory",
            path.display()
        )));
    }
    if path.file_name().and_then(|n| n.to_str()).is_none() {
        return Err(usage(format!(
            "`{flag}` path `{}` must have a valid UTF-8 output file name",
            path.display()
        )));
    }
    Ok(())
}

/// TOCTOU-resistant bounded regular-file reader rejecting symlinks, non-regular
/// files, concurrent symlink swaps (Unix `(dev, ino)` equality check), and
/// payloads exceeding `max_bytes`.
pub(crate) fn read_bounded_regular_file(
    path: &Path,
    max_bytes: u64,
    kind: &str,
) -> Result<Vec<u8>, Error> {
    use std::io::Read;

    let lmeta =
        fs::symlink_metadata(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if lmeta.file_type().is_symlink() {
        return Err(io_err(format!(
            "{}: {kind} must not be a symlink",
            path.display()
        )));
    }
    if !lmeta.file_type().is_file() {
        return Err(io_err(format!(
            "{}: {kind} path must be a regular file",
            path.display()
        )));
    }
    if lmeta.len() > max_bytes {
        return Err(io_err(format!(
            "{}: {kind} size {} bytes exceeds limit ({max_bytes} bytes)",
            path.display(),
            lmeta.len()
        )));
    }

    let file = fs::File::open(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    let fmeta = file
        .metadata()
        .map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if !fmeta.file_type().is_file() {
        return Err(io_err(format!(
            "{}: {kind} path must be a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if fmeta.dev() != lmeta.dev() || fmeta.ino() != lmeta.ino() {
            return Err(io_err(format!(
                "{}: {kind} changed concurrently while opening (possible symlink swap)",
                path.display()
            )));
        }
    }
    if fmeta.len() > max_bytes {
        return Err(io_err(format!(
            "{}: {kind} size {} bytes exceeds limit ({max_bytes} bytes)",
            path.display(),
            fmeta.len()
        )));
    }

    let mut bytes = Vec::with_capacity(usize::try_from(fmeta.len()).unwrap_or(0).min(1024 * 1024));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(io_err(format!(
            "{}: {kind} size exceeds limit ({max_bytes} bytes)",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Writes `bytes` to `path` atomically (`O_EXCL` temp file in parent directory
/// + `sync_all` + `rename`) without any process-wide mutable global counter.
pub fn replace_file(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let raw = path.as_os_str().as_encoded_bytes();
    if path.is_dir() || raw.ends_with(b"/") || raw.ends_with(b"\\") {
        return Err(io_err(format!(
            "{}: target path is a directory",
            path.display()
        )));
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.exists() {
        fs::create_dir_all(parent)
            .map_err(|e| io_err(format!("{}: create dir: {e}", parent.display())))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| io_err(format!("{}: invalid output file name", path.display())))?;

    let mut base = Fnv1a64::new();
    base.write_u64(u64::from(std::process::id()));
    base.write_str(&format!("{:?}", std::thread::current().id()));
    base.write_str(file_name);
    let base_hash = base.finish();

    let mut created = None;
    for nonce in 0u64..128 {
        let mut h = Fnv1a64::new();
        h.write_u64(base_hash);
        h.write_u64(nonce);
        let tmp = parent.join(format!(".{file_name}.tmp.{:016x}", h.finish()));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => {
                created = Some((tmp, file));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(io_err(format!("{}: create temp file: {e}", path.display())));
            }
        }
    }
    let Some((tmp, mut file)) = created else {
        return Err(io_err(format!(
            "{}: failed to allocate unique temp file after 128 attempts",
            path.display()
        )));
    };
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(io_err(format!("{}: write: {e}", path.display())));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(io_err(format!("{}: rename: {e}", path.display())));
    }
    Ok(())
}
