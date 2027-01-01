//! Declarative TOML scenes and prefabs ([`SceneSpec`], [`PrefabSpec`], [`EntitySpec`]),
//! deterministic inheritance & flattening ([`ResolvedScene`]), 2-pass atomic pre-spawn
//! validation ([`validate_scene`], [`spawn_scene`]), and machine-readable schema
//! introspection ([`describe_scene_json`]).
//!
//! Designed for coding agents and 4-way cross-platform determinism:
//! - `#![forbid(unsafe_code)]`, zero `HashMap`/`HashSet`, zero wall-clock or OS-thread usage.
//! - [`parse_scene_str`] and [`load_scene_with`] are pure and `wasm32-unknown-unknown` safe.
//! - [`load_scene`] rejects symlinks and non-regular files on every file in the `extends`
//!   chain, enforces [`MAX_SCENE_FILE_BYTES`], detects canonical cycles, and enforces
//!   [`MAX_SCENE_DEPTH`].
//! - [`spawn_scene`] runs full Pass 0 validation before spawning a single entity or writing a
//!   single resource, guaranteeing zero partial [`World`] mutations on error.

use crate::error::Error;
use crate::reflect::{FieldInfo, MAX_JSON_DEPTH};
use crate::world::{Entity, Kind, StoreInfo, World};
use scrim_math::hash::Fnv1a64;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

/// Maximum `extends` inheritance hops across scene files (root + up to 16 parents).
pub const MAX_SCENE_DEPTH: usize = 16;
/// Maximum `extends` inheritance hops across `[prefab.*]` templates.
pub const MAX_PREFAB_DEPTH: usize = 16;
/// Maximum nested `children` depth during prefab & entity flattening.
pub const MAX_CHILD_DEPTH: usize = 32;
/// Maximum flattened entity count produced by a single [`ResolvedScene`].
pub const MAX_SCENE_ENTITIES: usize = 65_536;
/// Maximum byte length allowed per scene TOML file (`8 MiB`).
pub const MAX_SCENE_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum cumulative expanded payload budget across all resolved resources & entities (`32 MiB`).
pub const MAX_SCENE_EXPANDED_BYTES: usize = 32 * 1024 * 1024;

/// Prescriptive `E-SCENE` error constructor.
#[inline]
pub fn scene_err(msg: impl Into<String>) -> Error {
    Error::new("E-SCENE", msg)
}

/// Validates that `raw` is a portable, relative scene path (non-empty, no NUL bytes,
/// no backslashes, no Windows drive prefixes like `C:foo`, and not absolute/rooted).
pub fn validate_relative_scene_path(raw: &str, context: &str) -> Result<(), Error> {
    if raw.trim().is_empty() {
        return Err(scene_err(format!("{context}: path must not be empty")));
    }
    if raw != raw.trim() {
        return Err(scene_err(format!(
            "{context}: path `{raw}` must not have leading or trailing whitespace"
        )));
    }
    if raw.contains('\0') {
        return Err(scene_err(format!("{context}: path contains NUL byte")));
    }
    if raw.contains('\\') {
        return Err(scene_err(format!(
            "{context}: path `{raw}` must use forward slashes `/` instead of backslashes `\\`"
        )));
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(scene_err(format!(
            "{context}: path `{raw}` must be relative (drive-prefixed paths are forbidden)"
        )));
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return Err(scene_err(format!(
            "{context}: path `{raw}` must be a relative path"
        )));
    }
    for comp in p.components() {
        match comp {
            Component::RootDir | Component::Prefix(_) => {
                return Err(scene_err(format!(
                    "{context}: path `{raw}` must be a relative path without root or drive prefix"
                )));
            }
            Component::CurDir | Component::ParentDir | Component::Normal(_) => {}
        }
    }
    Ok(())
}

/// Walks every `Component::Normal` segment of relative path `rel` starting from `base`
/// and rejects any intermediate or leaf symlink with `E-SCENE`.
///
/// Only segments appended beyond `base` are inspected, so host OS root symlinks
/// (such as macOS `/var -> /private/var`) inside an already-resolved `base` do not
/// trigger false positives.
pub fn check_no_symlink_components(base: &Path, rel: &Path, context: &str) -> Result<(), Error> {
    let mut cur = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                cur.push("..");
            }
            Component::Normal(seg) => {
                cur.push(seg);
                match fs::symlink_metadata(&cur) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        return Err(scene_err(format!(
                            "{context}: path `{}` traverses symlink `{}` (symlinks are forbidden for scene files)",
                            rel.display(),
                            cur.display()
                        )));
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        // Missing target will be reported cleanly as `E-IO` when opened.
                        return Ok(());
                    }
                    Err(e) => {
                        return Err(Error::new(
                            "E-IO",
                            format!("{context}: failed to inspect `{}`: {e}", cur.display()),
                        ));
                    }
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(scene_err(format!(
                    "{context}: path `{}` must be a relative path",
                    rel.display()
                )));
            }
        }
    }
    Ok(())
}

/// Top-level declarative TOML scene document.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub doc: Option<String>,
    /// Optional single parent scene path (resolved relative to this file's directory).
    #[serde(default)]
    pub extends: Option<String>,
    /// Resource overrides keyed by canonical store name (e.g. `"time"`, `"physics::config"`).
    #[serde(default)]
    pub resources: BTreeMap<String, toml::Table>,
    /// Reusable entity templates keyed by unique prefab name.
    #[serde(default)]
    pub prefab: BTreeMap<String, PrefabSpec>,
    /// Top-level scene entities spawned in deterministic order.
    #[serde(default)]
    pub entity: Vec<EntitySpec>,
}

/// Reusable declarative prefab template (`[prefab.<name>]`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PrefabSpec {
    /// Optional parent prefab template key within the merged scene.
    #[serde(default)]
    pub extends: Option<String>,
    /// Component patches keyed by canonical store name.
    #[serde(default)]
    pub components: BTreeMap<String, toml::Table>,
    /// Nested child entities automatically attached under each prefab instance via `Parent`.
    #[serde(default)]
    pub children: Vec<EntitySpec>,
}

/// One entity entry (`[[entity]]` or `[[entity.children]]` / `[[prefab.*.children]]`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EntitySpec {
    /// Optional unique symbolic name within the merged scene (for `{ ref = "..." }` and `extends` patching).
    #[serde(default)]
    pub name: Option<String>,
    /// Optional prefab template key from `[prefab.*]`.
    #[serde(default)]
    pub prefab: Option<String>,
    /// Shorthand for `Parent { entity = { ref = "<parent>" } }` (top-level entities only).
    #[serde(default)]
    pub parent: Option<String>,
    /// Component patches keyed by canonical store name (deep-merged over prefab/base).
    #[serde(default)]
    pub components: BTreeMap<String, toml::Table>,
    /// Nested child entities (automatically attached under this entity via `Parent`).
    #[serde(default)]
    pub children: Vec<EntitySpec>,
}

/// Flattened, merged entity ready for schema validation and spawning.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedEntity {
    pub slot: usize,
    pub name: Option<String>,
    pub prefab: Option<String>,
    /// Structural parent slot (populated for nested `children` or resolved `parent = "..."` shorthand).
    pub parent_slot: Option<usize>,
    /// Canonical store name -> JSON object (symbolic links encoded as `{"ref": "<name>"}`).
    pub components: BTreeMap<String, Value>,
}

/// Fully merged and flattened declarative scene (independent of filesystem paths).
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedScene {
    pub name: String,
    pub doc: String,
    /// Logical source identifiers in `base -> leaf` inheritance order.
    pub sources: Vec<String>,
    /// File-merged `[prefab.*]` templates (combined across scene `extends` files, before prefab-level `extends` flattening).
    pub prefabs: BTreeMap<String, PrefabSpec>,
    /// Merged resource overrides (canonical store name -> JSON object).
    pub resources: BTreeMap<String, Value>,
    /// Flattened entities in deterministic pre-order (`slot = 0..entities.len()`).
    pub entities: Vec<ResolvedEntity>,
    /// Unique symbolic name -> entity slot index.
    pub by_name: BTreeMap<String, usize>,
    /// Canonical 64-bit FNV-1a digest over merged resources & flattened entities (path-independent).
    pub scene_hash: u64,
}

/// Outcome returned after atomically spawning a [`ResolvedScene`] into a [`World`].
#[derive(Clone, Debug, PartialEq)]
pub struct SceneReport {
    /// Spawned entities in deterministic slot order: `(slot, symbolic_name, Entity)`.
    pub entities: Vec<(usize, Option<String>, Entity)>,
    /// Symbolic name -> spawned [`Entity`] handle.
    pub by_name: BTreeMap<String, Entity>,
    /// Number of resource stores patched by `[resources.*]`.
    pub resources_applied: usize,
    /// Canonical [`ResolvedScene::scene_hash`].
    pub scene_hash: u64,
}

#[derive(Clone, Debug)]
struct ValidatedEntityPlan {
    slot: usize,
    name: Option<String>,
    /// `(store_idx, json_obj)` in deterministic `BTreeMap` store-name order.
    components: Vec<(usize, Value)>,
    /// Optional synthesized `Parent` store index + target slot (from nested `children` or `parent = "..."`).
    auto_parent: Option<(usize, usize)>,
    /// Optional synthesized `Name` store index + entity symbolic name.
    auto_name: Option<(usize, String)>,
}

/// Pre-validated, zero-mutation spawn plan produced by [`validate_scene`].
#[derive(Clone, Debug)]
pub struct ValidatedScene {
    resources: Vec<(String, Value)>,
    entities: Vec<ValidatedEntityPlan>,
    by_name: BTreeMap<String, usize>,
    scene_hash: u64,
}

impl ValidatedScene {
    /// Canonical [`ResolvedScene::scene_hash`] of this validated plan.
    #[inline]
    pub fn scene_hash(&self) -> u64 {
        self.scene_hash
    }

    /// Number of entities that will be spawned when committed.
    #[inline]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Number of resource stores that will be patched when committed.
    #[inline]
    pub fn resource_count(&self) -> usize {
        self.resources.len()
    }
}

/// Pure single-file in-memory parser (rejects `extends`; `wasm32-unknown-unknown` safe).
pub fn parse_scene_str(name: &str, toml_text: &str) -> Result<ResolvedScene, Error> {
    if name.trim().is_empty() {
        return Err(scene_err("scene name/id must not be empty"));
    }
    load_scene_with(
        name,
        |parent, rel| {
            Err(scene_err(format!(
                "{parent}: `extends = \"{rel}\"` is not supported by `parse_scene_str` (use `load_scene` or `load_scene_with`)"
            )))
        },
        |id| {
            if id == name {
                Ok(toml_text.to_owned())
            } else {
                Err(scene_err(format!("unexpected scene source `{id}`")))
            }
        },
    )
}

/// Pure, clockless, Wasm-safe loader using caller-supplied path resolver and reader callbacks.
pub fn load_scene_with(
    root_id: &str,
    mut resolve_child: impl FnMut(&str, &str) -> Result<String, Error>,
    mut read: impl FnMut(&str) -> Result<String, Error>,
) -> Result<ResolvedScene, Error> {
    if root_id.trim().is_empty() {
        return Err(scene_err("root scene identifier must not be empty"));
    }
    let mut chain: Vec<(String, SceneSpec)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut cur_id = root_id.to_owned();

    loop {
        if !seen.insert(cur_id.clone()) {
            return Err(scene_err(format!(
                "scene `extends` cycle detected at `{cur_id}`"
            )));
        }
        if chain.len() > MAX_SCENE_DEPTH {
            return Err(scene_err(format!(
                "`{cur_id}`: scene `extends` chain exceeds MAX_SCENE_DEPTH ({MAX_SCENE_DEPTH})"
            )));
        }
        let raw = read(&cur_id)?;
        if raw.len() as u64 > MAX_SCENE_FILE_BYTES {
            return Err(scene_err(format!(
                "`{cur_id}`: scene length {} B exceeds MAX_SCENE_FILE_BYTES ({MAX_SCENE_FILE_BYTES})",
                raw.len()
            )));
        }
        let spec: SceneSpec = toml::from_str(&raw)
            .map_err(|e| scene_err(format!("`{cur_id}`: invalid scene TOML: {e}")))?;
        validate_spec_syntax(&cur_id, &spec)?;
        let next_rel = spec.extends.clone();
        chain.push((cur_id.clone(), spec));

        match next_rel {
            None => break,
            Some(rel) => {
                cur_id = resolve_child(&cur_id, &rel)?;
            }
        }
    }

    // Reverse to `base -> ... -> leaf` inheritance order.
    chain.reverse();
    resolve_scene_chain(chain)
}

/// Opens `cur_path` with symlink/non-regular rejection, Unix `(dev, ino)` race verification,
/// and a bounded `Read::take(MAX_SCENE_FILE_BYTES + 1)` read so pseudo-files or concurrently
/// growing files cannot exhaust memory.
fn read_scene_file_bounded(cur_path: &Path) -> Result<(PathBuf, String), Error> {
    let pre_meta = fs::symlink_metadata(cur_path).map_err(|e| {
        Error::new(
            "E-IO",
            format!("failed to read scene `{}`: {e}", cur_path.display()),
        )
    })?;
    if pre_meta.file_type().is_symlink() {
        return Err(scene_err(format!(
            "scene `{}` is a symlink (symlinks are forbidden for scene files)",
            cur_path.display()
        )));
    }
    if !pre_meta.is_file() {
        return Err(scene_err(format!(
            "scene `{}` is not a regular file",
            cur_path.display()
        )));
    }
    if pre_meta.len() > MAX_SCENE_FILE_BYTES {
        return Err(scene_err(format!(
            "scene `{}` ({} B) exceeds MAX_SCENE_FILE_BYTES ({MAX_SCENE_FILE_BYTES})",
            cur_path.display(),
            pre_meta.len()
        )));
    }
    let canon = fs::canonicalize(cur_path).map_err(|e| {
        Error::new(
            "E-IO",
            format!("failed to canonicalize scene `{}`: {e}", cur_path.display()),
        )
    })?;
    let file = fs::File::open(cur_path).map_err(|e| {
        Error::new(
            "E-IO",
            format!("failed to open scene `{}`: {e}", cur_path.display()),
        )
    })?;
    let open_meta = file.metadata().map_err(|e| {
        Error::new(
            "E-IO",
            format!("failed to stat open scene `{}`: {e}", cur_path.display()),
        )
    })?;
    if !open_meta.file_type().is_file() {
        return Err(scene_err(format!(
            "scene `{}` is not a regular file",
            cur_path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != pre_meta.dev() || open_meta.ino() != pre_meta.ino() {
            return Err(scene_err(format!(
                "scene `{}` changed concurrently while opening (possible symlink swap)",
                cur_path.display()
            )));
        }
    }
    if open_meta.len() > MAX_SCENE_FILE_BYTES {
        return Err(scene_err(format!(
            "scene `{}` ({} B) exceeds MAX_SCENE_FILE_BYTES ({MAX_SCENE_FILE_BYTES})",
            cur_path.display(),
            open_meta.len()
        )));
    }
    let mut bytes: Vec<u8> = Vec::new();
    file.take(MAX_SCENE_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| {
            Error::new(
                "E-IO",
                format!("failed to read scene `{}`: {e}", cur_path.display()),
            )
        })?;
    if bytes.len() as u64 > MAX_SCENE_FILE_BYTES {
        return Err(scene_err(format!(
            "scene `{}` exceeds MAX_SCENE_FILE_BYTES ({MAX_SCENE_FILE_BYTES})",
            cur_path.display()
        )));
    }
    let raw = String::from_utf8(bytes).map_err(|e| {
        Error::new(
            "E-IO",
            format!("scene `{}` is not valid UTF-8: {e}", cur_path.display()),
        )
    })?;
    Ok((canon, raw))
}

/// Native filesystem scene loader rejecting symlinks (including intermediate symlink
/// directories on relative paths) and non-regular files on every file in the `extends`
/// chain, enforcing [`MAX_SCENE_FILE_BYTES`], canonical cycle detection, and
/// [`MAX_SCENE_DEPTH`].
pub fn load_scene(path: &Path) -> Result<ResolvedScene, Error> {
    if !path.is_absolute()
        && !path
            .components()
            .any(|c| matches!(c, Component::RootDir | Component::Prefix(_)))
    {
        check_no_symlink_components(Path::new("."), path, "scene")?;
    }

    let mut chain: Vec<(String, SceneSpec)> = Vec::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut cur_path = path.to_path_buf();

    loop {
        let (canon, raw) = read_scene_file_bounded(&cur_path)?;
        if !seen_canon.insert(canon) {
            return Err(scene_err(format!(
                "scene `extends` cycle detected at `{}`",
                cur_path.display()
            )));
        }
        if chain.len() > MAX_SCENE_DEPTH {
            return Err(scene_err(format!(
                "{}: scene `extends` chain exceeds MAX_SCENE_DEPTH ({MAX_SCENE_DEPTH})",
                cur_path.display()
            )));
        }
        let label = cur_path.display().to_string();
        let spec: SceneSpec = toml::from_str(&raw)
            .map_err(|e| scene_err(format!("`{label}`: invalid scene TOML: {e}")))?;
        validate_spec_syntax(&label, &spec)?;
        let next_rel = spec.extends.clone();
        chain.push((label.clone(), spec));

        match next_rel {
            None => break,
            Some(rel) => {
                validate_relative_scene_path(&rel, &format!("`{label}`: `extends`"))?;
                let rel_path = Path::new(&rel);
                let base_dir = cur_path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                check_no_symlink_components(base_dir, rel_path, &format!("`{label}`: `extends`"))?;
                cur_path = base_dir.join(rel_path);
            }
        }
    }

    chain.reverse();
    resolve_scene_chain(chain)
}

fn validate_symbolic_ident(src: &str, kind: &str, val: &str) -> Result<(), Error> {
    if val.trim().is_empty() {
        return Err(scene_err(format!("`{src}`: {kind} must not be empty")));
    }
    if val != val.trim() {
        return Err(scene_err(format!(
            "`{src}`: {kind} `{val}` must not have leading or trailing whitespace"
        )));
    }
    if val.contains('/') {
        return Err(scene_err(format!(
            "`{src}`: {kind} `{val}` must not contain `/` (reserved for `<instance>/<child>` prefab child paths)"
        )));
    }
    Ok(())
}

fn validate_spec_syntax(src: &str, spec: &SceneSpec) -> Result<(), Error> {
    if let Some(name) = &spec.name
        && name.trim().is_empty()
    {
        return Err(scene_err(format!(
            "`{src}`: scene `name` must not be empty"
        )));
    }
    if let Some(ext) = &spec.extends
        && ext.trim().is_empty()
    {
        return Err(scene_err(format!(
            "`{src}`: scene `extends` must not be empty"
        )));
    }
    for key in spec.resources.keys() {
        if key.trim().is_empty() {
            return Err(scene_err(format!(
                "`{src}`: [resources] store key must not be empty"
            )));
        }
    }
    for (pname, pspec) in &spec.prefab {
        validate_symbolic_ident(src, "[prefab] name", pname)?;
        if let Some(ext) = &pspec.extends {
            validate_symbolic_ident(src, &format!("[prefab.{pname}] `extends`"), ext)?;
        }
        for cname in pspec.components.keys() {
            if cname.trim().is_empty() {
                return Err(scene_err(format!(
                    "`{src}`: [prefab.{pname}.components] store key must not be empty"
                )));
            }
        }
        let mut child_names: BTreeSet<String> = BTreeSet::new();
        for child in &pspec.children {
            validate_entity_syntax(src, child, true, 1, &mut child_names)?;
        }
    }
    let mut top_names: BTreeSet<String> = BTreeSet::new();
    for ent in &spec.entity {
        validate_entity_syntax(src, ent, false, 0, &mut top_names)?;
    }
    Ok(())
}

fn validate_entity_syntax(
    src: &str,
    ent: &EntitySpec,
    is_nested_child: bool,
    depth: usize,
    sibling_names: &mut BTreeSet<String>,
) -> Result<(), Error> {
    if depth > MAX_CHILD_DEPTH {
        return Err(scene_err(format!(
            "`{src}`: nested `children` depth exceeds MAX_CHILD_DEPTH ({MAX_CHILD_DEPTH})"
        )));
    }
    if let Some(name) = &ent.name {
        validate_symbolic_ident(src, "entity `name`", name)?;
        if !sibling_names.insert(name.clone()) {
            return Err(scene_err(format!(
                "`{src}`: duplicate entity name `{name}` within the same scene scope"
            )));
        }
    }
    if let Some(pf) = &ent.prefab {
        validate_symbolic_ident(src, "entity `prefab`", pf)?;
    }
    if let Some(par) = &ent.parent {
        if par.trim().is_empty() || par != par.trim() {
            return Err(scene_err(format!(
                "`{src}`: entity `parent` `{par}` must be non-empty without leading or trailing whitespace"
            )));
        }
        if is_nested_child {
            return Err(scene_err(format!(
                "`{src}`: nested child entity cannot specify `parent = \"{par}\"` (its parent is already its enclosing entity)"
            )));
        }
        if ent.components.contains_key("parent") {
            return Err(scene_err(format!(
                "`{src}`: entity specifies both `parent = \"{par}\"` and explicit `[components.parent]`"
            )));
        }
    }
    if is_nested_child && ent.components.contains_key("parent") {
        return Err(scene_err(format!(
            "`{src}`: nested child entity cannot specify explicit `[components.parent]`"
        )));
    }
    for cname in ent.components.keys() {
        if cname.trim().is_empty() {
            return Err(scene_err(format!(
                "`{src}`: entity component store key must not be empty"
            )));
        }
    }
    let mut nested_names: BTreeSet<String> = BTreeSet::new();
    for ch in &ent.children {
        validate_entity_syntax(src, ch, true, depth + 1, &mut nested_names)?;
    }
    Ok(())
}

fn toml_table_to_json(
    tbl: &toml::Table,
    path: &str,
    expanded_bytes: &mut usize,
) -> Result<Value, Error> {
    toml_map_to_json(tbl, path, MAX_JSON_DEPTH, expanded_bytes)
}

fn charge_expanded_bytes(expanded_bytes: &mut usize, delta: usize, ctx: &str) -> Result<(), Error> {
    *expanded_bytes = expanded_bytes.saturating_add(delta);
    if *expanded_bytes > MAX_SCENE_EXPANDED_BYTES {
        return Err(scene_err(format!(
            "{ctx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
        )));
    }
    Ok(())
}

fn toml_map_to_json(
    tbl: &toml::Table,
    path: &str,
    depth: usize,
    expanded_bytes: &mut usize,
) -> Result<Value, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{path}: TOML value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    charge_expanded_bytes(expanded_bytes, 48, path)?;
    let mut map = Map::with_capacity(tbl.len());
    for (k, val) in tbl {
        charge_expanded_bytes(expanded_bytes, 24usize.saturating_add(k.len()), path)?;
        map.insert(
            k.clone(),
            toml_to_json_inner(val, &format!("{path}.{k}"), depth - 1, expanded_bytes)?,
        );
    }
    Ok(Value::Object(map))
}

fn toml_to_json_inner(
    v: &toml::Value,
    path: &str,
    depth: usize,
    expanded_bytes: &mut usize,
) -> Result<Value, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{path}: TOML value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    match v {
        toml::Value::String(s) => {
            charge_expanded_bytes(expanded_bytes, 24usize.saturating_add(s.len()), path)?;
            Ok(Value::String(s.clone()))
        }
        toml::Value::Integer(i) => {
            charge_expanded_bytes(expanded_bytes, 16, path)?;
            Ok(json!(*i))
        }
        toml::Value::Float(f) => {
            if !f.is_finite() {
                return Err(scene_err(format!(
                    "{path}: non-finite float `{f}` is not allowed in scenes"
                )));
            }
            charge_expanded_bytes(expanded_bytes, 16, path)?;
            let clean = if *f == 0.0 { 0.0 } else { *f };
            serde_json::Number::from_f64(clean)
                .map(Value::Number)
                .ok_or_else(|| scene_err(format!("{path}: float `{f}` cannot encode to JSON")))
        }
        toml::Value::Boolean(b) => {
            charge_expanded_bytes(expanded_bytes, 16, path)?;
            Ok(Value::Bool(*b))
        }
        toml::Value::Datetime(dt) => Err(scene_err(format!(
            "{path}: TOML datetime `{dt}` is not a supported simulation value (use seconds or string)"
        ))),
        toml::Value::Array(arr) => {
            charge_expanded_bytes(expanded_bytes, 24, path)?;
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                out.push(toml_to_json_inner(
                    item,
                    &format!("{path}[{idx}]"),
                    depth - 1,
                    expanded_bytes,
                )?);
            }
            Ok(Value::Array(out))
        }
        toml::Value::Table(tbl) => toml_map_to_json(tbl, path, depth, expanded_bytes),
    }
}

fn estimate_toml_table_bytes(tbl: &toml::Table, depth: usize, ctx: &str) -> Result<usize, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{ctx}: TOML table exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    let mut total: usize = 48;
    for (k, v) in tbl {
        total = total
            .saturating_add(24)
            .saturating_add(k.len())
            .saturating_add(estimate_toml_value_bytes(v, depth - 1, ctx)?);
        if total > MAX_SCENE_EXPANDED_BYTES {
            return Err(scene_err(format!(
                "{ctx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
            )));
        }
    }
    Ok(total)
}

fn estimate_toml_value_bytes(v: &toml::Value, depth: usize, ctx: &str) -> Result<usize, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{ctx}: TOML value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    match v {
        toml::Value::String(s) => Ok(24usize.saturating_add(s.len())),
        toml::Value::Integer(_)
        | toml::Value::Float(_)
        | toml::Value::Boolean(_)
        | toml::Value::Datetime(_) => Ok(16),
        toml::Value::Array(arr) => {
            let mut total: usize = 24;
            for item in arr {
                total = total.saturating_add(estimate_toml_value_bytes(item, depth - 1, ctx)?);
                if total > MAX_SCENE_EXPANDED_BYTES {
                    return Err(scene_err(format!(
                        "{ctx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
                    )));
                }
            }
            Ok(total)
        }
        toml::Value::Table(tbl) => estimate_toml_table_bytes(tbl, depth, ctx),
    }
}

fn estimate_json_bytes(v: &Value, depth: usize, ctx: &str) -> Result<usize, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{ctx}: JSON value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(16),
        Value::String(s) => Ok(24usize.saturating_add(s.len())),
        Value::Array(arr) => {
            let mut total: usize = 24;
            for item in arr {
                total = total.saturating_add(estimate_json_bytes(item, depth - 1, ctx)?);
                if total > MAX_SCENE_EXPANDED_BYTES {
                    return Err(scene_err(format!(
                        "{ctx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
                    )));
                }
            }
            Ok(total)
        }
        Value::Object(map) => {
            let mut total: usize = 48;
            for (k, val) in map {
                total = total
                    .saturating_add(24)
                    .saturating_add(k.len())
                    .saturating_add(estimate_json_bytes(val, depth - 1, ctx)?);
                if total > MAX_SCENE_EXPANDED_BYTES {
                    return Err(scene_err(format!(
                        "{ctx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
                    )));
                }
            }
            Ok(total)
        }
    }
}

/// Deep-merges two TOML tables (`overlay` wins; nested tables merge recursively;
/// scalars, arrays, and `{ ref = ... }` tables replace wholesale) with a recursion depth cap.
fn merge_toml_table(
    base: &toml::Table,
    overlay: &toml::Table,
    depth: usize,
) -> Result<toml::Table, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "scene TOML table merge exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    let mut out = base.clone();
    for (k, v) in overlay {
        match (out.get(k), v) {
            (Some(toml::Value::Table(bt)), toml::Value::Table(ot))
                if !is_toml_ref_table(bt) && !is_toml_ref_table(ot) =>
            {
                let merged = merge_toml_table(bt, ot, depth - 1)?;
                out.insert(k.clone(), toml::Value::Table(merged));
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(out)
}

#[inline]
fn is_toml_ref_table(tbl: &toml::Table) -> bool {
    tbl.len() == 1 && tbl.contains_key("ref")
}

fn merge_component_tables(
    base: &BTreeMap<String, toml::Table>,
    overlay: &BTreeMap<String, toml::Table>,
) -> Result<BTreeMap<String, toml::Table>, Error> {
    let mut out = base.clone();
    for (store, tbl) in overlay {
        match out.get(store) {
            Some(existing) => {
                let merged = merge_toml_table(existing, tbl, MAX_JSON_DEPTH)?;
                out.insert(store.clone(), merged);
            }
            None => {
                out.insert(store.clone(), tbl.clone());
            }
        }
    }
    Ok(out)
}

fn merge_entity_spec(
    base: &EntitySpec,
    overlay: &EntitySpec,
    depth: usize,
) -> Result<EntitySpec, Error> {
    if depth > MAX_CHILD_DEPTH {
        return Err(scene_err(format!(
            "merged entity `children` depth exceeds MAX_CHILD_DEPTH ({MAX_CHILD_DEPTH})"
        )));
    }
    let mut merged = base.clone();
    if overlay.prefab.is_some() {
        merged.prefab = overlay.prefab.clone();
    }
    if overlay.parent.is_some() {
        merged.parent = overlay.parent.clone();
    }
    merged.components = merge_component_tables(&merged.components, &overlay.components)?;
    merged.children = merge_entity_list(&merged.children, &overlay.children, depth + 1)?;
    Ok(merged)
}

/// Merges `overlay` entities onto `base` in `O((N + M) log N)` time: named entities
/// patch matching names in-place; new named and unnamed entities append in order.
fn merge_entity_list(
    base: &[EntitySpec],
    overlay: &[EntitySpec],
    depth: usize,
) -> Result<Vec<EntitySpec>, Error> {
    let mut out = base.to_vec();
    let mut idx_by_name: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, ent) in out.iter().enumerate() {
        if let Some(name) = &ent.name {
            idx_by_name.insert(name.clone(), idx);
        }
    }
    for ent in overlay {
        if let Some(name) = &ent.name
            && let Some(&existing_idx) = idx_by_name.get(name)
        {
            out[existing_idx] = merge_entity_spec(&out[existing_idx], ent, depth)?;
            continue;
        }
        if out.len() >= MAX_SCENE_ENTITIES {
            return Err(scene_err(format!(
                "merged scene entity count exceeds MAX_SCENE_ENTITIES ({MAX_SCENE_ENTITIES})"
            )));
        }
        let new_idx = out.len();
        if let Some(name) = &ent.name {
            idx_by_name.insert(name.clone(), new_idx);
        }
        out.push(ent.clone());
    }
    Ok(out)
}

/// Merges two definitions of the same `[prefab.<name>]` across scene `extends` files.
///
/// Note: if the child scene overrides `extends`, base's local `components` and `children`
/// defined directly on `<name>` are still deep-merged beneath the overlay's patches before
/// prefab-level `extends` flattening runs.
fn merge_prefab_spec(base: &PrefabSpec, overlay: &PrefabSpec) -> Result<PrefabSpec, Error> {
    Ok(PrefabSpec {
        extends: overlay.extends.clone().or_else(|| base.extends.clone()),
        components: merge_component_tables(&base.components, &overlay.components)?,
        children: merge_entity_list(&base.children, &overlay.children, 1)?,
    })
}

#[derive(Clone, Debug)]
struct ResolvedPrefab {
    components: BTreeMap<String, toml::Table>,
    children: Vec<EntitySpec>,
    approx_bytes: usize,
    chain_depth: usize,
}

fn estimate_components_toml_bytes(
    components: &BTreeMap<String, toml::Table>,
    ctx: &str,
) -> Result<usize, Error> {
    let mut total: usize = 64;
    for (cname, ctbl) in components {
        total = total
            .saturating_add(24)
            .saturating_add(cname.len())
            .saturating_add(estimate_toml_table_bytes(
                ctbl,
                MAX_JSON_DEPTH,
                &format!("{ctx}.components.{cname}"),
            )?);
        if total > MAX_SCENE_EXPANDED_BYTES {
            return Err(scene_err(format!(
                "{ctx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
            )));
        }
    }
    Ok(total)
}

fn estimate_entity_list_toml_bytes(
    entities: &[EntitySpec],
    depth: usize,
    ctx: &str,
) -> Result<usize, Error> {
    if depth > MAX_CHILD_DEPTH + 1 {
        return Err(scene_err(format!(
            "{ctx}: nested `children` depth exceeds MAX_CHILD_DEPTH ({MAX_CHILD_DEPTH})"
        )));
    }
    let mut total: usize = 0;
    for (idx, ent) in entities.iter().enumerate() {
        let ectx = format!("{ctx}[{idx}]");
        let name_len = ent.name.as_ref().map_or(0, String::len);
        let pf_len = ent.prefab.as_ref().map_or(0, String::len);
        let par_len = ent.parent.as_ref().map_or(0, String::len);
        let comp_bytes = estimate_components_toml_bytes(&ent.components, &ectx)?;
        let child_bytes = estimate_entity_list_toml_bytes(&ent.children, depth + 1, &ectx)?;
        total = total
            .saturating_add(name_len)
            .saturating_add(pf_len)
            .saturating_add(par_len)
            .saturating_add(comp_bytes)
            .saturating_add(child_bytes);
        if total > MAX_SCENE_EXPANDED_BYTES {
            return Err(scene_err(format!(
                "{ectx}: expanded scene payload exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
            )));
        }
    }
    Ok(total)
}

fn resolve_prefab(
    name: &str,
    raw_prefabs: &BTreeMap<String, PrefabSpec>,
    cache: &mut BTreeMap<String, ResolvedPrefab>,
    prefab_cache_bytes: &mut usize,
    visiting: &mut BTreeSet<String>,
    depth: usize,
) -> Result<ResolvedPrefab, Error> {
    if let Some(done) = cache.get(name) {
        return Ok(done.clone());
    }
    if !visiting.insert(name.to_owned()) {
        return Err(scene_err(format!(
            "prefab `extends` cycle detected involving `{name}`"
        )));
    }
    if depth > MAX_PREFAB_DEPTH {
        visiting.remove(name);
        return Err(scene_err(format!(
            "prefab `{name}` `extends` chain exceeds MAX_PREFAB_DEPTH ({MAX_PREFAB_DEPTH})"
        )));
    }
    let Some(spec) = raw_prefabs.get(name) else {
        visiting.remove(name);
        let valid: Vec<&str> = raw_prefabs.keys().map(String::as_str).collect();
        return Err(scene_err(format!(
            "unknown prefab `{name}` (defined prefabs: {valid:?})"
        )));
    };
    let (components, children, chain_depth) = if let Some(parent_name) = &spec.extends {
        let parent = match resolve_prefab(
            parent_name,
            raw_prefabs,
            cache,
            prefab_cache_bytes,
            visiting,
            depth + 1,
        ) {
            Ok(p) => p,
            Err(e) => {
                visiting.remove(name);
                return Err(e);
            }
        };
        let chain_depth = parent.chain_depth.saturating_add(1);
        if chain_depth > MAX_PREFAB_DEPTH {
            visiting.remove(name);
            return Err(scene_err(format!(
                "prefab `{name}` `extends` chain depth {chain_depth} exceeds MAX_PREFAB_DEPTH ({MAX_PREFAB_DEPTH})"
            )));
        }
        // Pre-check cumulative prefab cache budget before cloning/merging parent's payload.
        if prefab_cache_bytes.saturating_add(parent.approx_bytes) > MAX_SCENE_EXPANDED_BYTES {
            visiting.remove(name);
            return Err(scene_err(format!(
                "prefab `{name}` extending `{parent_name}` exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
            )));
        }
        let components = match merge_component_tables(&parent.components, &spec.components) {
            Ok(c) => c,
            Err(e) => {
                visiting.remove(name);
                return Err(e);
            }
        };
        let children = match merge_entity_list(&parent.children, &spec.children, 1) {
            Ok(c) => c,
            Err(e) => {
                visiting.remove(name);
                return Err(e);
            }
        };
        (components, children, chain_depth)
    } else {
        (spec.components.clone(), spec.children.clone(), 0)
    };
    let comp_bytes = match estimate_components_toml_bytes(&components, &format!("prefab.{name}")) {
        Ok(b) => b,
        Err(e) => {
            visiting.remove(name);
            return Err(e);
        }
    };
    let child_bytes =
        match estimate_entity_list_toml_bytes(&children, 1, &format!("prefab.{name}.children")) {
            Ok(b) => b,
            Err(e) => {
                visiting.remove(name);
                return Err(e);
            }
        };
    let approx_bytes = comp_bytes.saturating_add(child_bytes);
    if let Err(e) =
        charge_expanded_bytes(prefab_cache_bytes, approx_bytes, &format!("prefab.{name}"))
    {
        visiting.remove(name);
        return Err(e);
    }
    let resolved = ResolvedPrefab {
        components,
        children,
        approx_bytes,
        chain_depth,
    };
    visiting.remove(name);
    cache.insert(name.to_owned(), resolved.clone());
    Ok(resolved)
}

#[derive(Clone, Debug)]
struct FlatEntityDraft {
    slot: usize,
    name: Option<String>,
    prefab: Option<String>,
    structural_parent: Option<usize>,
    named_parent: Option<String>,
    components: BTreeMap<String, Value>,
}

fn resolve_scene_chain(chain: Vec<(String, SceneSpec)>) -> Result<ResolvedScene, Error> {
    let mut sources: Vec<String> = Vec::with_capacity(chain.len());
    let mut name: Option<String> = None;
    let mut doc: Option<String> = None;
    let mut merged_resources: BTreeMap<String, toml::Table> = BTreeMap::new();
    let mut merged_prefabs: BTreeMap<String, PrefabSpec> = BTreeMap::new();
    let mut merged_entities: Vec<EntitySpec> = Vec::new();

    for (src, spec) in chain {
        sources.push(src);
        if spec.name.is_some() {
            name = spec.name;
        }
        if spec.doc.is_some() {
            doc = spec.doc;
        }
        for (rstore, rtbl) in &spec.resources {
            match merged_resources.get(rstore) {
                Some(existing) => {
                    let merged = merge_toml_table(existing, rtbl, MAX_JSON_DEPTH)?;
                    merged_resources.insert(rstore.clone(), merged);
                }
                None => {
                    merged_resources.insert(rstore.clone(), rtbl.clone());
                }
            }
        }
        for (pname, pspec) in &spec.prefab {
            match merged_prefabs.get(pname) {
                Some(existing) => {
                    let merged = merge_prefab_spec(existing, pspec)?;
                    merged_prefabs.insert(pname.clone(), merged);
                }
                None => {
                    merged_prefabs.insert(pname.clone(), pspec.clone());
                }
            }
        }
        merged_entities = merge_entity_list(&merged_entities, &spec.entity, 0)?;
    }

    // Re-check top-level merged conflicts (e.g. base had explicit `[components.parent]` and overlay set `parent = "..."`).
    for ent in &merged_entities {
        if let Some(par) = &ent.parent
            && ent.components.contains_key("parent")
        {
            return Err(scene_err(format!(
                "merged entity {:?} specifies both `parent = \"{par}\"` and explicit `[components.parent]`",
                ent.name
            )));
        }
    }

    // Resolve all prefab inheritance chains in deterministic BTreeMap order under cumulative budget.
    let mut prefab_cache: BTreeMap<String, ResolvedPrefab> = BTreeMap::new();
    let mut prefab_cache_bytes: usize = 0;
    for pname in merged_prefabs.keys() {
        let mut visiting = BTreeSet::new();
        resolve_prefab(
            pname,
            &merged_prefabs,
            &mut prefab_cache,
            &mut prefab_cache_bytes,
            &mut visiting,
            0,
        )?;
    }

    // Convert merged resources to canonical JSON objects under the expanded-payload budget.
    let mut expanded_bytes: usize = 0;
    let mut resources: BTreeMap<String, Value> = BTreeMap::new();
    for (rstore, rtbl) in &merged_resources {
        charge_expanded_bytes(
            &mut expanded_bytes,
            24usize.saturating_add(rstore.len()),
            &format!("resources.{rstore}"),
        )?;
        resources.insert(
            rstore.clone(),
            toml_table_to_json(rtbl, &format!("resources.{rstore}"), &mut expanded_bytes)?,
        );
    }

    // Flatten all entities & nested prefab children in deterministic pre-order.
    let mut drafts: Vec<FlatEntityDraft> = Vec::new();
    let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
    let root_scope: Rc<PrefabScope<'_>> = Rc::new(PrefabScope::Empty);

    for ent in &merged_entities {
        flatten_entity(
            ScopedEntity::from_spec(ent, Rc::clone(&root_scope)),
            None,
            false,
            None,
            0,
            &prefab_cache,
            &mut drafts,
            &mut by_name,
            &mut expanded_bytes,
        )?;
    }

    // Resolve shorthand `parent = "<name>"` -> `parent_slot`.
    let mut entities: Vec<ResolvedEntity> = Vec::with_capacity(drafts.len());
    for d in drafts {
        let parent_slot = match (d.structural_parent, d.named_parent) {
            (Some(p), None) => Some(p),
            (None, Some(pname)) => {
                let Some(&pslot) = by_name.get(&pname) else {
                    let valid: Vec<&str> = by_name.keys().map(String::as_str).collect();
                    return Err(scene_err(format!(
                        "entity {}: `parent = \"{pname}\"` references unknown entity (named entities: {valid:?})",
                        entity_label(d.slot, d.name.as_deref())
                    )));
                };
                if pslot == d.slot {
                    return Err(scene_err(format!(
                        "entity {}: `parent = \"{pname}\"` cannot parent an entity to itself",
                        entity_label(d.slot, d.name.as_deref())
                    )));
                }
                Some(pslot)
            }
            (None, None) => None,
            (Some(_), Some(_)) => {
                return Err(scene_err(format!(
                    "entity {}: conflicting structural and named parent",
                    entity_label(d.slot, d.name.as_deref())
                )));
            }
        };
        entities.push(ResolvedEntity {
            slot: d.slot,
            name: d.name,
            prefab: d.prefab,
            parent_slot,
            components: d.components,
        });
    }

    let resolved_name = name.unwrap_or_else(|| {
        sources
            .last()
            .and_then(|s| Path::new(s).file_stem().and_then(|x| x.to_str()))
            .filter(|s| !s.is_empty())
            .unwrap_or("scene")
            .to_owned()
    });
    let resolved_doc = doc.unwrap_or_default();
    let scene_hash = compute_scene_hash(&resources, &entities)?;

    Ok(ResolvedScene {
        name: resolved_name,
        doc: resolved_doc,
        sources,
        prefabs: merged_prefabs,
        resources,
        entities,
        by_name,
        scene_hash,
    })
}

/// Persistent O(1)-push borrowed linked list of enclosing prefab names (depth bounded by
/// `MAX_CHILD_DEPTH = 32`, zero `String` or set cloning during prefab instantiation).
enum PrefabScope<'a> {
    Empty,
    Push {
        name: &'a str,
        parent: Rc<PrefabScope<'a>>,
    },
}

impl<'a> PrefabScope<'a> {
    #[inline]
    fn contains(&self, target: &str) -> bool {
        let mut cur = self;
        while let Self::Push { name, parent } = cur {
            if *name == target {
                return true;
            }
            cur = parent.as_ref();
        }
        false
    }
}

/// Child list carrying each child's lexical active-prefab scope so caller-supplied
/// named-child overrides retain the caller's scope (allowing finite self-nesting
/// overrides like `outer(box) -> slot(box)`) while prefab-body definitions retain
/// the enclosing prefab's scope (catching genuine prefab definition cycles immediately).
enum ScopedChildren<'a> {
    Raw(&'a [EntitySpec], Rc<PrefabScope<'a>>),
    Merged(Vec<ScopedEntity<'a>>),
}

impl<'a> ScopedChildren<'a> {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Raw(slice, _) => slice.is_empty(),
            Self::Merged(vec) => vec.is_empty(),
        }
    }

    fn into_vec(self) -> Vec<ScopedEntity<'a>> {
        match self {
            Self::Raw(slice, scope) => slice
                .iter()
                .map(|s| ScopedEntity::from_spec(s, Rc::clone(&scope)))
                .collect(),
            Self::Merged(vec) => vec,
        }
    }
}

struct ScopedEntity<'a> {
    name: Option<&'a str>,
    /// `(prefab_name, lexical_active_prefabs)` of the AST node that specified `prefab`.
    prefab: Option<(&'a str, Rc<PrefabScope<'a>>)>,
    parent: Option<&'a str>,
    components: std::borrow::Cow<'a, BTreeMap<String, toml::Table>>,
    children: ScopedChildren<'a>,
}

impl<'a> ScopedEntity<'a> {
    #[inline]
    fn from_spec(spec: &'a EntitySpec, scope: Rc<PrefabScope<'a>>) -> Self {
        let prefab = spec.prefab.as_deref().map(|p| (p, Rc::clone(&scope)));
        Self {
            name: spec.name.as_deref(),
            prefab,
            parent: spec.parent.as_deref(),
            components: std::borrow::Cow::Borrowed(&spec.components),
            children: ScopedChildren::Raw(spec.children.as_slice(), scope),
        }
    }
}

fn merge_scoped_entity<'a>(
    mut base: ScopedEntity<'a>,
    overlay: ScopedEntity<'a>,
    depth: usize,
) -> Result<ScopedEntity<'a>, Error> {
    if depth > MAX_CHILD_DEPTH {
        return Err(scene_err(format!(
            "merged entity `children` depth exceeds MAX_CHILD_DEPTH ({MAX_CHILD_DEPTH})"
        )));
    }
    if overlay.prefab.is_some() {
        base.prefab = overlay.prefab;
    }
    if overlay.parent.is_some() {
        base.parent = overlay.parent;
    }
    if !overlay.components.is_empty() {
        if base.components.is_empty() {
            base.components = overlay.components;
        } else {
            let merged =
                merge_component_tables(base.components.as_ref(), overlay.components.as_ref())?;
            base.components = std::borrow::Cow::Owned(merged);
        }
    }
    base.children = merge_scoped_children(base.children, overlay.children, depth + 1)?;
    Ok(base)
}

fn merge_scoped_children<'a>(
    base: ScopedChildren<'a>,
    overlay: ScopedChildren<'a>,
    depth: usize,
) -> Result<ScopedChildren<'a>, Error> {
    if overlay.is_empty() {
        return Ok(base);
    }
    if base.is_empty() {
        return Ok(overlay);
    }
    let mut out = base.into_vec();
    let mut idx_by_name: BTreeMap<&'a str, usize> = BTreeMap::new();
    for (idx, ent) in out.iter().enumerate() {
        if let Some(name) = ent.name {
            idx_by_name.insert(name, idx);
        }
    }
    for ent in overlay.into_vec() {
        if let Some(name) = ent.name
            && let Some(&existing_idx) = idx_by_name.get(name)
        {
            let prev = std::mem::replace(
                &mut out[existing_idx],
                ScopedEntity {
                    name: None,
                    prefab: None,
                    parent: None,
                    components: std::borrow::Cow::Owned(BTreeMap::new()),
                    children: ScopedChildren::Merged(Vec::new()),
                },
            );
            out[existing_idx] = merge_scoped_entity(prev, ent, depth)?;
            continue;
        }
        if out.len() >= MAX_SCENE_ENTITIES {
            return Err(scene_err(format!(
                "merged scene entity count exceeds MAX_SCENE_ENTITIES ({MAX_SCENE_ENTITIES})"
            )));
        }
        let new_idx = out.len();
        if let Some(name) = ent.name {
            idx_by_name.insert(name, new_idx);
        }
        out.push(ent);
    }
    Ok(ScopedChildren::Merged(out))
}

#[allow(clippy::too_many_arguments)]
fn flatten_entity<'a>(
    spec: ScopedEntity<'a>,
    structural_parent: Option<usize>,
    in_prefab: bool,
    prefab_name_prefix: Option<&str>,
    depth: usize,
    prefabs: &'a BTreeMap<String, ResolvedPrefab>,
    drafts: &mut Vec<FlatEntityDraft>,
    by_name: &mut BTreeMap<String, usize>,
    expanded_bytes: &mut usize,
) -> Result<(), Error> {
    if depth > MAX_CHILD_DEPTH {
        return Err(scene_err(format!(
            "scene entity nesting depth exceeds MAX_CHILD_DEPTH ({MAX_CHILD_DEPTH})"
        )));
    }
    if drafts.len() >= MAX_SCENE_ENTITIES {
        return Err(scene_err(format!(
            "scene entity count exceeds MAX_SCENE_ENTITIES ({MAX_SCENE_ENTITIES})"
        )));
    }

    // Compute symbolic name length and charge identifier bytes *before* allocating
    // `<prefix>/<child>` so oversized names cannot cause a transient uncharged allocation.
    let slot = drafts.len();
    let sym_len = if in_prefab {
        match (prefab_name_prefix, spec.name) {
            (Some(prefix), Some(child)) => {
                prefix.len().saturating_add(1).saturating_add(child.len())
            }
            _ => 0,
        }
    } else {
        spec.name.map_or(0, str::len)
    };
    let ident_bytes = sym_len
        .saturating_add(spec.prefab.as_ref().map_or(0, |(p, _)| p.len()))
        .saturating_add(spec.parent.map_or(0, str::len));
    charge_expanded_bytes(
        expanded_bytes,
        64usize.saturating_add(ident_bytes),
        &format!("entity #{slot}"),
    )?;

    // Compute symbolic name:
    // - Inside a prefab body (`in_prefab == true`), qualify with `<prefix>/<child>` when a
    //   named enclosing prefix exists, or drop to `None` recursively when unnamed so repeated
    //   unnamed (or unnamed-intermediate) prefab instances never collide.
    // - Outside a prefab body (`in_prefab == false`), keep explicit names bare.
    let symbolic_name: Option<String> = if in_prefab {
        match (prefab_name_prefix, spec.name) {
            (Some(prefix), Some(child)) => Some(format!("{prefix}/{child}")),
            _ => None,
        }
    } else {
        spec.name.map(str::to_owned)
    };

    let elabel = entity_label(slot, symbolic_name.as_deref());

    if let Some(ref sym) = symbolic_name
        && by_name.insert(sym.clone(), slot).is_some()
    {
        return Err(scene_err(format!(
            "duplicate symbolic entity name `{sym}` in resolved scene"
        )));
    }

    // Merge prefab components underneath entity's own component overrides without cloning `pf.children`.
    let (merged_components_toml, prefab_ref) = if let Some((pname, prefab_scope)) = spec.prefab {
        let Some(pf) = prefabs.get(pname) else {
            let valid: Vec<&str> = prefabs.keys().map(String::as_str).collect();
            return Err(scene_err(format!(
                "entity {elabel}: references unknown prefab `{pname}` (defined prefabs: {valid:?})"
            )));
        };
        if prefab_scope.contains(pname) {
            return Err(scene_err(format!(
                "recursive prefab instantiation cycle detected involving `{pname}`"
            )));
        }
        // Pre-check cumulative expanded budget before allocating a merged table clone.
        if expanded_bytes.saturating_add(pf.approx_bytes) > MAX_SCENE_EXPANDED_BYTES {
            return Err(scene_err(format!(
                "entity {elabel}: instantiating prefab `{pname}` exceeds MAX_SCENE_EXPANDED_BYTES ({MAX_SCENE_EXPANDED_BYTES})"
            )));
        }
        let body_scope = Rc::new(PrefabScope::Push {
            name: pname,
            parent: prefab_scope,
        });
        let merged = merge_component_tables(&pf.components, spec.components.as_ref())?;
        (
            std::borrow::Cow::Owned(merged),
            Some((pname, pf.children.as_slice(), body_scope)),
        )
    } else {
        (spec.components, None)
    };

    if structural_parent.is_some() && merged_components_toml.contains_key("parent") {
        return Err(scene_err(format!(
            "nested child entity {elabel} cannot specify `[components.parent]`"
        )));
    }
    if spec.parent.is_some() && merged_components_toml.contains_key("parent") {
        return Err(scene_err(format!(
            "entity {elabel} specifies both `parent` shorthand and `[components.parent]`"
        )));
    }

    let mut comp_json: BTreeMap<String, Value> = BTreeMap::new();
    for (cname, ctbl) in merged_components_toml.as_ref() {
        let path = format!("entity {elabel}.components.{cname}");
        charge_expanded_bytes(expanded_bytes, 24usize.saturating_add(cname.len()), &path)?;
        comp_json.insert(
            cname.clone(),
            toml_table_to_json(ctbl, &path, expanded_bytes)?,
        );
    }

    drafts.push(FlatEntityDraft {
        slot,
        name: symbolic_name.clone(),
        prefab: prefab_ref.as_ref().map(|(p, _, _)| (*p).to_owned()),
        structural_parent,
        named_parent: spec.parent.map(str::to_owned),
        components: comp_json,
    });

    let extra_child_prefix = if in_prefab {
        symbolic_name.as_deref()
    } else {
        None
    };

    // Expand prefab children first (merging matching-named overrides from `spec.children`),
    // then append any extra children declared directly on `spec`.
    if let Some((_pname, pf_children, body_scope)) = prefab_ref {
        let mut spec_children: Vec<Option<ScopedEntity<'a>>> =
            spec.children.into_vec().into_iter().map(Some).collect();
        let child_prefix = symbolic_name.as_deref();
        for pf_ch in pf_children {
            let pf_scoped = ScopedEntity::from_spec(pf_ch, Rc::clone(&body_scope));
            let effective = if let Some(ch_name) = pf_scoped.name
                && let Some(slot_opt) = spec_children
                    .iter_mut()
                    .find(|c| c.as_ref().and_then(|e| e.name) == Some(ch_name))
                && let Some(ov) = slot_opt.take()
            {
                merge_scoped_entity(pf_scoped, ov, depth + 1)?
            } else {
                pf_scoped
            };
            flatten_entity(
                effective,
                Some(slot),
                true,
                child_prefix,
                depth + 1,
                prefabs,
                drafts,
                by_name,
                expanded_bytes,
            )?;
        }

        for extra in spec_children.into_iter().flatten() {
            flatten_entity(
                extra,
                Some(slot),
                in_prefab,
                extra_child_prefix,
                depth + 1,
                prefabs,
                drafts,
                by_name,
                expanded_bytes,
            )?;
        }
    } else {
        match spec.children {
            ScopedChildren::Raw(slice, scope) => {
                for ch in slice {
                    flatten_entity(
                        ScopedEntity::from_spec(ch, Rc::clone(&scope)),
                        Some(slot),
                        in_prefab,
                        extra_child_prefix,
                        depth + 1,
                        prefabs,
                        drafts,
                        by_name,
                        expanded_bytes,
                    )?;
                }
            }
            ScopedChildren::Merged(children) => {
                for ch in children {
                    flatten_entity(
                        ch,
                        Some(slot),
                        in_prefab,
                        extra_child_prefix,
                        depth + 1,
                        prefabs,
                        drafts,
                        by_name,
                        expanded_bytes,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn entity_label(slot: usize, name: Option<&str>) -> String {
    match name {
        Some(n) => format!("`{n}` (slot {slot})"),
        None => format!("slot {slot}"),
    }
}

fn compute_scene_hash(
    resources: &BTreeMap<String, Value>,
    entities: &[ResolvedEntity],
) -> Result<u64, Error> {
    let mut h = Fnv1a64::new();
    h.write_str("scrim-scene-v1");
    h.write_u64(resources.len() as u64);
    for (k, v) in resources {
        h.write_str(k);
        hash_json(&mut h, v, MAX_JSON_DEPTH)?;
    }
    h.write_u64(entities.len() as u64);
    for e in entities {
        h.write_u64(e.slot as u64);
        match &e.name {
            Some(n) => {
                h.write_u8(1);
                h.write_str(n);
            }
            None => h.write_u8(0),
        }
        match e.parent_slot {
            Some(p) => {
                h.write_u8(1);
                h.write_u64(p as u64);
            }
            None => h.write_u8(0),
        }
        h.write_u64(e.components.len() as u64);
        for (ck, cv) in &e.components {
            h.write_str(ck);
            hash_json(&mut h, cv, MAX_JSON_DEPTH)?;
        }
    }
    Ok(h.finish())
}

fn hash_json(h: &mut Fnv1a64, v: &Value, depth: usize) -> Result<(), Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "scene JSON exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    match v {
        Value::Null => h.write_u8(0),
        Value::Bool(b) => {
            h.write_u8(1);
            h.write_u8(u8::from(*b));
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                h.write_u8(2);
                h.write_i64(i);
            } else if let Some(u) = n.as_u64() {
                h.write_u8(3);
                h.write_u64(u);
            } else if let Some(f) = n.as_f64() {
                h.write_u8(4);
                let clean = if f == 0.0 { 0.0 } else { f };
                h.write_u64(clean.to_bits());
            } else {
                h.write_u8(5);
                h.write_str(&n.to_string());
            }
        }
        Value::String(s) => {
            h.write_u8(6);
            h.write_str(s);
        }
        Value::Array(arr) => {
            h.write_u8(7);
            h.write_u64(arr.len() as u64);
            for item in arr {
                hash_json(h, item, depth - 1)?;
            }
        }
        Value::Object(map) => {
            h.write_u8(8);
            h.write_u64(map.len() as u64);
            let ordered: BTreeMap<&str, &Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            for (k, val) in ordered {
                h.write_str(k);
                hash_json(h, val, depth - 1)?;
            }
        }
    }
    Ok(())
}

/// Checks whether `v` is a symbolic `{ ref = "..." }` object.
fn extract_ref<'a>(v: &'a Value, ctx: &str) -> Result<Option<&'a str>, Error> {
    let Some(obj) = v.as_object() else {
        return Ok(None);
    };
    if obj.len() != 1 {
        return Ok(None);
    }
    let Some(val) = obj.get("ref") else {
        return Ok(None);
    };
    let Some(target) = val.as_str() else {
        return Err(scene_err(format!(
            "{ctx}: symbolic `ref` value must be a string, got {val}"
        )));
    };
    if target.trim().is_empty() || target != target.trim() {
        return Err(scene_err(format!(
            "{ctx}: symbolic `ref` target `{target}` must be non-empty without leading or trailing whitespace"
        )));
    }
    Ok(Some(target))
}

fn contains_any_ref(v: &Value, ctx: &str, depth: usize) -> Result<bool, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{ctx}: JSON value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    if extract_ref(v, ctx)?.is_some() {
        return Ok(true);
    }
    match v {
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                if contains_any_ref(item, &format!("{ctx}[{i}]"), depth - 1)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::Object(map) => {
            for (k, val) in map {
                if contains_any_ref(val, &format!("{ctx}.{k}"), depth - 1)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// Lazy, `FieldInfo`-backed view of a reflected field's type so symbolic `{ ref = "..." }`
/// objects are strictly restricted to `entity` (including inside `Option<entity>`,
/// `Vec<entity>`, `[entity; N]`, and arbitrarily deep or recursive `reflect!` structs)
/// and rejected on every non-entity type (scalars, vectors, matrices, quaternions,
/// `Xform`, enums, empty structs, and custom opaque `Field` types).
///
/// Unlike eagerly expanding `Field::schema()`, inspecting `FieldInfo::{ty, subfields}` on
/// demand avoids exponential blowup on diamond-DAG `reflect!` graphs, resolves `{ ref = "..." }`
/// inside self- and mutually-recursive `reflect!` types to any depth allowed by `MAX_JSON_DEPTH`,
/// and binds each field to its exact `&'static [FieldInfo]` slice with zero bare-name collisions.
#[derive(Clone, Debug)]
enum FieldSchema<'a> {
    Entity,
    Xform,
    Option(Box<FieldSchema<'a>>),
    Seq(Box<FieldSchema<'a>>),
    Struct(&'a [FieldInfo]),
    /// Known non-entity scalar, vector, matrix, quaternion, enum, empty struct, or custom opaque type.
    NonEntity(String),
}

fn parse_field_info(f: &FieldInfo) -> FieldSchema<'static> {
    let ty = (f.ty)();
    let subfields = (f.subfields)();
    let mut expected_h = Fnv1a64::new();
    parse_field_type(&ty, subfields, f.hash_schema, &mut expected_h, true)
}

fn parse_field_type(
    ty: &str,
    subfields: &'static [FieldInfo],
    hash_schema: crate::reflect::SchemaHashFn,
    expected_h: &mut Fnv1a64,
    hash_valid: bool,
) -> FieldSchema<'static> {
    let s = ty.trim();
    if let Some(inner) = strip_wrapped(s, "Option<", '<', '>') {
        expected_h.write_u8(6);
        return FieldSchema::Option(Box::new(parse_field_type(
            inner,
            subfields,
            hash_schema,
            expected_h,
            hash_valid,
        )));
    }
    if let Some(inner) = strip_wrapped(s, "Vec<", '<', '>') {
        expected_h.write_u8(5);
        return FieldSchema::Seq(Box::new(parse_field_type(
            inner,
            subfields,
            hash_schema,
            expected_h,
            hash_valid,
        )));
    }
    if let Some(inner) = strip_wrapped(s, "[", '[', ']')
        && let Some(semi) = find_top_level_char(inner, ';')
    {
        let next_valid = match inner[semi + 1..].trim().parse::<u64>() {
            Ok(len) => {
                expected_h.write_u8(4);
                expected_h.write_u64(len);
                hash_valid
            }
            Err(_) => false,
        };
        return FieldSchema::Seq(Box::new(parse_field_type(
            &inner[..semi],
            subfields,
            hash_schema,
            expected_h,
            next_valid,
        )));
    }
    if !subfields.is_empty() {
        return FieldSchema::Struct(subfields);
    }
    if hash_valid && matches!(s, "entity" | "Xform") {
        // Distinguish true built-in `Entity` / `Xform` (leaf tag `0` in `Field::hash_schema_with`)
        // from empty `reflect!` structs named `entity` / `Xform` (struct tag `1`) or enums (`3`).
        expected_h.write_u8(0);
        expected_h.write_str(s);
        let mut actual_h = Fnv1a64::new();
        let mut visited = BTreeMap::new();
        hash_schema(&mut actual_h, &mut visited);
        if actual_h.finish() == expected_h.finish() {
            return if s == "entity" {
                FieldSchema::Entity
            } else {
                FieldSchema::Xform
            };
        }
    }
    FieldSchema::NonEntity(s.to_owned())
}

fn strip_wrapped<'a>(s: &'a str, prefix: &str, open: char, close: char) -> Option<&'a str> {
    let inner = s.strip_prefix(prefix)?.strip_suffix(close)?;
    let mut depth = 0usize;
    for ch in inner.chars() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            if depth == 0 {
                return None;
            }
            depth -= 1;
        }
    }
    (depth == 0).then_some(inner)
}

fn find_top_level_char(s: &str, needle: char) -> Option<usize> {
    let mut depth = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '<' | '[' | '{' | '(' => depth += 1,
            '>' | ']' | '}' | ')' => depth = depth.saturating_sub(1),
            c if c == needle && depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

/// Validates all symbolic `{ ref = "..." }` nodes inside `v` against `by_name` and `schema`,
/// returning a probe JSON value with every valid `{ ref = "..." }` replaced by `[0, 0]`.
fn probe_and_validate_refs(
    v: &Value,
    schema: Option<&FieldSchema<'_>>,
    by_name: &BTreeMap<String, usize>,
    ctx: &str,
    depth: usize,
) -> Result<Value, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "{ctx}: JSON value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    // Unwrap arbitrarily nested Option<...<T>...> layers transparently for ref type checking.
    let mut eff_schema = schema;
    while let Some(FieldSchema::Option(inner)) = eff_schema {
        eff_schema = Some(inner.as_ref());
    }

    if let Some(target) = extract_ref(v, ctx)? {
        if !by_name.contains_key(target) {
            let valid: Vec<&str> = by_name.keys().map(String::as_str).collect();
            return Err(scene_err(format!(
                "{ctx}: symbolic `ref = \"{target}\"` references unknown entity (named entities: {valid:?})"
            )));
        }
        return match eff_schema {
            Some(FieldSchema::Entity) => Ok(json!([0u32, 0u32])),
            Some(FieldSchema::NonEntity(ty)) => Err(scene_err(format!(
                "{ctx}: symbolic `ref = \"{target}\"` can only target an `entity` field, got `{ty}`"
            ))),
            Some(FieldSchema::Seq(_)) => Err(scene_err(format!(
                "{ctx}: symbolic `ref = \"{target}\"` can only target an `entity` field, not an array/Vec"
            ))),
            Some(FieldSchema::Struct(_) | FieldSchema::Xform) => Err(scene_err(format!(
                "{ctx}: symbolic `ref = \"{target}\"` can only target an `entity` field, not a struct"
            ))),
            Some(FieldSchema::Option(_)) => Err(scene_err(format!(
                "{ctx}: symbolic `ref = \"{target}\"` could not resolve nested Option schema"
            ))),
            None => Err(scene_err(format!(
                "{ctx}: symbolic `ref = \"{target}\"` cannot target unknown or non-entity field"
            ))),
        };
    }

    match v {
        Value::Array(arr) => {
            let elem_schema = match eff_schema {
                Some(FieldSchema::Seq(inner)) => Some(inner.as_ref()),
                _ => None,
            };
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                out.push(probe_and_validate_refs(
                    item,
                    elem_schema,
                    by_name,
                    &format!("{ctx}[{i}]"),
                    depth - 1,
                )?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                let child_schema = match eff_schema {
                    Some(FieldSchema::Struct(fields)) => fields
                        .iter()
                        .find(|f| f.name == k.as_str())
                        .map(parse_field_info),
                    Some(FieldSchema::Xform) => match k.as_str() {
                        "basis" => Some(FieldSchema::NonEntity("Mat3".to_owned())),
                        "origin" => Some(FieldSchema::NonEntity("Vec3".to_owned())),
                        _ => None,
                    },
                    _ => None,
                };
                out.insert(
                    k.clone(),
                    probe_and_validate_refs(
                        val,
                        child_schema.as_ref(),
                        by_name,
                        &format!("{ctx}.{k}"),
                        depth - 1,
                    )?,
                );
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn rewrite_refs(
    v: &Value,
    by_name: &BTreeMap<String, usize>,
    spawned: &[Entity],
    depth: usize,
) -> Result<Value, Error> {
    if depth == 0 {
        return Err(scene_err(format!(
            "scene JSON exceeds maximum nesting depth ({MAX_JSON_DEPTH}) during ref rewrite"
        )));
    }
    if let Some(obj) = v.as_object()
        && obj.len() == 1
        && let Some(target) = obj.get("ref").and_then(Value::as_str)
        && let Some(&slot) = by_name.get(target)
    {
        let e = spawned[slot];
        return Ok(json!([e.index, e.generation]));
    }
    match v {
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for x in arr {
                out.push(rewrite_refs(x, by_name, spawned, depth - 1)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                out.insert(k.clone(), rewrite_refs(val, by_name, spawned, depth - 1)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn validate_parent_store_schema(world: &World, pidx: usize, ctx: &str) -> Result<(), Error> {
    let info = &world.info()[pidx];
    let has_entity_field = info
        .fields
        .iter()
        .any(|f| f.name == "entity" && matches!(parse_field_info(f), FieldSchema::Entity));
    if !has_entity_field {
        return Err(scene_err(format!(
            "{ctx}: registered `parent` component store does not expose field `entity: Entity`"
        )));
    }
    world
        .validate_component_json(pidx, &json!({ "entity": [0u32, 0u32] }))
        .map_err(|e| e.with_prefix(ctx.to_owned()))
}

/// Pass 0: validates every resource override, component store, field range, symbolic `{ ref = "..." }`,
/// and `Parent` / `Transform` hierarchy invariant against `world` with **zero mutations**.
pub fn validate_scene(scene: &ResolvedScene, world: &World) -> Result<ValidatedScene, Error> {
    if scene.entities.len() > MAX_SCENE_ENTITIES {
        return Err(scene_err(format!(
            "scene entity count {} exceeds MAX_SCENE_ENTITIES ({MAX_SCENE_ENTITIES})",
            scene.entities.len()
        )));
    }

    let valid_resources: Vec<&str> = world
        .info()
        .iter()
        .filter(|i| i.kind == Kind::Resource)
        .map(|i| i.name.as_str())
        .collect();
    let valid_components: Vec<&str> = world
        .info()
        .iter()
        .filter(|i| i.kind == Kind::Component)
        .map(|i| i.name.as_str())
        .collect();

    let mut total_expanded_bytes: usize = 0;

    // 1. Validate [resources.*]
    let mut validated_resources: Vec<(String, Value)> = Vec::with_capacity(scene.resources.len());
    for (rname, rval) in &scene.resources {
        let rctx = format!("resources.{rname}");
        let rbytes = estimate_json_bytes(rval, MAX_JSON_DEPTH, &rctx)?;
        charge_expanded_bytes(
            &mut total_expanded_bytes,
            24usize.saturating_add(rname.len()).saturating_add(rbytes),
            &rctx,
        )?;
        let Some(idx) = world.index_by_name(rname) else {
            return Err(scene_err(format!(
                "{rctx}: unknown resource store `{rname}` (registered resources: {valid_resources:?})"
            )));
        };
        if world.info()[idx].kind != Kind::Resource {
            return Err(scene_err(format!(
                "{rctx}: store `{rname}` is a {:?}, not a Resource",
                world.info()[idx].kind
            )));
        }
        if contains_any_ref(rval, &rctx, MAX_JSON_DEPTH)? {
            return Err(scene_err(format!(
                "{rctx}: symbolic `{{ ref = \"...\" }}` is not allowed in `[resources]`"
            )));
        }
        world
            .validate_resource_json(idx, rval)
            .map_err(|e| e.with_prefix(rctx))?;
        validated_resources.push((rname.clone(), rval.clone()));
    }

    // 2. Validate scene.by_name <-> scene.entities bidirectional consistency
    for (sym, &slot) in &scene.by_name {
        if slot >= scene.entities.len()
            || scene.entities[slot].name.as_deref() != Some(sym.as_str())
        {
            return Err(scene_err(format!(
                "scene `by_name` entry `{sym}` -> slot {slot} is inconsistent with `entities`"
            )));
        }
    }
    for (expected_slot, ent) in scene.entities.iter().enumerate() {
        if ent.slot != expected_slot {
            return Err(scene_err(format!(
                "entity slot index {} out of sequence (expected {expected_slot})",
                ent.slot
            )));
        }
        if let Some(ref sym) = ent.name
            && scene.by_name.get(sym) != Some(&expected_slot)
        {
            return Err(scene_err(format!(
                "entity `{sym}` (slot {expected_slot}) is missing or mismatched in `scene.by_name`"
            )));
        }
    }

    let parent_store_idx = world
        .index_by_name("parent")
        .filter(|&i| world.info()[i].kind == Kind::Component);
    let name_store_idx = world
        .index_by_name("name")
        .filter(|&i| world.info()[i].kind == Kind::Component);
    let transform_store_idx = world
        .index_by_name("transform")
        .filter(|&i| world.info()[i].kind == Kind::Component);

    // Track parent edges (`slot -> ParentEdge`) and `has_transform[slot]` for Pass 0 hierarchy check.
    #[derive(Clone, Copy)]
    enum ParentEdge {
        SceneSlot(usize),
        ExistingEntity(Entity),
    }
    let mut parent_edges: Vec<Option<ParentEdge>> = vec![None; scene.entities.len()];
    let mut has_transform: Vec<bool> = vec![false; scene.entities.len()];
    let mut plans: Vec<ValidatedEntityPlan> = Vec::with_capacity(scene.entities.len());

    // 3. Validate every entity's components, refs, auto-Parent, and auto-Name
    for ent in &scene.entities {
        let elabel = entity_label(ent.slot, ent.name.as_deref());
        charge_expanded_bytes(
            &mut total_expanded_bytes,
            64usize.saturating_add(ent.name.as_ref().map_or(0, String::len)),
            &format!("entity {elabel}"),
        )?;

        let auto_parent = if let Some(pslot) = ent.parent_slot {
            if pslot >= scene.entities.len() || pslot == ent.slot {
                return Err(scene_err(format!(
                    "entity {elabel}: invalid parent_slot {pslot}"
                )));
            }
            if ent.components.contains_key("parent") {
                return Err(scene_err(format!(
                    "entity {elabel}: cannot specify both parent link and explicit `[components.parent]`"
                )));
            }
            let Some(pidx) = parent_store_idx else {
                return Err(scene_err(format!(
                    "entity {elabel}: parent hierarchy requires registered `parent` component store"
                )));
            };
            validate_parent_store_schema(world, pidx, &format!("entity {elabel} auto-parent"))?;
            parent_edges[ent.slot] = Some(ParentEdge::SceneSlot(pslot));
            Some((pidx, pslot))
        } else {
            None
        };

        let mut comp_plans: Vec<(usize, Value)> = Vec::with_capacity(ent.components.len());
        for (cname, cval) in &ent.components {
            let ctx = format!("entity {elabel}.components.{cname}");
            let cbytes = estimate_json_bytes(cval, MAX_JSON_DEPTH, &ctx)?;
            charge_expanded_bytes(
                &mut total_expanded_bytes,
                24usize.saturating_add(cname.len()).saturating_add(cbytes),
                &ctx,
            )?;
            let Some(store_idx) = world.index_by_name(cname) else {
                return Err(scene_err(format!(
                    "entity {elabel}: unknown component store `{cname}` (registered components: {valid_components:?})"
                )));
            };
            let info = &world.info()[store_idx];
            if info.kind != Kind::Component {
                return Err(scene_err(format!(
                    "entity {elabel}: store `{cname}` is a {:?}, not a Component",
                    info.kind
                )));
            }
            if !cval.is_object() {
                return Err(scene_err(format!(
                    "{ctx}: component value must be a table/object"
                )));
            }
            let schema = FieldSchema::Struct(info.fields);
            let probe =
                probe_and_validate_refs(cval, Some(&schema), &scene.by_name, &ctx, MAX_JSON_DEPTH)?;
            world
                .validate_component_json(store_idx, &probe)
                .map_err(|e| e.with_prefix(ctx.clone()))?;

            if Some(store_idx) == transform_store_idx {
                has_transform[ent.slot] = true;
            }
            if Some(store_idx) == parent_store_idx {
                validate_parent_store_schema(world, store_idx, &ctx)?;
                let Some(pe) = cval.as_object().and_then(|o| o.get("entity")) else {
                    return Err(scene_err(format!(
                        "entity {elabel}: explicit `[components.parent]` requires field `entity`"
                    )));
                };
                if let Some(target) = extract_ref(pe, &format!("{ctx}.entity"))? {
                    let pslot = scene.by_name[target];
                    if pslot == ent.slot {
                        return Err(scene_err(format!(
                            "entity {elabel}: explicit `parent.entity` cannot reference itself"
                        )));
                    }
                    parent_edges[ent.slot] = Some(ParentEdge::SceneSlot(pslot));
                } else if let Some(arr) = pe.as_array()
                    && arr.len() == 2
                    && let (Some(idx), Some(gen_u)) = (arr[0].as_u64(), arr[1].as_u64())
                    && let (Ok(index), Ok(generation)) = (u32::try_from(idx), u32::try_from(gen_u))
                {
                    let existing = Entity { index, generation };
                    if !world.is_alive(existing) {
                        return Err(scene_err(format!(
                            "entity {elabel}: explicit `parent.entity = [{index}, {generation}]` is not alive in World"
                        )));
                    }
                    parent_edges[ent.slot] = Some(ParentEdge::ExistingEntity(existing));
                } else {
                    return Err(scene_err(format!(
                        "entity {elabel}: explicit `parent.entity` must be `{{ ref = \"...\" }}` or `[index, generation]`"
                    )));
                }
            }

            comp_plans.push((store_idx, cval.clone()));
        }

        let auto_name = match (&ent.name, name_store_idx) {
            (Some(sym), Some(nidx)) if !ent.components.contains_key("name") => {
                // Probe auto-Name against the world's `name` component schema to guarantee infallibility.
                let probe_name = json!({ "name": sym });
                world
                    .validate_component_json(nidx, &probe_name)
                    .map_err(|e| e.with_prefix(format!("entity {elabel} auto-name")))?;
                Some((nidx, sym.clone()))
            }
            _ => None,
        };

        plans.push(ValidatedEntityPlan {
            slot: ent.slot,
            name: ent.name.clone(),
            components: comp_plans,
            auto_parent,
            auto_name,
        });
    }

    // 4. Verify Parent hierarchy has zero cycles (3-color DFS) and every Transform child has a Transform parent.
    let n = scene.entities.len();
    let mut color = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if color[start] == 2 {
            continue;
        }
        let mut cur = start;
        loop {
            if color[cur] == 2 {
                break;
            }
            if color[cur] == 1 {
                let lbl = entity_label(cur, scene.entities[cur].name.as_deref());
                return Err(scene_err(format!(
                    "entity {lbl} is part of a `Parent` hierarchy cycle"
                )));
            }
            color[cur] = 1;
            stack.push(cur);
            match parent_edges[cur] {
                Some(ParentEdge::SceneSlot(next)) => {
                    cur = next;
                }
                _ => break,
            }
        }
        while let Some(node) = stack.pop() {
            color[node] = 2;
        }
    }

    if let Some(tidx) = transform_store_idx {
        for slot in 0..n {
            if !has_transform[slot] {
                continue;
            }
            let lbl = entity_label(slot, scene.entities[slot].name.as_deref());
            match parent_edges[slot] {
                Some(ParentEdge::SceneSlot(pslot)) if !has_transform[pslot] => {
                    let plbl = entity_label(pslot, scene.entities[pslot].name.as_deref());
                    return Err(scene_err(format!(
                        "entity {lbl} has `Transform` + `Parent` -> {plbl}, but parent {plbl} has no `Transform`"
                    )));
                }
                Some(ParentEdge::ExistingEntity(pe)) if !world.try_has(tidx, pe)? => {
                    return Err(scene_err(format!(
                        "entity {lbl} has `Transform` + `Parent` -> [{}, {}], but parent has no `Transform`",
                        pe.index, pe.generation
                    )));
                }
                _ => {}
            }
        }
    }

    Ok(ValidatedScene {
        resources: validated_resources,
        entities: plans,
        by_name: scene.by_name.clone(),
        scene_hash: scene.scene_hash,
    })
}

/// Applies only the pre-validated `[resources.*]` overrides of a [`ValidatedScene`].
pub(crate) fn apply_validated_resources(
    plan: &ValidatedScene,
    world: &mut World,
) -> Result<usize, Error> {
    for (rname, rval) in &plan.resources {
        world.set(rname, rval)?;
    }
    Ok(plan.resources.len())
}

/// Spawns only the pre-validated entities & components of a [`ValidatedScene`].
pub(crate) fn spawn_validated_entities(
    plan: &ValidatedScene,
    world: &mut World,
    resources_applied: usize,
) -> Result<SceneReport, Error> {
    let mut spawned: Vec<Entity> = Vec::with_capacity(plan.entities.len());
    for _ in 0..plan.entities.len() {
        spawned.push(world.spawn());
    }

    for ep in &plan.entities {
        let ent = spawned[ep.slot];
        for (store_idx, raw_json) in &ep.components {
            let resolved = rewrite_refs(raw_json, &plan.by_name, &spawned, MAX_JSON_DEPTH)?;
            world.insert_json(ent, *store_idx, &resolved)?;
        }
        if let Some((pidx, pslot)) = ep.auto_parent {
            let pe = spawned[pslot];
            world.insert_json(ent, pidx, &json!({ "entity": [pe.index, pe.generation] }))?;
        }
        if let Some((nidx, ref sym)) = ep.auto_name {
            world.insert_json(ent, nidx, &json!({ "name": sym }))?;
        }
    }

    let mut report_entities = Vec::with_capacity(plan.entities.len());
    let mut by_name = BTreeMap::new();
    for ep in &plan.entities {
        let ent = spawned[ep.slot];
        if let Some(ref sym) = ep.name {
            by_name.insert(sym.clone(), ent);
        }
        report_entities.push((ep.slot, ep.name.clone(), ent));
    }

    Ok(SceneReport {
        entities: report_entities,
        by_name,
        resources_applied,
        scene_hash: plan.scene_hash,
    })
}

/// Atomically validates (`Pass 0`) then spawns (`Pass 1`) `scene` into `world`.
///
/// On any validation failure (`E-SCENE`, `E-PATH`, or `E-RANGE`), `world`'s live entities,
/// entity allocator free list, components, and resources remain **100% untouched**.
pub fn spawn_scene(scene: &ResolvedScene, world: &mut World) -> Result<SceneReport, Error> {
    let plan = validate_scene(scene, world)?;
    let resources_applied = apply_validated_resources(&plan, world)?;
    spawn_validated_entities(&plan, world, resources_applied)
}

/// Emits machine-readable JSON describing the declarative scene schema, valid registered
/// component/resource stores in `world`, and (when `scene` is `Some`) the fully resolved scene.
pub fn describe_scene_json(world: &World, scene: Option<&ResolvedScene>) -> Value {
    let components: Vec<Value> = world
        .info()
        .iter()
        .filter(|i| i.kind == Kind::Component)
        .map(StoreInfo::describe)
        .collect();
    let resources: Vec<Value> = world
        .info()
        .iter()
        .filter(|i| i.kind == Kind::Resource)
        .map(StoreInfo::describe)
        .collect();

    let mut out = Map::new();
    out.insert(
        "schema".into(),
        json!({
            "format": "scrim-scene-v1",
            "top_level_keys": ["name", "doc", "extends", "resources", "prefab", "entity"],
            "prefab_keys": ["extends", "components", "children"],
            "entity_keys": ["name", "prefab", "parent", "components", "children"],
            "symbolic_ref_syntax": "{ ref = \"<entity_name>\" }",
            "prefab_child_naming": "<instance_name>/<child_name> (unnamed instances omit child symbolic names)",
            "limits": {
                "max_scene_depth": MAX_SCENE_DEPTH,
                "max_prefab_depth": MAX_PREFAB_DEPTH,
                "max_child_depth": MAX_CHILD_DEPTH,
                "max_scene_entities": MAX_SCENE_ENTITIES,
                "max_scene_file_bytes": MAX_SCENE_FILE_BYTES,
                "max_scene_expanded_bytes": MAX_SCENE_EXPANDED_BYTES,
            },
        }),
    );
    out.insert("components".into(), Value::Array(components));
    out.insert("resources".into(), Value::Array(resources));

    if let Some(sc) = scene {
        let entities_json: Vec<Value> = sc
            .entities
            .iter()
            .map(|e| {
                json!({
                    "slot": e.slot,
                    "name": e.name,
                    "prefab": e.prefab,
                    "parent_slot": e.parent_slot,
                    "components": e.components,
                })
            })
            .collect();
        let prefabs_json: Vec<String> = sc.prefabs.keys().cloned().collect();
        out.insert(
            "scene".into(),
            json!({
                "name": sc.name,
                "doc": sc.doc,
                "sources": sc.sources,
                "scene_hash": format!("{:016x}", sc.scene_hash),
                "prefabs": prefabs_json,
                "resources": sc.resources,
                "entity_count": sc.entities.len(),
                "by_name": sc.by_name,
                "entities": entities_json,
            }),
        );
    }

    Value::Object(out)
}
