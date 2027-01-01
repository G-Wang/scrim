//! Declarative TOML scenarios ([`ScenarioFile`], [`LoadedScenario`]),
//! pre-tick-0 check validation, headless execution, and the `[sim.determinism]`
//! multi-rate / serial-vs-parallel / replay / snapshot parity suite.

use crate::errors::{
    io_err, replace_file, scenario_err, toml_to_json, usage, validate_output_file_arg,
};
use crate::game::{GameFile, Host, dir_of, load_game};
use scrim_core::{
    App, Checking, Config, Detector, Error, Expect, Expecting, Invariant, Overrides, Recording,
    ResolvedScene, Script, Sim, StopWatch, Value, Watching, drive_at, load_scene,
};
use serde::Deserialize;
use serde_json::{Map, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Maximum number of individual events retained in JSON output by `--events`.
pub const MAX_COLLECTED_EVENTS: usize = 10_000;
/// Maximum in-memory byte budget for a `--trace` JSONL output buffer (64 MiB).
pub const MAX_TRACE_BYTES: usize = 64 * 1024 * 1024;

/// Top-level TOML scenario document.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioFile {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub doc: Option<String>,
    pub sim: SimSpec,
}

/// `[sim]` section of a scenario file.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimSpec {
    /// Optional path to `game.toml` (relative paths resolve against the scenario's directory).
    #[serde(default)]
    pub game: Option<String>,
    /// Optional path to a declarative TOML scene file (relative to the scenario's directory).
    #[serde(default)]
    pub scene: Option<String>,
    /// Additional plugin names to register (merged with `game.toml`'s `plugins`).
    #[serde(default)]
    pub plugins: Vec<String>,
    /// World RNG seed (default `0`).
    #[serde(default)]
    pub seed: u64,
    /// Number of fixed simulation ticks to run (default `120`).
    #[serde(default = "default_ticks")]
    pub ticks: u64,
    /// Optional fixed step rate override (`1..=1000`, overrides `game.toml`).
    #[serde(default)]
    pub tick_hz: Option<u32>,
    /// Enable deterministic scoped multi-threading (`Ctx::par_each_mut`).
    #[serde(default)]
    pub parallel: bool,
    /// Schedule overrides merged over `game.toml`'s `[schedule]`.
    #[serde(default)]
    pub schedule: Overrides,
    /// Reflected path overrides (`path = value`) merged over `game.toml`'s `[set]`.
    #[serde(default)]
    pub set: BTreeMap<String, toml::Value>,
    /// Compact scripted input and command timeline.
    #[serde(default)]
    pub input: Script,
    /// Optional flight-recorder channels captured every tick.
    #[serde(default)]
    pub record_channels: Vec<String>,
    /// Optional multi-rate / parallel / replay / snapshot determinism matrix.
    #[serde(default)]
    pub determinism: Option<DeterminismSpec>,
    /// Stateful predicate detectors (`[[sim.detector]]`).
    #[serde(default)]
    pub detector: Vec<Detector>,
    /// Whole-run statistical expectations (`[[sim.expect]]`).
    #[serde(default)]
    pub expect: Vec<Expect>,
    /// Built-in simulation invariants (`[[sim.invariant]]`).
    #[serde(default)]
    pub invariant: Vec<Invariant>,
    /// Plugin-contributed assertions (`[[sim.assert]]`).
    #[serde(default)]
    pub assert: Vec<AssertSpec>,
    /// Optional monkey-fuzzer per-action sampling domains (`[sim.fuzz]`).
    #[serde(default)]
    pub fuzz: Option<FuzzSpec>,
}

/// Largest integer magnitude (`2^24`) representable losslessly in `f32` actions.
pub use scrim_core::monkey::EXACT_F32_INT_LIMIT;

/// `[sim.fuzz]` scenario configuration for `scrim fuzz`.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuzzSpec {
    /// Per-action sampling domains (`[sim.fuzz.domain]`) overriding default delta bounds.
    #[serde(default)]
    pub domain: BTreeMap<String, FuzzDomain>,
}

/// Sampling domain for a registered `delta` action during `scrim fuzz`.
///
/// Both `Int` and `Float` domains are closed inclusive `[min, max]`. Validated `Float` bounds are
/// narrowed to finite `f32` and canonicalized (`-0.0 -> 0.0`) so reported JSON bounds match the
/// exact `f32` interval sampled by the fuzzer.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FuzzDomain {
    /// Uniform discrete integer impulses over inclusive `[min, max]` within `[-2^24, 2^24]`.
    Int { min: i64, max: i64 },
    /// Continuous `f32` impulses over inclusive `[min, max]` preserving full `f32` precision.
    Float {
        #[serde(deserialize_with = "de_f64_number")]
        min: f64,
        #[serde(deserialize_with = "de_f64_number")]
        max: f64,
    },
}

fn de_f64_number<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct NumVisitor;
    impl serde::de::Visitor<'_> for NumVisitor {
        type Value = f64;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a finite float or lossless f64 integer")
        }
        fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
            Ok(v)
        }
        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
            let abs = v.unsigned_abs();
            let exact = abs == 0 || (64 - abs.leading_zeros() - abs.trailing_zeros()) <= 53;
            if !exact {
                return Err(E::custom(format!(
                    "integer bound {v} cannot be represented losslessly as f64; use a float literal or an exact dyadic integer representable in f64 (e.g. within [-2^53, 2^53])"
                )));
            }
            Ok(v as f64)
        }
        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
            let exact = v == 0 || (64 - v.leading_zeros() - v.trailing_zeros()) <= 53;
            if !exact {
                return Err(E::custom(format!(
                    "integer bound {v} cannot be represented losslessly as f64; use a float literal or an exact dyadic integer representable in f64 (e.g. <= 2^53)"
                )));
            }
            Ok(v as f64)
        }
    }
    deserializer.deserialize_any(NumVisitor)
}

impl FuzzDomain {
    /// Validates bounds and returns a canonicalized domain (`-0.0 -> 0.0`, exact `f32` float bounds).
    pub fn validated(&self) -> Result<Self, String> {
        match *self {
            Self::Int { min, max } => {
                let lim = i64::from(EXACT_F32_INT_LIMIT);
                if min > max {
                    return Err(format!("int domain min ({min}) must be <= max ({max})"));
                }
                if min < -lim || max > lim {
                    return Err(format!(
                        "int domain [{min}, {max}] must stay within [-{lim}, {lim}] for exact f32 action representation"
                    ));
                }
                Ok(Self::Int { min, max })
            }
            Self::Float { min, max } => {
                if !min.is_finite() || !max.is_finite() {
                    return Err(format!("float domain [{min}, {max}] bounds must be finite"));
                }
                if min > max {
                    return Err(format!("float domain min ({min}) must be <= max ({max})"));
                }
                let lo = min as f32;
                let hi = max as f32;
                if !lo.is_finite() || !hi.is_finite() {
                    return Err(format!(
                        "float domain [{min}, {max}] overflows finite f32 range"
                    ));
                }
                if min < max && lo == hi {
                    let disp = if lo == 0.0 { 0.0 } else { lo };
                    return Err(format!(
                        "distinct float domain bounds [{min}, {max}] collapse to identical f32 value {disp}"
                    ));
                }
                let c_min = if lo == 0.0 { 0.0 } else { f64::from(lo) };
                let c_max = if hi == 0.0 { 0.0 } else { f64::from(hi) };
                Ok(Self::Float {
                    min: c_min,
                    max: c_max,
                })
            }
        }
    }

    /// Serializes this validated domain into the JSON shape emitted in `fuzz` reports.
    pub fn to_json(&self) -> Value {
        match *self {
            Self::Int { min, max } => json!({ "kind": "int", "min": min, "max": max }),
            Self::Float { min, max } => json!({ "kind": "float", "min": min, "max": max }),
        }
    }
}

fn default_ticks() -> u64 {
    120
}

/// `[sim.determinism]` verification matrix.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeterminismSpec {
    /// Tick numbers at which state hashes are sampled and compared across runs.
    pub at: Vec<u64>,
    /// Render frame rates (Hz) passed to `scrim_core::drive_at`.
    #[serde(default = "default_rates")]
    pub rates: Vec<u32>,
    /// `parallel` flags tested in Cartesian product with `rates`.
    #[serde(default = "default_parallel")]
    pub parallel: Vec<bool>,
    /// Verify `Sim::record()` -> `Sim::replay()` produces an identical final hash.
    #[serde(default = "default_true")]
    pub replay: bool,
    /// Verify mid-run `Sim::try_snapshot()` -> `Sim::restore()` reproduces the final hash.
    #[serde(default = "default_true")]
    pub snapshot: bool,
}

fn default_rates() -> Vec<u32> {
    vec![30, 60]
}

fn default_parallel() -> Vec<bool> {
    vec![false, true]
}

fn default_true() -> bool {
    true
}

/// One plugin assertion entry (`[[sim.assert]]`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertSpec {
    pub name: String,
    #[serde(default)]
    pub params: toml::Table,
}

/// Fully resolved scenario with `game.toml` settings merged in and validated.
#[derive(Clone, Debug)]
pub struct LoadedScenario {
    pub path: PathBuf,
    pub name: String,
    pub doc: String,
    pub game_toml: Option<PathBuf>,
    pub game_file: Option<GameFile>,
    pub scene_path: Option<PathBuf>,
    pub scene: Option<ResolvedScene>,
    pub plugins: Vec<String>,
    pub seed: u64,
    pub ticks: u64,
    pub tick_hz: Option<u32>,
    pub parallel: bool,
    /// Effective schedule overrides (`game.toml` merged with scenario `[sim.schedule]`).
    pub schedule: Overrides,
    /// Scenario-local `[sim.schedule]` before merging `game.toml` (used by `--out-repro`).
    pub raw_schedule: Overrides,
    pub sets: Vec<(String, Value)>,
    pub input: Script,
    pub record_channels: Vec<String>,
    pub determinism: Option<DeterminismSpec>,
    pub detectors: Vec<Detector>,
    pub expects: Vec<Expect>,
    pub invariants: Vec<Invariant>,
    pub asserts: Vec<(String, Value)>,
    pub fuzz: Option<FuzzSpec>,
}

/// CLI/runtime overrides applied on top of a [`LoadedScenario`].
#[derive(Clone, Debug, Default)]
pub struct RunOpts {
    pub seed: Option<u64>,
    pub ticks: Option<u64>,
    pub parallel: Option<bool>,
    pub extra_sets: Vec<(String, Value)>,
    pub extra_invariants: Vec<Invariant>,
    pub print_paths: Vec<String>,
    pub snapshot_out: Option<PathBuf>,
    pub record_out: Option<PathBuf>,
    pub record_inputs_out: Option<PathBuf>,
    pub hash_only: bool,
    pub run_determinism: bool,
    /// Collect every tick's emitted events into the JSON report (capped at [`MAX_COLLECTED_EVENTS`]).
    pub collect_events: bool,
    /// Optional path to write per-sample JSONL trace lines atomically.
    pub trace_out: Option<PathBuf>,
    /// Optional sampling cadence in ticks (`>= 1`) for `--print` and `--trace`.
    pub every: Option<u64>,
}

/// Structured outcome of executing one scenario.
#[derive(Clone, Debug)]
pub struct ScenarioReport {
    pub ok: bool,
    pub json: Value,
}

fn merge_overrides(base: &Overrides, overlay: &Overrides) -> Overrides {
    let mut disable = base.disable.clone();
    for d in &overlay.disable {
        if !disable.contains(d) {
            disable.push(d.clone());
        }
    }
    let mut replace = base.replace.clone();
    for (k, v) in &overlay.replace {
        replace.insert(k.clone(), v.clone());
    }
    let mut add = base.add.clone();
    add.extend(overlay.add.iter().cloned());
    let mut substeps = base.substeps.clone();
    for (k, &v) in &overlay.substeps {
        substeps.insert(k.clone(), v);
    }
    let mut order = Vec::new();
    for edge in base.order.iter().chain(&overlay.order) {
        if !order.contains(edge) {
            order.push(edge.clone());
        }
    }
    Overrides {
        disable,
        replace,
        add,
        substeps,
        order,
    }
}

/// Parses a scenario TOML file and merges its optional `[sim] game` manifest.
///
/// Rejects symlinks and non-regular files with `E-SCENARIO`.
pub fn load_scenario(path: &Path) -> Result<LoadedScenario, Error> {
    let meta =
        std::fs::symlink_metadata(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if meta.file_type().is_symlink() {
        return Err(scenario_err(format!(
            "{}: scenario must not be a symlink",
            path.display()
        )));
    }
    if !meta.file_type().is_file() {
        return Err(scenario_err(format!(
            "{}: expected a regular file for scenario",
            path.display()
        )));
    }
    let text =
        std::fs::read_to_string(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    let parsed: ScenarioFile =
        toml::from_str(&text).map_err(|e| scenario_err(format!("{}: {e}", path.display())))?;
    let spec = parsed.sim;

    let (game_toml, game_file) = match &spec.game {
        Some(rel) => {
            let gp = dir_of(path).join(rel);
            let gf = load_game(&gp)?;
            (Some(gp), Some(gf))
        }
        None => (None, None),
    };

    let (scene_path, scene) = match &spec.scene {
        Some(rel) => {
            let ctx = format!("{}: `[sim] scene`", path.display());
            scrim_core::validate_relative_scene_path(rel, &ctx)?;
            let base = dir_of(path);
            let rel_path = Path::new(rel);
            scrim_core::check_no_symlink_components(base, rel_path, &ctx)?;
            let sp = base.join(rel_path);
            let loaded = load_scene(&sp)?;
            (Some(sp), Some(loaded))
        }
        None => (None, None),
    };

    let mut plugins = Vec::new();
    if let Some(gf) = &game_file {
        for p in &gf.plugins {
            if !plugins.contains(p) {
                plugins.push(p.clone());
            }
        }
    }
    for p in &spec.plugins {
        if !plugins.contains(p) {
            plugins.push(p.clone());
        }
    }

    let tick_hz = spec
        .tick_hz
        .or_else(|| game_file.as_ref().and_then(|g| g.tick_hz));
    if let Some(hz) = tick_hz
        && !(1..=1000).contains(&hz)
    {
        return Err(scenario_err(format!(
            "{}: tick_hz = {hz} must be in 1..=1000",
            path.display()
        )));
    }

    let raw_schedule = spec.schedule;
    let schedule = match &game_file {
        Some(gf) => merge_overrides(&gf.schedule, &raw_schedule),
        None => raw_schedule.clone(),
    };

    // Merge `[set]` deterministically via BTreeMap (scenario overrides game.toml).
    let mut merged_sets: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(gf) = &game_file {
        for (k, v) in &gf.set {
            merged_sets.insert(k.clone(), toml_to_json(v, &format!("game.toml [set].{k}"))?);
        }
    }
    for (k, v) in &spec.set {
        merged_sets.insert(
            k.clone(),
            toml_to_json(v, &format!("{} [sim.set].{k}", path.display()))?,
        );
    }
    let sets: Vec<(String, Value)> = merged_sets.into_iter().collect();

    let mut asserts = Vec::with_capacity(spec.assert.len());
    for (idx, a) in spec.assert.into_iter().enumerate() {
        if a.name.trim().is_empty() {
            return Err(scenario_err(format!(
                "{}: [[sim.assert]][{idx}] `name` must not be empty",
                path.display()
            )));
        }
        let val = toml_to_json(
            &toml::Value::Table(a.params),
            &format!("{} [[sim.assert]][{idx}].params", path.display()),
        )?;
        asserts.push((a.name, val));
    }

    if let Some(det) = &spec.determinism {
        validate_determinism_spec(det, path)?;
    }

    let fuzz = spec.fuzz.map(|f| validate_fuzz_spec(f, path)).transpose()?;

    let name = parsed.name.unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scenario")
            .to_string()
    });
    Ok(LoadedScenario {
        path: path.to_path_buf(),
        name,
        doc: parsed.doc.unwrap_or_default(),
        game_toml,
        game_file,
        scene_path,
        scene,
        plugins,
        seed: spec.seed,
        ticks: spec.ticks,
        tick_hz,
        parallel: spec.parallel,
        schedule,
        raw_schedule,
        sets,
        input: spec.input,
        record_channels: spec.record_channels,
        determinism: spec.determinism,
        detectors: spec.detector,
        expects: spec.expect,
        invariants: spec.invariant,
        asserts,
        fuzz,
    })
}

fn validate_fuzz_spec(f: FuzzSpec, path: &Path) -> Result<FuzzSpec, Error> {
    let mut validated = BTreeMap::new();
    for (action, domain) in f.domain {
        if action.trim().is_empty() || action != action.trim() {
            return Err(scenario_err(format!(
                "{}: [sim.fuzz.domain] action name `{action}` must be non-empty without surrounding whitespace",
                path.display()
            )));
        }
        let canon = domain.validated().map_err(|msg| {
            scenario_err(format!(
                "{}: [sim.fuzz.domain.{action}]: {msg}",
                path.display()
            ))
        })?;
        validated.insert(action, canon);
    }
    Ok(FuzzSpec { domain: validated })
}

fn validate_determinism_spec(d: &DeterminismSpec, path: &Path) -> Result<(), Error> {
    if d.at.is_empty() {
        return Err(scenario_err(format!(
            "{}: [sim.determinism] `at` must list at least one tick",
            path.display()
        )));
    }
    if !d.at.iter().any(|&t| t > 0) {
        return Err(scenario_err(format!(
            "{}: [sim.determinism] `at` must include at least one tick > 0 (comparing only tick 0 never steps the simulation)",
            path.display()
        )));
    }
    if d.rates.contains(&0) {
        return Err(scenario_err(format!(
            "{}: [sim.determinism] `rates` must all be > 0",
            path.display()
        )));
    }
    let combos: BTreeSet<(bool, u32)> = d
        .parallel
        .iter()
        .flat_map(|&p| d.rates.iter().map(move |&r| (p, r)))
        .collect();
    if combos.len() < 2 {
        return Err(scenario_err(format!(
            "{}: [sim.determinism] rates {:?} x parallel {:?} yields only {} distinct run(s); need at least 2 distinct runs to compare",
            path.display(),
            d.rates,
            d.parallel,
            combos.len()
        )));
    }
    Ok(())
}

/// Builds `(App, Config)` for `scenario` with optional CLI overrides applied.
pub fn build_app_and_config(
    host: &Host<'_>,
    scenario: &LoadedScenario,
    seed: u64,
    parallel: bool,
    extra_sets: &[(String, Value)],
    script_override: Option<&Script>,
) -> Result<(App, Config), Error> {
    let app = host.app(&scenario.plugins, scenario.tick_hz)?;
    let mut set_map: BTreeMap<String, Value> = scenario.sets.iter().cloned().collect();
    for (k, v) in extra_sets {
        set_map.insert(k.clone(), v.clone());
    }
    let script = script_override.unwrap_or(&scenario.input);
    let cfg = Config {
        seed,
        overrides: scenario.schedule.clone(),
        parallel,
        sets: set_map.into_iter().collect(),
        inputs: script.inputs.clone(),
        commands: script.commands.clone(),
    };
    Ok((app, cfg))
}

/// Convenience helper for custom game verbs and tests: builds a scenario's
/// [`Sim`] at tick 0 (with scene + startup systems already executed) and returns
/// `(App, Sim, scenario.ticks)`.
pub fn scenario_sim(
    host: &Host<'_>,
    path: &Path,
    extra_sets: &[(String, Value)],
) -> Result<(App, Sim, u64), Error> {
    let sc = load_scenario(path)?;
    let (app, cfg) = build_app_and_config(host, &sc, sc.seed, sc.parallel, extra_sets, None)?;
    let sim = app.build_with_scene(&cfg, sc.scene.as_ref())?;
    Ok((app, sim, sc.ticks))
}

/// Reads a list of reflected paths from `sim.world` into a deterministic JSON object.
pub fn print_paths(sim: &Sim, paths: &[String]) -> Result<Value, Error> {
    let mut out = Map::new();
    for p in paths {
        let trimmed = p.trim();
        if trimmed.is_empty() {
            return Err(usage("`--print` path entries must not be empty"));
        }
        out.insert(trimmed.to_string(), sim.world.get(trimmed)?);
    }
    Ok(Value::Object(out))
}

/// Validates a `--print` path against `world`'s registered schema before tick 0.
///
/// For final-tick prints (`!sampling_mid_run`), a single-entity component path
/// `<store>[N]` or `<store>[N].<field>` is validated against the registered
/// component store and its field table even if entity `N` has not spawned yet
/// (avoiding stringly-typed error matching). When `sampling_mid_run` is true or
/// for all other selectors (`resource.field`, `<store>[*].field`), validates
/// directly via `world.get`.
fn validate_print_path(
    world: &scrim_core::World,
    raw_path: &str,
    sampling_mid_run: bool,
) -> Result<(), Error> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(usage("`--print` path entries must not be empty"));
    }
    if !sampling_mid_run
        && let Some((head, rest)) = trimmed.split_once('[')
        && let Some((idx_str, tail)) = rest.split_once(']')
        && idx_str != "*"
    {
        let valid_index = !idx_str.is_empty()
            && idx_str.bytes().all(|b| b.is_ascii_digit())
            && (idx_str.len() == 1 || !idx_str.starts_with('0'))
            && idx_str.parse::<u32>().is_ok();
        if !valid_index {
            return Err(Error::path(format!(
                "{trimmed}: invalid entity index `{idx_str}`"
            )));
        }
        let field = match tail {
            "" => None,
            s if s.starts_with('.') => {
                let f = &s[1..];
                if f.is_empty() {
                    return Err(Error::path(format!("{trimmed}: empty field name")));
                }
                Some(f)
            }
            _ => {
                return Err(Error::path(format!(
                    "{trimmed}: expected `.field` or end of path after `]`"
                )));
            }
        };
        let Some(store) = world.info().iter().find(|info| info.name == head) else {
            let names: Vec<&str> = world.info().iter().map(|i| i.name.as_str()).collect();
            return Err(Error::path(format!(
                "{trimmed}: unknown store `{head}`; registered stores: {names:?}"
            )));
        };
        if store.kind != scrim_core::Kind::Component {
            return Err(Error::path(format!(
                "{trimmed}: `[N]` entity index is only valid on component stores (`{}` is {:?})",
                store.name, store.kind
            )));
        }
        if let Some(f) = field
            && !store.fields.iter().any(|sf| sf.name == f)
        {
            let names: Vec<&str> = store.fields.iter().map(|sf| sf.name).collect();
            return Err(Error::path(format!(
                "{trimmed}: unknown field `{f}` on `{}`; fields: {names:?}",
                store.name
            )));
        }
        return Ok(());
    }
    let _ = world.get(trimmed)?;
    Ok(())
}

/// Executes a scenario end-to-end, validating every check before tick 0,
/// stepping the simulation, evaluating checks/assertions/determinism, and
/// writing any requested artifacts atomically.
pub fn execute_scenario(
    host: &Host<'_>,
    scenario: &LoadedScenario,
    opts: &RunOpts,
) -> Result<ScenarioReport, Error> {
    if opts.every == Some(0) {
        return Err(usage("`--every` must be >= 1"));
    }
    if opts.every.is_some() && opts.print_paths.is_empty() && opts.trace_out.is_none() {
        return Err(usage(
            "`--every` requires `--print <paths>` or `--trace <path>`",
        ));
    }
    if opts.hash_only && (opts.collect_events || opts.trace_out.is_some() || opts.every.is_some()) {
        return Err(usage(
            "`--hash-only` cannot be combined with `--events`, `--trace`, or `--every`",
        ));
    }
    if let Some(p) = &opts.snapshot_out {
        validate_output_file_arg(p, "--snapshot")?;
    }
    if let Some(p) = &opts.record_out {
        validate_output_file_arg(p, "--record")?;
    }
    if let Some(p) = &opts.record_inputs_out {
        validate_output_file_arg(p, "--record-inputs")?;
    }
    if let Some(p) = &opts.trace_out {
        validate_output_file_arg(p, "--trace")?;
    }
    if opts.record_out.is_some() && scenario.record_channels.is_empty() {
        return Err(scenario_err(format!(
            "{}: `--record` requested, but `[sim] record_channels` is empty",
            scenario.path.display()
        )));
    }
    let seed = opts.seed.unwrap_or(scenario.seed);
    let ticks = opts.ticks.unwrap_or(scenario.ticks);
    let parallel = opts.parallel.unwrap_or(scenario.parallel);
    let (app, cfg) = build_app_and_config(host, scenario, seed, parallel, &opts.extra_sets, None)?;
    let mut sim = app.build_with_scene(&cfg, scenario.scene.as_ref())?;

    // Pre-validate every `--print` path before tick 0 so typos fail immediately
    // without breaking dynamically spawned `<comp>[N].<field>` paths on final-tick prints.
    let sampling_mid_run = opts.every.is_some() || opts.trace_out.is_some();
    for p in &opts.print_paths {
        validate_print_path(&sim.world, p, sampling_mid_run)?;
    }

    // Pre-validate every detector, expect, invariant, recording channel, and plugin assertion BEFORE tick 0.
    let mut detectors: Vec<Watching> = scenario
        .detectors
        .iter()
        .cloned()
        .map(|d| Watching::new(d, &sim))
        .collect::<Result<_, _>>()?;
    let mut expects: Vec<Expecting> = scenario
        .expects
        .iter()
        .cloned()
        .map(|e| Expecting::new(e, &sim))
        .collect::<Result<_, _>>()?;
    let mut invariants: Vec<Checking> = scenario
        .invariants
        .iter()
        .chain(&opts.extra_invariants)
        .cloned()
        .map(|inv| Checking::new(inv, &sim))
        .collect::<Result<_, _>>()?;

    let mut recording = if !scenario.record_channels.is_empty() {
        let mut rec = Recording::new(&scenario.record_channels, 1);
        rec.resolve(&sim.world)?;
        Some(rec)
    } else {
        None
    };

    let resolved_asserts: Vec<(&str, &scrim_core::Assertion, &Value)> = scenario
        .asserts
        .iter()
        .map(|(name, params)| {
            let a = app.assertion(name).ok_or_else(|| {
                let avail: Vec<String> = app
                    .plugins()
                    .iter()
                    .flat_map(|p| {
                        p.assertions
                            .iter()
                            .map(move |a| format!("{}::{}", p.name, a.name))
                    })
                    .collect();
                scenario_err(format!(
                    "{}: unknown assertion `{name}`; available: {avail:?}",
                    scenario.path.display()
                ))
            })?;
            Ok((name.as_str(), a, params))
        })
        .collect::<Result<_, Error>>()?;

    let cadence = opts.every.unwrap_or(1);
    let capture_samples = opts.every.is_some() && !opts.print_paths.is_empty();
    let capture_trace = opts.trace_out.is_some();
    let mut samples: Vec<Value> = Vec::new();
    let mut collected_events: Vec<Value> = Vec::new();
    let mut events_total: u64 = 0;
    let mut events_truncated = false;
    let mut pending_trace_events: Vec<Value> = Vec::new();
    let mut pending_trace_event_bytes: usize = 0;
    let mut trace_buf: Vec<u8> = Vec::new();
    let mut trace_lines: u64 = 0;

    let append_trace_line = |buf: &mut Vec<u8>,
                             lines: &mut u64,
                             line_val: &Value,
                             trace_path: &Path|
     -> Result<(), Error> {
        let mut encoded = serde_json::to_vec(line_val).map_err(|e| {
            io_err(format!(
                "{}: serialize trace line: {e}",
                trace_path.display()
            ))
        })?;
        encoded.push(b'\n');
        if buf.len().saturating_add(encoded.len()) > MAX_TRACE_BYTES {
            return Err(io_err(format!(
                "{}: trace output exceeds maximum size ({MAX_TRACE_BYTES} bytes)",
                trace_path.display()
            )));
        }
        buf.extend_from_slice(&encoded);
        *lines = lines.saturating_add(1);
        Ok(())
    };

    let step_start = StopWatch::start();
    if ticks == 0 {
        if let Some(rec) = &mut recording {
            rec.capture(&sim)?;
        }
        for d in &mut detectors {
            d.check(&sim)?;
        }
        for e in &mut expects {
            e.check(&sim)?;
        }
        for inv in &mut invariants {
            inv.check(&sim)?;
        }
        let values = if capture_samples || (capture_trace && !opts.print_paths.is_empty()) {
            Some(print_paths(&sim, &opts.print_paths)?)
        } else {
            None
        };
        if capture_samples && let Some(vals) = &values {
            samples.push(json!({
                "tick": 0u64,
                "elapsed_s": sim.try_elapsed()?,
                "values": vals,
            }));
        }
        if let Some(trace_path) = &opts.trace_out {
            let mut row = Map::new();
            row.insert("tick".into(), json!(0u64));
            row.insert("elapsed_s".into(), json!(sim.try_elapsed()?));
            row.insert("entities".into(), json!(sim.world.live_entities()));
            if let Some(vals) = values {
                row.insert("values".into(), vals);
            }
            if opts.collect_events {
                row.insert("events".into(), Value::Array(Vec::new()));
            }
            append_trace_line(
                &mut trace_buf,
                &mut trace_lines,
                &Value::Object(row),
                trace_path,
            )?;
        }
    } else {
        for _ in 0..ticks {
            sim.step()?;
            if let Some(rec) = &mut recording {
                rec.capture(&sim)?;
            }
            for d in &mut detectors {
                d.check(&sim)?;
            }
            for e in &mut expects {
                e.check(&sim)?;
            }
            for inv in &mut invariants {
                inv.check(&sim)?;
            }

            let cur_tick = sim.tick();
            if opts.collect_events {
                let raw = sim.events_sent(&[])?;
                for (name, data) in raw {
                    events_total = events_total.saturating_add(1);
                    let entry = json!({
                        "tick": cur_tick,
                        "event": name,
                        "data": data,
                    });
                    if collected_events.len() < MAX_COLLECTED_EVENTS {
                        if capture_trace {
                            collected_events.push(entry.clone());
                        } else {
                            collected_events.push(entry);
                            continue;
                        }
                    } else {
                        events_truncated = true;
                        if !capture_trace {
                            continue;
                        }
                    }
                    if let Some(trace_path) = &opts.trace_out {
                        let entry_bytes = serde_json::to_vec(&entry).map_or(64, |v| v.len() + 1);
                        pending_trace_event_bytes =
                            pending_trace_event_bytes.saturating_add(entry_bytes);
                        if trace_buf.len().saturating_add(pending_trace_event_bytes)
                            > MAX_TRACE_BYTES
                        {
                            return Err(io_err(format!(
                                "{}: trace output exceeds maximum size ({MAX_TRACE_BYTES} bytes)",
                                trace_path.display()
                            )));
                        }
                        pending_trace_events.push(entry);
                    }
                }
            }

            if (capture_samples || capture_trace) && cur_tick % cadence == 0 {
                let cur_elapsed = sim.try_elapsed()?;
                let values = if capture_samples || (capture_trace && !opts.print_paths.is_empty()) {
                    Some(print_paths(&sim, &opts.print_paths)?)
                } else {
                    None
                };
                if capture_samples && let Some(vals) = &values {
                    samples.push(json!({
                        "tick": cur_tick,
                        "elapsed_s": cur_elapsed,
                        "values": vals,
                    }));
                }
                if let Some(trace_path) = &opts.trace_out {
                    let mut row = Map::new();
                    row.insert("tick".into(), json!(cur_tick));
                    row.insert("elapsed_s".into(), json!(cur_elapsed));
                    row.insert("entities".into(), json!(sim.world.live_entities()));
                    if let Some(vals) = values {
                        row.insert("values".into(), vals);
                    }
                    if opts.collect_events {
                        let ev_window = std::mem::take(&mut pending_trace_events);
                        pending_trace_event_bytes = 0;
                        row.insert("events".into(), Value::Array(ev_window));
                    }
                    append_trace_line(
                        &mut trace_buf,
                        &mut trace_lines,
                        &Value::Object(row),
                        trace_path,
                    )?;
                }
            }
        }
    }
    let wall_ms = step_start.elapsed_ms();
    let ticks_per_s = if ticks > 0 && wall_ms > 0.0 {
        let rate = (ticks as f64) / (wall_ms / 1000.0);
        if rate.is_finite() { rate } else { 0.0 }
    } else {
        0.0
    };

    let hash = sim.hash()?;
    let elapsed_s = sim.try_elapsed()?;

    let mut all_ok = true;
    let det_reports: Vec<Value> = detectors
        .iter()
        .map(|d| {
            if !d.pass() {
                all_ok = false;
            }
            d.report()
        })
        .collect();
    let exp_reports: Vec<Value> = expects
        .iter()
        .map(|e| {
            let (_, rep) = e.report();
            if rep["pass"] != Value::Bool(true) {
                all_ok = false;
            }
            rep
        })
        .collect();
    let inv_reports: Vec<Value> = invariants
        .iter()
        .map(|inv| {
            if !inv.pass() {
                all_ok = false;
            }
            inv.report()
        })
        .collect();

    let mut assert_reports = Vec::with_capacity(resolved_asserts.len());
    for (name, assertion, params) in resolved_asserts {
        let mut rep = (assertion.f)(&sim, params)?;
        let passed = rep["pass"].as_bool().unwrap_or(false);
        if !passed {
            all_ok = false;
        }
        if let Some(obj) = rep.as_object_mut() {
            obj.entry("name".to_string()).or_insert_with(|| json!(name));
        }
        assert_reports.push(rep);
    }

    let mut det_failed = false;
    let determinism_report = if opts.run_determinism
        && let Some(det) = &scenario.determinism
    {
        let (det_ok, det_json) =
            run_determinism_suite(&app, scenario, seed, &opts.extra_sets, det)?;
        if !det_ok {
            all_ok = false;
            det_failed = true;
        }
        Some(det_json)
    } else {
        None
    };

    let failure_code = (!all_ok).then_some(if det_failed {
        "E-DETERMINISM"
    } else {
        "E-INVARIANT"
    });

    let mut artifacts = Map::new();
    if let Some(snap_path) = &opts.snapshot_out {
        let bytes = sim.try_snapshot()?;
        replace_file(snap_path, &bytes)?;
        artifacts.insert(
            "snapshot".into(),
            json!({ "path": snap_path.display().to_string(), "bytes": bytes.len() }),
        );
    }
    if let Some(rec_path) = &opts.record_out {
        let Some(rec) = &recording else {
            return Err(scenario_err(format!(
                "{}: `--record` requested, but `[sim] record_channels` is empty",
                scenario.path.display()
            )));
        };
        let bytes = rec.to_bytes();
        replace_file(rec_path, &bytes)?;
        artifacts.insert(
            "recording".into(),
            json!({
                "path": rec_path.display().to_string(),
                "bytes": bytes.len(),
                "channels": rec.channels,
                "ticks": rec.ticks.len(),
            }),
        );
    }
    if let Some(in_path) = &opts.record_inputs_out {
        let input_rec = sim.record();
        let bytes = serde_json::to_vec_pretty(&input_rec)
            .map_err(|e| io_err(format!("serialize input record: {e}")))?;
        replace_file(in_path, &bytes)?;
        artifacts.insert(
            "inputs".into(),
            json!({
                "path": in_path.display().to_string(),
                "entries": input_rec.entries.len(),
                "schema": input_rec.schema,
            }),
        );
    }
    if let Some(trace_path) = &opts.trace_out {
        replace_file(trace_path, &trace_buf)?;
        artifacts.insert(
            "trace".into(),
            json!({
                "path": trace_path.display().to_string(),
                "bytes": trace_buf.len(),
                "lines": trace_lines,
            }),
        );
    }

    if opts.hash_only {
        let mut out = Map::new();
        out.insert("ok".into(), json!(all_ok));
        if let Some(code) = failure_code {
            out.insert("code".into(), json!(code));
        }
        out.insert(
            "scenario".into(),
            json!(scenario.path.display().to_string()),
        );
        out.insert("name".into(), json!(scenario.name));
        out.insert("seed".into(), json!(seed));
        out.insert("ticks".into(), json!(ticks));
        out.insert("tick_hz".into(), json!(sim.tick_hz()));
        out.insert("hash".into(), json!(hash));
        return Ok(ScenarioReport {
            ok: all_ok,
            json: Value::Object(out),
        });
    }

    let printed = if !opts.print_paths.is_empty() {
        Some(print_paths(&sim, &opts.print_paths)?)
    } else {
        None
    };

    let systems_report = sim.systems();
    let write_costs_report = sim.write_costs(false)?;

    let mut out = Map::new();
    out.insert("ok".into(), json!(all_ok));
    if let Some(code) = failure_code {
        out.insert("code".into(), json!(code));
    }
    out.insert(
        "scenario".into(),
        json!(scenario.path.display().to_string()),
    );
    out.insert("name".into(), json!(scenario.name));
    out.insert("seed".into(), json!(seed));
    out.insert("ticks".into(), json!(ticks));
    out.insert("tick_hz".into(), json!(sim.tick_hz()));
    out.insert("elapsed_s".into(), json!(elapsed_s));
    out.insert("entities".into(), json!(sim.world.live_entities()));
    out.insert("hash".into(), json!(hash));
    out.insert("wall_ms".into(), json!(wall_ms));
    out.insert("ticks_per_s".into(), json!(ticks_per_s));
    out.insert("systems".into(), systems_report);
    if write_costs_report
        .as_array()
        .is_some_and(|arr| !arr.is_empty())
    {
        out.insert("write_costs".into(), write_costs_report);
    }
    if !det_reports.is_empty() {
        out.insert("detectors".into(), Value::Array(det_reports));
    }
    if !exp_reports.is_empty() {
        out.insert("expects".into(), Value::Array(exp_reports));
    }
    if !inv_reports.is_empty() {
        out.insert("invariants".into(), Value::Array(inv_reports));
    }
    if !assert_reports.is_empty() {
        out.insert("assertions".into(), Value::Array(assert_reports));
    }
    if let Some(d) = determinism_report {
        out.insert("determinism".into(), d);
    }
    if let Some(p) = printed {
        out.insert("printed".into(), p);
    }
    if capture_samples {
        out.insert("samples".into(), Value::Array(samples));
    }
    if opts.collect_events {
        out.insert("events".into(), Value::Array(collected_events));
        out.insert("events_total".into(), json!(events_total));
        if events_truncated {
            out.insert("events_truncated".into(), json!(true));
        }
    }
    if !artifacts.is_empty() {
        out.insert("artifacts".into(), Value::Object(artifacts));
    }
    Ok(ScenarioReport {
        ok: all_ok,
        json: Value::Object(out),
    })
}

fn run_determinism_suite(
    app: &App,
    scenario: &LoadedScenario,
    seed: u64,
    extra_sets: &[(String, Value)],
    det: &DeterminismSpec,
) -> Result<(bool, Value), Error> {
    validate_determinism_spec(det, &scenario.path)?;
    let mut at: Vec<u64> = det.at.clone();
    at.sort_unstable();
    at.dedup();
    let last = *at.last().expect("validated non-empty");
    let at_set: BTreeSet<u64> = at.iter().copied().collect();

    let combos: Vec<(bool, u32)> = {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for &p in &det.parallel {
            for &r in &det.rates {
                if seen.insert((p, r)) {
                    out.push((p, r));
                }
            }
        }
        out
    };

    let make_cfg = |run_seed: u64, parallel: bool| -> Config {
        let mut set_map: BTreeMap<String, Value> = scenario.sets.iter().cloned().collect();
        for (k, v) in extra_sets {
            set_map.insert(k.clone(), v.clone());
        }
        Config {
            seed: run_seed,
            overrides: scenario.schedule.clone(),
            parallel,
            sets: set_map.into_iter().collect(),
            inputs: scenario.input.inputs.clone(),
            commands: scenario.input.commands.clone(),
        }
    };

    let run_combo = |parallel: bool, rate: u32| -> Result<(Vec<(u64, String)>, Sim), Error> {
        let mut sim = app.build_with_scene(&make_cfg(seed, parallel), scenario.scene.as_ref())?;
        let mut sampled: Vec<(u64, String)> = Vec::with_capacity(at.len());
        let mut hash_err: Option<Error> = None;
        if at_set.contains(&0) {
            sampled.push((0, sim.hash()?));
        }
        drive_at(&mut sim, last, f64::from(rate), &mut |s| {
            let t = s.tick();
            if at_set.contains(&t) && hash_err.is_none() {
                match s.hash() {
                    Ok(h) => sampled.push((t, h)),
                    Err(e) => hash_err = Some(e),
                }
            }
        })?;
        if let Some(e) = hash_err {
            return Err(e);
        }
        Ok((sampled, sim))
    };

    struct DetRun {
        label: String,
        parallel: bool,
        rate: u32,
        hashes: Vec<(u64, String)>,
    }

    let mut runs: Vec<DetRun> = Vec::with_capacity(combos.len());
    let mut ref_sim: Option<Sim> = None;
    for &(parallel, rate) in &combos {
        let (hashes, sim) = run_combo(parallel, rate)?;
        let label = format!("{rate}hz{}", if parallel { "_parallel" } else { "" });
        if ref_sim.is_none() {
            ref_sim = Some(sim);
        }
        runs.push(DetRun {
            label,
            parallel,
            rate,
            hashes,
        });
    }
    let ref_sim = ref_sim.expect("at least 2 combos");
    let ref_hash = ref_sim.hash()?;

    let distinct: BTreeSet<&Vec<(u64, String)>> = runs.iter().map(|r| &r.hashes).collect();
    let matrix_ok = distinct.len() == 1;
    let mut matrix_detail = Map::new();
    for r in &runs {
        matrix_detail.insert(
            r.label.clone(),
            json!(
                r.hashes
                    .iter()
                    .map(|(t, h)| json!([t, h]))
                    .collect::<Vec<_>>()
            ),
        );
    }
    if !matrix_ok {
        let bad = runs.iter().find(|r| r.hashes != runs[0].hashes).unwrap();
        let div_tick = bad
            .hashes
            .iter()
            .zip(&runs[0].hashes)
            .find(|(a, b)| a != b)
            .map_or(last, |((t, _), _)| *t);
        let mut sim_a =
            app.build_with_scene(&make_cfg(seed, bad.parallel), scenario.scene.as_ref())?;
        drive_at(&mut sim_a, div_tick, f64::from(bad.rate), &mut |_| {})?;
        let mut sim_b =
            app.build_with_scene(&make_cfg(seed, runs[0].parallel), scenario.scene.as_ref())?;
        drive_at(&mut sim_b, div_tick, f64::from(runs[0].rate), &mut |_| {})?;
        let diff = sim_a.diff(&sim_b)?;
        matrix_detail.insert(
            "divergence".into(),
            json!({
                "runs": [bad.label, runs[0].label],
                "tick": div_tick,
                "diff": diff,
            }),
        );
    }

    let mut checks = vec![json!({
        "name": "sim.determinism",
        "pass": matrix_ok,
        "distinct_trajectories": distinct.len(),
        "detail": Value::Object(matrix_detail),
    })];
    let mut all_ok = matrix_ok;

    if det.replay {
        let rec = ref_sim.record();
        rec.check_app(app)?;
        let rec_script = rec.script();
        let mut set_map: BTreeMap<String, Value> = scenario.sets.iter().cloned().collect();
        for (k, v) in extra_sets {
            set_map.insert(k.clone(), v.clone());
        }
        let mut replayed = app.build_with_scene(
            &Config {
                seed: rec.seed,
                overrides: scenario.schedule.clone(),
                parallel: false,
                sets: set_map.into_iter().collect(),
                inputs: rec_script.inputs,
                commands: rec_script.commands,
            },
            scenario.scene.as_ref(),
        )?;
        replayed.steps(last)?;
        let rep_hash = replayed.hash()?;
        let pass = rep_hash == ref_hash;
        if !pass {
            all_ok = false;
        }
        let mut detail = json!({
            "entries": rec.entries.len(),
            "hash": rep_hash,
            "want": ref_hash,
        });
        if !pass {
            detail["diff"] = replayed.diff(&ref_sim)?.unwrap_or(Value::Null);
        }
        checks.push(json!({
            "name": "sim.replay",
            "pass": pass,
            "detail": detail,
        }));
    }

    if det.snapshot {
        let mid = last / 2;
        let mut src = app.build_with_scene(&make_cfg(seed, false), scenario.scene.as_ref())?;
        src.steps(mid)?;
        let mid_hash = src.hash()?;
        let snap_bytes = src.try_snapshot()?;

        // Restore into a sim initialized with a DIFFERENT seed (and no scene) to prove full overwrite.
        let mut dst = app.build(&make_cfg(seed.wrapping_add(1), false))?;
        dst.restore(&snap_bytes)?;
        let restored_mid_hash = dst.hash()?;
        let mid_match = restored_mid_hash == mid_hash && dst.diff(&src)?.is_none();

        dst.steps(last - mid)?;
        let end_hash = dst.hash()?;
        let pass = mid_match && end_hash == ref_hash;
        if !pass {
            all_ok = false;
        }
        let mut detail = json!({
            "mid_tick": mid,
            "snapshot_bytes": snap_bytes.len(),
            "mid_match": mid_match,
            "hash": end_hash,
            "want": ref_hash,
        });
        if !pass {
            detail["diff"] = dst.diff(&ref_sim)?.unwrap_or(Value::Null);
        }
        checks.push(json!({
            "name": "sim.snapshot",
            "pass": pass,
            "detail": detail,
        }));
    }

    Ok((
        all_ok,
        json!({
            "pass": all_ok,
            "checks": checks,
        }),
    ))
}
