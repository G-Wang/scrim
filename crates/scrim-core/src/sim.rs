//! Application builder ([`App`]), plugin registry ([`Plugin`], [`Method`],
//! [`Assertion`]), and deterministic fixed-step simulation runtime ([`Sim`]).
//!
//! Multiple [`Sim`] instances may be constructed from one [`App`] across any
//! number of threads; they share zero mutable global or thread-local state.

use crate::commands::{Command, CommandKind, CommandState};
use crate::core_types::Time;
use crate::ctx::Ctx;
use crate::events::{EventCursor, MAX_EVENT_TIME_S, Sent, Tail};
use crate::reflect::{Field, Reflect};
use crate::schedule::{
    OrderEdge, Overrides, Resolved, ScheduleFile, SystemDecl, SystemFn, resolve,
};
use crate::time::{StopWatch, Timing};
use crate::world::{Entity, Kind, LoadFn, SaveFn, World, validate_scoped_name};
use crate::{Error, Value};
use scrim_math::hash::Fnv1a64;
use scrim_math::rng::Rng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Threshold (in encoded bytes) at which a reflected resource written every
/// tick emits a `W-BIG-REFLECTED-WRITE` diagnostic in [`Sim::write_costs`].
pub const BIG_RESOURCE_BYTES: usize = 16 * 1024;

/// Per-tick range-check cost threshold (in ms) triggering `W-BIG-REFLECTED-WRITE`.
pub const WRITE_CHECK_MS: f64 = 0.05;

type StoreRegistrar = Box<dyn Fn(&mut World, f32) -> Result<(), Error> + Send + Sync>;

/// Modular simulation feature unit registering stores, actions, commands,
/// systems, schedules, control methods, and assertions onto an [`App`].
pub struct Plugin {
    pub name: &'static str,
    pub doc: &'static str,
    pub build: fn(&mut App),
    pub methods: &'static [Method],
    pub assertions: &'static [Assertion],
}

/// Control-protocol method contributed by a [`Plugin`] (`<plugin>::<name>`).
pub struct Method {
    pub name: &'static str,
    pub params: &'static str,
    pub doc: &'static str,
    pub f: fn(&mut Sim, &Value) -> Result<Value, Error>,
}

/// Scenario assertion contributed by a [`Plugin`] (`<plugin>::<name>`).
pub struct Assertion {
    pub name: &'static str,
    pub params: &'static str,
    pub doc: &'static str,
    pub f: fn(&Sim, &Value) -> Result<Value, Error>,
}

/// Recorded scalar input change: before `tick` executes, `action` becomes `value`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputEvent {
    pub tick: u64,
    pub action: String,
    pub value: f32,
}

/// Build configuration for constructing a [`Sim`] from an [`App`].
#[derive(Clone, Debug, Default)]
pub struct Config {
    pub seed: u64,
    pub overrides: Overrides,
    /// Enables deterministic scoped multi-threading inside `Ctx::par_each_mut`.
    pub parallel: bool,
    /// `path = value` overrides: resource paths apply before startup systems;
    /// component/action paths apply after startup systems.
    pub sets: Vec<(String, Value)>,
    /// Scripted scalar inputs applied at their scheduled ticks and logged.
    pub inputs: Vec<InputEvent>,
    /// Scripted typed commands applied at their scheduled ticks and logged.
    pub commands: Vec<Command>,
}

/// Application blueprint holding registered types, plugins, actions, commands,
/// systems, and TOML schedules.
pub struct App {
    registrars: Vec<StoreRegistrar>,
    plugins: Vec<&'static Plugin>,
    systems: Vec<SystemDecl>,
    schedule: ScheduleFile,
    /// `(name, doc, is_delta)`.
    pub(crate) actions: Vec<(String, &'static str, bool)>,
    pub(crate) commands: Vec<CommandKind>,
    pub(crate) building: &'static str,
    pub(crate) faults: Vec<String>,
    /// Fixed simulation steps per second (default: `120`).
    pub tick_hz: u32,
}

impl Default for App {
    /// Creates an [`App`] pre-populated with core types (`Time`, `Transform`,
    /// `Parent`, `GlobalTransform`, `AttachToBone`, `BoneOffset`, `Name`,
    /// `Mesh`) and the `core::transforms` system at `120 Hz`.
    fn default() -> Self {
        let mut app = Self {
            registrars: Vec::new(),
            plugins: Vec::new(),
            systems: Vec::new(),
            schedule: ScheduleFile::default(),
            actions: Vec::new(),
            commands: Vec::new(),
            building: "the app",
            faults: Vec::new(),
            tick_hz: 120,
        };
        crate::core_types::register(&mut app);
        app
    }
}

impl App {
    /// Creates a new [`App`] with core types and `core::transforms` registered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `plugin` idempotently (a second call with the same plugin name is a no-op).
    pub fn plugin(&mut self, plugin: &'static Plugin) -> &mut Self {
        if self.plugins.iter().all(|q| q.name != plugin.name) {
            self.plugins.push(plugin);
            let outer = std::mem::replace(&mut self.building, plugin.name);
            (plugin.build)(self);
            self.building = outer;
        }
        self
    }

    /// Registered plugins in registration order.
    #[inline]
    pub fn plugins(&self) -> &[&'static Plugin] {
        &self.plugins
    }

    /// Looks up a plugin control method by canonical `"<plugin>::<method>"` name.
    pub fn method(&self, full: &str) -> Option<&'static Method> {
        let (plugin_name, method_name) = full.rsplit_once("::")?;
        self.plugins
            .iter()
            .find(|p| p.name == plugin_name)?
            .methods
            .iter()
            .find(|m| m.name == method_name)
    }

    /// Looks up a plugin assertion by `"<plugin>::<name>"` or unambiguous bare name.
    pub fn assertion(&self, full: &str) -> Option<&'static Assertion> {
        if let Some((p, m)) = full.rsplit_once("::") {
            let found = self
                .plugins
                .iter()
                .find(|q| q.name == p)
                .and_then(|q| q.assertions.iter().find(|a| a.name == m || a.name == full));
            if found.is_some() {
                return found;
            }
        }
        let matches_local = |q: &Plugin, a: &Assertion| {
            a.name == full
                || a.name
                    .strip_prefix(q.name)
                    .and_then(|r| r.strip_prefix("::"))
                    == Some(full)
        };
        let mut hits = self
            .plugins
            .iter()
            .flat_map(|q| q.assertions.iter().filter(move |a| matches_local(q, a)));
        match (hits.next(), hits.next()) {
            (Some(a), None) => Some(a),
            _ => None,
        }
    }

    /// Registers component type `T` in the global store namespace.
    pub fn component<T: Reflect>(&mut self) -> &mut Self {
        self.registrars
            .push(Box::new(|w, _| w.register_component::<T>().map(|_| ())));
        self
    }

    /// Registers component type `T` under `namespace` (e.g. `"combat::health"`).
    pub fn component_in<T: Reflect>(&mut self, namespace: &str) -> &mut Self {
        let ns = namespace.to_string();
        self.registrars.push(Box::new(move |w, _| {
            w.register_component_in::<T>(&ns).map(|_| ())
        }));
        self
    }

    /// Registers resource type `T` with initial `value` in the global store namespace.
    pub fn resource<T: Reflect>(&mut self, value: T) -> &mut Self {
        self.registrars.push(Box::new(move |w, _| {
            w.register_resource(value.clone()).map(|_| ())
        }));
        self
    }

    /// Registers resource type `T` with initial `value` under `namespace`.
    pub fn resource_in<T: Reflect>(&mut self, namespace: &str, value: T) -> &mut Self {
        let ns = namespace.to_string();
        self.registrars.push(Box::new(move |w, _| {
            w.register_resource_in(&ns, value.clone()).map(|_| ())
        }));
        self
    }

    /// Registers event type `T` in the global store namespace.
    pub fn event<T: Reflect>(&mut self) -> &mut Self {
        self.registrars
            .push(Box::new(|w, _| w.register_event::<T>().map(|_| ())));
        self
    }

    /// Registers event type `T` under `namespace`.
    pub fn event_in<T: Reflect>(&mut self, namespace: &str) -> &mut Self {
        let ns = namespace.to_string();
        self.registrars.push(Box::new(move |w, _| {
            w.register_event_in::<T>(&ns).map(|_| ())
        }));
        self
    }

    /// Registers an opaque store initialized per built world with the resolved
    /// fixed step `dt = 1.0 / tick_hz`.
    pub fn opaque<T: Send + 'static>(
        &mut self,
        name: &str,
        init: impl Fn(f32) -> T + Send + Sync + 'static,
        save: impl Fn(&T) -> Vec<u8> + Send + Sync + 'static,
        load: impl Fn(&[u8], f32) -> Result<T, Error> + Send + Sync + 'static,
    ) -> &mut Self {
        let name = name.to_string();
        let save: SaveFn<T> = Arc::new(save);
        let load = Arc::new(load);
        self.registrars.push(Box::new(move |w, dt| {
            let load_cb = Arc::clone(&load);
            let wrapped_load: LoadFn<T> = Arc::new(move |bytes: &[u8]| load_cb(bytes, dt));
            w.register_opaque(&name, init(dt), Arc::clone(&save), wrapped_load)
                .map(|_| ())
        }));
        self
    }

    /// Registers a scalar level input action (read via `Ctx::action` / `pressed` / `released`).
    pub fn action(&mut self, name: &str, doc: &'static str) -> &mut Self {
        self.register_action(name, doc, false)
    }

    /// Registers a scalar delta input action (accumulated via `Sim::input_add`, reset after each tick).
    pub fn action_delta(&mut self, name: &str, doc: &'static str) -> &mut Self {
        self.register_action(name, doc, true)
    }

    fn register_action(&mut self, name: &str, doc: &'static str, delta: bool) -> &mut Self {
        if let Err(e) = validate_scoped_name(name, "action name") {
            self.faults.push(e.message);
            return self;
        }
        if self.actions.iter().any(|(existing, _, _)| existing == name) {
            self.faults.push(format!(
                "input action `{name}` is registered twice (second registration by {})",
                self.building
            ));
            return self;
        }
        self.actions.push((name.to_string(), doc, delta));
        self
    }

    /// Registers a simulation system under a unique `::`-scoped name (`"plugin::step"`).
    ///
    /// Duplicate or invalid names are collected as build-time `E-SCHEDULE` faults.
    pub fn system(&mut self, name: &str, f: SystemFn) -> &mut SystemDecl {
        if let Err(e) = validate_scoped_name(name, "system name") {
            self.faults.push(e.message);
        } else if self.systems.iter().any(|s| s.name == name) {
            self.faults.push(format!(
                "system `{name}` is registered twice (second registration by {})",
                self.building
            ));
        }
        self.systems.push(SystemDecl {
            name: name.to_string(),
            doc: "",
            f,
            reads: Vec::new(),
            writes: Vec::new(),
            optional_reads: Vec::new(),
            optional_writes: Vec::new(),
            optional_emits: Vec::new(),
            spawns: false,
            auto_schedule: false,
        });
        self.systems.last_mut().expect("just pushed system")
    }

    /// Appends a TOML schedule fragment (`startup = [...]`, `[[tick]]`, `[[order]]`) to this app.
    pub fn schedule(&mut self, toml_text: &str) -> Result<&mut Self, Error> {
        let fragment: ScheduleFile = toml::from_str(toml_text)
            .map_err(|e| Error::schedule(format!("schedule TOML: {e}")))?;
        self.schedule.startup.extend(fragment.startup);
        self.schedule.tick.extend(fragment.tick);
        self.schedule.order.extend(fragment.order);
        Ok(self)
    }

    /// Declares a tick ordering edge requiring `first` to execute before `then`.
    ///
    /// Equivalent to adding `[[order]]` (`first = "..."`, `then = "..."`) via
    /// [`Self::schedule`]; validated when building or describing the schedule.
    pub fn order_tick(&mut self, first: &str, then: &str) -> &mut Self {
        self.schedule.order.push(OrderEdge {
            first: first.to_string(),
            then: then.to_string(),
        });
        self
    }

    /// Constructs a fresh [`World`] containing all registered stores (zero entities).
    pub fn world(&self) -> Result<World, Error> {
        if self.tick_hz == 0 {
            return Err(Error::schedule(
                "App::tick_hz must be > 0 (default is 120 Hz)",
            ));
        }
        let dt = 1.0_f32 / (self.tick_hz as f32);
        let mut world = World::new();
        for reg in &self.registrars {
            reg(&mut world, dt)?;
        }
        Ok(world)
    }

    /// Validates all registrations, schedule DAG constraints, scripted inputs/commands,
    /// applies initial sets, and runs startup systems to produce a ready [`Sim`].
    pub fn build(&self, cfg: &Config) -> Result<Sim, Error> {
        self.build_with_scene(cfg, None)
    }

    /// Like [`App::build`], optionally loading a pre-parsed [`crate::scene::ResolvedScene`]
    /// with deterministic precedence:
    /// `app defaults -> scene [resources] -> early resource cfg.sets -> scene entities -> startup systems -> late component cfg.sets`.
    pub fn build_with_scene(
        &self,
        cfg: &Config,
        scene: Option<&crate::scene::ResolvedScene>,
    ) -> Result<Sim, Error> {
        if self.tick_hz == 0 {
            return Err(Error::schedule(
                "App::tick_hz must be > 0 (default is 120 Hz)",
            ));
        }
        if let Some(fault) = self.faults.first() {
            return Err(Error::schedule(fault.clone()));
        }
        for e in &cfg.inputs {
            if self.actions.iter().all(|(name, _, _)| name != &e.action) {
                let known: Vec<&str> = self.actions.iter().map(|(n, _, _)| n.as_str()).collect();
                return Err(Error::path(format!(
                    "scripted input at tick {}: no input action `{}`; registered actions: {known:?}",
                    e.tick, e.action
                )));
            }
            if !e.value.is_finite() {
                return Err(Error::path(format!(
                    "scripted input `{}` at tick {} has non-finite value {}",
                    e.action, e.tick, e.value
                )));
            }
        }

        let world = self.world()?;
        let resolved = resolve(&self.schedule, &cfg.overrides, &self.systems, &world)?;
        let threads = if cfg.parallel {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            1
        };

        let mut script = cfg.inputs.clone();
        // Stable sort preserves insertion order for inputs on the same tick.
        script.sort_by_key(|e| e.tick);

        let mut states: Vec<SysState> = resolved
            .tick
            .iter()
            .map(|&i| SysState::new(cfg.seed, &self.systems[i].name, &self.systems[i].name))
            .collect();
        states.extend(resolved.startup.iter().map(|&i| {
            let name = &self.systems[i].name;
            let stream = format!("\0startup::{name}");
            SysState::new(cfg.seed, name, &stream)
        }));

        let cmds = CommandState::new(self.commands.clone(), cfg.commands.clone())?;

        let mut sim = Sim {
            world,
            systems: self.systems.clone(),
            states,
            run_counter: 0,
            resolved,
            tick: 0,
            dt: 1.0 / f64::from(self.tick_hz),
            acc: 0.0,
            actions: BTreeMap::new(),
            known_actions: self.actions.iter().map(|(n, _, _)| n.clone()).collect(),
            delta_actions: self
                .actions
                .iter()
                .filter(|(_, _, is_delta)| *is_delta)
                .map(|(n, _, _)| n.clone())
                .collect(),
            edges: BTreeMap::new(),
            script,
            applied: 0,
            log: Vec::new(),
            seed: cfg.seed,
            threads,
            watches: Vec::new(),
            derived: BTreeMap::new(),
            restores: 0,
            cmds,
            range_checks: true,
            lead: 1,
            tick_hz: self.tick_hz,
            history: crate::snapshot::HistoryDigestState::new(cfg.seed, self.tick_hz),
        };

        // Pass 0: validate scene atomically against the initial world before applying any sets.
        let validated_scene = match scene {
            Some(sc) => Some(crate::scene::validate_scene(sc, &sim.world)?),
            None => None,
        };

        // Partition `cfg.sets`: resource overrides apply before startup systems;
        // component/action/other overrides apply after startup systems spawn entities.
        let is_resource_path = |path: &str| {
            let head = path.split(['.', '[']).next().unwrap_or("");
            sim.world
                .index_by_name(head)
                .is_some_and(|i| sim.world.info()[i].kind == Kind::Resource)
        };
        let (early, late): (Vec<_>, Vec<_>) =
            cfg.sets.iter().partition(|(p, _)| is_resource_path(p));

        let resources_applied = match &validated_scene {
            Some(plan) => crate::scene::apply_validated_resources(plan, &mut sim.world)?,
            None => 0,
        };
        for (p, v) in early {
            sim.set(p, v)?;
        }
        if let Some(plan) = &validated_scene {
            crate::scene::spawn_validated_entities(plan, &mut sim.world, resources_applied)?;
        }
        for k in 0..sim.resolved.startup.len() {
            sim.run_startup(k)?;
        }
        sim.world.set_now_all(sim.run_counter + 1);
        for (p, v) in late {
            sim.set(p, v)?;
        }
        Ok(sim)
    }

    /// Emits complete machine-readable schema JSON for coding-agent inspection:
    /// `tick_hz`, `components`, `resources`, `events`, `opaque`, `actions`,
    /// `commands`, `systems`, and resolved `schedule`.
    pub fn describe(&self, ov: &Overrides) -> Result<Value, Error> {
        if let Some(fault) = self.faults.first() {
            return Err(Error::schedule(fault.clone()));
        }
        let world = self.world()?;
        let by_kind = |k: Kind| -> Result<Vec<Value>, Error> {
            world
                .info()
                .iter()
                .filter(|i| i.kind == k)
                .map(|i| {
                    let mut d = i.describe();
                    if k == Kind::Resource {
                        d["value"] = world.get(&i.name)?;
                    }
                    Ok(d)
                })
                .collect()
        };
        let systems: Vec<Value> = self
            .systems
            .iter()
            .map(|s| {
                let resolve_names = |list: &[(std::any::TypeId, String)]| {
                    list.iter()
                        .map(|(tid, fallback)| {
                            world.index_of(*tid).map_or_else(
                                || fallback.clone(),
                                |idx| world.info()[idx].name.clone(),
                            )
                        })
                        .collect::<Vec<_>>()
                };
                let mut reads = resolve_names(&s.reads);
                for (tid, _) in &s.optional_reads {
                    if let Some(idx) = world.index_of(*tid)
                        && world.info()[idx].kind != Kind::Opaque
                    {
                        let name = &world.info()[idx].name;
                        if !reads.iter().any(|existing| existing == name) {
                            reads.push(name.clone());
                        }
                    }
                }
                let mut writes = resolve_names(&s.writes);
                for (tid, _) in &s.optional_writes {
                    if let Some(idx) = world.index_of(*tid)
                        && world.info()[idx].kind != Kind::Opaque
                    {
                        let name = &world.info()[idx].name;
                        if !writes.iter().any(|existing| existing == name) {
                            writes.push(name.clone());
                        }
                    }
                }
                for (tid, _) in &s.optional_emits {
                    if let Some(idx) = world.index_of(*tid)
                        && world.info()[idx].kind == Kind::Event
                    {
                        let name = &world.info()[idx].name;
                        if !writes.iter().any(|existing| existing == name) {
                            writes.push(name.clone());
                        }
                    }
                }
                json!({
                    "name": s.name,
                    "doc": s.doc,
                    "reads": reads,
                    "writes": writes,
                    "spawns": s.spawns,
                    "auto_schedule": s.auto_schedule,
                })
            })
            .collect();
        let resolved = resolve(&self.schedule, ov, &self.systems, &world)?;
        let actions: Vec<Value> = self
            .actions
            .iter()
            .map(|(name, doc, delta)| {
                json!({
                    "name": name,
                    "doc": doc,
                    "kind": if *delta { "delta" } else { "level" },
                })
            })
            .collect();
        let commands = CommandState::new(self.commands.clone(), Vec::new())?.describe();
        Ok(json!({
            "tick_hz": self.tick_hz,
            "components": by_kind(Kind::Component)?,
            "resources": by_kind(Kind::Resource)?,
            "events": by_kind(Kind::Event)?,
            "opaque": by_kind(Kind::Opaque)?,
            "actions": actions,
            "commands": commands,
            "systems": systems,
            "schedule": schedule_json(&resolved, &self.systems, &world),
        }))
    }
}

fn schedule_json(r: &Resolved, systems: &[SystemDecl], world: &World) -> Value {
    let names = |list: &[usize]| -> Vec<String> {
        list.iter().map(|&s| world.info()[s].name.clone()).collect()
    };
    let tick: Vec<Value> = r
        .tick
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let mut entry = json!({
                "name": systems[i].name,
                "after": r.after[k],
                "reads": names(&r.access[k].reads),
                "writes": names(&r.access[k].writes),
                "spawns": systems[i].spawns,
            });
            if r.substeps[k] > 1 {
                entry["substeps"] = json!(r.substeps[k]);
            }
            entry
        })
        .collect();
    let startup: Vec<&str> = r
        .startup
        .iter()
        .map(|&i| systems[i].name.as_str())
        .collect();
    json!({
        "startup": startup,
        "tick": tick,
        "disabled": r.disabled,
    })
}

struct Watch {
    path: String,
    from_tick: u64,
    values: Vec<Value>,
}

/// Per-system deterministic runtime state (RNG stream, event cursors, last run ID)
/// plus unhashed wall-clock telemetry.
#[derive(Clone)]
pub(crate) struct SysState {
    pub(crate) name: String,
    pub(crate) rng: Rng,
    pub(crate) cursors: BTreeMap<usize, u64>,
    pub(crate) last_run: u64,
    pub(crate) ms: Timing,
    pub(crate) runs: u64,
    pub(crate) check_ms: Vec<f64>,
}

impl SysState {
    fn new(seed: u64, name: &str, stream_key: &str) -> Self {
        Self {
            name: name.to_string(),
            rng: Rng::stream(seed, stream_key),
            cursors: BTreeMap::new(),
            last_run: 0,
            ms: Timing::default(),
            runs: 0,
            check_ms: Vec::new(),
        }
    }

    pub(crate) fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_str(&self.name);
        for word in self.rng.state() {
            h.write_u64(word);
        }
        h.write_u64(self.cursors.len() as u64);
        for (&store_idx, &seq) in &self.cursors {
            h.write_u64(store_idx as u64);
            h.write_u64(seq);
        }
        h.write_u64(self.last_run);
    }
}

/// Running deterministic simulation instance built from an [`App`].
pub struct Sim {
    pub world: World,
    pub(crate) systems: Vec<SystemDecl>,
    pub(crate) resolved: Resolved,
    /// Per-system state ordered as `tick` systems followed by `startup` systems.
    pub(crate) states: Vec<SysState>,
    pub(crate) run_counter: u64,
    pub(crate) tick: u64,
    pub(crate) dt: f64,
    /// Unsimulated render-frame time accumulator (presentation-only, unhashed).
    pub(crate) acc: f64,
    pub(crate) actions: BTreeMap<String, f32>,
    pub(crate) known_actions: Vec<String>,
    delta_actions: Vec<String>,
    pub(crate) edges: BTreeMap<String, (u32, u32)>,
    pub(crate) script: Vec<InputEvent>,
    pub(crate) applied: usize,
    pub(crate) log: Vec<InputEvent>,
    pub(crate) seed: u64,
    pub(crate) threads: usize,
    watches: Vec<Watch>,
    pub(crate) derived: BTreeMap<String, Vec<(Entity, f32)>>,
    pub(crate) restores: u64,
    pub(crate) cmds: CommandState,
    range_checks: bool,
    /// `1`: last step was outright (`step`/`steps`); `2`: `advance` took over
    /// without yet ticking; `0`: driven by `advance`.
    pub(crate) lead: u8,
    pub(crate) tick_hz: u32,
    /// Incremental `< self.tick` history-digest cache and prefix boundaries (unhashed).
    pub(crate) history: crate::snapshot::HistoryDigestState,
}

impl std::fmt::Debug for Sim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sim")
            .field("tick", &self.tick)
            .field("seed", &self.seed)
            .field("tick_hz", &self.tick_hz)
            .field("systems", &self.resolved.tick.len())
            .finish()
    }
}

impl Sim {
    /// Completed tick count.
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Derived telemetry values emitted via `Ctx::derive` during the most recent tick.
    #[inline]
    pub fn derived(&self) -> &BTreeMap<String, Vec<(Entity, f32)>> {
        &self.derived
    }

    /// Root deterministic seed configured at build time.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Fixed simulation step rate in Hz.
    #[inline]
    pub fn tick_hz(&self) -> u32 {
        self.tick_hz
    }

    /// Number of snapshot restores applied to this simulation (presentation-only).
    #[inline]
    pub fn restores(&self) -> u64 {
        self.restores
    }

    /// Enables or disables post-system declared-range verification (enabled by default).
    #[inline]
    pub fn set_range_checks(&mut self, enabled: bool) {
        self.range_checks = enabled;
    }

    /// Cumulative scaled game seconds elapsed (`Time::elapsed`).
    ///
    /// # Panics
    /// Panics if the core [`Time`] resource is missing or mutably borrowed.
    /// Prefer [`Self::try_elapsed`] for fallible access.
    #[inline]
    pub fn elapsed(&self) -> f64 {
        self.world.resource::<Time>().elapsed
    }

    /// Fallible accessor for cumulative scaled game seconds elapsed (`Time::elapsed`).
    #[inline]
    pub fn try_elapsed(&self) -> Result<f64, Error> {
        Ok(self.world.try_resource::<Time>()?.elapsed)
    }

    /// Unscaled fixed step in seconds (`1.0 / tick_hz`).
    #[inline]
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// Active worker thread budget for `Ctx::par_each_mut`.
    #[inline]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Registered input action names in registration order.
    #[inline]
    pub fn action_names(&self) -> &[String] {
        &self.known_actions
    }

    /// Complete scalar input log (scripted and live) in submission order.
    #[inline]
    pub fn input_log(&self) -> &[InputEvent] {
        &self.log
    }

    /// Current scalar value of action `name` (`0.0` if unset).
    #[inline]
    pub fn action(&self, name: &str) -> f32 {
        self.actions.get(name).copied().unwrap_or(0.0)
    }

    /// Returns `true` iff `name` is registered as a delta action (`App::action_delta`).
    #[inline]
    pub fn is_delta(&self, name: &str) -> bool {
        self.delta_actions.iter().any(|a| a == name)
    }

    /// Creates a presentation [`EventCursor<T>`] starting `tail` back.
    pub fn event_cursor<T: Reflect>(&self, tail: Tail) -> Result<EventCursor<T>, Error> {
        let elapsed = self.try_elapsed()?;
        self.world
            .event_cursor::<T>(tail, self.tick, elapsed, self.tick_hz, self.restores)
    }

    /// Drains all events of `T` emitted since `cursor`'s last read.
    pub fn events_since<T: Reflect>(
        &self,
        cursor: &mut EventCursor<T>,
    ) -> Result<Vec<Sent<T>>, Error> {
        let elapsed = self.try_elapsed()?;
        self.world
            .events_since(cursor, elapsed, self.tick_hz, self.restores)
    }

    /// Consecutive cursor-churn count for event store `T`.
    pub fn cursor_churn<T: Reflect>(&self) -> Result<u32, Error> {
        self.world.cursor_churn::<T>()
    }

    /// Canonical 64-bit hash of the **entire** deterministic simulation state
    /// (`tick`, `seed`, `run_counter`, `tick_hz`, `world`, every system's
    /// RNG/cursors/`last_run`, active action levels/edges, and pending
    /// commands), strictly excluding wall-clock timings, presentation
    /// cursors/tails, `acc`, `lead`, `restores`, `watches`, `derived`, and
    /// `threads`.
    ///
    /// Guarantees `a.hash()? == b.hash()?` iff `a.diff(&b)?.is_none()`.
    pub fn state_hash(&self) -> Result<u64, Error> {
        let mut h = Fnv1a64::new();
        h.write_u64(self.tick);
        h.write_u64(self.seed);
        h.write_u64(self.run_counter);
        h.write_u32(self.tick_hz);
        self.world.try_hash_into(&mut h)?;
        h.write_u64(self.states.len() as u64);
        for st in &self.states {
            st.hash_into(&mut h);
        }
        h.write_u64(self.actions.len() as u64);
        for (name, &val) in &self.actions {
            h.write_str(name);
            h.write_f32(val);
        }
        h.write_u64(self.edges.len() as u64);
        for (name, &(up, down)) in &self.edges {
            h.write_str(name);
            h.write_u32(up);
            h.write_u32(down);
        }
        self.cmds.hash_pending(&mut h)?;
        Ok(h.finish())
    }

    fn run_startup(&mut self, k: usize) -> Result<(), Error> {
        let tick_count = self.resolved.tick.len();
        self.run_counter = self.run_counter.saturating_add(1);
        let run = self.run_counter;
        for &w in &self.resolved.startup_access[k].writes {
            self.world.set_now(w, run);
        }
        let sys = &self.systems[self.resolved.startup[k]];
        let st = &mut self.states[tick_count + k];
        let mut ctx = Ctx {
            world: &self.world,
            name: &sys.name,
            access: &self.resolved.startup_access[k],
            rng: &mut st.rng,
            cursors: &mut st.cursors,
            actions: &self.actions,
            edges: &self.edges,
            cmd_kinds: &self.cmds.kinds,
            cmd_queue: &self.cmds.queue,
            cmd_limits: self.cmds.decode_limits,
            commands: Vec::new(),
            tick: self.tick,
            fixed_dt: self.dt,
            dt: self.dt,
            game_time: 0.0,
            sub: (0, 1),
            last_run: st.last_run,
            seed: self.seed,
            threads: self.threads,
            may_spawn: true,
            derived: Vec::new(),
        };
        (sys.f)(&mut ctx).map_err(|e| in_system(e, &sys.name, self.tick))?;
        let deferred = std::mem::take(&mut ctx.commands);
        for cmd in deferred {
            cmd(&mut self.world).map_err(|e| in_system(e, &sys.name, self.tick))?;
        }
        if self.range_checks {
            for &w in &self.resolved.startup_access[k].writes {
                if let Some(bad) = self.world.store_out_of_range(w, run)? {
                    return Err(in_system(
                        Error::range(format!("wrote {bad} (violates declared range in reflect!)")),
                        &sys.name,
                        self.tick,
                    ));
                }
            }
        }
        st.last_run = run;
        Ok(())
    }

    fn run_tick_system(
        &mut self,
        k: usize,
        game_dt: f64,
        game_time: f64,
        sub: (u32, u32),
    ) -> Result<f64, Error> {
        self.run_counter = self.run_counter.saturating_add(1);
        let run = self.run_counter;
        for &w in &self.resolved.access[k].writes {
            self.world.set_now(w, run);
        }
        let sys = &self.systems[self.resolved.tick[k]];
        let st = &mut self.states[k];
        let t0 = StopWatch::start();
        let mut ctx = Ctx {
            world: &self.world,
            name: &sys.name,
            access: &self.resolved.access[k],
            rng: &mut st.rng,
            cursors: &mut st.cursors,
            actions: &self.actions,
            edges: &self.edges,
            cmd_kinds: &self.cmds.kinds,
            cmd_queue: &self.cmds.queue,
            cmd_limits: self.cmds.decode_limits,
            commands: Vec::new(),
            tick: self.tick,
            fixed_dt: self.dt / f64::from(sub.1),
            dt: game_dt,
            game_time,
            sub,
            last_run: st.last_run,
            seed: self.seed,
            threads: self.threads,
            may_spawn: sys.spawns,
            derived: Vec::new(),
        };
        (sys.f)(&mut ctx).map_err(|e| in_system(e, &sys.name, self.tick))?;
        let derived = std::mem::take(&mut ctx.derived);
        let deferred = std::mem::take(&mut ctx.commands);
        for cmd in deferred {
            cmd(&mut self.world).map_err(|e| in_system(e, &sys.name, self.tick))?;
        }
        let ms = t0.elapsed_ms();

        let mut check_deltas = Vec::new();
        if self.range_checks {
            let writes = &self.resolved.access[k].writes;
            check_deltas.reserve(writes.len());
            for &w in writes {
                let c0 = StopWatch::start();
                let bad = self.world.store_out_of_range(w, run)?;
                check_deltas.push(c0.elapsed_ms());
                if let Some(bad) = bad {
                    return Err(in_system(
                        Error::range(format!("wrote {bad} (violates declared range in reflect!)")),
                        &sys.name,
                        self.tick,
                    ));
                }
            }
        }

        // Commit derived telemetry and per-system counters only after all fallible
        // steps (system body, deferred commands, range checks) succeed.
        if sub.0 + 1 == sub.1 {
            for (name, e, v) in derived {
                self.derived.entry(name).or_default().push((e, v));
            }
        }
        st.last_run = run;
        st.runs = st.runs.saturating_add(1);
        if !check_deltas.is_empty() {
            st.check_ms.resize(check_deltas.len(), 0.0);
            for (slot, delta) in st.check_ms.iter_mut().zip(check_deltas) {
                *slot += delta;
            }
        }
        Ok(ms)
    }

    /// Sets registered input action `action` to `value`, updating edge counters
    /// (`> 0.5` rising / `<= 0.5` falling) and recording into [`Self::input_log`].
    pub fn input(&mut self, action: &str, value: f32) -> Result<(), Error> {
        if !self.known_actions.iter().any(|a| a == action) {
            return Err(Error::path(format!(
                "no input action `{action}`; registered actions: {:?}",
                self.known_actions
            )));
        }
        if !value.is_finite() {
            return Err(Error::path(format!(
                "input action `{action}` requires a finite value, got {value}"
            )));
        }
        let value = if value == 0.0 { 0.0 } else { value };
        let old = if value == 0.0 {
            self.actions.remove(action).unwrap_or(0.0)
        } else {
            self.actions
                .insert(action.to_string(), value)
                .unwrap_or(0.0)
        };
        let up = old <= 0.5 && value > 0.5;
        let down = old > 0.5 && value <= 0.5;
        if up || down {
            let entry = self.edges.entry(action.to_string()).or_default();
            entry.0 = entry.0.saturating_add(u32::from(up));
            entry.1 = entry.1.saturating_add(u32::from(down));
        }
        self.log.push(InputEvent {
            tick: self.tick,
            action: action.to_string(),
            value,
        });
        Ok(())
    }

    /// Accumulates `delta` onto a registered delta action (`App::action_delta`).
    pub fn input_add(&mut self, action: &str, delta: f32) -> Result<(), Error> {
        if !self.delta_actions.iter().any(|a| a == action) {
            return Err(Error::path(format!(
                "`{action}` is not a delta action (`App::action_delta`); delta actions: {:?}",
                self.delta_actions
            )));
        }
        if !delta.is_finite() {
            return Err(Error::path(format!(
                "delta action `{action}` requires a finite increment, got {delta}"
            )));
        }
        let next = self.action(action) + delta;
        if !next.is_finite() {
            return Err(Error::path(format!(
                "delta action `{action}` overflowed to non-finite value {next}"
            )));
        }
        self.input(action, next)
    }

    /// Executes one fixed simulation tick outright (emptying the render-frame
    /// accumulator so [`Self::alpha`] reports `1.0`).
    ///
    /// On a system error, execution stops immediately, `tick` and `Time.elapsed`
    /// do not advance, and this tick's scripted commands rewind cleanly.
    pub fn step(&mut self) -> Result<(), Error> {
        self.acc = 0.0;
        self.lead = 1;
        self.tick_once()
    }

    /// Executes `n` fixed simulation ticks outright.
    pub fn steps(&mut self, n: u64) -> Result<(), Error> {
        for _ in 0..n {
            self.step()?;
        }
        Ok(())
    }

    fn tick_once(&mut self) -> Result<(), Error> {
        let input_mark = self
            .script
            .get(self.applied)
            .is_some_and(|e| e.tick <= self.tick)
            .then(|| {
                (
                    self.applied,
                    self.log.len(),
                    self.actions.clone(),
                    self.edges.clone(),
                )
            });
        let cmd_mark = self.cmds.mark();

        let step_res = (|| -> Result<(), Error> {
            while let Some(ev) = self
                .script
                .get(self.applied)
                .filter(|e| e.tick <= self.tick)
                .cloned()
            {
                self.applied += 1;
                self.input(&ev.action, ev.value)?;
            }
            self.cmds.due(self.tick)?;
            self.run_tick()
        })();

        if step_res.is_err() {
            if let Some((applied, log_len, actions, edges)) = input_mark {
                self.applied = applied;
                self.log.truncate(log_len);
                self.actions = actions;
                self.edges = edges;
            }
            self.cmds.rewind(cmd_mark);
        }
        step_res
    }

    fn run_tick(&mut self) -> Result<(), Error> {
        let (scale, paused, elapsed) = {
            let t = self.world.try_resource::<Time>()?;
            (f64::from(t.scale), t.paused, t.elapsed)
        };
        if !scale.is_finite() || scale < 0.0 {
            return Err(Error::determinism(format!(
                "time.scale must be finite and >= 0.0, got {scale}"
            )));
        }
        let scale = if scale == 0.0 { 0.0 } else { scale };
        if !elapsed.is_finite() || !(0.0..=MAX_EVENT_TIME_S).contains(&elapsed) {
            return Err(Error::determinism(format!(
                "time.elapsed must be finite and in [0.0, {MAX_EVENT_TIME_S}], got {elapsed}"
            )));
        }

        self.world.new_tick(self.tick, elapsed);
        self.derived.clear();

        let game_dt = if paused { 0.0 } else { self.dt * scale };
        let next_elapsed = elapsed + game_dt;
        if !next_elapsed.is_finite() || next_elapsed > MAX_EVENT_TIME_S {
            return Err(Error::determinism(format!(
                "time.elapsed overflowed safe simulation time bound ({next_elapsed})"
            )));
        }

        for k in 0..self.resolved.tick.len() {
            let n = self.resolved.substeps[k];
            let h = game_dt / f64::from(n);
            let mut total_ms = 0.0;
            for i in 0..n {
                total_ms += self.run_tick_system(k, h, elapsed + h * f64::from(i), (i, n))?;
            }
            self.states[k].ms.add(total_ms);
        }

        self.world.try_resource_mut::<Time>()?.elapsed = next_elapsed;
        self.world.set_now_all(self.run_counter.saturating_add(1));

        // Clear per-tick input queues, edge counts, and delta accumulators.
        self.cmds.queue.clear();
        self.edges.clear();
        for delta_name in &self.delta_actions {
            self.actions.remove(delta_name);
        }
        let prev_tick = self.tick;
        self.tick = self.tick.saturating_add(1);
        if self.tick > prev_tick {
            self.history.advance_tick(&self.log, self.cmds.log.len());
        }

        if !self.watches.is_empty() {
            let sampled: Vec<Value> = self
                .watches
                .iter()
                .map(|w| self.get(&w.path).unwrap_or(Value::Null))
                .collect();
            for (watch, val) in self.watches.iter_mut().zip(sampled) {
                watch.values.push(val);
            }
        }
        Ok(())
    }

    /// Advances simulation by `seconds` of render-frame time, running every
    /// whole fixed tick that fits up to `until` and invoking `each` after each
    /// completed tick.
    pub fn advance(
        &mut self,
        seconds: f64,
        until: u64,
        each: &mut dyn FnMut(&Sim),
    ) -> Result<u32, Error> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(Error::path(format!(
                "Sim::advance requires finite seconds >= 0.0, got {seconds}"
            )));
        }
        if self.lead == 1 {
            self.acc = 0.0;
            self.lead = 2;
        }
        let next_acc = self.acc + seconds;
        if !next_acc.is_finite() {
            return Err(Error::path(format!(
                "Sim::advance accumulator overflowed ({next_acc})"
            )));
        }
        self.acc = next_acc;
        let mut ran = 0u32;
        while self.acc + 1e-9 >= self.dt && self.tick < until {
            self.tick_once()?;
            self.acc -= self.dt;
            self.lead = 0;
            each(self);
            ran = ran.saturating_add(1);
        }
        Ok(ran)
    }

    /// Reads a reflected world path, or virtual paths `"tick"`, `"seed"`, and `"action.<name>"`.
    pub fn get(&self, path: &str) -> Result<Value, Error> {
        match path {
            "tick" => Ok(json!(self.tick)),
            "seed" => Ok(json!(self.seed)),
            _ => match path.strip_prefix("action.") {
                Some(a) => {
                    if !self.known_actions.iter().any(|k| k == a) {
                        return Err(Error::path(format!(
                            "no input action `{a}`; registered actions: {:?}",
                            self.known_actions
                        )));
                    }
                    Ok(json!(self.action(a)))
                }
                None => self.world.get(path),
            },
        }
    }

    /// Mutates a reflected world path or `"action.<name>"` (logged); rejects read-only
    /// `"tick"` and `"seed"`.
    pub fn set(&mut self, path: &str, v: &Value) -> Result<(), Error> {
        match path.strip_prefix("action.") {
            Some(a) => {
                if !self.known_actions.iter().any(|k| k == a) {
                    return Err(Error::path(format!(
                        "no input action `{a}`; registered actions: {:?}",
                        self.known_actions
                    )));
                }
                self.input(a, f32::from_json(v)?)
            }
            None if path == "tick" || path == "seed" => Err(Error::path(format!(
                "`{path}` is read-only (restore a snapshot instead)"
            ))),
            None => self.world.set(path, v),
        }
    }

    /// Events emitted during the most recently completed tick as `(store_name, json)`.
    ///
    /// When `kinds` is non-empty, filters to stores whose canonical name (or
    /// short name, or `<k>_event` suffix) matches an entry in `kinds`.
    pub fn events_sent(&self, kinds: &[String]) -> Result<Vec<(String, Value)>, Error> {
        let Some(prev_tick) = self.tick.checked_sub(1) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for (i, info) in self
            .world
            .info()
            .iter()
            .enumerate()
            .filter(|(_, info)| info.kind == Kind::Event)
        {
            let wanted = kinds.is_empty()
                || kinds.iter().any(|k| {
                    *k == info.name
                        || *k == info.short_name
                        || format!("{k}_event") == info.name
                        || format!("{k}_event") == info.short_name
                });
            if wanted {
                for val in self.world.try_events_sent(i, prev_tick)? {
                    out.push((info.name.clone(), val));
                }
            }
        }
        Ok(out)
    }

    /// Returns all reflected components attached to `e`, keyed by canonical store name.
    pub fn entity_json(&self, e: Entity) -> Result<serde_json::Map<String, Value>, Error> {
        let mut out = serde_json::Map::new();
        for (i, info) in self
            .world
            .info()
            .iter()
            .enumerate()
            .filter(|(_, info)| info.kind == Kind::Component)
        {
            if self.world.try_has(i, e)? {
                let path = format!("{}[{}]", info.name, e.index);
                out.insert(info.name.clone(), self.world.get(&path)?);
            }
        }
        Ok(out)
    }

    /// Queries entities possessing every component store listed in `with` (using
    /// deterministic `BTreeSet` intersections; zero `HashSet`).
    pub fn query(&self, with: &[String], limit: usize) -> Result<Value, Error> {
        if with.is_empty() {
            return Err(Error::path("query requires at least one component name"));
        }
        let stores: Vec<usize> = with
            .iter()
            .map(|name| match self.world.index_by_name(name) {
                Some(i) if self.world.info()[i].kind == Kind::Component => Ok(i),
                _ => Err(Error::path(format!(
                    "`{name}` is not a registered component"
                ))),
            })
            .collect::<Result<_, _>>()?;
        let first = stores[0];
        let others: Vec<BTreeSet<Entity>> = stores[1..]
            .iter()
            .map(|&s| {
                self.world
                    .try_entities_of(s)
                    .map(|v| v.into_iter().collect())
            })
            .collect::<Result<_, _>>()?;

        let mut rows = Vec::new();
        let mut total = 0usize;
        for e in self.world.try_entities_of(first)? {
            if others.iter().all(|set| set.contains(&e)) {
                total += 1;
                if rows.len() < limit {
                    let mut comps = serde_json::Map::new();
                    for name in with {
                        let path = format!("{name}[{}]", e.index);
                        comps.insert(name.clone(), self.world.get(&path)?);
                    }
                    rows.push(json!({
                        "entity": [e.index, e.generation],
                        "components": comps,
                    }));
                }
            }
        }
        Ok(json!({
            "count": total,
            "entities": rows,
        }))
    }

    /// Registers a per-tick recorder watch on reflected or virtual `path`
    /// (`"tick"`, `"seed"`, `"action.<name>"`, or any world path), returning its watch ID.
    pub fn watch(&mut self, path: &str) -> Result<usize, Error> {
        self.get(path)?;
        self.watches.push(Watch {
            path: path.to_string(),
            from_tick: self.tick.saturating_add(1),
            values: Vec::new(),
        });
        Ok(self.watches.len() - 1)
    }

    /// Returns recorded values for watch `id`: `{path, from_tick, values}`.
    pub fn recording(&self, id: usize) -> Result<Value, Error> {
        let w = self
            .watches
            .get(id)
            .ok_or_else(|| Error::path(format!("no watch {id}")))?;
        Ok(json!({
            "path": w.path,
            "from_tick": w.from_tick,
            "values": w.values,
        }))
    }

    /// Wall-clock timing telemetry per tick system in resolved schedule order.
    /// On bare WebAssembly durations are zero (clock unavailable).
    pub fn systems(&self) -> Value {
        let rows: Vec<Value> = self
            .resolved
            .tick
            .iter()
            .zip(self.states.iter().map(|s| &s.ms))
            .map(|(&idx, timing)| {
                json!({
                    "name": self.systems[idx].name,
                    "last_ms": timing.last_ms,
                    "mean_ms": timing.mean_ms(),
                    "p95_ms": timing.quantile_ms(0.95),
                    "ticks": timing.n,
                })
            })
            .collect();
        Value::Array(rows)
    }

    /// Diagnostic report flagging large reflected resources written frequently
    /// (`W-BIG-REFLECTED-WRITE`), suggesting opaque stores where appropriate.
    /// On `wasm32-unknown-unknown` range checks still run, but report zero ms.
    pub fn write_costs(&self, include_all: bool) -> Result<Value, Error> {
        let ticks = self.tick.max(1) as f64;
        let mut by_store: BTreeMap<usize, (u64, f64, Vec<&str>)> = BTreeMap::new();
        for (k, st) in self
            .states
            .iter()
            .enumerate()
            .take(self.resolved.tick.len())
        {
            for (j, &w) in self.resolved.access[k].writes.iter().enumerate() {
                if self.world.info()[w].kind != Kind::Resource || st.runs == 0 {
                    continue;
                }
                let entry = by_store.entry(w).or_default();
                entry.0 = entry.0.saturating_add(st.runs);
                entry.1 += st.check_ms.get(j).copied().unwrap_or(0.0);
                entry.2.push(&st.name);
            }
        }
        let mut rows = Vec::new();
        for (w, (runs, check_total_ms, writers)) in by_store {
            let bytes = self.world.try_store_encoded_len(w)?.unwrap_or(0);
            let per_tick = (runs as f64) / ticks;
            let check_ms = check_total_ms / ticks;
            let big =
                (bytes >= BIG_RESOURCE_BYTES && per_tick >= 1.0) || check_ms >= WRITE_CHECK_MS;
            let name = &self.world.info()[w].name;
            let mut row = json!({
                "resource": name,
                "bytes": bytes,
                "writes_per_tick": per_tick,
                "systems": writers,
                "range_check_ms_per_tick": check_ms,
            });
            if big {
                row["warning"] = json!(format!(
                    "W-BIG-REFLECTED-WRITE: `{name}` is {bytes} bytes of reflected state written {per_tick:.1} times/tick by {}: consider moving large mutable tables into an opaque store (`App::opaque`)",
                    writers.join(", ")
                ));
            }
            if include_all || big {
                rows.push(row);
            }
        }
        Ok(Value::Array(rows))
    }

    /// Resolved schedule JSON (`startup`, `tick`, `disabled`).
    pub fn schedule(&self) -> Value {
        schedule_json(&self.resolved, &self.systems, &self.world)
    }
}

/// Drives `sim` up to tick `until` using render frames at `rate_hz` frames per
/// second, invoking `on_tick` after each simulated fixed tick.
///
/// The resulting simulation state at tick `until` is bit-identical to
/// `sim.steps(until)` for any positive finite `rate_hz` whose frame step can
/// make finite accumulator progress (at most `1_000_000` frames per simulation
/// tick).
pub fn drive_at(
    sim: &mut Sim,
    until: u64,
    rate_hz: f64,
    on_tick: &mut dyn FnMut(&Sim),
) -> Result<(), Error> {
    if !rate_hz.is_finite() || rate_hz <= 0.0 {
        return Err(Error::path(format!(
            "drive_at requires finite rate_hz > 0.0, got {rate_hz}"
        )));
    }
    let frame_s = 1.0 / rate_hz;
    if !frame_s.is_finite() || frame_s <= 0.0 {
        return Err(Error::path(format!(
            "drive_at: rate_hz={rate_hz} yields non-positive or non-finite frame step {frame_s}"
        )));
    }
    if (sim.dt + frame_s) <= sim.dt || (sim.dt / frame_s) > 1_000_000.0 {
        return Err(Error::path(format!(
            "drive_at: rate_hz={rate_hz} exceeds 1_000_000 frames per simulation tick ({} Hz)",
            sim.tick_hz()
        )));
    }
    while sim.tick() < until {
        let prev_tick = sim.tick();
        let prev_acc = sim.acc;
        sim.advance(frame_s, until, on_tick)?;
        if sim.tick() == prev_tick && sim.acc <= prev_acc {
            return Err(Error::path(format!(
                "drive_at: rate_hz={rate_hz} (frame_s={frame_s}) underflowed accumulator precision"
            )));
        }
    }
    Ok(())
}

fn in_system(err: Error, system_name: &str, tick: u64) -> Error {
    err.with_prefix(format!("system `{system_name}` at tick {tick}"))
}
