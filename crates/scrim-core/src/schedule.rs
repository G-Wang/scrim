//! Declarative TOML schedules, scenario overrides, and conflict-checked DAG
//! resolution.
//!
//! Systems are registered in Rust with explicit data and structural access
//! (`.reads::<T>()`, `.writes::<T>()`, `.emits::<T>()`,
//! `.reads_if_registered::<T>()`, `.writes_if_registered::<T>()`,
//! `.emits_if_registered::<T>()`, `.reads_opaque::<T>()`,
//! `.writes_opaque::<T>()`, `.spawns()`), while execution order is declared in
//! TOML (`startup = [...]`, `[[tick]] name, after, before, substeps`, and
//! `[[order]] first, then` for already-scheduled systems).
//!
//! # Conflict Rules (Determinism Guarantee)
//! Every pair of live tick systems `(A, B)` must have a direct or transitive
//! ordering edge (`after`/`before`/`[[order]]`) whenever **either**:
//! 1. **Data conflict:** both touch the same store and at least one writes it; or
//! 2. **Structural conflict:** either system declares `.spawns()` (since
//!    `despawn` mutates every component store and any zero-store system can call
//!    `Ctx::is_alive`).
//!
//! Unordered conflicting pairs are rejected at build time with a prescriptive
//! `E-SCHEDULE` naming both systems and recommending `[[order]]` /
//! `App::order_tick` (or `[[schedule.order]]` / `[[sim.schedule.order]]`, or
//! `after = [...]` on a system's own `[[tick]]` entry). Startup systems run
//! sequentially in their declared list order.

use crate::Error;
use crate::ctx::Ctx;
use crate::reflect::{Reflect, snake_case};
use crate::world::World;
use serde::Deserialize;
use std::any::TypeId;
use std::collections::BTreeMap;

/// Signature of a simulation system function.
pub type SystemFn = fn(&mut Ctx<'_>) -> Result<(), Error>;

/// Maximum sub-step runs per tick allowed for a single tick system.
pub const MAX_SUBSTEPS: u32 = 64;

/// A registered simulation system with its declared data and structural access.
#[derive(Clone)]
pub struct SystemDecl {
    pub name: String,
    pub doc: &'static str,
    pub f: SystemFn,
    pub(crate) reads: Vec<(TypeId, String)>,
    pub(crate) writes: Vec<(TypeId, String)>,
    pub(crate) optional_reads: Vec<(TypeId, String)>,
    pub(crate) optional_writes: Vec<(TypeId, String)>,
    pub(crate) optional_emits: Vec<(TypeId, String)>,
    pub(crate) spawns: bool,
    pub(crate) auto_schedule: bool,
}

impl SystemDecl {
    /// Declares that this system may spawn or despawn entities.
    ///
    /// A tick system with `.spawns()` must be ordered relative to **every**
    /// other live tick system in the schedule. Explicit `.writes::<T>()`
    /// declarations are still required for components it inserts or mutates.
    pub fn spawns(&mut self) -> &mut Self {
        self.spawns = true;
        self
    }

    /// Automatically appends this system at the end of any non-empty live
    /// startup or tick schedule if not explicitly listed, disabled, or replaced,
    /// inserting `after` edges for every conflicting live tick system (including
    /// `.spawns()`).
    pub fn auto_schedule(&mut self) -> &mut Self {
        self.auto_schedule = true;
        self
    }

    /// Attaches a human/agent-readable documentation summary for `describe()`.
    pub fn doc(&mut self, doc: &'static str) -> &mut Self {
        self.doc = doc;
        self
    }

    /// Declares read access to reflected component column, resource, or event store `T`.
    pub fn reads<T: Reflect>(&mut self) -> &mut Self {
        self.reads
            .push((TypeId::of::<T>(), snake_case(T::type_name())));
        self
    }

    /// Declares write access to reflected component column, resource, or event store `T`.
    pub fn writes<T: Reflect>(&mut self) -> &mut Self {
        self.writes
            .push((TypeId::of::<T>(), snake_case(T::type_name())));
        self
    }

    /// Alias for [`Self::writes`] expressing that this system emits event type `T`.
    pub fn emits<T: Reflect>(&mut self) -> &mut Self {
        self.writes::<T>()
    }

    /// Declares conditional read access to reflected store `T` (component column,
    /// resource, or event) whenever `T` is registered in the built [`World`].
    ///
    /// When `T` is not registered, this declaration has zero effect on store layout,
    /// `describe()` output, conflict edges, snapshots, or `Sim::hash()`. When `T` is
    /// registered as a component, resource, or event, it participates identically to
    /// [`Self::reads`] in DAG conflict validation, `auto_schedule` edge insertion,
    /// `describe()` (deduplicated if also declared via [`Self::reads`]), and runtime
    /// [`Ctx::can_read`] / `Ctx` read checks. Fails loudly with `E-SCHEDULE` if `T` is
    /// registered as a [`crate::Kind::Opaque`] store (use [`Self::reads_opaque`]
    /// instead). This `Kind::Opaque` rejection is checked during schedule resolution for
    /// live (enabled, scheduled) systems; disabled or unscheduled systems are skipped by
    /// `resolve()`.
    pub fn reads_if_registered<T: Reflect>(&mut self) -> &mut Self {
        self.optional_reads
            .push((TypeId::of::<T>(), snake_case(T::type_name())));
        self
    }

    /// Declares conditional write access to reflected store `T` (component column,
    /// resource, or event) whenever `T` is registered in the built [`World`].
    ///
    /// When `T` is not registered, this declaration has zero effect on store layout,
    /// `describe()` output, conflict edges, snapshots, or `Sim::hash()`. When `T` is
    /// registered as a component, resource, or event, it participates identically to
    /// [`Self::writes`] in DAG conflict validation, `auto_schedule` edge insertion,
    /// `describe()` (deduplicated if also declared via [`Self::writes`] or
    /// [`Self::emits`]), and runtime [`Ctx::can_write`] / [`Ctx::can_read`] / `Ctx`
    /// write checks (write access implies read access). Fails loudly with `E-SCHEDULE`
    /// if `T` is registered as a [`crate::Kind::Opaque`] store (use
    /// [`Self::writes_opaque`] instead). This `Kind::Opaque` rejection is checked during
    /// schedule resolution for live (enabled, scheduled) systems; disabled or unscheduled
    /// systems are skipped by `resolve()`. For optional event emission that must also
    /// reject components and resources, prefer [`Self::emits_if_registered`].
    pub fn writes_if_registered<T: Reflect>(&mut self) -> &mut Self {
        self.optional_writes
            .push((TypeId::of::<T>(), snake_case(T::type_name())));
        self
    }

    /// Declares conditional event emit access to `T` whenever event store `T` is registered
    /// in the built [`World`].
    ///
    /// When `T` is not registered, this declaration has zero effect on store layout,
    /// `describe()` output, conflict edges, snapshots, or `Sim::hash()`. When `T` is
    /// registered as an event store, it participates identically to [`Self::emits`] in DAG
    /// conflict validation, `auto_schedule` edge insertion, `describe()`, and runtime
    /// [`Ctx::can_emit`] / [`Ctx::send`] checks (and fails loudly with `E-SCHEDULE` if `T`
    /// was registered as a component or resource instead of an event).
    pub fn emits_if_registered<T: Reflect>(&mut self) -> &mut Self {
        self.optional_emits
            .push((TypeId::of::<T>(), snake_case(T::type_name())));
        self
    }

    /// Declares read access to an opaque store registered via `App::opaque`.
    pub fn reads_opaque<T: 'static>(&mut self) -> &mut Self {
        self.reads
            .push((TypeId::of::<T>(), std::any::type_name::<T>().to_string()));
        self
    }

    /// Declares write access to an opaque store registered via `App::opaque`.
    pub fn writes_opaque<T: 'static>(&mut self) -> &mut Self {
        self.writes
            .push((TypeId::of::<T>(), std::any::type_name::<T>().to_string()));
        self
    }
}

/// One `[[tick]]` entry in a schedule TOML file.
#[derive(Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub name: String,
    #[serde(default)]
    pub after: Vec<String>,
    #[serde(default)]
    pub before: Vec<String>,
    /// Runs of this system per fixed tick (`1..=MAX_SUBSTEPS`), each over `dt / substeps`.
    #[serde(default)]
    pub substeps: Option<u32>,
}

/// One `[[order]]` edge requiring `first` to execute before `then` in the tick schedule.
#[derive(Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OrderEdge {
    pub first: String,
    pub then: String,
}

/// Parsed schedule file (`startup = [...]`, `[[tick]]`, and `[[order]]`).
#[derive(Deserialize, Clone, Debug, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ScheduleFile {
    #[serde(default)]
    pub startup: Vec<String>,
    #[serde(default)]
    pub tick: Vec<Entry>,
    #[serde(default)]
    pub order: Vec<OrderEdge>,
}

/// Scenario-level schedule overrides (`disable`, `replace`, `add`, `substeps`, `order`).
#[derive(Deserialize, Clone, Debug, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Overrides {
    #[serde(default)]
    pub disable: Vec<String>,
    /// Maps `old_name = "new_name"`; the replacement inherits the slot and all edges.
    /// Chained or cyclic replacements (`a -> b, b -> c`) are rejected with `E-SCHEDULE`.
    #[serde(default)]
    pub replace: BTreeMap<String, String>,
    #[serde(default)]
    pub add: Vec<Entry>,
    /// Maps `system_name = substeps` (`1..=MAX_SUBSTEPS`) for tick entries (accepts
    /// pre-replace or post-replace names).
    #[serde(default)]
    pub substeps: BTreeMap<String, u32>,
    /// Additional tick ordering edges (`[[schedule.order]]` / `[[sim.schedule.order]]`).
    #[serde(default)]
    pub order: Vec<OrderEdge>,
}

/// Resolved store indices a single system is permitted to read and write.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Access {
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
}

impl Access {
    /// Returns the first conflicting store `(store_idx, writer_side)` (`0 = a`, `1 = b`)
    /// where both systems touch `store_idx` and at least one writes it.
    fn conflict(a: &Access, b: &Access) -> Option<(usize, usize)> {
        let touches = |x: &Access, s: usize| x.reads.contains(&s) || x.writes.contains(&s);
        a.writes
            .iter()
            .find(|s| touches(b, **s))
            .map(|s| (*s, 0))
            .or_else(|| b.writes.iter().find(|s| touches(a, **s)).map(|s| (*s, 1)))
    }
}

/// Resolved, validated execution plan for startup and tick systems.
#[derive(Clone, Debug, Default)]
pub struct Resolved {
    /// Indices into `App::systems` run once at build in exact list order.
    pub startup: Vec<usize>,
    /// Indices into `App::systems` run every fixed tick in deterministic topological order.
    pub tick: Vec<usize>,
    /// Resolved store permissions aligned 1-to-1 with [`Self::tick`].
    pub access: Vec<Access>,
    /// Resolved store permissions aligned 1-to-1 with [`Self::startup`].
    pub startup_access: Vec<Access>,
    /// Canonical names of disabled schedule entries.
    pub disabled: Vec<String>,
    /// Direct predecessor names for each entry in [`Self::tick`] (for `describe()`).
    pub after: Vec<Vec<String>>,
    /// Sub-step count per entry in [`Self::tick`] (`1..=MAX_SUBSTEPS`).
    pub substeps: Vec<u32>,
}

fn resolve_access(d: &SystemDecl, world: &World) -> Result<Access, Error> {
    let mut reads = Vec::new();
    for (tid, label) in &d.reads {
        let idx = world.index_of(*tid).ok_or_else(|| {
            Error::schedule(format!(
                "`{}` declares read of `{label}`, which is not registered in this world",
                d.name
            ))
        })?;
        if !reads.contains(&idx) {
            reads.push(idx);
        }
    }
    for (tid, _label) in &d.optional_reads {
        if let Some(idx) = world.index_of(*tid) {
            let info = &world.info()[idx];
            if info.kind == crate::world::Kind::Opaque {
                return Err(Error::schedule(format!(
                    "`{}` declares optional read of `{}`, which is registered as an opaque store; use `.reads_opaque()` instead",
                    d.name, info.name
                )));
            }
            if !reads.contains(&idx) {
                reads.push(idx);
            }
        }
    }
    let mut writes = Vec::new();
    for (tid, label) in &d.writes {
        let idx = world.index_of(*tid).ok_or_else(|| {
            Error::schedule(format!(
                "`{}` declares write of `{label}`, which is not registered in this world",
                d.name
            ))
        })?;
        if !writes.contains(&idx) {
            writes.push(idx);
        }
    }
    for (tid, _label) in &d.optional_writes {
        if let Some(idx) = world.index_of(*tid) {
            let info = &world.info()[idx];
            if info.kind == crate::world::Kind::Opaque {
                return Err(Error::schedule(format!(
                    "`{}` declares optional write of `{}`, which is registered as an opaque store; use `.writes_opaque()` instead",
                    d.name, info.name
                )));
            }
            if !writes.contains(&idx) {
                writes.push(idx);
            }
        }
    }
    for (tid, _label) in &d.optional_emits {
        if let Some(idx) = world.index_of(*tid) {
            let info = &world.info()[idx];
            if info.kind != crate::world::Kind::Event {
                return Err(Error::schedule(format!(
                    "`{}` declares optional emit of `{}`, which is registered as a {}, not an event",
                    d.name,
                    info.name,
                    info.kind.name()
                )));
            }
            if !writes.contains(&idx) {
                writes.push(idx);
            }
        }
    }
    Ok(Access { reads, writes })
}

/// Applies `ov` to `file` and validates registration, DAG acyclicity, data
/// conflicts, structural `.spawns()` conflicts, and sub-step bounds.
pub fn resolve(
    file: &ScheduleFile,
    ov: &Overrides,
    systems: &[SystemDecl],
    world: &World,
) -> Result<Resolved, Error> {
    let find = |name: &str| {
        systems.iter().position(|s| s.name == name).ok_or_else(|| {
            let names: Vec<&str> = systems.iter().map(|s| s.name.as_str()).collect();
            Error::schedule(format!("no system `{name}`; registered: {names:?}"))
        })
    };

    // Reject chained or cyclic replacements (`a -> b, b -> c` or `a -> b, b -> a`).
    for (old, new) in &ov.replace {
        if ov.replace.contains_key(new) {
            return Err(Error::schedule(format!(
                "chained or cyclic `replace` override: `{old}` -> `{new}` where `{new}` is also replaced"
            )));
        }
    }

    let mut entries: Vec<Entry> = file.tick.iter().chain(&ov.add).cloned().collect();
    let slot = |entries: &[Entry], name: &str| entries.iter().position(|e| e.name == name);

    // Every disable/replace key must exist in the base + added schedule.
    for name in ov.disable.iter().chain(ov.replace.keys()) {
        if slot(&entries, name).is_none() && !file.startup.contains(name) {
            return Err(Error::schedule(format!(
                "override names `{name}`, which is not in the schedule"
            )));
        }
    }

    // Apply replacements: edges naming the old system automatically redirect to its replacement.
    let rename = |n: &String| ov.replace.get(n).cloned().unwrap_or_else(|| n.clone());
    let mut disabled = Vec::new();
    for raw in &ov.disable {
        let renamed = rename(raw);
        if !disabled.contains(&renamed) {
            disabled.push(renamed);
        }
    }
    for e in &mut entries {
        e.name = rename(&e.name);
        e.after = e.after.iter().map(rename).collect();
        e.before = e.before.iter().map(rename).collect();
    }

    // Auto-scheduled systems append to any schedule that still has live tick
    // systems (matching startup behavior), skipping systems already listed,
    // disabled, or replaced via `ov.replace`.
    let has_live_tick = entries.iter().any(|e| !disabled.contains(&e.name));
    if has_live_tick {
        let is_registered_reflected = |tid: &TypeId| {
            world
                .index_of(*tid)
                .is_some_and(|idx| world.info()[idx].kind != crate::world::Kind::Opaque)
        };
        let is_registered_event = |tid: &TypeId| {
            world
                .index_of(*tid)
                .is_some_and(|idx| world.info()[idx].kind == crate::world::Kind::Event)
        };
        let has_effective_read = |sys: &SystemDecl, tid: &TypeId| {
            sys.reads.iter().any(|(rt, _)| rt == tid)
                || sys
                    .optional_reads
                    .iter()
                    .any(|(rt, _)| rt == tid && is_registered_reflected(rt))
        };
        let has_effective_write = |sys: &SystemDecl, tid: &TypeId| {
            sys.writes.iter().any(|(wt, _)| wt == tid)
                || sys
                    .optional_writes
                    .iter()
                    .any(|(wt, _)| wt == tid && is_registered_reflected(wt))
                || sys
                    .optional_emits
                    .iter()
                    .any(|(wt, _)| wt == tid && is_registered_event(wt))
        };
        for s in systems.iter().filter(|s| s.auto_schedule) {
            if slot(&entries, &s.name).is_some()
                || disabled.contains(&s.name)
                || ov.replace.contains_key(&s.name)
            {
                continue;
            }
            let after: Vec<String> = entries
                .iter()
                .filter(|e| !disabled.contains(&e.name))
                .filter(|e| {
                    systems.iter().find(|d| d.name == e.name).is_some_and(|d| {
                        s.spawns
                            || d.spawns
                            || s.reads
                                .iter()
                                .chain(
                                    s.optional_reads
                                        .iter()
                                        .filter(|(rt, _)| is_registered_reflected(rt)),
                                )
                                .any(|(t, _)| has_effective_write(d, t))
                            || s.writes
                                .iter()
                                .chain(
                                    s.optional_writes
                                        .iter()
                                        .filter(|(wt, _)| is_registered_reflected(wt)),
                                )
                                .chain(
                                    s.optional_emits
                                        .iter()
                                        .filter(|(wt, _)| is_registered_event(wt)),
                                )
                                .any(|(t, _)| has_effective_read(d, t) || has_effective_write(d, t))
                    })
                })
                .map(|e| e.name.clone())
                .collect();
            entries.push(Entry {
                name: s.name.clone(),
                after,
                before: Vec::new(),
                substeps: None,
            });
        }
    }

    // Validate `ov.substeps` after rename & auto-schedule (accepting either
    // pre-replace or post-replace names), checking bounds even on disabled
    // entries and detecting conflicting pre/post overrides.
    let mut substeps_by_target: BTreeMap<String, u32> = BTreeMap::new();
    for (k, &v) in &ov.substeps {
        if !(1..=MAX_SUBSTEPS).contains(&v) {
            return Err(Error::schedule(format!(
                "`{k}` asks for substeps = {v}: allowed range is 1..={MAX_SUBSTEPS}"
            )));
        }
        let target = rename(k);
        if slot(&entries, &target).is_none() {
            if file.startup.iter().any(|s| rename(s) == target) {
                return Err(Error::schedule(format!(
                    "substeps override names startup-only system `{k}` (substeps apply only to `[[tick]]` systems)"
                )));
            }
            return Err(Error::schedule(format!(
                "substeps override names `{k}`, which is not in the tick schedule"
            )));
        }
        if let Some(prev) = substeps_by_target.insert(target.clone(), v)
            && prev != v
        {
            return Err(Error::schedule(format!(
                "conflicting substeps overrides for `{target}` ({prev} vs {v})"
            )));
        }
    }

    let n = entries.len();
    for (i, e) in entries.iter().enumerate() {
        if slot(&entries[..i], &e.name).is_some() {
            return Err(Error::schedule(format!(
                "`{}` is in the tick schedule twice",
                e.name
            )));
        }
        if let Some(k) = e.substeps
            && !(1..=MAX_SUBSTEPS).contains(&k)
        {
            return Err(Error::schedule(format!(
                "`{}` asks for substeps = {k}: allowed range is 1..={MAX_SUBSTEPS}",
                e.name
            )));
        }
    }

    // Apply explicit `[[order]]` / `Overrides::order` edges after duplicate and
    // `auto_schedule` handling, and BEFORE building `reach` / filtering disabled
    // systems so transitive chains through disabled entries stay intact.
    for edge in file.order.iter().chain(&ov.order) {
        let first = rename(&edge.first);
        let then = rename(&edge.then);
        let lookup = |raw: &String, target: &String| -> Result<usize, Error> {
            if let Some(idx) = slot(&entries, target) {
                return Ok(idx);
            }
            if file.startup.iter().any(|s| rename(s) == *target) {
                return Err(Error::schedule(format!(
                    "order edge (`first = \"{}\"`, `then = \"{}\"`) names startup-only system `{raw}` (order edges apply only to `[[tick]]` systems)",
                    edge.first, edge.then
                )));
            }
            Err(Error::schedule(format!(
                "order edge (`first = \"{}\"`, `then = \"{}\"`) names `{raw}`, which is not in the tick schedule",
                edge.first, edge.then
            )))
        };
        let _first_idx = lookup(&edge.first, &first)?;
        let then_idx = lookup(&edge.then, &then)?;
        if first == then {
            let detail = if edge.first != first || edge.then != then {
                format!(
                    " (from `first = \"{}\"`, `then = \"{}\"`)",
                    edge.first, edge.then
                )
            } else {
                String::new()
            };
            return Err(Error::schedule(format!(
                "order edge cannot order `{first}` before itself{detail}"
            )));
        }
        if !entries[then_idx].after.contains(&first) {
            entries[then_idx].after.push(first);
        }
    }

    // Build reachability matrix (`reach[a][b]` <=> `a` runs before `b`).
    // Transitive closure runs BEFORE removing disabled entries so `A -> disabled -> B`
    // continues to order `A` before `B`.
    let mut reach = vec![vec![false; n]; n];
    for (i, e) in entries.iter().enumerate() {
        for a in &e.after {
            let j = slot(&entries, a).ok_or_else(|| {
                Error::schedule(format!(
                    "`{}` runs after `{a}`, which is not in the tick schedule",
                    e.name
                ))
            })?;
            reach[j][i] = true;
        }
        for b in &e.before {
            let j = slot(&entries, b).ok_or_else(|| {
                Error::schedule(format!(
                    "`{}` runs before `{b}`, which is not in the tick schedule",
                    e.name
                ))
            })?;
            reach[i][j] = true;
        }
    }
    for k in 0..n {
        for i in 0..n {
            if reach[i][k] {
                for j in 0..n {
                    reach[i][j] |= reach[k][j];
                }
            }
        }
    }
    if let Some(i) = (0..n).find(|&i| reach[i][i]) {
        let cycle: Vec<&str> = (0..n)
            .filter(|&j| reach[i][j] && reach[j][i])
            .map(|j| entries[j].name.as_str())
            .collect();
        return Err(Error::schedule(format!(
            "the tick schedule has a cycle through {cycle:?}"
        )));
    }

    // Deterministic topological sort breaking ties by schedule entry order.
    let mut taken = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let next = (0..n)
            .find(|&i| !taken[i] && (0..n).all(|j| taken[j] || !reach[j][i]))
            .expect("acyclic graph always has a ready node");
        taken[next] = true;
        order.push(next);
    }

    let live: Vec<usize> = order
        .into_iter()
        .filter(|&i| !disabled.contains(&entries[i].name))
        .collect();
    let decls: Vec<usize> = live
        .iter()
        .map(|&i| find(&entries[i].name))
        .collect::<Result<_, _>>()?;
    let acc: Vec<Access> = decls
        .iter()
        .map(|&d| resolve_access(&systems[d], world))
        .collect::<Result<_, _>>()?;

    // Enforce total ordering on every conflicting pair of live tick systems:
    // 1. Structural `.spawns()` conflict against EVERY other live tick system.
    // 2. Data conflict on any shared store where at least one side writes.
    let mut ambiguous = Vec::new();
    for a in 0..live.len() {
        for b in (a + 1)..live.len() {
            let (i, j) = (live[a], live[b]);
            if reach[i][j] || reach[j][i] {
                continue;
            }
            if systems[decls[a]].spawns || systems[decls[b]].spawns {
                let (spawner, other) = if systems[decls[a]].spawns {
                    (i, j)
                } else {
                    (j, i)
                };
                let (a_name, b_name) = (&entries[i].name, &entries[j].name);
                let (s_name, o_name) = (&entries[spawner].name, &entries[other].name);
                ambiguous.push(format!(
                    "`{a_name}` and `{b_name}` have no order between them and `{s_name}` spawns/despawns entities (structural changes affect every tick system): add `[[order]]` (`first = \"{o_name}\"`, `then = \"{s_name}\"`) or `app.order_tick(\"{o_name}\", \"{s_name}\")` (or reverse; use `[[schedule.order]]` / `[[sim.schedule.order]]` in TOML overrides, or `after = [\"{o_name}\"]` on `{s_name}` / `after = [\"{s_name}\"]` on `{o_name}` when editing a system's own `[[tick]]` entry)"
                ));
            } else if let Some((s, who)) = Access::conflict(&acc[a], &acc[b]) {
                let (w, o) = if who == 0 { (i, j) } else { (j, i) };
                let store = &world.info()[s].name;
                let (a_name, b_name) = (&entries[i].name, &entries[j].name);
                let (w_name, o_name) = (&entries[w].name, &entries[o].name);
                ambiguous.push(format!(
                    "`{a_name}` and `{b_name}` have no order between them and both touch `{store}` (`{w_name}` writes it): add `[[order]]` (`first = \"{o_name}\"`, `then = \"{w_name}\"`) or `app.order_tick(\"{o_name}\", \"{w_name}\")` (or reverse; use `[[schedule.order]]` / `[[sim.schedule.order]]` in TOML overrides, or `after = [\"{o_name}\"]` on `{w_name}` / `after = [\"{w_name}\"]` on `{o_name}` when editing a system's own `[[tick]]` entry)"
                ));
            }
        }
    }
    if !ambiguous.is_empty() {
        return Err(Error::schedule(format!(
            "ambiguous order: {}",
            ambiguous.join("; ")
        )));
    }

    // Resolve startup list sequentially (rejecting duplicate entries).
    let mut startup_names = Vec::new();
    for raw in &file.startup {
        let name = rename(raw);
        if startup_names.contains(&name) {
            return Err(Error::schedule(format!(
                "`{name}` is in the startup schedule twice"
            )));
        }
        startup_names.push(name);
    }
    let mut startup: Vec<usize> = startup_names
        .iter()
        .filter(|s| !disabled.contains(*s))
        .map(|s| find(s))
        .collect::<Result<_, _>>()?;
    if !startup.is_empty() {
        for (i, s) in systems.iter().enumerate().filter(|(_, s)| s.auto_schedule) {
            if !startup.contains(&i)
                && !disabled.contains(&s.name)
                && !ov.replace.contains_key(&s.name)
            {
                startup.push(i);
            }
        }
    }
    let startup_access = startup
        .iter()
        .map(|&d| resolve_access(&systems[d], world))
        .collect::<Result<_, _>>()?;

    let direct = |i: usize, j: usize| {
        entries[i].after.contains(&entries[j].name) || entries[j].before.contains(&entries[i].name)
    };
    let after = live
        .iter()
        .map(|&i| {
            (0..n)
                .filter(|&j| direct(i, j))
                .map(|j| entries[j].name.clone())
                .collect()
        })
        .collect();

    let mut substeps = Vec::with_capacity(live.len());
    for &i in &live {
        let e = &entries[i];
        let k = substeps_by_target
            .get(&e.name)
            .copied()
            .or(e.substeps)
            .unwrap_or(1);
        substeps.push(k);
    }

    Ok(Resolved {
        startup,
        tick: decls,
        access: acc,
        startup_access,
        disabled,
        after,
        substeps,
    })
}
