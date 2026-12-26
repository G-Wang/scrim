//! Typed reflected input commands ([`Command`], [`Received<T>`]).
//!
//! While an input action (`App::action`) is a scalar level or delta, a command
//! carries a structured `reflect!` payload sent once (e.g. a build order, unit
//! selection, or pause-menu resume), delivered to every system on the next tick
//! in send order and then cleared.
//!
//! Commands are validated at submission time (`non_finite`, declared ranges,
//! schema checks, and [`DecodeCtx`] limits), logged per tick alongside scalar
//! input so replays need no window or device, and canonically hashed so `-0.0`
//! and `+0.0` payloads produce identical simulation digests.

use crate::ctx::Ctx;
use crate::reflect::{DecodeCtx, FieldInfo, Reflect, set_object, snake_case};
use crate::sim::{App, Sim};
use crate::world::{field_json, validate_scoped_name, validate_segment};
use crate::{Error, Value};
use scrim_math::hash::{Fnv1a64, fnv64};
use serde::{Deserialize, Serialize};
use std::any::TypeId;

/// One recorded input command: before `tick` runs, sender `from` (`0` = local
/// player) submitted command `name` with JSON payload `data`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub tick: u64,
    #[serde(default)]
    pub from: u32,
    pub name: String,
    pub data: Value,
}

/// A typed command delivered to a system via [`Ctx::commands`].
///
/// Dereferences transparently to the inner payload `T` while carrying sender
/// identity (`from`).
#[derive(Clone, Debug, PartialEq)]
pub struct Received<T> {
    /// Sender ID (`0` for the local player; reserved for multi-peer lockstep).
    pub from: u32,
    pub command: T,
}

impl<T> std::ops::Deref for Received<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.command
    }
}

/// Registered command type descriptor.
#[derive(Clone)]
pub(crate) struct CommandKind {
    pub(crate) name: String,
    pub(crate) doc: &'static str,
    plugin: &'static str,
    pub(crate) type_id: TypeId,
    pub(crate) fields: &'static [FieldInfo],
    parse: fn(&Value) -> Result<Vec<u8>, Error>,
    show: fn(&[u8], &mut DecodeCtx) -> Result<Value, Error>,
    hash: fn(&[u8], &mut DecodeCtx, &mut Fnv1a64) -> Result<(), Error>,
}

/// One queued command awaiting delivery on the next tick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QueuedCommand {
    pub(crate) kind: usize,
    pub(crate) from: u32,
    pub(crate) sent: u64,
    pub(crate) bytes: Vec<u8>,
}

/// Command runtime state owned by a [`Sim`].
#[derive(Clone, Default)]
pub(crate) struct CommandState {
    pub(crate) kinds: Vec<CommandKind>,
    pub(crate) queue: Vec<QueuedCommand>,
    script: Vec<Command>,
    applied: usize,
    pub(crate) log: Vec<Command>,
}

impl App {
    /// Registers a typed reflected input command `T` in the global command namespace.
    ///
    /// Duplicate registrations are collected as build-time `E-SCHEDULE` faults
    /// rather than panicking so independent plugins surface clear diagnostics.
    pub fn command<T: Reflect>(&mut self, doc: &'static str) -> &mut Self {
        self.register_command_opt::<T>(None, doc)
    }

    /// Registers a typed reflected input command `T` under `namespace`
    /// (e.g. `"combat::order"`).
    pub fn command_in<T: Reflect>(&mut self, namespace: &str, doc: &'static str) -> &mut Self {
        self.register_command_opt::<T>(Some(namespace), doc)
    }

    fn register_command_opt<T: Reflect>(
        &mut self,
        namespace: Option<&str>,
        doc: &'static str,
    ) -> &mut Self {
        let short = snake_case(T::type_name());
        if let Err(e) = validate_segment(&short, &short, "command name") {
            self.faults.push(e.message);
            return self;
        }
        let name = match namespace {
            Some(ns) => {
                if let Err(e) = validate_scoped_name(ns, "command namespace") {
                    self.faults.push(e.message);
                    return self;
                }
                format!("{ns}::{short}")
            }
            None => short,
        };
        let tid = TypeId::of::<T>();
        if let Some(other) = self.commands.iter().find(|k| k.type_id == tid) {
            self.faults.push(format!(
                "command type `{}` is registered twice: as `{}` (by {}) and as `{name}` (by {})",
                T::type_name(),
                other.name,
                other.plugin,
                self.building
            ));
            return self;
        }
        if let Some(other) = self.commands.iter().find(|k| k.name == name) {
            self.faults.push(format!(
                "command `{name}` is registered twice: by {} and by {} (use `command_in(\"namespace\", ...)` to disambiguate)",
                other.plugin, self.building
            ));
            return self;
        }
        let def = T::default();
        if let Some(f) = def.non_finite() {
            self.faults.push(format!(
                "command `{name}`: default value has non-finite field `{f}`"
            ));
            return self;
        }
        if let Some(bad) = def.out_of_range() {
            self.faults.push(format!(
                "command `{name}`: default violates its own range: {bad}"
            ));
            return self;
        }
        self.commands.push(CommandKind {
            name,
            doc,
            plugin: self.building,
            type_id: tid,
            fields: T::fields(),
            parse: |v| {
                let mut t = T::default();
                set_object(&mut t, v)?;
                let mut bytes = Vec::new();
                t.put(&mut bytes);
                Ok(bytes)
            },
            show: |mut b, ctx| {
                let t = T::take_with(&mut b, ctx)?;
                if !b.is_empty() {
                    return Err(Error::snapshot(format!(
                        "command payload had {} unexpected trailing bytes",
                        b.len()
                    )));
                }
                Ok(Reflect::to_json(&t))
            },
            hash: |mut b, ctx, h| {
                let t = T::take_with(&mut b, ctx)?;
                if !b.is_empty() {
                    return Err(Error::snapshot(format!(
                        "command payload had {} unexpected trailing bytes",
                        b.len()
                    )));
                }
                t.hash_into(h);
                Ok(())
            },
        });
        self
    }
}

impl CommandState {
    /// Validates every scripted command up front (including decode bounds) so
    /// malformed or oversized payloads at tick 5,000 fail immediately at `App::build`.
    pub(crate) fn new(
        kinds: Vec<CommandKind>,
        mut script: Vec<Command>,
    ) -> Result<CommandState, Error> {
        // Stable sort preserves insertion order for commands sharing a tick.
        script.sort_by_key(|c| c.tick);
        let state = CommandState {
            kinds,
            script,
            ..Default::default()
        };
        for c in &state.script {
            let k = state.kind(&c.name).map_err(|e| {
                Error::path(format!(
                    "scripted command at tick {}: {}",
                    c.tick, e.message
                ))
            })?;
            let bytes = (state.kinds[k].parse)(&c.data).map_err(|e| {
                e.with_prefix(format!("scripted command `{}` at tick {}", c.name, c.tick))
            })?;
            (state.kinds[k].show)(&bytes, &mut DecodeCtx::default()).map_err(|e| {
                e.with_prefix(format!("scripted command `{}` at tick {}", c.name, c.tick))
            })?;
        }
        Ok(state)
    }

    pub(crate) fn kind(&self, name: &str) -> Result<usize, Error> {
        self.kinds
            .iter()
            .position(|k| k.name == name)
            .ok_or_else(|| {
                let names: Vec<&str> = self.kinds.iter().map(|k| k.name.as_str()).collect();
                Error::path(format!(
                    "no command `{name}`; registered commands: {names:?} (register via `app.command::<T>(doc)`)"
                ))
            })
    }

    pub(crate) fn kind_by_type<T: Reflect>(&self) -> Result<usize, Error> {
        let tid = TypeId::of::<T>();
        self.kinds
            .iter()
            .position(|k| k.type_id == tid)
            .ok_or_else(|| {
                Error::path(format!(
                    "command type `{}` is not registered (register via `app.command::<{}>(doc)`)",
                    snake_case(T::type_name()),
                    T::type_name()
                ))
            })
    }

    /// Moves all scripted commands due at or before `tick` into the delivery queue.
    pub(crate) fn due(&mut self, tick: u64) -> Result<(), Error> {
        while let Some(c) = self
            .script
            .get(self.applied)
            .filter(|c| c.tick <= tick)
            .cloned()
        {
            self.applied += 1;
            let k = self.kind(&c.name)?;
            let bytes = (self.kinds[k].parse)(&c.data)
                .map_err(|e| e.with_prefix(format!("command `{}` at tick {}", c.name, c.tick)))?;
            let shown = (self.kinds[k].show)(&bytes, &mut DecodeCtx::default())
                .map_err(|e| e.with_prefix(format!("command `{}` at tick {}", c.name, c.tick)))?;
            self.queue.push(QueuedCommand {
                kind: k,
                from: c.from,
                sent: tick,
                bytes,
            });
            self.log.push(Command {
                tick,
                from: c.from,
                name: c.name,
                data: shown,
            });
        }
        Ok(())
    }

    /// Streams queued commands canonically into `h` for full simulation state hashing.
    ///
    /// Decodes each queued command through `T::take_with` and hashes via
    /// `T::hash_into` so canonical float normalization (`-0.0 == +0.0`) holds
    /// across commands just as it does across world stores.
    pub(crate) fn hash_pending(&self, h: &mut Fnv1a64) -> Result<(), Error> {
        h.write_u64(self.queue.len() as u64);
        for q in &self.queue {
            let kind = &self.kinds[q.kind];
            h.write_str(&kind.name);
            h.write_u32(q.from);
            h.write_u64(q.sent);
            (kind.hash)(&q.bytes, &mut DecodeCtx::default(), h)
                .map_err(|e| e.with_prefix(format!("pending command `{}`", kind.name)))?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn mark(&self) -> (usize, usize, usize) {
        (self.queue.len(), self.log.len(), self.applied)
    }

    #[inline]
    pub(crate) fn rewind(&mut self, mark: (usize, usize, usize)) {
        self.queue.truncate(mark.0);
        self.log.truncate(mark.1);
        self.applied = mark.2;
    }

    pub(crate) fn schema(&self) -> String {
        self.kinds
            .iter()
            .map(|k| {
                let fields = k
                    .fields
                    .iter()
                    .map(|f| format!("{}:{}", f.name, (f.schema)()))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("c:{}({fields});", k.name)
            })
            .collect()
    }

    pub(crate) fn describe(&self) -> Vec<Value> {
        self.kinds
            .iter()
            .map(|k| {
                let fields: Vec<Value> = k.fields.iter().map(field_json).collect();
                serde_json::json!({
                    "name": k.name,
                    "doc": k.doc,
                    "kind": "command",
                    "fields": fields,
                })
            })
            .collect()
    }
}

impl Sim {
    /// Enqueues a typed reflected command `c` for delivery on the next tick.
    ///
    /// Rejects unregistered commands (`E-PATH`), non-finite floats (`E-PATH`),
    /// values outside declared ranges (`E-RANGE`), and payloads exceeding
    /// [`DecodeCtx`] limits (`E-SNAPSHOT`) immediately without modifying the
    /// queue or log.
    pub fn command<T: Reflect>(&mut self, c: T) -> Result<(), Error> {
        let k = self.cmds.kind_by_type::<T>()?;
        let name = self.cmds.kinds[k].name.clone();
        if let Some(f) = c.non_finite() {
            return Err(Error::path(format!(
                "command `{name}`: field `{f}` is non-finite"
            )));
        }
        if let Some(bad) = c.out_of_range() {
            return Err(Error::range(format!("command `{name}`: {bad}")));
        }
        let mut bytes = Vec::new();
        c.put(&mut bytes);
        let shown = (self.cmds.kinds[k].show)(&bytes, &mut DecodeCtx::default())
            .map_err(|e| e.with_prefix(format!("command `{name}`")))?;
        self.cmds.queue.push(QueuedCommand {
            kind: k,
            from: 0,
            sent: self.tick,
            bytes,
        });
        self.cmds.log.push(Command {
            tick: self.tick,
            from: 0,
            name,
            data: shown,
        });
        Ok(())
    }

    /// Enqueues a command by registered canonical name with a JSON payload object.
    pub fn command_json(&mut self, name: &str, data: &Value) -> Result<(), Error> {
        let k = self.cmds.kind(name)?;
        let bytes = (self.cmds.kinds[k].parse)(data)
            .map_err(|e| e.with_prefix(format!("command `{name}`")))?;
        let shown = (self.cmds.kinds[k].show)(&bytes, &mut DecodeCtx::default())
            .map_err(|e| e.with_prefix(format!("command `{name}`")))?;
        self.cmds.queue.push(QueuedCommand {
            kind: k,
            from: 0,
            sent: self.tick,
            bytes,
        });
        self.cmds.log.push(Command {
            tick: self.tick,
            from: 0,
            name: name.to_string(),
            data: shown,
        });
        Ok(())
    }

    /// Validates whether `data` is accepted as command `name` (including decode
    /// limits) without enqueueing it.
    pub fn command_check(&self, name: &str, data: &Value) -> Result<(), Error> {
        let k = self.cmds.kind(name)?;
        let bytes = (self.cmds.kinds[k].parse)(data)
            .map_err(|e| e.with_prefix(format!("command `{name}`")))?;
        (self.cmds.kinds[k].show)(&bytes, &mut DecodeCtx::default())
            .map(|_| ())
            .map_err(|e| e.with_prefix(format!("command `{name}`")))
    }

    /// Complete command log (scripted and live) in submission order.
    #[inline]
    pub fn command_log(&self) -> &[Command] {
        &self.cmds.log
    }

    /// Registered command names in registration order.
    pub fn command_names(&self) -> Vec<&str> {
        self.cmds.kinds.iter().map(|k| k.name.as_str()).collect()
    }

    /// 64-bit schema fingerprint covering all registered actions (name + kind)
    /// and all registered commands (name + field names/types/order).
    pub fn input_schema(&self) -> u64 {
        let actions: String = self
            .action_names()
            .iter()
            .map(|a| {
                let kind = if self.is_delta(a) { "delta" } else { "level" };
                format!("a:{a}:{kind};")
            })
            .collect();
        fnv64(format!("scrim-input-1;{actions}{}", self.cmds.schema()).as_bytes())
    }
}

impl Ctx<'_> {
    /// Returns every command of type `T` queued for this tick, in submission order.
    ///
    /// Delivered on paused ticks as well (`dt() == 0.0`) so pause/resume or
    /// speed commands can act immediately. For systems configured with
    /// `substeps > 1`, the tick's queued commands remain visible on every
    /// substep of that tick; check `ctx.substep().0 == 0` when a substepped
    /// system should consume each command only once per tick.
    pub fn commands<T: Reflect>(&self) -> Result<Vec<Received<T>>, Error> {
        let tid = TypeId::of::<T>();
        let Some(k) = self.cmd_kinds.iter().position(|k| k.type_id == tid) else {
            return Err(Error::path(format!(
                "`{}` reads command `{}`, which is not registered: add `app.command::<{}>(doc)`",
                self.name,
                snake_case(T::type_name()),
                T::type_name()
            )));
        };
        self.cmd_queue
            .iter()
            .filter(|c| c.kind == k)
            .map(|c| {
                let mut ctx = DecodeCtx::default();
                let mut bytes: &[u8] = &c.bytes;
                let command = T::take_with(&mut bytes, &mut ctx)?;
                if !bytes.is_empty() {
                    return Err(Error::snapshot(format!(
                        "command `{}` payload had {} trailing bytes",
                        self.cmd_kinds[k].name,
                        bytes.len()
                    )));
                }
                Ok(Received {
                    from: c.from,
                    command,
                })
            })
            .collect()
    }
}
