//! Opt-in Tier-3 companion toolkit for **Scrim** (`crates/scrim-kit`).
//!
//! `scrim-kit` composes Scrim's Tier-1 simulation crates and Tier-2 CPU-only
//! `scrim-render-ir` without adding any mutual dependencies between core domain
//! crates and without dragging `wgpu`, `winit`, or audio-device libraries into
//! runtime dependency trees (`#![forbid(unsafe_code)]`, `wasm32`-clean).
//!
//! # Independent Per-Module Features (`default = []`)
//! - `qa` (depends on `scrim-render-ir`): `sdf_qa` — streaming world-space
//!   point- and deformed-vertex-vs-`ValidatedSdf` clearance accumulator with
//!   explicit point-sample vs. swept-volume documentation (`#143`).
//! - `physics-handoff` (depends on `scrim-anim`, `scrim-physics`): `handoff` —
//!   reflected, snapshot/restore-safe skeleton-bone -> dynamic rigid-body handoff
//!   preserving world-space anchor and tip velocities (`v + ω × r`) under
//!   non-identity rotating/translating parents with once-only release (`#124`).
//! - `rig-helpers` (depends on `scrim-anim`): `rig` — rig-agnostic landmark-to-pad
//!   derivation and stale-pad drift audit helpers paired with independent
//!   `AttachmentSampleSphere` witness probes (`#134`).
//! - `surface-presets` (depends on `scrim-render-ir`): `surface_presets` —
//!   pre-validated pure-WGSL `SurfaceShaderData` presets (`wet_stone`,
//!   `turbulent_water`, `brushed_metal`, `forge_glow`) with explicit typed
//!   parameter structs, physical units, and machine-readable slot layouts.
//! - `surface-authoring` (depends on `scrim-render-ir`): `surface_authoring` —
//!   offline token-aware WGSL compactor, per-fragment single-hook byte-budget
//!   reporter, and exact `(line, col)` `SurfaceSourceMap` feeding the unmodified
//!   `SurfaceShaderData::new` 16 KiB validation path (`#312`).
//! - `full`: enables all five companion modules together.

#![forbid(unsafe_code)]

#[cfg(feature = "physics-handoff")]
pub mod handoff;
#[cfg(feature = "rig-helpers")]
pub mod rig;
#[cfg(feature = "qa")]
pub mod sdf_qa;
#[cfg(feature = "surface-authoring")]
pub mod surface_authoring;
#[cfg(feature = "surface-presets")]
pub mod surface_presets;
