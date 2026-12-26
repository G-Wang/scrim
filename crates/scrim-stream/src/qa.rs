//! Clean-room deterministic streaming QA recorder and warning diagnostics
//! (`W-STREAM-HITCH`, `W-STREAM-POPIN`, `W-STREAM-MEM`, `W-STREAM-THRASH`).

use serde_json::{Value, json};

use crate::streamer::{ChunkStreamer, StreamTickStats};
use crate::types::{CellId, StreamConfig, canon_f32};

/// Maximum warning entries retained inside a [`StreamQaReport`] (prevents unbounded growth on long runs).
pub const MAX_QA_WARNINGS: usize = 256;

/// Streaming quality budgets enforced by [`StreamQaRecorder`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamQaBudgets {
    /// Maximum committed bytes allowed in a single tick before emitting `W-STREAM-HITCH`.
    pub max_commit_bytes_per_tick: u64,
    /// Optional commit-duration threshold (`ms`) for standalone bench harnesses (`0.0` disables timing check).
    pub max_commit_ms: f64,
    /// Maximum resident memory watermark (`B`) before emitting `W-STREAM-MEM`.
    pub max_resident_bytes: u64,
    /// Tick window after eviction during which reloading the same cell emits `W-STREAM-THRASH`.
    pub thrash_window_ticks: u64,
}

impl StreamQaBudgets {
    /// Derives [`StreamQaBudgets`] directly from a [`StreamConfig`] (disabling wall-clock `max_commit_ms`).
    pub fn from_config(cfg: &StreamConfig) -> Self {
        Self {
            max_commit_bytes_per_tick: cfg.max_commit_bytes_per_tick,
            max_commit_ms: 0.0,
            max_resident_bytes: cfg.max_resident_bytes,
            thrash_window_ticks: cfg.thrash_window_ticks,
        }
    }
}

impl Default for StreamQaBudgets {
    fn default() -> Self {
        Self::from_config(&StreamConfig::default())
    }
}

/// Structured streaming QA violation entry (`W-STREAM-*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamWarning {
    /// Stable warning code (`W-STREAM-HITCH`, `W-STREAM-POPIN`, `W-STREAM-MEM`, `W-STREAM-THRASH`).
    pub code: String,
    /// Simulation tick at which the warning triggered.
    pub tick: u64,
    /// Offending grid cell, when cell-specific.
    pub cell: Option<CellId>,
    /// Concise machine/agent-readable diagnostic detail.
    pub detail: String,
}

/// Aggregated streaming QA summary produced by [`StreamQaRecorder`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamQaReport {
    /// Number of recorded ticks.
    pub ticks: u64,
    /// Number of ticks that exceeded `max_commit_bytes_per_tick` or `max_commit_ms` (`W-STREAM-HITCH`).
    pub hitch_count: u64,
    /// Number of ticks with one or more missing cells inside `visible_radius_m` (`W-STREAM-POPIN`).
    pub popin_count: u64,
    /// Number of cell reloads occurring within `thrash_window_ticks` of eviction (`W-STREAM-THRASH`).
    pub thrash_count: u64,
    /// Number of ticks or drain checks that violated memory budgets (`W-STREAM-MEM`).
    pub mem_violations: u64,
    /// Closest horizontal distance (`m`) of any missing visible cell observed across recorded ticks.
    pub min_missing_dist_m: Option<f32>,
    /// Tick at which `min_missing_dist_m` occurred.
    pub worst_popin_tick: Option<u64>,
    /// Historical peak resident bytes observed (`B`).
    pub peak_resident_bytes: u64,
    /// Historical peak single-tick committed bytes observed (`B`).
    pub peak_commit_bytes: u64,
    /// Residual resident bytes remaining after `drain_all()` (`0` = leak-free).
    pub leaked_bytes: u64,
    /// Bounded list of structured `W-STREAM-*` warning entries (up to [`MAX_QA_WARNINGS`]).
    pub warnings: Vec<StreamWarning>,
    /// Number of additional warnings dropped after hitting [`MAX_QA_WARNINGS`].
    pub dropped_warnings: u64,
}

impl StreamQaReport {
    /// Returns `true` iff at least one tick was recorded and zero hitch, pop-in, thrash,
    /// memory-watermark, or drain-leak violations occurred.
    #[inline]
    pub fn passed(&self) -> bool {
        self.ticks > 0
            && self.hitch_count == 0
            && self.popin_count == 0
            && self.thrash_count == 0
            && self.mem_violations == 0
            && self.leaked_bytes == 0
    }

    /// Serializes this report to deterministic JSON suitable for agent CLI inspection.
    pub fn to_json(&self) -> Value {
        let warnings: Vec<Value> = self
            .warnings
            .iter()
            .map(|w| {
                json!({
                    "code": w.code,
                    "tick": w.tick,
                    "cell": w.cell.map(|c| [c.x, c.z]),
                    "detail": w.detail,
                })
            })
            .collect();
        json!({
            "passed": self.passed(),
            "ticks": self.ticks,
            "hitch_count": self.hitch_count,
            "popin_count": self.popin_count,
            "thrash_count": self.thrash_count,
            "mem_violations": self.mem_violations,
            "min_missing_dist_m": self.min_missing_dist_m,
            "worst_popin_tick": self.worst_popin_tick,
            "peak_resident_bytes": self.peak_resident_bytes,
            "peak_commit_bytes": self.peak_commit_bytes,
            "leaked_bytes": self.leaked_bytes,
            "warnings": warnings,
            "dropped_warnings": self.dropped_warnings,
        })
    }
}

/// Deterministic streaming QA detector accumulating metrics & `W-STREAM-*` warnings tick-by-tick.
#[derive(Clone, Debug)]
pub struct StreamQaRecorder {
    budgets: StreamQaBudgets,
    report: StreamQaReport,
}

impl StreamQaRecorder {
    /// Creates a new recorder enforcing `budgets`.
    pub fn new(budgets: StreamQaBudgets) -> Self {
        Self {
            budgets,
            report: StreamQaReport::default(),
        }
    }

    /// Returns the configured budgets.
    #[inline]
    pub fn budgets(&self) -> &StreamQaBudgets {
        &self.budgets
    }

    /// Returns the live [`StreamQaReport`].
    #[inline]
    pub fn report(&self) -> &StreamQaReport {
        &self.report
    }

    /// Evaluates one completed streaming tick against `self.budgets` and records all violations.
    pub fn record_tick(&mut self, stats: &StreamTickStats) {
        self.report.ticks = self.report.ticks.saturating_add(1);
        if stats.resident_bytes > self.report.peak_resident_bytes {
            self.report.peak_resident_bytes = stats.resident_bytes;
        }
        if stats.commit_bytes > self.report.peak_commit_bytes {
            self.report.peak_commit_bytes = stats.commit_bytes;
        }

        // 1. Commit budget / hitch detector (`W-STREAM-HITCH`, fail-closed on non-finite/negative ms).
        let bytes_hitch = stats.commit_bytes > self.budgets.max_commit_bytes_per_tick;
        let bad_budget_ms =
            !self.budgets.max_commit_ms.is_finite() || self.budgets.max_commit_ms < 0.0;
        let bad_commit_ms = !stats.commit_ms.is_finite() || stats.commit_ms < 0.0;
        let ms_hitch = bad_budget_ms
            || bad_commit_ms
            || (self.budgets.max_commit_ms > 0.0 && stats.commit_ms > self.budgets.max_commit_ms);
        if bytes_hitch || ms_hitch {
            self.report.hitch_count = self.report.hitch_count.saturating_add(1);
            self.push_warning(StreamWarning {
                code: "W-STREAM-HITCH".to_string(),
                tick: stats.tick,
                cell: stats.committed_cells.first().copied(),
                detail: format!(
                    "committed {} B (budget {} B), commit_ms={:.3} (budget {:.3})",
                    stats.commit_bytes,
                    self.budgets.max_commit_bytes_per_tick,
                    stats.commit_ms,
                    self.budgets.max_commit_ms
                ),
            });
        }

        // 2. Visible-ring pop-in detector (`W-STREAM-POPIN`, immune to NaN/negative poisoning).
        if !stats.missing_visible_cells.is_empty() {
            self.report.popin_count = self.report.popin_count.saturating_add(1);
            let valid_dist = stats
                .min_missing_dist_m
                .filter(|d| d.is_finite() && *d >= 0.0)
                .map(canon_f32);
            if let Some(d) = valid_dist {
                let is_worse = match self.report.min_missing_dist_m {
                    None => true,
                    Some(prev) => d < prev,
                };
                if is_worse {
                    self.report.min_missing_dist_m = Some(d);
                    self.report.worst_popin_tick = Some(stats.tick);
                }
            }
            let dist_str = match valid_dist {
                Some(d) => format!("{d:.2}m"),
                None => "unknown".to_string(),
            };
            let first = stats.missing_visible_cells[0];
            self.push_warning(StreamWarning {
                code: "W-STREAM-POPIN".to_string(),
                tick: stats.tick,
                cell: Some(first),
                detail: format!(
                    "{} visible cell(s) not Ready (closest missing dist={dist_str})",
                    stats.missing_visible_cells.len(),
                ),
            });
        }

        // 3. Memory watermark detector (`W-STREAM-MEM`).
        if stats.resident_bytes > self.budgets.max_resident_bytes {
            self.report.mem_violations = self.report.mem_violations.saturating_add(1);
            self.push_warning(StreamWarning {
                code: "W-STREAM-MEM".to_string(),
                tick: stats.tick,
                cell: None,
                detail: format!(
                    "resident_bytes={} exceeds max_resident_bytes={}",
                    stats.resident_bytes, self.budgets.max_resident_bytes
                ),
            });
        }

        // 4. Hysteresis thrash detector (`W-STREAM-THRASH`).
        for &cell in &stats.thrashed_cells {
            self.report.thrash_count = self.report.thrash_count.saturating_add(1);
            self.push_warning(StreamWarning {
                code: "W-STREAM-THRASH".to_string(),
                tick: stats.tick,
                cell: Some(cell),
                detail: format!(
                    "cell ({}, {}) re-requested within {} ticks of eviction",
                    cell.x, cell.z, self.budgets.thrash_window_ticks
                ),
            });
        }
    }

    /// Verifies that `streamer` has zero residual resident bytes, active cells, or queued work after teardown/drain.
    pub fn check_drain(&mut self, streamer: &ChunkStreamer) {
        let leaked = streamer.resident_bytes();
        let leftover_cells = streamer.ready_count() + streamer.inflight_count();
        let leftover_commits = streamer.pending_commit_count();
        let leftover_requests = streamer.pending_requests().len();
        if leaked > 0 || leftover_cells > 0 || leftover_commits > 0 || leftover_requests > 0 {
            self.report.leaked_bytes = self.report.leaked_bytes.saturating_add(leaked);
            self.report.mem_violations = self.report.mem_violations.saturating_add(1);
            self.push_warning(StreamWarning {
                code: "W-STREAM-MEM".to_string(),
                tick: streamer.tick(),
                cell: None,
                detail: format!(
                    "drain leak: resident_bytes={leaked}, leftover_cells={leftover_cells}, pending_commits={leftover_commits}, pending_requests={leftover_requests}"
                ),
            });
        }
    }

    /// Consumes the recorder and returns the finalized [`StreamQaReport`].
    pub fn finish(self) -> StreamQaReport {
        self.report
    }

    fn push_warning(&mut self, w: StreamWarning) {
        if self.report.warnings.len() < MAX_QA_WARNINGS {
            self.report.warnings.push(w);
        } else {
            self.report.dropped_warnings = self.report.dropped_warnings.saturating_add(1);
        }
    }
}
