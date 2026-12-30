//! Opt-in, runtime-switchable relative pointer capture for desktop runners.
//!
//! Strictly confined to `scrim-platform` under `--features window`: never touches
//! `scrim-core`, `scrim-render-ir`, `scrim-render`, `scrim-ui`, `PlatformConfig`,
//! `LiveSession`, `PlatformEvent`, or determinism hashes.

use crate::session::PlatformEvent;
use scrim_core::Sim;
use std::fmt;
use winit::error::ExternalError;
use winit::window::{CursorGrabMode, Window};

/// Desired pointer routing mode returned by a [`PointerCapture`] policy callback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointerCaptureMode {
    /// Standard absolute pointer mode for menus and UI (`WindowEvent::CursorMoved`
    /// supplies position and consecutive-position delta; cursor is visible and ungrabbed).
    #[default]
    Absolute,
    /// Relative mouse-look mode (requests `Locked -> Confined -> None` cursor grab,
    /// hides the cursor on successful grab, and routes raw `DeviceEvent::MouseMotion`
    /// exclusively while ignoring `WindowEvent::CursorMoved`).
    Relative,
}

/// Active OS cursor grab mode granted by the platform window backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointerGrabMode {
    /// Cursor is not grabbed.
    #[default]
    None,
    /// Cursor is locked in place (`winit::window::CursorGrabMode::Locked`).
    Locked,
    /// Cursor is confined inside the window (`winit::window::CursorGrabMode::Confined`).
    Confined,
}

/// Non-fatal error reported when neither `Locked` nor `Confined` cursor grab succeeded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointerCaptureError {
    /// Both `Locked` and `Confined` grab modes are unsupported by the platform backend.
    NotSupported,
    /// At least one grab attempt failed with an OS/backend error or was ignored.
    Failed(String),
}

impl fmt::Display for PointerCaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSupported => f.write_str("cursor grab is not supported on this platform"),
            Self::Failed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for PointerCaptureError {}

/// Observable state of the desktop pointer-capture controller.
///
/// Emitted to [`PointerCapture::with_status_observer`] only when at least one
/// field changes relative to the previously emitted status (initialized to
/// [`Self::default`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PointerCaptureStatus {
    /// Latest mode requested by the caller's policy callback.
    ///
    /// Remains [`PointerCaptureMode::Relative`] while focus, visibility, or
    /// non-zero size is temporarily lost so callers can distinguish policy intent
    /// from temporary release ([`Self::relative_active`] is `false`; [`Self::error`]
    /// is `None` unless [`PointerCaptureError::NotSupported`] is active).
    pub requested: PointerCaptureMode,
    /// Active OS cursor grab currently held by the window.
    pub active_grab: PointerGrabMode,
    /// Whether the window cursor is currently visible.
    pub cursor_visible: bool,
    /// Whether raw `DeviceEvent::MouseMotion` deltas are currently routed as the
    /// sole source of [`PlatformEvent::MouseMove`] events.
    pub relative_active: bool,
    /// Non-fatal grab failure from the most recent capture attempt, if any.
    pub error: Option<PointerCaptureError>,
}

impl Default for PointerCaptureStatus {
    fn default() -> Self {
        Self {
            requested: PointerCaptureMode::Absolute,
            active_grab: PointerGrabMode::None,
            cursor_visible: true,
            relative_active: false,
            error: None,
        }
    }
}

type CapturePolicyFn = Box<dyn FnMut(&Sim) -> PointerCaptureMode>;
type CaptureStatusFn = Box<dyn FnMut(&PointerCaptureStatus)>;

/// Opt-in, runtime-switchable pointer-capture policy attached to `DesktopRunner`
/// or `OverlappedDesktopRunner` via `.with_pointer_capture(...)`.
///
/// # Read-Only `&Sim` Contract
/// The policy closure receives `&Sim` on the main thread and must not mutate
/// reflected `Sim::world` state, keeping `Sim::hash`, snapshots, and the returned
/// `InputRecord` unchanged.
pub struct PointerCapture {
    policy: CapturePolicyFn,
    on_status: Option<CaptureStatusFn>,
}

impl fmt::Debug for PointerCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PointerCapture")
            .field("has_status_observer", &self.on_status.is_some())
            .finish()
    }
}

impl PointerCapture {
    /// Creates a new pointer-capture configuration driven by `policy`.
    ///
    /// Evaluated after window resume, focus/occlusion/resize changes,
    /// keyboard/mouse button events, and each redraw cycle (after `queue.present()`
    /// on `DesktopRunner`, upon worker dispatch after `get_current_texture()` on
    /// `OverlappedDesktopRunner`, and via policy sync on skipped/timed-out redraws)
    /// so transitions (such as pressing `Escape` for a menu) take effect before the
    /// next mouse event. Note: `MouseWheel` does not trigger policy sync,
    /// tick-processed menu toggles release after the next `RedrawRequested` tick
    /// (not on the key event itself), and headless unit tests exercise a mock host
    /// rather than a live OS window backend.
    pub fn new<P: FnMut(&Sim) -> PointerCaptureMode + 'static>(policy: P) -> Self {
        Self {
            policy: Box::new(policy),
            on_status: None,
        }
    }

    /// Attaches (or replaces) an observer invoked whenever [`PointerCaptureStatus`]
    /// changes relative to its previous value (starting from [`PointerCaptureStatus::default`]).
    pub fn with_status_observer<S: FnMut(&PointerCaptureStatus) + 'static>(
        mut self,
        on_status: S,
    ) -> Self {
        self.on_status = Some(Box::new(on_status));
        self
    }

    #[cfg(test)]
    pub(crate) fn eval_policy(&mut self, sim: &Sim) -> PointerCaptureMode {
        (self.policy)(sim)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GrabAttemptError {
    NotSupported,
    Os(String),
}

pub(crate) trait CursorHost {
    fn set_cursor_grab(&self, mode: CursorGrabMode) -> Result<(), GrabAttemptError>;
    fn set_cursor_visible(&self, visible: bool);
}

fn map_external_error(err: ExternalError) -> GrabAttemptError {
    match err {
        ExternalError::NotSupported(_) => GrabAttemptError::NotSupported,
        ExternalError::Ignored => {
            GrabAttemptError::Os("cursor grab request ignored by platform".into())
        }
        ExternalError::Os(os_err) => GrabAttemptError::Os(os_err.to_string()),
    }
}

impl CursorHost for Window {
    fn set_cursor_grab(&self, mode: CursorGrabMode) -> Result<(), GrabAttemptError> {
        Window::set_cursor_grab(self, mode).map_err(map_external_error)
    }
    fn set_cursor_visible(&self, visible: bool) {
        Window::set_cursor_visible(self, visible);
    }
}

fn combine_grab_errors(l: GrabAttemptError, c: GrabAttemptError) -> PointerCaptureError {
    use GrabAttemptError::{NotSupported as NS, Os};
    match (l, c) {
        (NS, NS) => PointerCaptureError::NotSupported,
        (Os(l), Os(c)) => PointerCaptureError::Failed(format!("Locked: {l}; Confined: {c}")),
        (NS, Os(c)) => PointerCaptureError::Failed(format!("Locked unsupported; Confined: {c}")),
        (Os(l), NS) => PointerCaptureError::Failed(format!("Locked: {l}; Confined unsupported")),
    }
}

#[inline]
fn canon_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GrabFailure {
    #[default]
    None,
    Transient,
    NotSupported,
}

pub(crate) struct PointerInputController {
    capture: Option<PointerCapture>,
    focused: bool,
    occluded: bool,
    swapchain_occluded: bool,
    presented_once: bool,
    minimized: bool,
    exiting: bool,
    abs_baseline: Option<(f64, f64)>,
    last_cursor_pos: (f32, f32),
    status: PointerCaptureStatus,
    last_emitted_status: PointerCaptureStatus,
    grab_failure: GrabFailure,
}

impl PointerInputController {
    pub(crate) fn new(capture: Option<PointerCapture>) -> Self {
        Self {
            capture,
            // Match `LiveSession::new`'s initial `focused = true` until `resumed`
            // synchronizes with `window.has_focus()` (when capture is enabled).
            focused: true,
            occluded: false,
            swapchain_occluded: false,
            presented_once: false,
            minimized: false,
            exiting: false,
            abs_baseline: None,
            last_cursor_pos: (0.0, 0.0),
            status: PointerCaptureStatus::default(),
            last_emitted_status: PointerCaptureStatus::default(),
            grab_failure: GrabFailure::None,
        }
    }

    #[inline]
    pub(crate) fn has_capture(&self) -> bool {
        self.capture.is_some()
    }

    #[inline]
    pub(crate) fn is_swapchain_occluded(&self) -> bool {
        self.swapchain_occluded
    }

    #[inline]
    fn clear_transient_failure(&mut self) {
        if self.grab_failure == GrabFailure::Transient {
            self.grab_failure = GrabFailure::None;
        }
    }

    pub(crate) fn init_from_window<H: CursorHost + ?Sized>(
        &mut self,
        foc: bool,
        occ: bool,
        min: bool,
        h: &H,
        sim: &Sim,
    ) {
        if self.exiting || self.capture.is_none() {
            return;
        }
        (
            self.focused,
            self.occluded,
            self.swapchain_occluded,
            self.presented_once,
            self.minimized,
        ) = (foc, occ, false, false, min);
        self.abs_baseline = None;
        self.grab_failure = GrabFailure::None;
        self.sync(h, sim);
    }

    #[inline]
    pub(crate) fn reset_baseline(&mut self) {
        self.abs_baseline = None;
    }

    pub(crate) fn set_focused_without_host(&mut self, focused: bool) {
        if self.exiting {
            return;
        }
        self.abs_baseline = None;
        if focused {
            self.clear_transient_failure();
        }
        self.focused = focused;
        if !focused && self.capture.is_some() {
            self.clear_active_status();
            self.emit_status_if_changed();
        }
    }

    pub(crate) fn on_focus_changed<H: CursorHost + ?Sized>(&mut self, foc: bool, h: &H, sim: &Sim) {
        if self.exiting {
            return;
        }
        self.abs_baseline = None;
        if foc {
            self.clear_transient_failure();
        }
        self.focused = foc;
        if !foc && self.capture.is_some() {
            // Release unconditionally on focus loss so platforms with global cursor
            // state (e.g. macOS display-cursor dissociation) never stay trapped.
            self.release_cursor(h, true);
            if let Some(capture) = self.capture.as_mut() {
                self.status.requested = (capture.policy)(sim);
            }
            if self.status.requested == PointerCaptureMode::Absolute {
                self.grab_failure = GrabFailure::None;
                self.status.error = None;
            }
            self.emit_status_if_changed();
            return;
        }
        self.sync(h, sim);
    }

    fn set_gate<H: CursorHost + ?Sized>(&mut self, is_min: bool, val: bool, h: &H, sim: &Sim) {
        if self.exiting {
            return;
        }
        let slot = if is_min {
            &mut self.minimized
        } else {
            &mut self.occluded
        };
        if val {
            self.abs_baseline = None;
        }
        *slot = val;
        self.sync(h, sim);
    }

    pub(crate) fn on_occluded_changed<H: CursorHost + ?Sized>(
        &mut self,
        occ: bool,
        h: &H,
        s: &Sim,
    ) {
        if self.exiting {
            return;
        }
        if !occ {
            self.swapchain_occluded = false;
            self.clear_transient_failure();
        }
        self.set_gate(false, occ, h, s);
    }

    pub(crate) fn on_surface_resized<H: CursorHost + ?Sized>(&mut self, min: bool, h: &H, s: &Sim) {
        if self.exiting {
            return;
        }
        if !min {
            self.clear_transient_failure();
        }
        self.set_gate(true, min, h, s);
    }

    pub(crate) fn on_swapchain_occluded<H: CursorHost + ?Sized>(&mut self, host: &H, sim: &Sim) {
        if self.exiting {
            return;
        }
        self.abs_baseline = None;
        self.swapchain_occluded = true;
        self.sync(host, sim);
    }

    pub(crate) fn on_frame_presented<H: CursorHost + ?Sized>(&mut self, host: &H, sim: &Sim) {
        if self.exiting {
            return;
        }
        let was_occ = std::mem::take(&mut self.swapchain_occluded);
        let first = !std::mem::replace(&mut self.presented_once, true);
        if was_occ || first {
            self.clear_transient_failure();
        }
        self.sync(host, sim);
    }

    pub(crate) fn sync<H: CursorHost + ?Sized>(&mut self, host: &H, sim: &Sim) {
        if self.exiting {
            return;
        }
        let Some(capture) = self.capture.as_mut() else {
            return;
        };
        let requested = (capture.policy)(sim);
        let can_capture =
            self.focused && !self.occluded && !self.swapchain_occluded && !self.minimized;
        self.status.requested = requested;

        if !can_capture || requested == PointerCaptureMode::Absolute {
            if requested == PointerCaptureMode::Absolute {
                self.grab_failure = GrabFailure::None;
            }
            self.release_cursor(host, false);
            self.emit_status_if_changed();
            return;
        }
        if !self.status.relative_active && self.grab_failure == GrabFailure::None {
            self.try_acquire_grab(host);
        }
        self.emit_status_if_changed();
    }

    pub(crate) fn on_cursor_moved(&mut self, x: f64, y: f64) -> Option<PlatformEvent> {
        let ok = !self.exiting && self.focused && !self.status.relative_active;
        if !ok || !x.is_finite() || !y.is_finite() {
            return None;
        }
        let (dx, dy) = self.abs_baseline.map_or((0.0, 0.0), |(px, py)| {
            (canon_zero((x - px) as f32), canon_zero((y - py) as f32))
        });
        let pos = (canon_zero(x as f32), canon_zero(y as f32));
        if !pos.0.is_finite() || !pos.1.is_finite() || !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        self.abs_baseline = Some((x, y));
        self.last_cursor_pos = pos;
        Some(PlatformEvent::MouseMove {
            pos,
            delta: (dx, dy),
        })
    }

    pub(crate) fn on_device_mouse_motion(&mut self, dx: f64, dy: f64) -> Option<PlatformEvent> {
        let ok =
            !self.exiting && self.capture.is_some() && self.focused && self.status.relative_active;
        if !ok || !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        let delta = (canon_zero(dx as f32), canon_zero(dy as f32));
        if !delta.0.is_finite() || !delta.1.is_finite() || delta == (0.0, 0.0) {
            return None;
        }
        Some(PlatformEvent::MouseMove {
            pos: self.last_cursor_pos,
            delta,
        })
    }

    pub(crate) fn release_on_exit<H: CursorHost + ?Sized>(&mut self, host: &H) {
        if self.exiting {
            return;
        }
        self.exiting = true;
        if self.capture.is_none() {
            return;
        }
        self.abs_baseline = None;
        self.grab_failure = GrabFailure::None;
        self.release_cursor(host, true);
        if !std::thread::panicking() {
            self.emit_status_if_changed();
        }
    }

    fn try_acquire_grab<H: CursorHost + ?Sized>(&mut self, host: &H) {
        let l_err = match host.set_cursor_grab(CursorGrabMode::Locked) {
            Ok(()) => return self.mark_captured(host, PointerGrabMode::Locked),
            Err(err) => err,
        };
        let c_err = match host.set_cursor_grab(CursorGrabMode::Confined) {
            Ok(()) => return self.mark_captured(host, PointerGrabMode::Confined),
            Err(err) => err,
        };
        // Never leave the user trapped with a hidden cursor when both grabs fail.
        let _ = host.set_cursor_grab(CursorGrabMode::None);
        host.set_cursor_visible(true);
        let err = combine_grab_errors(l_err, c_err);
        let is_ns = matches!(err, PointerCaptureError::NotSupported);
        self.grab_failure = if is_ns {
            GrabFailure::NotSupported
        } else {
            GrabFailure::Transient
        };
        self.clear_active_status();
        self.status.error = Some(err);
    }

    fn mark_captured<H: CursorHost + ?Sized>(&mut self, host: &H, mode: PointerGrabMode) {
        host.set_cursor_visible(false);
        let s = &mut self.status;
        (s.active_grab, s.cursor_visible, s.relative_active, s.error) = (mode, false, true, None);
        self.grab_failure = GrabFailure::None;
        self.abs_baseline = None;
    }

    fn release_cursor<H: CursorHost + ?Sized>(&mut self, host: &H, force: bool) {
        let s = &self.status;
        let was_active =
            s.active_grab != PointerGrabMode::None || !s.cursor_visible || s.relative_active;
        if force || was_active {
            let _ = host.set_cursor_grab(CursorGrabMode::None);
            host.set_cursor_visible(true);
            if was_active {
                self.abs_baseline = None;
            }
        }
        self.clear_active_status();
    }

    fn clear_active_status(&mut self) {
        let s = &mut self.status;
        (s.active_grab, s.cursor_visible, s.relative_active) = (PointerGrabMode::None, true, false);
        if self.grab_failure != GrabFailure::NotSupported {
            s.error = None;
        }
    }

    fn emit_status_if_changed(&mut self) {
        if self.last_emitted_status == self.status {
            return;
        }
        self.last_emitted_status = self.status.clone();
        if let Some(c) = self.capture.as_mut()
            && let Some(on_status) = c.on_status.as_mut()
        {
            on_status(&self.status);
        }
    }
}

#[cfg(test)]
pub(crate) use tests::test_rig;

#[cfg(test)]
mod tests {
    use super::{
        CursorGrabMode as G, GrabAttemptError as GE, PointerCaptureError as E,
        PointerCaptureMode as M, PointerGrabMode as PG, *,
    };
    use crate::session::{LiveSession, PlatformConfig};
    use scrim_core::{App, Bindings, Config, Sink};
    use std::{cell::Cell, cell::RefCell, rc::Rc};

    type Log = Rc<RefCell<Vec<PointerCaptureStatus>>>;
    type R = RefCell<Result<(), GE>>;
    type RigT = (LiveSession, Rc<Cell<M>>, Log, Host, PointerInputController);
    pub(crate) struct Host(RefCell<Vec<G>>, RefCell<Vec<bool>>, R, R);
    impl Default for Host {
        fn default() -> Self {
            Self::new(Ok(()), Ok(()))
        }
    }
    impl Host {
        fn new(l: Result<(), GE>, c: Result<(), GE>) -> Self {
            Self(Default::default(), Default::default(), l.into(), c.into())
        }
        pub(crate) fn is(&self, g: &[G], v: &[bool]) {
            let (mut a, mut b) = (self.0.borrow_mut(), self.1.borrow_mut());
            assert_eq!(
                (std::mem::take(&mut *a), std::mem::take(&mut *b)),
                (g.to_vec(), v.to_vec())
            );
        }
        fn clr(&self) {
            self.0.borrow_mut().clear();
            self.1.borrow_mut().clear();
        }
    }
    impl CursorHost for Host {
        fn set_cursor_grab(&self, m: G) -> Result<(), GE> {
            self.0.borrow_mut().push(m);
            match m {
                G::None => Ok(()),
                G::Locked => self.2.borrow().clone(),
                G::Confined => self.3.borrow().clone(),
            }
        }
        fn set_cursor_visible(&self, v: bool) {
            self.1.borrow_mut().push(v);
        }
    }
    fn look_session() -> LiveSession {
        let mut a = App::new();
        a.tick_hz = 30;
        a.action_delta("look_x", "t")
            .action("cursor_x", "x")
            .action("fire", "f");
        let b = Bindings::parse("[action.look_x]\nmouse=\"dx\"\n[action.cursor_x]\nmouse=\"x\"\n[action.fire]\nkeys=[\"Space\",\"Mouse0\"]").unwrap();
        let cfg = PlatformConfig {
            initial_size: (320, 240),
            ..Default::default()
        };
        LiveSession::new(a.build(&Config::default()).unwrap(), b, &cfg).unwrap()
    }
    fn rig(mode: M, l: Result<(), GE>, cf: Result<(), GE>) -> RigT {
        let (s, m, log, h, mut c) = test_rig(mode, l, cf);
        c.init_from_window(true, false, false, &h, s.sim());
        (s, m, log, h, c)
    }
    pub(crate) fn test_rig(mode: M, l: Result<(), GE>, cf: Result<(), GE>) -> RigT {
        let (m, log, s) = (Rc::new(Cell::new(mode)), Log::default(), look_session());
        let (mc, lc) = (m.clone(), log.clone());
        let cap = PointerCapture::new(move |_| mc.get())
            .with_status_observer(move |st| lc.borrow_mut().push(st.clone()));
        assert!(format!("{cap:?}").contains("has_status_observer: true"));
        (
            s,
            m,
            log,
            Host::new(l, cf),
            PointerInputController::new(Some(cap)),
        )
    }
    fn st(log: &Log, req: M, g: PG, err: Option<E>) {
        let b = log.borrow();
        let s = b.last().unwrap();
        assert_eq!(
            (
                s.requested,
                s.active_grab,
                s.cursor_visible,
                s.relative_active,
                &s.error
            ),
            (req, g, g == PG::None, g != PG::None, &err)
        );
    }
    fn cm(c: &mut PointerInputController, x: f64, y: f64, pos: (f32, f32), delta: (f32, f32)) {
        assert_eq!(
            c.on_cursor_moved(x, y),
            Some(PlatformEvent::MouseMove { pos, delta })
        );
    }
    #[test]
    fn issue_252_repro_continuous_relative_look_without_cursor_writes() {
        let (mut s, m, log, h, mut c) = rig(M::Absolute, Ok(()), Ok(()));
        h.is(&[], &[]);
        assert!(log.borrow().is_empty());
        let ev = c.on_cursor_moved(319.0, 120.0).unwrap();
        s.handle_event(ev).unwrap();
        let fx = s.sim().level("cursor_x");
        assert!((fx - (319.0 / 320.0)).abs() < 1e-5);
        m.set(M::Relative);
        c.sync(&h, s.sim());
        h.is(&[G::Locked], &[false]);
        for _ in 0..4 {
            assert!(c.on_cursor_moved(319.0, 120.0).is_none());
            let ev = c.on_device_mouse_motion(180.0, 0.0).unwrap();
            s.handle_event(ev).unwrap();
        }
        assert!(s.sim().action("look_x") == 720.0 && s.sim().level("cursor_x") == fx);
        s.step_frame(1.0 / 30.0).unwrap();
        assert_eq!(s.sim().action("look_x"), 0.0);
    }
    #[test]
    fn relative_mode_suppresses_moving_cursor_moved_and_prevents_double_counting() {
        let (_, _, _, _, mut c) = rig(M::Relative, Ok(()), Ok(()));
        assert!(c.on_cursor_moved(10.0, 10.0).is_none() && c.on_cursor_moved(90.0, 50.0).is_none());
        let cases = [
            (5.0, -3.0, 5.0_f32, -3.0_f32),
            (-0.0, 2.0, 0.0, 2.0),
            (2.0, -0.0, 2.0, 0.0),
            (-1e-320, 2.0, 0.0, 2.0),
            (2.0, -1e-320, 2.0, 0.0),
        ];
        for (x, y, ex, ey) in cases {
            let Some(PlatformEvent::MouseMove {
                pos: (0.0, 0.0),
                delta: (dx, dy),
            }) = c.on_device_mouse_motion(x, y)
            else {
                panic!()
            };
            assert!(dx.to_bits() == ex.to_bits() && dy.to_bits() == ey.to_bits());
        }
    }
    #[test]
    fn focus_loss_resets_baseline_releases_and_reacquires_when_still_relative() {
        let (mut s, m, log, h, mut c) = rig(M::Absolute, Ok(()), Ok(()));
        let _ = c.on_cursor_moved(100.0, 100.0).unwrap();
        m.set(M::Relative);
        c.sync(&h, s.sim());
        assert!(c.on_device_mouse_motion(12.0, 0.0).is_some());
        h.clr();
        s.handle_event(PlatformEvent::Focused(false)).unwrap();
        c.on_focus_changed(false, &h, s.sim());
        h.is(&[G::None], &[true]);
        assert!(c.on_device_mouse_motion(50.0, 0.0).is_none());
        st(&log, M::Relative, PG::None, None);
        m.set(M::Absolute);
        s.handle_event(PlatformEvent::Focused(true)).unwrap();
        c.on_focus_changed(true, &h, s.sim());
        h.is(&[], &[]);
        cm(&mut c, 600.0, 400.0, (600.0, 400.0), (0.0, 0.0));
        cm(&mut c, 610.0, 405.0, (610.0, 405.0), (10.0, 5.0));
        m.set(M::Relative);
        c.sync(&h, s.sim());
        c.on_focus_changed(false, &h, s.sim());
        h.clr();
        c.on_focus_changed(true, &h, s.sim());
        h.is(&[G::Locked], &[false]);
        assert!(c.on_device_mouse_motion(3.0, -1.0).is_some());
    }
    #[test]
    fn fallback_chain_deduplication_and_retry_on_toggle_or_focus() {
        let os = || Err(GE::Os("not viewable".into()));
        let ns = GE::NotSupported;
        let all: [G; 3] = [G::Locked, G::Confined, G::None];
        for (lk, cf, gn, vis, act, err) in [
            (Ok(()), Ok(()), 1, false, PG::Locked, None),
            (Err(ns.clone()), Ok(()), 2, false, PG::Confined, None),
            (
                Err(ns.clone()),
                Err(ns),
                3,
                true,
                PG::None,
                Some(E::NotSupported),
            ),
        ] {
            let (s, _, log, h, mut c) = rig(M::Relative, lk, cf);
            h.is(&all[..gn], &[vis]);
            c.sync(&h, s.sim());
            h.is(&[], &[]);
            assert_eq!(log.borrow().len(), 1);
            st(&log, M::Relative, act, err);
            if act == PG::None {
                assert!(c.on_cursor_moved(20.0, 30.0).is_some());
            }
        }
        assert_eq!(
            map_external_error(ExternalError::Ignored),
            GE::Os("cursor grab request ignored by platform".into())
        );
        let e1 = combine_grab_errors(GE::NotSupported, GE::Os("denied".into()));
        let e2 = combine_grab_errors(GE::Os("busy".into()), GE::NotSupported);
        assert!(
            e1 == E::Failed("Locked unsupported; Confined: denied".into())
                && e2 == E::Failed("Locked: busy; Confined unsupported".into())
        );
        let (s, m, log, h, mut c) = rig(M::Relative, os(), os());
        assert!(format!("{}", log.borrow()[0].error.as_ref().unwrap()).contains("not viewable"));
        *h.2.borrow_mut() = Ok(());
        h.clr();
        for md in [M::Absolute, M::Relative] {
            m.set(md);
            c.sync(&h, s.sim());
        }
        h.is(&[G::Locked], &[false]);
        assert!(log.borrow().last().unwrap().relative_active);
        for (res, want) in [(os(), false), (Ok(()), true)] {
            c.on_focus_changed(false, &h, s.sim());
            *h.2.borrow_mut() = res;
            c.on_focus_changed(true, &h, s.sim());
            assert_eq!(log.borrow().last().unwrap().relative_active, want);
        }
    }
    #[test]
    fn transient_os_failure_retries_without_spamming_not_supported() {
        let os = || Err(GE::Os("not viewable".into()));
        for k in 0..5 {
            let (s, _, log, h, mut c) = rig(M::Relative, os(), os());
            assert!(matches!(
                log.borrow().last().unwrap().error,
                Some(E::Failed(_))
            ));
            if k == 4 {
                h.clr();
                c.on_frame_presented(&h, s.sim());
                h.is(&[G::Locked, G::Confined, G::None], &[true]);
                *h.2.borrow_mut() = Ok(());
                let n = log.borrow().len();
                for _ in 0..3 {
                    c.on_frame_presented(&h, s.sim());
                }
                h.is(&[], &[]);
                assert_eq!(log.borrow().len(), n);
                c.on_swapchain_occluded(&h, s.sim());
                h.is(&[], &[]);
                c.on_frame_presented(&h, s.sim());
            } else {
                *h.2.borrow_mut() = Ok(());
                h.clr();
                match k {
                    0 => c.on_focus_changed(true, &h, s.sim()),
                    1 => c.on_occluded_changed(false, &h, s.sim()),
                    2 => c.on_surface_resized(false, &h, s.sim()),
                    _ => c.on_frame_presented(&h, s.sim()),
                }
            }
            h.is(&[G::Locked], &[false]);
            st(&log, M::Relative, PG::Locked, None);
        }
        for unfocused_reset in [false, true] {
            let ns = GE::NotSupported;
            let (s, m, log, h, mut c) = rig(M::Relative, Err(ns.clone()), Err(ns));
            let n = log.borrow().len();
            st(&log, M::Relative, PG::None, Some(E::NotSupported));
            *h.2.borrow_mut() = Ok(());
            h.clr();
            let sim = s.sim();
            for op in [0u8, 1, 2, 3, 6, 0, 4, 2, 5, 1, 6] {
                match op {
                    0 => c.on_focus_changed(true, &h, sim),
                    1 => c.on_surface_resized(false, &h, sim),
                    2 => c.on_occluded_changed(false, &h, sim),
                    3 => c.on_swapchain_occluded(&h, sim),
                    4 => c.on_occluded_changed(true, &h, sim),
                    5 => c.on_surface_resized(true, &h, sim),
                    _ => c.on_frame_presented(&h, sim),
                }
            }
            h.is(&[], &[]);
            c.on_focus_changed(false, &h, sim);
            h.is(&[G::None], &[true]);
            c.on_focus_changed(true, &h, sim);
            h.is(&[], &[]);
            assert_eq!(log.borrow().len(), n);
            st(&log, M::Relative, PG::None, Some(E::NotSupported));
            m.set(M::Absolute);
            if unfocused_reset {
                c.on_focus_changed(false, &h, sim);
                h.is(&[G::None], &[true]);
                st(&log, M::Absolute, PG::None, None);
                m.set(M::Relative);
                c.on_focus_changed(true, &h, sim);
            } else {
                c.sync(&h, sim);
                st(&log, M::Absolute, PG::None, None);
                m.set(M::Relative);
                c.sync(&h, sim);
            }
            h.is(&[G::Locked], &[false]);
            st(&log, M::Relative, PG::Locked, None);
        }
    }
    #[test]
    fn swapchain_occluded_waits_for_presented_or_unoccluded() {
        let (s, _, log, h, mut c) = rig(M::Relative, Ok(()), Ok(()));
        h.is(&[G::Locked], &[false]);
        c.on_swapchain_occluded(&h, s.sim());
        h.is(&[G::None], &[true]);
        assert!(
            !c.occluded && c.swapchain_occluded && c.on_device_mouse_motion(10.0, 0.0).is_none()
        );
        c.on_focus_changed(true, &h, s.sim());
        c.on_surface_resized(false, &h, s.sim());
        c.sync(&h, s.sim()); // Skipped/TimedOut must not clear swapchain_occluded
        h.is(&[], &[]);
        assert!(c.swapchain_occluded);
        st(&log, M::Relative, PG::None, None);
        c.on_frame_presented(&h, s.sim());
        h.is(&[G::Locked], &[false]);
        st(&log, M::Relative, PG::Locked, None);
        c.on_swapchain_occluded(&h, s.sim());
        h.clr();
        c.on_occluded_changed(false, &h, s.sim());
        h.is(&[G::Locked], &[false]);
        assert!(!c.swapchain_occluded);
    }
    #[test]
    fn minimize_occlusion_cursor_left_and_release_on_exit() {
        let (s, m, log, h, mut c) = rig(M::Relative, Ok(()), Ok(()));
        for min in [true, false] {
            h.clr();
            c.set_gate(min, true, &h, s.sim());
            h.is(&[G::None], &[true]);
            assert!(c.on_device_mouse_motion(10.0, -5.0).is_none());
            c.set_gate(min, false, &h, s.sim());
            h.is(&[G::Locked], &[false]);
        }
        m.set(M::Absolute);
        c.sync(&h, s.sim());
        cm(&mut c, 50.0, 50.0, (50.0, 50.0), (0.0, 0.0));
        c.reset_baseline();
        cm(&mut c, 200.0, 150.0, (200.0, 150.0), (0.0, 0.0));
        m.set(M::Relative);
        c.sync(&h, s.sim());
        h.clr();
        let before = log.borrow().len();
        c.release_on_exit(&h);
        h.is(&[G::None], &[true]);
        let after = log.borrow().len();
        assert_eq!(after, before + 1);
        let sim = s.sim();
        c.init_from_window(true, false, false, &h, sim);
        c.sync(&h, sim);
        c.on_focus_changed(true, &h, sim);
        c.on_occluded_changed(false, &h, sim);
        c.on_surface_resized(false, &h, sim);
        c.on_swapchain_occluded(&h, sim);
        c.on_frame_presented(&h, sim);
        assert!(
            c.on_device_mouse_motion(10.0, 0.0).is_none()
                && c.on_cursor_moved(10.0, 20.0).is_none()
        );
        c.release_on_exit(&h);
        h.is(&[], &[]);
        assert_eq!(log.borrow().len(), after);
    }
    #[test]
    fn panic_in_status_observer_still_releases_cursor_in_drop() {
        struct DropGuard<'a>(PointerInputController, &'a Host);
        impl Drop for DropGuard<'_> {
            fn drop(&mut self) {
                self.0.release_on_exit(self.1);
            }
        }
        let (s, h) = (look_session(), Host::default());
        let cap = PointerCapture::new(|_| M::Relative).with_status_observer(|_| panic!("boom"));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = DropGuard(PointerInputController::new(Some(cap)), &h);
            g.0.init_from_window(true, false, false, g.1, s.sim());
        }));
        assert!(res.is_err());
        h.is(&[G::Locked, G::None], &[false, true]);
    }
    #[test]
    fn non_finite_overflow_zero_delta_and_noop_default() {
        let (s, h) = (look_session(), Host::default());
        let mut n = PointerInputController::new(None);
        n.init_from_window(true, false, false, &h, s.sim());
        n.sync(&h, s.sim());
        n.on_focus_changed(false, &h, s.sim());
        n.on_focus_changed(true, &h, s.sim());
        h.is(&[], &[]);
        assert!(n.on_device_mouse_motion(10.0, 5.0).is_none());
        let Some(PlatformEvent::MouseMove {
            pos: (px, py),
            delta: (dx, dy),
        }) = n.on_cursor_moved(-0.0, -0.0)
        else {
            panic!()
        };
        assert!([px, py, dx, dy].iter().all(|v| v.to_bits() == 0));
        n.reset_baseline();
        cm(&mut n, 10.0, 20.0, (10.0, 20.0), (0.0, 0.0));
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            assert!(n.on_cursor_moved(x, 0.0).is_none());
        }
        cm(&mut n, 15.0, 25.0, (15.0, 25.0), (5.0, 5.0));
        cm(&mut n, -2e38, 0.0, (-2e38, 0.0), (-2e38, -25.0));
        assert!(n.on_cursor_moved(2e38, 0.0).is_none());
        cm(&mut n, -2e38, 0.0, (-2e38, 0.0), (0.0, 0.0));
        n.release_on_exit(&h);
        assert!(n.on_cursor_moved(10.0, 20.0).is_none());
        let (_, _, _, _, mut c) = rig(M::Relative, Ok(()), Ok(()));
        let bad = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e300,
            0.0,
            -0.0,
            1e-320,
            -1e-320,
        ];
        for d in bad {
            assert!(
                c.on_device_mouse_motion(d, 0.0).is_none()
                    && c.on_device_mouse_motion(0.0, d).is_none()
            );
        }
    }
}
