//! Exhaustive integration and negative tests for Scrim's live control protocol
//! (P0 #7b): loopback-only TCP NDJSON JSON-RPC 2.0 (`--serve`), server socket
//! timeouts, MCP NDJSON stdio (`--mcp`, `2025-06-18` / `2025-03-26` / `2024-11-05`),
//! one-shot `ctl` (including `--param-str`), interactive `attach` REPL, bounded
//! framing (split-chunk CRLF), host vs. sim pause hash semantics, confined
//! symlink-free snapshot/restore files + slots + hex, atomic restore failures,
//! CLI validation, `SKILL.md` error-code parity, and zero-trailing-stdout
//! `Host::delegate_stdio`.

#![forbid(unsafe_code)]

use scrim::{
    CONTROL_METHODS, ControlMeta, ControlState, ERROR_CODES, Game, LineRead, MAX_CONTROL_GET_PATHS,
    MAX_CONTROL_LINE_BYTES, MAX_CONTROL_STEP_TICKS, MAX_SNAPSHOT_SLOTS, MAX_SNAPSHOT_SLOTS_BYTES,
    attach_repl_io, ctl_call, exec, handle_request, read_bounded_line, serve_mcp_io,
    serve_tcp_on_listener, serve_tcp_on_listener_with_timeout, validate_loopback_addr,
};
use scrim_core::glam::Vec2;
use scrim_core::{App, Config, Ctx, Error, Plugin, Time, Value, reflect, reflect_enum};
use scrim_math::dmath;
use serde_json::json;
use std::collections::VecDeque;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "scrim_ctrl_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Custom `BufRead` yielding explicit chunks to test split-chunk CRLF boundaries.
struct ChunkedReader {
    chunks: VecDeque<Vec<u8>>,
    cur: Vec<u8>,
    pos: usize,
}

impl ChunkedReader {
    fn new(chunks: &[&[u8]]) -> Self {
        Self {
            chunks: chunks.iter().map(|c| c.to_vec()).collect(),
            cur: Vec::new(),
            pos: 0,
        }
    }
}

impl Read for ChunkedReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let buf = self.fill_buf()?;
        let n = buf.len().min(out.len());
        out[..n].copy_from_slice(&buf[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for ChunkedReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        while self.pos >= self.cur.len() {
            match self.chunks.pop_front() {
                Some(next) => {
                    self.cur = next;
                    self.pos = 0;
                }
                None => return Ok(&[]),
            }
        }
        Ok(&self.cur[self.pos..])
    }

    fn consume(&mut self, amt: usize) {
        self.pos = self.pos.saturating_add(amt).min(self.cur.len());
    }
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|x| (*x).to_string()).collect()
}

reflect_enum! {
    pub enum Mode {
        Idle,
        Boost,
    }
}

reflect! {
    pub struct Bot {
        pub pos: Vec2 ["m"] [-1000.0..=1000.0] = Vec2::ZERO,
        pub energy: f32 ["pct"] [0.0..=100.0] = 100.0,
        pub mode: Mode = Mode::Idle,
    }
}

reflect! {
    pub struct SimStats {
        pub ticks_active: u32 = 0,
        pub thrust_ticks: u32 = 0,
        pub armed: bool = false,
        pub bonus: f32 [-100.0..=100.0] = 0.0,
    }
}

reflect! {
    pub struct OrderCmd {
        pub mode: Mode = Mode::Boost,
        pub delta: f32 [-10.0..=10.0] = 0.0,
        pub arm: bool = false,
    }
}

fn bot_init(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let e = ctx.spawn()?;
    ctx.insert(
        e,
        Bot {
            pos: Vec2::new(1.0, 2.0),
            ..Bot::default()
        },
    )?;
    Ok(())
}

fn bot_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let thrust = ctx.action("thrust") > 0.5;
    let mut stats = ctx.res_mut::<SimStats>()?;
    let mut cmd_mode = None;
    let mut cmd_delta = 0.0_f32;
    for rec in ctx.commands::<OrderCmd>()? {
        cmd_mode = Some(rec.command.mode);
        cmd_delta = dmath::clamp(cmd_delta + rec.command.delta, -50.0, 50.0);
        if rec.command.arm {
            stats.armed = true;
        }
    }
    stats.bonus = dmath::clamp(stats.bonus + cmd_delta, -100.0, 100.0);
    if dt > 0.0 {
        stats.ticks_active = stats.ticks_active.saturating_add(1);
        if thrust {
            stats.thrust_ticks = stats.thrust_ticks.saturating_add(1);
        }
        drop(stats);
        let speed = if thrust { 5.0_f32 } else { 1.0_f32 };
        let mut bots = ctx.write::<Bot>()?;
        for (_e, mut b) in bots.iter_mut() {
            if let Some(m) = cmd_mode {
                b.mode = m;
            }
            b.pos.x = dmath::clamp(b.pos.x + speed * dt, -1000.0, 1000.0);
        }
    }
    Ok(())
}

fn build_bot_plugin(app: &mut App) {
    app.component::<Bot>()
        .resource(SimStats::default())
        .action("thrust", "Hold to accelerate bot")
        .command::<OrderCmd>("Change mode, bonus, and arming");
    app.system("bot::init", bot_init).writes::<Bot>();
    app.system("bot::step", bot_step)
        .writes::<SimStats>()
        .writes::<Bot>();
    app.schedule(
        r#"
        startup = ["bot::init"]
        [[tick]]
        name = "bot::step"
        "#,
    )
    .unwrap();
}

static BOT_PLUGIN: Plugin = Plugin {
    name: "bot",
    doc: "Test bot simulation plugin for live control protocol tests",
    build: build_bot_plugin,
    methods: &[],
    assertions: &[],
};

static TEST_GAME: Game = Game {
    name: "ctrl-test",
    doc: "Live control protocol test game",
    plugins: &[&BOT_PLUGIN],
    verbs: &[],
    root: ".",
};

fn make_control_state_with_root(seed: u64, snapshot_root: Option<PathBuf>) -> ControlState {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&BOT_PLUGIN);
    let cfg = Config {
        seed,
        ..Config::default()
    };
    let schema_json = app.describe(&cfg.overrides).unwrap();
    let sim = app.build(&cfg).unwrap();
    ControlState::new(
        sim,
        ControlMeta {
            scenario_path: "scenarios/ctrl.toml".into(),
            scenario_name: "ctrl".into(),
            tick_hz: 60,
            parallel: false,
            schema_json,
            snapshot_root,
        },
    )
}

fn make_control_state(seed: u64) -> ControlState {
    make_control_state_with_root(seed, None)
}

fn rpc(state: &mut ControlState, id: i64, method: &str, params: Value) -> Value {
    let line = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    }))
    .unwrap();
    handle_request(state, &line).expect("request with id must yield response")
}

#[test]
fn validate_loopback_addr_enforces_numeric_loopback_only() {
    for good in [
        "127.0.0.1:0",
        "127.0.0.1:9000",
        "127.0.0.2:8080",
        "[::1]:0",
        "[::1]:9000",
    ] {
        let parsed =
            validate_loopback_addr(good).unwrap_or_else(|e| panic!("expected ok for {good}: {e}"));
        assert!(parsed.ip().is_loopback());
    }

    for bad in [
        "",
        " ",
        "127.0.0.1",
        " 127.0.0.1:9000",
        "127.0.0.1:9000 ",
        "localhost:9000",
        "0.0.0.0:9000",
        "[::]:9000",
        "[::ffff:127.0.0.1]:9000",
        "192.168.1.10:9000",
        "10.0.0.1:9000",
        "example.com:9000",
    ] {
        let err = validate_loopback_addr(bad).expect_err(&format!("must reject {bad:?}"));
        assert_eq!(err.code, "E-CONTROL", "wrong code for {bad:?}: {err}");
    }

    // Port 0 is rejected by client connect_loopback via ctl_call.
    let err = ctl_call("127.0.0.1:0", "status", json!({}), 1_000).unwrap_err();
    assert_eq!(err.code, "E-CONTROL");
}

#[test]
fn read_bounded_line_enforces_limit_split_crlf_eof_and_utf8() {
    let mut empty = Cursor::new(Vec::<u8>::new());
    assert_eq!(read_bounded_line(&mut empty, 16).unwrap(), LineRead::Eof);

    let mut lines = Cursor::new(b"hello\nworld\r\nexact10byt\r\n0123456789\n".to_vec());
    assert_eq!(
        read_bounded_line(&mut lines, 10).unwrap(),
        LineRead::Line("hello".into())
    );
    assert_eq!(
        read_bounded_line(&mut lines, 10).unwrap(),
        LineRead::Line("world".into())
    );
    assert_eq!(
        read_bounded_line(&mut lines, 10).unwrap(),
        LineRead::Line("exact10byt".into())
    );
    assert_eq!(
        read_bounded_line(&mut lines, 10).unwrap(),
        LineRead::Line("0123456789".into())
    );
    assert_eq!(read_bounded_line(&mut lines, 10).unwrap(), LineRead::Eof);

    // Split-chunk exact-limit CRLF cases (P1-1 regression).
    let mut split1 = ChunkedReader::new(&[b"0123456789\r", b"\n"]);
    assert_eq!(
        read_bounded_line(&mut split1, 10).unwrap(),
        LineRead::Line("0123456789".into())
    );
    let mut split2 = ChunkedReader::new(&[b"0123456789", b"\r", b"\n"]);
    assert_eq!(
        read_bounded_line(&mut split2, 10).unwrap(),
        LineRead::Line("0123456789".into())
    );
    // Exact-limit trailing CR at EOF without LF.
    let mut eof_cr = ChunkedReader::new(&[b"0123456789\r"]);
    assert_eq!(
        read_bounded_line(&mut eof_cr, 10).unwrap(),
        LineRead::Line("0123456789".into())
    );
    // 10 bytes + CR followed by non-LF byte exceeds limit -> TooLong.
    let mut over_cr = ChunkedReader::new(&[b"0123456789\r", b"x\n"]);
    assert_eq!(
        read_bounded_line(&mut over_cr, 10).unwrap(),
        LineRead::TooLong
    );

    // 11 bytes + newline returns TooLong immediately.
    let mut over = Cursor::new(b"0123456789X\nafter\n".to_vec());
    assert_eq!(read_bounded_line(&mut over, 10).unwrap(), LineRead::TooLong);

    // Huge stream with no newline returns TooLong immediately without unbounded allocation.
    let mut huge = Cursor::new(vec![b'a'; 64 * 1024]);
    assert_eq!(
        read_bounded_line(&mut huge, 128).unwrap(),
        LineRead::TooLong
    );

    // Invalid UTF-8 returns E-CONTROL.
    let mut bad_utf8 = Cursor::new(vec![0xff, 0xfe, b'\n']);
    let err = read_bounded_line(&mut bad_utf8, 32).unwrap_err();
    assert_eq!(err.code, "E-CONTROL");
}

#[test]
fn control_state_all_13_methods_and_pause_hash_semantics() {
    let tmp = TempDir::new("snap_modes");
    let mut st = make_control_state_with_root(7, Some(tmp.0.clone()));

    // 1. describe
    let desc = rpc(&mut st, 1, "describe", json!({}));
    let desc_methods = desc["result"]["methods"].as_array().unwrap();
    assert_eq!(desc_methods.len(), CONTROL_METHODS.len());
    assert!(
        desc_methods.iter().find(|m| m["name"] == "status").unwrap()["doc"]
            .as_str()
            .unwrap()
            .contains("layout_id")
    );
    assert!(
        desc_methods
            .iter()
            .find(|m| m["name"] == "describe")
            .unwrap()["doc"]
            .as_str()
            .unwrap()
            .contains("layout_id")
    );
    assert!(desc["result"]["schema"]["components"].is_array());
    assert_eq!(desc["result"]["seed"], 7);
    assert_eq!(
        desc["result"]["layout_id"].as_str().unwrap(),
        st.sim().layout_id()
    );

    // 2. status
    let status0 = rpc(&mut st, 2, "status", json!({}));
    let hash0 = status0["result"]["hash"].as_str().unwrap().to_owned();
    assert_eq!(
        status0["result"]["layout_id"].as_str().unwrap(),
        st.sim().layout_id()
    );
    assert_eq!(status0["result"]["tick"], 0);
    assert_eq!(status0["result"]["seed"], 7);
    assert_eq!(status0["result"]["host_paused"], false);
    assert_eq!(status0["result"]["sim_paused"], false);

    // 3. pause(host) MUST NOT modify Time::paused OR Sim::hash()!
    let p_host = rpc(&mut st, 3, "pause", json!({}));
    assert_eq!(p_host["result"]["mode"], "host");
    assert_eq!(p_host["result"]["host_paused"], true);
    assert_eq!(p_host["result"]["sim_paused"], false);
    assert_eq!(p_host["result"]["hash"].as_str().unwrap(), hash0);
    assert!(!st.sim().world.try_resource::<Time>().unwrap().paused);
    assert!(st.host_paused());

    // Invalid pause/resume modes rejected with -32602.
    assert_eq!(
        rpc(&mut st, 300, "pause", json!({ "mode": "bogus" }))["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 301, "resume", json!({ "mode": "bogus" }))["error"]["code"],
        -32602
    );

    // 4. step works even while host_paused == true
    let s1 = rpc(&mut st, 4, "step", json!({ "ticks": 5 }));
    assert_eq!(s1["result"]["tick"], 5);
    assert_eq!(s1["result"]["host_paused"], true);
    assert_eq!(s1["result"]["sim_paused"], false);
    let g_active = rpc(
        &mut st,
        5,
        "get",
        json!({ "path": "sim_stats.ticks_active" }),
    );
    assert_eq!(g_active["result"]["value"], 5);

    // step bounds & invalid numeric forms rejected
    for bad_ticks in [
        json!(0),
        json!(MAX_CONTROL_STEP_TICKS + 1),
        json!(-1),
        json!(1.0),
    ] {
        assert_eq!(
            rpc(&mut st, 6, "step", json!({ "ticks": bad_ticks }))["error"]["code"],
            -32602
        );
    }

    // 5. pause(sim) mutates reflected Time::paused and changes Sim::hash()
    let hash_before_sim_pause = rpc(&mut st, 8, "hash", json!({}))["result"]["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let p_sim = rpc(&mut st, 9, "pause", json!({ "mode": "sim" }));
    assert_eq!(p_sim["result"]["sim_paused"], true);
    assert_ne!(
        p_sim["result"]["hash"].as_str().unwrap(),
        hash_before_sim_pause
    );
    assert!(st.sim().world.try_resource::<Time>().unwrap().paused);

    // Stepping while sim_paused advances tick with dt == 0 so ticks_active stays 5
    let s_paused = rpc(&mut st, 10, "step", json!({ "ticks": 3 }));
    assert_eq!(s_paused["result"]["tick"], 8);
    let g_still_5 = rpc(
        &mut st,
        11,
        "get",
        json!({ "path": "sim_stats.ticks_active" }),
    );
    assert_eq!(g_still_5["result"]["value"], 5);

    // 6. resume: host only, then sim only
    let r_host = rpc(&mut st, 12, "resume", json!({ "mode": "host" }));
    assert_eq!(r_host["result"]["host_paused"], false);
    assert_eq!(r_host["result"]["sim_paused"], true);
    let r_sim = rpc(&mut st, 13, "resume", json!({ "mode": "sim" }));
    assert_eq!(r_sim["result"]["sim_paused"], false);

    // 7. get batch paths + duplicate rejection + cap
    let g_batch = rpc(
        &mut st,
        14,
        "get",
        json!({ "paths": ["sim_stats.ticks_active", "sim_stats.armed"] }),
    );
    assert_eq!(g_batch["result"]["values"]["sim_stats.ticks_active"], 5);
    assert_eq!(g_batch["result"]["values"]["sim_stats.armed"], false);
    assert_eq!(
        rpc(
            &mut st,
            140,
            "get",
            json!({ "paths": ["sim_stats.armed", "sim_stats.armed"] })
        )["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 15, "get", json!({ "path": "a", "paths": ["b"] }))["error"]["code"],
        -32602
    );
    let too_many: Vec<String> = (0..=MAX_CONTROL_GET_PATHS)
        .map(|k| format!("sim_stats.f{k}"))
        .collect();
    assert_eq!(
        rpc(&mut st, 16, "get", json!({ "paths": too_many }))["error"]["code"],
        -32602
    );

    // 8. set + validation
    let set_ok = rpc(
        &mut st,
        17,
        "set",
        json!({ "path": "sim_stats.bonus", "value": 12.5 }),
    );
    assert_eq!(set_ok["result"]["value"], 12.5);
    let set_range = rpc(
        &mut st,
        18,
        "set",
        json!({ "path": "sim_stats.bonus", "value": 999.0 }),
    );
    assert_eq!(set_range["error"]["code"], -32000);
    assert_eq!(set_range["error"]["data"]["code"], "E-RANGE");
    let set_bad_path = rpc(
        &mut st,
        19,
        "set",
        json!({ "path": "no_such.field", "value": 1 }),
    );
    assert_eq!(set_bad_path["error"]["code"], -32000);
    assert_eq!(set_bad_path["error"]["data"]["code"], "E-PATH");

    // 9. input + negative underflow canonicalization (-1e-46 -> +0.0)
    let inp_underflow = rpc(
        &mut st,
        199,
        "input",
        json!({ "action": "thrust", "value": -1e-46_f64 }),
    );
    assert_eq!(
        inp_underflow["result"]["value"].as_f64().unwrap().to_bits(),
        0.0_f64.to_bits(),
        "negative f32 underflow must echo canonical +0.0, not -0.0"
    );
    let inp_ok = rpc(
        &mut st,
        20,
        "input",
        json!({ "action": "thrust", "value": 1.0 }),
    );
    assert_eq!(inp_ok["result"]["action"], "thrust");
    let _ = rpc(&mut st, 21, "step", json!({ "ticks": 2 }));
    assert_eq!(
        rpc(
            &mut st,
            22,
            "get",
            json!({ "path": "sim_stats.thrust_ticks" })
        )["result"]["value"],
        2
    );
    assert_eq!(
        rpc(
            &mut st,
            23,
            "input",
            json!({ "action": "nope", "value": 1.0 })
        )["error"]["data"]["code"],
        "E-PATH"
    );
    assert_eq!(
        rpc(
            &mut st,
            24,
            "input",
            json!({ "action": "thrust", "value": 1e300 })
        )["error"]["code"],
        -32602
    );

    // 10. command + validation (strictly { name, data? })
    let cmd_ok = rpc(
        &mut st,
        25,
        "command",
        json!({ "name": "order_cmd", "data": { "mode": "Boost", "delta": 2.5, "arm": true } }),
    );
    assert_eq!(cmd_ok["result"]["name"], "order_cmd");
    let _ = rpc(&mut st, 26, "step", json!({ "ticks": 1 }));
    assert_eq!(
        rpc(&mut st, 27, "get", json!({ "path": "sim_stats.armed" }))["result"]["value"],
        true
    );
    assert_eq!(
        rpc(&mut st, 28, "get", json!({ "path": "sim_stats.bonus" }))["result"]["value"],
        15.0
    );
    assert_eq!(
        rpc(
            &mut st,
            29,
            "command",
            json!({ "name": "order_cmd", "from": 1 })
        )["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 30, "command", json!({ "name": "ghost_cmd" }))["error"]["data"]["code"],
        "E-PATH"
    );

    // 11 & 12. snapshot + restore across slot, confined relative path, and hex
    let snap_slot = rpc(&mut st, 31, "snapshot", json!({ "slot": "cp0" }));
    let cp_hash = snap_slot["result"]["hash"].as_str().unwrap().to_owned();
    let cp_tick = snap_slot["result"]["tick"].as_u64().unwrap();
    let cp_bytes = snap_slot["result"]["slots_bytes"].as_u64().unwrap();

    // Overwriting existing slot keeps byte accounting accurate.
    let snap_overwrite = rpc(&mut st, 32, "snapshot", json!({ "slot": "cp0" }));
    assert_eq!(
        snap_overwrite["result"]["slots_bytes"].as_u64().unwrap(),
        cp_bytes
    );

    // Relative path confined under snapshot_root (creates nested subdir safely).
    let snap_path = rpc(&mut st, 33, "snapshot", json!({ "path": "sub/state.snap" }));
    assert_eq!(snap_path["result"]["hash"].as_str().unwrap(), cp_hash);

    let snap_hex = rpc(&mut st, 34, "snapshot", json!({ "hex": true }));
    let hex_str = snap_hex["result"]["hex"].as_str().unwrap().to_owned();
    assert!(
        hex_str.starts_with("53435253"),
        "Scrim binary snapshot hex starts with ASCII 'SCRS' (53435253)"
    );

    // Step forward and diverge state.
    let _ = rpc(&mut st, 35, "step", json!({ "ticks": 20 }));
    let diverged = rpc(&mut st, 36, "hash", json!({ "sections": true }));
    assert_ne!(diverged["result"]["hash"].as_str().unwrap(), cp_hash);
    assert!(
        diverged["result"]["sections"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );

    // Restore from slot -> bit-exact match!
    let r_slot = rpc(&mut st, 37, "restore", json!({ "slot": "cp0" }));
    assert_eq!(r_slot["result"]["tick"].as_u64().unwrap(), cp_tick);
    assert_eq!(r_slot["result"]["hash"].as_str().unwrap(), cp_hash);

    // Diverge again and restore from confined relative file path -> bit-exact match!
    let _ = rpc(&mut st, 38, "step", json!({ "ticks": 7 }));
    let r_path = rpc(&mut st, 39, "restore", json!({ "path": "sub/state.snap" }));
    assert_eq!(r_path["result"]["tick"].as_u64().unwrap(), cp_tick);
    assert_eq!(r_path["result"]["hash"].as_str().unwrap(), cp_hash);

    // Diverge again and restore from inline hex -> bit-exact match!
    let _ = rpc(&mut st, 40, "step", json!({ "ticks": 9 }));
    let r_hex = rpc(&mut st, 41, "restore", json!({ "hex": hex_str }));
    assert_eq!(r_hex["result"]["tick"].as_u64().unwrap(), cp_tick);
    assert_eq!(r_hex["result"]["hash"].as_str().unwrap(), cp_hash);

    // Slot count cap (MAX_SNAPSHOT_SLOTS)
    for k in 1..MAX_SNAPSHOT_SLOTS {
        let resp = rpc(
            &mut st,
            100 + k as i64,
            "snapshot",
            json!({ "slot": format!("s{k}") }),
        );
        assert!(resp.get("result").is_some(), "slot s{k} failed: {resp}");
    }
    let overflow = rpc(&mut st, 200, "snapshot", json!({ "slot": "overflow_slot" }));
    assert_eq!(overflow["error"]["code"], -32602);

    // 13. quit
    assert!(!st.quit_requested());
    let q = rpc(&mut st, 201, "quit", json!({}));
    assert_eq!(q["result"]["quitting"], true);
    assert!(st.quit_requested());
}

#[test]
fn snapshot_and_restore_path_confinement_symlinks_and_atomicity() {
    // 1. Session without snapshot_root disables path snapshots/restores with -32602 E-CONTROL.
    let mut disabled = make_control_state(1);
    let e_snap = rpc(&mut disabled, 1, "snapshot", json!({ "path": "a.snap" }));
    assert_eq!(e_snap["error"]["code"], -32602);
    assert_eq!(e_snap["error"]["data"]["code"], "E-CONTROL");
    let e_rest = rpc(&mut disabled, 2, "restore", json!({ "path": "a.snap" }));
    assert_eq!(e_rest["error"]["code"], -32602);
    assert_eq!(e_rest["error"]["data"]["code"], "E-CONTROL");

    // 2. Session with snapshot_root rejects traversal, absolute paths, trailing slashes, dirs, symlinks.
    let tmp = TempDir::new("confinement");
    fs::create_dir_all(tmp.0.join("existing_dir")).unwrap();
    let mut st = make_control_state_with_root(7, Some(tmp.0.clone()));
    let _ = rpc(&mut st, 1, "snapshot", json!({ "path": "good.snap" }));

    for bad_path in [
        "../escape.snap",
        "sub/../../escape.snap",
        "/tmp/absolute.snap",
        "dir/",
        "dir/.",
        ".",
        "existing_dir",
        "",
        " leading.snap",
    ] {
        let r1 = rpc(&mut st, 10, "snapshot", json!({ "path": bad_path }));
        assert_eq!(
            r1["error"]["code"], -32602,
            "snapshot must reject {bad_path:?} with -32602: {r1}"
        );
        assert_eq!(r1["error"]["data"]["code"], "E-CONTROL");
        let r2 = rpc(&mut st, 11, "restore", json!({ "path": bad_path }));
        assert_eq!(
            r2["error"]["code"], -32602,
            "restore must reject {bad_path:?} with -32602: {r2}"
        );
        assert_eq!(r2["error"]["data"]["code"], "E-CONTROL");
    }

    // Leaf symlink & parent symlink rejection on BOTH snapshot and restore (Unix).
    #[cfg(unix)]
    {
        let outside = TempDir::new("outside_target");
        let leaf_link = tmp.0.join("leaf_link.snap");
        std::os::unix::fs::symlink(tmp.0.join("good.snap"), &leaf_link).unwrap();
        let s_leaf = rpc(&mut st, 20, "snapshot", json!({ "path": "leaf_link.snap" }));
        assert_eq!(s_leaf["error"]["code"], -32602);
        assert_eq!(s_leaf["error"]["data"]["code"], "E-CONTROL");
        let r_leaf = rpc(&mut st, 21, "restore", json!({ "path": "leaf_link.snap" }));
        assert_eq!(r_leaf["error"]["code"], -32602);
        assert_eq!(r_leaf["error"]["data"]["code"], "E-CONTROL");

        let dir_link = tmp.0.join("sym_dir");
        std::os::unix::fs::symlink(&outside.0, &dir_link).unwrap();
        let s_dir = rpc(
            &mut st,
            22,
            "snapshot",
            json!({ "path": "sym_dir/evil.snap" }),
        );
        assert_eq!(s_dir["error"]["code"], -32602);
        assert_eq!(s_dir["error"]["data"]["code"], "E-CONTROL");
        assert!(!outside.0.join("evil.snap").exists());

        fs::write(outside.0.join("ext.snap"), b"SCRSNAP1bad").unwrap();
        let r_dir = rpc(
            &mut st,
            23,
            "restore",
            json!({ "path": "sym_dir/ext.snap" }),
        );
        assert_eq!(r_dir["error"]["code"], -32602);
        assert_eq!(r_dir["error"]["data"]["code"], "E-CONTROL");
    }

    // Oversized restore file (> MAX_SNAPSHOT_SLOTS_BYTES) rejected with E-SNAPSHOT without reading into RAM.
    let huge_path = tmp.0.join("huge.snap");
    let huge_file = fs::File::create(&huge_path).unwrap();
    huge_file
        .set_len(MAX_SNAPSHOT_SLOTS_BYTES as u64 + 1024)
        .unwrap();
    drop(huge_file);
    let r_huge = rpc(&mut st, 24, "restore", json!({ "path": "huge.snap" }));
    assert_eq!(r_huge["error"]["code"], -32000);
    assert_eq!(r_huge["error"]["data"]["code"], "E-SNAPSHOT");

    // 3. Failed restore atomicity: corrupt/truncated/wrong-magic payloads leave tick & hash untouched!
    let _ = rpc(&mut st, 30, "step", json!({ "ticks": 6 }));
    let tick_before = st.sim().tick();
    let hash_before = st.sim().hash().unwrap();

    for bad_hex in ["", "deadbeef", "534352534e4150310000"] {
        let resp = rpc(&mut st, 31, "restore", json!({ "hex": bad_hex }));
        assert!(
            resp.get("error").is_some(),
            "expected failure for {bad_hex}"
        );
        if bad_hex == "534352534e4150310000" {
            assert_eq!(resp["error"]["data"]["code"], "E-SNAPSHOT");
            assert!(
                resp["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("SCRSNAP1/SCRSNPT1"),
                "expected legacy format diagnostic for SCRSNAP1 hex, got: {resp}"
            );
        }
        assert_eq!(st.sim().tick(), tick_before);
        assert_eq!(st.sim().hash().unwrap(), hash_before);
    }

    // 4. Restore from a different-seed snapshot updates live seed in status & describe (P1-4).
    let mut other = make_control_state(999);
    let _ = rpc(&mut other, 40, "step", json!({ "ticks": 3 }));
    let seed999_hex = rpc(&mut other, 41, "snapshot", json!({ "hex": true }))["result"]["hex"]
        .as_str()
        .unwrap()
        .to_owned();
    let restored = rpc(&mut st, 42, "restore", json!({ "hex": seed999_hex }));
    assert_eq!(restored["result"]["seed"], 999);
    assert_eq!(rpc(&mut st, 43, "status", json!({}))["result"]["seed"], 999);
    assert_eq!(
        rpc(&mut st, 44, "describe", json!({}))["result"]["seed"],
        999
    );
}

#[test]
fn jsonrpc_protocol_edge_cases_and_notifications() {
    let mut st = make_control_state(11);

    // Parse error -> -32700
    let e_parse = handle_request(&mut st, "{not json").unwrap();
    assert_eq!(e_parse["error"]["code"], -32700);
    assert_eq!(e_parse["id"], Value::Null);

    // Batch array rejected -> -32600
    let e_batch =
        handle_request(&mut st, r#"[{"jsonrpc":"2.0","id":1,"method":"status"}]"#).unwrap();
    assert_eq!(e_batch["error"]["code"], -32600);

    // Bad id types (object, fractional float) -> -32600
    let e_id = handle_request(&mut st, r#"{"jsonrpc":"2.0","id":{},"method":"status"}"#).unwrap();
    assert_eq!(e_id["error"]["code"], -32600);
    let e_frac =
        handle_request(&mut st, r#"{"jsonrpc":"2.0","id":1.5,"method":"status"}"#).unwrap();
    assert_eq!(e_frac["error"]["code"], -32600);

    // Wrong jsonrpc version -> -32600
    let e_ver = handle_request(&mut st, r#"{"jsonrpc":"1.0","id":1,"method":"status"}"#).unwrap();
    assert_eq!(e_ver["error"]["code"], -32600);

    // Missing method -> -32600
    let e_meth = handle_request(&mut st, r#"{"jsonrpc":"2.0","id":2}"#).unwrap();
    assert_eq!(e_meth["error"]["code"], -32600);

    // Non-object params -> -32602
    let e_params = handle_request(
        &mut st,
        r#"{"jsonrpc":"2.0","id":3,"method":"step","params":[1]}"#,
    )
    .unwrap();
    assert_eq!(e_params["error"]["code"], -32602);

    // Unknown method -> -32601
    let e_unk = handle_request(&mut st, r#"{"jsonrpc":"2.0","id":4,"method":"fly"}"#).unwrap();
    assert_eq!(e_unk["error"]["code"], -32601);

    // Unknown param -> -32602
    let e_up = handle_request(
        &mut st,
        r#"{"jsonrpc":"2.0","id":5,"method":"status","params":{"extra":1}}"#,
    )
    .unwrap();
    assert_eq!(e_up["error"]["code"], -32602);

    // Notification (no `id`) returns None and still executes `step`!
    assert!(
        handle_request(
            &mut st,
            r#"{"jsonrpc":"2.0","method":"step","params":{"ticks":4}}"#
        )
        .is_none()
    );
    assert_eq!(st.sim().tick(), 4);
}

#[test]
fn tcp_loopback_server_ctl_param_str_attach_repl_and_hostile_clients() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    let server_handle = thread::spawn(move || -> Vec<u8> {
        let mut st = make_control_state(99);
        let mut ready_buf = Vec::new();
        serve_tcp_on_listener(&mut st, listener, &mut ready_buf).unwrap();
        ready_buf
    });

    // 1. One-shot ctl_call: status, step, snapshot, step, restore, and error code preservation.
    let s0 = ctl_call(&addr, "status", json!({}), 5_000).unwrap();
    assert_eq!(s0["ok"], true);
    assert_eq!(s0["result"]["tick"], 0);
    let expected_layout_id = s0["result"]["layout_id"].as_str().unwrap().to_owned();

    let st5 = ctl_call(&addr, "step", json!({ "ticks": 5 }), 5_000).unwrap();
    let h5 = st5["result"]["hash"].as_str().unwrap().to_owned();
    assert_eq!(st5["result"]["tick"], 5);

    // P1-9: `ctl` CLI `--param-str` handles numeric slot names & real hex snapshots (starting with `5343...`)!
    let slot_cli = exec(
        &TEST_GAME,
        &s(&["ctl", &addr, "snapshot", "--param-str", "slot=123"]),
    )
    .unwrap();
    assert_eq!(slot_cli["result"]["slot"], "123");

    let hex_cli = exec(
        &TEST_GAME,
        &s(&["ctl", &addr, "snapshot", "--param=hex=true"]),
    )
    .unwrap();
    let real_hex = hex_cli["result"]["hex"].as_str().unwrap().to_owned();
    assert!(real_hex.starts_with("5343"));

    let _ = ctl_call(&addr, "step", json!({ "ticks": 10 }), 5_000).unwrap();

    let restore_hex_cli = exec(
        &TEST_GAME,
        &s(&[
            "ctl",
            &addr,
            "restore",
            "--param-str",
            &format!("hex={real_hex}"),
        ]),
    )
    .unwrap();
    assert_eq!(restore_hex_cli["result"]["tick"], 5);
    assert_eq!(restore_hex_cli["result"]["hash"].as_str().unwrap(), h5);

    let path_err = ctl_call(&addr, "get", json!({ "path": "missing.path" }), 5_000).unwrap_err();
    assert_eq!(path_err.code, "E-PATH");

    // 2. Hostile client sending oversized line (> MAX_CONTROL_LINE_BYTES) gets -32600 and server survives.
    {
        let mut raw = TcpStream::connect(&addr).unwrap();
        raw.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        raw.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut payload = vec![b'x'; MAX_CONTROL_LINE_BYTES + 64];
        payload.push(b'\n');
        let _ = raw.write_all(&payload);
        let _ = raw.flush();
        let mut r = BufReader::new(raw);
        let mut resp_line = String::new();
        r.read_line(&mut resp_line).unwrap();
        let v: Value = serde_json::from_str(&resp_line).unwrap();
        assert_eq!(v["error"]["code"], -32600);
    }

    // 3. Hostile client sending invalid UTF-8 gets -32700 and server survives.
    {
        let mut raw = TcpStream::connect(&addr).unwrap();
        raw.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        raw.write_all(&[0xff, 0xfe, b'\n']).unwrap();
        raw.flush().unwrap();
        let mut r = BufReader::new(raw);
        let mut resp_line = String::new();
        r.read_line(&mut resp_line).unwrap();
        let v: Value = serde_json::from_str(&resp_line).unwrap();
        assert_eq!(v["error"]["code"], -32700);
    }

    // 4. Interactive REPL: exercises shorthands, raw JSON, error recovery, and `exit` (detach).
    let repl_script = "\
# comment line

help
status
pause
step 2
get sim_stats.ticks_active
set sim_stats.armed=true
input thrust 1
command order_cmd {\"mode\":\"Boost\",\"delta\":3.0,\"arm\":true}
step 1
hash sections
{\"method\":\"resume\",\"params\":{\"mode\":\"all\"}}
boguscmd
exit
";
    let mut repl_in = Cursor::new(repl_script.as_bytes().to_vec());
    let mut repl_out = Vec::<u8>::new();
    attach_repl_io(&addr, 5_000, &mut repl_in, &mut repl_out).unwrap();
    let repl_lines: Vec<Value> = String::from_utf8(repl_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(repl_lines[0]["event"], "attached");
    assert!(repl_lines.iter().any(|v| v["event"] == "detached"));
    assert!(repl_lines.iter().any(|v| v["code"] == "E-USAGE"));
    assert!(repl_lines.iter().any(|v| {
        v["method"] == "hash"
            && v["result"]["sections"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
    }));

    // 5. Server is STILL alive after `exit`; send `quit` via REPL to stop cleanly.
    let alive = ctl_call(&addr, "status", json!({}), 5_000).unwrap();
    assert_eq!(alive["result"]["tick"], 8);

    let mut quit_in = Cursor::new(b"quit\n".to_vec());
    let mut quit_out = Vec::<u8>::new();
    attach_repl_io(&addr, 5_000, &mut quit_in, &mut quit_out).unwrap();
    let quit_lines: Vec<Value> = String::from_utf8(quit_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(quit_lines.last().unwrap()["result"]["quitting"], true);

    // 6. Verify ready NDJSON banner emitted by serve_tcp_on_listener.
    let ready_bytes = server_handle.join().unwrap();
    let ready_str = String::from_utf8(ready_bytes).unwrap();
    let ready_lines: Vec<&str> = ready_str.lines().collect();
    assert_eq!(ready_lines.len(), 1);
    let ready: Value = serde_json::from_str(ready_lines[0]).unwrap();
    assert_eq!(ready["ok"], true);
    assert_eq!(ready["event"], "listening");
    assert_eq!(ready["addr"], addr);
    assert_eq!(ready["layout_id"], expected_layout_id);
}

#[test]
fn tcp_server_drops_stalled_client_on_timeout_and_serves_next_client() {
    // Reject zero timeout immediately instead of spinning in accept loop.
    {
        let zero_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut st = make_control_state(5);
        let mut ready = Vec::new();
        let err =
            serve_tcp_on_listener_with_timeout(&mut st, zero_listener, &mut ready, Duration::ZERO)
                .unwrap_err();
        assert_eq!(err.code, "E-CONTROL");
    }

    // P0-1 regression: a client that sends a partial line without `\n` and hangs MUST NOT
    // permanently block the single-owner TCP accept loop.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    let server_handle = thread::spawn(move || {
        let mut st = make_control_state(5);
        let mut ready = Vec::new();
        serve_tcp_on_listener_with_timeout(
            &mut st,
            listener,
            &mut ready,
            Duration::from_millis(150),
        )
        .unwrap();
    });

    // Connect a stalled client sending an incomplete frame and keep it open.
    let mut stalled = TcpStream::connect(&addr).unwrap();
    stalled.write_all(b"{\"jsonrpc\":").unwrap();
    stalled.flush().unwrap();

    // Next client succeeds promptly once the 150ms server read timeout drops the stalled peer.
    let status = ctl_call(&addr, "status", json!({}), 5_000).unwrap();
    assert_eq!(status["result"]["tick"], 0);
    let _ = ctl_call(&addr, "quit", json!({}), 5_000).unwrap();
    drop(stalled);
    server_handle.join().unwrap();
}

#[test]
fn rpc_roundtrip_id_mismatch_and_repl_set_equals_and_disconnect_exit() {
    // P1-7 + P1-10 + P1-11 regressions via deterministic mock loopback servers.

    // 1. Mock server returns an error frame with mismatched `id: 999` -> ctl_call rejects with E-CONTROL!
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            let _ = r.read_line(&mut line);
            let _ = writeln!(
                s,
                r#"{{"jsonrpc":"2.0","id":999,"error":{{"code":-32000,"message":"stale","data":{{"code":"E-PATH"}}}}}}"#
            );
        });
        let err = ctl_call(&addr, "status", json!({}), 5_000).unwrap_err();
        assert_eq!(err.code, "E-CONTROL");
        assert!(err.message.contains("mismatch"), "got: {err}");
        srv.join().unwrap();
    }

    // 2. Mock server returns response containing BOTH `result` and `error` -> rejected with E-CONTROL!
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            let _ = r.read_line(&mut line);
            let _ = writeln!(
                s,
                r#"{{"jsonrpc":"2.0","id":1,"result":{{}},"error":{{"code":-32000,"message":"both"}}}}"#
            );
        });
        let err = ctl_call(&addr, "status", json!({}), 5_000).unwrap_err();
        assert_eq!(err.code, "E-CONTROL");
        srv.join().unwrap();
    }

    // 3. REPL `set foo.label "a=b"` parses space-separated value containing `=`, AND fatal
    //    server disconnect terminates attach_repl_io immediately without looping over remaining lines.
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = thread::spawn(move || -> Value {
            let (mut s, _) = listener.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            let req: Value = serde_json::from_str(&line).unwrap();
            let _ = writeln!(s, r#"{{"jsonrpc":"2.0","id":1,"result":{{"ok":true}}}}"#);
            // Drop socket immediately so the 2nd command hits EOF!
            drop(r);
            drop(s);
            req
        });

        let script = "set foo.label \"a=b\"\nstatus\nstatus\nstatus\n";
        let mut inp = Cursor::new(script.as_bytes().to_vec());
        let mut out = Vec::<u8>::new();
        attach_repl_io(&addr, 5_000, &mut inp, &mut out).unwrap();

        let captured = srv.join().unwrap();
        assert_eq!(captured["method"], "set");
        assert_eq!(captured["params"]["path"], "foo.label");
        assert_eq!(captured["params"]["value"], "a=b");

        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // Exactly 3 lines: attached, set ok, disconnected error (NOT 3 extra errors for trailing lines!).
        assert_eq!(
            lines.len(),
            3,
            "expected clean break on disconnect: {lines:?}"
        );
        assert_eq!(lines[0]["event"], "attached");
        assert_eq!(lines[1]["ok"], true);
        assert_eq!(lines[2]["ok"], false);
        assert_eq!(lines[2]["disconnected"], true);
    }
}

#[test]
fn ipv6_loopback_tcp_roundtrip_if_available() {
    let Ok(listener) = TcpListener::bind("[::1]:0") else {
        // Host kernel has IPv6 loopback disabled.
        return;
    };
    let addr = listener.local_addr().unwrap().to_string();
    let srv = thread::spawn(move || {
        let mut st = make_control_state(3);
        let mut ready = Vec::new();
        serve_tcp_on_listener(&mut st, listener, &mut ready).unwrap();
    });
    let st = ctl_call(&addr, "status", json!({}), 5_000).unwrap();
    assert_eq!(st["result"]["tick"], 0);
    let _ = ctl_call(&addr, "quit", json!({}), 5_000).unwrap();
    srv.join().unwrap();
}

#[test]
fn mcp_ndjson_stdio_versions_structured_content_notifications_and_utf8() {
    // 1. Negotiate 2025-06-18: tools/list includes outputSchema, tools/call includes structuredContent,
    //    and notifications/initialized WITH `id` returns -32601 (P1-5 & P1-6).
    {
        let mut st = make_control_state(42);
        let reqs = [
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-06-18" } }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": 42, "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": 3, "method": "ping" }),
            json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/list" }),
            json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": { "name": "scrim_step", "arguments": { "ticks": 4 } } }),
            json!({ "jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": { "name": "scrim_get", "arguments": { "path": "no_such.field" } } }),
            json!({ "jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": { "name": "status", "arguments": {} } }),
            json!({ "jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": { "name": "scrim_quit", "arguments": {} } }),
        ];
        let mut raw_in = String::new();
        for r in &reqs {
            raw_in.push_str(&serde_json::to_string(r).unwrap());
            raw_in.push('\n');
        }
        let mut reader = Cursor::new(raw_in.into_bytes());
        let mut out = Vec::<u8>::new();
        serve_mcp_io(&mut st, &mut reader, &mut out).unwrap();

        let out_str = String::from_utf8(out).unwrap();
        assert!(!out_str.contains("Content-Length"));

        let resps: Vec<Value> = out_str
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // 9 inputs, 1 notification without id -> 8 responses!
        assert_eq!(resps.len(), 8);
        assert_eq!(resps[0]["result"]["protocolVersion"], "2025-06-18");
        // notifications/initialized WITH id=42 MUST respond with -32601!
        assert_eq!(resps[1]["id"], 42);
        assert_eq!(resps[1]["error"]["code"], -32601);
        assert_eq!(resps[2]["id"], 3); // ping
        let tools = resps[3]["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), CONTROL_METHODS.len());
        assert!(tools[0].get("outputSchema").is_some());
        assert!(
            tools
                .iter()
                .find(|t| t["name"] == "scrim_describe")
                .unwrap()["description"]
                .as_str()
                .unwrap()
                .contains("layout_id")
        );
        assert!(
            tools.iter().find(|t| t["name"] == "scrim_status").unwrap()["description"]
                .as_str()
                .unwrap()
                .contains("layout_id")
        );
        // 2025-06-18 includes structuredContent on both success and isError: true
        assert_eq!(resps[4]["result"]["isError"], false);
        assert_eq!(resps[4]["result"]["structuredContent"]["tick"], 4);
        assert_eq!(resps[5]["result"]["isError"], true);
        assert_eq!(resps[5]["result"]["structuredContent"]["code"], "E-PATH");
        // Unprefixed tool name rejected with -32602
        assert_eq!(resps[6]["error"]["code"], -32602);
        assert_eq!(resps[7]["result"]["structuredContent"]["quitting"], true);
        assert!(st.quit_requested());
    }

    // 2. Negotiate 2024-11-05: tools/list omits outputSchema and tools/call omits structuredContent!
    {
        let mut st = make_control_state(42);
        let reqs = [
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2024-11-05" } }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "scrim_status", "arguments": {} } }),
            json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": { "name": "scrim_quit", "arguments": {} } }),
        ];
        let mut raw_in = String::new();
        for r in &reqs {
            raw_in.push_str(&serde_json::to_string(r).unwrap());
            raw_in.push('\n');
        }
        let mut reader = Cursor::new(raw_in.into_bytes());
        let mut out = Vec::<u8>::new();
        serve_mcp_io(&mut st, &mut reader, &mut out).unwrap();
        let resps: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(resps[0]["result"]["protocolVersion"], "2024-11-05");
        assert!(resps[1]["result"]["tools"][0].get("outputSchema").is_none());
        assert!(resps[2]["result"].get("structuredContent").is_none());
        let parsed_text: Value =
            serde_json::from_str(resps[2]["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(parsed_text["tick"], 0);
    }

    // 3. Invalid UTF-8 on serve_mcp_io emits JSON-RPC -32700 frame and exits cleanly.
    {
        let mut st = make_control_state(42);
        let mut reader = Cursor::new(vec![0xff, 0xfe, b'\n']);
        let mut out = Vec::<u8>::new();
        serve_mcp_io(&mut st, &mut reader, &mut out).unwrap();
        let v: Value = serde_json::from_str(String::from_utf8(out).unwrap().trim()).unwrap();
        assert_eq!(v["error"]["code"], -32700);
    }
}

#[test]
fn cli_flag_validation_for_serve_mcp_ctl_and_attach() {
    let tmp = TempDir::new("cli_flags");
    let sc = tmp.0.join("sc.toml");
    fs::write(
        &sc,
        r#"
name = "cli_ctrl"
[sim]
plugins = ["bot"]
ticks = 5
"#,
    )
    .unwrap();
    let sc_str = sc.to_str().unwrap();

    // --serve + --mcp mutually exclusive
    assert_eq!(
        exec(&TEST_GAME, &s(&["run", sc_str, "--serve", "--mcp"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    // Non-loopback, bare IP, localhost, and empty --serve rejected with E-CONTROL (P1-8).
    for bad_addr in [
        "0.0.0.0:9000",
        "localhost:9000",
        "127.0.0.1",
        "0.0.0.0",
        "localhost",
        "",
    ] {
        assert_eq!(
            exec(&TEST_GAME, &s(&["run", sc_str, "--serve", bad_addr]))
                .unwrap_err()
                .code,
            "E-CONTROL",
            "expected E-CONTROL for --serve {bad_addr:?}"
        );
    }
    assert_eq!(
        exec(&TEST_GAME, &s(&["run", sc_str, "--serve=localhost:9000"]))
            .unwrap_err()
            .code,
        "E-CONTROL"
    );
    // Windows drive path (non-.toml) MUST NOT be consumed as --serve address (P1-8).
    let win_err = exec(
        &TEST_GAME,
        &s(&["run", "--serve", r"C:\dir\missing_scenario.bak"]),
    )
    .unwrap_err();
    assert_ne!(
        win_err.code, "E-CONTROL",
        "Windows drive path must not be parsed as --serve bind address: {win_err}"
    );

    // Batch flags rejected alongside --serve / --mcp
    for bad in [
        vec!["run", sc_str, "--serve", "--ticks", "10"],
        vec!["run", sc_str, "--serve", "--seeds", "2"],
        vec!["run", sc_str, "--mcp", "--det"],
        vec!["run", sc_str, "--mcp", "--hash-only"],
        vec!["run", sc_str, "--serve", "--serve"],
        vec!["run", sc_str, "--mcp", "--mcp"],
    ] {
        assert_eq!(
            exec(&TEST_GAME, &s(&bad)).unwrap_err().code,
            "E-USAGE",
            "expected E-USAGE for {bad:?}"
        );
    }

    // ctl validation
    assert_eq!(
        exec(&TEST_GAME, &s(&["ctl", "0.0.0.0:9000", "status"]))
            .unwrap_err()
            .code,
        "E-CONTROL"
    );
    assert_eq!(
        exec(
            &TEST_GAME,
            &s(&["ctl", "127.0.0.1:9000", "status", "--bogus"])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(
            &TEST_GAME,
            &s(&["ctl", "127.0.0.1:9000", "status", "--params", "[1,2]"])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(
            &TEST_GAME,
            &s(&[
                "ctl",
                "127.0.0.1:9000",
                "step",
                "--params",
                "{\"ticks\":1}",
                "--param",
                "ticks=2"
            ])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );

    // attach validation
    assert_eq!(
        exec(&TEST_GAME, &s(&["attach", "0.0.0.0:9000"]))
            .unwrap_err()
            .code,
        "E-CONTROL"
    );
    assert_eq!(
        exec(&TEST_GAME, &s(&["attach", "127.0.0.1:9000", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
}

#[test]
fn scrim_binary_mcp_emits_strict_ndjson_with_zero_trailing_stdout() {
    let tmp = TempDir::new("bin_mcp");
    let sc = tmp.0.join("empty.toml");
    fs::write(
        &sc,
        r#"
name = "bare_mcp"
[sim]
ticks = 1
"#,
    )
    .unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_scrim"))
        .args(["run", sc.to_str().unwrap(), "--mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2025-06-18"}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"scrim_status","arguments":{{}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"scrim_quit","arguments":{{}}}}}}"#
        )
        .unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "scrim --mcp failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("non-JSON line `{l}`: {e}")))
        .collect();
    assert_eq!(lines.len(), 3, "unexpected stdout:\n{stdout}");
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["result"]["structuredContent"]["tick"], 0);
    assert_eq!(lines[2]["result"]["structuredContent"]["quitting"], true);
}

#[cfg(unix)]
#[test]
fn bare_scrim_delegates_mcp_and_serve_with_depth_and_exit_guards() {
    use scrim::DELEGATE_DEPTH_ENV;
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("delegate_stdio");
    let mock_runner = tmp.0.join("mock_runner.sh");
    fs::write(
        &mock_runner,
        "#!/bin/sh\nif [ \"$FAIL_CHILD\" = \"1\" ]; then exit 7; fi\nread line\nprintf '{\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"echoed\":true,\"args\":\"%s\"}}\\n' \"$*\"\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&mock_runner).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&mock_runner, perms).unwrap();

    fs::write(
        tmp.0.join("game.toml"),
        "name = \"mock_game\"\nplugins = [\"custom_plugin\"]\nrunner = \"./mock_runner.sh\"\n",
    )
    .unwrap();

    let sc = tmp.0.join("sc.toml");
    fs::write(
        &sc,
        r#"
name = "delegated_ctrl"
[sim]
game = "game.toml"
plugins = ["custom_plugin"]
ticks = 1
"#,
    )
    .unwrap();

    // 1. Delegated `--mcp` streams single NDJSON line with zero trailing stdout.
    {
        let mut child = Command::new(env!("CARGO_BIN_EXE_scrim"))
            .args(["run", sc.to_str().unwrap(), "--mcp"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            r#"{{"jsonrpc":"2.0","id":7,"method":"ping"}}"#
        )
        .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8(out.stdout).unwrap();
        let lines: Vec<Value> = stdout
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["id"], 7);
    }

    // 2. Delegated `--serve` streams single NDJSON line with zero trailing stdout.
    {
        let mut child = Command::new(env!("CARGO_BIN_EXE_scrim"))
            .args(["run", sc.to_str().unwrap(), "--serve", "127.0.0.1:0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "go").unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(stdout.lines().count(), 1);
        assert!(stdout.contains("--serve"));
    }

    // 3. Non-zero delegated child exit propagates ExitCode::FAILURE with ZERO stdout!
    {
        let out = Command::new(env!("CARGO_BIN_EXE_scrim"))
            .args(["run", sc.to_str().unwrap(), "--mcp"])
            .env("FAIL_CHILD", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(
            out.stdout.is_empty(),
            "failed delegated streaming child must emit zero stdout: {:?}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // 4. SCRIM_DELEGATE_DEPTH=2 fails closed with E-RUNNER and ZERO stdout!
    {
        let out = Command::new(env!("CARGO_BIN_EXE_scrim"))
            .args(["run", sc.to_str().unwrap(), "--mcp"])
            .env(DELEGATE_DEPTH_ENV, "2")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        let stderr: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(stderr["code"], "E-RUNNER");
    }
}

#[test]
fn error_codes_match_skill_md_recovery_table() {
    // P1-12 regression: prevent future drift between scrim::ERROR_CODES and SKILL.md Section 12.
    let skill_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../skills/scrim/SKILL.md");
    let skill_text = fs::read_to_string(&skill_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", skill_path.display()));
    let section_12 = skill_text
        .split("## 12. Error Code Recovery Table")
        .nth(1)
        .expect("SKILL.md must contain Section 12 Error Code Recovery Table");
    for (code, _doc) in ERROR_CODES {
        let needle = format!("| `{code}` |");
        assert!(
            section_12.contains(&needle),
            "ERROR_CODES entry `{code}` missing from skills/scrim/SKILL.md Section 12"
        );
    }
}

reflect! {
    pub struct LabelRes {
        pub label: String = String::new(),
    }
}

fn make_control_state_with_label(seed: u64, snapshot_root: Option<PathBuf>) -> ControlState {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&BOT_PLUGIN);
    app.resource(LabelRes::default());
    let cfg = Config {
        seed,
        ..Config::default()
    };
    let schema_json = app.describe(&cfg.overrides).unwrap();
    let sim = app.build(&cfg).unwrap();
    ControlState::new(
        sim,
        ControlMeta {
            scenario_path: "scenarios/ctrl.toml".into(),
            scenario_name: "ctrl".into(),
            tick_hz: 60,
            parallel: false,
            schema_json,
            snapshot_root,
        },
    )
}

#[test]
fn attach_repl_set_whitespace_around_equals_and_quoted_values() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let mut state = make_control_state_with_label(42, None);

    let srv = thread::spawn(move || {
        let mut ready = Vec::new();
        serve_tcp_on_listener(&mut state, listener, &mut ready).unwrap();
        state
    });

    let script = concat!(
        "set sim_stats.bonus = 12.5\n",
        "get sim_stats.bonus\n",
        "set sim_stats.bonus =12.25\n",
        "get sim_stats.bonus\n",
        "set sim_stats.bonus= 9.5\n",
        "get sim_stats.bonus\n",
        "set sim_stats.armed = true\n",
        "get sim_stats.armed\n",
        "set label_res.label = alice\n",
        "get label_res.label\n",
        "set label_res.label =charlie\n",
        "get label_res.label\n",
        "set label_res.label = \"=alice\"\n",
        "get label_res.label\n",
        "set label_res.label \"=bob\"\n",
        "get label_res.label\n",
        "set label_res.label \"==bob\"\n",
        "get label_res.label\n",
        "set label_res.label \"a=b\"\n",
        "get label_res.label\n",
        "set label_res.label = \" \"\n",
        "get label_res.label\n",
        "set label_res.label \t= \"a=b\"\n",
        "get label_res.label\n",
        "set bot[0].pos \t= [3.0, 4.0]\n",
        "get bot[0].pos\n",
        "set label_res.label =\n",
        "set label_res.label =   \n",
        "set sim_stats.bonus =\n",
        "set = value\n",
        "set label_res.label ==val\n",
        "set label_res.label==val\n",
        "set label_res.label ==\n",
        "set sim_stats.bonus == 12.5\n",
        "set label_res.label = \"\"\n",
        "get label_res.label\n",
        "quit\n",
    );
    let mut input = Cursor::new(script.as_bytes());
    let mut output = Vec::new();
    attach_repl_io(&addr, 5_000, &mut input, &mut output).unwrap();
    let final_state = srv.join().unwrap();
    assert!(final_state.quit_requested());

    let lines: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines[0]["event"], "attached");
    // 1 attached + 26 set/get pairs (lines 1..=26) + 8 E-USAGE errors (lines 27..=34) + 2 set/get "" (35..=36) + 1 quit (37) = 38 lines
    assert_eq!(lines.len(), 38, "unexpected REPL lines: {lines:#?}");
    for idx in (1..=25).step_by(2).chain(std::iter::once(35)) {
        assert_eq!(
            lines[idx]["ok"], true,
            "set line {idx} must succeed: {}",
            lines[idx]
        );
        assert_eq!(lines[idx]["method"], "set");
    }
    assert_eq!(lines[2]["result"]["value"], 12.5);
    assert_eq!(lines[4]["result"]["value"], 12.25);
    assert_eq!(lines[6]["result"]["value"], 9.5);
    assert_eq!(lines[8]["result"]["value"], true);
    assert_eq!(lines[10]["result"]["value"], "alice");
    assert_eq!(lines[12]["result"]["value"], "charlie");
    assert_eq!(lines[14]["result"]["value"], "=alice");
    assert_eq!(lines[16]["result"]["value"], "=bob");
    assert_eq!(lines[18]["result"]["value"], "==bob");
    assert_eq!(lines[20]["result"]["value"], "a=b");
    assert_eq!(lines[22]["result"]["value"], " ");
    assert_eq!(lines[24]["result"]["value"], "a=b");
    assert_eq!(lines[26]["result"]["value"], json!([3.0, 4.0]));
    for (idx, line) in lines.iter().enumerate().take(35).skip(27) {
        assert_eq!(line["ok"], false, "line {idx} should fail: {line}");
        assert_eq!(
            line["code"], "E-USAGE",
            "line {idx} should be E-USAGE: {line}"
        );
    }
    assert_eq!(lines[36]["result"]["value"], "");
    assert_eq!(lines[37]["method"], "quit");
}

fn assert_connection_closed(br: &mut BufReader<TcpStream>, context: &str) {
    let mut line = String::new();
    match br.read_line(&mut line) {
        Ok(0) => {}
        Ok(n) => panic!("{context}: expected closed connection, got {n} bytes: {line:?}"),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::UnexpectedEof
            ) => {}
        Err(e) => panic!("{context}: unexpected read error: {e}"),
    }
}

/// Verifies a multi-line hostile/smuggling connection receives `expected_code` and then closes
/// immediately without processing subsequent lines. Note: when unread trailing body bytes remain
/// in the server's kernel recv buffer on drop, RFC 1122 §4.2.2.13 / Windows `closesocket` may
/// deliver TCP `RST` racing with the error line; the single-line test below separately asserts
/// exact `-32700` delivery with zero unread bytes, and state-hash assertions verify zero execution.
fn assert_error_then_closed(br: &mut BufReader<TcpStream>, expected_code: i64, context: &str) {
    let mut first = String::new();
    match br.read_line(&mut first) {
        Ok(0) => panic!("{context}: expected {expected_code} error line before FIN"),
        Ok(_) => {
            let v: Value = serde_json::from_str(&first).unwrap();
            assert_eq!(v["error"]["code"], expected_code, "{context}: {v}");
            assert_connection_closed(br, context);
        }
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted
            ) => {}
        Err(e) => panic!("{context}: unexpected read error: {e}"),
    }
}

#[test]
fn tcp_server_blocks_http_post_smuggling_and_protects_non_snapshot_files() {
    // --- Part A: Cross-origin HTTP POST/GET/OPTIONS/HTTP2 smuggling & non-JSON-RPC initial frames ---
    let tmp = TempDir::new("smuggle_and_overwrite");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let mut state = make_control_state_with_root(77, Some(tmp.0.clone()));
    let baseline_hash = state.sim().hash().unwrap();

    let srv = thread::spawn(move || {
        let mut ready = Vec::new();
        serve_tcp_on_listener(&mut state, listener, &mut ready).unwrap();
        state
    });

    // 0. Deterministic single-line HTTP request (zero unread trailing bytes -> no kernel RST race):
    //    MUST yield exact `-32700` JSON-RPC parse error followed by clean close.
    {
        let mut sock = TcpStream::connect(&addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\n").unwrap();
        sock.flush().unwrap();

        let mut br = BufReader::new(sock);
        let mut first = String::new();
        let n = br.read_line(&mut first).unwrap();
        assert!(n > 0, "single-line HTTP POST must emit -32700 before FIN");
        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["error"]["code"], -32700);
        assert_connection_closed(&mut br, "single-line HTTP POST");
    }

    // 1. Simulated browser `fetch(..., { method: "POST", mode: "no-cors" })` carrying a
    //    smuggled JSON-RPC `set` payload in the HTTP request body.
    {
        let mut sock = TcpStream::connect(&addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let smuggled_body = r#"{"jsonrpc":"2.0","id":1,"method":"set","params":{"path":"sim_stats.bonus","value":99.0}}"#;
        let http_post = format!(
            "POST / HTTP/1.1\r\nHost: {addr}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{smuggled_body}\n",
            smuggled_body.len() + 1
        );
        sock.write_all(http_post.as_bytes()).unwrap();
        sock.flush().unwrap();

        let mut br = BufReader::new(sock);
        assert_error_then_closed(&mut br, -32700, "HTTP POST");
    }

    // Verify simulation state is 100% untouched after HTTP POST attempt.
    let status = ctl_call(&addr, "status", json!({}), 5_000).unwrap();
    assert_eq!(status["result"]["hash"].as_str().unwrap(), baseline_hash);
    let bonus = ctl_call(&addr, "get", json!({ "path": "sim_stats.bonus" }), 5_000).unwrap();
    assert_eq!(bonus["result"]["value"], 0.0);

    // 2. Leading blank lines + HTTP POST, HTTP GET, OPTIONS, and HTTP/2 preface with smuggled
    //    `quit` / `set` lines must all close immediately and leave server alive and untouched.
    let smuggle_payloads = [
        (
            "leading CRLF + HTTP POST",
            format!(
                "\r\n\r\nPOST / HTTP/1.1\r\nHost: {addr}\r\n\r\n{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"set\",\"params\":{{\"path\":\"sim_stats.bonus\",\"value\":77.0}}}}\n"
            ),
        ),
        (
            "HTTP GET",
            format!(
                "GET / HTTP/1.1\r\nHost: {addr}\r\n\r\n{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"quit\"}}\n"
            ),
        ),
        (
            "HTTP OPTIONS",
            format!(
                "OPTIONS / HTTP/1.1\r\nHost: {addr}\r\n\r\n{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"quit\"}}\n"
            ),
        ),
        (
            "HTTP/2 preface",
            "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"quit\"}\n"
                .to_owned(),
        ),
    ];
    for (label, payload) in smuggle_payloads {
        let mut sock = TcpStream::connect(&addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sock.write_all(payload.as_bytes()).unwrap();
        sock.flush().unwrap();

        let mut br = BufReader::new(sock);
        assert_error_then_closed(&mut br, -32700, label);
    }

    // 3. Valid JSON that is NOT a JSON-RPC 2.0 envelope on line 1 closes immediately without
    //    executing line 2.
    {
        let mut sock = TcpStream::connect(&addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let payload = concat!(
            "{\"hello\":\"world\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"set\",\"params\":{\"path\":\"sim_stats.bonus\",\"value\":88.0}}\n"
        );
        sock.write_all(payload.as_bytes()).unwrap();
        sock.flush().unwrap();

        let mut br = BufReader::new(sock);
        assert_error_then_closed(&mut br, -32600, "non-JSON-RPC JSON line 1");
    }

    // 3b. Invalid JSON-RPC notification without `id` (non-object `params`) on frame 1 produces
    //     silence (`None`), closes immediately, and never executes a smuggled frame 2.
    {
        let mut sock = TcpStream::connect(&addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let payload = concat!(
            "{\"jsonrpc\":\"2.0\",\"method\":\"status\",\"params\":[1]}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"set\",\"params\":{\"path\":\"sim_stats.bonus\",\"value\":66.0}}\n"
        );
        sock.write_all(payload.as_bytes()).unwrap();
        sock.flush().unwrap();

        let mut br = BufReader::new(sock);
        assert_connection_closed(&mut br, "invalid frame-1 notification");
    }

    let bonus_after = ctl_call(&addr, "get", json!({ "path": "sim_stats.bonus" }), 5_000).unwrap();
    assert_eq!(bonus_after["result"]["value"], 0.0);

    // 4. An established JSON-RPC connection (after >=1 valid frame) stays open across a
    //    JSON-RPC envelope error (`-32600`), then closes on a syntax parse error (`-32700`).
    {
        let sock = TcpStream::connect(&addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut writer = sock.try_clone().unwrap();
        let mut br = BufReader::new(sock);

        writeln!(writer, r#"{{"jsonrpc":"2.0","id":10,"method":"status"}}"#).unwrap();
        writer.flush().unwrap();
        let mut line = String::new();
        assert!(br.read_line(&mut line).unwrap() > 0);
        let r1: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(r1["id"], 10);
        assert!(r1["result"].is_object());

        // Subsequent invalid envelope on established connection returns -32600 and stays open.
        writeln!(writer, r#"{{"jsonrpc":"1.0","id":11,"method":"status"}}"#).unwrap();
        writer.flush().unwrap();
        line.clear();
        assert!(br.read_line(&mut line).unwrap() > 0);
        let r2: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(r2["error"]["code"], -32600);

        // Next valid request on the SAME socket still works.
        writeln!(writer, r#"{{"jsonrpc":"2.0","id":12,"method":"status"}}"#).unwrap();
        writer.flush().unwrap();
        line.clear();
        assert!(br.read_line(&mut line).unwrap() > 0);
        let r3: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(r3["id"], 12);
        assert!(r3["result"].is_object());

        // Corrupt JSON mid-stream returns -32700 and closes the connection.
        writeln!(writer, "{{not_valid_json").unwrap();
        writer.flush().unwrap();
        line.clear();
        assert!(br.read_line(&mut line).unwrap() > 0);
        let r4: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(r4["error"]["code"], -32700);
        assert_connection_closed(&mut br, "mid-stream corrupt JSON");
    }

    let _ = ctl_call(&addr, "quit", json!({}), 5_000).unwrap();
    let final_state = srv.join().unwrap();
    assert!(final_state.quit_requested());

    // --- Part B: `snapshot.path` overwrite guard & portable path confinement ---
    let snap_dir = TempDir::new("snap_overwrite_guard");
    let mut st = make_control_state_with_root(99, Some(snap_dir.0.clone()));

    let protected_files: &[(&str, &[u8])] = &[
        ("demo.toml", b"name = \"precious\"\n[sim]\nticks = 10\n"),
        ("empty.bin", b""),
        ("short.bin", b"SCRS"),
        ("seven_byte.snap", b"SCRSNAP"),
        ("fake.snap", b"NOTSCRIM_payload_bytes"),
    ];
    for (rel, content) in protected_files {
        fs::write(snap_dir.0.join(rel), content).unwrap();
        let resp = rpc(&mut st, 100, "snapshot", json!({ "path": rel }));
        assert_eq!(
            resp["error"]["code"], -32602,
            "snapshot must refuse overwriting non-snapshot `{rel}`: {resp}"
        );
        assert_eq!(resp["error"]["data"]["code"], "E-CONTROL");
        assert_eq!(
            fs::read(snap_dir.0.join(rel)).unwrap().as_slice(),
            *content,
            "protected file `{rel}` must remain byte-for-byte untouched"
        );
    }

    // Creating a new snapshot under `./sub/state.snap` (CurDir prefix) works, and overwriting
    // that existing SCRSNAP2 snapshot after stepping also works.
    let s1 = rpc(
        &mut st,
        101,
        "snapshot",
        json!({ "path": "./sub/state.snap" }),
    );
    assert!(s1["result"]["bytes"].as_u64().unwrap() >= 8, "{s1}");
    assert_eq!(
        &fs::read(snap_dir.0.join("sub/state.snap")).unwrap()[..8],
        b"SCRSNAP2"
    );
    let _ = rpc(&mut st, 102, "step", json!({ "ticks": 5 }));
    let h5 = rpc(&mut st, 103, "status", json!({}))["result"]["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let s2 = rpc(
        &mut st,
        104,
        "snapshot",
        json!({ "path": "./sub/state.snap" }),
    );
    assert_eq!(s2["result"]["tick"], 5);
    let _ = rpc(&mut st, 105, "step", json!({ "ticks": 3 }));
    let r2 = rpc(
        &mut st,
        106,
        "restore",
        json!({ "path": "./sub/state.snap" }),
    );
    assert_eq!(r2["result"]["tick"], 5);
    assert_eq!(r2["result"]["hash"].as_str().unwrap(), h5);

    // Overwriting existing exact 8-byte `SCRSNAP2` plus `SCRSNPT2`/`SCRSNAP1`/`SCRSNPT1` is allowed.
    for (name, bytes) in [
        ("exact_8_v2.snap", b"SCRSNAP2".as_slice()),
        ("tail_v2.snap", b"SCRSNPT2__old_payload__".as_slice()),
        ("legacy_v1.snap", b"SCRSNAP1__old_payload__".as_slice()),
        ("legacy_tail_v1.snap", b"SCRSNPT1__old_payload__".as_slice()),
    ] {
        fs::write(snap_dir.0.join(name), bytes).unwrap();
        let resp = rpc(&mut st, 110, "snapshot", json!({ "path": name }));
        assert_eq!(
            resp["result"]["tick"], 5,
            "existing `{name}` snapshot should be overwritable: {resp}"
        );
        assert_eq!(&fs::read(snap_dir.0.join(name)).unwrap()[..8], b"SCRSNAP2");
    }

    // Hidden/dotfile, backslash, non-portable Windows chars, trailing space/dot, and Windows
    // reserved device paths (including space-padded stems, CONIN$/CONOUT$, and superscripts)
    // are forbidden on BOTH snapshot and restore on all platforms, and create zero directories.
    for bad in [
        ".git/hooks/pre-commit",
        ".env",
        "sub/.hidden.snap",
        "./.hidden",
        "newdir/.secret/snap",
        r"sub\.hidden",
        r"dir\.git\config",
        r"a\..",
        "state.snap:ads",
        "snap<1>.bin",
        "state*.snap",
        "a|b.snap",
        "q?.snap",
        "foo\"bar.snap",
        "sub./state.snap",
        "sub /state.snap",
        "state.snap.",
        "CON.snap",
        "CON .snap",
        "NUL",
        "sub/NUL  .snap",
        "sub/com1.snap",
        "com1 .snap",
        "LPT9 .snap",
        "CONIN$",
        "conout$.snap",
        "COM\u{00b9}.snap",
    ] {
        let r_snap = rpc(&mut st, 120, "snapshot", json!({ "path": bad }));
        assert_eq!(
            r_snap["error"]["code"], -32602,
            "snapshot must reject unsafe path `{bad}`: {r_snap}"
        );
        assert_eq!(r_snap["error"]["data"]["code"], "E-CONTROL");
        let r_rest = rpc(&mut st, 121, "restore", json!({ "path": bad }));
        assert_eq!(
            r_rest["error"]["code"], -32602,
            "restore must reject unsafe path `{bad}`: {r_rest}"
        );
        assert_eq!(r_rest["error"]["data"]["code"], "E-CONTROL");
    }
    assert!(!snap_dir.0.join(".git").exists());
    assert!(!snap_dir.0.join("newdir").exists());
}

#[test]
fn issue_342_control_replies_emit_single_write_frames_and_persistent_loopback() {
    struct RecordingWriter {
        writes: Vec<Vec<u8>>,
        flushes: usize,
        max_chunk: Option<usize>,
        inject_eintr_once: bool,
    }

    impl RecordingWriter {
        fn whole() -> Self {
            Self {
                writes: Vec::new(),
                flushes: 0,
                max_chunk: None,
                inject_eintr_once: false,
            }
        }

        fn chunked(max_chunk: usize) -> Self {
            Self {
                writes: Vec::new(),
                flushes: 0,
                max_chunk: Some(max_chunk),
                inject_eintr_once: true,
            }
        }

        fn joined(&self) -> Vec<u8> {
            self.writes.iter().flatten().copied().collect()
        }
    }

    impl Write for RecordingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.inject_eintr_once {
                self.inject_eintr_once = false;
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            let n = match self.max_chunk {
                Some(cap) => buf.len().min(cap),
                None => buf.len(),
            };
            self.writes.push(buf[..n].to_vec());
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }

    // 1. Whole-buffer writer through `serve_mcp_io`: every NDJSON reply (including its trailing
    //    `\n`) must arrive in a single `write()` call followed by `flush()`.
    let requests = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"scrim_status\",\"arguments\":{}}}\n",
        "not-valid-json\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"scrim_quit\",\"arguments\":{}}}\n"
    );
    {
        let mut st = make_control_state(1);
        let mut reader = BufReader::new(Cursor::new(requests.as_bytes()));
        let mut writer = RecordingWriter::whole();
        serve_mcp_io(&mut st, &mut reader, &mut writer).unwrap();

        assert_eq!(
            writer.writes.len(),
            4,
            "each of the 4 NDJSON replies must arrive in exactly 1 write() call, got {} writes",
            writer.writes.len()
        );
        assert_eq!(writer.flushes, 4, "each reply must flush once");
        for (idx, frame) in writer.writes.iter().enumerate() {
            assert!(
                frame.ends_with(b"\n"),
                "reply {idx} must include its trailing newline in the same write()"
            );
            let body = &frame[..frame.len() - 1];
            assert!(
                !body.contains(&b'\n'),
                "reply {idx} must be a single NDJSON line"
            );
            let parsed: serde_json::Value = serde_json::from_slice(body).unwrap();
            assert_eq!(parsed["jsonrpc"], "2.0");
            if idx == 0 {
                assert_eq!(parsed["id"], 1);
            } else if idx == 1 {
                assert_eq!(parsed["id"], 2);
            } else if idx == 2 {
                assert_eq!(parsed["error"]["code"], -32700);
            } else {
                assert_eq!(parsed["id"], 3);
            }
        }
    }

    // 2. Short-write + EINTR writer through `serve_mcp_io`: partial writes must still deliver
    //    identical reassembled NDJSON lines and flush once per reply.
    {
        let mut st_whole = make_control_state(1);
        let mut w_whole = RecordingWriter::whole();
        serve_mcp_io(
            &mut st_whole,
            &mut BufReader::new(Cursor::new(requests.as_bytes())),
            &mut w_whole,
        )
        .unwrap();

        let mut st_chunked = make_control_state(1);
        let mut w_chunked = RecordingWriter::chunked(7);
        serve_mcp_io(
            &mut st_chunked,
            &mut BufReader::new(Cursor::new(requests.as_bytes())),
            &mut w_chunked,
        )
        .unwrap();

        assert!(
            w_chunked.writes.len() > 4,
            "chunked writer must exercise multi-call short writes"
        );
        assert_eq!(w_chunked.flushes, 4);
        assert_eq!(w_chunked.joined(), w_whole.joined());
    }

    // 3. Persistent loopback TCP connection running 34 back-to-back requests on one socket
    //    (matching the #342 repro protocol flow): verifies intact framing, ids, and clean quit.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mut ready = Vec::<u8>::new();
    let server = thread::spawn(move || {
        let mut st = make_control_state(1);
        serve_tcp_on_listener(&mut st, listener, &mut ready).unwrap();
        ready
    });

    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    for i in 0..34u64 {
        let method = if i == 33 { "quit" } else { "status" };
        let req = json!({
            "jsonrpc": "2.0",
            "id": i,
            "method": method,
            "params": {},
        });
        let mut raw = serde_json::to_string(&req).unwrap();
        raw.push('\n');
        stream.write_all(raw.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF on request {i}");
        assert!(line.ends_with('\n'));
        let reply: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["jsonrpc"], "2.0");
        assert_eq!(reply["id"], i);
        assert_eq!(reply["result"]["tick"], 0);
    }

    let ready_bytes = server.join().unwrap();
    assert!(ready_bytes.ends_with(b"\n"));
    let ready_json: serde_json::Value = serde_json::from_slice(&ready_bytes).unwrap();
    assert_eq!(ready_json["addr"], addr.to_string());
}
