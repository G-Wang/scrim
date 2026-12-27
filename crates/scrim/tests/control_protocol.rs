//! Exhaustive integration and negative tests for Scrim's live control protocol
//! (P0 #7b): loopback-only TCP NDJSON JSON-RPC 2.0 (`--serve`), MCP NDJSON stdio
//! (`--mcp`), one-shot `ctl`, interactive `attach` REPL, bounded framing, host vs.
//! sim pause hash semantics, snapshot/restore slots/files/hex, CLI validation, and
//! zero-trailing-stdout `Host::delegate_stdio`.

#![forbid(unsafe_code)]

use scrim::{
    CONTROL_METHODS, ControlMeta, ControlState, Game, LineRead, MAX_CONTROL_GET_PATHS,
    MAX_CONTROL_LINE_BYTES, MAX_CONTROL_STEP_TICKS, MAX_SNAPSHOT_SLOTS, attach_repl_io, ctl_call,
    exec, handle_request, read_bounded_line, serve_mcp_io, serve_tcp_on_listener,
    validate_loopback_addr,
};
use scrim_core::glam::Vec2;
use scrim_core::{App, Config, Ctx, Error, Plugin, Time, Value, reflect, reflect_enum};
use scrim_math::dmath;
use serde_json::json;
use std::fs;
use std::io::{BufRead, BufReader, Cursor, Write};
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

fn make_control_state(seed: u64) -> ControlState {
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
            seed,
            tick_hz: 60,
            parallel: false,
            schema_json,
        },
    )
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
        "192.168.1.10:9000",
        "10.0.0.1:9000",
        "example.com:9000",
    ] {
        let err = validate_loopback_addr(bad).expect_err(&format!("must reject {bad:?}"));
        assert_eq!(err.code, "E-CONTROL", "wrong code for {bad:?}: {err}");
    }
}

#[test]
fn read_bounded_line_enforces_limit_crlf_eof_and_utf8() {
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

    // 11 bytes + newline exceeds limit 10.
    let mut over = Cursor::new(b"0123456789X\nafter\n".to_vec());
    assert_eq!(read_bounded_line(&mut over, 10).unwrap(), LineRead::TooLong);
    assert_eq!(
        read_bounded_line(&mut over, 10).unwrap(),
        LineRead::Line("after".into())
    );

    // Huge stream with no newline returns TooLong without allocating unbounded memory.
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
    let mut st = make_control_state(7);

    // 1. describe
    let desc = rpc(&mut st, 1, "describe", json!({}));
    assert_eq!(
        desc["result"]["methods"].as_array().unwrap().len(),
        CONTROL_METHODS.len()
    );
    assert!(desc["result"]["schema"]["components"].is_array());

    // 2. status
    let status0 = rpc(&mut st, 2, "status", json!({}));
    let hash0 = status0["result"]["hash"].as_str().unwrap().to_owned();
    assert_eq!(status0["result"]["tick"], 0);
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

    // step bounds: 0 and > MAX_CONTROL_STEP_TICKS rejected
    let s_zero = rpc(&mut st, 6, "step", json!({ "ticks": 0 }));
    assert_eq!(s_zero["error"]["code"], -32602);
    let s_big = rpc(
        &mut st,
        7,
        "step",
        json!({ "ticks": MAX_CONTROL_STEP_TICKS + 1 }),
    );
    assert_eq!(s_big["error"]["code"], -32602);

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

    // 6. resume: host only, then sim only, then all
    let r_host = rpc(&mut st, 12, "resume", json!({ "mode": "host" }));
    assert_eq!(r_host["result"]["host_paused"], false);
    assert_eq!(r_host["result"]["sim_paused"], true);
    let r_sim = rpc(&mut st, 13, "resume", json!({ "mode": "sim" }));
    assert_eq!(r_sim["result"]["sim_paused"], false);

    // 7. get batch paths + errors
    let g_batch = rpc(
        &mut st,
        14,
        "get",
        json!({ "paths": ["sim_stats.ticks_active", "sim_stats.armed"] }),
    );
    assert_eq!(g_batch["result"]["values"]["sim_stats.ticks_active"], 5);
    assert_eq!(g_batch["result"]["values"]["sim_stats.armed"], false);
    assert_eq!(
        rpc(&mut st, 15, "get", json!({ "path": "a", "paths": ["b"] }))["error"]["code"],
        -32602
    );
    let too_many: Vec<String> = (0..=MAX_CONTROL_GET_PATHS)
        .map(|_| "sim_stats.armed".to_string())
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

    // 9. input + validation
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
    // Unknown `from` parameter rejected.
    assert_eq!(
        rpc(
            &mut st,
            29,
            "command",
            json!({ "name": "order_cmd", "from": 1 })
        )["error"]["code"],
        -32602
    );
    // Unknown command rejected with E-PATH.
    assert_eq!(
        rpc(&mut st, 30, "command", json!({ "name": "ghost_cmd" }))["error"]["data"]["code"],
        "E-PATH"
    );

    // 11 & 12. snapshot + restore across slot, path, and hex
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

    let tmp = TempDir::new("snap_modes");
    let snap_file = tmp.0.join("state.snap");
    let snap_path = rpc(
        &mut st,
        33,
        "snapshot",
        json!({ "path": snap_file.to_str().unwrap() }),
    );
    assert_eq!(snap_path["result"]["hash"].as_str().unwrap(), cp_hash);

    let snap_hex = rpc(&mut st, 34, "snapshot", json!({ "hex": true }));
    let hex_str = snap_hex["result"]["hex"].as_str().unwrap().to_owned();
    assert!(!hex_str.is_empty());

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

    // Diverge again and restore from file path -> bit-exact match!
    let _ = rpc(&mut st, 38, "step", json!({ "ticks": 7 }));
    let r_path = rpc(
        &mut st,
        39,
        "restore",
        json!({ "path": snap_file.to_str().unwrap() }),
    );
    assert_eq!(r_path["result"]["tick"].as_u64().unwrap(), cp_tick);
    assert_eq!(r_path["result"]["hash"].as_str().unwrap(), cp_hash);

    // Diverge again and restore from inline hex -> bit-exact match!
    let _ = rpc(&mut st, 40, "step", json!({ "ticks": 9 }));
    let r_hex = rpc(&mut st, 41, "restore", json!({ "hex": hex_str }));
    assert_eq!(r_hex["result"]["tick"].as_u64().unwrap(), cp_tick);
    assert_eq!(r_hex["result"]["hash"].as_str().unwrap(), cp_hash);

    // Snapshot / restore negative cases
    assert_eq!(
        rpc(&mut st, 42, "snapshot", json!({ "slot": "a", "hex": true }))["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 43, "snapshot", json!({ "hex": false }))["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 44, "restore", json!({ "slot": "missing" }))["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 45, "restore", json!({ "hex": "abc" }))["error"]["code"],
        -32602
    );
    assert_eq!(
        rpc(&mut st, 46, "restore", json!({ "hex": "zz" }))["error"]["code"],
        -32602
    );

    // Symlink rejection on restore.path (Unix)
    #[cfg(unix)]
    {
        let link = tmp.0.join("sym.snap");
        std::os::unix::fs::symlink(&snap_file, &link).unwrap();
        let sym_resp = rpc(
            &mut st,
            47,
            "restore",
            json!({ "path": link.to_str().unwrap() }),
        );
        assert_eq!(sym_resp["error"]["data"]["code"], "E-CONTROL");
    }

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

    // Bad id type (object) -> -32600
    let e_id = handle_request(&mut st, r#"{"jsonrpc":"2.0","id":{},"method":"status"}"#).unwrap();
    assert_eq!(e_id["error"]["code"], -32600);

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
fn tcp_loopback_server_ctl_call_attach_repl_and_hostile_client_isolation() {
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

    let st5 = ctl_call(&addr, "step", json!({ "ticks": 5 }), 5_000).unwrap();
    let h5 = st5["result"]["hash"].as_str().unwrap().to_owned();
    assert_eq!(st5["result"]["tick"], 5);

    let _ = ctl_call(&addr, "snapshot", json!({ "slot": "t5" }), 5_000).unwrap();
    let _ = ctl_call(&addr, "step", json!({ "ticks": 10 }), 5_000).unwrap();
    let restored = ctl_call(&addr, "restore", json!({ "slot": "t5" }), 5_000).unwrap();
    assert_eq!(restored["result"]["tick"], 5);
    assert_eq!(restored["result"]["hash"].as_str().unwrap(), h5);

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
}

#[test]
fn mcp_ndjson_stdio_roundtrip_and_zero_content_length() {
    let mut st = make_control_state(42);
    let reqs = [
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-03-26" } }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "initialize", "params": { "protocolVersion": "2024-11-05" } }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "ping" }),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/list" }),
        json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": { "name": "scrim_step", "arguments": { "ticks": 4 } } }),
        json!({ "jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": { "name": "scrim_snapshot", "arguments": { "slot": "m0" } } }),
        json!({ "jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": { "name": "scrim_get", "arguments": { "path": "no_such.field" } } }),
        json!({ "jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": { "name": "status", "arguments": {} } }),
        json!({ "jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": { "name": "scrim_quit", "arguments": {} } }),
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
    assert!(
        !out_str.contains("Content-Length"),
        "MCP stdio MUST use NDJSON without Content-Length headers"
    );

    // 10 input lines, 1 notification -> exactly 9 NDJSON response lines.
    let resps: Vec<Value> = out_str
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 9);
    assert_eq!(resps[0]["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(resps[1]["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(resps[2]["id"], 3); // ping (notification emitted nothing!)
    assert_eq!(
        resps[3]["result"]["tools"].as_array().unwrap().len(),
        CONTROL_METHODS.len()
    );
    assert_eq!(resps[4]["result"]["isError"], false);
    assert_eq!(resps[4]["result"]["structuredContent"]["tick"], 4);
    assert_eq!(resps[5]["result"]["isError"], false);
    assert_eq!(resps[5]["result"]["structuredContent"]["slot"], "m0");
    // Domain error becomes MCP CallToolResult with isError: true
    assert_eq!(resps[6]["result"]["isError"], true);
    assert_eq!(resps[6]["result"]["structuredContent"]["code"], "E-PATH");
    // Unprefixed tool name rejected with JSON-RPC -32602
    assert_eq!(resps[7]["error"]["code"], -32602);
    // scrim_quit terminates cleanly
    assert_eq!(resps[8]["result"]["structuredContent"]["quitting"], true);
    assert!(st.quit_requested());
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
    // Non-loopback --serve rejected before startup
    assert_eq!(
        exec(&TEST_GAME, &s(&["run", sc_str, "--serve", "0.0.0.0:9000"]))
            .unwrap_err()
            .code,
        "E-CONTROL"
    );
    assert_eq!(
        exec(&TEST_GAME, &s(&["run", sc_str, "--serve=localhost:9000"]))
            .unwrap_err()
            .code,
        "E-CONTROL"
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
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2025-03-26"}}}}"#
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
    // Strictly 3 NDJSON frames — ZERO trailing pretty JSON from scrim::run!
    assert_eq!(lines.len(), 3, "unexpected stdout:\n{stdout}");
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["result"]["structuredContent"]["tick"], 0);
    assert_eq!(lines[2]["result"]["structuredContent"]["quitting"], true);
}

#[cfg(unix)]
#[test]
fn bare_scrim_delegates_mcp_via_inherited_stdio_without_trailing_stdout() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("delegate_stdio");
    let mock_runner = tmp.0.join("mock_runner.sh");
    fs::write(
        &mock_runner,
        "#!/bin/sh\nread line\nprintf '{\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"echoed\":true,\"args\":\"%s\"}}\\n' \"$*\"\n",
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
name = "delegated_mcp"
[sim]
game = "game.toml"
plugins = ["custom_plugin"]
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
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":7,"method":"ping"}}"#).unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "delegated --mcp failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("non-JSON line `{l}`: {e}")))
        .collect();
    assert_eq!(
        lines.len(),
        1,
        "expected exactly 1 NDJSON line, got:\n{stdout}"
    );
    assert_eq!(lines[0]["id"], 7);
    assert_eq!(lines[0]["result"]["echoed"], true);
}
