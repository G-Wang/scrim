//! Executable entry point for the standalone `outpost-scrim` example game.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    scrim::run(&outpost_scrim::GAME)
}
