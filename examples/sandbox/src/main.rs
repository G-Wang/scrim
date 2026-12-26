//! Executable entry point for the `scrim-sandbox` 3D visual showcase game.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    scrim::run(&scrim_sandbox::GAME)
}
