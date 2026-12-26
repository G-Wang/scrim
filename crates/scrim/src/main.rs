//! Bare `scrim` CLI binary. Links no game plugins; delegates game scenarios to
//! the `runner` declared in `game.toml`.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    scrim::run(&scrim::Game::ENGINE)
}
