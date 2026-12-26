# Security Policy

## Scope

Scrim is a deterministic simulation and headless rendering engine built with `#![forbid(unsafe_code)]` across every workspace crate. Security-relevant boundaries include:

- **Untrusted snapshots and recordings (`scrim-core`):** Binary snapshot decoding enforces strict [`DecodeLimits`](crates/scrim-core/src/reflect.rs) (nesting depth, cumulative allocation bytes, `MIN_BYTES`, and zero-byte work budgets) to prevent out-of-memory or CPU amplification attacks.
- **Untrusted images and Render IR (`scrim-render`):** PNG decoding and contact-sheet composition enforce `MAX_PNG_FILE_BYTES`, `MAX_DECODE_BYTES`, `MAX_IMAGE_DIMENSION`, and `MAX_CLIP_BUFFER_BYTES` before allocation or GPU upload.
- **CLI runner delegation (`scrim`):** Scenario loading and `game.toml` runner delegation reject symlinks, parent-directory path traversal (`..`), and recursive delegation loops (`SCRIM_DELEGATE_DEPTH`).
- **Supply chain:** Dependencies are audited on every PR via `cargo deny --locked check` (`deny.toml`).

## Supported Versions

Scrim is currently in early alpha (`0.1.x-alpha`). Security fixes are applied on `main`.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub's **Report a vulnerability** button under the repository's **Security -> Advisories** tab (`https://github.com/G-Wang/scrim/security/advisories/new`).

Please include:
- A concise description of the issue and affected crate(s)
- Minimal reproduction steps (scenario TOML, malformed snapshot/PNG bytes, or CLI invocation)
- Target OS, CPU architecture, and Rust toolchain version (`rustc --version`)

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with you.
