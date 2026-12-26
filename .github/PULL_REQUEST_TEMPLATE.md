## Summary
- What changed and why:
- Provenance (`original` / `clean-room rewrite` / `hardened port (permissive/owned source only)`):

## Verification Proof
- [ ] `cargo xtask verify` passes locally (`ip-check`, `fmt`, `clippy --locked`, `doc -D warnings`, `test --locked`, determinism check)
- [ ] Tests cover both happy paths and negative/boundary failure cases
- [ ] Determinism hash status: `unchanged` / `new case added` / `intentional change (explained below)`
- [ ] `THIRD_PARTY.md` updated if any external algorithm or dependency notice applies

## Independent / Adversarial Review Sign-Off
- Reviewer pass run: `yes` / `n/a (trivial docs-only change)`
- Blocking (`P0`/`P1`) findings caught and fixed:
  -
