# AGENTS.md

Guidance for coding agents working in `overturemaps-rs`.

## Scope

- Output is Apache Arrow only. Keep geometry as WKB with `geoarrow.wkb` and `OGC:CRS84` field metadata.

## Build and target constraints

- CI compiles `--all-features` on both the MSRV (`rust-version` in `Cargo.toml`) and `wasm32-unknown-unknown`. Optional features must not introduce higher-MSRV or native-only dependencies.
- `RUSTFLAGS=-D warnings` and `RUSTDOCFLAGS=-D warnings` are enforced in CI. Fix all compiler, clippy, and rustdoc warnings.
- `README.md` code blocks are compiled as doctests via `src/lib.rs`. Keep examples compiling.
- `cargo-deny` (`deny.toml`) enforces dependency advisories, bans, licenses, and sources.

## Verification

Use the `justfile` recipes (run `just --list` for all targets):

- `just ci`: full local mirror of CI (`fmt-check`, `clippy`, `wasm`, `test`, `doc`, `deny`, `msrv`, `publish-dry-run`, `zizmor`).
- `just test`: offline unit, integration, and doc tests (`--all-features`).
- `just wasm` and `just test-wasm`: lint and run `wasm32-unknown-unknown` tests in Node.js (on macOS, `llvm-ar` is required via `AR_wasm32_unknown_unknown`).
- `just test-live`: network smoke tests against the public Overture bucket.
