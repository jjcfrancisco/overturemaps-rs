# Run `just` to list recipes. `just ci` runs the same checks as CI.

set shell := ["bash", "-euo", "pipefail", "-c"]

msrv := `grep -m1 '^rust-version' Cargo.toml | cut -d'"' -f2`

default:
    @just --list

# Run every CI check locally
ci: fmt-check clippy wasm test doc deny msrv publish-dry-run zizmor

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

clippy:
    cargo clippy --locked --all-targets -- -D warnings
    cargo clippy --locked --all-targets --all-features -- -D warnings

# Typecheck and lint for wasm32-unknown-unknown
wasm:
    rustup target add wasm32-unknown-unknown
    cargo clippy --locked --target wasm32-unknown-unknown --all-targets -- -D warnings
    cargo clippy --locked --target wasm32-unknown-unknown --all-targets --all-features -- -D warnings

# Run wasm32 integration tests in Node.js (requires matching wasm-bindgen-cli)
test-wasm:
    #!/usr/bin/env bash
    set -euo pipefail
    rustup target add wasm32-unknown-unknown
    if [[ "$(uname -s)" == "Darwin" && -z "${AR_wasm32_unknown_unknown:-}" && -x /opt/homebrew/opt/llvm/bin/llvm-ar ]]; then
        export AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar
    fi
    CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
        cargo test --locked --target wasm32-unknown-unknown --test wasm

# Unit, integration and doc tests (offline)
test:
    cargo test --locked --all-targets --all-features
    cargo test --locked --doc --all-features

# Live smoke test against the real Overture bucket (needs network)
test-live:
    cargo test --locked --test live -- --ignored --nocapture

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features

deny:
    cargo deny --locked check

# Build on the minimum supported Rust version from Cargo.toml
msrv:
    rustup toolchain install {{msrv}} --profile minimal --target wasm32-unknown-unknown --no-self-update
    cargo +{{msrv}} build --locked --all-targets --all-features
    cargo +{{msrv}} check --locked --target wasm32-unknown-unknown --all-targets --all-features

publish-dry-run:
    cargo publish --locked --dry-run

zizmor:
    zizmor --pedantic .github
