# Run `just` to list recipes. `just ci` runs the same checks as CI.

set shell := ["bash", "-euo", "pipefail", "-c"]

msrv := `grep -m1 '^rust-version' Cargo.toml | cut -d'"' -f2`

default:
    @just --list

# Run every CI check locally
ci: fmt-check clippy test doc deny msrv publish-dry-run zizmor

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

clippy:
    cargo clippy --locked --all-targets -- -D warnings
    cargo clippy --locked --all-targets --all-features -- -D warnings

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
    rustup toolchain install {{msrv}} --profile minimal --no-self-update
    cargo +{{msrv}} build --locked --all-targets --all-features

publish-dry-run:
    cargo publish --locked --dry-run

zizmor:
    zizmor --pedantic .github
