# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.8](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.7...v0.1.8) - 2027-01-01

### Other

- document query hooks in README and add AGENTS.md

## [0.1.7](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.6...v0.1.7) - 2027-01-01

### Added

- *(gers)* add batch GERS lookup and feature fetch

### Other

- *(filter)* narrow row-group targets via binary search

## [0.1.6](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.5...v0.1.6) - 2027-01-01

### Added

- add GeoArrow CRS84 metadata and DataFusion query hooks

### Fixed

- merge CRS84 metadata and match STAC size to selected href

## [0.1.5](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.4...v0.1.5) - 2026-12-31

### Added

- add wasm32-unknown-unknown support

### Fixed

- *(wasm)* enforce S3 request timeouts and test ranged fetch

## [0.1.4](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.3...v0.1.4) - 2026-12-30

### Added

- *(query)* add column selection to Query

## [0.1.3](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.2...v0.1.3) - 2026-12-30

### Other

- cover Parquet row-group pruning with Float32 bounds

## [0.1.2](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.1...v0.1.2) - 2026-12-27

### Added

- add optional geo-types feature for BBox from Rect

## [0.1.1](https://github.com/jjcfrancisco/overturemaps-rs/compare/v0.1.0...v0.1.1) - 2026-12-27

### Other

- fix README examples and trim sections
