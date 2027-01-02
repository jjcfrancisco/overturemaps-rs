//! Async Rust client for [Overture Maps](https://overturemaps.org) data.
//!
//! It lists releases, streams features of one type as Arrow
//! [`RecordBatch`](arrow::array::RecordBatch)es (optionally narrowed by a
//! bounding box, column [`Filter`]s, or custom [`Query::filter_fn`] closures),
//! counts them, and looks up features by GERS ID.
//!
//! Queries use the release's STAC index to read only the files that overlap
//! the bbox, skip non-matching row groups via Parquet statistics, and filter
//! rows before decoding remaining output columns. Geometry stays as WKB and
//! the `geometry` field is tagged as `geoarrow.wkb` with `OGC:CRS84` metadata.
//!
//! ```no_run
//! use futures::TryStreamExt;
//! use overturemaps::{BBox, Client, OvertureType};
//!
//! # async fn run() -> overturemaps::Result<()> {
//! let client = Client::new()?;
//! let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?;
//! let mut stream = client.query(OvertureType::Place).bbox(bbox).stream().await?;
//! while let Some(batch) = stream.try_next().await? {
//!     println!("{} places", batch.num_rows());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! By default the client reads the public `overturemaps-us-west-2` bucket
//! anonymously and the catalog from <https://stac.overturemaps.org>. Use
//! [`Client::builder`] to read from any other [`ObjectStore`](object_store::ObjectStore),
//! such as a local mirror.
//!
//! The crate also compiles for `wasm32-unknown-unknown` (browsers, Web
//! Workers, and Cloudflare `workers-rs`), using the runtime's `fetch` API for
//! STAC requests and S3 byte-range reads.

#![cfg_attr(docsrs, feature(doc_cfg))]

mod client;
mod error;
mod expr;
mod filter;
mod gers;
mod query;
mod reader;
mod stac;
mod types;

pub use arrow;
pub use object_store;

pub use client::{
    Client, ClientBuilder, DEFAULT_BUCKET, DEFAULT_CATALOG_TTL, DEFAULT_REGION,
    DEFAULT_STAC_TIMEOUT, DEFAULT_STAC_URL,
};
pub use error::{Error, Result};
pub use expr::{Column, Filter, Scalar, col};
pub use gers::GersRecord;
pub use query::{DataFile, FeatureStream, Query};
pub use types::{BBox, OvertureType};

#[cfg(all(doctest, not(target_arch = "wasm32")))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
