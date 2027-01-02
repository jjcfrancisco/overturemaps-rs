use crate::OvertureType;

/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Fetching the STAC catalog over HTTP failed.
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    /// Reading from the object store failed.
    #[error(transparent)]
    ObjectStore(#[from] object_store::Error),

    /// Reading a Parquet file failed.
    #[error(transparent)]
    Parquet(#[from] parquet::errors::ParquetError),

    /// An Arrow compute or conversion step failed.
    #[error(transparent)]
    Arrow(#[from] arrow::error::ArrowError),

    /// The STAC catalog is not valid JSON.
    #[error("invalid STAC catalog JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// The STAC catalog, STAC index or registry is missing a field or has an unexpected shape.
    #[error("unexpected STAC content: {0}")]
    Stac(String),

    /// The release has no STAC index.
    #[error("release {0:?} not found")]
    ReleaseNotFound(String),

    /// The string is not a known Overture type.
    #[error("unknown Overture type {0:?}")]
    UnknownType(String),

    /// The bounding box is not valid.
    #[error("invalid bbox: {0}")]
    InvalidBBox(String),

    /// The release's STAC index lists no data files for the type.
    #[error("the STAC index for release {release} lists no {overture_type} files")]
    NoFilesForType {
        overture_type: OvertureType,
        release: String,
    },

    /// [`Query::columns`](crate::Query::columns) or [`Query::filter_fn`](crate::Query::filter_fn)
    /// was called with an empty column list.
    #[error("column selection must not be empty")]
    EmptyColumns,

    /// A column passed to [`Query::columns`](crate::Query::columns),
    /// [`Query::filter`](crate::Query::filter), or
    /// [`Query::filter_fn`](crate::Query::filter_fn) does not exist in the schema.
    #[error("{overture_type} schema has no column {column:?}")]
    UnknownColumn {
        overture_type: OvertureType,
        column: String,
    },

    /// A filter passed to [`Query::filter`](crate::Query::filter) is not valid for the schema.
    #[error("invalid filter: {0}")]
    InvalidFilter(String),
}

/// Result type used throughout this crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
