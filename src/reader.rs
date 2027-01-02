//! `AsyncFileReader` over an `ObjectStore`, following parquet's
//! `examples/object_store.rs` (the built-in `ParquetObjectReader` is deprecated).

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, TryFutureExt};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::{AsyncFileReader, MetadataSuffixFetch};
use parquet::errors::{ParquetError, Result};
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};

fn to_parquet_err(e: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(e))
}

/// Default suffix byte count prefetched when reading a Parquet footer.
///
/// Most Overture release footers fit within 1 MiB (~500–700 KiB for buildings,
/// addresses, divisions, base, and registry shards), avoiding the extra 8-byte
/// length probe round-trip. Larger footers (such as `place` and `segment`)
/// fetch only the remaining prefix in a second range read.
pub(crate) const FOOTER_PREFETCH_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct ObjectStoreReader {
    store: Arc<dyn ObjectStore>,
    path: Path,
    file_size: Option<u64>,
}

impl ObjectStoreReader {
    pub(crate) fn new(store: Arc<dyn ObjectStore>, path: Path) -> Self {
        Self {
            store,
            path,
            file_size: None,
        }
    }

    pub(crate) fn with_size(
        store: Arc<dyn ObjectStore>,
        path: Path,
        file_size: Option<u64>,
    ) -> Self {
        Self {
            store,
            path,
            file_size,
        }
    }

    fn prefetch_bytes(&self) -> usize {
        match self.file_size {
            Some(size) => usize::try_from(size)
                .map(|s| s.min(FOOTER_PREFETCH_BYTES))
                .unwrap_or(FOOTER_PREFETCH_BYTES),
            None => FOOTER_PREFETCH_BYTES,
        }
    }
}

impl AsyncFileReader for ObjectStoreReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
        self.store
            .get_range(&self.path, range)
            .map_err(to_parquet_err)
            .boxed()
    }

    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, Result<Vec<Bytes>>> {
        async move {
            self.store
                .get_ranges(&self.path, &ranges)
                .await
                .map_err(to_parquet_err)
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
        let prefetch = self.prefetch_bytes();
        async move {
            let metadata = ParquetMetaDataReader::new()
                .with_prefetch_hint(Some(prefetch))
                .with_arrow_reader_options(options)
                .load_via_suffix_and_finish(self)
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

impl MetadataSuffixFetch for &mut ObjectStoreReader {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, Result<Bytes>> {
        let options = GetOptions {
            range: Some(GetRange::Suffix(suffix as u64)),
            ..Default::default()
        };
        async move {
            let resp = self
                .store
                .get_opts(&self.path, options)
                .await
                .map_err(to_parquet_err)?;
            resp.bytes().await.map_err(to_parquet_err)
        }
        .boxed()
    }
}

/// Unwrap object_store errors that parquet wrapped, so callers can match on
/// [`crate::Error::ObjectStore`] (e.g. `NotFound`).
pub(crate) fn parquet_err(e: ParquetError) -> crate::Error {
    match e {
        ParquetError::External(inner) => match inner.downcast::<object_store::Error>() {
            Ok(os) => crate::Error::ObjectStore(*os),
            Err(other) => crate::Error::Parquet(ParquetError::External(other)),
        },
        other => crate::Error::Parquet(other),
    }
}
