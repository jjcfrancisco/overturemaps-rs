//! `AsyncFileReader` over an `ObjectStore`, following parquet's
//! `examples/object_store.rs` (the built-in `ParquetObjectReader` is deprecated).

use std::ops::Range;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::future::BoxFuture;
use futures::{FutureExt, TryFutureExt};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::{AsyncFileReader, MetadataFetch, MetadataSuffixFetch};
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
        self.load_metadata_with_prefetch(options, prefetch)
    }
}

impl ObjectStoreReader {
    fn load_metadata_with_prefetch<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
        prefetch: usize,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
        async move {
            let mut stitcher = SuffixStitcher {
                reader: self,
                cached: None,
            };
            let metadata = ParquetMetaDataReader::new()
                .with_prefetch_hint(Some(prefetch))
                .with_arrow_reader_options(options)
                .load_via_suffix_and_finish(&mut stitcher)
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

/// Caches the initial suffix prefetch so that when a Parquet footer exceeds the
/// hint, the follow-up request fetches only the missing prefix range instead of
/// re-downloading the bytes already in memory.
struct SuffixStitcher<'a> {
    reader: &'a mut ObjectStoreReader,
    cached: Option<(u64, u64, Bytes)>,
}

impl MetadataFetch for &mut SuffixStitcher<'_> {
    fn fetch(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
        self.reader.get_bytes(range)
    }
}

impl MetadataSuffixFetch for &mut SuffixStitcher<'_> {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, Result<Bytes>> {
        async move {
            if let Some((cached_start, cached_end, cached_bytes)) = self.cached.take()
                && suffix > cached_bytes.len()
                && let Some(target_start) = cached_end.checked_sub(suffix as u64)
                && target_start < cached_start
            {
                let prefix = self
                    .reader
                    .store
                    .get_range(&self.reader.path, target_start..cached_start)
                    .await
                    .map_err(to_parquet_err)?;
                let mut combined = BytesMut::with_capacity(prefix.len() + cached_bytes.len());
                combined.extend_from_slice(&prefix);
                combined.extend_from_slice(&cached_bytes);
                return Ok(combined.freeze());
            }

            let options = GetOptions {
                range: Some(GetRange::Suffix(suffix as u64)),
                ..Default::default()
            };
            let resp = self
                .reader
                .store
                .get_opts(&self.reader.path, options)
                .await
                .map_err(to_parquet_err)?;
            let range = resp.range.clone();
            let bytes = resp.bytes().await.map_err(to_parquet_err)?;
            self.cached = Some((range.start, range.end, bytes.clone()));
            Ok(bytes)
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

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::Mutex;

    use arrow::array::{ArrayRef, Int32Array, RecordBatch};
    use async_trait::async_trait;
    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::{
        GetResult, ListResult, ObjectMeta, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use parquet::arrow::ArrowWriter;

    use super::*;

    #[derive(Debug)]
    struct SpyStore {
        inner: InMemory,
        ranges: Mutex<Vec<Option<GetRange>>>,
    }

    impl fmt::Display for SpyStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SpyStore")
        }
    }

    #[async_trait]
    impl ObjectStore for SpyStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.ranges.lock().unwrap().push(options.range.clone());
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn oversized_footer_fetches_only_missing_prefix() {
        let batch = RecordBatch::try_from_iter([(
            "x",
            Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
        )])
        .unwrap();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file_len = buf.len() as u64;

        let store = Arc::new(SpyStore {
            inner: InMemory::new(),
            ranges: Mutex::default(),
        });
        let path = Path::from("test.parquet");
        store.put(&path, Bytes::from(buf).into()).await.unwrap();

        // Force a miss by prefetching only 16 bytes (larger than the 8-byte tail,
        // smaller than the full Thrift footer).
        let mut reader = ObjectStoreReader::with_size(store.clone(), path, Some(file_len));
        let meta = reader.load_metadata_with_prefetch(None, 16).await.unwrap();
        assert_eq!(meta.num_row_groups(), 1);

        let ranges = store.ranges.lock().unwrap().clone();
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], Some(GetRange::Suffix(16)));
        match &ranges[1] {
            Some(GetRange::Bounded(r)) => {
                // Must end right where the 16-byte suffix began, with zero overlap.
                assert_eq!(r.end, file_len - 16);
                assert!(r.start < r.end);
            }
            other => panic!("expected bounded prefix read, got {other:?}"),
        }
    }
}
