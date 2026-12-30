use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::array::RecordBatch;
use arrow::datatypes::SchemaRef;
use futures::stream::{self, BoxStream};
use futures::{Stream, StreamExt, TryStreamExt, future};
use object_store::ObjectStore;
use object_store::path::Path;
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};

use crate::filter::{
    bbox_leaves, bbox_mask, bbox_row_filter, projected_schema, projection_mask, prune_by_bbox,
    tag_geometry, with_schema,
};
use crate::reader::{ObjectStoreReader, parquet_err};
use crate::stac::IndexEntry;
use crate::{BBox, Client, Error, OvertureType, Result};

/// A query for one Overture type, built with [`Client::query`].
///
/// ```no_run
/// # async fn run() -> overturemaps::Result<()> {
/// use futures::TryStreamExt;
/// use overturemaps::{BBox, Client, OvertureType};
///
/// let client = Client::new()?;
/// let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?;
/// let batches: Vec<_> = client
///     .query(OvertureType::Building)
///     .bbox(bbox)
///     .stream()
///     .await?
///     .try_collect()
///     .await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Query {
    client: Client,
    overture_type: OvertureType,
    bbox: Option<BBox>,
    release: Option<String>,
    columns: Option<Arc<[String]>>,
}

impl Query {
    pub(crate) fn new(client: Client, overture_type: OvertureType) -> Self {
        Self {
            client,
            overture_type,
            bbox: None,
            release: None,
            columns: None,
        }
    }

    /// Only return features whose bbox overlaps this one. Without it the
    /// query covers every feature of the type.
    pub fn bbox(mut self, bbox: BBox) -> Self {
        self.bbox = Some(bbox);
        self
    }

    /// Query this release instead of the latest one.
    pub fn release(mut self, release: impl Into<String>) -> Self {
        self.release = Some(release.into());
        self
    }

    /// Only read the named columns in [`Self::stream`].
    ///
    /// Names may be top-level columns (`"id"`, `"names"`) or dotted struct
    /// fields (`"names.primary"`, `"bbox.xmin"`). Output columns stay in the
    /// Parquet file's schema order, with structs narrowed to the requested
    /// fields. When [`Self::bbox`] is set, `bbox` is still used to filter rows
    /// even if it is not listed here.
    ///
    /// Calling this again replaces the previous selection. An empty list fails
    /// with [`Error::EmptyColumns`], and a column name that does not exist in
    /// the type's schema makes [`Self::stream`] fail with
    /// [`Error::UnknownColumn`].
    pub fn columns<I, S>(mut self, columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let cols: Vec<String> = columns
            .into_iter()
            .map(|c| c.as_ref().to_string())
            .collect();
        self.columns = Some(cols.into());
        self
    }

    /// Resolve the files to read: `(all files of the type, files overlapping the bbox)`.
    async fn files(&self) -> Result<(Vec<IndexEntry>, Vec<IndexEntry>)> {
        if self.columns.as_ref().is_some_and(|c| c.is_empty()) {
            return Err(Error::EmptyColumns);
        }
        let release = match &self.release {
            Some(r) => r.clone(),
            None => self.client.latest_release().await?,
        };
        let index = self.client.index(&release).await?;
        let of_type: Vec<IndexEntry> = index
            .iter()
            .filter(|e| e.collection == self.overture_type.as_str())
            .cloned()
            .collect();
        if of_type.is_empty() {
            return Err(Error::NoFilesForType {
                overture_type: self.overture_type,
                release,
            });
        }
        let matching = match &self.bbox {
            Some(q) => of_type
                .iter()
                .filter(|e| e.bbox.is_none_or(|b| b.intersects(q)))
                .cloned()
                .collect(),
            None => of_type.clone(),
        };
        Ok((of_type, matching))
    }

    /// Stream the matching features as Arrow record batches.
    ///
    /// When included, the `geometry` column stays as WKB and is tagged
    /// `geoarrow.wkb`. Files are read in parallel, so batches come back in no
    /// fixed order. Empty batches are skipped. If no file overlaps the bbox,
    /// the stream is empty but still has the query's schema.
    pub async fn stream(self) -> Result<FeatureStream> {
        let (of_type, matching) = self.files().await?;
        let store = Arc::clone(&self.client.inner.data);
        let schema_file = matching.first().unwrap_or(&of_type[0]).key.clone();
        let schema = {
            let reader = ObjectStoreReader::new(Arc::clone(&store), schema_file);
            let builder = ParquetRecordBatchStreamBuilder::new(reader)
                .await
                .map_err(parquet_err)?;
            match &self.columns {
                Some(cols) => {
                    let mask = projection_mask(
                        builder.schema(),
                        builder.parquet_schema(),
                        self.overture_type,
                        cols,
                    )?;
                    projected_schema(builder.schema(), &mask)
                }
                None => tag_geometry(builder.schema()),
            }
        };

        let bbox = self.bbox;
        let columns = self.columns;
        let overture_type = self.overture_type;
        let out_schema = Arc::clone(&schema);
        let inner = stream::iter(matching)
            .map(move |entry| {
                let store = Arc::clone(&store);
                let columns = columns.clone();
                stream::once(Box::pin(open_file(
                    store,
                    entry.key,
                    overture_type,
                    bbox,
                    columns,
                )))
                .try_flatten()
            })
            .flatten_unordered(self.client.inner.concurrency)
            .try_filter(|b| future::ready(b.num_rows() > 0))
            .and_then(move |b| future::ready(with_schema(b, &out_schema)))
            .boxed();

        Ok(FeatureStream { schema, inner })
    }

    /// Count the matching features.
    ///
    /// Without a bbox this sums the row counts in the STAC index. With a bbox
    /// it reads only the `bbox` column of the overlapping files.
    pub async fn count(self) -> Result<u64> {
        let (_, matching) = self.files().await?;
        let store = Arc::clone(&self.client.inner.data);
        let concurrency = self.client.inner.concurrency;
        let bbox = self.bbox;
        stream::iter(matching)
            .map(|entry| count_file(Arc::clone(&store), entry, bbox))
            .buffer_unordered(concurrency)
            .try_fold(0u64, |acc, n| future::ready(Ok(acc + n)))
            .await
    }
}

async fn open_file(
    store: Arc<dyn ObjectStore>,
    key: Path,
    overture_type: OvertureType,
    bbox: Option<BBox>,
    columns: Option<Arc<[String]>>,
) -> Result<BoxStream<'static, Result<RecordBatch>>> {
    let reader = ObjectStoreReader::new(store, key);
    let mut builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(parquet_err)?;
    if let Some(cols) = &columns {
        let mask = projection_mask(
            builder.schema(),
            builder.parquet_schema(),
            overture_type,
            cols,
        )?;
        builder = builder.with_projection(mask);
    }
    if let Some(q) = bbox {
        let leaves = bbox_leaves(builder.parquet_schema())?;
        let row_groups = prune_by_bbox(builder.metadata(), leaves, &q, true);
        let filter = bbox_row_filter(builder.parquet_schema(), q)?;
        builder = builder.with_row_groups(row_groups).with_row_filter(filter);
    }
    Ok(builder.build()?.map_err(parquet_err).boxed())
}

async fn count_file(
    store: Arc<dyn ObjectStore>,
    entry: IndexEntry,
    bbox: Option<BBox>,
) -> Result<u64> {
    let reader = ObjectStoreReader::new(store, entry.key);
    let Some(q) = bbox else {
        if let Some(n) = entry.num_rows {
            return Ok(n);
        }
        let builder = ParquetRecordBatchStreamBuilder::new(reader)
            .await
            .map_err(parquet_err)?;
        return Ok(builder.metadata().file_metadata().num_rows().max(0) as u64);
    };
    let builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(parquet_err)?;
    let leaves = bbox_leaves(builder.parquet_schema())?;
    let row_groups = prune_by_bbox(builder.metadata(), leaves, &q, true);
    let mask = ProjectionMask::leaves(builder.parquet_schema(), leaves);
    let mut stream = builder
        .with_row_groups(row_groups)
        .with_projection(mask)
        .build()?;
    let mut n = 0u64;
    while let Some(batch) = stream.try_next().await.map_err(parquet_err)? {
        n += bbox_mask(&batch, &q)?.true_count() as u64;
    }
    Ok(n)
}

/// Async stream of Arrow record batches returned by [`Query::stream`].
pub struct FeatureStream {
    schema: SchemaRef,
    inner: BoxStream<'static, Result<RecordBatch>>,
}

impl FeatureStream {
    /// Schema of every batch in the stream, with `geometry` (when included)
    /// tagged `geoarrow.wkb`.
    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl std::fmt::Debug for FeatureStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeatureStream")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl Stream for FeatureStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.poll_next_unpin(cx)
    }
}
