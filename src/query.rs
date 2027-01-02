use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::array::{BooleanArray, RecordBatch};
use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use futures::stream::{self, BoxStream};
use futures::{Stream, StreamExt, TryStreamExt, future};
use object_store::ObjectStore;
use object_store::path::Path;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowReaderMetadata, ArrowReaderOptions, RowFilter,
};

use crate::expr::{CompiledFilter, CustomFilter, Filter};
use crate::filter::{
    bbox_leaves, bbox_predicate, drop_nulls, projected_schema, projection_mask, rg_matches_bbox,
    tag_geometry, with_schema,
};
use crate::reader::{ObjectStoreReader, parquet_err};
use crate::stac::IndexEntry;
use crate::{BBox, Client, Error, OvertureType, Result};

/// Metadata for one Parquet data file in a release's STAC index, returned by
/// [`Query::files`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DataFile {
    /// Object key of the file, relative to the [`Client::data_store`] root.
    pub path: Path,
    /// Size of the file in bytes, when recorded in the STAC index.
    pub size: Option<u64>,
    /// Number of rows in the file, when recorded in the STAC index.
    pub num_rows: Option<u64>,
    /// Bounding box of the features in the file, when recorded in the STAC index.
    pub bbox: Option<BBox>,
}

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
    filters: Arc<[Filter]>,
    filter_fns: Arc<[CustomFilter]>,
}

impl Query {
    pub(crate) fn new(client: Client, overture_type: OvertureType) -> Self {
        Self {
            client,
            overture_type,
            bbox: None,
            release: None,
            columns: None,
            filters: Arc::from([]),
            filter_fns: Arc::from([]),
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
    /// fields. When [`Self::bbox`], [`Self::filter`], or [`Self::filter_fn`]
    /// is set, its filter columns are still used to filter rows even if they
    /// are not listed here.
    ///
    /// Calling this again replaces the previous selection. An empty list fails
    /// with [`Error::EmptyColumns`], and a column name that does not exist in
    /// the type's schema makes [`Self::stream`] and [`Self::schema`] fail with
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

    /// Only return features matching `filter` in [`Self::stream`] and [`Self::count`].
    ///
    /// Build a [`Filter`] with [`col`](crate::col) (for example,
    /// `col("subtype").eq("road")` or `col("height").gt(50.0)`). Calling this
    /// multiple times combines all filters with `AND` in the order added.
    ///
    /// Parquet row groups whose `min`/`max` or `null_count` statistics rule out
    /// a match are skipped before reading any column data, and surviving row
    /// groups decode only the filter columns before reading remaining output
    /// columns.
    ///
    /// Referencing a missing column fails with [`Error::UnknownColumn`], and
    /// an incompatible value or column type fails with [`Error::InvalidFilter`].
    pub fn filter(mut self, filter: Filter) -> Self {
        let mut next: Vec<Filter> = self.filters.iter().cloned().collect();
        next.push(filter);
        self.filters = next.into();
        self
    }

    /// Filter features in [`Self::stream`] and [`Self::count`] with a custom
    /// Arrow predicate over the named `columns`.
    ///
    /// `columns` follows the same top-level or dotted struct syntax as
    /// [`Self::columns`] (`"names.primary"`, `"sources"`). Each `RecordBatch`
    /// passed to `predicate` contains only those columns in file schema order
    /// (with structs narrowed to the requested fields), and `predicate` must
    /// return a [`BooleanArray`] of `batch.num_rows()` elements (`NULL` entries
    /// are treated as `false`).
    ///
    /// Custom predicates run after [`Self::bbox`] and [`Self::filter`] stages,
    /// so they only decode and inspect rows that survived earlier filters.
    /// Unlike [`Self::filter`], closures cannot prune whole row groups from
    /// Parquet footer statistics.
    pub fn filter_fn<I, S, F>(mut self, columns: I, predicate: F) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: Fn(&RecordBatch) -> std::result::Result<BooleanArray, ArrowError>
            + Send
            + Sync
            + 'static,
    {
        let mut next: Vec<CustomFilter> = self.filter_fns.iter().cloned().collect();
        next.push(CustomFilter::new(columns, predicate));
        self.filter_fns = next.into();
        self
    }

    /// Resolve the files to read: `(all files of the type, files overlapping the bbox)`.
    async fn resolve_files(&self) -> Result<(Vec<IndexEntry>, Vec<IndexEntry>)> {
        if self.columns.as_ref().is_some_and(|c| c.is_empty()) {
            return Err(Error::EmptyColumns);
        }
        for filter in self.filters.iter() {
            filter.validate()?;
        }
        for custom in self.filter_fns.iter() {
            custom.validate_non_empty()?;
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

    async fn load_validated_metadata(
        &self,
        entry: &IndexEntry,
        validate_columns: bool,
    ) -> Result<(ArrowReaderMetadata, SchemaRef)> {
        let mut reader = ObjectStoreReader::with_size(
            Arc::clone(&self.client.inner.data),
            entry.key.clone(),
            entry.size,
        );
        let metadata = ArrowReaderMetadata::load_async(&mut reader, ArrowReaderOptions::default())
            .await
            .map_err(parquet_err)?;
        for filter in self.filters.iter() {
            filter.compile(
                metadata.schema(),
                metadata.parquet_schema(),
                self.overture_type,
            )?;
        }
        for custom in self.filter_fns.iter() {
            custom.compile(
                metadata.schema(),
                metadata.parquet_schema(),
                self.overture_type,
            )?;
        }
        let schema = match (&self.columns, validate_columns) {
            (Some(cols), true) => {
                let mask = projection_mask(
                    metadata.schema(),
                    metadata.parquet_schema(),
                    self.overture_type,
                    cols,
                )?;
                projected_schema(metadata.schema(), &mask)
            }
            _ => tag_geometry(metadata.schema()),
        };
        Ok((metadata, schema))
    }

    /// List the Parquet data files in the STAC index that match this query,
    /// without reading any data file.
    ///
    /// When [`Self::bbox`] is set, only files whose bounding box overlaps it
    /// are returned, which may be empty.
    pub async fn files(self) -> Result<Vec<DataFile>> {
        let (_, matching) = self.resolve_files().await?;
        Ok(matching
            .into_iter()
            .map(|e| DataFile {
                path: e.key,
                size: e.size,
                num_rows: e.num_rows,
                bbox: e.bbox,
            })
            .collect())
    }

    /// Read the output Arrow schema for this query from one Parquet file
    /// footer, without reading feature rows.
    ///
    /// Respects [`Self::columns`], validates any [`Self::filter`] or
    /// [`Self::filter_fn`] columns, and tags `geometry` (when included) as
    /// `geoarrow.wkb` with `OGC:CRS84` metadata.
    pub async fn schema(self) -> Result<SchemaRef> {
        let (of_type, matching) = self.resolve_files().await?;
        let schema_entry = matching.first().unwrap_or(&of_type[0]);
        let (_, schema) = self.load_validated_metadata(schema_entry, true).await?;
        Ok(schema)
    }

    /// Stream the matching features as Arrow record batches.
    ///
    /// When included, the `geometry` column stays as WKB and is tagged
    /// `geoarrow.wkb` with `OGC:CRS84` metadata. Files are read in parallel,
    /// so batches come back in no fixed order. Empty batches are skipped. If
    /// no file overlaps the bbox, the stream is empty but still has the
    /// query's schema.
    pub async fn stream(self) -> Result<FeatureStream> {
        let (of_type, matching) = self.resolve_files().await?;
        let schema_entry = matching.first().unwrap_or(&of_type[0]);
        let (first_meta, schema) = self.load_validated_metadata(schema_entry, true).await?;
        let store = Arc::clone(&self.client.inner.data);

        let bbox = self.bbox;
        let columns = self.columns;
        let filters = self.filters;
        let filter_fns = self.filter_fns;
        let overture_type = self.overture_type;
        let out_schema = Arc::clone(&schema);
        let mut preloaded = (!matching.is_empty()).then_some(first_meta);
        let inner = stream::iter(matching)
            .map(move |entry| {
                let store = Arc::clone(&store);
                let columns = columns.clone();
                let filters = Arc::clone(&filters);
                let filter_fns = Arc::clone(&filter_fns);
                let cached_meta = preloaded.take();
                stream::once(Box::pin(open_file(
                    store,
                    entry,
                    cached_meta,
                    overture_type,
                    bbox,
                    columns,
                    filters,
                    filter_fns,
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
    /// Without [`Self::bbox`], [`Self::filter`], or [`Self::filter_fn`], this
    /// sums the row counts in the STAC index. Otherwise it prunes files and row
    /// groups using metadata and reads only the columns referenced by the
    /// active filters.
    pub async fn count(self) -> Result<u64> {
        let (of_type, matching) = self.resolve_files().await?;
        let has_predicates = !self.filters.is_empty() || !self.filter_fns.is_empty();
        if matching.is_empty() && has_predicates {
            let _ = self.load_validated_metadata(&of_type[0], false).await?;
            return Ok(0);
        }
        let store = Arc::clone(&self.client.inner.data);
        let concurrency = self.client.inner.concurrency;
        let overture_type = self.overture_type;
        let bbox = self.bbox;
        let filters = self.filters;
        let filter_fns = self.filter_fns;
        stream::iter(matching)
            .map(|entry| {
                count_file(
                    Arc::clone(&store),
                    entry,
                    overture_type,
                    bbox,
                    Arc::clone(&filters),
                    Arc::clone(&filter_fns),
                )
            })
            .buffer_unordered(concurrency)
            .try_fold(0u64, |acc, n| future::ready(Ok(acc + n)))
            .await
    }
}

struct FileFilterPlan {
    row_groups: Option<Vec<usize>>,
    stages: Vec<Box<dyn ArrowPredicate>>,
}

fn build_filter_plan(
    metadata: &ArrowReaderMetadata,
    overture_type: OvertureType,
    bbox: Option<BBox>,
    filters: &[Filter],
    filter_fns: &[CustomFilter],
) -> Result<FileFilterPlan> {
    let compiled: Vec<CompiledFilter> = filters
        .iter()
        .map(|f| f.compile(metadata.schema(), metadata.parquet_schema(), overture_type))
        .collect::<Result<_>>()?;
    let custom_stages: Vec<Box<dyn ArrowPredicate>> = filter_fns
        .iter()
        .map(|f| f.compile(metadata.schema(), metadata.parquet_schema(), overture_type))
        .collect::<Result<_>>()?;

    let row_groups = if bbox.is_some() || !compiled.is_empty() {
        let bbox_cols = match bbox {
            Some(_) => Some(bbox_leaves(metadata.parquet_schema())?),
            None => None,
        };
        let kept = metadata
            .metadata()
            .row_groups()
            .iter()
            .enumerate()
            .filter(|(_, rg)| {
                let bbox_ok = match (&bbox, bbox_cols) {
                    (Some(q), Some(leaves)) => rg_matches_bbox(rg, leaves, q, true),
                    _ => true,
                };
                bbox_ok && compiled.iter().all(|f| f.matches_row_group(rg))
            })
            .map(|(i, _)| i)
            .collect();
        Some(kept)
    } else {
        None
    };

    let mut stages =
        Vec::with_capacity(usize::from(bbox.is_some()) + compiled.len() + custom_stages.len());
    if let Some(q) = bbox {
        stages.push(bbox_predicate(metadata.parquet_schema(), q)?);
    }
    for f in compiled {
        stages.push(f.into_predicate(metadata.parquet_schema()));
    }
    stages.extend(custom_stages);

    Ok(FileFilterPlan { row_groups, stages })
}

#[allow(clippy::too_many_arguments)]
async fn open_file(
    store: Arc<dyn ObjectStore>,
    entry: IndexEntry,
    cached_meta: Option<ArrowReaderMetadata>,
    overture_type: OvertureType,
    bbox: Option<BBox>,
    columns: Option<Arc<[String]>>,
    filters: Arc<[Filter]>,
    filter_fns: Arc<[CustomFilter]>,
) -> Result<BoxStream<'static, Result<RecordBatch>>> {
    let mut reader = ObjectStoreReader::with_size(store, entry.key, entry.size);
    let metadata = match cached_meta {
        Some(m) => m,
        None => ArrowReaderMetadata::load_async(&mut reader, ArrowReaderOptions::default())
            .await
            .map_err(parquet_err)?,
    };
    let plan = build_filter_plan(&metadata, overture_type, bbox, &filters, &filter_fns)?;
    if plan.row_groups.as_ref().is_some_and(Vec::is_empty) {
        return Ok(stream::empty().boxed());
    }
    let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(reader, metadata);
    if let Some(cols) = &columns {
        let mask = projection_mask(
            builder.schema(),
            builder.parquet_schema(),
            overture_type,
            cols,
        )?;
        builder = builder.with_projection(mask);
    }
    if let Some(rgs) = plan.row_groups {
        builder = builder.with_row_groups(rgs);
    }
    if !plan.stages.is_empty() {
        builder = builder.with_row_filter(RowFilter::new(plan.stages));
    }
    Ok(builder.build()?.map_err(parquet_err).boxed())
}

async fn count_file(
    store: Arc<dyn ObjectStore>,
    entry: IndexEntry,
    overture_type: OvertureType,
    bbox: Option<BBox>,
    filters: Arc<[Filter]>,
    filter_fns: Arc<[CustomFilter]>,
) -> Result<u64> {
    let mut reader = ObjectStoreReader::with_size(store, entry.key, entry.size);
    if bbox.is_none() && filters.is_empty() && filter_fns.is_empty() {
        if let Some(n) = entry.num_rows {
            return Ok(n);
        }
        let metadata = ArrowReaderMetadata::load_async(&mut reader, ArrowReaderOptions::default())
            .await
            .map_err(parquet_err)?;
        return Ok(metadata.metadata().file_metadata().num_rows().max(0) as u64);
    }
    let metadata = ArrowReaderMetadata::load_async(&mut reader, ArrowReaderOptions::default())
        .await
        .map_err(parquet_err)?;
    let mut plan = build_filter_plan(&metadata, overture_type, bbox, &filters, &filter_fns)?;
    if plan.row_groups.as_ref().is_some_and(Vec::is_empty) {
        return Ok(0);
    }
    let mut last = plan
        .stages
        .pop()
        .expect("at least one predicate stage when counting filtered rows");
    let final_projection = last.projection().clone();
    let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(reader, metadata)
        .with_projection(final_projection);
    if let Some(rgs) = plan.row_groups {
        builder = builder.with_row_groups(rgs);
    }
    if !plan.stages.is_empty() {
        builder = builder.with_row_filter(RowFilter::new(plan.stages));
    }
    let mut stream = builder.build()?;
    let mut n = 0u64;
    while let Some(batch) = stream.try_next().await.map_err(parquet_err)? {
        n += drop_nulls(last.evaluate(batch)?).true_count() as u64;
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
    /// tagged `geoarrow.wkb` with `OGC:CRS84` metadata.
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
