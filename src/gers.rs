//! GERS ID lookups against the Overture GERS registry.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Int32Type};
use futures::stream::{self, StreamExt, TryStreamExt};
use object_store::path::Path;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::file::metadata::PageIndexPolicy;

use crate::filter::{
    bbox_leaves, ids_row_filter, leaf_index, prune_by_ids, prune_by_targets, select_pages_by_ids,
    tag_geometry, with_schema,
};
use crate::reader::{ObjectStoreReader, parquet_err};
use crate::stac::bbox_columns;
use crate::{BBox, Client, Error, OvertureType, Result};

/// A feature's entry in the GERS registry.
#[derive(Debug, Clone, PartialEq)]
pub struct GersRecord {
    /// The GERS ID, lowercase.
    pub id: String,
    pub version: i32,
    /// First release the feature appeared in.
    pub first_seen: Option<String>,
    /// Last release the feature appeared in.
    pub last_seen: Option<String>,
    /// Release in which the feature last changed.
    pub last_changed: Option<String>,
    pub bbox: Option<BBox>,
    /// The release the lookup ran against, which is always the latest.
    pub release: String,
    /// Object key of the data file that holds the feature in `release`,
    /// relative to the data store root. `None` if the feature isn't in
    /// `release` (it was removed).
    pub path: Option<String>,
}

impl GersRecord {
    /// The Overture feature type encoded in [`Self::path`], if present and recognized.
    pub fn overture_type(&self) -> Option<OvertureType> {
        self.path
            .as_deref()
            .and_then(|p| overture_type_from_path(p).ok())
    }
}

fn overture_type_from_path(path: &str) -> Result<OvertureType> {
    path.split('/')
        .find_map(|seg| seg.strip_prefix("type="))
        .ok_or_else(|| Error::Stac(format!("registry path {path:?} has no `type=` segment")))?
        .parse()
}

/// The first manifest file whose `max_id` is at or above `id`.
pub(crate) fn find_manifest_file<'a>(
    manifest: &'a [(String, String)],
    id: &str,
) -> Option<&'a str> {
    let i = manifest.partition_point(|(_, max_id)| max_id.as_str() < id);
    manifest.get(i).map(|(file, _)| file.as_str())
}

impl Client {
    /// Look up a GERS ID in the registry of the latest release.
    ///
    /// Returns `Ok(None)` if the ID isn't in the registry. A feature that was
    /// removed from the latest release is still returned, with `path: None`.
    ///
    /// If the cached catalog points at a registry file that no longer exists
    /// (a new release replaced it), the catalog is fetched again and the
    /// lookup retried once.
    pub async fn gers_lookup(&self, id: &str) -> Result<Option<GersRecord>> {
        let id = id.to_lowercase();
        let mut records = self.gers_lookup_many([&id]).await?;
        Ok(records.remove(&id))
    }

    /// Look up multiple GERS IDs in the registry of the latest release.
    ///
    /// IDs are matched case-insensitively and deduplicated. Missing IDs are
    /// omitted from the returned map. Features removed from the latest release
    /// are still returned, with `path: None`.
    ///
    /// IDs that belong to the same registry shard are read in one pass using
    /// row-group and page statistics, with up to
    /// [`ClientBuilder::concurrency`](crate::ClientBuilder::concurrency) shards
    /// read in parallel.
    ///
    /// If the cached catalog points at a registry file that no longer exists
    /// (a new release replaced it), the catalog is fetched again and the
    /// lookup retried once.
    pub async fn gers_lookup_many<I, S>(&self, ids: I) -> Result<HashMap<String, GersRecord>>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut unique: Vec<String> = ids
            .into_iter()
            .map(|id| id.as_ref().to_lowercase())
            .collect();
        unique.sort();
        unique.dedup();
        if unique.is_empty() {
            return Ok(HashMap::new());
        }
        match self.gers_lookup_many_once(&unique).await {
            Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => {
                self.refresh().await;
                self.gers_lookup_many_once(&unique).await
            }
            other => other,
        }
    }

    async fn gers_lookup_many_once(
        &self,
        sorted_ids: &[String],
    ) -> Result<HashMap<String, GersRecord>> {
        let catalog = self.catalog().await?;
        let registry = catalog
            .registry
            .as_ref()
            .ok_or_else(|| Error::Stac("catalog.json has no `registry` field".into()))?;

        let mut by_file: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for id in sorted_ids {
            if let Some(file) = find_manifest_file(&registry.manifest, id) {
                by_file
                    .entry(format!("{}/{file}", registry.prefix))
                    .or_default()
                    .push(id.clone());
            }
        }
        if by_file.is_empty() {
            return Ok(HashMap::new());
        }

        let latest = catalog.latest.clone();
        let batches: Vec<Vec<GersRecord>> = stream::iter(by_file)
            .map(|(path_str, ids)| {
                let latest = latest.clone();
                async move {
                    let key = Path::parse(&path_str).map_err(object_store::Error::from)?;
                    let Some(batch) = read_registry_by_ids(self, key, &ids).await? else {
                        return Ok(Vec::new());
                    };
                    records_from_batch(&batch, &latest)
                }
            })
            .buffer_unordered(self.inner.concurrency)
            .try_collect()
            .await?;

        let mut out = HashMap::with_capacity(sorted_ids.len());
        for records in batches {
            for record in records {
                out.insert(record.id.clone(), record);
            }
        }
        Ok(out)
    }

    /// Read the feature with this GERS ID from the latest release.
    ///
    /// Returns `Ok(None)` if the ID isn't in the registry or the feature isn't
    /// in the latest release. The batch has one row and the same schema as
    /// [`crate::Query::stream`].
    pub async fn feature_by_id(&self, id: &str) -> Result<Option<RecordBatch>> {
        let Some(record) = self.gers_lookup(id).await? else {
            return Ok(None);
        };
        let Some(path) = &record.path else {
            return Ok(None);
        };
        let key = Path::parse(path).map_err(object_store::Error::from)?;
        let targets = [(record.id.as_str(), record.bbox)];
        let ids = [record.id.clone()];
        let Some(batch) = read_features_by_ids(self, key, &ids, &targets).await? else {
            return Ok(None);
        };
        let schema = tag_geometry(&batch.schema());
        with_schema(batch, &schema).map(Some)
    }

    /// Read features for multiple GERS IDs from the latest release, grouped by
    /// [`OvertureType`].
    ///
    /// IDs are matched case-insensitively and deduplicated. Unknown IDs and
    /// features removed from the latest release are omitted. Each returned
    /// [`RecordBatch`] has the same schema as [`crate::Query::stream`] for its
    /// type (with `geometry` tagged as `geoarrow.wkb` with `OGC:CRS84` metadata)
    /// and contains all matching features of that type.
    pub async fn features_by_id<I, S>(&self, ids: I) -> Result<HashMap<OvertureType, RecordBatch>>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let records = self.gers_lookup_many(ids).await?;
        self.features_from_records(records.values()).await
    }

    /// Read the features for a set of [`GersRecord`]s, grouped by
    /// [`OvertureType`].
    ///
    /// Records without a `path` (removed features) are skipped. Records that
    /// live in the same Parquet data file are read together in one pass, with
    /// up to [`ClientBuilder::concurrency`](crate::ClientBuilder::concurrency)
    /// files read in parallel.
    pub async fn features_from_records<'a, I>(
        &self,
        records: I,
    ) -> Result<HashMap<OvertureType, RecordBatch>>
    where
        I: IntoIterator<Item = &'a GersRecord>,
    {
        type FileTargets = BTreeMap<String, Option<BBox>>;
        let mut by_file: BTreeMap<(OvertureType, String), FileTargets> = BTreeMap::new();

        for record in records {
            let Some(path) = &record.path else {
                continue;
            };
            let overture_type = overture_type_from_path(path)?;
            by_file
                .entry((overture_type, path.clone()))
                .or_default()
                .entry(record.id.to_lowercase())
                .or_insert(record.bbox);
        }
        if by_file.is_empty() {
            return Ok(HashMap::new());
        }

        let per_file: Vec<(OvertureType, Option<RecordBatch>)> = stream::iter(by_file)
            .map(|((overture_type, path_str), id_bboxes)| async move {
                let key = Path::parse(&path_str).map_err(object_store::Error::from)?;
                let sorted_ids: Vec<String> = id_bboxes.keys().cloned().collect();
                let targets: Vec<(&str, Option<BBox>)> = id_bboxes
                    .iter()
                    .map(|(id, bbox)| (id.as_str(), *bbox))
                    .collect();
                let Some(batch) = read_features_by_ids(self, key, &sorted_ids, &targets).await?
                else {
                    return Ok::<_, Error>((overture_type, None));
                };
                let schema = tag_geometry(&batch.schema());
                Ok((overture_type, Some(with_schema(batch, &schema)?)))
            })
            .buffer_unordered(self.inner.concurrency)
            .try_collect()
            .await?;

        let mut by_type: HashMap<OvertureType, Vec<RecordBatch>> = HashMap::new();
        for (overture_type, batch) in per_file {
            if let Some(batch) = batch {
                by_type.entry(overture_type).or_default().push(batch);
            }
        }

        let mut out = HashMap::with_capacity(by_type.len());
        for (overture_type, batches) in by_type {
            if batches.len() == 1 {
                out.insert(overture_type, batches.into_iter().next().unwrap());
            } else {
                let schema = batches[0].schema();
                out.insert(overture_type, concat_batches(&schema, &batches)?);
            }
        }
        Ok(out)
    }
}

/// Read rows matching any ID in `sorted_ids` (sorted ascending) from one
/// registry Parquet file, using `id` row-group and page statistics.
async fn read_registry_by_ids(
    client: &Client,
    key: Path,
    sorted_ids: &[String],
) -> Result<Option<RecordBatch>> {
    let reader = ObjectStoreReader::new(Arc::clone(&client.inner.data), key);
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(reader, options)
        .await
        .map_err(parquet_err)?;
    let parquet_schema = builder.parquet_schema();
    let id_leaf = leaf_index(parquet_schema, &["id"])
        .ok_or_else(|| Error::Stac("parquet file has no `id` column".into()))?;
    let row_groups = prune_by_ids(builder.metadata(), id_leaf, sorted_ids);
    if row_groups.is_empty() {
        return Ok(None);
    }
    let selection = select_pages_by_ids(builder.metadata(), &row_groups, id_leaf, sorted_ids);
    let id_set: HashSet<String> = sorted_ids.iter().cloned().collect();
    let filter = ids_row_filter(parquet_schema, id_set)?;
    let schema = Arc::clone(builder.schema());
    let mut builder = builder.with_row_groups(row_groups);
    if let Some(selection) = selection {
        builder = builder.with_row_selection(selection);
    }
    let batches: Vec<RecordBatch> = builder
        .with_row_filter(filter)
        .build()?
        .try_collect()
        .await
        .map_err(parquet_err)?;
    let batch = concat_batches(&schema, &batches)?;
    Ok((batch.num_rows() > 0).then_some(batch))
}

/// Read rows matching `targets` from one data Parquet file, pruning row groups
/// by each target's `(id, bbox)` statistics and selecting pages when available.
async fn read_features_by_ids(
    client: &Client,
    key: Path,
    sorted_ids: &[String],
    targets: &[(&str, Option<BBox>)],
) -> Result<Option<RecordBatch>> {
    let reader = ObjectStoreReader::new(Arc::clone(&client.inner.data), key);
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(reader, options)
        .await
        .map_err(parquet_err)?;
    let parquet_schema = builder.parquet_schema();
    let id_leaf = leaf_index(parquet_schema, &["id"])
        .ok_or_else(|| Error::Stac("parquet file has no `id` column".into()))?;
    let bbox_cols = bbox_leaves(parquet_schema).ok();
    let row_groups = prune_by_targets(builder.metadata(), id_leaf, bbox_cols, targets);
    if row_groups.is_empty() {
        return Ok(None);
    }
    let selection = select_pages_by_ids(builder.metadata(), &row_groups, id_leaf, sorted_ids);
    let id_set: HashSet<String> = sorted_ids.iter().cloned().collect();
    let filter = ids_row_filter(parquet_schema, id_set)?;
    let schema = Arc::clone(builder.schema());
    let mut builder = builder.with_row_groups(row_groups);
    if let Some(selection) = selection {
        builder = builder.with_row_selection(selection);
    }
    let batches: Vec<RecordBatch> = builder
        .with_row_filter(filter)
        .build()?
        .try_collect()
        .await
        .map_err(parquet_err)?;
    let batch = concat_batches(&schema, &batches)?;
    Ok((batch.num_rows() > 0).then_some(batch))
}

fn records_from_batch(batch: &RecordBatch, release: &str) -> Result<Vec<GersRecord>> {
    let opt_utf8 = |name: &str| -> Result<Option<arrow::array::ArrayRef>> {
        batch
            .column_by_name(name)
            .map(|c| cast(c, &DataType::Utf8))
            .transpose()
            .map_err(Into::into)
    };
    let str_at = |col: &Option<arrow::array::ArrayRef>, row: usize| -> Option<String> {
        let s = col.as_ref()?.as_string::<i32>();
        s.is_valid(row).then(|| s.value(row).to_string())
    };

    let id_col = opt_utf8("id")?;
    let version = batch
        .column_by_name("version")
        .ok_or_else(|| Error::Stac("registry has no `version` column".into()))?;
    let version = cast(version, &DataType::Int32)?;
    let version = version.as_primitive::<Int32Type>();
    let first_seen = opt_utf8("first_seen")?;
    let last_seen = opt_utf8("last_seen")?;
    let last_changed = opt_utf8("last_changed")?;
    let path_col = opt_utf8("path")?;
    let bboxes = batch
        .column_by_name("bbox")
        .map(|c| bbox_columns(c.as_struct()))
        .transpose()?;

    let mut records = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let id =
            str_at(&id_col, row).ok_or_else(|| Error::Stac("registry row has no id".into()))?;
        if !version.is_valid(row) {
            return Err(Error::Stac(format!("registry row {id} has no version")));
        }
        let path = str_at(&path_col, row)
            .map(|p| format!("release/{release}/{}", p.trim_start_matches('/')));
        records.push(GersRecord {
            id,
            version: version.value(row),
            first_seen: str_at(&first_seen, row),
            last_seen: str_at(&last_seen, row),
            last_changed: str_at(&last_changed, row),
            bbox: bboxes.as_ref().and_then(|b| b.get(row)),
            release: release.to_string(),
            path,
        });
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_search_finds_first_file_at_or_above_id() {
        let m: Vec<(String, String)> = [("f0", "3"), ("f1", "6"), ("f2", "9")]
            .iter()
            .map(|(f, id)| (f.to_string(), id.to_string()))
            .collect();
        assert_eq!(find_manifest_file(&m, "0"), Some("f0"));
        assert_eq!(find_manifest_file(&m, "3"), Some("f0"));
        assert_eq!(find_manifest_file(&m, "4"), Some("f1"));
        assert_eq!(find_manifest_file(&m, "9"), Some("f2"));
        assert_eq!(find_manifest_file(&m, "a"), None);
        assert_eq!(find_manifest_file(&[], "a"), None);
    }
}
