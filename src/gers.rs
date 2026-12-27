//! GERS ID lookups against the Overture GERS registry.

use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Int32Type};
use futures::TryStreamExt;
use object_store::path::Path;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::file::metadata::PageIndexPolicy;

use crate::filter::{
    bbox_leaves, id_row_filter, leaf_index, prune_by_bbox, prune_by_id, select_pages_by_id,
    tag_geometry, with_schema,
};
use crate::reader::{ObjectStoreReader, parquet_err};
use crate::stac::bbox_columns;
use crate::{BBox, Client, Error, Result};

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
        match self.gers_lookup_once(&id).await {
            Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => {
                self.refresh().await;
                self.gers_lookup_once(&id).await
            }
            other => other,
        }
    }

    async fn gers_lookup_once(&self, id: &str) -> Result<Option<GersRecord>> {
        let catalog = self.catalog().await?;
        let registry = catalog
            .registry
            .as_ref()
            .ok_or_else(|| Error::Stac("catalog.json has no `registry` field".into()))?;
        let Some(file) = find_manifest_file(&registry.manifest, id) else {
            return Ok(None);
        };
        let key = Path::parse(format!("{}/{file}", registry.prefix))
            .map_err(object_store::Error::from)?;
        let Some(batch) = read_by_id(self, key, id, None).await? else {
            return Ok(None);
        };
        record_from_batch(&batch, &catalog.latest).map(Some)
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
        let Some(batch) = read_by_id(self, key, &record.id, record.bbox).await? else {
            return Ok(None);
        };
        let schema = tag_geometry(&batch.schema());
        with_schema(batch, &schema).map(Some)
    }
}

/// Read the rows with `id` from one parquet file, using `bbox` (if any) and
/// `id` column statistics to skip row groups.
async fn read_by_id(
    client: &Client,
    key: Path,
    id: &str,
    bbox: Option<BBox>,
) -> Result<Option<RecordBatch>> {
    let reader = ObjectStoreReader::new(Arc::clone(&client.inner.data), key);
    // The page index lets the reader fetch only the pages that hold the
    // matching row, rather than whole column chunks.
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(reader, options)
        .await
        .map_err(parquet_err)?;
    let parquet_schema = builder.parquet_schema();
    let id_leaf = leaf_index(parquet_schema, &["id"])
        .ok_or_else(|| Error::Stac("parquet file has no `id` column".into()))?;
    let mut row_groups = prune_by_id(builder.metadata(), id_leaf, id);
    if let (Some(b), Ok(leaves)) = (bbox, bbox_leaves(parquet_schema)) {
        let by_bbox = prune_by_bbox(builder.metadata(), leaves, &b, false);
        row_groups.retain(|rg| by_bbox.contains(rg));
    }
    let selection = select_pages_by_id(builder.metadata(), &row_groups, id_leaf, id);
    let filter = id_row_filter(parquet_schema, id.to_string())?;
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

fn record_from_batch(batch: &RecordBatch, release: &str) -> Result<GersRecord> {
    let string = |name: &str| -> Result<Option<String>> {
        let Some(col) = batch.column_by_name(name) else {
            return Ok(None);
        };
        let col = cast(col, &DataType::Utf8)?;
        let col = col.as_string::<i32>();
        Ok(col.is_valid(0).then(|| col.value(0).to_string()))
    };
    let id = string("id")?.ok_or_else(|| Error::Stac("registry row has no id".into()))?;
    let version = batch
        .column_by_name("version")
        .ok_or_else(|| Error::Stac("registry has no `version` column".into()))?;
    let version = cast(version, &DataType::Int32)?;
    let version = version.as_primitive::<Int32Type>();
    if !version.is_valid(0) {
        return Err(Error::Stac(format!("registry row {id} has no version")));
    }
    let bbox = batch
        .column_by_name("bbox")
        .map(|c| bbox_columns(c.as_struct()))
        .transpose()?
        .and_then(|b| b.get(0));
    let path = string("path")?.map(|p| format!("release/{release}/{}", p.trim_start_matches('/')));
    Ok(GersRecord {
        id,
        version: version.value(0),
        first_seen: string("first_seen")?,
        last_seen: string("last_seen")?,
        last_changed: string("last_changed")?,
        bbox,
        release: release.to_string(),
        path,
    })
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
