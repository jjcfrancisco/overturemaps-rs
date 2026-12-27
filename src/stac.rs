//! Reader for the Overture STAC catalog (`catalog.json`) and each release's
//! file index (`<release>/collections.parquet`).

use arrow::array::{Array, AsArray, RecordBatch, StructArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use bytes::Bytes;
use object_store::path::Path;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::Deserialize;

use crate::{BBox, Error, Result};

#[derive(Deserialize)]
struct CatalogJson {
    latest: Option<String>,
    #[serde(default)]
    links: Vec<LinkJson>,
    registry: Option<RegistryJson>,
}

#[derive(Deserialize)]
struct LinkJson {
    rel: String,
    href: String,
}

#[derive(Deserialize)]
struct RegistryJson {
    path: String,
    manifest: Vec<(String, String)>,
}

#[derive(Debug)]
pub(crate) struct Catalog {
    pub releases: Vec<String>,
    pub latest: String,
    pub registry: Option<Registry>,
}

#[derive(Debug)]
pub(crate) struct Registry {
    /// Object key prefix of the registry files, relative to the data store root.
    pub prefix: String,
    /// `(filename, max_id)` pairs sorted by `max_id`.
    pub manifest: Vec<(String, String)>,
}

pub(crate) fn parse_catalog(bytes: &[u8]) -> Result<Catalog> {
    let json: CatalogJson = serde_json::from_slice(bytes)?;
    let latest = json
        .latest
        .ok_or_else(|| Error::Stac("catalog.json has no `latest` field".into()))?;
    let releases = json
        .links
        .iter()
        .filter(|l| l.rel == "child")
        .filter_map(|l| release_from_href(&l.href))
        .collect();
    let registry = json.registry.map(|r| Registry {
        prefix: href_to_key_str(&r.path).trim_end_matches('/').to_string(),
        manifest: r.manifest,
    });
    Ok(Catalog {
        releases,
        latest,
        registry,
    })
}

/// The first path segment of a child link, which is the release name. Handles
/// relative (`./2025-09-24.0/catalog.json`) and absolute hrefs.
fn release_from_href(href: &str) -> Option<String> {
    let path = match href.split_once("://") {
        Some((_, rest)) => rest.split_once('/').map_or("", |(_, p)| p),
        None => href,
    };
    path.split('/')
        .find(|s| !s.is_empty() && *s != ".")
        .map(str::to_string)
}

/// Turn an `s3://bucket/key` or `https://host/key` href into the object key.
fn href_to_key_str(href: &str) -> &str {
    match href.split_once("://") {
        Some((_, rest)) => rest.split_once('/').map_or("", |(_, key)| key),
        None => href.trim_start_matches("./"),
    }
}

pub(crate) fn href_to_key(href: &str) -> Result<Path> {
    Ok(Path::parse(href_to_key_str(href)).map_err(object_store::Error::from)?)
}

/// One data file in a release's STAC index.
#[derive(Debug, Clone)]
pub(crate) struct IndexEntry {
    pub collection: String,
    pub bbox: Option<BBox>,
    pub num_rows: Option<u64>,
    pub key: Path,
}

pub(crate) fn parse_index(bytes: Bytes) -> Result<Vec<IndexEntry>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let roots = ["type", "collection", "bbox", "num_rows", "assets"]
        .iter()
        .filter_map(|name| builder.schema().index_of(name).ok())
        .collect::<Vec<_>>();
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    let reader = builder.with_projection(mask).build()?;

    let mut entries = Vec::new();
    for batch in reader {
        parse_index_batch(&batch?, &mut entries)?;
    }
    Ok(entries)
}

fn parse_index_batch(batch: &RecordBatch, out: &mut Vec<IndexEntry>) -> Result<()> {
    let utf8 = |name: &str| -> Result<_> {
        let col = batch
            .column_by_name(name)
            .ok_or_else(|| Error::Stac(format!("STAC index has no `{name}` column")))?;
        Ok(cast(col, &DataType::Utf8)?)
    };
    let types = utf8("type")?;
    let types = types.as_string::<i32>();
    let collections = utf8("collection")?;
    let collections = collections.as_string::<i32>();
    let bboxes = batch
        .column_by_name("bbox")
        .map(|c| bbox_columns(c.as_struct()))
        .transpose()?;
    let num_rows = batch
        .column_by_name("num_rows")
        .map(|c| cast(c, &DataType::Int64))
        .transpose()?;
    let num_rows = num_rows.as_ref().map(|c| c.as_primitive::<Int64Type>());
    let assets = batch
        .column_by_name("assets")
        .ok_or_else(|| Error::Stac("STAC index has no `assets` column".into()))?
        .as_struct();

    for row in 0..batch.num_rows() {
        if !types.is_valid(row) || types.value(row) != "Feature" || !collections.is_valid(row) {
            continue;
        }
        let href = asset_href(assets, row)?.ok_or_else(|| {
            Error::Stac(format!(
                "STAC index row {row} ({}) has no asset href",
                collections.value(row)
            ))
        })?;
        out.push(IndexEntry {
            collection: collections.value(row).to_string(),
            bbox: bboxes.as_ref().and_then(|b| b.get(row)),
            num_rows: num_rows
                .filter(|n| n.is_valid(row))
                .and_then(|n| u64::try_from(n.value(row)).ok()),
            key: href_to_key(&href)?,
        });
    }
    Ok(())
}

/// `assets.aws.alternate.s3.href`, falling back to `assets.aws.href`.
fn asset_href(assets: &StructArray, row: usize) -> Result<Option<String>> {
    fn child<'a>(s: &'a StructArray, name: &str, row: usize) -> Option<&'a dyn Array> {
        let c = s.column_by_name(name)?;
        c.is_valid(row).then_some(c.as_ref())
    }
    fn string(a: &dyn Array, row: usize) -> Result<Option<String>> {
        let s = cast(a, &DataType::Utf8)?;
        let s = s.as_string::<i32>();
        Ok(s.is_valid(row).then(|| s.value(row).to_string()))
    }

    if !assets.is_valid(row) {
        return Ok(None);
    }
    let Some(aws) = child(assets, "aws", row) else {
        return Ok(None);
    };
    let aws = aws.as_struct();
    let s3 = child(aws, "alternate", row).and_then(|alt| child(alt.as_struct(), "s3", row));
    if let Some(href) = s3.and_then(|s3| child(s3.as_struct(), "href", row))
        && let Some(h) = string(href, row)?
    {
        return Ok(Some(h));
    }
    match child(aws, "href", row) {
        Some(href) => string(href, row),
        None => Ok(None),
    }
}

/// The four children of a `bbox` struct column, cast to f64.
pub(crate) struct BBoxColumns {
    validity: StructArray,
    pub xmin: arrow::array::ArrayRef,
    pub ymin: arrow::array::ArrayRef,
    pub xmax: arrow::array::ArrayRef,
    pub ymax: arrow::array::ArrayRef,
}

impl BBoxColumns {
    pub(crate) fn get(&self, row: usize) -> Option<BBox> {
        if !self.validity.is_valid(row) {
            return None;
        }
        let v = |a: &arrow::array::ArrayRef| {
            let a = a.as_primitive::<Float64Type>();
            a.is_valid(row).then(|| a.value(row))
        };
        Some(BBox {
            xmin: v(&self.xmin)?,
            ymin: v(&self.ymin)?,
            xmax: v(&self.xmax)?,
            ymax: v(&self.ymax)?,
        })
    }
}

pub(crate) fn bbox_columns(s: &StructArray) -> Result<BBoxColumns> {
    let f = |name: &str| -> Result<_> {
        let c = s
            .column_by_name(name)
            .ok_or_else(|| Error::Stac(format!("bbox column has no `{name}` field")))?;
        Ok(cast(c, &DataType::Float64)?)
    };
    Ok(BBoxColumns {
        validity: s.clone(),
        xmin: f("xmin")?,
        ymin: f("ymin")?,
        xmax: f("xmax")?,
        ymax: f("ymax")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_from_relative_and_absolute_hrefs() {
        assert_eq!(
            release_from_href("./2025-09-24.0/catalog.json").as_deref(),
            Some("2025-09-24.0")
        );
        assert_eq!(
            release_from_href("https://stac.overturemaps.org/2026-12-16.0/catalog.json").as_deref(),
            Some("2026-12-16.0")
        );
        assert_eq!(release_from_href("https://example.com"), None);
    }

    #[test]
    fn href_to_key_strips_scheme_and_bucket() {
        assert_eq!(
            href_to_key("s3://overturemaps-us-west-2/release/r/theme=a/type=b/x.parquet")
                .unwrap()
                .as_ref(),
            "release/r/theme=a/type=b/x.parquet"
        );
        assert_eq!(
            href_to_key("s3://overturemaps-us-west-2/registry")
                .unwrap()
                .as_ref(),
            "registry"
        );
    }

    #[test]
    fn parse_catalog_reads_releases_latest_and_registry() {
        let json = br#"{
            "latest": "b",
            "links": [
                {"rel": "self", "href": "https://x/catalog.json"},
                {"rel": "child", "href": "./a/catalog.json"},
                {"rel": "child", "href": "https://x/b/catalog.json"}
            ],
            "registry": {"path": "s3://bucket/registry", "manifest": [["f0", "1"], ["f1", "2"]]}
        }"#;
        let c = parse_catalog(json).unwrap();
        assert_eq!(c.releases, ["a", "b"]);
        assert_eq!(c.latest, "b");
        let r = c.registry.unwrap();
        assert_eq!(r.prefix, "registry");
        assert_eq!(r.manifest.len(), 2);
    }
}
