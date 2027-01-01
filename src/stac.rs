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
    pub size: Option<u64>,
    pub key: Path,
}

pub(crate) fn parse_index(bytes: Bytes) -> Result<Vec<IndexEntry>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let roots = [
        "type",
        "collection",
        "bbox",
        "num_rows",
        "file:size",
        "assets",
    ]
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
    let top_size = batch
        .column_by_name("file:size")
        .map(|c| cast(c, &DataType::Int64))
        .transpose()?;
    let assets = batch
        .column_by_name("assets")
        .ok_or_else(|| Error::Stac("STAC index has no `assets` column".into()))?
        .as_struct_opt()
        .ok_or_else(|| Error::Stac("STAC index `assets` column is not a struct".into()))?;
    let aws_assets = AwsAssetColumns::new(assets)?;

    for row in 0..batch.num_rows() {
        if !types.is_valid(row) || types.value(row) != "Feature" || !collections.is_valid(row) {
            continue;
        }
        let (href, asset_size) = aws_assets.get(assets, row).ok_or_else(|| {
            Error::Stac(format!(
                "STAC index row {row} ({}) has no asset href",
                collections.value(row)
            ))
        })?;
        out.push(IndexEntry {
            collection: collections.value(row).to_string(),
            bbox: bboxes.as_ref().and_then(|b| b.get(row)),
            num_rows: u64_at(&num_rows, row),
            size: asset_size.or_else(|| u64_at(&top_size, row)),
            key: href_to_key(&href)?,
        });
    }
    Ok(())
}

fn u64_at(col: &Option<arrow::array::ArrayRef>, row: usize) -> Option<u64> {
    col.as_ref()
        .map(|c| c.as_primitive::<Int64Type>())
        .filter(|n| n.is_valid(row))
        .and_then(|n| u64::try_from(n.value(row)).ok())
}

/// Pre-cast columns under `assets.aws` (and `assets.aws.alternate.s3`).
struct AwsAssetColumns<'a> {
    aws: Option<&'a StructArray>,
    aws_href: Option<arrow::array::ArrayRef>,
    aws_size: Option<arrow::array::ArrayRef>,
    alt: Option<&'a StructArray>,
    s3: Option<&'a StructArray>,
    s3_href: Option<arrow::array::ArrayRef>,
    s3_size: Option<arrow::array::ArrayRef>,
}

impl<'a> AwsAssetColumns<'a> {
    fn new(assets: &'a StructArray) -> Result<Self> {
        let aws = assets.column_by_name("aws").and_then(|c| c.as_struct_opt());
        let alt = aws
            .and_then(|a| a.column_by_name("alternate"))
            .and_then(|c| c.as_struct_opt());
        let s3 = alt
            .and_then(|a| a.column_by_name("s3"))
            .and_then(|c| c.as_struct_opt());

        let opt_cast = |s: Option<&StructArray>, name: &str, dt: &DataType| -> Result<_> {
            s.and_then(|s| s.column_by_name(name))
                .map(|c| cast(c, dt))
                .transpose()
                .map_err(Into::into)
        };

        Ok(Self {
            aws,
            aws_href: opt_cast(aws, "href", &DataType::Utf8)?,
            aws_size: opt_cast(aws, "file:size", &DataType::Int64)?,
            alt,
            s3,
            s3_href: opt_cast(s3, "href", &DataType::Utf8)?,
            s3_size: opt_cast(s3, "file:size", &DataType::Int64)?,
        })
    }

    /// `(href, file_size)`: prefers `assets.aws.alternate.s3` over `assets.aws`.
    fn get(&self, assets: &StructArray, row: usize) -> Option<(String, Option<u64>)> {
        let str_at = |col: &Option<arrow::array::ArrayRef>| {
            let s = col.as_ref()?.as_string::<i32>();
            s.is_valid(row).then(|| s.value(row).to_string())
        };

        if !assets.is_valid(row) {
            return None;
        }
        let aws = self.aws.filter(|a| a.is_valid(row))?;
        let _ = aws;
        let s3_valid =
            self.alt.is_some_and(|a| a.is_valid(row)) && self.s3.is_some_and(|s| s.is_valid(row));

        if let Some(href) = s3_valid.then(|| str_at(&self.s3_href)).flatten() {
            let size = u64_at(&self.s3_size, row).or_else(|| u64_at(&self.aws_size, row));
            return Some((href, size));
        }
        let href = str_at(&self.aws_href)?;
        Some((href, u64_at(&self.aws_size, row)))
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

    #[test]
    fn parse_index_handles_missing_and_present_file_size() {
        use std::sync::Arc;

        use arrow::array::{ArrayRef, Int64Array, StringArray};
        use arrow::datatypes::Field;
        use parquet::arrow::ArrowWriter;

        let to_parquet = |batch: &RecordBatch| -> Bytes {
            let mut buf = Vec::new();
            let mut w = ArrowWriter::try_new(&mut buf, batch.schema(), None).unwrap();
            w.write(batch).unwrap();
            w.close().unwrap();
            buf.into()
        };

        // Minimal index without `file:size` or `num_rows`.
        let aws_min = StructArray::from(vec![(
            Arc::new(Field::new("href", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec!["s3://b/release/r/a.parquet"])) as ArrayRef,
        )]);
        let assets_min = StructArray::from(vec![(
            Arc::new(Field::new("aws", aws_min.data_type().clone(), true)),
            Arc::new(aws_min) as ArrayRef,
        )]);
        let min_batch = RecordBatch::try_from_iter([
            (
                "type",
                Arc::new(StringArray::from(vec!["Feature"])) as ArrayRef,
            ),
            (
                "collection",
                Arc::new(StringArray::from(vec!["building"])) as ArrayRef,
            ),
            ("assets", Arc::new(assets_min) as ArrayRef),
        ])
        .unwrap();
        let entries = parse_index(to_parquet(&min_batch)).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].key.as_ref(), "release/r/a.parquet");
        assert_eq!(entries[0].size, None);
        assert_eq!(entries[0].num_rows, None);

        // Index with `assets.aws."file:size"` (and negative/null sizes ignored).
        let aws_sized = StructArray::from(vec![
            (
                Arc::new(Field::new("href", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec![
                    "s3://b/release/r/a.parquet",
                    "s3://b/release/r/b.parquet",
                    "s3://b/release/r/c.parquet",
                ])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("file:size", DataType::Int64, true)),
                Arc::new(Int64Array::from(vec![Some(1234), None, Some(-1)])) as ArrayRef,
            ),
        ]);
        let assets_sized = StructArray::from(vec![(
            Arc::new(Field::new("aws", aws_sized.data_type().clone(), true)),
            Arc::new(aws_sized) as ArrayRef,
        )]);
        let sized_batch = RecordBatch::try_from_iter([
            (
                "type",
                Arc::new(StringArray::from(vec!["Feature", "Feature", "Feature"])) as ArrayRef,
            ),
            (
                "collection",
                Arc::new(StringArray::from(vec!["place", "place", "place"])) as ArrayRef,
            ),
            ("assets", Arc::new(assets_sized) as ArrayRef),
        ])
        .unwrap();
        let entries = parse_index(to_parquet(&sized_batch)).unwrap();
        assert_eq!(
            entries.iter().map(|e| e.size).collect::<Vec<_>>(),
            [Some(1234), None, None]
        );

        // When `alternate.s3` is valid with a null `href`, fall back to `aws.href`
        // and `aws."file:size"` without mixing in `alternate.s3."file:size"`.
        let s3_alt = StructArray::from(vec![
            (
                Arc::new(Field::new("href", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec![
                    None,
                    Some("s3://b/release/r/alt.parquet"),
                ])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("file:size", DataType::Int64, true)),
                Arc::new(Int64Array::from(vec![Some(200), Some(300)])) as ArrayRef,
            ),
        ]);
        let alternate = StructArray::from(vec![(
            Arc::new(Field::new("s3", s3_alt.data_type().clone(), true)),
            Arc::new(s3_alt) as ArrayRef,
        )]);
        let aws_alt = StructArray::from(vec![
            (
                Arc::new(Field::new("href", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec![
                    "https://b.s3.us-west-2.amazonaws.com/release/r/primary.parquet",
                    "https://b.s3.us-west-2.amazonaws.com/release/r/other.parquet",
                ])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("file:size", DataType::Int64, true)),
                Arc::new(Int64Array::from(vec![Some(100), Some(400)])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("alternate", alternate.data_type().clone(), true)),
                Arc::new(alternate) as ArrayRef,
            ),
        ]);
        let assets_alt = StructArray::from(vec![(
            Arc::new(Field::new("aws", aws_alt.data_type().clone(), true)),
            Arc::new(aws_alt) as ArrayRef,
        )]);
        let alt_batch = RecordBatch::try_from_iter([
            (
                "type",
                Arc::new(StringArray::from(vec!["Feature", "Feature"])) as ArrayRef,
            ),
            (
                "collection",
                Arc::new(StringArray::from(vec!["place", "place"])) as ArrayRef,
            ),
            ("assets", Arc::new(assets_alt) as ArrayRef),
        ])
        .unwrap();
        let entries = parse_index(to_parquet(&alt_batch)).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].key.as_ref(), "release/r/primary.parquet");
        assert_eq!(entries[0].size, Some(100));
        assert_eq!(entries[1].key.as_ref(), "release/r/alt.parquet");
        assert_eq!(entries[1].size, Some(300));
    }
}
