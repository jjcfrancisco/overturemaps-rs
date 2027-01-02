//! Parquet row-group pruning, row filters and schema tagging shared by
//! queries and GERS lookups.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, AsArray, BooleanArray, Float64Array, RecordBatch, StringArray};
use arrow::compute::kernels::cmp::{eq, gt, lt};
use arrow::compute::{and, cast, prep_null_mask_filter};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use arrow::error::ArrowError;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, RowFilter, RowSelection, RowSelector,
};
use parquet::file::metadata::{ParquetMetaData, RowGroupMetaData};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::statistics::Statistics;
use parquet::schema::types::SchemaDescriptor;

use crate::stac::bbox_columns;
use crate::{BBox, Error, OvertureType, Result};

pub(crate) const GEOARROW_WKB: &str = "geoarrow.wkb";
pub(crate) const GEOARROW_CRS84_METADATA: &str =
    r#"{"crs":"OGC:CRS84","crs_type":"authority_code"}"#;
const EXTENSION_NAME_KEY: &str = "ARROW:extension:name";
const EXTENSION_METADATA_KEY: &str = "ARROW:extension:metadata";

/// Tag the `geometry` field as `geoarrow.wkb` with `OGC:CRS84` metadata,
/// keeping its other field metadata (and any explicit CRS or extra keys
/// already on a `geoarrow.wkb` field). Schema-level metadata (such as
/// GeoParquet `geo`) describes one file only, so it is dropped.
pub(crate) fn tag_geometry(schema: &Schema) -> SchemaRef {
    let fields = schema
        .fields()
        .iter()
        .map(|f| {
            if f.name() == "geometry" {
                let mut field = Field::clone(f);
                let existing = (field.metadata().get(EXTENSION_NAME_KEY).map(String::as_str)
                    == Some(GEOARROW_WKB))
                .then(|| {
                    field
                        .metadata()
                        .get(EXTENSION_METADATA_KEY)
                        .map(String::as_str)
                })
                .flatten();
                let ext_meta = geoarrow_metadata(existing);
                let meta = field.metadata_mut();
                meta.insert(EXTENSION_NAME_KEY, GEOARROW_WKB);
                meta.insert(EXTENSION_METADATA_KEY, ext_meta);
                Arc::new(field)
            } else {
                Arc::clone(f)
            }
        })
        .collect::<Vec<_>>();
    Arc::new(Schema::new(fields))
}

fn geoarrow_metadata(existing: Option<&str>) -> String {
    let Some(raw) = existing else {
        return GEOARROW_CRS84_METADATA.to_string();
    };
    let Ok(serde_json::Value::Object(mut obj)) = serde_json::from_str::<serde_json::Value>(raw)
    else {
        return GEOARROW_CRS84_METADATA.to_string();
    };
    if obj.get("crs").is_some_and(|v| !v.is_null()) {
        return raw.to_string();
    }
    if obj.is_empty() {
        return GEOARROW_CRS84_METADATA.to_string();
    }
    obj.insert("crs".to_string(), serde_json::json!("OGC:CRS84"));
    obj.insert("crs_type".to_string(), serde_json::json!("authority_code"));
    serde_json::Value::Object(obj).to_string()
}

/// Build a [`ProjectionMask`] for the requested column paths (top-level or
/// dotted struct fields such as `"names.primary"`), validating every path
/// against `schema`.
pub(crate) fn projection_mask(
    schema: &Schema,
    parquet_schema: &SchemaDescriptor,
    overture_type: OvertureType,
    columns: &[String],
) -> Result<ProjectionMask> {
    if columns.is_empty() {
        return Err(Error::EmptyColumns);
    }
    let total_leaves: usize = schema.fields().iter().map(|f| field_leaf_count(f)).sum();
    if total_leaves != parquet_schema.num_columns() {
        return Err(Error::Stac(
            "parquet and Arrow leaf column counts do not match".into(),
        ));
    }
    let mut leaves = Vec::new();
    for col in columns {
        let range = leaf_range(schema, col).ok_or_else(|| Error::UnknownColumn {
            overture_type,
            column: col.clone(),
        })?;
        leaves.extend(range);
    }
    Ok(ProjectionMask::leaves(parquet_schema, leaves))
}

/// Narrow `schema` to the leaves kept by `mask`, tag `geometry` when kept, and
/// drop file-level metadata.
pub(crate) fn projected_schema(schema: &Schema, mask: &ProjectionMask) -> SchemaRef {
    let fields = schema
        .fields()
        .filter_leaves(|idx, _| mask.leaf_included(idx));
    tag_geometry(&Schema::new(fields))
}

pub(crate) fn leaf_range(schema: &Schema, col: &str) -> Option<Range<usize>> {
    let mut parts = col.split('.');
    let first = parts.next().filter(|p| !p.is_empty())?;
    let (mut field, mut start) = find_in_fields(schema.fields(), first, 0)?;
    for part in parts {
        if part.is_empty() {
            return None;
        }
        let DataType::Struct(children) = inner_data_type(field) else {
            return None;
        };
        (field, start) = find_in_fields(children, part, start)?;
    }
    Some(start..start + field_leaf_count(field))
}

fn find_in_fields<'a>(
    fields: &'a Fields,
    name: &str,
    mut offset: usize,
) -> Option<(&'a Field, usize)> {
    for f in fields {
        if f.name() == name {
            return Some((f, offset));
        }
        offset += field_leaf_count(f);
    }
    None
}

fn inner_data_type(field: &Field) -> &DataType {
    match field.data_type() {
        DataType::Dictionary(_, v) => v.as_ref(),
        DataType::RunEndEncoded(_, v) => v.data_type(),
        d => d,
    }
}

/// Leaf count matching [`Fields::filter_leaves`].
fn field_leaf_count(field: &Field) -> usize {
    match inner_data_type(field) {
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::Map(child, _)
        | DataType::FixedSizeList(child, _) => field_leaf_count(child),
        DataType::Struct(fields) => fields.iter().map(|f| field_leaf_count(f)).sum(),
        DataType::Union(fields, _) => fields.iter().map(|(_, f)| field_leaf_count(f)).sum(),
        _ => 1,
    }
}

/// Leaf column indices of `bbox.xmin`, `bbox.ymin`, `bbox.xmax`, `bbox.ymax`.
pub(crate) fn bbox_leaves(schema: &SchemaDescriptor) -> Result<[usize; 4]> {
    let find = |name: &str| {
        leaf_index(schema, &["bbox", name])
            .ok_or_else(|| Error::Stac(format!("data file has no `bbox.{name}` column")))
    };
    Ok([find("xmin")?, find("ymin")?, find("xmax")?, find("ymax")?])
}

pub(crate) fn leaf_index(schema: &SchemaDescriptor, path: &[&str]) -> Option<usize> {
    schema.columns().iter().position(|c| {
        c.path()
            .parts()
            .iter()
            .map(String::as_str)
            .eq(path.iter().copied())
    })
}

/// Rows whose `bbox` overlaps `query`, using the same strict test as
/// [`BBox::intersects`]. Null bboxes don't match.
pub(crate) fn bbox_mask(batch: &RecordBatch, query: &BBox) -> Result<BooleanArray, ArrowError> {
    let bbox = batch
        .column_by_name("bbox")
        .ok_or_else(|| ArrowError::SchemaError("no bbox column".into()))?
        .as_struct();
    let cols = bbox_columns(bbox).map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
    let s = |v: f64| Float64Array::new_scalar(v);
    let mut mask = and(
        &and(
            &lt(&cols.xmin, &s(query.xmax))?,
            &gt(&cols.xmax, &s(query.xmin))?,
        )?,
        &and(
            &lt(&cols.ymin, &s(query.ymax))?,
            &gt(&cols.ymax, &s(query.ymin))?,
        )?,
    )?;
    if let Some(nulls) = bbox.nulls() {
        mask = and(&mask, &BooleanArray::new(nulls.inner().clone(), None))?;
    }
    Ok(drop_nulls(mask))
}

pub(crate) fn drop_nulls(mask: BooleanArray) -> BooleanArray {
    if mask.null_count() == 0 {
        mask
    } else {
        prep_null_mask_filter(&mask)
    }
}

/// Rows whose `id` equals `id`.
pub(crate) fn id_mask(batch: &RecordBatch, id: &str) -> Result<BooleanArray, ArrowError> {
    let col = batch
        .column_by_name("id")
        .ok_or_else(|| ArrowError::SchemaError("no id column".into()))?;
    let col = cast(col, &DataType::Utf8)?;
    let mask = eq(&col, &StringArray::new_scalar(id))?;
    Ok(drop_nulls(mask))
}

/// Rows whose `id` is in `ids`.
pub(crate) fn ids_mask(
    batch: &RecordBatch,
    ids: &HashSet<String>,
) -> Result<BooleanArray, ArrowError> {
    let col = batch
        .column_by_name("id")
        .ok_or_else(|| ArrowError::SchemaError("no id column".into()))?;
    let col = cast(col, &DataType::Utf8)?;
    let col = col.as_string::<i32>();
    let values: Vec<bool> = col
        .iter()
        .map(|opt| opt.is_some_and(|v| ids.contains(v)))
        .collect();
    Ok(BooleanArray::from(values))
}

pub(crate) fn bbox_predicate(
    schema: &SchemaDescriptor,
    query: BBox,
) -> Result<Box<dyn ArrowPredicate>> {
    let mask = ProjectionMask::leaves(schema, bbox_leaves(schema)?);
    Ok(Box::new(ArrowPredicateFn::new(mask, move |batch| {
        bbox_mask(&batch, &query)
    })))
}

pub(crate) fn id_row_filter(schema: &SchemaDescriptor, id: String) -> Result<RowFilter> {
    let leaf = leaf_index(schema, &["id"])
        .ok_or_else(|| Error::Stac("parquet file has no `id` column".into()))?;
    let mask = ProjectionMask::leaves(schema, [leaf]);
    let pred = ArrowPredicateFn::new(mask, move |batch| id_mask(&batch, &id));
    Ok(RowFilter::new(vec![Box::new(pred)]))
}

pub(crate) fn ids_row_filter(schema: &SchemaDescriptor, ids: HashSet<String>) -> Result<RowFilter> {
    if ids.len() == 1 {
        let id = ids.into_iter().next().unwrap();
        return id_row_filter(schema, id);
    }
    let leaf = leaf_index(schema, &["id"])
        .ok_or_else(|| Error::Stac("parquet file has no `id` column".into()))?;
    let mask = ProjectionMask::leaves(schema, [leaf]);
    let pred = ArrowPredicateFn::new(mask, move |batch| ids_mask(&batch, &ids));
    Ok(RowFilter::new(vec![Box::new(pred)]))
}

fn f64_min_max(stats: Option<&Statistics>) -> (Option<f64>, Option<f64>) {
    match stats {
        Some(Statistics::Double(s)) => (s.min_opt().copied(), s.max_opt().copied()),
        Some(Statistics::Float(s)) => (
            s.min_opt().map(|v| f64::from(*v)),
            s.max_opt().map(|v| f64::from(*v)),
        ),
        _ => (None, None),
    }
}

pub(crate) fn rg_matches_bbox(
    rg: &RowGroupMetaData,
    leaves: [usize; 4],
    query: &BBox,
    strict: bool,
) -> bool {
    let [xmin, ymin, xmax, ymax] = leaves;
    let before = |a: f64, b: f64| if strict { a >= b } else { a > b };
    let stat = |leaf: usize| f64_min_max(rg.column(leaf).statistics());
    let (min_xmin, _) = stat(xmin);
    let (min_ymin, _) = stat(ymin);
    let (_, max_xmax) = stat(xmax);
    let (_, max_ymax) = stat(ymax);
    let disjoint = min_xmin.is_some_and(|v| before(v, query.xmax))
        || max_xmax.is_some_and(|v| before(query.xmin, v))
        || min_ymin.is_some_and(|v| before(v, query.ymax))
        || max_ymax.is_some_and(|v| before(query.ymin, v));
    !disjoint
}

/// Whether any element of `sorted_ids` (sorted ascending) falls within `[min, max]`.
fn any_sorted_id_in_range(sorted_ids: &[String], min: Option<&[u8]>, max: Option<&[u8]>) -> bool {
    let start = match min {
        Some(m) => sorted_ids.partition_point(|id| id.as_bytes() < m),
        None => 0,
    };
    let Some(candidate) = sorted_ids.get(start) else {
        return false;
    };
    max.is_none_or(|m| candidate.as_bytes() <= m)
}

/// Row groups that may hold rows whose bbox overlaps `query`, judged from
/// column statistics. With `strict`, edge-touching boxes are excluded like
/// [`BBox::intersects`]; otherwise they're kept.
#[cfg(test)]
pub(crate) fn prune_by_bbox(
    metadata: &ParquetMetaData,
    leaves: [usize; 4],
    query: &BBox,
    strict: bool,
) -> Vec<usize> {
    metadata
        .row_groups()
        .iter()
        .enumerate()
        .filter(|(_, rg)| rg_matches_bbox(rg, leaves, query, strict))
        .map(|(i, _)| i)
        .collect()
}

/// Row groups whose `id` statistics may contain at least one ID in `sorted_ids`
/// (which must be sorted ascending).
pub(crate) fn prune_by_ids(
    metadata: &ParquetMetaData,
    leaf: usize,
    sorted_ids: &[String],
) -> Vec<usize> {
    metadata
        .row_groups()
        .iter()
        .enumerate()
        .filter(|(_, rg)| match rg.column(leaf).statistics() {
            Some(Statistics::ByteArray(s)) => any_sorted_id_in_range(
                sorted_ids,
                s.min_opt().map(|m| m.data()),
                s.max_opt().map(|m| m.data()),
            ),
            _ => !sorted_ids.is_empty(),
        })
        .map(|(i, _)| i)
        .collect()
}

/// Row groups that may contain at least one `(id, bbox)` target (with
/// `sorted_targets` sorted ascending by `id`), checking both `id` and
/// (when available) non-strict `bbox` statistics per target.
pub(crate) fn prune_by_targets(
    metadata: &ParquetMetaData,
    id_leaf: usize,
    bbox_leaves: Option<[usize; 4]>,
    sorted_targets: &[(&str, Option<BBox>)],
) -> Vec<usize> {
    metadata
        .row_groups()
        .iter()
        .enumerate()
        .filter(|(_, rg)| {
            let candidates = match rg.column(id_leaf).statistics() {
                Some(Statistics::ByteArray(s)) => {
                    let lo = s.min_opt().map_or(0, |min| {
                        sorted_targets.partition_point(|(id, _)| id.as_bytes() < min.data())
                    });
                    let hi = s.max_opt().map_or(sorted_targets.len(), |max| {
                        sorted_targets.partition_point(|(id, _)| id.as_bytes() <= max.data())
                    });
                    if lo >= hi {
                        return false;
                    }
                    &sorted_targets[lo..hi]
                }
                _ => sorted_targets,
            };
            candidates
                .iter()
                .any(|(_, bbox)| match (bbox, bbox_leaves) {
                    (Some(b), Some(leaves)) => rg_matches_bbox(rg, leaves, b, false),
                    _ => true,
                })
        })
        .map(|(i, _)| i)
        .collect()
}

/// Rows in `row_groups` (in order) whose `id` page statistics may contain
/// at least one ID in `sorted_ids` (sorted ascending), from the page index.
/// `None` if the file has no page index for the `id` column, in which case
/// every row of `row_groups` is read.
pub(crate) fn select_pages_by_ids(
    metadata: &ParquetMetaData,
    row_groups: &[usize],
    leaf: usize,
    sorted_ids: &[String],
) -> Option<RowSelection> {
    let mut selectors = Vec::new();
    for &rg in row_groups {
        let page_index = metadata.page_index_for_row_group(rg);
        let ColumnIndexMetaData::BYTE_ARRAY(index) = page_index.column_index(leaf)? else {
            return None;
        };
        let pages = page_index.offset_index(leaf)?.page_locations();
        let num_rows = metadata.row_group(rg).num_rows();
        for (i, page) in pages.iter().enumerate() {
            let end = pages.get(i + 1).map_or(num_rows, |p| p.first_row_index);
            let rows = usize::try_from(end - page.first_row_index).ok()?;
            let keep = !index.is_null_page(i)
                && any_sorted_id_in_range(sorted_ids, index.min_value(i), index.max_value(i));
            selectors.push(if keep {
                RowSelector::select(rows)
            } else {
                RowSelector::skip(rows)
            });
        }
    }
    Some(selectors.into())
}

/// Rebuild the batch with `schema`, which only differs in field metadata.
pub(crate) fn with_schema(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        Arc::clone(schema),
        batch.columns().to_vec(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, StructArray};
    use arrow::datatypes::Fields;
    use std::collections::HashMap;

    #[test]
    fn tag_geometry_adds_crs84_and_keeps_explicit_geoarrow_metadata() {
        let plain = Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("geometry", DataType::Binary, true).with_metadata(HashMap::from([(
                    "PARQUET:field_id".to_string(),
                    "2".to_string(),
                )])),
            ],
            HashMap::from([("geo".to_string(), "{}".to_string())]),
        );
        let tagged = tag_geometry(&plain);
        assert!(tagged.metadata().is_empty());
        let geom = tagged.field_with_name("geometry").unwrap();
        assert_eq!(
            geom.metadata().get(EXTENSION_NAME_KEY).map(String::as_str),
            Some(GEOARROW_WKB)
        );
        assert_eq!(
            geom.metadata()
                .get(EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(GEOARROW_CRS84_METADATA)
        );
        assert_eq!(
            geom.metadata().get("PARQUET:field_id").map(String::as_str),
            Some("2")
        );

        for raw in ["{}", "{ }"] {
            let empty_meta = Schema::new(vec![
                Field::new("geometry", DataType::Binary, true).with_metadata(HashMap::from([
                    (EXTENSION_NAME_KEY.to_string(), GEOARROW_WKB.to_string()),
                    (EXTENSION_METADATA_KEY.to_string(), raw.to_string()),
                ])),
            ]);
            assert_eq!(
                tag_geometry(&empty_meta)
                    .field(0)
                    .metadata()
                    .get(EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(GEOARROW_CRS84_METADATA)
            );
        }

        let edges_only = Schema::new(vec![
            Field::new("geometry", DataType::Binary, true).with_metadata(HashMap::from([
                (EXTENSION_NAME_KEY.to_string(), GEOARROW_WKB.to_string()),
                (
                    EXTENSION_METADATA_KEY.to_string(),
                    r#"{"edges":"planar"}"#.to_string(),
                ),
            ])),
        ]);
        let merged: serde_json::Value = serde_json::from_str(
            tag_geometry(&edges_only)
                .field(0)
                .metadata()
                .get(EXTENSION_METADATA_KEY)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            merged,
            serde_json::json!({
                "edges": "planar",
                "crs": "OGC:CRS84",
                "crs_type": "authority_code",
            })
        );

        let custom_crs =
            r#"{"crs":{"type":"GeographicCRS","name":"WGS 84"},"crs_type":"projjson"}"#;
        let explicit = Schema::new(vec![
            Field::new("geometry", DataType::Binary, true).with_metadata(HashMap::from([
                (EXTENSION_NAME_KEY.to_string(), GEOARROW_WKB.to_string()),
                (EXTENSION_METADATA_KEY.to_string(), custom_crs.to_string()),
            ])),
        ]);
        assert_eq!(
            tag_geometry(&explicit)
                .field(0)
                .metadata()
                .get(EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(custom_crs)
        );
    }

    fn bbox_batch(rows: &[Option<[f64; 4]>]) -> RecordBatch {
        let col = |i: usize| -> ArrayRef {
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.map(|b| b[i])),
            ))
        };
        let fields = Fields::from(
            ["xmin", "ymin", "xmax", "ymax"]
                .map(|n| Field::new(n, DataType::Float64, true))
                .to_vec(),
        );
        let nulls = rows.iter().map(Option::is_some).collect::<Vec<_>>();
        let s = StructArray::new(fields, (0..4).map(col).collect(), Some(nulls.into()));
        RecordBatch::try_from_iter([("bbox", Arc::new(s) as ArrayRef)]).unwrap()
    }

    #[test]
    fn bbox_mask_matches_overlapping_rows_only() {
        let batch = bbox_batch(&[
            Some([1.0, 1.0, 2.0, 2.0]),
            Some([20.0, 20.0, 21.0, 21.0]),
            None,
            Some([5.0, 0.0, 6.0, 1.0]),
        ]);
        let q = BBox::new(0.0, 0.0, 5.0, 5.0).unwrap();
        let mask = bbox_mask(&batch, &q).unwrap();
        assert_eq!(
            mask.iter().collect::<Vec<_>>(),
            [Some(true), Some(false), Some(false), Some(false)]
        );
    }

    #[test]
    fn prunes_row_groups_with_float32_bbox_statistics() {
        use arrow::array::Float32Array;
        use parquet::arrow::ArrowWriter;
        use parquet::file::metadata::ParquetMetaDataReader;
        use parquet::file::properties::WriterProperties;

        // One box per group: disjoint, overlapping, and touching the east edge.
        let rows = [
            [-2.0_f32, 1.0, -1.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [5.0, 1.0, 6.0, 2.0],
        ];
        let fields = Fields::from(
            ["xmin", "ymin", "xmax", "ymax"]
                .map(|n| Field::new(n, DataType::Float32, false))
                .to_vec(),
        );
        let col = |i: usize| -> ArrayRef {
            Arc::new(Float32Array::from_iter_values(rows.iter().map(|b| b[i])))
        };
        let bbox = StructArray::new(fields, (0..4).map(col).collect(), None);
        let batch = RecordBatch::try_from_iter([("bbox", Arc::new(bbox) as ArrayRef)]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1))
            .build();
        let mut buf = Vec::new();
        let mut w = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes::Bytes::from(buf))
            .unwrap();
        let leaves = bbox_leaves(metadata.file_metadata().schema_descr()).unwrap();
        let query = BBox::new(0.0, 0.0, 5.0, 5.0).unwrap();
        assert_eq!(prune_by_bbox(&metadata, leaves, &query, true), vec![1]);
        assert_eq!(prune_by_bbox(&metadata, leaves, &query, false), vec![1, 2]);
    }

    #[test]
    fn page_selection_keeps_only_pages_that_may_hold_the_id() {
        use parquet::arrow::ArrowWriter;
        use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
        use parquet::file::properties::WriterProperties;

        // Two row groups of six sorted ids, two rows per page.
        let ids = StringArray::from_iter_values([
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
        ]);
        let batch = RecordBatch::try_from_iter([("id", Arc::new(ids) as ArrayRef)]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(6))
            .set_data_page_row_count_limit(2)
            .set_write_batch_size(2)
            .build();
        let mut buf = Vec::new();
        let mut w = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&bytes::Bytes::from(buf))
            .unwrap();
        let selected = |rgs: &[usize], target_ids: &[&str]| {
            let sorted: Vec<String> = target_ids.iter().map(|s| (*s).to_string()).collect();
            let sel = select_pages_by_ids(&metadata, rgs, 0, &sorted).expect("page index");
            sel.iter()
                .map(|s| (s.skip, s.row_count))
                .collect::<Vec<_>>()
        };

        assert_eq!(selected(&[1], &["j"]), [(true, 2), (false, 2), (true, 2)]);
        assert_eq!(
            selected(&[0, 1], &["c"]),
            [(true, 2), (false, 2), (true, 8)]
        );
        assert_eq!(
            selected(&[0, 1], &["a", "j"]),
            [(false, 2), (true, 6), (false, 2), (true, 2)]
        );
        assert_eq!(selected(&[0], &["zz"]), [(true, 6)]);
    }

    #[test]
    fn projection_mask_resolves_nested_structs_and_rejects_bad_paths() {
        use arrow::array::{ListBuilder, MapBuilder, StringBuilder};
        use parquet::arrow::ArrowWriter;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let mut map = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
        map.keys().append_value("en");
        map.values().append_value("London");
        map.append(true).unwrap();

        let mut rules = ListBuilder::new(StringBuilder::new());
        rules.values().append_value("official");
        rules.append(true);

        let names = StructArray::from(vec![
            (
                Arc::new(Field::new("primary", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec!["London"])) as ArrayRef,
            ),
            (
                Arc::new(Field::new(
                    "common",
                    map.finish_cloned().data_type().clone(),
                    true,
                )),
                Arc::new(map.finish()) as ArrayRef,
            ),
            (
                Arc::new(Field::new(
                    "rules",
                    rules.finish_cloned().data_type().clone(),
                    true,
                )),
                Arc::new(rules.finish()) as ArrayRef,
            ),
        ]);
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(StringArray::from(vec!["1"])) as ArrayRef),
            ("names", Arc::new(names) as ArrayRef),
        ])
        .unwrap();

        let mut buf = Vec::new();
        let mut w = ArrowWriter::try_new(&mut buf, batch.schema(), None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(buf)).unwrap();
        let schema = builder.schema();
        let pq = builder.parquet_schema();

        let cols = |c: &[&str]| c.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let included = |c: &[&str]| {
            let mask = projection_mask(schema, pq, OvertureType::Place, &cols(c)).unwrap();
            (0..pq.num_columns())
                .map(|i| mask.leaf_included(i))
                .collect::<Vec<_>>()
        };

        // Leaves: 0=id, 1=names.primary, 2=names.common.key, 3=names.common.value, 4=names.rules
        assert_eq!(
            included(&["names.primary", "id"]),
            [true, true, false, false, false]
        );
        assert_eq!(
            included(&["names.common"]),
            [false, false, true, true, false]
        );
        assert_eq!(included(&["names"]), [false, true, true, true, true]);
        assert_eq!(included(&["id", "id"]), [true, false, false, false, false]);

        assert!(matches!(
            projection_mask(schema, pq, OvertureType::Place, &[]),
            Err(Error::EmptyColumns)
        ));
        for bad in [
            "missing",
            "names.missing",
            "id.sub",
            "names.common.key",
            "names.rules.item",
            "",
            "names.",
            ".id",
            "names..primary",
        ] {
            let err = projection_mask(schema, pq, OvertureType::Place, &cols(&[bad])).unwrap_err();
            assert!(
                matches!(
                    &err,
                    Error::UnknownColumn {
                        overture_type: OvertureType::Place,
                        column,
                    } if column == bad
                ),
                "unexpected error for {bad:?}: {err:?}"
            );
        }
    }
}
