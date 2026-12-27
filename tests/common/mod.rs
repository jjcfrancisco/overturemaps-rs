//! Tiny in-memory Overture release used by the integration tests.
//!
//! Release `2026-02-01.0` has two building files, one place file and a
//! registry split over two files:
//!
//! | file                 | file bbox        | rows                                              |
//! |----------------------|------------------|---------------------------------------------------|
//! | building `a.parquet` | (0, 0, 10, 10)   | `a1` (1,1,2,2), `a2` (8,8,9,9), one per row group |
//! | building `b.parquet` | (20, 20, 30, 30) | `b1` (21,21,22,22)                                |
//! | place `p.parquet`    | (0, 0, 10, 10)   | `p1` point (5,5)                                  |

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;

use bytes::Bytes;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use overturemaps::Client;
use overturemaps::arrow::array::{
    Array, ArrayRef, BinaryArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StructArray,
};
use overturemaps::arrow::datatypes::{DataType, Field, Fields};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

pub const RELEASE: &str = "2026-02-01.0";
pub const OLD_RELEASE: &str = "2026-01-01.0";

pub const BUILDING_A: &str = "release/2026-02-01.0/theme=buildings/type=building/a.parquet";
pub const BUILDING_B: &str = "release/2026-02-01.0/theme=buildings/type=building/b.parquet";
pub const PLACE_P: &str = "release/2026-02-01.0/theme=places/type=place/p.parquet";

pub struct Fixture {
    pub client: Client,
    pub data: Arc<InMemory>,
    pub stac: Arc<InMemory>,
}

pub async fn fixture() -> Fixture {
    let data = Arc::new(InMemory::new());
    let stac = Arc::new(InMemory::new());

    put(
        &*stac,
        "catalog.json",
        catalog_json(RELEASE, &[("reg-0.parquet", "b1"), ("reg-1.parquet", "p1")]).into(),
    )
    .await;
    put(
        &*stac,
        &format!("{RELEASE}/collections.parquet"),
        index_parquet(),
    )
    .await;

    put(
        &*data,
        BUILDING_A,
        features(&[("a1", [1.0, 1.0, 2.0, 2.0]), ("a2", [8.0, 8.0, 9.0, 9.0])]),
    )
    .await;
    put(
        &*data,
        BUILDING_B,
        features(&[("b1", [21.0, 21.0, 22.0, 22.0])]),
    )
    .await;
    put(&*data, PLACE_P, features(&[("p1", [5.0, 5.0, 5.0, 5.0])])).await;

    put(
        &*data,
        "registry/reg-0.parquet",
        registry(&[
            (
                "a1",
                Some("theme=buildings/type=building/a.parquet"),
                Some([1.0, 1.0, 2.0, 2.0]),
            ),
            (
                "a2",
                Some("theme=buildings/type=building/a.parquet"),
                Some([8.0, 8.0, 9.0, 9.0]),
            ),
            (
                "b1",
                Some("theme=buildings/type=building/b.parquet"),
                Some([21.0, 21.0, 22.0, 22.0]),
            ),
        ]),
    )
    .await;
    put(
        &*data,
        "registry/reg-1.parquet",
        registry(&[
            ("gone", None, None),
            (
                "p1",
                Some("/theme=places/type=place/p.parquet"),
                Some([5.0, 5.0, 5.0, 5.0]),
            ),
        ]),
    )
    .await;

    let client = Client::builder()
        .data_store(data.clone())
        .stac_store(stac.clone())
        .concurrency(2)
        .build()
        .unwrap();
    Fixture { client, data, stac }
}

pub async fn put(store: &dyn ObjectStore, key: &str, bytes: Bytes) {
    store
        .put(&Path::parse(key).unwrap(), PutPayload::from(bytes))
        .await
        .unwrap();
}

/// `catalog.json` with this latest release and registry manifest of `(file, max_id)`.
pub fn catalog_json(latest: &str, manifest: &[(&str, &str)]) -> String {
    let manifest = manifest
        .iter()
        .map(|(file, max_id)| format!(r#"["{file}", "{max_id}"]"#))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        r#"{{
            "type": "Catalog",
            "latest": "{latest}",
            "links": [
                {{"rel": "root", "href": "https://stac.example/catalog.json"}},
                {{"rel": "child", "href": "./{OLD_RELEASE}/catalog.json"}},
                {{"rel": "child", "href": "https://stac.example/{RELEASE}/catalog.json", "latest": true}}
            ],
            "registry": {{
                "path": "s3://overturemaps-us-west-2/registry",
                "manifest": [{manifest}]
            }}
        }}"#
    )
}

fn bbox_array(rows: &[Option<[f64; 4]>]) -> StructArray {
    let fields = Fields::from(
        ["xmin", "ymin", "xmax", "ymax"]
            .map(|n| Field::new(n, DataType::Float64, true))
            .to_vec(),
    );
    let cols = (0..4)
        .map(|i| {
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.map(|b| b[i])),
            )) as ArrayRef
        })
        .collect();
    let valid = rows.iter().map(Option::is_some).collect::<Vec<_>>();
    StructArray::new(fields, cols, Some(valid.into()))
}

fn write(batch: &RecordBatch, row_group_size: usize) -> Bytes {
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group_size))
        .build();
    let mut buf = Vec::new();
    let mut w = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
    w.write(batch).unwrap();
    w.close().unwrap();
    buf.into()
}

/// WKB point at the centre of the bbox.
fn wkb_point(b: [f64; 4]) -> Vec<u8> {
    let mut v = vec![1u8];
    v.extend(1u32.to_le_bytes());
    v.extend(((b[0] + b[2]) / 2.0).to_le_bytes());
    v.extend(((b[1] + b[3]) / 2.0).to_le_bytes());
    v
}

fn features(rows: &[(&str, [f64; 4])]) -> Bytes {
    let ids = StringArray::from_iter_values(rows.iter().map(|(id, _)| *id));
    let geoms = BinaryArray::from_iter_values(rows.iter().map(|(_, b)| wkb_point(*b)));
    let bbox = bbox_array(&rows.iter().map(|(_, b)| Some(*b)).collect::<Vec<_>>());
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(ids) as ArrayRef),
        ("geometry", Arc::new(geoms) as ArrayRef),
        ("bbox", Arc::new(bbox) as ArrayRef),
    ])
    .unwrap();
    // Per-file GeoParquet metadata, which must not leak into query output.
    let ids = rows.iter().map(|(id, _)| *id).collect::<Vec<_>>().join(",");
    let geo = HashMap::from([("geo".to_string(), format!(r#"{{"ids":"{ids}"}}"#))]);
    let schema = batch.schema().as_ref().clone().with_metadata(geo);
    let batch = batch.with_schema(Arc::new(schema)).unwrap();
    write(&batch, 1)
}

/// (id, path, bbox)
type RegistryRow<'a> = (&'a str, Option<&'a str>, Option<[f64; 4]>);

fn registry(rows: &[RegistryRow]) -> Bytes {
    let n = rows.len();
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
        ),
        (
            "version",
            Arc::new(Int32Array::from(vec![2; n])) as ArrayRef,
        ),
        (
            "first_seen",
            Arc::new(StringArray::from(vec![OLD_RELEASE; n])) as ArrayRef,
        ),
        (
            "last_seen",
            Arc::new(StringArray::from(vec![RELEASE; n])) as ArrayRef,
        ),
        (
            "last_changed",
            Arc::new(StringArray::from(vec![None::<&str>; n])) as ArrayRef,
        ),
        (
            "path",
            Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
        ),
        (
            "bbox",
            Arc::new(bbox_array(&rows.iter().map(|r| r.2).collect::<Vec<_>>())) as ArrayRef,
        ),
    ])
    .unwrap();
    write(&batch, 1)
}

fn index_parquet() -> Bytes {
    // (type, collection, key, file bbox, num_rows)
    let rows: [(&str, &str, &str, [f64; 4], i64); 4] = [
        ("Feature", "building", BUILDING_A, [0.0, 0.0, 10.0, 10.0], 2),
        (
            "Feature",
            "building",
            BUILDING_B,
            [20.0, 20.0, 30.0, 30.0],
            1,
        ),
        ("Feature", "place", PLACE_P, [0.0, 0.0, 10.0, 10.0], 1),
        // Not a data file, must be ignored.
        (
            "Collection",
            "building",
            "release/2026-02-01.0/missing.parquet",
            [0.0, 0.0, 10.0, 10.0],
            99,
        ),
    ];
    let s3_hrefs = StringArray::from_iter_values(
        rows.iter()
            .map(|r| format!("s3://overturemaps-us-west-2/{}", r.2)),
    );
    let https_hrefs = StringArray::from_iter_values(rows.iter().map(|r| {
        format!(
            "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/{}",
            r.2
        )
    }));
    let s3 = StructArray::from(vec![(
        Arc::new(Field::new("href", DataType::Utf8, true)),
        Arc::new(s3_hrefs) as ArrayRef,
    )]);
    let alternate = StructArray::from(vec![(
        Arc::new(Field::new("s3", s3.data_type().clone(), true)),
        Arc::new(s3) as ArrayRef,
    )]);
    let aws = StructArray::from(vec![
        (
            Arc::new(Field::new("href", DataType::Utf8, true)),
            Arc::new(https_hrefs) as ArrayRef,
        ),
        (
            Arc::new(Field::new("alternate", alternate.data_type().clone(), true)),
            Arc::new(alternate) as ArrayRef,
        ),
    ]);
    let assets = StructArray::from(vec![(
        Arc::new(Field::new("aws", aws.data_type().clone(), true)),
        Arc::new(aws) as ArrayRef,
    )]);
    let batch = RecordBatch::try_from_iter([
        (
            "type",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
        ),
        (
            "collection",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))) as ArrayRef,
        ),
        (
            "bbox",
            Arc::new(bbox_array(
                &rows.iter().map(|r| Some(r.3)).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "num_rows",
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.4))) as ArrayRef,
        ),
        ("assets", Arc::new(assets) as ArrayRef),
    ])
    .unwrap();
    write(&batch, 1024)
}
