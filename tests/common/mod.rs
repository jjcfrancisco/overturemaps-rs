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
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use overturemaps::Client;
use overturemaps::arrow::array::{
    Array, ArrayRef, BinaryArray, Float64Array, Int32Array, Int64Array, MapBuilder, RecordBatch,
    StringArray, StringBuilder, StructArray,
};
use overturemaps::arrow::datatypes::{DataType, Field, Fields};
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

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

    let building_a = features(&[("a1", [1.0, 1.0, 2.0, 2.0]), ("a2", [8.0, 8.0, 9.0, 9.0])]);
    let building_b = features(&[("b1", [21.0, 21.0, 22.0, 22.0])]);
    let place_p = features(&[("p1", [5.0, 5.0, 5.0, 5.0])]);

    put(
        &*stac,
        "catalog.json",
        catalog_json(RELEASE, &[("reg-0.parquet", "b1"), ("reg-1.parquet", "p1")]).into(),
    )
    .await;
    put(
        &*stac,
        &format!("{RELEASE}/collections.parquet"),
        index_parquet([
            building_a.len() as i64,
            building_b.len() as i64,
            place_p.len() as i64,
        ]),
    )
    .await;

    put(&*data, BUILDING_A, building_a).await;
    put(&*data, BUILDING_B, building_b).await;
    put(&*data, PLACE_P, place_p).await;

    // reg-0 has no page index, so only row-group statistics can skip rows.
    // That keeps the row-group pruning test honest.
    put(
        &*data,
        "registry/reg-0.parquet",
        registry(
            EnabledStatistics::Chunk,
            &[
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
            ],
        ),
    )
    .await;
    put(
        &*data,
        "registry/reg-1.parquet",
        registry(
            EnabledStatistics::Page,
            &[
                ("gone", None, None),
                (
                    "p1",
                    Some("/theme=places/type=place/p.parquet"),
                    Some([5.0, 5.0, 5.0, 5.0]),
                ),
            ],
        ),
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
    write_with(batch, row_group_size, EnabledStatistics::Page)
}

fn write_with(batch: &RecordBatch, row_group_size: usize, stats: EnabledStatistics) -> Bytes {
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group_size))
        .set_statistics_enabled(stats)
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
    let primary = StringArray::from_iter_values(rows.iter().map(|(id, _)| format!("Name {id}")));
    let mut common = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
    for (id, _) in rows {
        common.keys().append_value("en");
        common.values().append_value(format!("Common {id}"));
        common.append(true).unwrap();
    }
    let common = common.finish();
    let names = StructArray::from(vec![
        (
            Arc::new(Field::new("primary", DataType::Utf8, true)),
            Arc::new(primary) as ArrayRef,
        ),
        (
            Arc::new(Field::new("common", common.data_type().clone(), true)),
            Arc::new(common) as ArrayRef,
        ),
    ]);
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(ids) as ArrayRef),
        ("geometry", Arc::new(geoms) as ArrayRef),
        ("bbox", Arc::new(bbox) as ArrayRef),
        ("names", Arc::new(names) as ArrayRef),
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

fn registry(stats: EnabledStatistics, rows: &[RegistryRow]) -> Bytes {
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
    write_with(&batch, 1, stats)
}

fn index_parquet(sizes: [i64; 3]) -> Bytes {
    struct IndexRow {
        kind: &'static str,
        collection: &'static str,
        key: &'static str,
        bbox: [f64; 4],
        num_rows: i64,
        file_size: i64,
    }

    let rows = [
        IndexRow {
            kind: "Feature",
            collection: "building",
            key: BUILDING_A,
            bbox: [0.0, 0.0, 10.0, 10.0],
            num_rows: 2,
            file_size: sizes[0],
        },
        IndexRow {
            kind: "Feature",
            collection: "building",
            key: BUILDING_B,
            bbox: [20.0, 20.0, 30.0, 30.0],
            num_rows: 1,
            file_size: sizes[1],
        },
        IndexRow {
            kind: "Feature",
            collection: "place",
            key: PLACE_P,
            bbox: [0.0, 0.0, 10.0, 10.0],
            num_rows: 1,
            file_size: sizes[2],
        },
        // Not a data file, must be ignored.
        IndexRow {
            kind: "Collection",
            collection: "building",
            key: "release/2026-02-01.0/missing.parquet",
            bbox: [0.0, 0.0, 10.0, 10.0],
            num_rows: 99,
            file_size: 999,
        },
    ];
    let s3_hrefs = StringArray::from_iter_values(
        rows.iter()
            .map(|r| format!("s3://overturemaps-us-west-2/{}", r.key)),
    );
    let https_hrefs = StringArray::from_iter_values(rows.iter().map(|r| {
        format!(
            "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/{}",
            r.key
        )
    }));
    let file_sizes = Int64Array::from_iter_values(rows.iter().map(|r| r.file_size));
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
            Arc::new(Field::new("file:size", DataType::Int64, true)),
            Arc::new(file_sizes) as ArrayRef,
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
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.kind))) as ArrayRef,
        ),
        (
            "collection",
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.collection),
            )) as ArrayRef,
        ),
        (
            "bbox",
            Arc::new(bbox_array(
                &rows.iter().map(|r| Some(r.bbox)).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "num_rows",
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|r| r.num_rows),
            )) as ArrayRef,
        ),
        ("assets", Arc::new(assets) as ArrayRef),
    ])
    .unwrap();
    write(&batch, 1024)
}

/// Wraps a store and records every bounded byte range read from it, so tests
/// can check which parts of a file were fetched.
#[derive(Debug)]
pub struct Recording {
    inner: Arc<InMemory>,
    reads: Mutex<Vec<(Path, Range<u64>)>>,
    suffix_reads: Mutex<Vec<(Path, u64)>>,
}

impl Recording {
    pub fn new(inner: Arc<InMemory>) -> Self {
        Self {
            inner,
            reads: Mutex::default(),
            suffix_reads: Mutex::default(),
        }
    }

    /// Byte ranges read from `key` so far.
    pub fn reads(&self, key: &str) -> Vec<Range<u64>> {
        self.reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _)| p.as_ref() == key)
            .map(|(_, r)| r.clone())
            .collect()
    }

    /// Suffix byte lengths requested from `key` so far.
    pub fn suffix_reads(&self, key: &str) -> Vec<u64> {
        self.suffix_reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _)| p.as_ref() == key)
            .map(|(_, n)| *n)
            .collect()
    }

    fn record(&self, location: &Path, range: Range<u64>) {
        self.reads.lock().unwrap().push((location.clone(), range));
    }

    fn record_suffix(&self, location: &Path, len: u64) {
        self.suffix_reads
            .lock()
            .unwrap()
            .push((location.clone(), len));
    }
}

impl fmt::Display for Recording {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Recording({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for Recording {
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
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        match &options.range {
            Some(GetRange::Bounded(r)) => self.record(location, r.clone()),
            Some(GetRange::Suffix(n)) => self.record_suffix(location, *n),
            _ => {}
        }
        self.inner.get_opts(location, options).await
    }

    // Overridden so ranges are recorded as asked for, not coalesced.
    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        for r in ranges {
            self.record(location, r.clone());
        }
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Byte range of the column chunks of row group `rg` in a parquet file.
pub fn row_group_bytes(file: &Bytes, rg: usize) -> Range<u64> {
    let metadata = ParquetMetaDataReader::new().parse_and_finish(file).unwrap();
    let ranges = metadata
        .row_group(rg)
        .columns()
        .iter()
        .map(|c| c.byte_range())
        .collect::<Vec<_>>();
    let start = ranges.iter().map(|(s, _)| *s).min().unwrap();
    let end = ranges.iter().map(|(s, l)| s + l).max().unwrap();
    start..end
}

/// Byte range of one leaf column chunk (by dot-joined path) in row group `rg`.
pub fn column_bytes(file: &Bytes, rg: usize, dotted_path: &str) -> Range<u64> {
    let metadata = ParquetMetaDataReader::new().parse_and_finish(file).unwrap();
    let cols = metadata.file_metadata().schema_descr().columns();
    let leaf = cols
        .iter()
        .position(|c| c.path().string() == dotted_path)
        .unwrap_or_else(|| {
            let have: Vec<_> = cols.iter().map(|c| c.path().string()).collect();
            panic!("no parquet leaf {dotted_path:?} in {have:?}")
        });
    let (start, len) = metadata.row_group(rg).column(leaf).byte_range();
    start..start + len
}
