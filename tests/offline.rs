#![cfg(not(target_arch = "wasm32"))]

mod common;

use std::time::Duration;

use std::ops::Range;
use std::sync::Arc;

use common::{
    BUILDING_A, BUILDING_B, OLD_RELEASE, RELEASE, Recording, catalog_json, column_bytes, fixture,
    put, row_group_bytes,
};
use futures::TryStreamExt;
use object_store::ObjectStoreExt;
use object_store::path::Path;
use overturemaps::arrow::array::{Array, AsArray, BooleanArray, RecordBatch};
use overturemaps::arrow::datatypes::Schema;
use overturemaps::{BBox, Error, Filter, OvertureType, col};

fn ids(batches: &[RecordBatch]) -> Vec<String> {
    let mut ids: Vec<String> = batches
        .iter()
        .flat_map(|b| {
            b.column_by_name("id")
                .unwrap()
                .as_string::<i32>()
                .iter()
                .map(|s| s.unwrap().to_string())
                .collect::<Vec<_>>()
        })
        .collect();
    ids.sort();
    ids
}

fn assert_geoarrow(schema: &Schema) {
    let field = schema.field_with_name("geometry").unwrap();
    assert_eq!(
        field
            .metadata()
            .get("ARROW:extension:name")
            .map(String::as_str),
        Some("geoarrow.wkb")
    );
    assert_eq!(
        field
            .metadata()
            .get("ARROW:extension:metadata")
            .map(String::as_str),
        Some(r#"{"crs":"OGC:CRS84","crs_type":"authority_code"}"#)
    );
}

fn bbox(xmin: f64, ymin: f64, xmax: f64, ymax: f64) -> BBox {
    BBox::new(xmin, ymin, xmax, ymax).unwrap()
}

#[tokio::test]
async fn lists_releases_and_latest() {
    let f = fixture().await;
    assert_eq!(f.client.releases().await.unwrap(), [OLD_RELEASE, RELEASE]);
    assert_eq!(f.client.latest_release().await.unwrap(), RELEASE);
}

#[tokio::test]
async fn catalog_is_cached_until_ttl_or_refresh() {
    let f = fixture().await;
    let no_cache = overturemaps::Client::builder()
        .data_store(f.data.clone())
        .stac_store(f.stac.clone())
        .catalog_ttl(Duration::ZERO)
        .build()
        .unwrap();
    assert_eq!(f.client.latest_release().await.unwrap(), RELEASE);
    assert_eq!(no_cache.latest_release().await.unwrap(), RELEASE);

    let next = "2026-03-01.0";
    put(&*f.stac, "catalog.json", catalog_json(next, &[]).into()).await;

    assert_eq!(no_cache.latest_release().await.unwrap(), next);
    assert_eq!(f.client.latest_release().await.unwrap(), RELEASE);
    f.client.refresh().await;
    assert_eq!(f.client.latest_release().await.unwrap(), next);
}

#[tokio::test]
async fn gers_lookup_refetches_catalog_when_registry_file_is_gone() {
    let f = fixture().await;
    assert!(f.client.gers_lookup("a1").await.unwrap().is_some());

    // A new release replaces the registry files and deletes the old ones.
    let old = Path::parse("registry/reg-0.parquet").unwrap();
    let bytes = f.data.get(&old).await.unwrap().bytes().await.unwrap();
    put(&*f.data, "registry/reg-0-new.parquet", bytes).await;
    f.data.delete(&old).await.unwrap();
    let manifest = [("reg-0-new.parquet", "b1"), ("reg-1.parquet", "p1")];
    put(
        &*f.stac,
        "catalog.json",
        catalog_json(RELEASE, &manifest).into(),
    )
    .await;

    let r = f.client.gers_lookup("a2").await.unwrap().unwrap();
    assert_eq!(r.id, "a2");
}

#[tokio::test]
async fn stalled_stac_response_times_out() {
    // Accepts connections but never answers.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            open.push(socket);
        }
    });
    let client = overturemaps::Client::builder()
        .stac_url(format!("http://{addr}"))
        .stac_timeout(Duration::from_millis(200))
        .build()
        .unwrap();

    let result = tokio::time::timeout(Duration::from_secs(10), client.latest_release())
        .await
        .expect("request should time out on its own");
    assert!(
        matches!(&result, Err(Error::Http(e)) if e.is_timeout()),
        "{result:?}"
    );
}

#[tokio::test]
async fn bbox_query_reads_only_overlapping_files_and_rows() {
    let f = fixture().await;
    // A read of building b would now fail, so success proves the file was skipped.
    f.data
        .delete(&Path::parse(BUILDING_B).unwrap())
        .await
        .unwrap();

    let stream = f
        .client
        .query(OvertureType::Building)
        .bbox(bbox(0.0, 0.0, 5.0, 5.0))
        .stream()
        .await
        .unwrap();
    assert_geoarrow(&stream.schema());
    let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    assert_eq!(ids(&batches), ["a1"]);
    for b in &batches {
        assert_geoarrow(&b.schema());
    }
}

#[tokio::test]
async fn output_has_no_per_file_schema_metadata() {
    let f = fixture().await;
    let stream = f
        .client
        .query(OvertureType::Building)
        .stream()
        .await
        .unwrap();
    assert!(stream.schema().metadata().is_empty());
    let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    assert!(batches.len() > 1);
    for b in &batches {
        assert!(b.schema().metadata().is_empty());
    }

    let batch = f.client.feature_by_id("a2").await.unwrap().unwrap();
    assert!(batch.schema().metadata().is_empty());
}

fn overlaps(reads: &[Range<u64>], target: &Range<u64>) -> bool {
    reads
        .iter()
        .any(|r| r.start < target.end && target.start < r.end)
}

/// A client over the fixture's data, recording every byte range it reads.
async fn recording_client() -> (overturemaps::Client, Arc<Recording>, common::Fixture) {
    let f = fixture().await;
    let data = Arc::new(Recording::new(f.data.clone()));
    let client = overturemaps::Client::builder()
        .data_store(data.clone())
        .stac_store(f.stac.clone())
        .build()
        .unwrap();
    (client, data, f)
}

async fn file_bytes(f: &common::Fixture, key: &str) -> bytes::Bytes {
    let path = Path::parse(key).unwrap();
    f.data.get(&path).await.unwrap().bytes().await.unwrap()
}

#[tokio::test]
async fn bbox_query_skips_row_groups_outside_the_bbox() {
    let (client, data, f) = recording_client().await;
    let file = file_bytes(&f, BUILDING_A).await;

    let stream = client
        .query(OvertureType::Building)
        .bbox(bbox(0.0, 0.0, 3.0, 3.0))
        .stream()
        .await
        .unwrap();
    let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    assert_eq!(ids(&batches), ["a1"]);

    // Row group 0 holds a1, row group 1 holds a2 at (8, 8, 9, 9).
    let reads = data.reads(BUILDING_A);
    assert!(overlaps(&reads, &row_group_bytes(&file, 0)));
    assert!(!overlaps(&reads, &row_group_bytes(&file, 1)), "{reads:?}");
}

#[tokio::test]
async fn gers_lookup_skips_row_groups_without_the_id() {
    let (client, data, f) = recording_client().await;
    let key = "registry/reg-0.parquet";
    let file = file_bytes(&f, key).await;

    let r = client.gers_lookup("a2").await.unwrap().unwrap();
    assert_eq!(r.id, "a2");

    // Row groups hold a1, a2 and b1 in that order.
    let reads = data.reads(key);
    assert!(overlaps(&reads, &row_group_bytes(&file, 1)));
    assert!(!overlaps(&reads, &row_group_bytes(&file, 0)), "{reads:?}");
    assert!(!overlaps(&reads, &row_group_bytes(&file, 2)), "{reads:?}");
}

#[tokio::test]
async fn query_without_bbox_returns_every_feature_of_the_type() {
    let f = fixture().await;
    let batches: Vec<RecordBatch> = f
        .client
        .query(OvertureType::Building)
        .release(RELEASE)
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(ids(&batches), ["a1", "a2", "b1"]);
}

#[tokio::test]
async fn bbox_with_no_files_gives_empty_stream_with_schema() {
    let f = fixture().await;
    let q = f
        .client
        .query(OvertureType::Building)
        .bbox(bbox(50.0, 50.0, 60.0, 60.0));
    let stream = q.clone().stream().await.unwrap();
    assert_geoarrow(&stream.schema());
    assert!(stream.schema().field_with_name("bbox").is_ok());
    let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    assert!(batches.is_empty());
    assert_eq!(q.count().await.unwrap(), 0);
}

#[tokio::test]
async fn counts_rows() {
    let f = fixture().await;
    let q = f.client.query(OvertureType::Building);
    assert_eq!(q.clone().count().await.unwrap(), 3);
    assert_eq!(
        q.clone()
            .bbox(bbox(0.0, 0.0, 10.0, 10.0))
            .count()
            .await
            .unwrap(),
        2
    );
    assert_eq!(q.bbox(bbox(0.0, 0.0, 5.0, 5.0)).count().await.unwrap(), 1);
    let places = f
        .client
        .query(OvertureType::Place)
        .bbox(bbox(4.0, 4.0, 6.0, 6.0));
    assert_eq!(places.count().await.unwrap(), 1);
}

#[tokio::test]
async fn unknown_release_and_missing_type_are_errors() {
    let f = fixture().await;
    let err = f
        .client
        .query(OvertureType::Building)
        .release("1999-01-01.0")
        .count()
        .await
        .unwrap_err();
    assert!(
        matches!(&err, Error::ReleaseNotFound(r) if r == "1999-01-01.0"),
        "{err}"
    );

    let err = f
        .client
        .query(OvertureType::Water)
        .count()
        .await
        .unwrap_err();
    assert!(
        matches!(
            &err,
            Error::NoFilesForType {
                overture_type: OvertureType::Water,
                ..
            }
        ),
        "{err}"
    );
}

#[tokio::test]
async fn gers_lookup_finds_record_case_insensitively() {
    let f = fixture().await;
    let r = f.client.gers_lookup("A1").await.unwrap().unwrap();
    assert_eq!(r.id, "a1");
    assert_eq!(r.version, 2);
    assert_eq!(r.release, RELEASE);
    assert_eq!(r.first_seen.as_deref(), Some(OLD_RELEASE));
    assert_eq!(r.last_changed, None);
    assert_eq!(r.bbox, Some(bbox(1.0, 1.0, 2.0, 2.0)));
    assert_eq!(
        r.path.as_deref(),
        Some("release/2026-02-01.0/theme=buildings/type=building/a.parquet")
    );

    // Leading slash in the registry path is handled.
    let p = f.client.gers_lookup("p1").await.unwrap().unwrap();
    assert_eq!(
        p.path.as_deref(),
        Some("release/2026-02-01.0/theme=places/type=place/p.parquet")
    );
}

#[tokio::test]
async fn gers_lookup_of_unknown_id_is_none() {
    let f = fixture().await;
    // Inside reg-1's range but not in the file.
    assert_eq!(f.client.gers_lookup("c0").await.unwrap(), None);
    // Above every manifest max_id.
    assert_eq!(f.client.gers_lookup("zz").await.unwrap(), None);
    assert!(f.client.feature_by_id("zz").await.unwrap().is_none());
}

#[tokio::test]
async fn removed_feature_has_record_but_no_path() {
    let f = fixture().await;
    let r = f.client.gers_lookup("gone").await.unwrap().unwrap();
    assert_eq!(r.path, None);
    assert_eq!(r.bbox, None);
    assert!(f.client.feature_by_id("gone").await.unwrap().is_none());
}

#[tokio::test]
async fn feature_by_id_reads_the_row() {
    let f = fixture().await;
    let batch = f.client.feature_by_id("a2").await.unwrap().unwrap();
    assert_eq!(ids(std::slice::from_ref(&batch)), ["a2"]);
    assert_geoarrow(&batch.schema());

    let batch = f.client.feature_by_id("P1").await.unwrap().unwrap();
    assert_eq!(ids(&[batch]), ["p1"]);
}

#[tokio::test]
async fn column_selection_skips_unselected_bytes_and_narrows_structs() {
    let (client, data, f) = recording_client().await;
    let file = file_bytes(&f, BUILDING_A).await;

    // Request nested `names.primary` before `id`, without `geometry` or `bbox`.
    let stream = client
        .query(OvertureType::Building)
        .bbox(bbox(0.0, 0.0, 3.0, 3.0))
        .columns(["names.primary", "id"])
        .stream()
        .await
        .unwrap();

    // Schema stays in file column order (`id`, then narrowed `names`), with no metadata.
    let schema = stream.schema();
    assert!(schema.metadata().is_empty());
    let field_names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(field_names, ["id", "names"]);
    let overturemaps::arrow::datatypes::DataType::Struct(names_fields) =
        schema.field(1).data_type()
    else {
        panic!("expected Struct for names");
    };
    let sub_names: Vec<&str> = names_fields.iter().map(|f| f.name().as_str()).collect();
    assert_eq!(sub_names, ["primary"]);

    let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    assert_eq!(ids(&batches), ["a1"]);
    let primary = batches[0]
        .column_by_name("names")
        .unwrap()
        .as_struct()
        .column_by_name("primary")
        .unwrap()
        .as_string::<i32>()
        .value(0);
    assert_eq!(primary, "Name a1");

    // `id`, `bbox.*` (for the row filter) and `names.primary` are read in row group 0.
    // `geometry`, `names.common.*`, and row group 1 are never fetched.
    let reads = data.reads(BUILDING_A);
    assert!(overlaps(&reads, &column_bytes(&file, 0, "id")));
    assert!(overlaps(&reads, &column_bytes(&file, 0, "bbox.xmin")));
    assert!(overlaps(&reads, &column_bytes(&file, 0, "names.primary")));
    assert!(
        !overlaps(&reads, &column_bytes(&file, 0, "geometry")),
        "{reads:?}"
    );
    assert!(
        !overlaps(&reads, &column_bytes(&file, 0, "names.common.entries.key")),
        "{reads:?}"
    );
    assert!(
        !overlaps(
            &reads,
            &column_bytes(&file, 0, "names.common.entries.value")
        ),
        "{reads:?}"
    );
    assert!(!overlaps(&reads, &row_group_bytes(&file, 1)), "{reads:?}");
}

#[tokio::test]
async fn column_selection_tags_geometry_and_handles_empty_matches() {
    let f = fixture().await;

    // Selecting `geometry` preserves the `geoarrow.wkb` extension tag.
    let stream = f
        .client
        .query(OvertureType::Building)
        .columns(["geometry", "id"])
        .stream()
        .await
        .unwrap();
    assert_geoarrow(&stream.schema());
    let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    assert_eq!(ids(&batches), ["a1", "a2", "b1"]);
    for b in &batches {
        assert_geoarrow(&b.schema());
    }

    // Non-overlapping bbox still returns the projected schema on an empty stream.
    let empty = f
        .client
        .query(OvertureType::Building)
        .bbox(bbox(50.0, 50.0, 60.0, 60.0))
        .columns(vec!["id".to_string()])
        .stream()
        .await
        .unwrap();
    let schema = empty.schema();
    let field_names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(field_names, ["id"]);
    let batches: Vec<RecordBatch> = empty.try_collect().await.unwrap();
    assert!(batches.is_empty());
}

#[tokio::test]
async fn column_selection_rejects_empty_and_unknown_columns() {
    let f = fixture().await;

    let empty: &[&str] = &[];
    let empty_q = f.client.query(OvertureType::Building).columns(empty);
    assert!(matches!(
        empty_q.clone().stream().await,
        Err(Error::EmptyColumns)
    ));
    assert!(matches!(empty_q.count().await, Err(Error::EmptyColumns)));

    let cols: &[&str] = &["id", "categories"];
    let err = f
        .client
        .query(OvertureType::Building)
        .columns(cols)
        .stream()
        .await
        .unwrap_err();
    assert!(
        matches!(
            &err,
            Error::UnknownColumn {
                overture_type: OvertureType::Building,
                column,
            } if column == "categories"
        ),
        "{err}"
    );
}

#[tokio::test]
async fn files_schema_and_data_store_expose_stac_metadata_without_row_reads() {
    let (client, data, f) = recording_client().await;
    let file_a = file_bytes(&f, BUILDING_A).await;
    let file_b = file_bytes(&f, BUILDING_B).await;

    let all = client.query(OvertureType::Building).files().await.unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].path.as_ref(), BUILDING_A);
    assert_eq!(all[0].size, Some(file_a.len() as u64));
    assert_eq!(all[0].num_rows, Some(2));
    assert_eq!(all[0].bbox, Some(bbox(0.0, 0.0, 10.0, 10.0)));
    assert_eq!(all[1].path.as_ref(), BUILDING_B);
    assert_eq!(all[1].size, Some(file_b.len() as u64));
    assert_eq!(all[1].num_rows, Some(1));

    let pruned = client
        .query(OvertureType::Building)
        .bbox(bbox(0.0, 0.0, 5.0, 5.0))
        .files()
        .await
        .unwrap();
    assert_eq!(pruned.len(), 1);
    assert_eq!(pruned[0].path.as_ref(), BUILDING_A);

    let none = client
        .query(OvertureType::Building)
        .bbox(bbox(50.0, 50.0, 60.0, 60.0))
        .files()
        .await
        .unwrap();
    assert!(none.is_empty());

    // `files()` never touches the data store.
    assert!(data.reads(BUILDING_A).is_empty());
    assert!(data.reads(BUILDING_B).is_empty());

    // `schema()` reads one footer without touching row-group column chunks,
    // and matches `stream().schema()` for full, projected, and empty-bbox queries.
    let full_schema = client.query(OvertureType::Building).schema().await.unwrap();
    assert_geoarrow(&full_schema);
    assert!(full_schema.metadata().is_empty());
    assert!(!overlaps(
        &data.reads(BUILDING_A),
        &row_group_bytes(&file_a, 0)
    ));
    assert!(data.reads(BUILDING_B).is_empty());

    let proj_q = client
        .query(OvertureType::Building)
        .bbox(bbox(50.0, 50.0, 60.0, 60.0))
        .columns(["names.primary", "geometry"]);
    let proj_schema = proj_q.clone().schema().await.unwrap();
    assert_geoarrow(&proj_schema);
    assert_eq!(proj_schema, proj_q.stream().await.unwrap().schema());

    // `data_store()` reads the same keys returned in `DataFile::path`.
    let fetched = client
        .data_store()
        .get(&pruned[0].path)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(fetched.len() as u64, pruned[0].size.unwrap());
}

#[tokio::test]
async fn gers_lookup_many_batches_shards_skips_unused_row_groups_and_deduplicates() {
    let (client, data, f) = recording_client().await;
    let reg0 = "registry/reg-0.parquet";
    let reg0_bytes = file_bytes(&f, reg0).await;

    let empty = client.gers_lookup_many(Vec::<&str>::new()).await.unwrap();
    assert!(empty.is_empty());
    assert!(data.reads(reg0).is_empty());

    // `a1` and `b1` are in reg-0 row groups 0 and 2 (skipping row group 1 `a2`).
    // `p1` and `gone` are in reg-1; `c0` and `zz` do not exist.
    let records = client
        .gers_lookup_many(["A1", "b1", "a1", "P1", "gone", "c0", "zz"])
        .await
        .unwrap();
    assert_eq!(records.len(), 4);
    assert_eq!(records["a1"].overture_type(), Some(OvertureType::Building));
    assert_eq!(records["b1"].overture_type(), Some(OvertureType::Building));
    assert_eq!(records["p1"].overture_type(), Some(OvertureType::Place));
    assert_eq!(records["gone"].path, None);
    assert_eq!(records["gone"].overture_type(), None);

    let reads = data.reads(reg0);
    assert!(overlaps(&reads, &row_group_bytes(&reg0_bytes, 0)));
    assert!(
        !overlaps(&reads, &row_group_bytes(&reg0_bytes, 1)),
        "{reads:?}"
    );
    assert!(overlaps(&reads, &row_group_bytes(&reg0_bytes, 2)));
}

#[tokio::test]
async fn gers_lookup_many_refetches_catalog_when_registry_file_is_gone() {
    let f = fixture().await;
    assert!(f.client.gers_lookup("a1").await.unwrap().is_some());

    let old = Path::parse("registry/reg-0.parquet").unwrap();
    let bytes = f.data.get(&old).await.unwrap().bytes().await.unwrap();
    put(&*f.data, "registry/reg-0-new.parquet", bytes).await;
    f.data.delete(&old).await.unwrap();
    let manifest = [("reg-0-new.parquet", "b1"), ("reg-1.parquet", "p1")];
    put(
        &*f.stac,
        "catalog.json",
        catalog_json(RELEASE, &manifest).into(),
    )
    .await;

    let records = f.client.gers_lookup_many(["a1", "p1"]).await.unwrap();
    assert_eq!(records.len(), 2);
    assert!(records.contains_key("a1"));
    assert!(records.contains_key("p1"));
}

#[tokio::test]
async fn features_by_id_groups_by_type_and_prunes_row_groups() {
    let (client, data, f) = recording_client().await;
    let file_a = file_bytes(&f, BUILDING_A).await;

    // Fetch `a1` (building a, rg 0), `b1` (building b), `p1` (place p),
    // plus removed (`gone`) and unknown (`zz`).
    let batches = client
        .features_by_id(["A1", "b1", "a1", "p1", "gone", "zz"])
        .await
        .unwrap();
    assert_eq!(batches.len(), 2);

    let buildings = &batches[&OvertureType::Building];
    assert_geoarrow(&buildings.schema());
    assert!(buildings.schema().metadata().is_empty());
    assert_eq!(ids(std::slice::from_ref(buildings)), ["a1", "b1"]);

    let places = &batches[&OvertureType::Place];
    assert_geoarrow(&places.schema());
    assert!(places.schema().metadata().is_empty());
    assert_eq!(ids(std::slice::from_ref(places)), ["p1"]);

    // Row group 1 of building a (`a2`) must be skipped.
    let reads = data.reads(BUILDING_A);
    assert!(overlaps(&reads, &row_group_bytes(&file_a, 0)));
    assert!(!overlaps(&reads, &row_group_bytes(&file_a, 1)), "{reads:?}");
}

#[tokio::test]
async fn features_from_records_skips_removed_and_rejects_bad_path() {
    let f = fixture().await;
    let records = f
        .client
        .gers_lookup_many(["a1", "a2", "gone"])
        .await
        .unwrap();
    let batches = f
        .client
        .features_from_records(records.values())
        .await
        .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(
        ids(std::slice::from_ref(&batches[&OvertureType::Building])),
        ["a1", "a2"]
    );

    let mut bad = records["a1"].clone();
    bad.path = Some("release/2026-02-01.0/bad/a.parquet".into());
    let err = f.client.features_from_records([&bad]).await.unwrap_err();
    assert!(matches!(err, Error::Stac(_)), "{err:?}");
}

#[tokio::test]
async fn stream_prefetches_footer_in_one_request_and_reuses_first_file_metadata() {
    let (client, data, f) = recording_client().await;
    let file_a = file_bytes(&f, BUILDING_A).await;
    let file_b = file_bytes(&f, BUILDING_B).await;

    let batches: Vec<RecordBatch> = client
        .query(OvertureType::Building)
        .columns(["id"])
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(ids(&batches), ["a1", "a2", "b1"]);

    // Footer prefetch clamps to known file size -> 1 suffix read per file, and
    // `BUILDING_A`'s footer is reused between schema discovery and `open_file`.
    assert_eq!(data.suffix_reads(BUILDING_A), vec![file_a.len() as u64]);
    assert_eq!(data.suffix_reads(BUILDING_B), vec![file_b.len() as u64]);
}

#[tokio::test]
async fn declarative_filter_skips_non_matching_row_groups_and_unselected_columns() {
    let (client, data, f) = recording_client().await;
    let file_a = file_bytes(&f, BUILDING_A).await;

    let batches: Vec<RecordBatch> = client
        .query(OvertureType::Building)
        .filter(Filter::column("names.primary").eq("Name a1"))
        .filter(col("names.common").is_not_null())
        .columns(["id"])
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(ids(&batches), ["a1"]);

    // Row group 1 of BUILDING_A ("Name a2") and all of BUILDING_B ("Name b1")
    // are pruned from footer statistics; geometry in row group 0 is untouched.
    let reads_a = data.reads(BUILDING_A);
    assert!(overlaps(&reads_a, &row_group_bytes(&file_a, 0)));
    assert!(
        !overlaps(&reads_a, &row_group_bytes(&file_a, 1)),
        "{reads_a:?}"
    );
    assert!(
        !overlaps(&reads_a, &column_bytes(&file_a, 0, "geometry")),
        "{reads_a:?}"
    );
    assert!(
        data.reads(BUILDING_B).is_empty(),
        "expected BUILDING_B row groups to be pruned, got {:?}",
        data.reads(BUILDING_B)
    );
}

#[tokio::test]
async fn filtered_count_prunes_row_groups_and_skips_geometry() {
    let (client, data, f) = recording_client().await;
    let file_a = file_bytes(&f, BUILDING_A).await;

    let n = client
        .query(OvertureType::Building)
        .filter(col("id").in_list(["a2", "b1"]))
        .count()
        .await
        .unwrap();
    assert_eq!(n, 2);

    let reads_a = data.reads(BUILDING_A);
    assert!(
        !overlaps(&reads_a, &row_group_bytes(&file_a, 0)),
        "{reads_a:?}"
    );
    assert!(overlaps(&reads_a, &row_group_bytes(&file_a, 1)));
    assert!(
        !overlaps(&reads_a, &column_bytes(&file_a, 1, "geometry")),
        "{reads_a:?}"
    );
}

#[tokio::test]
async fn filter_fn_composes_with_bbox_and_filter_and_validates_errors() {
    let f = fixture().await;

    let batches: Vec<RecordBatch> = f
        .client
        .query(OvertureType::Building)
        .bbox(bbox(0.0, 0.0, 15.0, 15.0))
        .filter(col("id").ne("a1"))
        .filter_fn(["names.primary"], |batch| {
            let names = batch.column_by_name("names").unwrap().as_struct();
            let primary = names.column_by_name("primary").unwrap().as_string::<i32>();
            Ok(BooleanArray::from_iter((0..primary.len()).map(|i| {
                primary
                    .is_valid(i)
                    .then(|| primary.value(i).ends_with("a2"))
            })))
        })
        .columns(["id"])
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(ids(&batches), ["a2"]);

    let counted = f
        .client
        .query(OvertureType::Building)
        .filter_fn(["id"], |batch| {
            let id_col = batch.column_by_name("id").unwrap().as_string::<i32>();
            Ok(BooleanArray::from_iter(
                id_col.iter().map(|v| v.map(|s| s.starts_with('a'))),
            ))
        })
        .count()
        .await
        .unwrap();
    assert_eq!(counted, 2);

    // Empty column list in filter_fn fails immediately.
    let err = f
        .client
        .query(OvertureType::Building)
        .filter_fn(Vec::<&str>::new(), |_| {
            Ok(BooleanArray::from(Vec::<bool>::new()))
        })
        .files()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::EmptyColumns), "{err:?}");

    // Unknown column in filter fails even when bbox matches zero files.
    let empty_bbox = bbox(50.0, 50.0, 60.0, 60.0);
    for res in [
        f.client
            .query(OvertureType::Building)
            .bbox(empty_bbox)
            .filter(col("nope").eq(1))
            .schema()
            .await
            .map(|_| ()),
        f.client
            .query(OvertureType::Building)
            .bbox(empty_bbox)
            .filter(col("nope").eq(1))
            .stream()
            .await
            .map(|_| ()),
        f.client
            .query(OvertureType::Building)
            .bbox(empty_bbox)
            .filter(col("nope").eq(1))
            .count()
            .await
            .map(|_| ()),
    ] {
        assert!(
            matches!(res, Err(Error::UnknownColumn { ref column, .. }) if column == "nope"),
            "{res:?}"
        );
    }

    // Wrong-length BooleanArray returned by filter_fn surfaces an error.
    let bad_len: Result<Vec<RecordBatch>, Error> = f
        .client
        .query(OvertureType::Building)
        .filter_fn(["id"], |_| Ok(BooleanArray::from(vec![true, false, true])))
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await;
    assert!(bad_len.is_err());
}
