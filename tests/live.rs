//! Smoke tests against the real Overture bucket and STAC catalog.
//! Run with `cargo test --test live -- --ignored`.

use futures::StreamExt;
use overturemaps::arrow::array::AsArray;
use overturemaps::{BBox, Client, OvertureType};

#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[ignore = "needs network"]
async fn live_catalog_query_and_gers() {
    let client = Client::new().unwrap();
    let latest = client.latest_release().await.unwrap();
    assert!(client.releases().await.unwrap().contains(&latest));

    // A few blocks in central London.
    let bbox = BBox::new(-0.1300, 51.5050, -0.1250, 51.5080).unwrap();
    let files = client
        .query(OvertureType::Place)
        .bbox(bbox)
        .files()
        .await
        .unwrap();
    assert!(!files.is_empty());
    assert!(files.iter().all(|f| f.size.is_some_and(|s| s > 0)));

    let n = client
        .query(OvertureType::Place)
        .bbox(bbox)
        .count()
        .await
        .unwrap();
    assert!(n > 0, "expected places in central London");

    // Take a real id from the same area, then look it up in the registry.
    let mut stream = client
        .query(OvertureType::Place)
        .bbox(bbox)
        .stream()
        .await
        .unwrap();
    let geom = stream.schema().field_with_name("geometry").unwrap().clone();
    assert_eq!(
        geom.metadata()
            .get("ARROW:extension:name")
            .map(String::as_str),
        Some("geoarrow.wkb")
    );
    assert_eq!(
        geom.metadata()
            .get("ARROW:extension:metadata")
            .map(String::as_str),
        Some(r#"{"crs":"OGC:CRS84","crs_type":"authority_code"}"#)
    );
    let batch = stream.next().await.expect("a batch").unwrap();
    let id = batch
        .column_by_name("id")
        .unwrap()
        .as_string::<i32>()
        .value(0)
        .to_string();

    let record = client
        .gers_lookup(&id)
        .await
        .unwrap()
        .expect("id in registry");
    assert_eq!(record.id, id);
    let feature = client.feature_by_id(&id).await.unwrap().expect("feature");
    assert_eq!(feature.num_rows(), 1);

    let projected = client
        .query(OvertureType::Place)
        .bbox(bbox)
        .columns(["id", "names.primary"])
        .stream()
        .await
        .unwrap();
    let projected_schema = projected.schema();
    let names: Vec<&str> = projected_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(names, ["id", "names"]);
}
