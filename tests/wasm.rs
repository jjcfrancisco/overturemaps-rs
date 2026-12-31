#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

mod common;

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, BinaryArray, Float64Array, RecordBatch, StringArray, StructArray,
};
use arrow::datatypes::{DataType, Field, Fields};
use common::{OLD_RELEASE, RELEASE, catalog_json, fixture, put};
use futures::TryStreamExt;
use object_store::ObjectStoreExt;
use object_store::path::Path;
use overturemaps::{BBox, Client, Error, OvertureType};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use wasm_bindgen_test::wasm_bindgen_test;

fn batch_ids(batches: &[RecordBatch]) -> Vec<String> {
    let mut out = Vec::new();
    for batch in batches {
        let col = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..col.len() {
            out.push(col.value(i).to_string());
        }
    }
    out
}

#[wasm_bindgen_test]
fn default_client_builds_on_wasm() {
    Client::new().unwrap();
    Client::builder()
        .stac_timeout(Duration::MAX)
        .build()
        .unwrap();
}

#[wasm_bindgen_test]
async fn catalog_ttl_query_zstd_and_gers_work_on_wasm() {
    let fx = fixture().await;

    // Exercises `web_time::Instant::now()` on first fetch and `.elapsed()` on cache hit.
    assert_eq!(fx.client.latest_release().await.unwrap(), RELEASE);
    assert_eq!(
        fx.client.releases().await.unwrap(),
        vec![OLD_RELEASE.to_string(), RELEASE.to_string()]
    );

    // Zero TTL exercises re-fetching via `Instant::now()`.
    let uncached = Client::builder()
        .stac_store(fx.stac.clone())
        .data_store(fx.data.clone())
        .catalog_ttl(Duration::ZERO)
        .build()
        .unwrap();
    assert_eq!(uncached.latest_release().await.unwrap(), RELEASE);
    assert_eq!(uncached.latest_release().await.unwrap(), RELEASE);

    let box_a1 = BBox::new(0.5, 0.5, 2.5, 2.5).unwrap();
    assert_eq!(
        fx.client
            .query(OvertureType::Building)
            .bbox(box_a1)
            .count()
            .await
            .unwrap(),
        1
    );

    let batches: Vec<RecordBatch> = fx
        .client
        .query(OvertureType::Building)
        .bbox(box_a1)
        .columns(["id", "names.primary"])
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(batch_ids(&batches), vec!["a1"]);

    let rec = fx
        .client
        .gers_lookup("a1")
        .await
        .unwrap()
        .expect("present in registry");
    assert_eq!(rec.path.as_deref(), Some(common::BUILDING_A));

    let hit = fx
        .client
        .feature_by_id("a1")
        .await
        .unwrap()
        .expect("feature exists");
    assert_eq!(hit.num_rows(), 1);

    // Replace place file with a Zstandard-compressed Parquet file so the
    // wasm32 zstd build is exercised at runtime as well as compile time.
    let bbox_fields = Fields::from(
        ["xmin", "ymin", "xmax", "ymax"]
            .map(|n| Field::new(n, DataType::Float64, true))
            .to_vec(),
    );
    let bbox = StructArray::new(
        bbox_fields,
        vec![
            Arc::new(Float64Array::from(vec![4.0])) as ArrayRef,
            Arc::new(Float64Array::from(vec![4.0])) as ArrayRef,
            Arc::new(Float64Array::from(vec![6.0])) as ArrayRef,
            Arc::new(Float64Array::from(vec![6.0])) as ArrayRef,
        ],
        None,
    );
    let place_batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(StringArray::from(vec!["p-zstd"])) as ArrayRef,
        ),
        (
            "geometry",
            Arc::new(BinaryArray::from(vec![
                &[
                    1u8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 64, 0, 0, 0, 0, 0, 0, 20, 64,
                ][..],
            ])) as ArrayRef,
        ),
        ("bbox", Arc::new(bbox) as ArrayRef),
    ])
    .unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut zstd_bytes = Vec::new();
    let mut writer =
        ArrowWriter::try_new(&mut zstd_bytes, place_batch.schema(), Some(props)).unwrap();
    writer.write(&place_batch).unwrap();
    writer.close().unwrap();
    put(&*fx.data, common::PLACE_P, zstd_bytes.into()).await;

    let zstd_batches: Vec<RecordBatch> = fx
        .client
        .query(OvertureType::Place)
        .bbox(BBox::new(3.0, 3.0, 7.0, 7.0).unwrap())
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(batch_ids(&zstd_batches), vec!["p-zstd"]);
}

struct GlobalFetchGuard {
    restore: js_sys::Function,
}

impl Drop for GlobalFetchGuard {
    fn drop(&mut self) {
        let _ = self.restore.call0(&js_sys::global());
    }
}

#[wasm_bindgen_test]
async fn browser_and_workers_user_agent_and_s3_503() {
    let fx = fixture().await;
    let index_bytes = fx
        .stac
        .get(&Path::parse(format!("{RELEASE}/collections.parquet")).unwrap())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let catalog = catalog_json(RELEASE, &[]);
    let index_js = js_sys::Uint8Array::from(index_bytes.as_ref());

    // Install a mock `fetch` + runtime global switcher that restores all
    // original descriptors on drop.
    let setup = js_sys::Function::new_with_args(
        "catalogJson, indexBytes",
        r#"
        const g = globalThis;
        const saved = ["fetch", "document", "WorkerGlobalScope", "navigator"].map((k) => [
            k,
            Object.getOwnPropertyDescriptor(g, k),
        ]);
        const seen = [];
        const setGlobal = (k, val, present) => {
            if (!present) {
                delete g[k];
            } else {
                Object.defineProperty(g, k, {
                    value: val,
                    writable: true,
                    configurable: true,
                    enumerable: true,
                });
            }
        };
        const withUrl = (res, url) => {
            Object.defineProperty(res, "url", { value: url });
            return res;
        };
        g.fetch = async (input, init) => {
            const req = new Request(input, init);
            seen.push([req.url, req.headers.get("user-agent")]);
            if (req.url.endsWith("/catalog.json")) {
                return withUrl(new Response(catalogJson, { status: 200 }), req.url);
            }
            if (req.url.endsWith("/collections.parquet")) {
                return withUrl(new Response(indexBytes, { status: 200 }), req.url);
            }
            return withUrl(new Response("slow down", { status: 503 }), req.url);
        };
        const setRuntime = (mode) => {
            seen.length = 0;
            if (mode === "browser") {
                setGlobal("document", {}, true);
                setGlobal("WorkerGlobalScope", undefined, false);
                setGlobal("navigator", { userAgent: "Mozilla/5.0" }, true);
            } else if (mode === "web-worker") {
                setGlobal("document", undefined, false);
                setGlobal("WorkerGlobalScope", function () {}, true);
                setGlobal("navigator", { userAgent: "Mozilla/5.0" }, true);
            } else if (mode === "cf-worker") {
                setGlobal("document", undefined, false);
                setGlobal("WorkerGlobalScope", function () {}, true);
                setGlobal("navigator", { userAgent: "Cloudflare-Workers" }, true);
            }
        };
        const restore = () => {
            for (const [k, desc] of saved) {
                if (desc) {
                    Object.defineProperty(g, k, desc);
                } else {
                    delete g[k];
                }
            }
        };
        return { seen, setRuntime, restore };
        "#,
    );
    let harness = setup
        .call2(&js_sys::global(), &catalog.into(), &index_js)
        .unwrap();
    let seen: js_sys::Array = js_sys::Reflect::get(&harness, &"seen".into())
        .unwrap()
        .into();
    let set_runtime: js_sys::Function = js_sys::Reflect::get(&harness, &"setRuntime".into())
        .unwrap()
        .into();
    let restore: js_sys::Function = js_sys::Reflect::get(&harness, &"restore".into())
        .unwrap()
        .into();
    let _guard = GlobalFetchGuard { restore };

    let recorded_uas = |seen: &js_sys::Array| -> Vec<Option<String>> {
        seen.iter()
            .map(|entry| {
                let pair: js_sys::Array = entry.into();
                pair.get(1).as_string()
            })
            .collect()
    };

    // 1. Browser main thread: no custom User-Agent on STAC or S3, and a 503
    //    from S3 returns `Err(Error::ObjectStore)` instead of panicking in
    //    `tokio::time::sleep`.
    set_runtime
        .call1(&js_sys::global(), &"browser".into())
        .unwrap();
    let browser_client = Client::new().unwrap();
    assert_eq!(browser_client.latest_release().await.unwrap(), RELEASE);
    let err = browser_client
        .query(OvertureType::Building)
        .stream()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::ObjectStore(_)), "unexpected {err:?}");
    let uas = recorded_uas(&seen);
    assert!(uas.len() >= 3);
    assert!(
        uas.iter().all(Option::is_none),
        "expected no UA, got {uas:?}"
    );

    // 2. Browser Web Worker: also omits custom User-Agent to avoid CORS preflight.
    set_runtime
        .call1(&js_sys::global(), &"web-worker".into())
        .unwrap();
    let worker_client = Client::new().unwrap();
    assert_eq!(worker_client.latest_release().await.unwrap(), RELEASE);
    assert!(recorded_uas(&seen).iter().all(Option::is_none));

    // 3. Cloudflare Workers: sets explicit crate User-Agent on both STAC and S3.
    set_runtime
        .call1(&js_sys::global(), &"cf-worker".into())
        .unwrap();
    let cf_client = Client::new().unwrap();
    assert_eq!(cf_client.latest_release().await.unwrap(), RELEASE);
    let err = cf_client
        .query(OvertureType::Building)
        .stream()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::ObjectStore(_)));
    let expected_ua = format!("overturemaps-rs/{}", env!("CARGO_PKG_VERSION"));
    let cf_uas = recorded_uas(&seen);
    assert!(cf_uas.len() >= 3);
    assert!(
        cf_uas
            .iter()
            .all(|ua| ua.as_deref() == Some(expected_ua.as_str())),
        "expected {expected_ua:?}, got {cf_uas:?}"
    );
}

#[wasm_bindgen_test]
async fn stac_timeout_aborts_hung_fetch() {
    let setup = js_sys::Function::new_no_args(
        r#"
        const g = globalThis;
        const saved = Object.getOwnPropertyDescriptor(g, "fetch");
        g.fetch = (input, init) => {
            const req = new Request(input, init);
            const sig = req.signal;
            return new Promise((_resolve, reject) => {
                if (sig) {
                    if (sig.aborted) {
                        reject(new DOMException("Aborted", "AbortError"));
                        return;
                    }
                    sig.addEventListener("abort", () => {
                        reject(new DOMException("Aborted", "AbortError"));
                    });
                }
            });
        };
        return () => {
            if (saved) {
                Object.defineProperty(g, "fetch", saved);
            } else {
                delete g.fetch;
            }
        };
        "#,
    );
    let restore: js_sys::Function = setup.call0(&js_sys::global()).unwrap().into();
    let _guard = GlobalFetchGuard { restore };

    let client = Client::builder()
        .stac_timeout(Duration::from_millis(25))
        .build()
        .unwrap();
    let err = client.latest_release().await.unwrap_err();
    assert!(matches!(err, Error::Http(_)), "unexpected {err:?}");
}
