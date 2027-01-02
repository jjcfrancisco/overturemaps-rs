#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

mod common;

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BooleanArray, Float64Array, RecordBatch, StringArray,
    StructArray,
};
use arrow::datatypes::{DataType, Field, Fields};
use common::{OLD_RELEASE, RELEASE, catalog_json, fixture, put};
use futures::TryStreamExt;
use object_store::ObjectStoreExt;
use object_store::path::Path;
use overturemaps::{BBox, Client, Error, OvertureType, col};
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
    let files = fx
        .client
        .query(OvertureType::Building)
        .bbox(box_a1)
        .files()
        .await
        .unwrap();
    assert_eq!(files.len(), 1);
    assert!(files[0].size.is_some());
    let schema = fx
        .client
        .query(OvertureType::Building)
        .schema()
        .await
        .unwrap();
    assert_eq!(
        schema
            .field_with_name("geometry")
            .unwrap()
            .metadata()
            .get("ARROW:extension:metadata")
            .map(String::as_str),
        Some(r#"{"crs":"OGC:CRS84","crs_type":"authority_code"}"#)
    );
    assert!(fx.client.data_store().get(&files[0].path).await.is_ok());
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

    let filtered: Vec<RecordBatch> = fx
        .client
        .query(OvertureType::Building)
        .filter(col("names.primary").eq("Name a2"))
        .filter_fn(["id"], |batch| {
            let id_col = batch.column_by_name("id").unwrap().as_string::<i32>();
            Ok(BooleanArray::from_iter(
                id_col.iter().map(|v| v.map(|s| s == "a2")),
            ))
        })
        .columns(["id"])
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(batch_ids(&filtered), vec!["a2"]);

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
async fn fetch_transport_ranged_reads_user_agent_and_s3_503() {
    let fx = fixture().await;
    let get_bytes = |store: Arc<object_store::memory::InMemory>, key: String| async move {
        let b = store
            .get(&Path::parse(key).unwrap())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        js_sys::Uint8Array::from(b.as_ref())
    };
    let catalog = catalog_json(RELEASE, &[("reg-0.parquet", "b1"), ("reg-1.parquet", "p1")]);
    let index_js = get_bytes(fx.stac.clone(), format!("{RELEASE}/collections.parquet")).await;

    let files = js_sys::Object::new();
    for key in [
        common::BUILDING_A,
        common::BUILDING_B,
        common::PLACE_P,
        "registry/reg-0.parquet",
        "registry/reg-1.parquet",
    ] {
        let arr = get_bytes(fx.data.clone(), key.to_string()).await;
        js_sys::Reflect::set(&files, &key.into(), &arr).unwrap();
    }

    // Install a mock `fetch` + runtime global switcher that serves HTTP 206
    // byte-range slices from fixture Parquet files (or 503 when requested) and
    // restores all original descriptors on drop.
    let setup = js_sys::Function::new_with_args(
        "catalogJson, indexBytes, files",
        r#"
        const g = globalThis;
        const saved = ["fetch", "document", "WorkerGlobalScope", "navigator"].map((k) => [
            k,
            Object.getOwnPropertyDescriptor(g, k),
        ]);
        const seen = [];
        let s3Mode = "ok";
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
        const baseHeaders = (len, extra = {}) => ({
            "content-length": String(len),
            etag: '"test-etag"',
            "last-modified": "Sun, 01 Feb 2026 00:00:00 GMT",
            ...extra,
        });
        g.fetch = async (input, init) => {
            const req = new Request(input, init);
            const range = req.headers.get("range");
            seen.push([req.url, req.headers.get("user-agent"), range]);
            if (req.url.endsWith("/catalog.json")) {
                return withUrl(new Response(catalogJson, { status: 200 }), req.url);
            }
            if (req.url.endsWith("/collections.parquet")) {
                return withUrl(new Response(indexBytes, { status: 200 }), req.url);
            }
            if (s3Mode === "503") {
                return withUrl(new Response("slow down", { status: 503 }), req.url);
            }
            const key = decodeURIComponent(
                new URL(req.url).pathname
                    .replace(/^\/overturemaps-us-west-2\//, "")
                    .replace(/^\//, ""),
            );
            const buf = files[key];
            if (!buf) {
                return withUrl(new Response("not found", { status: 404 }), req.url);
            }
            if (!range) {
                return withUrl(
                    new Response(buf, { status: 200, headers: baseHeaders(buf.byteLength) }),
                    req.url,
                );
            }
            let start = 0;
            let end = buf.byteLength - 1;
            let m;
            if ((m = /^bytes=(\d+)-(\d+)$/.exec(range))) {
                start = Number(m[1]);
                end = Math.min(Number(m[2]), buf.byteLength - 1);
            } else if ((m = /^bytes=-(\d+)$/.exec(range))) {
                const suffix = Math.min(Number(m[1]), buf.byteLength);
                start = buf.byteLength - suffix;
                end = buf.byteLength - 1;
            } else if ((m = /^bytes=(\d+)-$/.exec(range))) {
                start = Number(m[1]);
                end = buf.byteLength - 1;
            } else {
                return withUrl(new Response("bad range", { status: 416 }), req.url);
            }
            const slice = buf.subarray(start, end + 1);
            return withUrl(
                new Response(slice, {
                    status: 206,
                    headers: baseHeaders(slice.byteLength, {
                        "content-range": `bytes ${start}-${end}/${buf.byteLength}`,
                    }),
                }),
                req.url,
            );
        };
        const setRuntime = (mode, nextS3Mode = "ok") => {
            seen.length = 0;
            s3Mode = nextS3Mode;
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
        .call3(&js_sys::global(), &catalog.into(), &index_js, &files)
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

    let recorded = |seen: &js_sys::Array| -> Vec<(String, Option<String>, Option<String>)> {
        seen.iter()
            .map(|entry| {
                let triple: js_sys::Array = entry.into();
                (
                    triple.get(0).as_string().unwrap(),
                    triple.get(1).as_string(),
                    triple.get(2).as_string(),
                )
            })
            .collect()
    };

    let box_a1 = BBox::new(0.5, 0.5, 2.5, 2.5).unwrap();

    // 1. Browser main thread: ranged 206 Parquet streaming and `feature_by_id`
    //    succeed through `Client::new()` with no custom User-Agent.
    set_runtime
        .call2(&js_sys::global(), &"browser".into(), &"ok".into())
        .unwrap();
    let browser_client = Client::new().unwrap();
    let batches: Vec<RecordBatch> = browser_client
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
    let hit_a1 = browser_client
        .feature_by_id("a1")
        .await
        .unwrap()
        .expect("a1 exists");
    assert_eq!(batch_ids(&[hit_a1]), vec!["a1"]);
    let hit_p1 = browser_client
        .feature_by_id("p1")
        .await
        .unwrap()
        .expect("p1 exists");
    assert_eq!(batch_ids(&[hit_p1]), vec!["p1"]);
    let browser_reqs = recorded(&seen);
    assert!(browser_reqs.iter().all(|(_, ua, _)| ua.is_none()));
    let s3_reqs: Vec<_> = browser_reqs
        .iter()
        .filter(|(url, _, _)| url.contains("s3.us-west-2.amazonaws.com"))
        .collect();
    assert!(
        !s3_reqs.is_empty(),
        "expected S3 requests, got {browser_reqs:?}"
    );
    assert!(
        s3_reqs
            .iter()
            .all(|(_, _, range)| range.as_deref().is_some_and(|r| r.starts_with("bytes="))),
        "expected S3 byte-range requests, got {s3_reqs:?}"
    );

    // Browser S3 503 returns `Err(Error::ObjectStore)` cleanly without retrying
    // via `tokio::time::sleep`.
    set_runtime
        .call2(&js_sys::global(), &"browser".into(), &"503".into())
        .unwrap();
    let err = Client::new()
        .unwrap()
        .query(OvertureType::Building)
        .stream()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::ObjectStore(_)), "unexpected {err:?}");

    // 2. Browser Web Worker: also omits custom User-Agent and streams ranged S3 reads.
    set_runtime
        .call2(&js_sys::global(), &"web-worker".into(), &"ok".into())
        .unwrap();
    let worker_client = Client::new().unwrap();
    assert_eq!(
        worker_client
            .query(OvertureType::Building)
            .bbox(box_a1)
            .count()
            .await
            .unwrap(),
        1
    );
    assert!(recorded(&seen).iter().all(|(_, ua, _)| ua.is_none()));

    // 3. Cloudflare Workers: sets explicit crate User-Agent on STAC and ranged S3 reads.
    set_runtime
        .call2(&js_sys::global(), &"cf-worker".into(), &"ok".into())
        .unwrap();
    let cf_client = Client::new().unwrap();
    let cf_batches: Vec<RecordBatch> = cf_client
        .query(OvertureType::Building)
        .bbox(box_a1)
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(batch_ids(&cf_batches), vec!["a1"]);
    let expected_ua = format!("overturemaps-rs/{}", env!("CARGO_PKG_VERSION"));
    let cf_reqs = recorded(&seen);
    assert!(
        cf_reqs
            .iter()
            .all(|(_, ua, _)| ua.as_deref() == Some(expected_ua.as_str())),
        "expected {expected_ua:?}, got {cf_reqs:?}"
    );

    set_runtime
        .call2(&js_sys::global(), &"cf-worker".into(), &"503".into())
        .unwrap();
    let err = Client::new()
        .unwrap()
        .query(OvertureType::Building)
        .stream()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::ObjectStore(_)), "unexpected {err:?}");
}

#[wasm_bindgen_test]
async fn s3_timeout_aborts_hung_fetch_and_stalled_body() {
    let fx = fixture().await;
    let index_bytes = fx
        .stac
        .get(&Path::parse(format!("{RELEASE}/collections.parquet")).unwrap())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let catalog = catalog_json(RELEASE, &[("reg-0.parquet", "b1")]);
    let index_js = js_sys::Uint8Array::from(index_bytes.as_ref());

    // Intercept `fetch` and `setTimeout` so we verify `Client::new()` arms S3's
    // default 30,000 ms timeout while fast-forwarding timers in the test to 20 ms.
    let setup = js_sys::Function::new_with_args(
        "catalogJson, indexBytes",
        r#"
        const g = globalThis;
        const savedFetch = Object.getOwnPropertyDescriptor(g, "fetch");
        const savedSetTimeout = Object.getOwnPropertyDescriptor(g, "setTimeout");
        const origSetTimeout = g.setTimeout.bind(g);
        const seenTimeouts = [];
        let abortedCount = 0;
        let s3Mode = "hang-headers";

        const withUrl = (res, url) => {
            Object.defineProperty(res, "url", { value: url });
            return res;
        };

        g.setTimeout = (fn, ms, ...rest) => {
            const delay = Number(ms) || 0;
            seenTimeouts.push(delay);
            return origSetTimeout(fn, Math.min(delay, 20), ...rest);
        };

        g.fetch = (input, init) => {
            const req = input instanceof Request && !init ? input : new Request(input, init);
            if (req.url.endsWith("/catalog.json")) {
                return Promise.resolve(withUrl(new Response(catalogJson, { status: 200 }), req.url));
            }
            if (req.url.endsWith("/collections.parquet")) {
                return Promise.resolve(withUrl(new Response(indexBytes, { status: 200 }), req.url));
            }
            if (req.signal) {
                if (req.signal.aborted) {
                    abortedCount += 1;
                } else {
                    req.signal.addEventListener("abort", () => {
                        abortedCount += 1;
                    });
                }
            }
            if (s3Mode === "hang-headers") {
                return new Promise(() => {});
            }
            const total = 100;
            const range = req.headers.get("range") || "bytes=0-99";
            let start = 0;
            let end = total - 1;
            let m;
            if ((m = /^bytes=(\d+)-(\d+)$/.exec(range))) {
                start = Number(m[1]);
                end = Math.min(Number(m[2]), total - 1);
            } else if ((m = /^bytes=-(\d+)$/.exec(range))) {
                const suffix = Math.min(Number(m[1]), total);
                start = total - suffix;
                end = total - 1;
            }
            const stalledBody = new ReadableStream({
                start() {},
            });
            return Promise.resolve(
                withUrl(
                    new Response(stalledBody, {
                        status: 206,
                        headers: {
                            "content-length": String(end - start + 1),
                            "content-range": `bytes ${start}-${end}/${total}`,
                            etag: '"test-etag"',
                            "last-modified": "Sun, 01 Feb 2026 00:00:00 GMT",
                        },
                    }),
                    req.url,
                ),
            );
        };

        const setMode = (mode) => {
            s3Mode = mode;
            seenTimeouts.length = 0;
            abortedCount = 0;
        };
        const stats = () => ({ seenTimeouts: [...seenTimeouts], abortedCount });
        const restore = () => {
            if (savedFetch) {
                Object.defineProperty(g, "fetch", savedFetch);
            } else {
                delete g.fetch;
            }
            if (savedSetTimeout) {
                Object.defineProperty(g, "setTimeout", savedSetTimeout);
            } else {
                delete g.setTimeout;
            }
        };
        return { setMode, stats, restore };
        "#,
    );
    let harness = setup
        .call2(&js_sys::global(), &catalog.into(), &index_js)
        .unwrap();
    let set_mode: js_sys::Function = js_sys::Reflect::get(&harness, &"setMode".into())
        .unwrap()
        .into();
    let stats: js_sys::Function = js_sys::Reflect::get(&harness, &"stats".into())
        .unwrap()
        .into();
    let restore: js_sys::Function = js_sys::Reflect::get(&harness, &"restore".into())
        .unwrap()
        .into();
    let _guard = GlobalFetchGuard { restore };

    // 1. Hung S3 initial `fetch` (before headers).
    set_mode
        .call1(&js_sys::global(), &"hang-headers".into())
        .unwrap();
    let err = Client::new()
        .unwrap()
        .query(OvertureType::Building)
        .stream()
        .await
        .unwrap_err();
    let err_dbg = format!("{err:?}").to_lowercase();
    assert!(
        err_dbg.contains("timeout") || err_dbg.contains("timed out"),
        "expected timeout error, got {err:?}"
    );
    let snap = stats.call0(&js_sys::global()).unwrap();
    let delays: js_sys::Array = js_sys::Reflect::get(&snap, &"seenTimeouts".into())
        .unwrap()
        .into();
    let delay_vals: Vec<f64> = delays.iter().filter_map(|v| v.as_f64()).collect();
    assert!(
        delay_vals.contains(&30_000.0),
        "expected 30000ms S3 timeout in {delay_vals:?}"
    );
    let aborted = js_sys::Reflect::get(&snap, &"abortedCount".into())
        .unwrap()
        .as_f64()
        .unwrap_or(0.0);
    assert!(aborted >= 1.0, "expected S3 AbortSignal to fire");

    // 2. Stalled S3 206 response body (`ReadableStream` never closes or yields).
    set_mode
        .call1(&js_sys::global(), &"hang-body".into())
        .unwrap();
    let err = Client::new().unwrap().gers_lookup("a1").await.unwrap_err();
    let err_dbg = format!("{err:?}").to_lowercase();
    assert!(
        err_dbg.contains("timeout") || err_dbg.contains("timed out"),
        "expected timeout error on stalled body, got {err:?}"
    );
    let snap = stats.call0(&js_sys::global()).unwrap();
    let aborted = js_sys::Reflect::get(&snap, &"abortedCount".into())
        .unwrap()
        .as_f64()
        .unwrap_or(0.0);
    assert!(
        aborted >= 1.0,
        "expected S3 AbortSignal to fire on stalled body"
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
