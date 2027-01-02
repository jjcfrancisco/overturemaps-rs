# overturemaps

Async Rust client for [Overture Maps](https://overturemaps.org) data.

It can:

- list releases and get the latest one
- stream the features of one type inside a bounding box or matching column filters as Arrow `RecordBatch`es
- count those features
- inspect matching Parquet files and Arrow schemas without reading data
- look up a feature by GERS ID in the registry

Output is Arrow only. Geometry stays as WKB, and the `geometry` field is tagged as `geoarrow.wkb` with `OGC:CRS84` metadata.

## Install

```toml
[dependencies]
overturemaps = "0.1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
futures = "0.3"
```

The crate re-exports `arrow` and `object_store`, so you don't need to match their versions yourself.

### Optional features

- `geo-types`: adds `BBox::try_from(rect)` for a [`geo_types::Rect`](https://docs.rs/geo-types/latest/geo_types/struct.Rect.html). The conversion goes through `BBox::new`, so NaN or infinite values are rejected.

```toml
overturemaps = { version = "0.1", features = ["geo-types"] }
```

Minimum supported Rust version: 1.88.

### WebAssembly (`wasm32-unknown-unknown`)

`overturemaps` compiles for `wasm32-unknown-unknown` for Rust Wasm apps in browsers or Web Workers and for Cloudflare `workers-rs`. On `wasm32`, you do not need `tokio` in your own dependencies:

```toml
[dependencies]
overturemaps = "0.1"
futures = "0.3"
```

STAC catalog fetches and S3 Parquet byte-range reads go through the host `fetch` API. On macOS, Apple's `/usr/bin/ar` cannot index Wasm object files from `zstd-sys`, so point Cargo at `llvm-ar` (for example `AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar`) when linking a `.wasm` binary.

## Examples

### Releases

```rust,no_run
use overturemaps::Client;

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let latest = client.latest_release().await?;
    let all = client.releases().await?;
    println!("latest {latest}, {} releases", all.len());
    Ok(())
}
```

### Stream features in a bounding box

```rust,no_run
use futures::TryStreamExt;
use overturemaps::{BBox, Client, OvertureType};

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?; // xmin, ymin, xmax, ymax

    let mut stream = client
        .query(OvertureType::Building)
        .bbox(bbox)
        .stream()
        .await?;
    println!("schema: {:?}", stream.schema());
    while let Some(batch) = stream.try_next().await? {
        println!("{} buildings", batch.num_rows());
    }
    Ok(())
}
```

Use `.columns(["id", "names.primary"])` to fetch only the columns or struct fields you need, skipping `geometry` and other unused columns. Use `.release("2026-12-16.0")` to query an older release. Leave out `.bbox(...)` to read every feature of the type, which is a lot of data for most types.

### Filter by column

Use `col(...)` with `.filter(...)` to prune row groups via Parquet statistics and filter rows before decoding remaining columns:

```rust,no_run
use futures::TryStreamExt;
use overturemaps::{BBox, Client, OvertureType, col};

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?;

    let batches: Vec<_> = client
        .query(OvertureType::Place)
        .bbox(bbox)
        .filter(col("basic_category").eq("coffee_shop"))
        .filter(col("confidence").gte(0.8))
        .columns(["id", "names.primary", "geometry"])
        .stream()
        .await?
        .try_collect()
        .await?;
    println!("{} batches", batches.len());
    Ok(())
}
```

Combine conditions with `.and(...)`, `.or(...)`, `!filter`, `.in_list(...)`, `.is_null()`, and `.is_not_null()`. For custom Arrow logic (such as inspecting list/map columns or custom string matching), pass the columns your closure needs to `.filter_fn(...)`:

```rust,no_run
use futures::TryStreamExt;
use overturemaps::arrow::array::{Array, AsArray, BooleanArray};
use overturemaps::{BBox, Client, OvertureType};

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?;

    let batches: Vec<_> = client
        .query(OvertureType::Place)
        .bbox(bbox)
        .filter_fn(["names.primary"], |batch| {
            let names = batch.column_by_name("names").unwrap().as_struct();
            let primary = names.column_by_name("primary").unwrap().as_string::<i32>();
            Ok(BooleanArray::from_iter((0..primary.len()).map(|i| {
                primary.is_valid(i).then(|| primary.value(i).contains("Coffee"))
            })))
        })
        .columns(["id", "names.primary"])
        .stream()
        .await?
        .try_collect()
        .await?;
    println!("{} batches", batches.len());
    Ok(())
}
```

### Count

```rust,no_run
use overturemaps::{BBox, Client, OvertureType};

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?;
    let n = client.query(OvertureType::Place).bbox(bbox).count().await?;
    println!("{n} places");
    Ok(())
}
```

### Query files and schema

To plug into DataFusion or a custom Parquet reader, inspect the matching files from the STAC index, the output Arrow schema, and the underlying `ObjectStore` without streaming feature rows:

```rust,no_run
use overturemaps::{BBox, Client, OvertureType};

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let bbox = BBox::new(-0.13, 51.50, -0.12, 51.51)?;
    let query = client.query(OvertureType::Building).bbox(bbox);

    let files = query.clone().files().await?;
    let schema = query.schema().await?;
    let store = client.data_store();
    println!("{} files, {} columns, store: {store}", files.len(), schema.fields().len());
    Ok(())
}
```

### GERS ID lookup

```rust,no_run
use overturemaps::Client;

#[tokio::main]
async fn main() -> overturemaps::Result<()> {
    let client = Client::new()?;
    let id = "1520b195-c18e-4123-b21d-6782b9f3cb2f";
    if let Some(record) = client.gers_lookup(id).await? {
        println!("{record:?}"); // version, first/last seen, bbox, data file path
    }
    if let Some(batch) = client.feature_by_id(id).await? {
        println!("{batch:?}"); // one row, same schema as a query
    }
    Ok(())
}
```

Both return `Ok(None)` when the ID isn't in the registry. `feature_by_id` also returns `None` when the feature was removed from the latest release.

For multiple IDs, use `client.gers_lookup_many(ids)` and `client.features_by_id(ids)` (or `client.features_from_records(records.values())`) to coalesce reads per registry shard and data file.

### Custom storage

By default data is read anonymously from the public `overturemaps-us-west-2` S3 bucket, and the STAC catalog from <https://stac.overturemaps.org>. You can pass any `object_store` store instead, for example a local mirror:

```rust,no_run
use std::sync::Arc;
use overturemaps::Client;
use overturemaps::object_store::local::LocalFileSystem;

fn main() -> overturemaps::Result<()> {
    let client = Client::builder()
        .data_store(Arc::new(LocalFileSystem::new_with_prefix("/data/overture")?))
        .concurrency(8)
        .build()?;
    println!("{client:?}");
    Ok(())
}
```

The data store root must match the bucket root, so keys look like `release/<release>/theme=<theme>/type=<type>/<file>.parquet` and `registry/<file>.parquet`. The STAC store root must hold `catalog.json` and `<release>/collections.parquet`.

## How queries work

A query reads the release's STAC index (`collections.parquet`), keeps the files of the requested type whose bbox overlaps the query, and reads only those. Inside each file it skips row groups using the `bbox` and filter column statistics, then evaluates `bbox`, `.filter(...)`, and `.filter_fn(...)` stages before decoding any remaining output columns. Boxes that only touch at an edge don't count as overlapping.

Files are read in parallel (4 at a time by default), so batches come back in no fixed order.

A GERS lookup finds the registry file from the manifest in `catalog.json`, then uses row-group and page statistics on `id` to read only the part of the file that can hold the ID.

## License

MIT
