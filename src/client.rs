use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;

use bytes::Bytes;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use tokio::sync::{Mutex as AsyncMutex, OnceCell};
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use web_time::Instant;

use crate::query::Query;
use crate::stac::{self, Catalog, IndexEntry};
use crate::{Error, OvertureType, Result};

/// Base URL of the Overture STAC catalog.
pub const DEFAULT_STAC_URL: &str = "https://stac.overturemaps.org";
/// Public S3 bucket that holds Overture releases and the GERS registry.
pub const DEFAULT_BUCKET: &str = "overturemaps-us-west-2";
/// Region of [`DEFAULT_BUCKET`].
pub const DEFAULT_REGION: &str = "us-west-2";

const DEFAULT_CONCURRENCY: usize = 4;
const USER_AGENT: &str = concat!(env!("CARGO_PKG_NAME"), "-rs/", env!("CARGO_PKG_VERSION"));
/// How long a downloaded STAC catalog is reused before it's fetched again.
pub const DEFAULT_CATALOG_TTL: Duration = Duration::from_secs(60 * 60);
/// Connect and read timeout for STAC requests over HTTP.
pub const DEFAULT_STAC_TIMEOUT: Duration = Duration::from_secs(30);

type IndexCell = Arc<OnceCell<Arc<Vec<IndexEntry>>>>;

/// Client for Overture Maps data.
///
/// Cheap to clone. Every clone shares the same caches. The STAC catalog is
/// cached for [`ClientBuilder::catalog_ttl`] (one hour by default), so a new
/// release shows up without restarting. Each release's file index is cached
/// for the client's lifetime, since a published release doesn't change.
#[derive(Clone)]
pub struct Client {
    pub(crate) inner: Arc<Inner>,
}

pub(crate) struct Inner {
    pub(crate) data: Arc<dyn ObjectStore>,
    stac: StacSource,
    pub(crate) concurrency: usize,
    catalog: AsyncMutex<Option<(Instant, Arc<Catalog>)>>,
    catalog_ttl: Duration,
    indexes: Mutex<HashMap<String, IndexCell>>,
}

impl fmt::Debug for Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Client")
            .field("data", &self.inner.data.to_string())
            .field("stac", &self.inner.stac)
            .field("concurrency", &self.inner.concurrency)
            .field("catalog_ttl", &self.inner.catalog_ttl)
            .finish()
    }
}

impl Client {
    /// A client that reads the public Overture bucket anonymously and the
    /// STAC catalog over HTTPS.
    pub fn new() -> Result<Self> {
        Self::builder().build()
    }

    /// A builder for a client with custom stores or settings.
    pub fn builder() -> ClientBuilder {
        ClientBuilder::default()
    }

    /// Every release listed in the STAC catalog, oldest first.
    pub async fn releases(&self) -> Result<Vec<String>> {
        Ok(self.catalog().await?.releases.clone())
    }

    /// The latest release listed in the STAC catalog.
    pub async fn latest_release(&self) -> Result<String> {
        Ok(self.catalog().await?.latest.clone())
    }

    /// Start a query for one type. See [`Query`].
    pub fn query(&self, overture_type: OvertureType) -> Query {
        Query::new(self.clone(), overture_type)
    }

    /// Drop the cached STAC catalog, so the next call fetches it again.
    pub async fn refresh(&self) {
        *self.inner.catalog.lock().await = None;
    }

    pub(crate) async fn catalog(&self) -> Result<Arc<Catalog>> {
        // Holding the lock across the fetch means concurrent callers share
        // one download.
        let mut cached = self.inner.catalog.lock().await;
        if let Some((fetched_at, catalog)) = &*cached
            && fetched_at.elapsed() < self.inner.catalog_ttl
        {
            return Ok(Arc::clone(catalog));
        }
        let bytes = self
            .inner
            .stac
            .fetch("catalog.json")
            .await?
            .ok_or_else(|| Error::Stac("catalog.json not found".into()))?;
        let catalog = Arc::new(stac::parse_catalog(&bytes)?);
        *cached = Some((Instant::now(), Arc::clone(&catalog)));
        Ok(catalog)
    }

    pub(crate) async fn index(&self, release: &str) -> Result<Arc<Vec<IndexEntry>>> {
        let valid = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_');
        if release.is_empty() || !release.chars().all(valid) {
            return Err(Error::ReleaseNotFound(release.to_string()));
        }
        let cell = {
            let mut map = self.inner.indexes.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(map.entry(release.to_string()).or_default())
        };
        cell.get_or_try_init(|| async {
            let bytes = self
                .inner
                .stac
                .fetch(&format!("{release}/collections.parquet"))
                .await?
                .ok_or_else(|| Error::ReleaseNotFound(release.to_string()))?;
            Ok(Arc::new(stac::parse_index(bytes)?))
        })
        .await
        .cloned()
    }
}

/// Where STAC files come from.
enum StacSource {
    /// Plain HTTPS from a base URL. The default host serves JSON compressed
    /// and without `Content-Length`, which object_store's HTTP store rejects,
    /// so this uses reqwest directly.
    Http {
        client: reqwest::Client,
        base_url: String,
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        timeout: Duration,
    },
    /// A caller-supplied store, such as a mirror or a test fixture.
    Store(Arc<dyn ObjectStore>),
}

impl fmt::Debug for StacSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http { base_url, .. } => write!(f, "Http({base_url})"),
            Self::Store(store) => write!(f, "Store({store})"),
        }
    }
}

impl StacSource {
    /// Fetch a whole file, relative to the STAC root. `None` if it doesn't exist.
    async fn fetch(&self, key: &str) -> Result<Option<Bytes>> {
        match self {
            Self::Http {
                client,
                base_url,
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                timeout,
            } => {
                let req = client.get(format!("{base_url}/{key}"));
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                let req = req.timeout((*timeout).min(Duration::from_millis(i32::MAX as u64)));
                let resp = req.send().await?;
                if resp.status() == reqwest::StatusCode::NOT_FOUND {
                    return Ok(None);
                }
                Ok(Some(resp.error_for_status()?.bytes().await?))
            }
            Self::Store(store) => {
                let Ok(path) = Path::parse(key) else {
                    return Ok(None);
                };
                match store.get(&path).await {
                    Ok(r) => Ok(Some(r.bytes().await?)),
                    Err(object_store::Error::NotFound { .. }) => Ok(None),
                    Err(e) => Err(e.into()),
                }
            }
        }
    }
}

/// Builder for [`Client`].
#[derive(Default)]
pub struct ClientBuilder {
    data: Option<Arc<dyn ObjectStore>>,
    stac: Option<Arc<dyn ObjectStore>>,
    concurrency: Option<usize>,
    catalog_ttl: Option<Duration>,
    stac_url: Option<String>,
    stac_timeout: Option<Duration>,
}

impl fmt::Debug for ClientBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientBuilder")
            .field("data", &self.data.as_ref().map(|s| s.to_string()))
            .field("stac", &self.stac.as_ref().map(|s| s.to_string()))
            .field("concurrency", &self.concurrency)
            .field("catalog_ttl", &self.catalog_ttl)
            .field("stac_url", &self.stac_url)
            .field("stac_timeout", &self.stac_timeout)
            .finish()
    }
}

impl ClientBuilder {
    /// Store for release data and the GERS registry. Its root must match the
    /// bucket root, so keys look like `release/<release>/theme=<theme>/type=<type>/<file>`
    /// and `registry/<file>`. Defaults to anonymous access to [`DEFAULT_BUCKET`].
    pub fn data_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.data = Some(store);
        self
    }

    /// Store for the STAC catalog. Its root must hold `catalog.json` and
    /// `<release>/collections.parquet`. Defaults to plain HTTPS requests to
    /// [`DEFAULT_STAC_URL`]. When set, [`Self::stac_url`] and
    /// [`Self::stac_timeout`] are ignored.
    pub fn stac_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.stac = Some(store);
        self
    }

    /// Base URL of the STAC catalog over HTTP(S). Defaults to [`DEFAULT_STAC_URL`].
    pub fn stac_url(mut self, url: impl Into<String>) -> Self {
        self.stac_url = Some(url.into().trim_end_matches('/').to_string());
        self
    }

    /// Timeout for connecting to the STAC host and for each read of the
    /// response, so a stalled response fails instead of hanging. A slow but
    /// steady download is not cut off. On `wasm32`, applies to the whole
    /// request. Defaults to [`DEFAULT_STAC_TIMEOUT`].
    pub fn stac_timeout(mut self, timeout: Duration) -> Self {
        self.stac_timeout = Some(timeout);
        self
    }

    /// How many data files a query reads at once. Defaults to 4, minimum 1.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = Some(n.max(1));
        self
    }

    /// How long to reuse the STAC catalog before fetching it again. Defaults
    /// to [`DEFAULT_CATALOG_TTL`]. Use [`Duration::ZERO`] to fetch it on every call.
    pub fn catalog_ttl(mut self, ttl: Duration) -> Self {
        self.catalog_ttl = Some(ttl);
        self
    }

    pub fn build(self) -> Result<Client> {
        let data = match self.data {
            Some(s) => s,
            None => default_data_store()?,
        };
        let timeout = self.stac_timeout.unwrap_or(DEFAULT_STAC_TIMEOUT);
        let stac = match self.stac {
            Some(s) => StacSource::Store(s),
            None => {
                let base_url = self
                    .stac_url
                    .unwrap_or_else(|| DEFAULT_STAC_URL.to_string());
                default_stac_http(base_url, timeout)?
            }
        };
        Ok(Client {
            inner: Arc::new(Inner {
                data,
                stac,
                concurrency: self.concurrency.unwrap_or(DEFAULT_CONCURRENCY),
                catalog: AsyncMutex::new(None),
                catalog_ttl: self.catalog_ttl.unwrap_or(DEFAULT_CATALOG_TTL),
                indexes: Mutex::new(HashMap::new()),
            }),
        })
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn default_data_store() -> Result<Arc<dyn ObjectStore>> {
    Ok(Arc::new(
        AmazonS3Builder::new()
            .with_bucket_name(DEFAULT_BUCKET)
            .with_region(DEFAULT_REGION)
            .with_skip_signature(true)
            .build()?,
    ))
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn default_stac_http(base_url: String, timeout: Duration) -> Result<StacSource> {
    // The STAC host rejects requests without a User-Agent.
    let client = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(timeout)
        .read_timeout(timeout)
        .build()?;
    Ok(StacSource::Http { client, base_url })
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[derive(Debug)]
struct WasmHttpConnector {
    client: reqwest::Client,
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
impl object_store::client::HttpConnector for WasmHttpConnector {
    fn connect(
        &self,
        _options: &object_store::ClientOptions,
    ) -> object_store::Result<object_store::client::HttpClient> {
        Ok(object_store::client::HttpClient::new(self.client.clone()))
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn is_browser_runtime() -> bool {
    let global = js_sys::global();
    // Cloudflare Workers also exposes `WorkerGlobalScope`, so check its
    // `navigator.userAgent` before treating a worker global as a browser.
    let ua = js_sys::Reflect::get(&global, &"navigator".into())
        .ok()
        .filter(|v| !v.is_null() && !v.is_undefined())
        .and_then(|nav| js_sys::Reflect::get(&nav, &"userAgent".into()).ok())
        .and_then(|v| v.as_string());
    if ua.as_deref() == Some("Cloudflare-Workers") {
        return false;
    }
    let has_prop =
        |name: &str| js_sys::Reflect::get(&global, &name.into()).is_ok_and(|v| !v.is_undefined());
    has_prop("document") || has_prop("WorkerGlobalScope")
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn wasm_http_client() -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder();
    // Browsers send their own User-Agent and preflight custom ones with
    // OPTIONS, which the STAC host rejects with 403. Non-browser Wasm
    // runtimes such as Cloudflare Workers send no User-Agent by default,
    // which the STAC host also rejects with 403.
    if !is_browser_runtime() {
        builder = builder.user_agent(USER_AGENT);
    }
    Ok(builder.build()?)
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn default_data_store() -> Result<Arc<dyn ObjectStore>> {
    let client = wasm_http_client()?;
    Ok(Arc::new(
        AmazonS3Builder::new()
            .with_bucket_name(DEFAULT_BUCKET)
            .with_region(DEFAULT_REGION)
            .with_skip_signature(true)
            // object_store's retry loop calls `tokio::time::sleep`, which
            // panics on wasm32 when no Tokio timer reactor is running.
            .with_retry(object_store::RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
            .with_http_connector(WasmHttpConnector { client })
            .build()?,
    ))
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn default_stac_http(base_url: String, timeout: Duration) -> Result<StacSource> {
    Ok(StacSource::Http {
        client: wasm_http_client()?,
        base_url,
        timeout,
    })
}
