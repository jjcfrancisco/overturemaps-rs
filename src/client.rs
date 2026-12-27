use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use tokio::sync::OnceCell;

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

type IndexCell = Arc<OnceCell<Arc<Vec<IndexEntry>>>>;

/// Client for Overture Maps data.
///
/// Cheap to clone. The STAC catalog and each release's file index are
/// downloaded once per client and shared by every clone.
#[derive(Clone)]
pub struct Client {
    pub(crate) inner: Arc<Inner>,
}

pub(crate) struct Inner {
    pub(crate) data: Arc<dyn ObjectStore>,
    stac: StacSource,
    pub(crate) concurrency: usize,
    catalog: OnceCell<Arc<Catalog>>,
    indexes: Mutex<HashMap<String, IndexCell>>,
}

impl fmt::Debug for Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Client")
            .field("data", &self.inner.data.to_string())
            .field("stac", &self.inner.stac)
            .field("concurrency", &self.inner.concurrency)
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

    pub(crate) async fn catalog(&self) -> Result<Arc<Catalog>> {
        self.inner
            .catalog
            .get_or_try_init(|| async {
                let bytes = self
                    .inner
                    .stac
                    .fetch("catalog.json")
                    .await?
                    .ok_or_else(|| Error::Stac("catalog.json not found".into()))?;
                Ok::<_, Error>(Arc::new(stac::parse_catalog(&bytes)?))
            })
            .await
            .cloned()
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
            Self::Http { client, base_url } => {
                let resp = client.get(format!("{base_url}/{key}")).send().await?;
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
}

impl fmt::Debug for ClientBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientBuilder")
            .field("data", &self.data.as_ref().map(|s| s.to_string()))
            .field("stac", &self.stac.as_ref().map(|s| s.to_string()))
            .field("concurrency", &self.concurrency)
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
    /// [`DEFAULT_STAC_URL`].
    pub fn stac_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.stac = Some(store);
        self
    }

    /// How many data files a query reads at once. Defaults to 4, minimum 1.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = Some(n.max(1));
        self
    }

    pub fn build(self) -> Result<Client> {
        let data = match self.data {
            Some(s) => s,
            None => Arc::new(
                AmazonS3Builder::new()
                    .with_bucket_name(DEFAULT_BUCKET)
                    .with_region(DEFAULT_REGION)
                    .with_skip_signature(true)
                    .build()?,
            ),
        };
        let stac = match self.stac {
            Some(s) => StacSource::Store(s),
            None => StacSource::Http {
                // The STAC host rejects requests without a User-Agent.
                client: reqwest::Client::builder()
                    .user_agent(concat!(
                        env!("CARGO_PKG_NAME"),
                        "-rs/",
                        env!("CARGO_PKG_VERSION")
                    ))
                    .build()?,
                base_url: DEFAULT_STAC_URL.to_string(),
            },
        };
        Ok(Client {
            inner: Arc::new(Inner {
                data,
                stac,
                concurrency: self.concurrency.unwrap_or(DEFAULT_CONCURRENCY),
                catalog: OnceCell::new(),
                indexes: Mutex::new(HashMap::new()),
            }),
        })
    }
}
