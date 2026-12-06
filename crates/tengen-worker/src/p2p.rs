//! Built-in LAN / same-account P2P blob cache sharing & adaptive leader-fetch.
//!
//! All Tengen artifacts are content-addressed by SHA-256 and verified against the Hub-signed
//! lease digest on every download, so a LAN peer cannot forge or corrupt any artifact.
//!
//! In addition to passive cache sharing (`HEAD/GET /blobs/<sha256>`), same-account LAN peers
//! coordinate origin downloads without an external proxy:
//! - Each node tracks its observed R2 origin download throughput (EWMA) and failure state,
//!   exposing them on `GET /p2p/status`.
//! - When no peer already holds a blob (and no explicit `--blob-mirror` served it), peers
//!   independently run deterministic Rendezvous election over the top healthy speed band
//!   (within 60% of the fastest healthy peer, plus optimistic cold-start exploration).
//! - Followers delegate the singleflight origin fetch (`POST /fetch/<sha256>`) to the elected
//!   leader using an account-scoped header and strict R2 allowlist; the leader coalesces all
//!   local and remote waiters onto one upstream download via an in-process `watch` channel.
//! - Any stale-view delegation cycle breaks immediately with `409 Conflict`, and any error
//!   transparently falls back to direct R2 download.

use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket as StdUdpSocket};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};
use tengen_protocol::AccountPeer;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream, UdpSocket};
use tokio::sync::watch;

pub const DEFAULT_UDP_DISCOVERY_PORT: u16 = 41777;
const PEER_PROBE_TIMEOUT: Duration = Duration::from_millis(450);
const UDP_PROBE_WAIT: Duration = Duration::from_millis(180);
const PEER_STALL_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_HTTP_REQ_BYTES: usize = 4096;

const PEER_STATUS_TTL: Duration = Duration::from_secs(15);
const EGRESS_FAILURE_COOLDOWN: Duration = Duration::from_secs(120);
const MIN_EWMA_SAMPLE_BYTES: u64 = 64 * 1024;
const TOP_SPEED_BAND_PCT: u64 = 60;
const MAX_LEADER_ATTEMPTS: usize = 2;
const LEADER_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const MIRROR_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

const PEER_SCOPE_HEADER: &str = "x-tengen-peer-scope";

const MAX_PROXY_BODY_BYTES: usize = 8192;
const MAX_PROXY_BLOB_BYTES: u64 = 4 << 30;
const MAX_PROXY_CONNECTIONS: usize = 64;
const MAX_PROXY_UPSTREAM_FETCHES: usize = 8;
const MAX_P2P_UPSTREAM_FETCHES: usize = 4;
const STATUS_PROBE_BATCH_SIZE: usize = 12;
const MIN_LAN_BYTES_PER_SEC: u64 = 256 * 1024;
const MIN_UPSTREAM_BYTES_PER_SEC: u64 = 128 * 1024;

fn upstream_fetch_budget(size_bytes: u64) -> Duration {
    Duration::from_secs(
        (size_bytes / MIN_UPSTREAM_BYTES_PER_SEC)
            .saturating_add(60)
            .max(60),
    )
}

#[derive(Clone, Debug)]
pub struct P2pOptions {
    pub enabled: bool,
    pub listen_port: u16,
    pub advertise_addrs: Vec<String>,
    pub static_peers: Vec<String>,
    pub udp_discovery_port: u16,
    /// Additional origin hosts allowed on this node's `/fetch/<sha256>` endpoint
    /// beyond built-in `*.r2.cloudflarestorage.com` and the configured HTTPS Hub host.
    pub fetch_allow_hosts: Vec<String>,
}

impl Default for P2pOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            listen_port: 0,
            advertise_addrs: Vec::new(),
            static_peers: Vec::new(),
            udp_discovery_port: DEFAULT_UDP_DISCOVERY_PORT,
            fetch_allow_hosts: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InflightOutcome {
    Pending,
    Ready,
    Failed,
    TimedOut,
}

#[derive(Clone)]
enum LocalFetchState {
    FetchingFromOrigin(watch::Receiver<InflightOutcome>),
    DelegatingToPeer,
}

struct InflightRegistry {
    map: Mutex<HashMap<String, LocalFetchState>>,
}

impl InflightRegistry {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
    }

    fn remove(&self, sha: &str) {
        if let Ok(mut guard) = self.map.lock() {
            guard.remove(sha);
        }
    }

    /// Try to register an origin fetch for `sha`.
    /// Returns `Ok(tx)` if we are the leader starting a new singleflight entry,
    /// `Err(Some(rx))` if an origin fetch is already running on this node, or
    /// `Err(None)` if this node is currently delegating `sha` to a remote peer.
    fn try_begin_origin(
        &self,
        sha: &str,
    ) -> Result<watch::Sender<InflightOutcome>, Option<watch::Receiver<InflightOutcome>>> {
        let mut guard = self.map.lock().expect("inflight mutex");
        match guard.get(sha) {
            Some(LocalFetchState::FetchingFromOrigin(rx)) => Err(Some(rx.clone())),
            Some(LocalFetchState::DelegatingToPeer) => Err(None),
            None => {
                let (tx, rx) = watch::channel(InflightOutcome::Pending);
                guard.insert(sha.to_string(), LocalFetchState::FetchingFromOrigin(rx));
                Ok(tx)
            }
        }
    }

    /// Mark `sha` as delegating to a remote peer so any reverse `/fetch` call immediately
    /// breaks a stale-view cycle with `409 Conflict`.
    fn try_begin_delegate(&self, sha: &str) -> bool {
        let mut guard = self.map.lock().expect("inflight mutex");
        if guard.contains_key(sha) {
            return false;
        }
        guard.insert(sha.to_string(), LocalFetchState::DelegatingToPeer);
        true
    }
}

/// RAII handle for a local origin fetch registered in `InflightRegistry`.
/// Always clears the registry entry and wakes waiters on drop.
pub struct OriginFetchGuard {
    registry: Arc<InflightRegistry>,
    sha: String,
    tx: Option<watch::Sender<InflightOutcome>>,
}

impl OriginFetchGuard {
    pub fn complete_ok(mut self) {
        self.registry.remove(&self.sha);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(InflightOutcome::Ready);
        }
    }

    pub fn complete_failed(mut self, timed_out: bool) {
        self.registry.remove(&self.sha);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(if timed_out {
                InflightOutcome::TimedOut
            } else {
                InflightOutcome::Failed
            });
        }
    }
}

impl Drop for OriginFetchGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            self.registry.remove(&self.sha);
            let _ = tx.send(InflightOutcome::Failed);
        }
    }
}

struct DelegateGuard {
    registry: Arc<InflightRegistry>,
    sha: String,
}

impl Drop for DelegateGuard {
    fn drop(&mut self) {
        self.registry.remove(&self.sha);
    }
}

pub(crate) enum OriginFetchRegistration {
    /// Caller owns the origin download and must call `complete_ok` after caching the blob.
    Owner(OriginFetchGuard),
    /// Another task (e.g. an incoming P2P `/fetch`) is already downloading this blob from R2;
    /// caller can wait for it and then read from local cache.
    Joined(watch::Receiver<InflightOutcome>),
}

pub(crate) async fn wait_for_origin_fetch(
    rx: watch::Receiver<InflightOutcome>,
    budget: Duration,
) -> bool {
    wait_for_inflight_outcome(rx, budget).await == InflightOutcome::Ready
}

#[derive(Clone, Debug, Default)]
struct EgressStats {
    ewma_bps: u64,
    consecutive_failures: u32,
    last_failure_at: Option<Instant>,
}

impl EgressStats {
    fn record_success(&mut self, bytes: u64, elapsed: Duration) {
        self.consecutive_failures = 0;
        self.last_failure_at = None;
        if bytes < MIN_EWMA_SAMPLE_BYTES {
            return;
        }
        let elapsed_ms = elapsed.as_millis().max(1) as u64;
        let sample_bps = bytes.saturating_mul(1000) / elapsed_ms;
        if sample_bps == 0 {
            return;
        }
        if self.ewma_bps == 0 {
            self.ewma_bps = sample_bps;
        } else {
            self.ewma_bps = (self.ewma_bps.saturating_mul(7) + sample_bps.saturating_mul(3)) / 10;
        }
    }

    fn record_failure(&mut self) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.last_failure_at = Some(Instant::now());
    }

    fn snapshot(&self) -> (u64, u32) {
        let failures = match self.last_failure_at {
            Some(at) if at.elapsed() >= EGRESS_FAILURE_COOLDOWN => 0,
            _ => self.consecutive_failures,
        };
        (self.ewma_bps, failures)
    }
}

#[derive(Clone, Debug)]
struct CachedPeerStatus {
    reachable: bool,
    can_fetch: bool,
    canonical_id: String,
    ewma_bps: u64,
    consecutive_failures: u32,
    updated_at: Instant,
}

#[derive(Serialize, Deserialize, Debug)]
struct PeerStatusPayload {
    version: u32,
    can_fetch: bool,
    #[serde(default)]
    primary_addr: String,
    ewma_bps: u64,
    consecutive_failures: u32,
}

#[derive(Clone, Debug)]
struct CandidateScore {
    canonical_id: String,
    dial_addr: String,
    is_self: bool,
    ewma_bps: u64,
    consecutive_failures: u32,
}

#[derive(Clone)]
struct FetchServerState {
    cache_dir: PathBuf,
    primary_addr: String,
    upstream: Client,
    allow_hosts: Arc<RwLock<Vec<String>>>,
    expected_scope: Arc<RwLock<Option<String>>>,
    require_scope: bool,
    upstream_sem: Arc<tokio::sync::Semaphore>,
    inflight: Arc<InflightRegistry>,
    egress: Arc<RwLock<EgressStats>>,
}

pub struct P2pNode {
    cache_dir: PathBuf,
    http_port: u16,
    advertise_addrs: Vec<String>,
    static_peers: Vec<String>,
    hub_peers: RwLock<Vec<String>>,
    discovered_peers: RwLock<Vec<String>>,
    peer_statuses: RwLock<HashMap<String, CachedPeerStatus>>,
    account_scope: Arc<RwLock<Option<String>>>,
    fetch_allow_hosts: Arc<RwLock<Vec<String>>>,
    inflight: Arc<InflightRegistry>,
    egress: Arc<RwLock<EgressStats>>,
    udp_discovery_port: u16,
    peer_client: Client,
    tasks: RwLock<Vec<tokio::task::JoinHandle<()>>>,
}

static ACTIVE: OnceLock<RwLock<Option<Arc<P2pNode>>>> = OnceLock::new();
static BLOB_MIRROR: OnceLock<RwLock<Option<String>>> = OnceLock::new();

pub fn set_active(node: Option<Arc<P2pNode>>) {
    let cell = ACTIVE.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = cell.write() {
        *guard = node;
    }
}

pub fn active() -> Option<Arc<P2pNode>> {
    ACTIVE
        .get()
        .and_then(|cell| cell.read().ok().and_then(|g| g.clone()))
}

pub fn set_blob_mirror(mirror: Option<String>) {
    let cleaned = mirror
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"));
    let cell = BLOB_MIRROR.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = cell.write() {
        *guard = cleaned;
    }
}

pub fn blob_mirror() -> Option<String> {
    BLOB_MIRROR
        .get()
        .and_then(|cell| cell.read().ok().and_then(|g| g.clone()))
}

fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn derive_account_scope(hub_url: &str, owner_user_id: &str) -> String {
    let normalized_hub = hub_url.trim().trim_end_matches('/').to_ascii_lowercase();
    let mut hasher = Sha256::new();
    hasher.update(b"tengen-p2p-scope-v1|");
    hasher.update(normalized_hub.as_bytes());
    hasher.update(b"|");
    hasher.update(owner_user_id.trim().as_bytes());
    hex::encode(hasher.finalize())
}

fn rendezvous_score(blob_sha: &str, peer_addr: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(blob_sha.as_bytes());
    hasher.update(b":");
    hasher.update(peer_addr.as_bytes());
    hasher.finalize().into()
}

/// Deterministically rank `candidates` for downloading `blob_sha`:
/// 1. Top band: healthy candidates whose EWMA is either unmeasured (`0`, optimistic
///    cold-start exploration) or within `TOP_SPEED_BAND_PCT` (60%) of the fastest
///    healthy peer. Ordered by Rendezvous hash so all peers agree on the same leader
///    and spread load across equally fast peers.
/// 2. Slower healthy peers: ordered by `ewma_bps` descending, tie-broken by Rendezvous hash.
/// 3. Degraded peers (`consecutive_failures > 0`): ordered by fewest failures, then speed,
///    then Rendezvous hash.
fn rank_fetch_candidates(blob_sha: &str, candidates: &[CandidateScore]) -> Vec<CandidateScore> {
    let max_healthy_bps = candidates
        .iter()
        .filter(|c| c.consecutive_failures == 0 && c.ewma_bps > 0)
        .map(|c| c.ewma_bps)
        .max()
        .unwrap_or(0);

    let mut ranked = candidates.to_vec();
    ranked.sort_by(|a, b| {
        let band = |c: &CandidateScore| -> u8 {
            if c.consecutive_failures > 0 {
                0
            } else if c.ewma_bps == 0
                || max_healthy_bps == 0
                || c.ewma_bps.saturating_mul(100)
                    >= max_healthy_bps.saturating_mul(TOP_SPEED_BAND_PCT)
            {
                2
            } else {
                1
            }
        };
        let ba = band(a);
        let bb = band(b);
        bb.cmp(&ba)
            .then_with(|| match ba {
                2 => rendezvous_score(blob_sha, &b.canonical_id)
                    .cmp(&rendezvous_score(blob_sha, &a.canonical_id)),
                1 => b.ewma_bps.cmp(&a.ewma_bps).then_with(|| {
                    rendezvous_score(blob_sha, &b.canonical_id)
                        .cmp(&rendezvous_score(blob_sha, &a.canonical_id))
                }),
                _ => a
                    .consecutive_failures
                    .cmp(&b.consecutive_failures)
                    .then_with(|| b.ewma_bps.cmp(&a.ewma_bps))
                    .then_with(|| {
                        rendezvous_score(blob_sha, &b.canonical_id)
                            .cmp(&rendezvous_score(blob_sha, &a.canonical_id))
                    }),
            })
            .then_with(|| a.canonical_id.cmp(&b.canonical_id))
    });
    ranked
}

fn blob_path(cache_dir: &Path, sha256: &str) -> PathBuf {
    let clean = sha256.trim().to_ascii_lowercase();
    let prefix = clean.get(0..2).unwrap_or("00");
    cache_dir.join("shared_blobs").join(prefix).join(clean)
}

/// Discover non-loopback local IPv4 addresses without external crates by inspecting
/// OS routing (UDP connect trick) plus any explicitly configured advertise addresses.
fn detect_local_ipv4s() -> Vec<Ipv4Addr> {
    let mut ips = Vec::new();
    for probe in ["1.1.1.1:80", "192.168.1.1:80", "10.0.0.1:80", "100.100.100.100:80"] {
        if let Ok(sock) = StdUdpSocket::bind("0.0.0.0:0") {
            if sock.connect(probe).is_ok() {
                if let Ok(SocketAddr::V4(v4)) = sock.local_addr() {
                    let ip = *v4.ip();
                    if !ip.is_loopback() && !ip.is_unspecified() && !ips.contains(&ip) {
                        ips.push(ip);
                    }
                }
            }
        }
    }
    ips
}

fn normalize_peer_addr(raw: &str) -> Option<String> {
    let addr = raw.trim();
    if addr.is_empty()
        || addr.len() > 96
        || addr.contains("://")
        || addr.contains('/')
        || addr.chars().any(char::is_whitespace)
    {
        return None;
    }
    let (_, port_str) = addr.rsplit_once(':')?;
    let port: u16 = port_str.parse().ok()?;
    if port == 0 {
        return None;
    }
    Some(addr.to_string())
}

impl P2pNode {
    /// Start the local HTTP blob & leader-fetch server and best-effort UDP LAN responder.
    pub async fn start(cache_dir: PathBuf, opts: P2pOptions) -> Option<Arc<Self>> {
        if !opts.enabled {
            return None;
        }
        let bind_addr = SocketAddr::from(([0, 0, 0, 0], opts.listen_port));
        let listener = match TcpListener::bind(bind_addr).await {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!(port = opts.listen_port, error = %e, "Failed to start LAN P2P blob server; P2P disabled");
                return None;
            }
        };
        let http_port = listener.local_addr().ok()?.port();

        let mut advertise_addrs: Vec<String> = opts
            .advertise_addrs
            .iter()
            .filter_map(|s| normalize_peer_addr(s))
            .collect();
        if advertise_addrs.is_empty() {
            for ip in detect_local_ipv4s() {
                advertise_addrs.push(format!("{ip}:{http_port}"));
            }
        }
        advertise_addrs.sort();
        advertise_addrs.dedup();

        let static_peers: Vec<String> = opts
            .static_peers
            .iter()
            .filter_map(|s| normalize_peer_addr(s))
            .collect();

        // Critical: LAN / Tailscale peers must bypass any system HTTP proxy and never follow redirects.
        let peer_client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(PEER_PROBE_TIMEOUT)
            .build()
            .ok()?;

        let upstream = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(15))
            .build()
            .ok()?;

        let account_scope = Arc::new(RwLock::new(None));
        let fetch_allow_hosts = Arc::new(RwLock::new(opts.fetch_allow_hosts));
        let inflight = Arc::new(InflightRegistry::new());
        let egress = Arc::new(RwLock::new(EgressStats::default()));

        let primary_addr = advertise_addrs
            .first()
            .cloned()
            .unwrap_or_else(|| format!("127.0.0.1:{http_port}"));

        let server_state = FetchServerState {
            cache_dir: cache_dir.clone(),
            primary_addr,
            upstream,
            allow_hosts: Arc::clone(&fetch_allow_hosts),
            expected_scope: Arc::clone(&account_scope),
            require_scope: true,
            upstream_sem: Arc::new(tokio::sync::Semaphore::new(MAX_P2P_UPSTREAM_FETCHES)),
            inflight: Arc::clone(&inflight),
            egress: Arc::clone(&egress),
        };

        let node = Arc::new(Self {
            cache_dir,
            http_port,
            advertise_addrs,
            static_peers,
            hub_peers: RwLock::new(Vec::new()),
            discovered_peers: RwLock::new(Vec::new()),
            peer_statuses: RwLock::new(HashMap::new()),
            account_scope,
            fetch_allow_hosts,
            inflight,
            egress,
            udp_discovery_port: opts.udp_discovery_port,
            peer_client,
            tasks: RwLock::new(Vec::new()),
        });

        let mut handles = Vec::new();
        {
            handles.push(tokio::spawn(async move {
                serve_fetch_http(listener, server_state).await;
            }));
        }
        {
            let prune_dir = node.cache_dir.clone();
            handles.push(tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_secs(300));
                tick.tick().await;
                loop {
                    tick.tick().await;
                    let dir = prune_dir.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        crate::cache::prune_cache(&dir, crate::cache::CACHE_MAX_BYTES)
                    })
                    .await;
                }
            }));
        }
        if opts.udp_discovery_port > 0 {
            let udp_cache = node.cache_dir.clone();
            let udp_port = opts.udp_discovery_port;
            let tcp_port = node.http_port;
            handles.push(tokio::spawn(async move {
                serve_udp_discovery(udp_port, tcp_port, udp_cache).await;
            }));
        }
        if let Ok(mut guard) = node.tasks.write() {
            *guard = handles;
        }

        tracing::info!(
            port = node.http_port,
            advertise = ?node.advertise_addrs,
            static_peers = ?node.static_peers,
            "LAN P2P blob cache server listening"
        );
        Some(node)
    }

    /// Bind this P2P node to the authenticated Hub + account identity so same-account LAN peers
    /// can coordinate singleflight leader-fetches (and allow the HTTPS Hub host if blobs fall
    /// back from direct R2 to Hub proxy URLs).
    pub fn configure_account_scope(&self, hub_url: &str, owner_user_id: &str) {
        if owner_user_id.trim().is_empty() {
            return;
        }
        let scope = derive_account_scope(hub_url, owner_user_id);
        if let Ok(mut guard) = self.account_scope.write() {
            *guard = Some(scope);
        }
        if let Ok(parsed) = reqwest::Url::parse(hub_url) {
            if parsed.scheme() == "https" {
                if let Some(host) = parsed.host_str() {
                    let entry = match parsed.port_or_known_default() {
                        Some(p) => format!("{}:{p}", host.to_ascii_lowercase()),
                        None => host.to_ascii_lowercase(),
                    };
                    if let Ok(mut guard) = self.fetch_allow_hosts.write() {
                        if !guard.iter().any(|h| h.eq_ignore_ascii_case(&entry)) {
                            guard.push(entry);
                        }
                    }
                }
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn http_port(&self) -> u16 {
        self.http_port
    }

    pub fn advertise_addrs(&self) -> Vec<String> {
        self.advertise_addrs.clone()
    }

    fn primary_self_addr(&self) -> String {
        self.advertise_addrs
            .first()
            .cloned()
            .unwrap_or_else(|| format!("127.0.0.1:{}", self.http_port))
    }

    pub fn record_origin_success(&self, bytes: u64, elapsed: Duration) {
        if let Ok(mut guard) = self.egress.write() {
            guard.record_success(bytes, elapsed);
        }
    }

    pub fn record_origin_failure(&self) {
        if let Ok(mut guard) = self.egress.write() {
            guard.record_failure();
        }
    }

    pub(crate) fn begin_origin_fetch(&self, expected_sha256: &str) -> OriginFetchRegistration {
        let sha = expected_sha256.trim().to_ascii_lowercase();
        match self.inflight.try_begin_origin(&sha) {
            Ok(tx) => OriginFetchRegistration::Owner(OriginFetchGuard {
                registry: Arc::clone(&self.inflight),
                sha,
                tx: Some(tx),
            }),
            Err(Some(rx)) => OriginFetchRegistration::Joined(rx),
            Err(None) => {
                // Defensive: replace any stale delegation marker if we fell through to direct R2.
                self.inflight.remove(&sha);
                match self.inflight.try_begin_origin(&sha) {
                    Ok(tx) => OriginFetchRegistration::Owner(OriginFetchGuard {
                        registry: Arc::clone(&self.inflight),
                        sha,
                        tx: Some(tx),
                    }),
                    Err(Some(rx)) => OriginFetchRegistration::Joined(rx),
                    Err(None) => {
                        let (tx, _) = watch::channel(InflightOutcome::Pending);
                        OriginFetchRegistration::Owner(OriginFetchGuard {
                            registry: Arc::clone(&self.inflight),
                            sha,
                            tx: Some(tx),
                        })
                    }
                }
            }
        }
    }

    pub fn update_hub_peers(&self, peers: &[AccountPeer]) {
        let mut addrs = Vec::new();
        for peer in peers {
            for raw in &peer.addrs {
                if let Some(a) = normalize_peer_addr(raw) {
                    if !self.is_self_addr(&a) && !addrs.contains(&a) {
                        addrs.push(a);
                    }
                }
            }
        }
        if let Ok(mut guard) = self.hub_peers.write() {
            *guard = addrs;
        }
    }

    fn is_self_addr(&self, addr: &str) -> bool {
        if self.advertise_addrs.iter().any(|a| a == addr) {
            return true;
        }
        if let Ok(sa) = addr.parse::<SocketAddr>() {
            if sa.ip().is_loopback() && sa.port() == self.http_port {
                return true;
            }
        }
        false
    }

    fn remember_discovered(&self, addr: String) {
        if self.is_self_addr(&addr) {
            return;
        }
        if let Ok(mut guard) = self.discovered_peers.write() {
            if !guard.contains(&addr) {
                if guard.len() >= 32 {
                    guard.remove(0);
                }
                guard.push(addr);
            }
        }
    }

    /// Trusted peers eligible for active leader-fetch delegation (never unauthenticated UDP peers).
    fn trusted_peers(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut push_unique = |a: &str| {
            if !self.is_self_addr(a) && seen.insert(a.to_string()) {
                out.push(a.to_string());
            }
        };
        for a in &self.static_peers {
            push_unique(a);
        }
        if let Ok(guard) = self.hub_peers.read() {
            for a in guard.iter() {
                push_unique(a);
            }
        }
        out
    }

    fn candidate_peers(&self) -> Vec<String> {
        let mut out = self.trusted_peers();
        let mut seen: HashSet<String> = out.iter().cloned().collect();
        if let Ok(guard) = self.discovered_peers.read() {
            for a in guard.iter() {
                if !self.is_self_addr(a) && seen.insert(a.clone()) {
                    out.push(a.clone());
                }
            }
        }
        out
    }

    /// Try to fetch an already-cached verified `.zst` blob matching `expected_sha256` and
    /// `expected_size` from any reachable LAN / same-account peer. Returns `None` on miss.
    pub async fn try_fetch_blob(
        &self,
        expected_sha256: &str,
        expected_size: u64,
        tmp_path: &Path,
        allow_udp_probe: bool,
    ) -> Option<(String, u64)> {
        let sha = expected_sha256.trim().to_ascii_lowercase();
        if !is_valid_sha256(&sha) {
            return None;
        }

        let mut peers = self.candidate_peers();
        if allow_udp_probe && self.udp_discovery_port > 0 {
            if let Some(udp_hit) = self.udp_probe_blob(&sha).await {
                if !self.is_self_addr(&udp_hit) {
                    self.remember_discovered(udp_hit.clone());
                    if !peers.contains(&udp_hit) {
                        peers.push(udp_hit);
                    }
                }
            }
        }
        if peers.is_empty() {
            return None;
        }

        // Probe peers in batches with a tight HEAD timeout; stream from the first hit.
        let mut winner: Option<String> = None;
        for batch in peers.chunks(STATUS_PROBE_BATCH_SIZE) {
            let mut probe_set = tokio::task::JoinSet::new();
            for peer in batch {
                let peer = peer.clone();
                let client = self.peer_client.clone();
                let sha_c = sha.clone();
                probe_set.spawn(async move {
                    let url = format!("http://{peer}/blobs/{sha_c}");
                    let resp = tokio::time::timeout(PEER_PROBE_TIMEOUT, client.head(&url).send())
                        .await
                        .ok()?
                        .ok()?;
                    if !resp.status().is_success() {
                        return None;
                    }
                    let cl = resp
                        .headers()
                        .get(reqwest::header::CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())?;
                    if cl != expected_size {
                        return None;
                    }
                    Some(peer)
                });
            }
            while let Some(res) = probe_set.join_next().await {
                if let Ok(Some(peer)) = res {
                    winner = Some(peer);
                    probe_set.abort_all();
                    break;
                }
            }
            if winner.is_some() {
                break;
            }
        }
        let peer = winner?;

        let url = format!("http://{peer}/blobs/{sha}");
        match download_from_peer(&self.peer_client, &url, tmp_path, &sha, expected_size).await {
            Ok((got_sha, size)) => {
                crate::telemetry::bytes("p2p_hit_bytes", size);
                tracing::info!(peer = %peer, sha256 = %&sha[..12], size_bytes = size, "Fetched artifact from LAN P2P peer");
                Some((got_sha, size))
            }
            Err(e) => {
                let _ = tokio::fs::remove_file(tmp_path).await;
                tracing::debug!(peer = %peer, error = %e, "LAN P2P fetch failed; falling back");
                None
            }
        }
    }

    async fn refresh_peer_statuses(&self, peers: &[String], scope: &str) -> HashMap<String, CachedPeerStatus> {
        let now = Instant::now();
        let mut stale = Vec::new();
        let mut snapshot = HashMap::new();
        if let Ok(guard) = self.peer_statuses.read() {
            for peer in peers {
                match guard.get(peer) {
                    Some(st) if now.duration_since(st.updated_at) < PEER_STATUS_TTL => {
                        snapshot.insert(peer.clone(), st.clone());
                    }
                    _ => stale.push(peer.clone()),
                }
            }
        } else {
            stale.extend(peers.iter().cloned());
        }

        if !stale.is_empty() {
            let mut updates = Vec::new();
            for batch in stale.chunks(STATUS_PROBE_BATCH_SIZE) {
                let mut set = tokio::task::JoinSet::new();
                for peer in batch {
                    let peer = peer.clone();
                    let client = self.peer_client.clone();
                    let scope_c = scope.to_string();
                    set.spawn(async move {
                        let url = format!("http://{peer}/p2p/status");
                        let res = tokio::time::timeout(
                            PEER_PROBE_TIMEOUT,
                            client
                                .get(&url)
                                .header(PEER_SCOPE_HEADER, &scope_c)
                                .send(),
                        )
                        .await;
                        let status = match res {
                            Ok(Ok(resp)) if resp.status().is_success() => {
                                match tokio::time::timeout(
                                    PEER_PROBE_TIMEOUT,
                                    resp.json::<PeerStatusPayload>(),
                                )
                                .await
                                {
                                    Ok(Ok(p)) if p.version == 1 => CachedPeerStatus {
                                        reachable: true,
                                        can_fetch: p.can_fetch,
                                        canonical_id: normalize_peer_addr(&p.primary_addr)
                                            .unwrap_or_else(|| peer.clone()),
                                        ewma_bps: p.ewma_bps,
                                        consecutive_failures: p.consecutive_failures,
                                        updated_at: Instant::now(),
                                    },
                                    _ => CachedPeerStatus {
                                        reachable: true,
                                        can_fetch: false,
                                        canonical_id: peer.clone(),
                                        ewma_bps: 0,
                                        consecutive_failures: 0,
                                        updated_at: Instant::now(),
                                    },
                                }
                            }
                            Ok(Ok(_)) => CachedPeerStatus {
                                // Reachable but older v0.20.x peer without /p2p/status.
                                reachable: true,
                                can_fetch: false,
                                canonical_id: peer.clone(),
                                ewma_bps: 0,
                                consecutive_failures: 0,
                                updated_at: Instant::now(),
                            },
                            _ => CachedPeerStatus {
                                reachable: false,
                                can_fetch: false,
                                canonical_id: peer.clone(),
                                ewma_bps: 0,
                                consecutive_failures: 1,
                                updated_at: Instant::now(),
                            },
                        };
                        (peer, status)
                    });
                }
                while let Some(res) = set.join_next().await {
                    if let Ok(pair) = res {
                        updates.push(pair);
                    }
                }
            }
            if let Ok(mut guard) = self.peer_statuses.write() {
                for (peer, st) in updates {
                    snapshot.insert(peer.clone(), st.clone());
                    guard.insert(peer, st);
                }
            }
        }
        snapshot
    }

    fn mark_peer_degraded(&self, peer: &str) {
        if let Ok(mut guard) = self.peer_statuses.write() {
            let entry = guard.entry(peer.to_string()).or_insert(CachedPeerStatus {
                reachable: true,
                can_fetch: true,
                canonical_id: peer.to_string(),
                ewma_bps: 0,
                consecutive_failures: 0,
                updated_at: Instant::now(),
            });
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            entry.updated_at = Instant::now();
        }
    }

    fn invalidate_peer_status(&self, peer: &str) {
        if let Ok(mut guard) = self.peer_statuses.write() {
            guard.remove(peer);
        }
    }

    /// Coordinate with trusted same-account LAN peers to avoid thundering-herd R2 downloads
    /// and automatically route downloads through the fastest healthy LAN egress peer.
    ///
    /// Returns `Some((sha, size))` if an elected remote leader fetched and served the blob.
    /// Returns `None` if this node itself is the elected leader (or if delegation failed),
    /// instructing the caller to download directly from R2.
    pub async fn try_leader_fetch_blob(
        &self,
        origin_url: &str,
        expected_sha256: &str,
        expected_size: u64,
        tmp_path: &Path,
    ) -> Option<(String, u64)> {
        let sha = expected_sha256.trim().to_ascii_lowercase();
        if !is_valid_sha256(&sha) {
            return None;
        }
        let scope = self.account_scope.read().ok()?.clone()?;
        let peers = self.trusted_peers();
        if peers.is_empty() {
            return None;
        }

        let statuses = self.refresh_peer_statuses(&peers, &scope).await;
        let (self_bps, self_failures) = self
            .egress
            .read()
            .map(|g| g.snapshot())
            .unwrap_or((0, 0));

        let self_id = self.primary_self_addr();
        let mut seen_ids = HashSet::new();
        seen_ids.insert(self_id.clone());
        let mut candidates = vec![CandidateScore {
            canonical_id: self_id.clone(),
            dial_addr: self_id,
            is_self: true,
            ewma_bps: self_bps,
            consecutive_failures: self_failures,
        }];
        for peer in &peers {
            if let Some(st) = statuses.get(peer) {
                if st.reachable && st.can_fetch && seen_ids.insert(st.canonical_id.clone()) {
                    candidates.push(CandidateScore {
                        canonical_id: st.canonical_id.clone(),
                        dial_addr: peer.clone(),
                        is_self: false,
                        ewma_bps: st.ewma_bps,
                        consecutive_failures: st.consecutive_failures,
                    });
                }
            }
        }
        if candidates.len() <= 1 {
            return None;
        }

        let ranked = rank_fetch_candidates(&sha, &candidates);
        let mut tried_remote = 0usize;
        for cand in ranked {
            if cand.is_self {
                tracing::debug!(
                    sha256 = %&sha[..12],
                    self_addr = %cand.canonical_id,
                    ewma_bps = cand.ewma_bps,
                    "Elected self as LAN P2P fetch leader"
                );
                return None;
            }
            if tried_remote >= MAX_LEADER_ATTEMPTS {
                break;
            }
            tried_remote += 1;

            if !self.inflight.try_begin_delegate(&sha) {
                // Another local task is already fetching or delegating this sha.
                return None;
            }
            let _delegate_guard = DelegateGuard {
                registry: Arc::clone(&self.inflight),
                sha: sha.clone(),
            };

            let mirror_base = format!("http://{}", cand.dial_addr);
            let response_timeout = upstream_fetch_budget(expected_size) + Duration::from_secs(15);
            match fetch_via_http_pull_through(
                &mirror_base,
                origin_url,
                &sha,
                expected_size,
                tmp_path,
                Some(&scope),
                LEADER_CONNECT_TIMEOUT,
                response_timeout,
            )
            .await
            {
                PullThroughOutcome::Hit(got_sha, size) => {
                    crate::telemetry::bytes("p2p_hit_bytes", size);
                    tracing::info!(
                        leader = %cand.dial_addr,
                        leader_bps = cand.ewma_bps,
                        sha256 = %&sha[..12],
                        size_bytes = size,
                        "Fetched artifact via LAN P2P consensus leader"
                    );
                    return Some((got_sha, size));
                }
                PullThroughOutcome::CycleConflict => {
                    self.invalidate_peer_status(&cand.dial_addr);
                    tracing::debug!(
                        leader = %cand.dial_addr,
                        sha256 = %&sha[..12],
                        "P2P leader reported delegation cycle (409); breaking cycle cleanly"
                    );
                }
                PullThroughOutcome::Failed(reason) => {
                    self.mark_peer_degraded(&cand.dial_addr);
                    tracing::debug!(
                        leader = %cand.dial_addr,
                        sha256 = %&sha[..12],
                        reason = %reason,
                        "P2P leader fetch failed; trying next candidate"
                    );
                }
            }
        }
        None
    }

    async fn udp_probe_blob(&self, sha256: &str) -> Option<String> {
        let sock = UdpSocket::bind("0.0.0.0:0").await.ok()?;
        let _ = sock.set_broadcast(true);
        let msg = format!("TENGEN_HAVE {sha256}");
        let target = SocketAddr::from(([255, 255, 255, 255], self.udp_discovery_port));
        let _ = sock.send_to(msg.as_bytes(), target).await;

        let mut buf = [0u8; 256];
        let deadline = tokio::time::Instant::now() + UDP_PROBE_WAIT;
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return None;
            }
            let recv = tokio::time::timeout(deadline - now, sock.recv_from(&mut buf)).await;
            let Ok(Ok((n, src))) = recv else {
                return None;
            };
            let Ok(text) = std::str::from_utf8(&buf[..n]) else {
                continue;
            };
            let mut parts = text.split_whitespace();
            if parts.next() != Some("TENGEN_HAS") {
                continue;
            }
            let Some(resp_sha) = parts.next() else {
                continue;
            };
            let Some(port_s) = parts.next() else {
                continue;
            };
            if !resp_sha.eq_ignore_ascii_case(sha256) {
                continue;
            }
            let Ok(port) = port_s.parse::<u16>() else {
                continue;
            };
            if port == 0 {
                continue;
            }
            let candidate = match src.ip() {
                IpAddr::V4(ip) => format!("{ip}:{port}"),
                IpAddr::V6(ip) => format!("[{ip}]:{port}"),
            };
            if !self.is_self_addr(&candidate) {
                return Some(candidate);
            }
        }
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.tasks.write() {
            for handle in guard.drain(..) {
                handle.abort();
            }
        }
    }
}

impl Drop for P2pNode {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Clone, Debug)]
pub struct CacheProxyOptions {
    pub listen: String,
    pub cache_dir: PathBuf,
    pub max_bytes: u64,
    pub allow_hosts: Vec<String>,
}

enum PullThroughOutcome {
    Hit(String, u64),
    CycleConflict,
    Failed(String),
}

async fn fetch_via_http_pull_through(
    mirror_base: &str,
    origin_url: &str,
    sha: &str,
    expected_size: u64,
    tmp_path: &Path,
    peer_scope: Option<&str>,
    connect_timeout: Duration,
    response_timeout: Duration,
) -> PullThroughOutcome {
    let Ok(client) = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(connect_timeout)
        .build()
    else {
        return PullThroughOutcome::Failed("client build error".into());
    };
    let url = format!("{}/fetch/{sha}", mirror_base.trim_end_matches('/'));
    let body = serde_json::json!({
        "url": origin_url,
        "size_bytes": expected_size,
    });
    let total_budget = Duration::from_secs(
        (expected_size / MIN_LAN_BYTES_PER_SEC)
            .saturating_add(15)
            .max(30),
    );
    let mut req = client.post(&url).json(&body);
    if let Some(scope) = peer_scope {
        req = req.header(PEER_SCOPE_HEADER, scope);
    }
    let resp = match tokio::time::timeout(response_timeout, req.send()).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return PullThroughOutcome::Failed(format!("request error: {}", e.without_url())),
        Err(_) => return PullThroughOutcome::Failed("response timeout".into()),
    };
    if resp.status() == reqwest::StatusCode::CONFLICT {
        return PullThroughOutcome::CycleConflict;
    }
    if !resp.status().is_success() {
        return PullThroughOutcome::Failed(format!("HTTP {}", resp.status()));
    }
    match tokio::time::timeout(
        total_budget,
        stream_verified_response(resp, tmp_path, sha, expected_size, Duration::from_secs(30)),
    )
    .await
    {
        Ok(Ok((got_sha, size))) => PullThroughOutcome::Hit(got_sha, size),
        Ok(Err(e)) => {
            let _ = tokio::fs::remove_file(tmp_path).await;
            PullThroughOutcome::Failed(e.to_string())
        }
        Err(_) => {
            let _ = tokio::fs::remove_file(tmp_path).await;
            PullThroughOutcome::Failed("transfer deadline exceeded".into())
        }
    }
}

/// Try fetching a verified blob through a configured LAN pull-through mirror (`tengen cache-proxy`).
/// The mirror performs cross-machine singleflight download from R2 and verifies SHA-256 before serving.
/// On any mirror error or mismatch, returns `None` so the worker falls back to P2P / direct R2.
pub async fn fetch_from_blob_mirror(
    mirror_base: &str,
    origin_url: &str,
    expected_sha256: &str,
    expected_size: u64,
    tmp_path: &Path,
) -> Option<(String, u64)> {
    let sha = expected_sha256.trim().to_ascii_lowercase();
    if !is_valid_sha256(&sha) {
        return None;
    }
    let response_timeout = upstream_fetch_budget(expected_size) + Duration::from_secs(15);
    match fetch_via_http_pull_through(
        mirror_base,
        origin_url,
        &sha,
        expected_size,
        tmp_path,
        None,
        MIRROR_CONNECT_TIMEOUT,
        response_timeout,
    )
    .await
    {
        PullThroughOutcome::Hit(got_sha, size) => {
            crate::telemetry::bytes("p2p_hit_bytes", size);
            tracing::info!(mirror = %mirror_base, sha256 = %&sha[..12], size_bytes = size, "Fetched artifact from LAN blob mirror");
            Some((got_sha, size))
        }
        PullThroughOutcome::CycleConflict => None,
        PullThroughOutcome::Failed(reason) => {
            tracing::debug!(mirror = %mirror_base, reason = %reason, "LAN blob mirror transfer failed; falling back");
            None
        }
    }
}

async fn stream_verified_response(
    resp: reqwest::Response,
    tmp_path: &Path,
    expected_sha256: &str,
    expected_size: u64,
    stall_timeout: Duration,
) -> anyhow::Result<(String, u64)> {
    let mut stream = resp.bytes_stream();
    let mut file = tokio::fs::File::create(tmp_path).await?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    while let Some(chunk) = tokio::time::timeout(stall_timeout, stream.next()).await? {
        let bytes = chunk?;
        total += bytes.len() as u64;
        if total > expected_size {
            anyhow::bail!("response exceeded declared size");
        }
        file.write_all(&bytes).await?;
        hasher.update(&bytes);
    }
    file.flush().await?;
    if total != expected_size {
        anyhow::bail!("size mismatch: expected {expected_size}, got {total}");
    }
    let got_sha = hex::encode(hasher.finalize());
    if !got_sha.eq_ignore_ascii_case(expected_sha256) {
        anyhow::bail!("SHA-256 mismatch");
    }
    Ok((got_sha, total))
}

fn validate_proxy_origin_url(raw_url: &str, allow_hosts: &[String]) -> anyhow::Result<reqwest::Url> {
    let parsed = reqwest::Url::parse(raw_url)?;
    let scheme = parsed.scheme();
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("missing host"))?
        .to_ascii_lowercase();

    let req_port = parsed.port_or_known_default();
    let matches_entry = |entry: &str| -> (bool, bool) {
        let e = entry.trim().to_ascii_lowercase();
        let (allow_http, rest) = if let Some(r) = e.strip_prefix("http://") {
            (true, r.split('/').next().unwrap_or(""))
        } else if let Some(r) = e.strip_prefix("https://") {
            (false, r.split('/').next().unwrap_or(""))
        } else {
            (false, e.split('/').next().unwrap_or(""))
        };
        let (pattern, expected_port) = match rest.rsplit_once(':') {
            Some((h, p)) => match p.parse::<u16>() {
                Ok(port) => (h, Some(port)),
                Err(_) => return (false, false),
            },
            None => (rest, None),
        };
        if pattern.is_empty() {
            return (false, false);
        }
        if let Some(port) = expected_port {
            if req_port != Some(port) {
                return (false, false);
            }
        }
        let host_ok = if let Some(suffix) = pattern.strip_prefix("*.") {
            host == suffix || host.ends_with(&format!(".{suffix}"))
        } else {
            host == pattern
        };
        (host_ok, allow_http)
    };

    let mut allowed = host.ends_with(".r2.cloudflarestorage.com");
    let mut http_allowed = false;
    for entry in allow_hosts {
        let (ok, allow_http) = matches_entry(entry);
        if ok {
            allowed = true;
            if allow_http {
                http_allowed = true;
            }
        }
    }
    if !allowed {
        anyhow::bail!("origin host '{host}' is not in cache-proxy allowlist");
    }
    if scheme != "https" && !(scheme == "http" && http_allowed) {
        anyhow::bail!("origin scheme '{scheme}' not allowed for host '{host}'");
    }
    Ok(parsed)
}

/// Run a standalone LAN pull-through blob cache (`tengen cache-proxy`).
/// Serves `GET/HEAD /blobs/<sha256>`, `POST /fetch/<sha256>` (singleflight R2 pull-through),
/// and `GET /healthz`.
pub async fn run_cache_proxy(opts: CacheProxyOptions) -> anyhow::Result<()> {
    tokio::fs::create_dir_all(&opts.cache_dir).await?;
    let listener = TcpListener::bind(&opts.listen).await?;
    let local_addr = listener.local_addr()?;
    tracing::info!(
        listen = %local_addr,
        cache_dir = %opts.cache_dir.display(),
        max_gb = opts.max_bytes / (1024 * 1024 * 1024),
        allow_hosts = ?opts.allow_hosts,
        "Tengen LAN cache-proxy listening"
    );
    let handle = spawn_cache_proxy_on_listener(
        listener,
        opts.cache_dir,
        opts.max_bytes,
        opts.allow_hosts,
    )?;
    tokio::signal::ctrl_c().await?;
    handle.abort();
    Ok(())
}

fn spawn_cache_proxy_on_listener(
    listener: TcpListener,
    cache_dir: PathBuf,
    max_bytes: u64,
    allow_hosts: Vec<String>,
) -> anyhow::Result<tokio::task::JoinHandle<()>> {
    let upstream = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .build()?;
    let state = FetchServerState {
        cache_dir: cache_dir.clone(),
        primary_addr: listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_default(),
        upstream,
        allow_hosts: Arc::new(RwLock::new(allow_hosts)),
        expected_scope: Arc::new(RwLock::new(None)),
        require_scope: false,
        upstream_sem: Arc::new(tokio::sync::Semaphore::new(MAX_PROXY_UPSTREAM_FETCHES)),
        inflight: Arc::new(InflightRegistry::new()),
        egress: Arc::new(RwLock::new(EgressStats::default())),
    };
    let pruner = tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(300));
        tick.tick().await;
        loop {
            tick.tick().await;
            let dir = cache_dir.clone();
            let _ = tokio::task::spawn_blocking(move || crate::cache::prune_cache(&dir, max_bytes))
                .await;
        }
    });
    let server = tokio::spawn(async move {
        let _pruner_guard = pruner;
        serve_fetch_http(listener, state).await;
    });
    Ok(server)
}

async fn serve_fetch_http(listener: TcpListener, state: FetchServerState) {
    let conn_sem = Arc::new(tokio::sync::Semaphore::new(MAX_PROXY_CONNECTIONS));
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            continue;
        };
        let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let st = state.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = handle_fetch_http_conn(stream, &st).await;
        });
    }
}

async fn write_http_status(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: &str,
    content_type: &str,
    body: &str,
) -> anyhow::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    writer.write_all(resp.as_bytes()).await?;
    let _ = writer.shutdown().await;
    Ok(())
}

fn scope_authorized(state: &FetchServerState, got_scope: Option<&str>) -> bool {
    if !state.require_scope {
        return true;
    }
    let Ok(guard) = state.expected_scope.read() else {
        return false;
    };
    let Some(expected) = guard.as_deref() else {
        return false;
    };
    let Some(got) = got_scope else {
        return false;
    };
    constant_time_eq(expected, got)
}

async fn wait_for_inflight_outcome(
    mut rx: watch::Receiver<InflightOutcome>,
    budget: Duration,
) -> InflightOutcome {
    match tokio::time::timeout(budget, rx.wait_for(|v| *v != InflightOutcome::Pending)).await {
        Ok(Ok(val)) => *val,
        Ok(Err(_)) => InflightOutcome::Failed,
        Err(_) => InflightOutcome::TimedOut,
    }
}

async fn handle_fetch_http_conn(
    stream: TcpStream,
    state: &FetchServerState,
) -> anyhow::Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader.take((MAX_HTTP_REQ_BYTES + MAX_PROXY_BODY_BYTES) as u64));
    let mut req_line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut req_line)).await??;
    if n == 0 {
        return Ok(());
    }
    let mut content_length: usize = 0;
    let mut got_scope: Option<String> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let read = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line)).await??;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            } else if k.eq_ignore_ascii_case(PEER_SCOPE_HEADER) {
                got_scope = Some(v.trim().to_string());
            }
        }
    }

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    if method == "GET" && path == "/healthz" {
        return write_http_status(&mut writer, "200 OK", "text/plain", "ok").await;
    }

    if method == "GET" && path == "/p2p/status" {
        if !state.require_scope {
            // Standalone cache-proxy only serves explicit --blob-mirror requests, not P2P peer election.
            return write_http_status(&mut writer, "404 Not Found", "text/plain", "not found")
                .await;
        }
        let (ewma_bps, consecutive_failures) = state
            .egress
            .read()
            .map(|g| g.snapshot())
            .unwrap_or((0, 0));
        let payload = PeerStatusPayload {
            version: 1,
            can_fetch: scope_authorized(state, got_scope.as_deref()),
            primary_addr: state.primary_addr.clone(),
            ewma_bps,
            consecutive_failures,
        };
        let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into());
        return write_http_status(&mut writer, "200 OK", "application/json", &body).await;
    }

    if method == "GET" || method == "HEAD" {
        let Some(sha) = path.strip_prefix("/blobs/") else {
            return write_http_status(&mut writer, "404 Not Found", "text/plain", "not found")
                .await;
        };
        if !is_valid_sha256(sha) {
            return write_http_status(
                &mut writer,
                "404 Not Found",
                "text/plain",
                "invalid sha256",
            )
            .await;
        }
        let fp = blob_path(&state.cache_dir, sha);
        let Ok(mut file) = tokio::fs::File::open(&fp).await else {
            return write_http_status(&mut writer, "404 Not Found", "text/plain", "miss").await;
        };
        let len = file.metadata().await?.len();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
        );
        writer.write_all(header.as_bytes()).await?;
        if method != "HEAD" {
            let write_budget = Duration::from_secs(
                (len / MIN_LAN_BYTES_PER_SEC).saturating_add(15).max(30),
            );
            let _ = tokio::time::timeout(write_budget, tokio::io::copy(&mut file, &mut writer))
                .await;
        }
        let _ = writer.shutdown().await;
        return Ok(());
    }

    if method == "POST" {
        let Some(sha) = path.strip_prefix("/fetch/") else {
            return write_http_status(&mut writer, "404 Not Found", "text/plain", "not found")
                .await;
        };
        if !scope_authorized(state, got_scope.as_deref()) {
            return write_http_status(
                &mut writer,
                "403 Forbidden",
                "text/plain",
                "unauthorized peer scope",
            )
            .await;
        }
        if !is_valid_sha256(sha) {
            return write_http_status(
                &mut writer,
                "400 Bad Request",
                "text/plain",
                "invalid sha256",
            )
            .await;
        }
        if content_length == 0 || content_length > MAX_PROXY_BODY_BYTES {
            return write_http_status(
                &mut writer,
                "400 Bad Request",
                "text/plain",
                "invalid body length",
            )
            .await;
        }
        let mut body_buf = vec![0u8; content_length];
        tokio::time::timeout(Duration::from_secs(5), reader.read_exact(&mut body_buf)).await??;
        let parsed: serde_json::Value = match serde_json::from_slice(&body_buf) {
            Ok(v) => v,
            Err(_) => {
                return write_http_status(
                    &mut writer,
                    "400 Bad Request",
                    "text/plain",
                    "invalid json",
                )
                .await
            }
        };
        let Some(origin_url) = parsed["url"].as_str() else {
            return write_http_status(&mut writer, "400 Bad Request", "text/plain", "missing url")
                .await;
        };
        let Some(size_bytes) = parsed["size_bytes"]
            .as_u64()
            .filter(|&n| n > 0 && n <= MAX_PROXY_BLOB_BYTES)
        else {
            return write_http_status(
                &mut writer,
                "400 Bad Request",
                "text/plain",
                "invalid size_bytes",
            )
            .await;
        };
        let allow_snapshot = state
            .allow_hosts
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        if let Err(e) = validate_proxy_origin_url(origin_url, &allow_snapshot) {
            return write_http_status(&mut writer, "403 Forbidden", "text/plain", &e.to_string())
                .await;
        }

        let sha_lc = sha.to_ascii_lowercase();
        let fp = blob_path(&state.cache_dir, &sha_lc);
        let upstream_budget = upstream_fetch_budget(size_bytes);
        let deadline = tokio::time::Instant::now() + upstream_budget;
        // The blob this request fetched, opened before it is published: `prune_cache` may evict `fp` as soon as
        // it appears, and the open handle keeps the file readable for this response.
        let mut fetched: Option<tokio::sync::oneshot::Receiver<tokio::fs::File>> = None;

        if !fp.is_file() {
            match state.inflight.try_begin_origin(&sha_lc) {
                Err(None) => {
                    // This node is currently delegating `sha_lc` to a peer; reject immediately
                    // to break any stale-view delegation cycle.
                    return write_http_status(
                        &mut writer,
                        "409 Conflict",
                        "text/plain",
                        "peer delegating",
                    )
                    .await;
                }
                Err(Some(rx)) => {
                    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                    match wait_for_inflight_outcome(rx, remaining).await {
                        InflightOutcome::Ready => {}
                        InflightOutcome::TimedOut => {
                            return write_http_status(
                                &mut writer,
                                "504 Gateway Timeout",
                                "text/plain",
                                "upstream fetch timed out",
                            )
                            .await;
                        }
                        InflightOutcome::Failed | InflightOutcome::Pending => {
                            return write_http_status(
                                &mut writer,
                                "502 Bad Gateway",
                                "text/plain",
                                "upstream fetch failed",
                            )
                            .await;
                        }
                    }
                }
                Ok(tx) => {
                    let rx = tx.subscribe();
                    let (fetched_tx, fetched_rx) = tokio::sync::oneshot::channel();
                    fetched = Some(fetched_rx);
                    let guard = OriginFetchGuard {
                        registry: Arc::clone(&state.inflight),
                        sha: sha_lc.clone(),
                        tx: Some(tx),
                    };
                    let st = state.clone();
                    let origin = origin_url.to_string();
                    let sha_task = sha_lc.clone();
                    // Detach the origin download from this client connection so a single
                    // disconnecting follower never aborts an in-flight download shared by others.
                    tokio::spawn(async move {
                        run_singleflight_origin_fetch(
                            st,
                            guard,
                            &origin,
                            &sha_task,
                            size_bytes,
                            deadline,
                            fetched_tx,
                        )
                        .await;
                    });
                    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                    match wait_for_inflight_outcome(rx, remaining).await {
                        InflightOutcome::Ready => {}
                        InflightOutcome::TimedOut => {
                            return write_http_status(
                                &mut writer,
                                "504 Gateway Timeout",
                                "text/plain",
                                "upstream fetch timed out",
                            )
                            .await;
                        }
                        InflightOutcome::Failed | InflightOutcome::Pending => {
                            return write_http_status(
                                &mut writer,
                                "502 Bad Gateway",
                                "text/plain",
                                "upstream fetch failed",
                            )
                            .await;
                        }
                    }
                }
            }
        }

        let mut file = match fetched.and_then(|mut rx| rx.try_recv().ok()) {
            Some(file) => file,
            None => match tokio::fs::File::open(&fp).await {
                Ok(file) => file,
                Err(_) => {
                    return write_http_status(
                        &mut writer,
                        "502 Bad Gateway",
                        "text/plain",
                        "cache read failed",
                    )
                    .await;
                }
            },
        };
        let len = file.metadata().await?.len();
        if len != size_bytes {
            // Never delete a cached file based on caller-declared size_bytes.
            return write_http_status(
                &mut writer,
                "400 Bad Request",
                "text/plain",
                "size_bytes mismatch",
            )
            .await;
        }
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
        );
        writer.write_all(header.as_bytes()).await?;
        let write_budget = Duration::from_secs(
            (len / MIN_LAN_BYTES_PER_SEC).saturating_add(15).max(30),
        );
        let _ = tokio::time::timeout(write_budget, tokio::io::copy(&mut file, &mut writer)).await;
        let _ = writer.shutdown().await;
        return Ok(());
    }

    write_http_status(
        &mut writer,
        "405 Method Not Allowed",
        "text/plain",
        "method not allowed",
    )
    .await
}

struct PartialFileGuard(Option<PathBuf>);

impl PartialFileGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for PartialFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

async fn run_singleflight_origin_fetch(
    state: FetchServerState,
    guard: OriginFetchGuard,
    origin_url: &str,
    sha_lc: &str,
    size_bytes: u64,
    deadline: tokio::time::Instant,
    fetched: tokio::sync::oneshot::Sender<tokio::fs::File>,
) {
    let fp = &blob_path(&state.cache_dir, sha_lc);
    if fp.is_file() {
        guard.complete_ok();
        return;
    }
    let _lock = match crate::cache::acquire_download_lock_until(
        crate::cache::proxy_lock_path(&state.cache_dir, sha_lc),
        Some(deadline),
    )
    .await
    {
        Ok(l) => l,
        Err(e) => {
            let timed_out = e
                .downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut);
            if timed_out {
                tracing::warn!(sha256 = %&sha_lc[..12], "Timed out waiting for proxy lock");
            } else {
                tracing::warn!(sha256 = %&sha_lc[..12], error = %e, "Failed to acquire proxy lock");
            }
            guard.complete_failed(timed_out);
            return;
        }
    };
    if fp.is_file() {
        guard.complete_ok();
        return;
    }
    let _up_permit = match tokio::time::timeout_at(deadline, state.upstream_sem.acquire()).await {
        Ok(Ok(p)) => p,
        Ok(Err(_)) => {
            guard.complete_failed(false);
            return;
        }
        Err(_) => {
            tracing::warn!(sha256 = %&sha_lc[..12], "Timed out waiting for upstream slot");
            guard.complete_failed(true);
            return;
        }
    };
    if fp.is_file() {
        guard.complete_ok();
        return;
    }
    let Some(parent) = fp.parent() else {
        guard.complete_failed(false);
        return;
    };
    if let Err(e) = tokio::fs::create_dir_all(parent).await {
        tracing::warn!(sha256 = %&sha_lc[..12], error = %e, "Failed to create cache dir");
        guard.complete_failed(false);
        return;
    }
    // Leading dot keeps active temp files invisible to `prune_cache`; RAII guard removes
    // the file on cancel/abort, and `prune_cache` reclaims any orphan once the proxy lock is free.
    let tmp = parent.join(format!(".{sha_lc}.proxy.partial"));
    let mut partial_guard = PartialFileGuard(Some(tmp.clone()));
    let started = Instant::now();
    let fetch_res = tokio::time::timeout_at(deadline, async {
        let resp = state.upstream.get(origin_url).send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("upstream HTTP {}", resp.status());
        }
        stream_verified_response(resp, &tmp, sha_lc, size_bytes, Duration::from_secs(60)).await
    })
    .await;

    match fetch_res {
        Ok(Ok((_, got_size))) => {
            if let Ok(mut eg) = state.egress.write() {
                eg.record_success(got_size, started.elapsed());
            }
            // Hand the requester a handle before publishing; sent ahead of `complete_ok` so it is there on wake-up.
            if let Ok(file) = tokio::fs::File::open(&tmp).await {
                let _ = fetched.send(file);
            }
            if tokio::fs::rename(&tmp, fp).await.is_err() {
                if !fp.is_file() {
                    guard.complete_failed(false);
                    return;
                }
            } else {
                partial_guard.disarm();
            }
            guard.complete_ok();
        }
        Ok(Err(e)) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            if let Ok(mut eg) = state.egress.write() {
                eg.record_failure();
            }
            tracing::warn!(sha256 = %&sha_lc[..12], error = %e, "P2P/proxy upstream fetch failed");
            guard.complete_failed(false);
        }
        Err(_) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            if let Ok(mut eg) = state.egress.write() {
                eg.record_failure();
            }
            tracing::warn!(sha256 = %&sha_lc[..12], "P2P/proxy upstream fetch timed out");
            guard.complete_failed(true);
        }
    }
}

async fn download_from_peer(
    client: &Client,
    url: &str,
    tmp_path: &Path,
    expected_sha256: &str,
    expected_size: u64,
) -> anyhow::Result<(String, u64)> {
    let resp = tokio::time::timeout(PEER_PROBE_TIMEOUT * 4, client.get(url).send()).await??;
    if !resp.status().is_success() {
        anyhow::bail!("peer returned HTTP {}", resp.status());
    }
    let total_budget = Duration::from_secs(
        (expected_size / MIN_LAN_BYTES_PER_SEC)
            .saturating_add(15)
            .max(30),
    );
    tokio::time::timeout(
        total_budget,
        stream_verified_response(
            resp,
            tmp_path,
            expected_sha256,
            expected_size,
            PEER_STALL_TIMEOUT,
        ),
    )
    .await?
}

async fn serve_udp_discovery(udp_port: u16, tcp_port: u16, cache_dir: PathBuf) {
    let bind_addr = SocketAddr::from(([0, 0, 0, 0], udp_port));
    let Ok(sock) = UdpSocket::bind(bind_addr).await else {
        tracing::debug!(udp_port, "UDP LAN discovery port busy; skipping local UDP responder");
        return;
    };
    let mut buf = [0u8; 256];
    loop {
        let Ok((n, src)) = sock.recv_from(&mut buf).await else {
            continue;
        };
        let Ok(text) = std::str::from_utf8(&buf[..n]) else {
            continue;
        };
        let mut parts = text.split_whitespace();
        if parts.next() != Some("TENGEN_HAVE") {
            continue;
        }
        let Some(sha) = parts.next() else {
            continue;
        };
        if !is_valid_sha256(sha) {
            continue;
        }
        if blob_path(&cache_dir, sha).is_file() {
            let reply = format!("TENGEN_HAS {} {}", sha.to_ascii_lowercase(), tcp_port);
            let _ = sock.send_to(reply.as_bytes(), src).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    async fn spawn_mock_origin(
        payload: Vec<u8>,
        delay: Duration,
    ) -> (u16, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let hits_c = Arc::clone(&hits);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                hits_c.fetch_add(1, Ordering::SeqCst);
                let body = payload.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 512];
                    let _ = stream.read(&mut buf).await;
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes()).await;
                    let _ = stream.write_all(&body).await;
                });
            }
        });
        (port, hits, handle)
    }

    #[test]
    fn rank_fetch_candidates_prefers_fast_egress_band_and_deterministically_ties() {
        let sha = "ab".repeat(32);
        let fast = CandidateScore {
            canonical_id: "192.168.2.7:41780".into(),
            dial_addr: "192.168.2.7:41780".into(),
            is_self: false,
            ewma_bps: 5_000_000,
            consecutive_failures: 0,
        };
        let slow = CandidateScore {
            canonical_id: "192.168.2.8:40001".into(),
            dial_addr: "192.168.2.8:40001".into(),
            is_self: true,
            ewma_bps: 800_000,
            consecutive_failures: 0,
        };
        let degraded = CandidateScore {
            canonical_id: "192.168.2.9:40002".into(),
            dial_addr: "192.168.2.9:40002".into(),
            is_self: false,
            ewma_bps: 10_000_000,
            consecutive_failures: 1,
        };

        let ranked = rank_fetch_candidates(&sha, &[slow.clone(), degraded.clone(), fast.clone()]);
        assert_eq!(ranked[0].canonical_id, fast.canonical_id);
        assert_eq!(ranked[1].canonical_id, slow.canonical_id);
        assert_eq!(ranked[2].canonical_id, degraded.canonical_id);

        // Two equally fast peers (within 60% band) must agree on the exact same winner regardless of input order.
        let fast_b = CandidateScore {
            canonical_id: "192.168.2.4:40003".into(),
            dial_addr: "192.168.2.4:40003".into(),
            is_self: false,
            ewma_bps: 4_200_000,
            consecutive_failures: 0,
        };
        let r1 = rank_fetch_candidates(&sha, &[fast.clone(), fast_b.clone(), slow.clone()]);
        let r2 = rank_fetch_candidates(&sha, &[slow, fast_b, fast]);
        assert_eq!(
            r1.iter().map(|c| &c.canonical_id).collect::<Vec<_>>(),
            r2.iter().map(|c| &c.canonical_id).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn lan_p2p_serves_verified_blob_and_rejects_corrupt_or_missing() {
        let peer_dir = tempfile::tempdir().unwrap();
        let client_dir = tempfile::tempdir().unwrap();

        let payload = b"tengen-p2p-verified-bf16-weights-blob".to_vec();
        let sha = hex::encode(Sha256::digest(&payload));
        let peer_blob = blob_path(peer_dir.path(), &sha);
        std::fs::create_dir_all(peer_blob.parent().unwrap()).unwrap();
        std::fs::write(&peer_blob, &payload).unwrap();

        let peer = P2pNode::start(
            peer_dir.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .expect("peer server starts");
        let peer_addr = format!("127.0.0.1:{}", peer.http_port());

        let fetcher = P2pNode::start(
            client_dir.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![peer_addr.clone()],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .expect("fetcher starts");

        // Verified hit from peer.
        let out = client_dir.path().join("fetched.zst");
        let res = fetcher
            .try_fetch_blob(&sha, payload.len() as u64, &out, false)
            .await;
        assert_eq!(res, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(std::fs::read(&out).unwrap(), payload);

        // Tampered blob on peer must be rejected and cleaned up (allowing clean R2 fallback).
        std::fs::write(&peer_blob, b"TAMPERED-p2p-verified-bf16-weights-bl").unwrap();
        let bad_out = client_dir.path().join("bad.zst");
        let bad = fetcher
            .try_fetch_blob(&sha, payload.len() as u64, &bad_out, false)
            .await;
        assert!(bad.is_none());
        assert!(!bad_out.exists());

        // Missing blob returns None cleanly.
        let miss = fetcher
            .try_fetch_blob(
                &"ff".repeat(32),
                16,
                &client_dir.path().join("miss.zst"),
                false,
            )
            .await;
        assert!(miss.is_none());

        fetcher.shutdown();
        peer.shutdown();
    }

    #[tokio::test]
    async fn p2p_consensus_leader_coalesces_concurrent_downloads_and_enforces_scope() {
        let payload = vec![0x5Au8; 128 * 1024];
        let sha = hex::encode(Sha256::digest(&payload));
        let (origin_port, origin_hits, origin_task) =
            spawn_mock_origin(payload.clone(), Duration::from_millis(80)).await;
        let origin_url = format!("http://127.0.0.1:{origin_port}/models/r2000.pt.zst?sig=1");
        let allow = vec![format!("http://127.0.0.1:{origin_port}")];

        let dir_fast = tempfile::tempdir().unwrap();
        let dir_slow1 = tempfile::tempdir().unwrap();
        let dir_slow2 = tempfile::tempdir().unwrap();
        let dir_other = tempfile::tempdir().unwrap();

        let fast_node = P2pNode::start(
            dir_fast.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow.clone(),
            },
        )
        .await
        .unwrap();
        let fast_addr = format!("127.0.0.1:{}", fast_node.http_port());
        fast_node.configure_account_scope("https://tengen.atoma.one", "user_home");
        // Seed fast egress EWMA (~10 MB/s) on fast_node.
        fast_node.record_origin_success(10 * 1024 * 1024, Duration::from_secs(1));

        let slow1 = P2pNode::start(
            dir_slow1.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![fast_addr.clone()],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow.clone(),
            },
        )
        .await
        .unwrap();
        slow1.configure_account_scope("https://tengen.atoma.one", "user_home");
        slow1.record_origin_success(500 * 1024, Duration::from_secs(1));

        let slow2 = P2pNode::start(
            dir_slow2.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![fast_addr.clone()],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow.clone(),
            },
        )
        .await
        .unwrap();
        slow2.configure_account_scope("https://tengen.atoma.one", "user_home");
        slow2.record_origin_success(500 * 1024, Duration::from_secs(1));

        // Different account on the same LAN must NOT be allowed to delegate to fast_node.
        let other_acct = P2pNode::start(
            dir_other.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![fast_addr.clone()],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow,
            },
        )
        .await
        .unwrap();
        other_acct.configure_account_scope("https://tengen.atoma.one", "user_stranger");
        other_acct.record_origin_success(100 * 1024, Duration::from_secs(1));

        let out_other = dir_other.path().join("other.zst");
        assert!(
            other_acct
                .try_leader_fetch_blob(&origin_url, &sha, payload.len() as u64, &out_other)
                .await
                .is_none(),
            "different account must be rejected from leader-fetch"
        );
        assert_eq!(origin_hits.load(Ordering::SeqCst), 0);

        // Two slow same-account peers concurrently request the blob -> both elect fast_node
        // and fast_node hits origin ONCE.
        let out1 = dir_slow1.path().join("s1.zst");
        let out2 = dir_slow2.path().join("s2.zst");
        let (r1, r2) = tokio::join!(
            slow1.try_leader_fetch_blob(&origin_url, &sha, payload.len() as u64, &out1),
            slow2.try_leader_fetch_blob(&origin_url, &sha, payload.len() as u64, &out2),
        );
        assert_eq!(r1, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(r2, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(origin_hits.load(Ordering::SeqCst), 1);
        assert_eq!(std::fs::read(&out1).unwrap(), payload);
        assert_eq!(std::fs::read(&out2).unwrap(), payload);
        assert!(blob_path(dir_fast.path(), &sha).is_file());

        other_acct.shutdown();
        slow2.shutdown();
        slow1.shutdown();
        fast_node.shutdown();
        origin_task.abort();
    }

    #[tokio::test]
    async fn p2p_stale_delegation_cycle_breaks_immediately_with_409() {
        let payload = vec![0x33u8; 64 * 1024];
        let sha = hex::encode(Sha256::digest(&payload));
        let (origin_port, _, origin_task) =
            spawn_mock_origin(payload.clone(), Duration::from_millis(50)).await;
        let origin_url = format!("http://127.0.0.1:{origin_port}/models/cycle.zst");
        let allow = vec![format!("http://127.0.0.1:{origin_port}")];

        let dir_a = tempfile::tempdir().unwrap();
        let node_a = P2pNode::start(
            dir_a.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: allow,
            },
        )
        .await
        .unwrap();
        node_a.configure_account_scope("https://tengen.atoma.one", "user_cycle");
        let scope = node_a.account_scope.read().unwrap().clone().unwrap();

        // Simulate node_a currently delegating `sha` to a peer.
        assert!(node_a.inflight.try_begin_delegate(&sha));
        let _guard = DelegateGuard {
            registry: Arc::clone(&node_a.inflight),
            sha: sha.clone(),
        };

        let out = dir_a.path().join("cycle.zst");
        let outcome = fetch_via_http_pull_through(
            &format!("http://127.0.0.1:{}", node_a.http_port()),
            &origin_url,
            &sha,
            payload.len() as u64,
            &out,
            Some(&scope),
            Duration::from_secs(2),
            Duration::from_secs(5),
        )
        .await;
        assert!(matches!(outcome, PullThroughOutcome::CycleConflict));

        node_a.shutdown();
        origin_task.abort();
    }

    #[tokio::test]
    async fn cache_proxy_singleflight_fetches_origin_once_and_rejects_disallowed_hosts() {
        let payload = b"tengen-lan-cache-proxy-pull-through-blob".to_vec();
        let sha = hex::encode(Sha256::digest(&payload));
        let (origin_port, origin_hits, origin_task) =
            spawn_mock_origin(payload.clone(), Duration::from_millis(80)).await;

        let proxy_cache = tempfile::tempdir().unwrap();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_port = proxy_listener.local_addr().unwrap().port();
        let proxy_handle = spawn_cache_proxy_on_listener(
            proxy_listener,
            proxy_cache.path().to_path_buf(),
            1024 * 1024 * 64,
            vec!["http://127.0.0.1".to_string()],
        )
        .unwrap();

        let mirror_url = format!("http://127.0.0.1:{proxy_port}");
        let origin_url =
            format!("http://127.0.0.1:{origin_port}/models/r1.pt.zst?X-Amz-Signature=abc");
        let work = tempfile::tempdir().unwrap();
        let out_a = work.path().join("a.zst");
        let out_b = work.path().join("b.zst");

        // Two LAN machines request the same blob concurrently -> origin is hit ONCE.
        let (ra, rb) = tokio::join!(
            fetch_from_blob_mirror(&mirror_url, &origin_url, &sha, payload.len() as u64, &out_a),
            fetch_from_blob_mirror(&mirror_url, &origin_url, &sha, payload.len() as u64, &out_b),
        );
        assert_eq!(ra, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(rb, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(origin_hits.load(Ordering::SeqCst), 1);
        assert_eq!(std::fs::read(&out_a).unwrap(), payload);
        assert_eq!(std::fs::read(&out_b).unwrap(), payload);

        // SSRF guard: non-allowlisted host (e.g. cloud metadata IP) must be rejected cleanly.
        let out_c = work.path().join("ssrf.zst");
        let blocked = fetch_from_blob_mirror(
            &mirror_url,
            "http://169.254.169.254/latest/meta-data/",
            &"aa".repeat(32),
            16,
            &out_c,
        )
        .await;
        assert!(blocked.is_none());

        // Bogus size_bytes from caller must return error WITHOUT deleting valid cached blob.
        let bad_size_out = work.path().join("bad_size.zst");
        assert!(
            fetch_from_blob_mirror(&mirror_url, &origin_url, &sha, 1, &bad_size_out)
                .await
                .is_none()
        );
        assert!(
            blob_path(proxy_cache.path(), &sha).is_file(),
            "caller-declared wrong size_bytes must not evict valid cached blob"
        );

        // Standalone cache-proxy must not advertise P2P peer election on /p2p/status.
        let status_resp = Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("{mirror_url}/p2p/status"))
            .send()
            .await
            .unwrap();
        assert_eq!(status_resp.status(), reqwest::StatusCode::NOT_FOUND);

        proxy_handle.abort();
        origin_task.abort();
    }

    #[tokio::test]
    async fn account_scope_pins_default_https_port_and_budget_scales_with_size() {
        let dir = tempfile::tempdir().unwrap();
        let node = P2pNode::start(
            dir.path().to_path_buf(),
            P2pOptions {
                enabled: true,
                listen_port: 0,
                advertise_addrs: vec![],
                static_peers: vec![],
                udp_discovery_port: 0,
                fetch_allow_hosts: vec![],
            },
        )
        .await
        .unwrap();
        node.configure_account_scope("https://tengen.atoma.one", "user1");
        let allow = node.fetch_allow_hosts.read().unwrap().clone();
        assert!(validate_proxy_origin_url("https://tengen.atoma.one/api/v1/blobs/a", &allow).is_ok());
        assert!(validate_proxy_origin_url("https://tengen.atoma.one:8443/api/v1/blobs/a", &allow).is_err());
        assert!(upstream_fetch_budget(256 << 20) > Duration::from_secs(1800));
        node.shutdown();
    }

    #[tokio::test]
    async fn cache_proxy_serves_its_fetch_while_the_cache_is_pruned() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let payload: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let sha = hex::encode(Sha256::digest(&payload));
        // An origin that sends half the object, then waits to be released.
        let release = Arc::new(tokio::sync::Notify::new());
        let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_port = origin_listener.local_addr().unwrap().port();
        let (body, gate) = (payload.clone(), release.clone());
        let origin_task = tokio::spawn(async move {
            let (mut stream, _) = origin_listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            let hdr = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            stream.write_all(hdr.as_bytes()).await.unwrap();
            stream.write_all(&body[..body.len() / 2]).await.unwrap();
            stream.flush().await.unwrap();
            gate.notified().await;
            stream.write_all(&body[body.len() / 2..]).await.unwrap();
        });

        let cache = tempfile::tempdir().unwrap();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_port = proxy_listener.local_addr().unwrap().port();
        let proxy = spawn_cache_proxy_on_listener(proxy_listener, cache.path().to_path_buf(), 1 << 30, vec!["http://127.0.0.1".into()]).unwrap();
        let work = tempfile::tempdir().unwrap();
        let out = work.path().join("blob.zst");
        let (mirror, origin) = (format!("http://127.0.0.1:{proxy_port}"), format!("http://127.0.0.1:{origin_port}/blob"));
        let fetch = tokio::spawn({
            let (sha, out, size) = (sha.clone(), out.clone(), payload.len() as u64);
            async move { fetch_from_blob_mirror(&mirror, &origin, &sha, size, &out).await }
        });

        // A worker sharing the cache prunes everything while the proxy is half way through its download.
        let partial = blob_path(cache.path(), &sha).with_file_name(format!(".{sha}.proxy.partial"));
        tokio::time::timeout(Duration::from_secs(5), async {
            while std::fs::metadata(&partial).map_or(true, |m| m.len() == 0) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the proxy stages the download");
        crate::cache::prune_cache(cache.path(), 0).unwrap();
        assert!(partial.is_file(), "a download in progress is not pruned");

        // And keeps pruning as the download is published: the response is still served whole.
        let stop = Arc::new(AtomicBool::new(false));
        let pruner = tokio::task::spawn_blocking({
            let (dir, stop) = (cache.path().to_path_buf(), stop.clone());
            move || {
                while !stop.load(Ordering::Relaxed) {
                    let _ = crate::cache::prune_cache(&dir, 0);
                }
            }
        });
        release.notify_one();
        let fetched = tokio::time::timeout(Duration::from_secs(10), fetch).await.unwrap().unwrap();
        stop.store(true, Ordering::Relaxed);
        pruner.await.unwrap();
        assert_eq!(fetched, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(std::fs::read(&out).unwrap(), payload);
        proxy.abort();
        origin_task.abort();
    }
}
