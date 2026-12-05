//! Built-in LAN / same-account P2P blob cache sharing.
//!
//! All Tengen artifacts are content-addressed by SHA-256 and verified against the Hub-signed
//! lease digest on every download, so a LAN peer cannot forge or corrupt any artifact.
//! On any peer miss, timeout, or checksum error the caller transparently falls back to R2.

use futures_util::StreamExt;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket as StdUdpSocket};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Duration;
use tengen_protocol::AccountPeer;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream, UdpSocket};

pub const DEFAULT_UDP_DISCOVERY_PORT: u16 = 41777;
const PEER_PROBE_TIMEOUT: Duration = Duration::from_millis(450);
const UDP_PROBE_WAIT: Duration = Duration::from_millis(180);
const PEER_STALL_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_HTTP_REQ_BYTES: usize = 4096;

#[derive(Clone, Debug)]
pub struct P2pOptions {
    pub enabled: bool,
    pub listen_port: u16,
    pub advertise_addrs: Vec<String>,
    pub static_peers: Vec<String>,
    pub udp_discovery_port: u16,
}

impl Default for P2pOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            listen_port: 0,
            advertise_addrs: Vec::new(),
            static_peers: Vec::new(),
            udp_discovery_port: DEFAULT_UDP_DISCOVERY_PORT,
        }
    }
}

pub struct P2pNode {
    cache_dir: PathBuf,
    http_port: u16,
    advertise_addrs: Vec<String>,
    static_peers: Vec<String>,
    hub_peers: RwLock<Vec<String>>,
    discovered_peers: RwLock<Vec<String>>,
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
    if addr.is_empty() || addr.len() > 96 || addr.contains("://") || addr.contains('/') || addr.chars().any(char::is_whitespace) {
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
    /// Start the local read-only HTTP blob server and best-effort UDP LAN responder.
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

        let node = Arc::new(Self {
            cache_dir,
            http_port,
            advertise_addrs,
            static_peers,
            hub_peers: RwLock::new(Vec::new()),
            discovered_peers: RwLock::new(Vec::new()),
            udp_discovery_port: opts.udp_discovery_port,
            peer_client,
            tasks: RwLock::new(Vec::new()),
        });

        let mut handles = Vec::new();
        {
            let server_cache = node.cache_dir.clone();
            handles.push(tokio::spawn(async move {
                serve_http_blobs(listener, server_cache).await;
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

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn http_port(&self) -> u16 {
        self.http_port
    }

    pub fn advertise_addrs(&self) -> Vec<String> {
        self.advertise_addrs.clone()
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

    fn candidate_peers(&self) -> Vec<String> {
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
        if let Ok(guard) = self.discovered_peers.read() {
            for a in guard.iter() {
                push_unique(a);
            }
        }
        out
    }

    /// Try to fetch a verified `.zst` blob matching `expected_sha256` and `expected_size`
    /// from any reachable LAN / same-account peer. Returns `None` on miss or any error.
    pub async fn try_fetch_blob(
        &self,
        expected_sha256: &str,
        expected_size: u64,
        tmp_path: &Path,
    ) -> Option<(String, u64)> {
        let sha = expected_sha256.trim().to_ascii_lowercase();
        if !is_valid_sha256(&sha) {
            return None;
        }

        let mut peers = self.candidate_peers();
        // Prefer configured static / Hub same-account peers before unauthenticated UDP discovery.
        if self.udp_discovery_port > 0 {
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

        // Probe peers concurrently with a tight HEAD timeout; stream from the first hit.
        let mut probe_set = tokio::task::JoinSet::new();
        for peer in peers.into_iter().take(12) {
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

        let mut winner: Option<String> = None;
        while let Some(res) = probe_set.join_next().await {
            if let Ok(Some(peer)) = res {
                winner = Some(peer);
                probe_set.abort_all();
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
                tracing::debug!(peer = %peer, error = %e, "LAN P2P fetch failed; falling back to R2");
                None
            }
        }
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
            let Some(resp_sha) = parts.next() else { continue };
            let Some(port_s) = parts.next() else { continue };
            if !resp_sha.eq_ignore_ascii_case(sha256) {
                continue;
            }
            let Ok(port) = port_s.parse::<u16>() else { continue };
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

const MAX_PROXY_BODY_BYTES: usize = 8192;
const MAX_PROXY_BLOB_BYTES: u64 = 4 << 30;
const MAX_PROXY_CONNECTIONS: usize = 64;
const MAX_PROXY_UPSTREAM_FETCHES: usize = 8;
const MIRROR_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const MIRROR_RESPONSE_TIMEOUT: Duration = Duration::from_secs(120);
const MIN_LAN_BYTES_PER_SEC: u64 = 256 * 1024;
const MIN_UPSTREAM_BYTES_PER_SEC: u64 = 128 * 1024;

#[derive(Clone, Debug)]
pub struct CacheProxyOptions {
    pub listen: String,
    pub cache_dir: PathBuf,
    pub max_bytes: u64,
    pub allow_hosts: Vec<String>,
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
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(MIRROR_CONNECT_TIMEOUT)
        .build()
        .ok()?;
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
    let resp = tokio::time::timeout(
        MIRROR_RESPONSE_TIMEOUT,
        client.post(&url).json(&body).send(),
    )
    .await
    .ok()?
    .ok()?;
    if !resp.status().is_success() {
        tracing::debug!(mirror = %mirror_base, status = %resp.status(), "LAN blob mirror returned non-200; falling back");
        return None;
    }
    match tokio::time::timeout(
        total_budget,
        stream_verified_response(resp, tmp_path, &sha, expected_size, Duration::from_secs(30)),
    )
    .await
    {
        Ok(Ok((got_sha, size))) => {
            crate::telemetry::bytes("p2p_hit_bytes", size);
            tracing::info!(mirror = %mirror_base, sha256 = %&sha[..12], size_bytes = size, "Fetched artifact from LAN blob mirror");
            Some((got_sha, size))
        }
        Ok(Err(e)) => {
            let _ = tokio::fs::remove_file(tmp_path).await;
            tracing::debug!(mirror = %mirror_base, error = %e, "LAN blob mirror transfer failed; falling back");
            None
        }
        Err(_) => {
            let _ = tokio::fs::remove_file(tmp_path).await;
            tracing::debug!(mirror = %mirror_base, "LAN blob mirror transfer exceeded overall deadline; falling back");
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
    let allow = Arc::new(allow_hosts);
    let conn_sem = Arc::new(tokio::sync::Semaphore::new(MAX_PROXY_CONNECTIONS));
    let upstream_sem = Arc::new(tokio::sync::Semaphore::new(MAX_PROXY_UPSTREAM_FETCHES));
    let prune_dir = cache_dir.clone();
    let pruner = tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(300));
        tick.tick().await;
        loop {
            tick.tick().await;
            let dir = prune_dir.clone();
            let _ = tokio::task::spawn_blocking(move || crate::cache::prune_cache(&dir, max_bytes)).await;
        }
    });
    let server = tokio::spawn(async move {
        let _pruner_guard = pruner;
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                continue;
            };
            let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
                drop(stream);
                continue;
            };
            let cache = cache_dir.clone();
            let client = upstream.clone();
            let allow_c = allow.clone();
            let up_sem = upstream_sem.clone();
            tokio::spawn(async move {
                let _permit = permit;
                let _ = handle_cache_proxy_conn(stream, &cache, &client, &allow_c, &up_sem).await;
            });
        }
    });
    Ok(server)
}

async fn write_http_status(writer: &mut tokio::net::tcp::OwnedWriteHalf, status: &str, body: &str) -> anyhow::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    writer.write_all(resp.as_bytes()).await?;
    let _ = writer.shutdown().await;
    Ok(())
}

async fn handle_cache_proxy_conn(
    stream: TcpStream,
    cache_dir: &Path,
    upstream: &Client,
    allow_hosts: &[String],
    upstream_sem: &Arc<tokio::sync::Semaphore>,
) -> anyhow::Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader.take((MAX_HTTP_REQ_BYTES + MAX_PROXY_BODY_BYTES) as u64));
    let mut req_line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut req_line)).await??;
    if n == 0 {
        return Ok(());
    }
    let mut content_length: usize = 0;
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
            }
        }
    }

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    if method == "GET" && path == "/healthz" {
        return write_http_status(&mut writer, "200 OK", "ok").await;
    }

    if method == "GET" || method == "HEAD" {
        let Some(sha) = path.strip_prefix("/blobs/") else {
            return write_http_status(&mut writer, "404 Not Found", "not found").await;
        };
        if !is_valid_sha256(sha) {
            return write_http_status(&mut writer, "404 Not Found", "invalid sha256").await;
        }
        let fp = blob_path(cache_dir, sha);
        let Ok(mut file) = tokio::fs::File::open(&fp).await else {
            return write_http_status(&mut writer, "404 Not Found", "miss").await;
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
            let _ = tokio::time::timeout(write_budget, tokio::io::copy(&mut file, &mut writer)).await;
        }
        let _ = writer.shutdown().await;
        return Ok(());
    }

    if method == "POST" {
        let Some(sha) = path.strip_prefix("/fetch/") else {
            return write_http_status(&mut writer, "404 Not Found", "not found").await;
        };
        if !is_valid_sha256(sha) {
            return write_http_status(&mut writer, "400 Bad Request", "invalid sha256").await;
        }
        if content_length == 0 || content_length > MAX_PROXY_BODY_BYTES {
            return write_http_status(&mut writer, "400 Bad Request", "invalid body length").await;
        }
        let mut body_buf = vec![0u8; content_length];
        tokio::time::timeout(Duration::from_secs(5), reader.read_exact(&mut body_buf)).await??;
        let parsed: serde_json::Value = match serde_json::from_slice(&body_buf) {
            Ok(v) => v,
            Err(_) => return write_http_status(&mut writer, "400 Bad Request", "invalid json").await,
        };
        let Some(origin_url) = parsed["url"].as_str() else {
            return write_http_status(&mut writer, "400 Bad Request", "missing url").await;
        };
        let Some(size_bytes) = parsed["size_bytes"].as_u64().filter(|&n| n > 0 && n <= MAX_PROXY_BLOB_BYTES) else {
            return write_http_status(&mut writer, "400 Bad Request", "invalid size_bytes").await;
        };
        if let Err(e) = validate_proxy_origin_url(origin_url, allow_hosts) {
            return write_http_status(&mut writer, "403 Forbidden", &e.to_string()).await;
        }

        let sha_lc = sha.to_ascii_lowercase();
        let fp = blob_path(cache_dir, &sha_lc);
        if !fp.is_file() {
            // Separate proxy lock avoids deadlocking when a worker and cache-proxy share cache_dir on one host.
            let _lock = crate::cache::acquire_download_lock(crate::cache::proxy_lock_path(cache_dir, &sha_lc)).await?;
            if !fp.is_file() {
                let _up_permit = upstream_sem.acquire().await?;
                if !fp.is_file() {
                    if let Some(parent) = fp.parent() {
                        tokio::fs::create_dir_all(parent).await?;
                    }
                    let tmp = fp.with_added_extension("proxy.partial");
                    let upstream_budget = Duration::from_secs(
                        (size_bytes / MIN_UPSTREAM_BYTES_PER_SEC)
                            .saturating_add(60)
                            .max(60),
                    );
                    let fetch_res = tokio::time::timeout(upstream_budget, async {
                        let resp = upstream.get(origin_url).send().await?;
                        if !resp.status().is_success() {
                            anyhow::bail!("upstream HTTP {}", resp.status());
                        }
                        stream_verified_response(resp, &tmp, &sha_lc, size_bytes, Duration::from_secs(60)).await
                    })
                    .await;
                    match fetch_res {
                        Ok(Ok(_)) => {
                            if tokio::fs::rename(&tmp, &fp).await.is_err() {
                                let _ = tokio::fs::remove_file(&tmp).await;
                            }
                        }
                        Ok(Err(e)) => {
                            let _ = tokio::fs::remove_file(&tmp).await;
                            tracing::warn!(sha256 = %&sha_lc[..12], error = %e, "cache-proxy upstream fetch failed");
                            return write_http_status(&mut writer, "502 Bad Gateway", "upstream fetch failed").await;
                        }
                        Err(_) => {
                            let _ = tokio::fs::remove_file(&tmp).await;
                            tracing::warn!(sha256 = %&sha_lc[..12], "cache-proxy upstream fetch timed out");
                            return write_http_status(&mut writer, "504 Gateway Timeout", "upstream fetch timed out").await;
                        }
                    }
                }
            }
        }

        let Ok(mut file) = tokio::fs::File::open(&fp).await else {
            return write_http_status(&mut writer, "502 Bad Gateway", "cache read failed").await;
        };
        let len = file.metadata().await?.len();
        if len != size_bytes {
            let _ = tokio::fs::remove_file(&fp).await;
            return write_http_status(&mut writer, "502 Bad Gateway", "cached size mismatch").await;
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

    write_http_status(&mut writer, "405 Method Not Allowed", "method not allowed").await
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
        stream_verified_response(resp, tmp_path, expected_sha256, expected_size, PEER_STALL_TIMEOUT),
    )
    .await?
}

async fn serve_http_blobs(listener: TcpListener, cache_dir: PathBuf) {
    let conn_sem = Arc::new(tokio::sync::Semaphore::new(MAX_PROXY_CONNECTIONS));
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            continue;
        };
        let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let cache = cache_dir.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = handle_http_conn(stream, &cache).await;
        });
    }
}

async fn handle_http_conn(stream: TcpStream, cache_dir: &Path) -> anyhow::Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader.take(MAX_HTTP_REQ_BYTES as u64));
    let mut req_line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut req_line)).await??;
    if n == 0 {
        return Ok(());
    }
    // Drain request headers cleanly (bounded by reader.take).
    let mut line = String::new();
    loop {
        line.clear();
        let read = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line)).await??;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let is_head = method == "HEAD";
    if method != "GET" && !is_head {
        writer
            .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await?;
        return Ok(());
    }
    let Some(sha) = path.strip_prefix("/blobs/") else {
        writer
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await?;
        return Ok(());
    };
    if !is_valid_sha256(sha) {
        writer
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await?;
        return Ok(());
    }
    let fp = blob_path(cache_dir, sha);
    let Ok(mut file) = tokio::fs::File::open(&fp).await else {
        writer
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await?;
        return Ok(());
    };
    let len = file.metadata().await?.len();
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
    );
    writer.write_all(header.as_bytes()).await?;
    if !is_head {
        let write_budget = Duration::from_secs(
            (len / MIN_LAN_BYTES_PER_SEC).saturating_add(15).max(30),
        );
        let _ = tokio::time::timeout(write_budget, tokio::io::copy(&mut file, &mut writer)).await;
    }
    let _ = writer.shutdown().await;
    Ok(())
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
        let Some(sha) = parts.next() else { continue };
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
            },
        )
        .await
        .expect("fetcher starts");

        // Verified hit from peer.
        let out = client_dir.path().join("fetched.zst");
        let res = fetcher.try_fetch_blob(&sha, payload.len() as u64, &out).await;
        assert_eq!(res, Some((sha.clone(), payload.len() as u64)));
        assert_eq!(std::fs::read(&out).unwrap(), payload);

        // Tampered blob on peer must be rejected and cleaned up (allowing clean R2 fallback).
        std::fs::write(&peer_blob, b"TAMPERED-p2p-verified-bf16-weights-bl").unwrap();
        let bad_out = client_dir.path().join("bad.zst");
        let bad = fetcher
            .try_fetch_blob(&sha, payload.len() as u64, &bad_out)
            .await;
        assert!(bad.is_none());
        assert!(!bad_out.exists());

        // Missing blob returns None cleanly.
        let miss = fetcher
            .try_fetch_blob(&"ff".repeat(32), 16, &client_dir.path().join("miss.zst"))
            .await;
        assert!(miss.is_none());

        fetcher.shutdown();
        peer.shutdown();
    }

    #[tokio::test]
    async fn cache_proxy_singleflight_fetches_origin_once_and_rejects_disallowed_hosts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let payload = b"tengen-lan-cache-proxy-pull-through-blob".to_vec();
        let sha = hex::encode(Sha256::digest(&payload));

        // Mock slow R2 origin that counts hits.
        let origin_hits = Arc::new(AtomicUsize::new(0));
        let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_port = origin_listener.local_addr().unwrap().port();
        let origin_hits_c = origin_hits.clone();
        let payload_c = payload.clone();
        let origin_task = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = origin_listener.accept().await else {
                    break;
                };
                origin_hits_c.fetch_add(1, Ordering::SeqCst);
                let body = payload_c.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 512];
                    let _ = stream.read(&mut buf).await;
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes()).await;
                    let _ = stream.write_all(&body).await;
                });
            }
        });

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
        let origin_url = format!("http://127.0.0.1:{origin_port}/models/r1.pt.zst?X-Amz-Signature=abc");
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

        proxy_handle.abort();
        origin_task.abort();
    }
}
