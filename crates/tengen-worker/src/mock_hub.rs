//! A loopback HTTP/1.1 server for tests of Hub exchanges: it records every request and answers through a handler.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tengen_protocol::TaskLease;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

#[derive(Clone, Debug)]
pub(crate) struct Recorded {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

impl Recorded {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

pub(crate) struct Reply {
    pub status: u16,
    pub body: Vec<u8>,
    pub delay: Duration,
}

impl Reply {
    pub fn json(value: Value) -> Self {
        Self { status: 200, body: serde_json::to_vec(&value).unwrap(), delay: Duration::ZERO }
    }
    pub fn status(status: u16) -> Self {
        Self { status, body: b"{}".to_vec(), delay: Duration::ZERO }
    }
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = status;
        self
    }
    pub fn after(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }
}

type Handler = Arc<dyn Fn(&Recorded) -> Reply + Send + Sync>;

pub(crate) struct MockHub {
    pub url: String,
    requests: Arc<Mutex<Vec<Recorded>>>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for MockHub {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl MockHub {
    pub async fn start(handler: impl Fn(&Recorded) -> Reply + Send + Sync + 'static) -> Self {
        let handler: Handler = Arc::new(handler);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        let server = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let handler = Arc::clone(&handler);
                let log = Arc::clone(&log);
                tokio::spawn(async move {
                    let (read, mut write) = stream.into_split();
                    let mut reader = BufReader::new(read);
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let mut parts = line.split_whitespace();
                    let method = parts.next().unwrap_or_default().to_owned();
                    let path = parts.next().unwrap_or_default().to_owned();
                    let (mut length, mut chunked) = (0usize, false);
                    loop {
                        let mut header = String::new();
                        if reader.read_line(&mut header).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let header = header.trim_end();
                        if header.is_empty() {
                            break;
                        }
                        let lower = header.to_ascii_lowercase();
                        if let Some(v) = lower.strip_prefix("content-length:") {
                            length = v.trim().parse().unwrap_or(0);
                        }
                        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                            chunked = true;
                        }
                    }
                    let mut body = Vec::new();
                    if chunked {
                        loop {
                            let mut size = String::new();
                            if reader.read_line(&mut size).await.unwrap_or(0) == 0 {
                                return;
                            }
                            let n = usize::from_str_radix(size.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
                            let mut chunk = vec![0; n + 2];
                            if reader.read_exact(&mut chunk).await.is_err() {
                                return;
                            }
                            body.extend_from_slice(&chunk[..n]);
                            if n == 0 {
                                break;
                            }
                        }
                    } else {
                        body.resize(length, 0);
                        if reader.read_exact(&mut body).await.is_err() {
                            return;
                        }
                    }
                    let request = Recorded { method, path, body };
                    log.lock().unwrap().push(request.clone());
                    let reply = handler(&request);
                    tokio::time::sleep(reply.delay).await;
                    let head = format!(
                        "HTTP/1.1 {} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        reply.status,
                        reply.body.len()
                    );
                    let _ = write.write_all(head.as_bytes()).await;
                    let _ = write.write_all(&reply.body).await;
                    let _ = write.shutdown().await;
                });
            }
        });
        Self { url, requests, server }
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }

    /// Requests whose path ends with `suffix`, in arrival order.
    pub fn calls(&self, suffix: &str) -> Vec<Recorded> {
        self.requests().into_iter().filter(|r| r.path.ends_with(suffix)).collect()
    }
}

pub(crate) fn expiry_in(secs: i64) -> String {
    (chrono::Utc::now() + chrono::Duration::seconds(secs)).to_rfc3339()
}

/// A learning lease of run `r1` starting at `from_round`.
pub(crate) fn learn_lease(id: &str, from_round: i64, session: Option<&str>, heartbeat: u64) -> TaskLease {
    serde_json::from_value(json!({
        "lease_id": id, "run_id": "r1", "expires_at": expiry_in(600), "heartbeat_interval_sec": heartbeat,
        "payload": {
            "kind": "learn_round", "verify_models": [], "from_round": from_round, "target_round": from_round + 1,
            "shards": [], "resume_download": null, "upload_resume": false, "is_milestone": false,
            "session_id": session, "config_overrides": {},
            "run": {
                "epoch": 3, "id": "r1", "title": "Run", "game": "xiangqi", "arm": "XQ_b6c512", "seed": 1,
                "status": "active", "current_round": from_round, "target_rounds": 0, "samples_per_round": 65536,
                "reuse": 4, "sample_credit": 0, "milestone_interval": 16, "max_model_lag_rounds": 32,
                "total_evals": 0, "total_games": 0, "total_rows": 0
            }
        }
    }))
    .unwrap()
}

/// Grants every upload to `/put/{lease_id}` and accepts the PUT; `None` for other requests.
pub(crate) fn grant_uploads(r: &Recorded) -> Option<Reply> {
    if r.path.ends_with("/uploads") {
        let lease = r.path.rsplit('/').nth(1).unwrap_or("x");
        return Some(Reply::json(json!({"url": format!("/put/{lease}"), "headers": {}, "expires_in": 60})));
    }
    (r.method == "PUT").then(|| Reply::status(200))
}

/// Pseudo-random bfloat16-like weights, and a copy with a fifth of them moved by one unit.
pub(crate) fn weights_pair(seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut state = seed | 1;
    let (mut base, mut next) = (Vec::new(), Vec::new());
    for i in 0..128 * 1024 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let w = u16::from_le_bytes([(state >> 8) as u8, 0x3c + (state & 3) as u8]);
        base.extend_from_slice(&w.to_le_bytes());
        next.extend_from_slice(&(if i % 5 == 0 { w.wrapping_add(1) } else { w }).to_le_bytes());
    }
    (base, next)
}

/// Put the compressed `raw` weights in the local cache as a delta anchor, as an earlier full upload would.
pub(crate) fn cached_anchor(dir: &std::path::Path, cache_dir: &std::path::Path, raw: &[u8]) -> tengen_protocol::DeltaBaseHint {
    use sha2::{Digest, Sha256};
    let raw_path = dir.join("anchor.safetensors");
    let wire_path = dir.join("anchor.zst");
    std::fs::write(&raw_path, raw).unwrap();
    crate::artifacts::compress(&raw_path, &wire_path, tengen_protocol::ArtifactKind::ActorModel).unwrap();
    let wire = std::fs::read(&wire_path).unwrap();
    let sha256 = hex::encode(Sha256::digest(&wire));
    let blob = crate::cache::cache_blob_path(cache_dir, &sha256);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(blob, &wire).unwrap();
    tengen_protocol::DeltaBaseHint { round: 1, sha256, size_bytes: wire.len() as u64 }
}
