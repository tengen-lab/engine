use anyhow::{anyhow, bail, ensure, Context, Result};
use futures_util::{future::join_all, StreamExt};
use reqwest::{Client, Url};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{path::Path, sync::LazyLock, time::Duration};
use tokio::{
    io::AsyncWriteExt,
    time::{timeout, Instant},
};

#[derive(Deserialize)]
pub struct FileSpec {
    pub name: String,
    pub filename: String,
    #[serde(default)]
    pub path: String,
    pub sha256: String,
    pub size: u64,
    #[serde(default)]
    pub flavors: Vec<String>,
}
#[derive(Deserialize)]
pub struct Catalog {
    pub cpython: FileSpec,
    pub wheels: Vec<FileSpec>,
}
pub static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../release/locks/downloads.json"))
        .expect("bundled download metadata")
});
#[derive(Deserialize)]
struct Indexes {
    cn: Vec<String>,
    global: Vec<String>,
}
#[derive(Deserialize)]
struct Sources {
    release: Vec<String>,
    pypi: Indexes,
    torch: Indexes,
}
static SOURCES: LazyLock<Sources> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../release/sources.json")).expect("bundled sources")
});

pub fn release_sources() -> Result<Vec<Url>> {
    let configured = std::env::var("TENGEN_RELEASE_BASE")
        .ok()
        .filter(|s| !s.is_empty());
    let values = configured.map_or_else(|| SOURCES.release.clone(), |s| vec![s]);
    values
        .into_iter()
        .map(|s| {
            let s = s.replace(
                "{repository}",
                include_str!("../../../release/repository").trim(),
            );
            let u = Url::parse(&format!("{}/", s.trim_end_matches('/')))?;
            ensure!(
                u.scheme() == "https"
                    || (u.scheme() == "http"
                        && matches!(u.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))),
                "A release mirror must use HTTPS or loopback"
            );
            Ok(u)
        })
        .collect()
}

pub fn client() -> Result<Client> {
    Ok(Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(45))
        .build()?)
}

pub async fn release_file(
    c: &Client,
    sources: &[Url],
    tag: &str,
    name: &str,
    size: u64,
    sha: &str,
    dest: &Path,
) -> Result<()> {
    let mut last = anyhow!("No release source");
    for site in sources {
        let url = site.join(&format!("download/{tag}/{name}"))?;
        eprintln!(
            "Downloading {name} ({size} bytes) from {}",
            site.host_str().unwrap_or("")
        );
        let result = async {
            let response = c
                .get(url)
                .send()
                .await
                .map_err(|e| e.without_url())?
                .error_for_status()
                .map_err(|e| e.without_url())?;
            let mut body = response.bytes_stream();
            let mut output = tokio::io::BufWriter::new(tokio::fs::File::create(dest).await?);
            let mut hash = Sha256::new();
            let mut count = 0;
            let start = Instant::now();
            let mut update = start;
            while let Some(chunk) = body.next().await {
                let bytes = chunk.map_err(|e| e.without_url())?;
                count += bytes.len() as u64;
                ensure!(count <= size, "{name} exceeds signed size");
                output.write_all(&bytes).await?;
                hash.update(&bytes);
                if update.elapsed() >= Duration::from_secs(4) {
                    let speed = count as f64 / start.elapsed().as_secs_f64();
                    eprintln!(
                        "{name}: {count}/{size} bytes, {:.2} MB/s, ETA {:.0}s",
                        speed / 1e6,
                        (size - count) as f64 / speed
                    );
                    update = Instant::now();
                }
            }
            output.flush().await?;
            ensure!(
                count == size && hex::encode(hash.finalize()) == sha,
                "{name} differs from signed size or SHA-256"
            );
            Ok(())
        }
        .await;
        match result {
            Ok(()) => return Ok(()),
            Err(e) => {
                eprintln!("{}: {e}", site.host_str().unwrap_or("source"));
                last = e;
            }
        }
    }
    Err(last)
}

pub fn cold_runtime_bytes(flavor: &str) -> u64 {
    CATALOG.cpython.size
        + CATALOG
            .wheels
            .iter()
            .filter(|w| w.flavors.iter().any(|s| s == flavor))
            .map(|w| w.size)
            .sum::<u64>()
}

fn user_var(keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| std::env::var(key).ok().filter(|s| !s.trim().is_empty()))
}
pub struct Selection {
    pub primary: String,
    pub extra: String,
}
struct Score {
    url: String,
    speed: f64,
    first_byte: Option<Duration>,
}
async fn probe(c: &Client, index: String, f: &FileSpec) -> Score {
    const SAMPLE: u64 = 1 << 20;
    let mut count = 0;
    let mut started = None;
    let mut first_byte = None;
    let probe = async {
        let page = Url::parse(&format!("{}/{}/", index.trim_end_matches('/'), f.name))?;
        let res = c
            .get(page)
            .header("Accept", "text/html")
            .send()
            .await?
            .error_for_status()?;
        let landed = res.url().clone();
        let html = res.text().await?;
        static HREF: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r#"(?i)\bhref\s*=\s*["']([^"']+)["']"#).unwrap());
        let url = HREF
            .captures_iter(&html)
            .filter_map(|cap| landed.join(&cap[1].replace("&amp;", "&")).ok())
            .find(|u| {
                u.path()
                    .rsplit('/')
                    .next()
                    .unwrap_or("")
                    .replace("%2B", "+")
                    .replace("%2b", "+")
                    == f.filename
            })
            .context("Pinned wheel absent from index")?;
        let begin = Instant::now();
        started = Some(begin);
        let res = c
            .get(url)
            .header("Range", format!("bytes=0-{}", SAMPLE - 1))
            .header("Accept-Encoding", "identity")
            .send()
            .await?
            .error_for_status()?;
        if res.status() == reqwest::StatusCode::PARTIAL_CONTENT {
            ensure!(
                res.headers()
                    .get("Content-Range")
                    .and_then(|v| v.to_str().ok())
                    == Some(format!("bytes 0-{}/{}", SAMPLE - 1, f.size).as_str()),
                "Unexpected sample range"
            );
        } else {
            ensure!(
                res.content_length() == Some(f.size),
                "Unexpected wheel response"
            )
        }
        let mut body = res.bytes_stream();
        while count < SAMPLE {
            let Some(bytes) = body.next().await else {
                break;
            };
            let bytes = bytes?;
            if bytes.is_empty() {
                continue;
            }
            first_byte.get_or_insert(begin.elapsed());
            count = (count + bytes.len() as u64).min(SAMPLE);
        }
        Ok::<_, anyhow::Error>(())
    };
    let ok = !matches!(timeout(Duration::from_secs(2), probe).await, Ok(Err(_)));
    let speed = if ok {
        started.map_or(0., |t: Instant| {
            count as f64 / t.elapsed().as_secs_f64().max(0.001)
        })
    } else {
        0.
    };
    Score {
        url: index,
        speed,
        first_byte,
    }
}
async fn rank(
    c: &Client,
    group: &str,
    indexes: &Indexes,
    flavor: &str,
    mode: Option<&str>,
    f: &FileSpec,
    bytes: u64,
) -> Vec<String> {
    let sites = indexes
        .cn
        .iter()
        .filter(|_| mode != Some("global"))
        .chain(indexes.global.iter().filter(|_| mode != Some("cn")));
    let mut probes = join_all(sites.map(|s| probe(c, s.replace("{flavor}", flavor), f))).await;
    probes.sort_by(|a, b| b.speed.total_cmp(&a.speed));
    if let Some(s) = probes.first() {
        if s.speed > 0. {
            eprintln!(
                "{group}: {} (first byte {:.0}ms, {:.2} MB/s, {:.1} MB, estimated {:.0}s)",
                s.url,
                s.first_byte.unwrap().as_secs_f64() * 1000.,
                s.speed / 1e6,
                bytes as f64 / 1e6,
                bytes as f64 / s.speed
            );
        } else {
            eprintln!("{group}: probe timed out; trying {}", s.url);
        }
    }
    probes.into_iter().map(|s| s.url).collect()
}
pub async fn index_order(flavor: &str) -> Result<Vec<Selection>> {
    let primary = user_var(&["UV_DEFAULT_INDEX", "UV_INDEX_URL", "PIP_INDEX_URL"]);
    let extra = user_var(&["UV_INDEX", "UV_EXTRA_INDEX_URL", "PIP_EXTRA_INDEX_URL"]);
    if let Some(extra) = extra {
        eprintln!("Using configured uv/pip indexes; retaining the caller's source selection");
        return Ok(vec![Selection {
            primary: primary.unwrap_or_else(|| "https://pypi.org/simple".into()),
            extra,
        }]);
    }
    let mode = std::env::var("TENGEN_MIRROR").ok();
    if !matches!(mode.as_deref(), None | Some("global" | "cn")) {
        bail!("TENGEN_MIRROR must be cn or global")
    }
    let wheels: Vec<_> = CATALOG
        .wheels
        .iter()
        .filter(|w| w.flavors.iter().any(|s| s == flavor))
        .collect();
    let torch = wheels
        .iter()
        .find(|f| f.name == "torch")
        .context("Unknown torch flavor")?;
    let pkg = wheels
        .iter()
        .find(|f| {
            f.name
                == if flavor == "cpu" {
                    "numpy"
                } else if flavor == "cu124" {
                    "nvidia-cublas-cu12"
                } else {
                    "nvidia-cublas-cu11"
                }
        })
        .unwrap();
    let c = client()?;
    let (py, torch) = tokio::join!(
        async {
            if let Some(index) = primary {
                vec![index]
            } else {
                rank(
                    &c,
                    "PyPI",
                    &SOURCES.pypi,
                    flavor,
                    mode.as_deref(),
                    pkg,
                    wheels
                        .iter()
                        .filter(|w| w.name != "torch")
                        .map(|w| w.size)
                        .sum(),
                )
                .await
            }
        },
        rank(
            &c,
            "PyTorch",
            &SOURCES.torch,
            flavor,
            mode.as_deref(),
            torch,
            torch.size
        )
    );
    let mut order = vec![Selection {
        primary: py[0].clone(),
        extra: torch[0].clone(),
    }];
    if py.len() > 1 || torch.len() > 1 {
        order.push(Selection {
            primary: py.get(1).unwrap_or(&py[0]).clone(),
            extra: torch.get(1).unwrap_or(&torch[0]).clone(),
        });
    }
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn catalog_matches_all_environment_locks() {
        for (flavor, text) in [
            ("cpu", include_str!("../../../release/locks/cpu.txt")),
            ("cu118", include_str!("../../../release/locks/cu118.txt")),
            ("cu124", include_str!("../../../release/locks/cu124.txt")),
        ] {
            let lock = text.replace("\\\n", " ");
            let files: Vec<_> = CATALOG
                .wheels
                .iter()
                .filter(|f| f.flavors.iter().any(|s| s == flavor))
                .collect();
            assert_eq!(
                files.len(),
                lock.lines().filter(|s| s.contains("==")).count()
            );
            for f in &files {
                let line = lock
                    .lines()
                    .find(|l| l.starts_with(&format!("{}==", f.name)))
                    .unwrap();
                assert!(f.size > 0 && line.contains(&format!("--hash=sha256:{}", f.sha256)));
            }
            assert_eq!(files.iter().any(|w| w.name == "ziglang"), flavor != "cpu");
        }
    }

    #[tokio::test]
    async fn release_falls_back_after_a_damaged_primary_object() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let urls = ["primary/", "backup/"].map(|p| Url::parse(&format!("{base}/{p}")).unwrap());
        let server = std::thread::spawn(move || {
            for (prefix, bytes) in [("primary", b"bad"), ("backup", b"yes")] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0; 1024];
                let len = stream.read(&mut req).unwrap();
                assert!(String::from_utf8_lossy(&req[..len])
                    .starts_with(&format!("GET /{prefix}/download/v0.2.0/object ")));
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 3\r\n\r\n"
                )
                .unwrap();
                stream.write_all(bytes).unwrap();
            }
        });
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("object");
        let c = Client::builder().no_proxy().build().unwrap();
        release_file(
            &c,
            &urls,
            "v0.2.0",
            "object",
            3,
            &hex::encode(Sha256::digest(b"yes")),
            &dest,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(dest).unwrap(), b"yes");
        server.join().unwrap();
    }

    #[tokio::test]
    async fn probes_use_the_wheel_link_and_measure_body_bytes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            for (i, stream) in listener.incoming().take(2).enumerate() {
                let mut stream = stream.unwrap();
                let mut req = [0; 2048];
                let len = stream.read(&mut req).unwrap();
                let req = String::from_utf8_lossy(&req[..len]).to_ascii_lowercase();
                if i == 0 {
                    assert!(req.starts_with("get /simple/pkg/ "));
                    let html = r#"<a href="/data/pkg+cpu.whl">download</a>"#;
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{html}",
                        html.len()
                    )
                    .unwrap();
                } else {
                    assert!(
                        req.contains("range: bytes=0-1048575")
                            && req.starts_with("get /data/pkg+cpu.whl ")
                    );
                    write!(stream,"HTTP/1.1 206 Partial Content\r\nConnection: close\r\nContent-Range: bytes 0-1048575/2097152\r\nContent-Length: 1048576\r\n\r\n").unwrap();
                    stream.write_all(&vec![42; 1 << 20]).unwrap();
                }
            }
        });
        let f = FileSpec {
            name: "pkg".into(),
            filename: "pkg+cpu.whl".into(),
            path: String::new(),
            sha256: String::new(),
            size: 2 << 20,
            flavors: vec![],
        };
        let c = Client::builder().no_proxy().build().unwrap();
        let score = probe(&c, format!("{base}/simple"), &f).await;
        assert!(score.speed > 0. && score.first_byte.is_some());
        server.join().unwrap();
    }
}
