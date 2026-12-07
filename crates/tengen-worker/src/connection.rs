use anyhow::{anyhow, Result};
use reqwest::{header, RequestBuilder, Response, StatusCode};
use serde::de::DeserializeOwned;
use std::future::Future;
use std::time::{Duration, SystemTime};
use tengen_protocol::{IDLE_MAX_SECS, IDLE_MIN_SECS, LEASE_TTL_SECS};
use tokio::time::Instant;

pub enum Failure {
    Retry(anyhow::Error, Duration),
    Stop(anyhow::Error),
}

pub fn transient(status: StatusCode) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

pub fn fatal_hub_error(e: &anyhow::Error) -> bool {
    matches!(e.downcast_ref::<StatusCode>().map(StatusCode::as_u16), Some(401 | 403 | 426))
}

pub fn obsolete_task(e: &anyhow::Error) -> bool {
    matches!(e.downcast_ref::<StatusCode>().map(StatusCode::as_u16), Some(404 | 409))
}

pub fn is_conflict(e: &anyhow::Error) -> bool {
    matches!(e.downcast_ref::<StatusCode>(), Some(&StatusCode::CONFLICT))
}

/// The Hub refused the request with this error code (`{"error": code}`).
pub fn refused_with(e: &anyhow::Error, code: &str) -> bool {
    e.downcast_ref::<StatusCode>().is_some() && e.to_string().contains(&format!("\"{code}\""))
}

pub fn retry_after(response: &Response) -> Duration {
    let Some(raw) = response
        .headers()
        .get(header::RETRY_AFTER)
        .and_then(|h| h.to_str().ok())
    else {
        return Duration::ZERO;
    };
    if let Ok(n) = raw.trim().parse::<u64>() {
        return Duration::from_secs(n);
    }
    httpdate::parse_http_date(raw)
        .ok()
        .and_then(|s| s.duration_since(SystemTime::now()).ok())
        .unwrap_or_default()
}

fn jitter() -> f64 {
    0.8 + 0.4 * ((getrandom::u64().unwrap_or(u64::MAX / 2) >> 11) as f64 / (1u64 << 53) as f64)
}

pub fn idle_wait(seconds: u64) -> Duration {
    Duration::from_secs_f64(seconds.clamp(IDLE_MIN_SECS, IDLE_MAX_SECS) as f64 * jitter())
}

pub fn expiry(raw: &str) -> Result<Instant> {
    let t = chrono::DateTime::parse_from_rfc3339(raw)?;
    let time = SystemTime::from(t)
        .duration_since(SystemTime::now())
        .unwrap_or_default();
    Ok(Instant::now() + time.min(Duration::from_secs(LEASE_TTL_SECS)))
}

pub async fn retry<T, F, Fut>(mut operation: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = std::result::Result<T, Failure>>,
{
    let mut backoff: u64 = 1;
    loop {
        match operation().await {
            Ok(v) => return Ok(v),
            Err(Failure::Stop(e)) => return Err(e),
            Err(Failure::Retry(e, minimum)) => {
                let wait =
                    Duration::from_secs_f64((backoff as f64 * jitter()).min(300.)).max(minimum);
                tracing::warn!(seconds=wait.as_secs_f64(),error=%e,"Retrying transfer");
                let started=Instant::now();
                tokio::time::sleep(wait).await;
                crate::telemetry::retried(started.elapsed().as_secs_f64());
                backoff = (backoff * 2).min(300);
            }
        }
    }
}

pub async fn send_file(request: RequestBuilder) -> std::result::Result<Response, Failure> {
    checked(request, false).await
}

pub async fn send_checked(
    request: RequestBuilder,
    include_body: bool,
) -> std::result::Result<Response, Failure> {
    checked(request, include_body).await
}

async fn checked(
    request: RequestBuilder,
    include_body: bool,
) -> std::result::Result<Response, Failure> {
    let resp = request
        .send()
        .await
        .map_err(|e| Failure::Retry(e.without_url().into(), Duration::ZERO))?;
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let after = retry_after(&resp);
    let retryable = transient(status);
    let msg = if include_body {
        crate::telemetry::safe_diagnostic(&resp.text().await.unwrap_or_default())
    } else {
        String::new()
    };
    let e = if include_body {
        let guidance = match status.as_u16() {
            401 => " Run tengen login with a valid worker key.",
            403 => " Ask the administrator to check account approval, node status and granted roles.",
            426 => " Upgrade and rebuild tengen before joining again.",
            _ => "",
        };
        anyhow::Error::msg(status).context(format!("Hub HTTP {status}: {msg}.{guidance}"))
    } else {
        anyhow!("Object download refused (HTTP {status})")
    };
    Err(if retryable {
        Failure::Retry(e, after)
    } else {
        Failure::Stop(e)
    })
}

pub async fn json_once<T: DeserializeOwned>(
    req: RequestBuilder,
) -> std::result::Result<T, Failure> {
    let response = checked(req, true).await?;
    let bytes = response
        .bytes()
        .await
        .map_err(|e| Failure::Retry(e.without_url().into(), Duration::ZERO))?;
    serde_json::from_slice(&bytes).map_err(|e| {
        if e.is_eof() {
            Failure::Retry(e.into(), Duration::ZERO)
        } else {
            Failure::Stop(e.into())
        }
    })
}

pub async fn json<T: DeserializeOwned, F: FnMut() -> RequestBuilder>(mut make: F) -> Result<T> {
    retry(|| json_once(make())).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    #[tokio::test]
    async fn idle_hour_uses_hub_advice() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/lease", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = [0; 1024];
                stream.read(&mut request).await.unwrap();
                let payload = r#"{"lease":null,"retry_after_sec":120,"reason":"idle"}"#;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                            payload.len(),
                            payload
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
            }
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut elapsed = Duration::ZERO;
        let mut count = 0;
        while elapsed < Duration::from_secs(3600) {
            let r: tengen_protocol::TaskLeaseResponse = json(|| client.post(&url)).await.unwrap();
            elapsed += idle_wait(r.retry_after_sec);
            count += 1;
        }
        server.abort();
        assert!((25..=38).contains(&count));
        println!("Idle hour (virtual clock, loopback Hub): {count} lease requests");
    }

    #[test]
    fn idle_wait_respects_fast_learner_retry_after() {
        for _ in 0..64 {
            let fast = idle_wait(2).as_secs_f64();
            assert!((1.6..=2.4).contains(&fast), "unexpected fast wait: {fast}");
            let clamped_low = idle_wait(0).as_secs_f64();
            assert!(
                (0.8..=1.2).contains(&clamped_low),
                "unexpected min-clamped wait: {clamped_low}"
            );
            let clamped_high = idle_wait(300).as_secs_f64();
            assert!(
                (96.0..=144.0).contains(&clamped_high),
                "unexpected max-clamped wait: {clamped_high}"
            );
        }
    }
}
