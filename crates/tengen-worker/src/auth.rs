use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use serde::Deserialize;
use std::path::Path;
use tengen_protocol::{RegisterNodeRequest, RegisterNodeResponse, WorkerRole};

use crate::config::{collect_capabilities, normalize_hub_url, WorkerConfig};

#[derive(Debug, Deserialize)]
struct DeviceCodeResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    #[serde(default = "default_expires")]
    expires_in: u64,
    #[serde(default = "default_interval")]
    interval: u64,
}

fn default_expires() -> u64 {
    600
}
fn default_interval() -> u64 {
    5
}

#[derive(Debug, Deserialize)]
struct DeviceTokenSuccess {
    access_token: String,
    user: Option<DeviceUser>,
}

#[derive(Debug, Deserialize)]
struct DeviceUser {
    email: String,
    name: String,
}

#[derive(Debug, Deserialize)]
struct DeviceTokenErr {
    error: String,
    error_description: Option<String>,
}

pub async fn cmd_login(
    config_path: &Path,
    hub_url_arg: Option<&str>,
    token_arg: Option<&str>,
    node_name_arg: Option<&str>,
    roles: Vec<WorkerRole>,
    python_bin: &str,
    external_engines: Vec<String>,
) -> Result<()> {
    let mut cfg = WorkerConfig::load_or_init(config_path, hub_url_arg)?;
    if let Some(hub) = hub_url_arg {
        cfg.hub_url = normalize_hub_url(hub);
    }
    if let Some(name) = node_name_arg {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            cfg.node_name = trimmed.to_string();
        }
    }

    let client = Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;

    if let Some(tok) = token_arg {
        let cleaned = tok.trim();
        if cleaned.is_empty() {
            return Err(anyhow!("Provided --token is empty"));
        }
        cfg.api_token = cleaned.to_string();
    } else {
        let code_url = format!("{}/api/auth/device/code", cfg.hub_url);
        let resp = client
            .post(&code_url)
            .json(&serde_json::json!({
                "client_id": "tengen-worker",
                "scope": "worker:all"
            }))
            .send()
            .await
            .with_context(|| format!("Failed to reach Hub at {code_url}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Device login initiation failed (HTTP {status}): {body}\nTip: You can also create an API key in the web UI and run `tengen login --hub {} --token <KEY>`.",
                cfg.hub_url
            ));
        }
        let dc: DeviceCodeResponse = resp.json().await?;
        let verify_link = dc
            .verification_uri_complete
            .as_deref()
            .unwrap_or(&dc.verification_uri);

        println!("请在浏览器打开以下链接完成节点授权 / Open this URL to authorize this worker:");
        println!("  URL : {verify_link}");
        println!("  授权码 / Code : {}", dc.user_code);
        println!("等待浏览器确认（最长 {} 秒）...", dc.expires_in);

        let token_url = format!("{}/api/auth/device/token", cfg.hub_url);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(dc.expires_in);
        let mut interval_s = dc.interval.max(2);

        loop {
            if std::time::Instant::now() >= deadline {
                return Err(anyhow!("Device authorization timed out before approval"));
            }
            tokio::time::sleep(std::time::Duration::from_secs(interval_s)).await;
            let poll_resp = client
                .post(&token_url)
                .json(&serde_json::json!({
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": dc.device_code,
                    "client_id": "tengen-worker"
                }))
                .send()
                .await?;
            let status = poll_resp.status();
            let text = poll_resp.text().await?;
            if status.is_success() {
                let ok: DeviceTokenSuccess = serde_json::from_str(&text)
                    .with_context(|| format!("Unexpected token payload: {text}"))?;
                cfg.api_token = ok.access_token;
                if let Some(u) = ok.user {
                    println!("已绑定账号 / Authenticated as: {} <{}>", u.name, u.email);
                }
                break;
            }
            if let Ok(err) = serde_json::from_str::<DeviceTokenErr>(&text) {
                match err.error.as_str() {
                    "authorization_pending" => continue,
                    "slow_down" => {
                        interval_s = (interval_s + 2).min(15);
                        continue;
                    }
                    "access_denied" => {
                        return Err(anyhow!(
                            "授权被拒绝（账号可能尚未通过管理员审批或未验证）：{}",
                            err.error_description.unwrap_or_default()
                        ));
                    }
                    "expired_token" => {
                        return Err(anyhow!("授权码已过期，请重新运行 `tengen login`"));
                    }
                    other => {
                        return Err(anyhow!(
                            "Device login failed ({other}): {}",
                            err.error_description.unwrap_or(text)
                        ));
                    }
                }
            }
        }
    }

    let reg = register_node(&client, &mut cfg, &roles, python_bin, external_engines).await?;
    cfg.save(config_path)?;

    println!("节点注册成功 / Node registered:");
    println!("  Config      : {}", config_path.display());
    println!("  Hub         : {}", cfg.hub_url);
    println!("  Node ID     : {}", reg.node_id);
    println!("  Node Name   : {}", cfg.node_name);
    println!("  Owner       : {}", reg.owner_name);
    println!("  Approval    : {}", reg.approval_status);
    println!("  Can Learn   : {}", reg.can_learn);
    println!(
        "  Allowed     : {}",
        reg.allowed_roles
            .iter()
            .map(|r| r.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}

pub async fn register_node(
    client: &Client,
    cfg: &mut WorkerConfig,
    roles: &[WorkerRole],
    python_bin: &str,
    external_engines: Vec<String>,
) -> Result<RegisterNodeResponse> {
    if cfg.api_token.trim().is_empty() {
        return Err(anyhow!(
            "Not logged in yet. Run `tengen login --hub <URL>` first."
        ));
    }
    let url = format!("{}/api/v1/nodes/register", cfg.hub_url);
    let req = RegisterNodeRequest {
        node_name: cfg.node_name.clone(),
        machine_fingerprint: cfg.machine_fingerprint.clone(),
        roles: roles.to_vec(),
        capabilities: collect_capabilities(python_bin, external_engines),
    };
    let resp = client
        .post(&url)
        .bearer_auth(&cfg.api_token)
        .json(&req)
        .send()
        .await
        .with_context(|| format!("Failed to reach {url}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if status.as_u16() == 426 {
            return Err(anyhow!("Upgrade and rebuild tengen before registering: {body}"));
        }
        return Err(anyhow!("Node registration failed (HTTP {status}): {body}"));
    }
    let reg: RegisterNodeResponse = resp.json().await?;
    cfg.node_id = Some(reg.node_id.clone());
    Ok(reg)
}
