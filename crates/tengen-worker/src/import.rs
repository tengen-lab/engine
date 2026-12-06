use crate::driver::{AnyDriver, ProgressSample, NetworkDriver};
use crate::engines::EnginePaths;
use crate::pipeline::{post_fail, HubCtx, Stop};
use crate::worker::{run_leased_task, spawn_shutdown_signals, RunOptions, TaskEnd};
use crate::{auth, cache, config, connection, telemetry};
use anyhow::{anyhow, ensure, Result};
use reqwest::Client;
use serde_json::json;
use std::path::Path;
use std::time::Duration;
use tengen_protocol::{
    ArtifactKind, CompletionReport, TaskLease, TaskLeaseResponse, TaskPayload, WorkerRole,
};
use tokio::sync::watch;

pub async fn command(
    config_file: &Path,
    python: &str,
    engines: &EnginePaths,
    engine_dir: Option<&Path>,
    run: &str,
    source: &Path,
    meta: Option<&Path>,
) -> Result<()> {
    let source = source.canonicalize()?;
    let meta = meta.map(Path::canonicalize).transpose()?;
    let root = NetworkDriver::resolve_engine_dir(engine_dir)?;
    config::check_checkout_version(&root)?;
    let mut cfg = config::WorkerConfig::load_or_init(config_file, None)?;
    telemetry::configure(&cfg.work_dir, &cfg.api_token);
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(60))
        .build()?;
    let reg = auth::register_node(
        &client,
        &mut cfg,
        &[WorkerRole::Learner],
        config::collect_capabilities(python, vec![], Some(&root), "cpu").0,
    )
    .await?;
    ensure!(
        reg.allowed_roles.contains(&WorkerRole::Learner),
        "Import requires permission to learn"
    );
    cfg.save(config_file)?;
    let req = json!({"node_id":reg.node_id,"run_id":run});
    let url = format!("{}/api/v1/tasks/import", cfg.hub_url);
    let response: TaskLeaseResponse =
        connection::json(|| client.post(&url).bearer_auth(&cfg.api_token).json(&req)).await?;
    let lease = response
        .lease
        .ok_or_else(|| anyhow!("Hub did not grant an import lease: {:?}", response.reason))?;
    let driver = AnyDriver::Network(NetworkDriver {
        executor: Default::default(),
        python_bin: python.into(),
        engine_dir: Some(root),
        native: None,
        auto: false,
        engines: engines.clone(),
        device: "cpu".into(),
        node_id: reg.node_id.clone(),
        resume_uploader: Default::default(),
    });
    // The signal task lives until the failure report below is done, so Ctrl+C still bounds that report.
    let (shutdown_rx, force_abort_rx, signal) = spawn_shutdown_signals();
    let stop = Stop::new(shutdown_rx.clone(), force_abort_rx.clone());
    telemetry::lease(Some(&lease.lease_id));
    let stats = telemetry::new(None);
    let result = telemetry::TASK
        .scope(
            stats.clone(),
            run_leased_task(
                &client,
                &cfg,
                &reg.node_id,
                &driver,
                &lease,
                shutdown_rx,
                force_abort_rx.clone(),
                None,
                Some((&source, meta.as_deref())),
                RunOptions::default(),
            ),
        )
        .await;
    let _ = tokio::fs::remove_dir_all(cfg.work_dir.join("leases").join(&lease.lease_id)).await;
    let result = match result {
        Ok(TaskEnd::Completed(_)) => Ok(()),
        Ok(TaskEnd::Cancelled(s) | TaskEnd::UnsupportedNetwork(s)) => Err(anyhow!(s)),
        Ok(TaskEnd::Failed(e)) | Err(e) => Err(e),
        Ok(TaskEnd::Trained(_) | TaskEnd::Played(_)) => Err(anyhow!("An import lease has no staged delivery")),
    };
    let timings = telemetry::snapshot(&stats);
    let round = match lease.payload {
        TaskPayload::Import { round, .. } => Some(round),
        _ => None,
    };
    telemetry::task_log(
        json!({"lease_id":lease.lease_id,"run_id":run,"round":round,"kind":"import","timings":timings,
        "result":if result.is_ok(){"completed"}else{"failed"},"error":result.as_ref().err().map(ToString::to_string)}),
    );
    if let Err(e) = result {
        let aborted = *force_abort_rx.borrow();
        let e = if aborted {
            e
        } else {
            let hub = HubCtx::new(&client, &cfg, &reg.node_id);
            report_import_failure(&hub, &lease.lease_id, e, timings, &stop).await
        };
        signal.abort();
        return Err(e);
    }
    signal.abort();
    println!(
        "Imported round {}. The run is paused.",
        round.unwrap_or_default()
    );
    Ok(())
}

/// Report a failed import to the Hub and return the import's error. The report gives way to Ctrl+C (`Stop::bound`):
/// after a second one, or a Hub error that stops the client, the report's error is added to the import's.
async fn report_import_failure(
    hub: &HubCtx,
    lease_id: &str,
    error: anyhow::Error,
    timings: serde_json::Value,
    stop: &Stop,
) -> anyhow::Error {
    match post_fail(hub, lease_id, &error.to_string(), Some(timings), Some(stop)).await {
        Ok(()) => error,
        Err(report) => error.context(format!("{report:#}")),
    }
}

pub async fn execute(
    driver: &AnyDriver,
    cfg: &config::WorkerConfig,
    client: &Client,
    node: &str,
    lease: &TaskLease,
    source: &Path,
    meta: Option<&Path>,
    progress: &watch::Sender<ProgressSample>,
) -> Result<CompletionReport> {
    let (
        AnyDriver::Network(driver),
        TaskPayload::Import {
            run,
            round,
            config_overrides,
        },
    ) = (driver, &lease.payload)
    else {
        return Err(anyhow!("Expected a PyTorch import lease"));
    };
    let dir = cfg.work_dir.join("leases").join(&lease.lease_id);
    tokio::fs::create_dir_all(&dir).await?;
    let actor = dir.join("actor.safetensors");
    let resume = dir.join("resume.pt");
    let task = json!({"kind":"prepare_import","run":run,"round":round,"config_overrides":config_overrides,"device":"cpu",
        "source_resume":source,"meta":meta,"output_actor_model_path":actor,"output_resume_path":resume});
    let result = driver.invoke_python_runner(task, progress).await?;
    for (kind, path) in [
        (ArtifactKind::ActorModel, &actor),
        (ArtifactKind::Resume, &resume),
    ] {
        cache::upload_artifact(
            client,
            &cfg.hub_url,
            &cfg.api_token,
            &cfg.cache_dir,
            node,
            &lease.lease_id,
            kind,
            path,
        )
        .await?;
    }
    Ok(CompletionReport::ImportDone {
        round: serde_json::from_value(result["round"].clone())?,
        arm: serde_json::from_value(result["arm"].clone())?,
        seed: serde_json::from_value(result["seed"].clone())?,
        samples_per_round: serde_json::from_value(result["samples_per_round"].clone())?,
        config_overrides: result["config_overrides"].clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_hub::{MockHub, Reply};

    #[tokio::test]
    async fn a_failed_import_report_gives_way_to_a_second_ctrl_c() {
        let server = MockHub::start(|_| Reply::status(503)).await;
        let hub = HubCtx {
            client: Client::builder().no_proxy().build().unwrap(),
            hub_url: server.url.clone(),
            api_token: "tok".into(),
            node_id: "node_1".into(),
        };
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (abort_tx, force_abort) = watch::channel(false);
        let stop = Stop::new(shutdown, force_abort);
        shutdown_tx.send_replace(true);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            abort_tx.send_replace(true);
        });
        let begun = std::time::Instant::now();
        let err = report_import_failure(&hub, "imp", anyhow!("executor crashed"), json!({}), &stop).await;
        assert!(begun.elapsed() < Duration::from_secs(5), "the 503 retries stop at the second Ctrl+C");
        let text = format!("{err:#}");
        assert!(text.contains("second Ctrl+C") && text.contains("executor crashed"), "{text}");
        assert!(!server.calls("/imp/fail").is_empty());
    }
}
