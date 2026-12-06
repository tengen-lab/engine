fn run_storage_flow(mode: Option<&str>) {
    let python = std::env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut cmd = std::process::Command::new(python);
    cmd.arg(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/storage_flow.py"
    ))
    .arg(env!("CARGO_BIN_EXE_tengen"));
    if let Some(m) = mode {
        cmd.arg(m);
    }
    let output = cmd.output().expect("start loopback fixture");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    println!("{}", String::from_utf8_lossy(&output.stdout));
}

#[test]
fn forty_rounds_restore_from_local_and_remote() {
    run_storage_flow(None);
}

#[test]
fn connected_actor_reuses_session_and_locks_config() {
    run_storage_flow(Some("connections-actor"));
}

#[test]
fn delivery_is_idempotent_across_connection_failures() {
    run_storage_flow(Some("connections-retry"));
}

#[test]
fn lease_conflicts_and_renewal_across_expiry() {
    run_storage_flow(Some("connections-renew"));
}

#[test]
fn heartbeat_cancels_delivery_and_execution_cleanly() {
    run_storage_flow(Some("connections-cancel"));
}

#[test]
fn deferred_resume_is_nonblocking_and_flushes_on_exit() {
    run_storage_flow(Some("deferred-resume"));
}

#[test]
fn deferred_resume_supersedes_same_run_and_handles_conflict() {
    run_storage_flow(Some("resume-supersede"));
}

#[test]
fn concurrent_shard_downloads_preserve_order_and_reject_corrupt() {
    run_storage_flow(Some("concurrent-shards"));
}
