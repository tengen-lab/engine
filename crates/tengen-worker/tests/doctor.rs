use std::{
    fs,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Output},
    thread,
};

fn doctor_on(home: &Path, device: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tengen"))
        .env_clear()
        .env("HOME", home)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("NO_PROXY", "127.0.0.1")
        .env("no_proxy", "127.0.0.1")
        .args(["doctor", "--device", device])
        .output()
        .unwrap()
}

fn doctor(home: &Path) -> Output {
    doctor_on(home, "cpu")
}

fn diagnostics(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

fn configure_hub(home: &Path, address: &str) {
    let dir = home.join(".tengen");
    fs::create_dir(&dir).unwrap();
    fs::write(
        dir.join("worker.json"),
        serde_json::json!({
            "hub_url": address, "api_token": "fixture", "node_id": "fixture",
            "node_name": "fixture", "machine_fingerprint": "fixture",
            "cache_dir": dir.join("cache"), "work_dir": dir.join("work"),
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn native_install_without_login_reports_which_checks_apply() {
    let home = tempfile::tempdir().unwrap();
    let output = doctor(home.path());
    let stderr = diagnostics(&output);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("Engine: native client"), "{stderr}");
    assert!(
        stderr.contains("Hub: not configured; run tengen login"),
        "{stderr}"
    );
    assert!(!stderr.contains("No such file"), "{stderr}");
}

#[test]
fn native_cuda_check_uses_the_native_backend() {
    let home = tempfile::tempdir().unwrap();
    let output = doctor_on(home.path(), "cuda:65535");
    let stderr = diagnostics(&output);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("Native CUDA self-check"), "{stderr}");
    assert!(!stderr.contains("nvidia-smi"), "{stderr}");
}

#[test]
fn installed_training_runtime_is_checked() {
    let home = tempfile::tempdir().unwrap();
    let slot = home.path().join(".local/share/tengen/current");
    fs::create_dir_all(slot.join("engine")).unwrap();
    let wrapper = slot.join("run-python");
    fs::write(&wrapper, "#!/bin/sh\nprintf '2.6.0+cpu\\n'\n").unwrap();
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o700)).unwrap();

    let output = doctor(home.path());
    let stderr = diagnostics(&output);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Engine: PyTorch 2.6.0+cpu and native rules loaded"),
        "{stderr}"
    );

    fs::write(
        &wrapper,
        "#!/bin/sh\necho 'fixture: import failed' >&2\nexit 1\n",
    )
    .unwrap();
    let output = doctor(home.path());
    let stderr = diagnostics(&output);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("fixture: import failed"), "{stderr}");
}

#[test]
fn configured_hub_connection_failure_names_the_target() {
    let home = tempfile::tempdir().unwrap();
    let address = "http://127.0.0.1:0";
    configure_hub(home.path(), address);
    let output = doctor(home.path());
    let stderr = diagnostics(&output);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains(&format!("Hub: {address} unreachable (")),
        "{stderr}"
    );
}

#[test]
fn configured_hub_http_error_is_distinct_from_no_connection() {
    let home = tempfile::tempdir().unwrap();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", server.local_addr().unwrap());
    configure_hub(home.path(), &address);
    let response = thread::spawn(move || {
        let (mut request, _) = server.accept().unwrap();
        let mut headers = BufReader::new(&mut request);
        let mut line = String::new();
        while headers.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
            line.clear();
        }
        request
            .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
    });

    let output = doctor(home.path());
    let stderr = diagnostics(&output);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains(&format!("Hub: {address} responded with HTTP 503")),
        "{stderr}"
    );
    response.join().unwrap();
}
