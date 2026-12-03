use crate::install_download as dl;
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures_util::StreamExt;
use reqwest::{Client, Url};
use ring::signature::{UnparsedPublicKey, ED25519};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::os::unix::{
    ffi::OsStrExt,
    fs::{symlink, PermissionsExt},
    process::CommandExt,
};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

const KEY: &str = include_str!(concat!(env!("OUT_DIR"), "/public-key"));
const UV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uv.zst"));
const PYTHON: &str = "3.12.13";
const BINARY: &str = "tengen-x86_64-unknown-linux-musl";

pub fn built() -> u64 {
    env!("TENGEN_BUILT_RELEASE")
        .parse()
        .expect("embedded release")
}
pub fn root() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("TENGEN_HOME") {
        return Ok(std::path::absolute(PathBuf::from(p))?);
    }
    Ok(
        PathBuf::from(std::env::var_os("HOME").context("HOME is unset")?)
            .join(".local/share/tengen"),
    )
}
pub fn managed_mode(engine: Option<&Path>, python: Option<&str>) -> bool {
    built() > 0
        && engine.is_none()
        && python.is_none()
        && std::env::var_os("TENGEN_ENGINE_DIR").is_none()
}
#[derive(Deserialize)]
struct Envelope {
    manifest: String,
    signature: String,
}
#[derive(Deserialize)]
struct Asset {
    filename: String,
    size_bytes: u64,
    sha256: String,
}
#[derive(Deserialize)]
struct Release {
    schema: u32,
    release: u64,
    client_version: u32,
    engine_commit: String,
    target: String,
    client: Asset,
    engine: Asset,
    cpython: Asset,
}
fn verified(envelope: &[u8], key: &str) -> Result<Release> {
    let env: Envelope = serde_json::from_slice(envelope)?;
    let bytes = STANDARD.decode(env.manifest)?;
    UnparsedPublicKey::new(&ED25519, STANDARD.decode(key.trim())?)
        .verify(&bytes, &STANDARD.decode(env.signature)?)
        .map_err(|_| anyhow!("Invalid release signature"))?;
    let r: Release = serde_json::from_slice(&bytes)?;
    ensure!(
        r.schema == 1
            && r.release > 0
            && r.client_version > 0
            && r.target == "x86_64-unknown-linux-musl",
        "Unsupported release manifest"
    );
    ensure!(
        r.engine_commit.len() == 40 && r.engine_commit.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid engine commit"
    );
    ensure!(
        r.client.filename == BINARY && r.engine.filename == format!("engine-{}.tar.zst", r.release),
        "Unexpected release filename"
    );
    let cp = &dl::CATALOG.cpython;
    ensure!(
        r.cpython.filename.starts_with("cpython-")
            && r.cpython
                .filename
                .ends_with("-install_only_stripped.tar.gz")
            && r.cpython
                .filename
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.+".contains(&c)),
        "Unexpected CPython filename"
    );
    if r.release == built() {
        ensure!(
            r.cpython.filename == cp.filename
                && r.cpython.sha256 == cp.sha256
                && r.cpython.size_bytes == cp.size,
            "CPython differs from the pinned build"
        );
    }
    for a in [&r.client, &r.engine, &r.cpython] {
        ensure!(
            a.size_bytes > 0
                && a.sha256.len() == 64
                && a.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid asset size or SHA-256"
        );
    }
    Ok(r)
}
async fn release_manifest(c: &Client, sources: &[Url], path: &str) -> Result<Release> {
    let mut last = anyhow!("No release sources");
    for source in sources {
        match fetch_manifest(c, source.join(path)?.as_str()).await {
            Ok(r) => return Ok(r),
            Err(e) => {
                eprintln!(
                    "Manifest from {}: {e}",
                    source.host_str().unwrap_or("source")
                );
                last = e;
            }
        }
    }
    Err(last)
}
async fn fetch_manifest(client: &Client, url: &str) -> Result<Release> {
    let res = client
        .get(url)
        .timeout(Duration::from_secs(25))
        .send()
        .await
        .map_err(|e| e.without_url())?
        .error_for_status()
        .map_err(|e| e.without_url())?;
    let mut chunks = res.bytes_stream();
    let mut envelope = Vec::new();
    while let Some(part) = chunks.next().await {
        let part = part?;
        ensure!(
            envelope.len() + part.len() <= 65536,
            "Release manifest too large"
        );
        envelope.extend_from_slice(&part);
    }
    verified(&envelope, KEY)
}

pub async fn verify_install() -> Result<()> {
    ensure!(built() > 0, "Expected a distribution build");
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let release = release_manifest(
        &client,
        &dl::release_sources()?,
        &format!("download/v{}/latest.json", built()),
    )
    .await?;
    ensure!(
        release.release == built() && release.client_version == crate::config::client_version(),
        "Bootstrap identity differs from the signed manifest"
    );
    let mut file = File::open(std::env::current_exe()?)?;
    let mut digest = Sha256::new();
    let size = std::io::copy(&mut file, &mut digest)?;
    ensure!(
        size == release.client.size_bytes
            && hex::encode(digest.finalize()) == release.client.sha256,
        "Bootstrap binary differs from signed size or SHA-256"
    );
    eprintln!("Verified signed release {}", release.release);
    Ok(())
}

async fn download(
    client: &Client,
    sources: &[Url],
    version: u64,
    asset: &Asset,
    path: &Path,
) -> Result<()> {
    dl::release_file(
        client,
        sources,
        version,
        &asset.filename,
        asset.size_bytes,
        &asset.sha256,
        path,
    )
    .await
}
fn check_exec_dir(root: &Path) -> Result<()> {
    let script = tempfile::NamedTempFile::new_in(root)?.into_temp_path();
    fs::write(&script, "#!/bin/sh\nexit 0\n")?;
    fs::set_permissions(&script, fs::Permissions::from_mode(0o700))?;
    let ok = Command::new(&*script).status().is_ok_and(|s| s.success());
    ensure!(ok,"Cannot execute files in {}. Select an executable filesystem for TENGEN_HOME and check /bin/sh",root.display());
    Ok(())
}

fn available(path: &Path) -> Result<u64> {
    let p = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    let mut stat = std::mem::MaybeUninit::uninit();
    ensure!(
        unsafe { libc::statvfs(p.as_ptr(), stat.as_mut_ptr()) } == 0,
        "Cannot measure available disk space"
    );
    let stat = unsafe { stat.assume_init() };
    Ok(stat.f_bavail as u64 * stat.f_frsize as u64)
}
fn backend(device: &str) -> Result<&'static str> {
    if device == "cpu" {
        return Ok("cpu");
    }
    ensure!(
        device == "auto"
            || device == "cuda"
            || device
                .strip_prefix("cuda:")
                .is_some_and(|n| n.parse::<u32>().is_ok()),
        "Managed runtime supports auto, cpu or cuda"
    );
    let visible = Path::new("/dev/nvidiactl").exists()
        || Path::new("/dev/dxg").exists()
        || fs::read_dir("/sys/bus/pci/devices")
            .into_iter()
            .flatten()
            .flatten()
            .any(|d| {
                fs::read_to_string(d.path().join("vendor")).is_ok_and(|s| s.trim() == "0x10de")
                    && fs::read_to_string(d.path().join("class"))
                        .is_ok_and(|s| s.starts_with("0x03"))
            });
    let probe = Command::new(crate::config::nvidia_smi()).output();
    let out = match probe {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        _ if device == "auto" && !visible => return Ok("cpu"),
        _ => bail!("Cannot query NVIDIA driver. Install a working driver or use --device cpu"),
    };
    let ver = out
        .split_once("CUDA Version:")
        .and_then(|(_, s)| s.split_whitespace().next())
        .unwrap_or("");
    let (major, minor) = ver
        .split_once('.')
        .context("nvidia-smi did not report a supported CUDA version")?;
    let version = (major.parse::<u32>()?, minor.parse::<u32>()?);
    if version >= (12, 4) {
        Ok("cu124")
    } else if version >= (11, 8) {
        Ok("cu118")
    } else {
        bail!("Driver supports CUDA {ver}. Upgrade it to support CUDA 11.8 or use --device cpu")
    }
}
fn gnu_runtime() -> bool {
    Command::new("getconf")
        .arg("GNU_LIBC_VERSION")
        .output()
        .is_ok_and(|o| o.status.success() && o.stdout.starts_with(b"glibc "))
}
fn extract(input: &Path, dst: &Path) -> Result<()> {
    fs::create_dir(dst)?;
    let mut tar = tar::Archive::new(zstd::Decoder::new(File::open(input)?)?);
    for entry in tar.entries()? {
        let mut e = entry?;
        let path = e.path()?.into_owned();
        ensure!(
            path.components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
                && !path
                    .components()
                    .any(|c| c.as_os_str().to_string_lossy().starts_with("._")),
            "Unexpected archive path"
        );
        ensure!(
            e.header().entry_type().is_file() || e.header().entry_type().is_dir(),
            "Unexpected archive entry type"
        );
        ensure!(e.unpack_in(dst)?, "Archive path escaped engine directory");
    }
    Ok(())
}
fn run(cmd: &mut Command, what: &str) -> Result<()> {
    let mut child = cmd.spawn().with_context(|| what.to_owned())?;
    if what == "Prepare candidate runtime" {
        ensure!(child.wait()?.success(), "{what} failed");
        return Ok(());
    }
    let (done, wait) = std::sync::mpsc::channel::<()>();
    let status = std::thread::scope(|scope| {
        scope.spawn(move || {
            let started = std::time::Instant::now();
            while matches!(
                wait.recv_timeout(Duration::from_secs(5)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) {
                eprintln!("{what} in progress ({}s)", started.elapsed().as_secs());
            }
        });
        let status = child.wait();
        drop(done);
        status
    })?;
    ensure!(status.success(), "{what} failed");
    Ok(())
}
async fn setup_python(dir: &Path, root: &Path, flavor: &str, device: &str) -> Result<()> {
    let uv = dir.join("uv");
    let mut f = File::create(&uv)?;
    zstd::stream::copy_decode(UV, &mut f)?;
    drop(f);
    fs::set_permissions(&uv, fs::Permissions::from_mode(0o755))?;
    let temp = dir.join("work-cache/tmp");
    fs::create_dir_all(&temp)?;
    let make = || {
        let mut cmd = Command::new(&uv);
        cmd.env("TMPDIR", &temp)
            .env("UV_PYTHON_INSTALL_DIR", root.join("python"))
            .env("UV_CACHE_DIR", root.join("cache/uv"))
            .env("UV_NO_CONFIG", "1");
        cmd
    };
    let key = format!("cpython-{PYTHON}-linux-x86_64-gnu");
    let interpreter = root.join("python").join(&key).join("bin/python3.12");
    if !interpreter.is_file() {
        let temp = tempfile::tempdir_in(root)?;
        let py = &dl::CATALOG.cpython;
        let mirror = if let Ok(mirror) = std::env::var("UV_PYTHON_INSTALL_MIRROR") {
            mirror
        } else {
            let sub = temp.path().join(py.path.split('/').next().unwrap());
            fs::create_dir_all(&sub)?;
            dl::release_file(
                &dl::client()?,
                &dl::release_sources()?,
                built(),
                &py.filename,
                py.size,
                &py.sha256,
                &sub.join(&py.filename),
            )
            .await?;
            Url::from_directory_path(temp.path())
                .map_err(|_| anyhow!("Invalid local Python mirror"))?
                .to_string()
        };
        run(
            make().args(["python", "install", "--no-bin", "--mirror", &mirror, &key]),
            "Install verified CPython",
        )?;
    }
    let venv = dir.join("venv");
    let python = venv.join("bin/python");
    run(
        make()
            .args(["venv", "--no-python-downloads", "--python"])
            .arg(interpreter)
            .arg(&venv),
        "Create Python environment",
    )?;
    let choices = dl::index_order(flavor).await?;
    let mut last = Ok(());
    for (i, choice) in choices.iter().enumerate() {
        if i > 0 {
            eprintln!("Retrying uv once with the next measured indexes and the same cache");
        }
        let mut cmd = make();
        cmd.env("UV_DEFAULT_INDEX", &choice.primary);
        if let Some(extra) = &choice.extra {
            cmd.env("UV_INDEX", extra);
        }
        last = run(
            cmd.args([
                "pip",
                "sync",
                "--index-strategy",
                "unsafe-best-match",
                "--only-binary",
                ":all:",
                "--require-hashes",
                "--python",
            ])
            .arg(&python)
            .arg(dir.join("engine/locks").join(format!("{flavor}.txt"))),
            "uv install locked wheels",
        );
        if last.is_ok() {
            break;
        }
    }
    last?;
    for (name, contents) in [
        (
            "run-python",
            include_str!("../../../release/runtime/python.sh"),
        ),
        ("cc", include_str!("../../../release/runtime/compiler.sh")),
        ("cxx", include_str!("../../../release/runtime/compiler.sh")),
    ] {
        fs::write(dir.join(name), contents)?;
        fs::set_permissions(dir.join(name), fs::Permissions::from_mode(0o755))?;
    }
    fs::write(dir.join("backend"), flavor)?;
    let managed = dir.join("run-python");
    run(Command::new(&managed).current_dir(dir.join("engine")).args(["-c",
        "import torch,pgrm_core; from scripts.run_hub_task import resolve_run_setup; from minimax_flow.games import GAMES; assert GAMES['othello8'].legal_actions(GAMES['othello8'].initial_state()); print(torch.__version__)"]),
        "Load PyTorch and native rules (check glibc, libstdc++, libgcc and shared-library diagnostics)")?;
    if flavor != "cpu" {
        gpu_check(dir, device)?;
    }
    Ok(())
}
fn gpu_check(slot: &Path, device: &str) -> Result<()> {
    run(Command::new(slot.join("run-python"))
        .arg(slot.join("engine/scripts/check_gpu_runtime.py"))
        .arg(if device == "auto" {"cuda"} else {device}),
        "CUDA compilation self-check (check the NVIDIA driver, bundled compiler, shared libraries and execution permissions in TENGEN_HOME)")
}

fn disk_check(free: u64, assets: u64, flavor: Option<&str>) -> Result<()> {
    let runtime = match flavor {
        None => 0,
        Some("cpu") => 2 << 30,
        Some(_) => 12u64 << 30,
    };
    let needed = assets.saturating_mul(4).saturating_add(runtime);
    ensure!(free>=needed,"Insufficient disk space: {needed} bytes required, {free} available. Free space or set TENGEN_HOME");
    Ok(())
}
fn current_ok(root: &Path, flavor: Option<&str>) -> bool {
    let active = root.join("current");
    active.join("tengen").is_file()
        && flavor.is_none_or(|f| {
            active.join("engine/scripts/run_hub_task.py").is_file()
                && active.join("venv/bin/python").is_file()
                && active.join("run-python").is_file()
                && fs::read_to_string(active.join("backend")).ok().as_deref() == Some(f)
        })
}
fn switch(root: &Path, dst: &Path, name: &str) -> Result<()> {
    let tmp = tempfile::tempdir_in(root)?;
    let link = tmp.path().join("link");
    symlink(dst, &link)?;
    fs::rename(link, root.join(name))?;
    Ok(())
}
pub async fn setup(device: &str, engine: bool, force: bool) -> Result<bool> {
    ensure!(
        built() > 0,
        "Install a distribution build or pass --engine-dir and --python for a checkout"
    );
    let root = root()?;
    fs::create_dir_all(root.join("releases"))?;
    let root = root.canonicalize()?;
    check_exec_dir(&root)?;
    let _lock = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join("update.lock"))?;
    _lock.lock()?;
    let flavor = if engine {
        ensure!(
            gnu_runtime(),
            "PyTorch requires glibc Linux. On Alpine use --driver rust-rollout"
        );
        Some(backend(device)?)
    } else {
        None
    };
    let active = fs::canonicalize(root.join("current")).ok();
    let active_ver = fs::read_to_string(root.join("current/release"))
        .ok()
        .and_then(|n| n.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let sources = dl::release_sources()?;
    let client = dl::client()?;
    let release = release_manifest(&client, &sources, "latest/download/latest.json").await?;
    ensure!(
        release.release >= built().max(active_ver),
        "Refusing release downgrade to {}",
        release.release
    );
    let engine_matches = !engine
        || (fs::read_to_string(root.join("current/engine/ENGINE_COMMIT"))
            .is_ok_and(|v| v.trim() == release.engine_commit)
            && fs::read_to_string(root.join("current/engine/hub_client_version"))
                .is_ok_and(|v| v.trim() == release.client_version.to_string()));
    if !force && release.release == active_ver && current_ok(&root, flavor) && engine_matches {
        return Ok(active_ver != built());
    }
    let assets = release.client.size_bytes.saturating_add(if engine {
        release.engine.size_bytes
    } else {
        0
    });
    disk_check(available(&root)?, assets, flavor)?;
    let temp = tempfile::Builder::new()
        .prefix(&format!("v{}-", release.release))
        .tempdir_in(root.join("releases"))?;
    let slot = temp.path();
    if let Some(flavor) = flavor {
        eprintln!("Fresh {flavor} installation: {} bytes (client + engine {} bytes, CPython + locked wheels {} bytes; excludes probes and retries)",
            assets+dl::cold_runtime_bytes(flavor), assets, dl::cold_runtime_bytes(flavor));
    }
    let candidate = slot.join("tengen");
    let running = std::env::current_exe()?;
    let mut hash = Sha256::new();
    let reusable = built() == release.release
        && std::io::copy(&mut File::open(&running)?, &mut hash)? == release.client.size_bytes
        && hex::encode(hash.finalize()) == release.client.sha256;
    if reusable {
        fs::copy(running, &candidate)?;
    } else {
        download(
            &client,
            &sources,
            release.release,
            &release.client,
            &slot.join("tengen"),
        )
        .await?;
    }
    fs::set_permissions(slot.join("tengen"), fs::Permissions::from_mode(0o755))?;
    let reported = Command::new(slot.join("tengen"))
        .arg("release-info")
        .output()?;
    ensure!(
        reported.status.success()
            && String::from_utf8(reported.stdout)?.trim()
                == format!("{} {}", release.release, release.client_version),
        "Client self-check differs from signed release"
    );
    if flavor.is_some() {
        let archive = slot.join("engine.tar.zst");
        download(
            &client,
            &sources,
            release.release,
            &release.engine,
            &archive,
        )
        .await?;
        let dest = slot.join("engine");
        extract(&archive, &dest)?;
        fs::remove_file(archive)?;
        ensure!(
            fs::read_to_string(dest.join("ENGINE_COMMIT"))?.trim() == release.engine_commit
                && fs::read_to_string(dest.join("hub_client_version"))?.trim()
                    == release.client_version.to_string(),
            "Engine identity differs from signed release"
        );
        run(
            Command::new(slot.join("tengen"))
                .arg("prepare-runtime")
                .arg(slot)
                .arg(device),
            "Prepare candidate runtime",
        )?;
    }
    File::create(slot.join("in-use"))?;
    fs::write(slot.join("release"), release.release.to_string())?;
    if let Some(old) = &active {
        symlink(old, slot.join("previous"))?;
        switch(&root, Path::new("current/previous"), "previous")?;
    }
    switch(&root, slot, "current")?;
    let current = temp.keep();
    for entry in fs::read_dir(root.join("releases"))
        .into_iter()
        .flatten()
        .flatten()
    {
        let p = entry.path();
        if p != current && active.as_ref() != Some(&p) && p.is_dir() {
            if let Ok(lock) = File::open(p.join("in-use")) {
                if lock.try_lock().is_ok() {
                    let _ = fs::remove_dir_all(p);
                }
            }
        }
    }
    eprintln!("Activated release {}", release.release);
    Ok(release.release != built())
}
pub async fn prepare_runtime(slot: &Path, device: &str) -> Result<()> {
    let root = root()?;
    let flavor = backend(device)?;
    disk_check(available(&root)?, 0, Some(flavor))?;
    setup_python(slot, &root, flavor, device).await
}

pub fn hold_active() -> Result<(PathBuf, Option<File>)> {
    let root = root()?;
    let updating = File::open(root.join("update.lock"))?;
    updating.lock_shared()?;
    let slot = root.join("current").canonicalize()?;
    let guard = if slot.join("in-use").is_file() {
        let guard = File::open(slot.join("in-use"))?;
        guard.lock_shared()?;
        Some(guard)
    } else {
        None
    };
    Ok((slot, guard))
}
pub fn due() -> bool {
    root()
        .ok()
        .and_then(|r| fs::metadata(r.join("last_check")).ok())
        .and_then(|m| m.modified().ok())
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .is_none_or(|d| d >= Duration::from_secs(86400))
}
pub async fn refresh(device: &str, engine: bool, required: bool) -> Result<()> {
    let root = root()?;
    let want = if engine { Some(backend(device)?) } else { None };
    match setup(device, engine, false).await {
        Ok(reexec) => {
            fs::write(root.join("last_check"), [])?;
            if reexec {
                return Err(Command::new(root.join("current/tengen"))
                    .args(std::env::args_os().skip(1))
                    .exec()
                    .into());
            }
        }
        Err(e) if !required && current_ok(&root, want) => {
            eprintln!("Update failed. Continuing with installed release: {e:#}");
            let _ = fs::write(root.join("last_check"), []);
        }
        Err(e) if required => return Err(e.context("Hub requires an update. The installed release was retained; fix the download error and run tengen setup")),
        Err(e) => return Err(e),
    }
    Ok(())
}
pub async fn handle_required_update(
    result: Result<()>,
    device: &str,
    engine: bool,
    installed: bool,
) -> Result<()> {
    if installed
        && result.as_ref().is_err_and(|e| {
            e.downcast_ref::<reqwest::StatusCode>()
                .is_some_and(|s| s.as_u16() == 426)
        })
    {
        refresh(device, engine, true).await?;
    }
    result
}

pub async fn doctor(cfg: &crate::config::WorkerConfig, device: &str) -> Result<()> {
    let root = root()?;
    fs::create_dir_all(&root)?;
    check_exec_dir(&root)?;
    eprintln!(
        "Filesystem: executable install directory, kernel temporary files stay in the managed slot"
    );
    let driver = backend(device);
    match &driver {
        Ok(flavor) => eprintln!("Driver: {flavor} selected"),
        Err(e) => eprintln!("Driver: {e}"),
    }
    if device == "cpu" || matches!(driver, Ok("cpu")) {
        eprintln!("GPU memory: CPU selected");
    } else {
        let python = root.join("current/venv/bin/python");
        let probe = crate::config::probe_torch(python.to_string_lossy().as_ref(), device);
        if let (Some(name), Some(mb)) = (probe.name, probe.vram_mib) {
            eprintln!("GPU memory: {name}, {mb} MiB available to CUDA");
        } else {
            let inventory = Command::new(crate::config::nvidia_smi())
                .args([
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader",
                ])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .collect::<Vec<_>>()
                        .join(" / ")
                })
                .filter(|s| !s.is_empty());
            eprintln!(
                "GPU inventory: {}",
                inventory
                    .as_deref()
                    .unwrap_or("unavailable, check nvidia-smi or use --device cpu")
            );
        }
    }
    let free = available(&root)?;
    match disk_check(free, 0, Some(driver.as_ref().copied().unwrap_or("cpu"))) {
        Ok(()) => eprintln!(
            "Disk: {:.2} GiB available in {}",
            free as f64 / (1u64 << 30) as f64,
            root.display()
        ),
        Err(e) => eprintln!("Disk: {e}"),
    }
    let slot = root.join("current");
    let engine_ok = Command::new(slot.join("venv/bin/python"))
        .current_dir(slot.join("engine"))
        .args([
            "-c",
            "import torch,pgrm_core; from scripts import run_hub_task; print(torch.__version__)",
        ])
        .output();
    let broken_engine =
        slot.join("engine").is_dir() && !engine_ok.as_ref().is_ok_and(|o| o.status.success());
    match engine_ok {
        Ok(o) if o.status.success() => eprintln!(
            "Engine: PyTorch {} and native rules loaded",
            String::from_utf8_lossy(&o.stdout).trim()
        ),
        _ if !gnu_runtime() => {
            eprintln!("Engine: PyTorch needs glibc Linux; use --driver rust-rollout on musl")
        }
        Ok(o) => eprintln!(
            "Engine: {}. Check required shared libraries or run tengen setup",
            String::from_utf8_lossy(&o.stderr)
                .lines()
                .last()
                .unwrap_or("import failed")
        ),
        Err(e) => eprintln!("Engine: {e}. Run tengen setup"),
    }
    let gpu_result = match driver {
        Ok("cpu") => Ok(()),
        Ok(_) => gpu_check(&slot, device),
        Err(e) => Err(e),
    };
    if let Err(e) = &gpu_result {
        eprintln!("CUDA: {e:#}");
    }
    let c = Client::builder().timeout(Duration::from_secs(8)).build()?;
    let response = c.get(format!("{}/", cfg.hub_url)).send().await;
    eprintln!(
        "Hub: {}",
        if response.is_ok_and(|r| r.status().is_success()) {
            "reachable"
        } else {
            "unreachable; check the Hub URL and proxy"
        }
    );
    gpu_result?;
    ensure!(
        !broken_engine,
        "Installed engine failed to load; see the shared-library diagnostic above"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::{
        rand::SystemRandom,
        signature::{Ed25519KeyPair, KeyPair},
    };
    use serde_json::json;

    #[test]
    fn release_signatures_bind_artifact_names_hashes_and_version() {
        let private = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(private.as_ref()).unwrap();
        let public = STANDARD.encode(key.public_key().as_ref());
        let mut data = json!({"schema":1,"target":"x86_64-unknown-linux-musl","release":2,"client_version":4,"engine_commit":"b".repeat(40),
             "client":{"filename":BINARY,"size_bytes":42,"sha256":"a".repeat(64)},
             "engine":{"filename":"engine-2.tar.zst","size_bytes":15,"sha256":"b".repeat(64)}});
        let cp = &dl::CATALOG.cpython;
        data["cpython"] = json!({"filename":cp.filename, "size_bytes":cp.size, "sha256":cp.sha256});
        let bytes = serde_json::to_vec(&data).unwrap();
        let mut message = json!({"manifest":STANDARD.encode(&bytes),"signature":STANDARD.encode(key.sign(&bytes).as_ref())});
        assert_eq!(
            verified(&serde_json::to_vec(&message).unwrap(), &public)
                .unwrap()
                .release,
            2
        );
        data["engine"]["sha256"] = json!("c".repeat(64));
        message["manifest"] = json!(STANDARD.encode(serde_json::to_vec(&data).unwrap()));
        assert!(verified(&serde_json::to_vec(&message).unwrap(), &public).is_err());
        data["engine"]["filename"] = json!("../current/tengen");
        let wrong = serde_json::to_vec(&data).unwrap();
        let escape = json!({"manifest":STANDARD.encode(&wrong),"signature":STANDARD.encode(key.sign(&wrong).as_ref())});
        assert!(verified(&serde_json::to_vec(&escape).unwrap(), &public).is_err());
    }

    #[test]
    fn preflight_accounts_for_the_environment_before_downloading() {
        assert!(disk_check(1 << 20, 1 << 20, None).is_err());
        assert!(disk_check(3u64 << 30, 32 << 20, Some("cpu")).is_ok());
        assert!(disk_check(3u64 << 30, 32 << 20, Some("cu124")).is_err());
    }
}
