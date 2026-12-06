use crate::install_download as dl;
use crate::release_version::{self, SEMVER_RELEASE_BASE};
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use fips204::ml_dsa_65;
use fips204::traits::{SerDes, Verifier};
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
use tengen_infer::CudaDevice;

const KEY: &str = include_str!(concat!(env!("OUT_DIR"), "/public-key"));
const MLDSA65_KEY: &str = include_str!(concat!(env!("OUT_DIR"), "/mldsa65-public-key"));
const UV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uv.zst"));
const PYTHON: &str = "3.12.13";
const BINARY: &str = "tengen-x86_64-unknown-linux-gnu";

pub fn built() -> u64 {
    env!("TENGEN_BUILT_RELEASE")
        .parse()
        .expect("embedded release")
}
pub fn built_version() -> &'static str {
    env!("TENGEN_BUILT_VERSION")
}
pub fn built_tag() -> String {
    format!("v{}", built_version())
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
    #[serde(default)]
    mldsa65_signature: Option<String>,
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
    #[serde(default)]
    version: Option<String>,
    client_version: u32,
    engine_commit: String,
    target: String,
    client: Asset,
    engine: Asset,
    cpython: Asset,
}
impl Release {
    fn version_label(&self) -> String {
        self.version
            .clone()
            .unwrap_or_else(|| self.release.to_string())
    }
    fn download_tag(&self) -> String {
        format!("v{}", self.version_label())
    }
}
fn clean_key_b64(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect::<String>()
}

fn verified(envelope: &[u8], key: &str, mldsa65_key: &str) -> Result<Release> {
    let env: Envelope = serde_json::from_slice(envelope)?;
    let bytes = STANDARD.decode(env.manifest)?;
    UnparsedPublicKey::new(&ED25519, STANDARD.decode(clean_key_b64(key))?)
        .verify(&bytes, &STANDARD.decode(env.signature)?)
        .map_err(|_| anyhow!("Invalid release signature"))?;
    let mldsa_b64 = clean_key_b64(mldsa65_key);
    if !mldsa_b64.is_empty() {
        let sig_b64 = env
            .mldsa65_signature
            .as_deref()
            .ok_or_else(|| anyhow!("Missing ML-DSA-65 release signature"))?;
        let pk_bytes: [u8; ml_dsa_65::PK_LEN] = STANDARD
            .decode(mldsa_b64)?
            .try_into()
            .map_err(|_| anyhow!("Invalid ML-DSA-65 public key length"))?;
        let pk = ml_dsa_65::PublicKey::try_from_bytes(pk_bytes)
            .map_err(|_| anyhow!("Invalid ML-DSA-65 public key"))?;
        let sig_bytes: [u8; ml_dsa_65::SIG_LEN] = STANDARD
            .decode(sig_b64.trim())?
            .try_into()
            .map_err(|_| anyhow!("Invalid ML-DSA-65 release signature"))?;
        ensure!(
            pk.verify(&bytes, &sig_bytes, &[]),
            "Invalid ML-DSA-65 release signature"
        );
    }
    let r: Release = serde_json::from_slice(&bytes)?;
    ensure!(
        r.schema == 1
            && r.release > 0
            && r.client_version > 0
            && r.target == "x86_64-unknown-linux-gnu",
        "Unsupported release manifest"
    );
    ensure!(
        r.engine_commit.len() == 40 && r.engine_commit.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid engine commit"
    );
    let expected_engine = match r.version.as_deref() {
        Some(ver) => {
            let parsed = release_version::parse_version(ver)
                .map_err(|e| anyhow!("Invalid release version: {e}"))?;
            ensure!(
                parsed.is_semver && parsed.release == r.release,
                "Release version does not match release number"
            );
            format!("engine-{ver}.tar.zst")
        }
        None => {
            ensure!(
                r.release < SEMVER_RELEASE_BASE,
                "SemVer release manifest missing version field"
            );
            format!("engine-{}.tar.zst", r.release)
        }
    };
    ensure!(
        r.client.filename == BINARY && r.engine.filename == expected_engine,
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
async fn release_manifest(
    c: &Client,
    sources: &[Url],
    path: &str,
    minimum: u64,
    key: &str,
    mldsa65_key: &str,
) -> Result<Release> {
    let mut last = anyhow!("No release sources");
    for source in sources {
        match fetch_manifest(c, source.join(path)?.as_str(), key, mldsa65_key).await {
            Ok(r) if r.release >= minimum => return Ok(r),
            Ok(r) => {
                last = anyhow!(
                    "Available signed release {}; need {} or later",
                    r.download_tag(),
                    release_version::format_tag(minimum),
                );
                eprintln!("{}: {last}", source.host_str().unwrap_or("source"));
            }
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
async fn fetch_manifest(
    client: &Client,
    url: &str,
    key: &str,
    mldsa65_key: &str,
) -> Result<Release> {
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
    verified(&envelope, key, mldsa65_key)
}

pub async fn verify_install() -> Result<()> {
    ensure!(built() > 0, "Expected a distribution build");
    let expected_tag = built_tag();
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let release = release_manifest(
        &client,
        &dl::release_sources()?,
        &format!("download/{expected_tag}/latest.json"),
        built(),
        KEY,
        MLDSA65_KEY,
    )
    .await?;
    ensure!(
        release.release == built()
            && release.download_tag() == expected_tag
            && release.client_version == crate::config::client_version(),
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
    eprintln!("Verified signed release {}", release.download_tag());
    Ok(())
}

async fn download(
    client: &Client,
    sources: &[Url],
    tag: &str,
    asset: &Asset,
    path: &Path,
) -> Result<()> {
    dl::release_file(
        client,
        sources,
        tag,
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
fn nvidia_visible() -> bool {
    Path::new("/dev/nvidiactl").exists()
        || Path::new("/dev/dxg").exists()
        || fs::read_dir("/sys/bus/pci/devices")
            .into_iter()
            .flatten()
            .flatten()
            .any(|d| {
                fs::read_to_string(d.path().join("vendor")).is_ok_and(|s| s.trim() == "0x10de")
                    && fs::read_to_string(d.path().join("class"))
                        .is_ok_and(|s| s.starts_with("0x03"))
            })
}
fn cuda_device(device: &str) -> Result<Option<CudaDevice>> {
    if device == "cpu" {
        return Ok(None);
    }
    let ordinal = crate::native::cuda_index(device)?;
    match tengen_infer::inspect_cuda(ordinal) {
        Ok(None) if device != "auto" => {
            bail!("No NVIDIA GPU visible; check CUDA_VISIBLE_DEVICES")
        }
        Err(_) if device == "auto" && !nvidia_visible() => Ok(None),
        result => result,
    }
}

fn cuda_flavor(api_version: i32, sm: i32, name: &str) -> Result<&'static str> {
    ensure!(
        sm < 100,
        "{name} (sm_{sm}) can run native self-play. The bundled PyTorch 2.6.0 does not support training on this GPU. Select a supported GPU or use --device cpu."
    );
    Ok(if api_version >= 12040 { "cu124" } else { "cu118" })
}

fn backend(device: &str) -> Result<(&'static str, Option<CudaDevice>)> {
    let gpu = cuda_device(device)?;
    let flavor = match &gpu {
        Some(gpu) => cuda_flavor(gpu.api_version, gpu.compute_capability, &gpu.info.name)?,
        None => "cpu",
    };
    Ok((flavor, gpu))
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
    eprintln!("{what}");
    let status = cmd.status().with_context(|| what.to_owned())?;
    ensure!(status.success(), "{what} failed ({status})");
    Ok(())
}

async fn prepare_candidate(slot: &Path, device: &str) -> Result<()> {
    use tokio::signal::unix::{signal, SignalKind};
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    eprintln!("Prepare candidate runtime");
    let mut child = tokio::process::Command::new(slot.join("tengen"))
        .arg("prepare-runtime")
        .arg(slot)
        .arg(device)
        .process_group(0)
        .spawn()
        .context("Start candidate installer")?;
    let group = child.id().unwrap() as i32;
    tokio::select! {
        status = child.wait() => {
            let status = status?;
            ensure!(status.success(), "Prepare candidate runtime failed ({status})");
            Ok(())
        }
        _ = async { tokio::select! { _ = interrupt.recv() => (), _ = terminate.recv() => () } } => {
            // uv and compiler jobs inherit the candidate's process group.
            unsafe { libc::killpg(group, libc::SIGKILL); }
            child.wait().await?;
            Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "Installation interrupted").into())
        }
    }
}

fn matches_file(path: &Path, size: u64, sha: &str) -> Result<bool> {
    if !path.try_exists()? || fs::metadata(path)?.len() != size {
        return Ok(false);
    }
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(hex::encode(hash.finalize()) == sha)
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
            .env("UV_PYTHON_INSTALL_DIR", dir.join("python"))
            .env("UV_CACHE_DIR", root.join("cache/uv"))
            .env("UV_NO_CONFIG", "1")
            .env_remove("UV_PYTHON_INSTALL_MIRROR");
        cmd
    };
    let key = format!("cpython-{PYTHON}-linux-x86_64-gnu");
    let interpreter = dir.join("python").join(&key).join("bin/python3.12");
    let py = &dl::CATALOG.cpython;
    let cache = root.join("cache/cpython").join(&py.sha256);
    let sub = cache.join(py.path.split('/').next().unwrap());
    fs::create_dir_all(&sub)?;
    let archive = sub.join(&py.filename);
    if !matches_file(&archive, py.size, &py.sha256)? {
        let staged = dir.join(&py.filename);
        let tag = built_tag();
        dl::release_file(
            &dl::client()?,
            &dl::release_sources()?,
            &tag,
            &py.filename,
            py.size,
            &py.sha256,
            &staged,
        )
        .await?;
        // A separately mounted cache can require a copy; readers verify its hash.
        fs::copy(&staged, &archive)?;
        fs::remove_file(staged)?;
    }
    let mirror = Url::from_directory_path(cache)
        .map_err(|_| anyhow!("Invalid Python cache path"))?
        .to_string();
    run(
        make().args(["python", "install", "--no-bin", "--mirror", &mirror, &key]),
        "Install verified CPython",
    )?;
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
        cmd.env("UV_INDEX", &choice.extra);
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
fn prune_releases(root: &Path) -> Result<()> {
    let current = fs::canonicalize(root.join("current")).ok();
    let previous = fs::canonicalize(root.join("previous")).ok();
    for entry in fs::read_dir(root.join("releases"))? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let candidate = name
            .to_str()
            .and_then(|n| n.strip_prefix('v'))
            .and_then(|n| n.split_once('-'))
            .is_some_and(|(version, _)| release_version::parse_version(version).is_ok());
        if !candidate
            || !entry.file_type()?.is_dir()
            || current.as_ref() == Some(&path)
            || previous.as_ref() == Some(&path)
        {
            continue;
        }
        match File::open(path.join("in-use")) {
            Ok(lock) if lock.try_lock().is_ok() => fs::remove_dir_all(&path)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::remove_dir_all(&path)?,
            _ => (),
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
pub enum UpdateReason {
    Routine,
    Repair,
    HubRequired,
}

pub async fn setup(device: &str, engine: bool, reason: UpdateReason) -> Result<bool> {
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
    prune_releases(&root)?;
    let flavor = if engine { Some(backend(device)?.0) } else { None };
    let active = fs::canonicalize(root.join("current")).ok();
    let active_ver = fs::read_to_string(root.join("current/release"))
        .ok()
        .and_then(|n| n.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let sources = dl::release_sources()?;
    let client = dl::client()?;
    let minimum =
        active_ver.max(built().saturating_add(u64::from(reason == UpdateReason::HubRequired)));
    let release = release_manifest(
        &client,
        &sources,
        "latest/download/latest.json",
        minimum,
        KEY,
        MLDSA65_KEY,
    )
    .await?;
    let engine_matches = !engine
        || (fs::read_to_string(root.join("current/engine/ENGINE_COMMIT"))
            .is_ok_and(|v| v.trim() == release.engine_commit)
            && fs::read_to_string(root.join("current/engine/hub_client_version"))
                .is_ok_and(|v| v.trim() == release.client_version.to_string()));
    if reason != UpdateReason::Repair
        && release.release == active_ver
        && current_ok(&root, flavor)
        && engine_matches
    {
        return Ok(active_ver != built());
    }
    let assets = release.client.size_bytes.saturating_add(if engine {
        release.engine.size_bytes
    } else {
        0
    });
    disk_check(available(&root)?, assets, flavor)?;
    let download_tag = release.download_tag();
    let temp = tempfile::Builder::new()
        .prefix(&format!("{download_tag}-"))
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
            &download_tag,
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
            &download_tag,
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
        prepare_candidate(slot, device).await?;
    }
    File::create(slot.join("in-use"))?;
    fs::write(slot.join("release"), release.release.to_string())?;
    if let Some(old) = &active {
        symlink(old, slot.join("previous"))?;
        switch(&root, Path::new("current/previous"), "previous")?;
    }
    switch(&root, slot, "current")?;
    let _ = temp.keep();
    prune_releases(&root)?;
    eprintln!("Activated release {download_tag}");
    Ok(release.release != built())
}
pub async fn prepare_runtime(slot: &Path, device: &str) -> Result<()> {
    let root = root()?;
    let (flavor, _) = backend(device)?;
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
    let want = if engine { Some(backend(device)?.0) } else { None };
    let reason = if required {
        UpdateReason::HubRequired
    } else {
        UpdateReason::Routine
    };
    match setup(device, engine, reason).await {
        Ok(reexec) => {
            fs::write(root.join("last_check"), [])?;
            if reexec {
                return Err(Command::new(root.join("current/tengen"))
                    .args(std::env::args_os().skip(1))
                    .exec()
                    .into());
            }
        }
        Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::Interrupted) => return Err(e),
        Err(e) if !required && current_ok(&root, want) => {
            eprintln!("Update failed. Continuing with installed release: {e:#}");
            let _ = fs::write(root.join("last_check"), []);
        }
        Err(e) if required => return Err(e.context("Hub requires an update. Check the signed release available from your sources, then run tengen setup")),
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

pub async fn doctor(config_path: &Path, device: &str) -> Result<()> {
    let cfg = config_path
        .try_exists()?
        .then(|| crate::config::WorkerConfig::load_or_init(config_path, None))
        .transpose()?;
    let root = root()?;
    fs::create_dir_all(&root)?;
    check_exec_dir(&root)?;
    eprintln!(
        "Filesystem: executable install directory, kernel temporary files stay in the managed slot"
    );
    let slot = root.join("current");
    let (runtime, flavor) = if slot.join("engine").is_dir() {
        match backend(device) {
            Ok((flavor, gpu)) => (doctor_pytorch(&slot, device, flavor, gpu), Some(flavor)),
            Err(e) => (Err(e), None),
        }
    } else {
        (doctor_native(device), None)
    };
    let free = available(&root)?;
    match disk_check(free, 0, flavor) {
        Ok(()) => eprintln!(
            "Disk: {:.2} GiB available in {}",
            free as f64 / (1u64 << 30) as f64,
            root.display()
        ),
        Err(e) => eprintln!("Disk: {e}"),
    }
    if let Some(cfg) = cfg {
        let c = Client::builder().timeout(Duration::from_secs(8)).build()?;
        match c.get(format!("{}/", cfg.hub_url)).send().await {
            Ok(response) if response.status().is_success() => {
                eprintln!("Hub: {} reachable", cfg.hub_url);
            }
            Ok(response) => eprintln!(
                "Hub: {} responded with HTTP {}",
                cfg.hub_url,
                response.status()
            ),
            Err(e) => eprintln!(
                "Hub: {} unreachable ({:#})",
                cfg.hub_url,
                anyhow!(e.without_url())
            ),
        }
    } else {
        eprintln!("Hub: not configured; run tengen login --hub <URL>");
    }
    runtime
}

fn doctor_native(device: &str) -> Result<()> {
    eprintln!("Engine: native client");
    if device == "cpu" || (device == "auto" && cuda_device(device)?.is_none()) {
        eprintln!("GPU memory: CPU selected");
        return Ok(());
    }
    match crate::native::detect(device) {
        Ok((backend, _, info)) => eprintln!(
            "Driver: {} ready ({}, {} MiB, {})",
            crate::native::name(backend),
            info.name,
            info.memory_bytes >> 20,
            info.driver_version
        ),
        Err(e) => return Err(e.context("Native CUDA self-check")),
    }
    Ok(())
}

fn doctor_pytorch(slot: &Path, device: &str, flavor: &str, gpu: Option<CudaDevice>) -> Result<()> {
    eprintln!("Driver: {flavor} selected");
    if let Some(gpu) = gpu {
        eprintln!(
            "GPU memory: {}, {} MiB available to CUDA",
            gpu.info.name,
            gpu.info.memory_bytes >> 20
        );
    } else {
        eprintln!("GPU memory: CPU selected");
    }
    let engine = Command::new(slot.join("run-python"))
        .current_dir(slot.join("engine"))
        .args([
            "-c",
            "import torch,pgrm_core; from scripts import run_hub_task; print(torch.__version__)",
        ])
        .output()
        .context("Start the installed PyTorch runtime; run tengen setup to repair it")?;
    ensure!(
        engine.status.success(),
        "Engine: {}. Check required shared libraries or run tengen setup",
        String::from_utf8_lossy(&engine.stderr)
            .lines()
            .last()
            .unwrap_or("import failed")
    );
    eprintln!(
        "Engine: PyTorch {} and native rules loaded",
        String::from_utf8_lossy(&engine.stdout).trim()
    );
    if flavor != "cpu" {
        gpu_check(slot, device)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fips204::traits::{KeyGen as _, Signer as _};
    use ring::{
        rand::SystemRandom,
        signature::{Ed25519KeyPair, KeyPair},
    };
    use serde_json::json;

    #[test]
    fn managed_cuda_flavor_uses_driver_api_version() {
        for (version, flavor) in [
            (11080, "cu118"),
            (12030, "cu118"),
            (12040, "cu124"),
            (13030, "cu124"),
        ] {
            assert_eq!(cuda_flavor(version, 89, "Ada").unwrap(), flavor);
        }
    }

    #[test]
    fn managed_pytorch_rejects_blackwell_before_installation() {
        for sm in [100, 120] {
            let error = cuda_flavor(13030, sm, "Blackwell").unwrap_err().to_string();
            assert!(error.contains("native self-play"));
            assert!(error.contains("PyTorch 2.6.0 does not support training"));
        }
    }

    #[test]
    fn release_signatures_bind_artifact_names_hashes_and_version() {
        let private = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(private.as_ref()).unwrap();
        let public = STANDARD.encode(key.public_key().as_ref());
        let mut data = json!({"schema":1,"target":"x86_64-unknown-linux-gnu","release":2,"client_version":4,"engine_commit":"b".repeat(40),
             "client":{"filename":BINARY,"size_bytes":42,"sha256":"a".repeat(64)},
             "engine":{"filename":"engine-2.tar.zst","size_bytes":15,"sha256":"b".repeat(64)}});
        let cp = &dl::CATALOG.cpython;
        data["cpython"] = json!({"filename":cp.filename, "size_bytes":cp.size, "sha256":cp.sha256});
        let bytes = serde_json::to_vec(&data).unwrap();
        let mut message = json!({"manifest":STANDARD.encode(&bytes),"signature":STANDARD.encode(key.sign(&bytes).as_ref())});
        assert_eq!(
            verified(&serde_json::to_vec(&message).unwrap(), &public, "")
                .unwrap()
                .release,
            2
        );
        data["engine"]["sha256"] = json!("c".repeat(64));
        message["manifest"] = json!(STANDARD.encode(serde_json::to_vec(&data).unwrap()));
        assert!(verified(&serde_json::to_vec(&message).unwrap(), &public, "").is_err());
        data["engine"]["filename"] = json!("../current/tengen");
        let wrong = serde_json::to_vec(&data).unwrap();
        let escape = json!({"manifest":STANDARD.encode(&wrong),"signature":STANDARD.encode(key.sign(&wrong).as_ref())});
        assert!(verified(&serde_json::to_vec(&escape).unwrap(), &public, "").is_err());

        // SemVer manifest binds version, monotonic release number, and engine filename.
        let mut semver = json!({"schema":1,"target":"x86_64-unknown-linux-gnu","release":1_000_017_000u64,"version":"0.17.0","client_version":11,"engine_commit":"b".repeat(40),
             "client":{"filename":BINARY,"size_bytes":42,"sha256":"a".repeat(64)},
             "engine":{"filename":"engine-0.17.0.tar.zst","size_bytes":15,"sha256":"b".repeat(64)},
             "cpython":{"filename":cp.filename,"size_bytes":cp.size,"sha256":cp.sha256}});
        let sign_json = |v: &serde_json::Value| {
            let b = serde_json::to_vec(v).unwrap();
            serde_json::to_vec(&json!({"manifest":STANDARD.encode(&b),"signature":STANDARD.encode(key.sign(&b).as_ref())})).unwrap()
        };
        let parsed = verified(&sign_json(&semver), &public, "").unwrap();
        assert_eq!(parsed.release, 1_000_017_000);
        assert_eq!(parsed.download_tag(), "v0.17.0");

        // Mismatched version vs release number must be rejected.
        semver["release"] = json!(17);
        assert!(verified(&sign_json(&semver), &public, "").is_err());

        // Legacy numeric string inside `version` must be rejected.
        semver["version"] = json!("17");
        assert!(verified(&sign_json(&semver), &public, "").is_err());

        // SemVer release number without `version` field must be rejected.
        semver.as_object_mut().unwrap().remove("version");
        semver["release"] = json!(1_000_017_000u64);
        semver["engine"]["filename"] = json!("engine-1000017000.tar.zst");
        assert!(verified(&sign_json(&semver), &public, "").is_err());
    }

    #[test]
    fn hybrid_ed25519_and_mldsa65_requires_both_signatures() {
        let ed_private = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let ed_key = Ed25519KeyPair::from_pkcs8(ed_private.as_ref()).unwrap();
        let ed_pub = STANDARD.encode(ed_key.public_key().as_ref());

        let (ml_pk, ml_sk) = ml_dsa_65::KG::try_keygen().unwrap();
        let ml_pub = format!("# comment\n{}\n", STANDARD.encode(ml_pk.into_bytes()));

        let cp = &dl::CATALOG.cpython;
        let payload = json!({
            "schema": 1,
            "target": "x86_64-unknown-linux-gnu",
            "release": 1_000_022_000u64,
            "version": "0.22.0",
            "client_version": 13,
            "engine_commit": "d".repeat(40),
            "client": {"filename": BINARY, "size_bytes": 42, "sha256": "a".repeat(64)},
            "engine": {"filename": "engine-0.22.0.tar.zst", "size_bytes": 15, "sha256": "b".repeat(64)},
            "cpython": {"filename": cp.filename, "size_bytes": cp.size, "sha256": cp.sha256}
        });
        let bytes = serde_json::to_vec(&payload).unwrap();
        let ed_sig = STANDARD.encode(ed_key.sign(&bytes).as_ref());
        let mut ml_sig_raw = ml_sk.try_sign(&bytes, &[]).unwrap();
        let ml_sig = STANDARD.encode(ml_sig_raw);

        // Both valid -> accepted.
        let both = serde_json::to_vec(&json!({
            "manifest": STANDARD.encode(&bytes),
            "signature": ed_sig,
            "mldsa65_signature": ml_sig,
        }))
        .unwrap();
        assert_eq!(verified(&both, &ed_pub, &ml_pub).unwrap().release, 1_000_022_000);

        // Old client (empty ml_pub) ignores mldsa65_signature and upgrades smoothly.
        assert_eq!(verified(&both, &ed_pub, "").unwrap().release, 1_000_022_000);

        // Missing ML-DSA-65 signature -> rejected when ML-DSA-65 key is embedded.
        let ed_only = serde_json::to_vec(&json!({
            "manifest": STANDARD.encode(&bytes),
            "signature": ed_sig,
        }))
        .unwrap();
        let err = verified(&ed_only, &ed_pub, &ml_pub).err().unwrap().to_string();
        assert!(err.to_lowercase().contains("signature"), "{err}");

        // Corrupted ML-DSA-65 signature -> rejected.
        ml_sig_raw[0] ^= 0xff;
        let bad_ml = serde_json::to_vec(&json!({
            "manifest": STANDARD.encode(&bytes),
            "signature": ed_sig,
            "mldsa65_signature": STANDARD.encode(ml_sig_raw),
        }))
        .unwrap();
        let err = verified(&bad_ml, &ed_pub, &ml_pub).err().unwrap().to_string();
        assert!(err.to_lowercase().contains("signature"), "{err}");

        // Corrupted Ed25519 signature -> rejected even if ML-DSA-65 is valid.
        let bad_ed = serde_json::to_vec(&json!({
            "manifest": STANDARD.encode(&bytes),
            "signature": STANDARD.encode([0u8; 64]),
            "mldsa65_signature": ml_sig,
        }))
        .unwrap();
        assert!(verified(&bad_ed, &ed_pub, &ml_pub).is_err());
    }

    #[tokio::test]
    async fn a_required_update_checks_the_backup_for_a_newer_signed_release() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let private = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(private.as_ref()).unwrap();
        let public = STANDARD.encode(key.public_key().as_ref());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let sources = ["primary/", "backup/"].map(|s| Url::parse(&format!("{base}/{s}")).unwrap());
        let server = std::thread::spawn(move || {
            for (site, release, version) in [
                ("primary", 16u64, None),
                ("backup", 1_000_017_000u64, Some("0.17.0")),
                ("primary", 16u64, None),
                ("backup", 1_000_017_000u64, Some("0.17.0")),
            ] {
                let (mut conn, _) = listener.accept().unwrap();
                let mut req = [0; 1024];
                let n = conn.read(&mut req).unwrap();
                assert!(
                    String::from_utf8_lossy(&req[..n]).starts_with(&format!("GET /{site}/latest "))
                );
                let cp = &dl::CATALOG.cpython;
                let engine_name = match version {
                    Some(v) => format!("engine-{v}.tar.zst"),
                    None => format!("engine-{release}.tar.zst"),
                };
                let mut payload = json!({"schema":1,"target":"x86_64-unknown-linux-gnu",
                    "release":release,"client_version":5,"engine_commit":"a".repeat(40),
                    "client":{"filename":BINARY,"size_bytes":10,"sha256":"b".repeat(64)},
                    "engine":{"filename":engine_name,"size_bytes":11,"sha256":"c".repeat(64)},
                    "cpython":{"filename":cp.filename,"size_bytes":cp.size,"sha256":cp.sha256}});
                if let Some(v) = version {
                    payload["version"] = json!(v);
                }
                let data = serde_json::to_vec(&payload).unwrap();
                let envelope = json!({"manifest":STANDARD.encode(&data), "signature":STANDARD.encode(key.sign(&data).as_ref())}).to_string();
                write!(
                    conn,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                    envelope.len(),
                    envelope
                )
                .unwrap();
            }
        });
        let c = Client::builder().no_proxy().build().unwrap();
        let upgraded = release_manifest(&c, &sources, "latest", 17, &public, "")
            .await
            .unwrap();
        assert_eq!(upgraded.release, 1_000_017_000);
        assert_eq!(upgraded.download_tag(), "v0.17.0");
        let err = release_manifest(&c, &sources, "latest", 1_000_017_001, &public, "")
            .await
            .err()
            .unwrap();
        assert!(err
            .to_string()
            .contains("Available signed release v0.17.0; need v0.17.1"));
        server.join().unwrap();
    }

    #[test]
    fn cleanup_preserves_active_previous_and_running_releases() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let releases = root.join("releases");
        for name in [
            "v16-previous",
            "v0.17.0-active",
            "v1-running",
            "v0.17.1-incomplete",
            "v1-unused",
            "v0.16.0-unused",
        ] {
            fs::create_dir_all(releases.join(name)).unwrap();
            if name != "v0.17.1-incomplete" {
                File::create(releases.join(name).join("in-use")).unwrap();
            }
        }
        symlink(releases.join("v0.17.0-active"), root.join("current")).unwrap();
        symlink(releases.join("v16-previous"), root.join("previous")).unwrap();
        let held = File::open(releases.join("v1-running/in-use")).unwrap();
        held.lock_shared().unwrap();
        prune_releases(&root).unwrap();
        for name in ["v16-previous", "v0.17.0-active", "v1-running"] {
            assert!(releases.join(name).exists());
        }
        for name in ["v1-unused", "v0.16.0-unused", "v0.17.1-incomplete"] {
            assert!(!releases.join(name).exists());
        }
    }

    #[test]
    fn preflight_accounts_for_the_environment_before_downloading() {
        assert!(disk_check(1 << 20, 1 << 20, None).is_err());
        assert!(disk_check(3u64 << 30, 32 << 20, Some("cpu")).is_ok());
        assert!(disk_check(3u64 << 30, 32 << 20, Some("cu124")).is_err());
    }
}
