use serde_json::{json, Value};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

const FIELDS: &str = "actor_backend self_check_outliers inference avg_inference_batch wait_before download cache_read cache_hit_bytes p2p_hit_bytes decompress load_model compile run train self_check publish compress upload_grant upload p2p wait_predecessor setup metrics diag cleanup total evals rows games avg_game_length avg_batch_size download_bytes download_raw_bytes upload_bytes upload_raw_bytes gpu_model gpu_util_pct gpu_power_w gpu_peak_bytes rss_peak_bytes steps lr loss_total loss_policy loss_value grad_norm weight_norm replay_window buffer_rows shards_accepted shards_rejected max_deviation_ratio spotcheck_moves verify_background";
/// Verification time split: CPU replay, root forward (needed for training targets), audited tree recompute, re-search.
const VERIFY_FIELDS: [&str; 4] = ["replay", "forward", "recompute", "research"];
const LEARNER_FIELDS: &str = "first_wins draws first_losses game_length_p10 game_length_p50 game_length_p90 fresh_loss_policy fresh_loss_value fresh_policy_top1 fresh_value_accuracy fresh_positions policy_top1";
pub type Shared = Arc<Mutex<Record>>;
pub struct Record {
    started: Instant,
    values: Value,
    retry_stage: Option<&'static str>,
    active_timers: Vec<&'static str>,
    active_since: Option<Instant>,
    /// Set by `delivery`: `Some(None)` for a foreground delivery, `Some(Some(t))` when handed off at `t`.
    handed_off: Option<Option<Instant>>,
}
impl Record {
    fn flush_active(&mut self, now: Instant) {
        if self.active_timers.is_empty() {
            self.active_since = None;
            return;
        }
        let Some(since) = self.active_since.replace(now) else {
            return;
        };
        let dt = now.saturating_duration_since(since).as_secs_f64();
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let share = dt / self.active_timers.len() as f64;
        for &stage in &self.active_timers {
            self.values[stage] = json!(self.values[stage].as_f64().unwrap_or(0.0) + share);
        }
    }
}
tokio::task_local! { pub static TASK: Shared; }

pub fn new(wait: Option<f64>) -> Shared {
    let mut v = json!({});
    for k in FIELDS.split_whitespace() {
        v[k] = Value::Null;
    }
    v["wait_before"] = json!(wait);
    v["verify"] = json!({"replay":null,"forward":null,"recompute":null,"research":null});
    v["deliver_retries"] = json!({"count":0,"seconds":0.0});
    Arc::new(Mutex::new(Record {
        started: Instant::now(),
        values: v,
        retry_stage: None,
        active_timers: Vec::new(),
        active_since: None,
        handed_off: None,
    }))
}

pub fn add(key: &str, n: f64) {
    if n.is_finite() {
        let _ = TASK.try_with(|m| {
            if let Ok(mut r) = m.lock() {
                r.values[key] = json!(r.values[key].as_f64().unwrap_or(0.0) + n);
            }
        });
    }
}
pub fn bytes(key: &str, n: u64) {
    let _ = TASK.try_with(|m| {
        if let Ok(mut r) = m.lock() {
            r.values[key] = json!(r.values[key].as_u64().unwrap_or(0).saturating_add(n));
        }
    });
}
pub struct Timer {
    stage: &'static str,
    record: Option<Shared>,
}
pub fn timer(stage: &'static str) -> Timer {
    let record = TASK.try_with(Arc::clone).ok();
    if let Some(m) = &record {
        if let Ok(mut r) = m.lock() {
            let now = Instant::now();
            r.flush_active(now);
            r.active_timers.push(stage);
            r.active_since = Some(now);
        }
    }
    Timer { stage, record }
}
impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(m) = &self.record {
            if let Ok(mut r) = m.lock() {
                let now = Instant::now();
                r.flush_active(now);
                if let Some(pos) = r.active_timers.iter().rposition(|&s| s == self.stage) {
                    r.active_timers.swap_remove(pos);
                }
                if r.active_timers.is_empty() {
                    r.active_since = None;
                }
            }
        }
    }
}

pub fn retry_stage(stage: Option<&'static str>) {
    let _ = TASK.try_with(|m| {
        if let Ok(mut r) = m.lock() {
            r.retry_stage = stage;
        }
    });
}
pub fn retried(seconds: f64) {
    let _ = TASK.try_with(|m| {
        if let Ok(mut r) = m.lock() {
            if let Some(stage) = r.retry_stage {
                if stage != "complete" {
                    r.values[stage] = json!(r.values[stage].as_f64().unwrap_or(0.) + seconds);
                }
                let retry = &mut r.values["deliver_retries"];
                retry["count"] = json!(retry["count"].as_u64().unwrap_or(0) + 1);
                retry["seconds"] = json!(retry["seconds"].as_f64().unwrap_or(0.) + seconds);
            }
        }
    });
}
/// How a learning round's delivery ran. `foreground` is the round's own time: from lease receipt until it was handed
/// to the background delivery, or until `/complete` when it is delivered in the foreground. `background` is the
/// background delivery's time, from the hand-off until `/complete`. Together they make up `total`.
pub fn delivery(background: bool) {
    let _ = TASK.try_with(|m| {
        if let Ok(mut r) = m.lock() {
            let now = Instant::now();
            if background {
                r.values["foreground"] = json!(now.saturating_duration_since(r.started).as_secs_f64());
                r.handed_off = Some(Some(now));
            } else {
                r.handed_off = Some(None);
            }
        }
    });
}
pub fn actor_backend(backend: &str) {
    let _ = TASK.try_with(|m| m.lock().unwrap().values["actor_backend"] = json!(backend));
}
pub fn measurements(data: &Value) {
    let _ = TASK.try_with(|m| {
        if let Ok(mut r) = m.lock() {
            if let Some(map) = data.as_object() {
                for (k, v) in map {
                    if k == "verify" {
                        for field in VERIFY_FIELDS {
                            if let Some(n) = v[field].as_f64().filter(|x| x.is_finite() && *x >= 0.)
                            {
                                r.values[k][field] = json!(n);
                            }
                        }
                    } else if let Some(n) = v.as_f64().filter(|n| n.is_finite()) {
                        let learner_field =
                            LEARNER_FIELDS.split_whitespace().any(|field| field == k);
                        let valid = if learner_field {
                            n >= 0.0
                        } else {
                            r.values.get(k).is_some()
                        };
                        if valid {
                            r.values[k] = v.clone();
                        }
                    }
                }
            }
        }
    });
}
pub fn snapshot(m: &Shared) -> Value {
    if let Ok(mut r) = m.lock() {
        r.flush_active(Instant::now());
        if r.values["total"].is_null() {
            #[cfg(unix)]
            {
                let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
                if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0 {
                    let peak = unsafe { usage.assume_init() }.ru_maxrss as u64;
                    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
                    r.values["rss_peak_bytes"] = json!(r.values["rss_peak_bytes"]
                        .as_u64()
                        .unwrap_or(0)
                        .max(peak * unit));
                }
            }
            let now = Instant::now();
            let total = now.saturating_duration_since(r.started).as_secs_f64();
            r.values["total"] = json!(total);
            match r.handed_off {
                Some(None) => r.values["foreground"] = json!(total),
                Some(Some(at)) => r.values["background"] = json!(now.saturating_duration_since(at).as_secs_f64()),
                None => {}
            }
        }
        return r.values.clone();
    }
    Value::Null
}

pub async fn sample_gpu(record: Shared, index: String) {
    let mut count = 0.;
    let mut util = 0.;
    let mut power = 0.;
    let mut powers = 0.;
    loop {
        let native = record.lock().is_ok_and(|r| r.values["actor_backend"]=="native-cuda");
        if native {
            if let Ok(output) = tokio::process::Command::new(crate::config::nvidia_smi())
                .args(["-i",&index,"--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"])
                .kill_on_drop(true).output().await {
                let peak=String::from_utf8_lossy(&output.stdout).lines().filter_map(|line|{
                    let (pid,mib)=line.split_once(',')?;
                    (pid.trim().parse::<u32>().ok()?==std::process::id()).then(||mib.trim().parse::<u64>().ok()).flatten()
                }).max();
                if let (Some(mib),Ok(mut r))=(peak,record.lock()) {
                    r.values["gpu_peak_bytes"]=json!(r.values["gpu_peak_bytes"].as_u64().unwrap_or(0).max(mib<<20));
                }
            }
        }
        let result = tokio::process::Command::new(crate::config::nvidia_smi())
            .args([
                "-i",
                &index,
                "--query-gpu=name,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ])
            .kill_on_drop(true)
            .output()
            .await;
        let Ok(out) = result else { return };
        if !out.status.success() {
            return;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let cols: Vec<_> = text.trim().split(',').map(str::trim).collect();
        if cols.len() == 3 {
            if let Ok(mut r) = record.lock() {
                if !r.values["total"].is_null() {
                    return;
                }
                r.values["gpu_model"] = json!(cols[0]);
                if let Ok(v) = cols[1].parse::<f64>() {
                    if (0. ..=100.).contains(&v) {
                        count += 1.;
                        util += v;
                        r.values["gpu_util_pct"] = json!(util / count);
                    }
                }
                if let Ok(w) = cols[2].parse::<f64>() {
                    if w.is_finite() && w >= 0. {
                        powers += 1.;
                        power += w;
                        r.values["gpu_power_w"] = json!(power / powers);
                    }
                }

            }
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

struct Logs {
    dir: PathBuf,
    secret: String,
    lease: Option<String>,
}
static LOGS: OnceLock<Mutex<Logs>> = OnceLock::new();
pub fn configure(dir: &Path, secret: &str) {
    let _ = LOGS.set(Mutex::new(Logs {
        dir: dir.join("logs"),
        secret: secret.into(),
        lease: None,
    }));
}
pub fn lease(id: Option<&str>) {
    if let Some(l) = LOGS.get() {
        if let Ok(mut l) = l.lock() {
            l.lease = id.map(str::to_string);
        }
    }
}
fn line(path: &Path, bytes: &[u8]) -> io::Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    const LIMIT: u64 = 50_000_000;
    if fs::metadata(path).is_ok_and(|m| m.len() + bytes.len() as u64 > LIMIT) {
        for n in (1..5).rev() {
            let src = if n == 1 {
                path.to_path_buf()
            } else {
                PathBuf::from(format!("{}.{}", path.display(), n - 1))
            };
            let dst = PathBuf::from(format!("{}.{}", path.display(), n));
            if src.exists() {
                if dst.exists() {
                    fs::remove_file(&dst)?;
                }
                fs::rename(src, dst)?;
            }
        }
    }
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(bytes)
}
pub fn clean(text: &str, secret: &str) -> String {
    use regex::{Captures, Regex};
    use std::sync::LazyLock;
    static VALUES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
        r#"(?ix)(?P<key>\b(?:access_token|api_token|token|password|secret|sig(?:nature)?|x-amz-(?:credential|security-token|signature))["']?\s*[:=]\s*)(?P<value>\[redacted\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s&,"'<>)}\]]+)"#
    ).unwrap()
    });
    static AUTH: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
        r#"(?i)(\b(?:bearer|basic)\s+|\bauthorization["']?\s*:\s*["']?(?:(?:bearer|basic)\s+)?)(?:\[redacted\]|[^\s"',<>)}\]]+)"#
    ).unwrap()
    });
    static KEY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\btengen_[A-Za-z0-9_-]+").unwrap());
    static USERINFO: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)(https?://)[^/\s?#@]+@").unwrap());

    let mut s = String::from(text);
    if !secret.is_empty() {
        let token_char = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        for (i, _) in text
            .match_indices(secret)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            let end = i + secret.len();
            if !text[..i].ends_with(token_char) && !text[end..].starts_with(token_char) {
                s.replace_range(i..end, "[redacted]");
            }
        }
    }
    let s = USERINFO.replace_all(&s, "${1}[redacted]@");
    let s = AUTH.replace_all(&s, "${1}[redacted]");
    let s = VALUES.replace_all(&s, |c: &Captures<'_>| {
        let quote = match c["value"].as_bytes()[0] {
            b'"' => "\"",
            b'\'' => "'",
            _ => "",
        };
        format!("{}{quote}[redacted]{quote}", &c["key"])
    });
    KEY.replace_all(&s, "[redacted]").into_owned()
}
pub fn safe_diagnostic(message: &str) -> String {
    if let Some(logs) = LOGS.get().and_then(|logs| logs.lock().ok()) {
        clean(message, &logs.secret)
    } else {
        clean(message, "")
    }
}
pub fn task_log(mut row: Value) {
    if let Some(l) = LOGS.get() {
        if let Ok(l) = l.lock() {
            if let Some(s) = row["error"].as_str() {
                row["error"] = json!(clean(s, &l.secret).chars().take(500).collect::<String>());
            }
            if let Ok(mut b) = serde_json::to_vec(&row) {
                b.push(b'\n');
                let _ = line(&l.dir.join("tasks.jsonl"), &b);
            }
        }
    }
}
#[derive(Default)]
pub struct Writer(Vec<u8>);
impl Write for Writer {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        let text = String::from_utf8_lossy(&self.0);
        if let Some(l) = LOGS.get() {
            if let Ok(l) = l.lock() {
                let s = format!(
                    "{} lease={} {}\n",
                    chrono::Utc::now().to_rfc3339(),
                    l.lease.as_deref().unwrap_or("-"),
                    clean(text.trim_end(), &l.secret)
                );
                let _ = line(&l.dir.join("worker.log"), s.as_bytes());
                let _ = io::stderr().write_all(s.as_bytes());
                return;
            }
        }
        let _ = io::stderr().write_all(clean(&text, "").as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_diagnostics_remove_credentials_and_signed_urls() {
        assert!(!clean("invalid fakekey", "fakekey").contains("fakekey"));
        assert_eq!(
            clean("cannot GET https://storage.test/file?sig=abc", ""),
            "cannot GET https://storage.test/file?sig=[redacted]"
        );
    }
    #[test]
    fn diagnostics_keep_context_around_secrets() {
        let text = r#"401 at https://name:pass@store.test/blob?id=7&X-Amz-Credential=key&X-Amz-Signature=abc Authorization: Bearer xyz, {"api_token":"two words"} token=中文 tengen_other measured measure"#;
        let cleaned = clean(text, "measure");
        assert_eq!(clean(&cleaned, "measure"), cleaned);
        assert_eq!(
            clean(text, "measure"),
            r#"401 at https://[redacted]@store.test/blob?id=7&X-Amz-Credential=[redacted]&X-Amz-Signature=[redacted] Authorization: Bearer [redacted], {"api_token":"[redacted]"} token=[redacted] [redacted] measured [redacted]"#
        );
    }

    #[test]
    fn rotate_retains_five_generations() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tasks.jsonl");
        for n in 0..7 {
            let f = fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&file)
                .unwrap();
            f.set_len(50_000_000).unwrap();
            line(&file, format!("{n}\n").as_bytes()).unwrap();
        }
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 5);
        assert_eq!(fs::read_to_string(&file).unwrap(), "6\n");
    }
    #[tokio::test]
    async fn malformed_measurements_do_not_change_valid_fields() {
        let data = new(None);
        TASK.scope(data.clone(), async {
            measurements(&json!({"run":"invalid","ignored":42,"verify":false}));
            assert!(snapshot(&data)["run"].is_null());
            add("run", 0.25);
            assert_eq!(snapshot(&data)["run"], 0.25);
        })
        .await;
    }

    #[tokio::test]
    async fn verify_measurements_accept_forward_and_reject_bad_values() {
        let data = new(None);
        TASK.scope(data.clone(), async {
            assert_eq!(
                snapshot(&data)["verify"],
                json!({"replay": null, "forward": null, "recompute": null, "research": null})
            );
            measurements(&json!({"verify": {"replay": 1.5, "forward": 0.75, "recompute": 2.0, "research": 0.25}}));
            assert_eq!(
                snapshot(&data)["verify"],
                json!({"replay": 1.5, "forward": 0.75, "recompute": 2.0, "research": 0.25})
            );
            // An old client omits forward; a negative or unknown field never overwrites a valid value.
            measurements(&json!({"verify": {"forward": -1.0, "unknown": 3.0, "recompute": 4.0}}));
            let verify = snapshot(&data)["verify"].clone();
            assert_eq!(verify["forward"], json!(0.75));
            assert_eq!(verify["recompute"], json!(4.0));
            assert!(verify.get("unknown").is_none());
            // Background checks of prefetched shards are their own top-level field, never part of the split.
            assert!(snapshot(&data)["verify_background"].is_null());
            measurements(&json!({"verify_background": 3.5}));
            assert_eq!(snapshot(&data)["verify_background"], json!(3.5));
            assert!(snapshot(&data)["verify"].get("background").is_none());
        })
        .await;
    }

    #[tokio::test]
    async fn learner_measurements_preserve_counts_and_rates() {
        let data = new(None);
        TASK.scope(data.clone(), async {
            measurements(&json!({"first_wins": null, "policy_top1": -1}));
            assert!(snapshot(&data).get("first_wins").is_none());
            assert!(snapshot(&data).get("policy_top1").is_none());
            let sample = json!({
                "first_wins": 4, "draws": 0, "first_losses": 3,
                "game_length_p10": 12.6, "game_length_p50": 15.0, "game_length_p90": 20.4,
                "fresh_loss_policy": 2.25, "fresh_loss_value": 1.25, "fresh_policy_top1": 0.5,
                "fresh_value_accuracy": 0.375, "fresh_positions": 512, "policy_top1": 0.625,
            });
            measurements(&sample);
            let reported = snapshot(&data);
            for (key, value) in sample.as_object().unwrap() {
                assert_eq!(&reported[key], value, "{key}");
            }
            assert_eq!(reported["fresh_positions"].as_u64(), Some(512));
        })
        .await;
    }

    #[tokio::test]
    async fn learner_step_timings_reach_the_report() {
        let data = new(None);
        TASK.scope(data.clone(), async {
            let before = snapshot(&data);
            for key in ["p2p", "wait_predecessor", "setup", "metrics", "diag", "cleanup"] {
                assert!(before.get(key).is_some_and(Value::is_null), "{key} starts unreported");
            }
            // The Python learner reports these through `measurements`; an unknown key would be dropped silently.
            measurements(&json!({"setup": 0.25, "metrics": 0.5, "diag": 12.0, "cleanup": 0.75}));
            add("wait_predecessor", 1.5);
            drop(timer("p2p"));
        })
        .await;
        let snap = snapshot(&data);
        assert_eq!(snap["setup"], 0.25);
        assert_eq!(snap["metrics"], 0.5);
        assert_eq!(snap["diag"], 12.0);
        assert_eq!(snap["cleanup"], 0.75);
        assert_eq!(snap["wait_predecessor"], 1.5);
        assert!(snap["p2p"].as_f64().is_some_and(|s| s >= 0.0));
    }

    #[tokio::test]
    async fn concurrent_timers_do_not_exceed_wall_clock_total() {
        let data = new(None);
        TASK.scope(data.clone(), async {
            let t1 = timer("download");
            let t2 = timer("download");
            let t3 = timer("decompress");
            tokio::time::sleep(Duration::from_millis(60)).await;
            drop(t3);
            drop(t2);
            drop(t1);
        })
        .await;
        let snap = snapshot(&data);
        let dl = snap["download"].as_f64().unwrap();
        let dec = snap["decompress"].as_f64().unwrap();
        let total = snap["total"].as_f64().unwrap();
        assert!(dl > 0.0 && dec > 0.0);
        assert!(
            dl + dec <= total * 1.05,
            "overlapping timers exceeded wall clock: dl={dl}, dec={dec}, total={total}"
        );
    }
}
