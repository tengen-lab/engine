use crate::driver::ProgressSample;
use crate::engines::EnginePaths;
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Stdio;
use tengen_protocol::LiveSession;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{oneshot, watch, Mutex};

struct Process {
    child: Child,
    input: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    sessions: Vec<LiveSession>,
    seq: u64,
    pid: u32,
}

impl Drop for Process {
    fn drop(&mut self) {
        // The external opponent inherits this private process group from Python.
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.pid as i32), libc::SIGKILL);
        }
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("taskkill")
                .args(["/T", "/F", "/PID", &self.pid.to_string()])
                .status();
        }
        let _ = self.child.start_kill();
    }
}

#[derive(Default)]
pub struct Executor(Mutex<Option<Process>>);

impl Executor {
    pub async fn sessions(&self) -> Vec<LiveSession> {
        let mut state = self.0.lock().await;
        if let Some(p) = state.as_mut() {
            if matches!(p.child.try_wait(), Ok(None)) {
                return p.sessions.clone();
            }
        }
        state.take();
        vec![]
    }

    pub async fn stop(&self) {
        self.0.lock().await.take();
    }

    pub async fn invoke(
        &self,
        python: &str,
        root: &Path,
        engines: &EnginePaths,
        task: Value,
        progress: &watch::Sender<ProgressSample>,
        mut on_train_started: Option<oneshot::Sender<Value>>,
    ) -> Result<Value> {
        let mut lock = self.0.lock().await;
        // Dropping this future during a task drops the local process and its entire group.
        let previous = lock
            .take()
            .and_then(|mut p| matches!(p.child.try_wait(), Ok(None)).then_some(p));
        let mut p = match previous {
            Some(p) => p,
            _ => {
                let mut cmd = Command::new(python);
                for key in ["PYTORCH_CUDA_ALLOC_CONF","PYTORCH_ALLOC_CONF"] {
                    if let Ok(value)=std::env::var(key) {
                        let options:Vec<_>=value.split(',').map(|option| {
                            if option.split_once(':').is_some_and(|(k,_)|k.trim()=="expandable_segments") {
                                "expandable_segments:False"
                            }else{option}
                        }).collect();
                        let safe=options.join(",");
                        if safe!=value {
                            tracing::info!("{key}: overriding expandable_segments to False for CUDA graph pools");
                            cmd.env(key,safe);
                        }
                    }
                }
                cmd.arg("-u")
                    .arg(root.join("scripts/run_hub_task.py"))
                    .current_dir(root)
                    .env(
                        "TENGEN_BINARY_VERSION",
                        crate::config::client_version().to_string(),
                    )
                    .envs(engines.child_env())
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .kill_on_drop(true);
                #[cfg(unix)]
                cmd.process_group(0);
                let mut child = cmd.spawn().context("starting Python executor")?;
                if let Some(stderr)=child.stderr.take() {
                    tokio::spawn(async move {let mut lines=BufReader::new(stderr).lines();
                        while let Ok(Some(line))=lines.next_line().await {tracing::info!(target:"python","{line}");}
                    });
                }
                let pid = child.id().context("executor exited during startup")?;
                let input = child.stdin.take().unwrap();
                let lines = BufReader::new(child.stdout.take().unwrap()).lines();
                let mut process = Process {
                    child,
                    pid,
                    input,
                    lines,
                    sessions: vec![],
                    seq: 0,
                };
                let line = process
                    .lines
                    .next_line()
                    .await?
                    .context("executor exited before ready")?;
                let ready: Value = serde_json::from_str(&line)?;
                anyhow::ensure!(
                    ready["event"] == "ready"
                        && ready["version"] == crate::config::client_version(),
                    "invalid executor handshake"
                );
                tracing::info!(?pid,import_sec=?ready["import_sec"],"Python executor ready");
                process
            }
        };
        p.seq += 1;
        let mut bytes = serde_json::to_vec(&json!({"id":p.seq,"task":task}))?;
        bytes.push(b'\n');
        p.input.write_all(&bytes).await?;
        p.input.flush().await?;
        loop {
            let line = p
                .lines
                .next_line()
                .await?
                .context("Python executor exited during task; learning sessions lost")?;
            let msg: Value = serde_json::from_str(&line)?;
            if msg["event"] == "progress" {
                progress.send_replace(serde_json::from_value(msg["data"].clone())?);
                continue;
            }
            if msg["event"] == "train_started" {
                if let Some(tx) = on_train_started.take() {
                    let _ = tx.send(msg["data"].clone());
                }
                continue;
            }
            anyhow::ensure!(msg["id"] == p.seq, "unexpected executor response id");
            crate::telemetry::measurements(&msg["timings"]);
            p.sessions = serde_json::from_value(msg["live_sessions"].clone())?;
            let result = match msg["event"].as_str() {
                Some("result") => Ok(msg["data"].clone()),
                Some("error") => Err(anyhow!(
                    "{}",
                    msg["error"].as_str().unwrap_or("executor task failed")
                )),
                _ => return Err(anyhow!("unknown executor response")),
            };
            tracing::info!(pid=p.pid,load_sec=?msg["load_sec"],execution_sec=?msg["execution_sec"],"Executor task finished");
            *lock = Some(p);
            return result;
        }
    }
}
