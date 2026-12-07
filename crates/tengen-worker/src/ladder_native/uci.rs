//! Third-party Xiangqi engines (UCI and UCCI) behind one move interface, refereed by `XiangqiState`.

use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tengen_games::xiangqi::XiangqiState;

pub const START_FEN: &str = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1";
const DEFAULT_CMD_TIMEOUT: Duration = Duration::from_secs(120);

/// Translate between rank numbering 0-9 (UCCI, Pikafish) and 1-10 (Fairy-Stockfish).
pub fn shift_ranks(mv: &str, delta: i32) -> Result<String> {
    let (a, b, c, d) = parse_uci_parts(mv).ok_or_else(|| anyhow!("Malformed Xiangqi move {mv:?}"))?;
    let nb = b + delta;
    let nd = d + delta;
    ensure!(
        nb >= 0 && nd >= 0,
        "Shifted rank out of bounds for move {mv:?} with delta {delta}"
    );
    Ok(format!("{a}{nb}{c}{nd}"))
}

fn parse_uci_parts(mv: &str) -> Option<(char, i32, char, i32)> {
    let bytes = mv.as_bytes();
    if bytes.len() < 4 || bytes.len() > 6 {
        return None;
    }
    let a = bytes[0] as char;
    if !('a'..='i').contains(&a) {
        return None;
    }
    let mut i = 1;
    let b_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == b_start || i - b_start > 2 || i >= bytes.len() {
        return None;
    }
    let b: i32 = mv[b_start..i].parse().ok()?;
    let c = bytes[i] as char;
    if !('a'..='i').contains(&c) {
        return None;
    }
    i += 1;
    let d_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == d_start || i - d_start > 2 || i != bytes.len() {
        return None;
    }
    let d: i32 = mv[d_start..i].parse().ok()?;
    Some((a, b, c, d))
}

fn is_valid_move_token(tok: &str) -> bool {
    parse_uci_parts(tok).is_some()
}

/// FEN after `moves` from the start position, with move/halfmove counters reset.
/// Used for EleEye UCCI fallback when it stops moving (`nobestmove`) on its own repetition rule.
pub fn board_fen(moves: &[String]) -> Result<String> {
    let mut rows = [[b'.'; 9]; 10];
    let board_part = START_FEN.split_whitespace().next().unwrap();
    for (r, row_str) in board_part.split('/').enumerate() {
        let mut c = 0usize;
        for ch in row_str.bytes() {
            if ch.is_ascii_digit() {
                c += (ch - b'0') as usize;
            } else {
                rows[r][c] = ch;
                c += 1;
            }
        }
    }
    for mv in moves {
        let (x0, y0, x1, y1) =
            parse_uci_parts(mv).ok_or_else(|| anyhow!("Malformed move in history: {mv:?}"))?;
        ensure!(
            (0..=9).contains(&y0) && (0..=9).contains(&y1),
            "Rank out of 0..=9 in board_fen move {mv:?}"
        );
        let sr = (9 - y0) as usize;
        let sc = (x0 as u8 - b'a') as usize;
        let tr = (9 - y1) as usize;
        let tc = (x1 as u8 - b'a') as usize;
        rows[tr][tc] = rows[sr][sc];
        rows[sr][sc] = b'.';
    }
    let mut fen_rows = Vec::with_capacity(10);
    for row in &rows {
        let mut s = String::with_capacity(9);
        let mut empties = 0u8;
        for &ch in row {
            if ch == b'.' {
                empties += 1;
            } else {
                if empties > 0 {
                    s.push((b'0' + empties) as char);
                    empties = 0;
                }
                s.push(ch as char);
            }
        }
        if empties > 0 {
            s.push((b'0' + empties) as char);
        }
        fen_rows.push(s);
    }
    let stm = if moves.len().is_multiple_of(2) { 'w' } else { 'b' };
    Ok(format!("{} {stm} - - 0 1", fen_rows.join("/")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum EngineDevice {
    #[default]
    Cpu,
    Gpu,
}

impl EngineDevice {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("cpu") => Ok(Self::Cpu),
            Some("gpu") => Ok(Self::Gpu),
            Some(other) => {
                bail!("Unsupported engine device {other:?} (expected \"cpu\" or \"gpu\")")
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineSpec {
    pub command: Vec<String>,
    pub limit: String,
    pub protocol: String,
    pub options: BTreeMap<String, String>,
    pub first_rank: i32,
    pub cwd: Option<PathBuf>,
    pub device: EngineDevice,
    pub max_instances: Option<usize>,
    pub cuda_visible_devices: Option<String>,
}

pub trait LadderPlayer: Send {
    fn new_game(&mut self) -> Result<()>;
    fn best_move(&mut self, state: &XiangqiState, moves: &[String]) -> Result<Option<String>>;
}

pub struct EnginePlayer {
    spec: EngineSpec,
    cmd_timeout: Duration,
    abort: Arc<AtomicBool>,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: ChildStdout,
    rx_buf: Vec<u8>,
    stderr_log: Option<tempfile::NamedTempFile>,
}

impl EnginePlayer {
    pub fn spawn(spec: EngineSpec, abort: Arc<AtomicBool>) -> Result<Self> {
        Self::spawn_with_timeout(spec, DEFAULT_CMD_TIMEOUT, abort)
    }

    pub fn spawn_with_timeout(
        spec: EngineSpec,
        cmd_timeout: Duration,
        abort: Arc<AtomicBool>,
    ) -> Result<Self> {
        ensure!(
            spec.protocol == "uci" || spec.protocol == "ucci",
            "Unsupported protocol {:?}",
            spec.protocol
        );
        ensure!(!spec.command.is_empty(), "Engine command cannot be empty");

        let stderr_log = tempfile::Builder::new()
            .prefix("xq_engine_")
            .suffix(".log")
            .tempfile()
            .ok();
        let stderr_stdio = match &stderr_log {
            Some(f) => Stdio::from(
                std::fs::OpenOptions::new()
                    .append(true)
                    .open(f.path())
                    .context("open append engine stderr log")?,
            ),
            None => Stdio::null(),
        };

        let mut cmd = Command::new(&spec.command[0]);
        cmd.args(&spec.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr_stdio);
        if let Some(cvd) = &spec.cuda_visible_devices {
            cmd.env("CUDA_VISIBLE_DEVICES", cvd);
        }
        if let Some(cwd) = &spec.cwd {
            cmd.current_dir(cwd);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Isolate engine child into its own process group so Ctrl-C on `tengen ladder`
            // lets the runner gracefully drain active games instead of killing engines mid-game.
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn engine {:?}", spec.command))?;
        let stdin = child.stdin.take().context("engine stdin missing")?;
        let stdout = child.stdout.take().context("engine stdout missing")?;

        let mut player = Self {
            spec,
            cmd_timeout,
            abort,
            child,
            stdin: Some(stdin),
            stdout,
            rx_buf: Vec::with_capacity(4096),
            stderr_log,
        };

        let proto = player.spec.protocol.clone();
        player.send(&proto)?;
        player.read_until_prefix(&[&format!("{proto}ok")], &proto)?;
        let options: Vec<(String, String)> = player
            .spec
            .options
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (name, value) in options {
            if proto == "uci" {
                player.send(&format!("setoption name {name} value {value}"))?;
            } else {
                player.send(&format!("setoption {name} {value}"))?;
            }
        }
        player.send("isready")?;
        player.read_until_prefix(&["readyok"], "isready")?;
        Ok(player)
    }

    fn send(&mut self, line: &str) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| anyhow!("Engine stdin closed"))?;
        writeln!(stdin, "{line}").with_context(|| format!("write to engine: {line}"))?;
        stdin.flush().with_context(|| format!("flush engine stdin: {line}"))?;
        Ok(())
    }

    fn stderr_snippet(&self) -> String {
        let Some(f) = &self.stderr_log else {
            return String::new();
        };
        let Ok(mut file) = std::fs::File::open(f.path()) else {
            return String::new();
        };
        let Ok(len) = file.metadata().map(|m| m.len()) else {
            return String::new();
        };
        const MAX_TAIL: u64 = 512;
        if len > MAX_TAIL && file.seek(SeekFrom::End(-(MAX_TAIL as i64))).is_err() {
            return String::new();
        }
        let mut bytes = Vec::with_capacity(len.min(MAX_TAIL) as usize);
        if file.read_to_end(&mut bytes).is_err() {
            return String::new();
        }
        let cleaned: Vec<u8> = bytes.into_iter().filter(|&b| b != 0).collect();
        String::from_utf8_lossy(&cleaned).trim().to_string()
    }

    #[cfg(unix)]
    fn wait_readable(&self, deadline: Instant, cmd: &str) -> Result<()> {
        use std::os::unix::io::AsRawFd;
        let fd = self.stdout.as_raw_fd();
        loop {
            if self.abort.load(Ordering::Relaxed) {
                bail!("Engine aborted while waiting for {cmd:?}");
            }
            let now = Instant::now();
            if now >= deadline {
                let err = self.stderr_snippet();
                bail!(
                    "Engine timed out after {:.1}s waiting for {cmd:?} (stderr: {err})",
                    self.cmd_timeout.as_secs_f64()
                );
            }
            let rem_ms = (deadline - now).as_millis().min(200) as libc::c_int;
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: valid pollfd pointing to open child stdout fd.
            let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
            if rc > 0 {
                return Ok(());
            }
            if rc < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e).context("poll engine stdout");
            }
        }
    }

    #[cfg(not(unix))]
    fn wait_readable(&self, _deadline: Instant, cmd: &str) -> Result<()> {
        if self.abort.load(Ordering::Relaxed) {
            bail!("Engine aborted while waiting for {cmd:?}");
        }
        Ok(())
    }

    fn read_until_prefix(&mut self, prefixes: &[&str], cmd: &str) -> Result<String> {
        let deadline = Instant::now() + self.cmd_timeout;
        let mut chunk = [0u8; 4096];
        loop {
            while let Some(nl) = self.rx_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = self.rx_buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let trimmed = line.trim();
                for p in prefixes {
                    if trimmed == *p || trimmed.starts_with(&format!("{p} ")) {
                        return Ok(trimmed.to_string());
                    }
                }
            }
            self.wait_readable(deadline, cmd)?;
            let n = self.stdout.read(&mut chunk).context("read engine stdout")?;
            if n == 0 {
                // Check any trailing partial line without newline before reporting EOF.
                if !self.rx_buf.is_empty() {
                    let tail = String::from_utf8_lossy(&self.rx_buf);
                    let trimmed = tail.trim();
                    for p in prefixes {
                        if trimmed == *p || trimmed.starts_with(&format!("{p} ")) {
                            let matched = trimmed.to_string();
                            self.rx_buf.clear();
                            return Ok(matched);
                        }
                    }
                }
                let status = self.child.try_wait().ok().flatten();
                let err = self.stderr_snippet();
                bail!(
                    "Engine EOF while waiting for {prefixes:?} on {cmd:?} (status={status:?}, stderr={err:?})"
                );
            }
            self.rx_buf.extend_from_slice(&chunk[..n]);
        }
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn search(&mut self, position: &str, limit: &str) -> Result<Option<String>> {
        self.send(position)?;
        let go_cmd = format!("go {limit}");
        self.send(&go_cmd)?;
        let reply = self.read_until_prefix(&["bestmove", "nobestmove"], &go_cmd)?;
        let mut parts = reply.split_whitespace();
        let head = parts.next().unwrap_or("");
        let mv = parts.next();
        if head == "bestmove" {
            if let Some(tok) = mv {
                if is_valid_move_token(tok) {
                    return Ok(Some(tok.to_string()));
                }
            }
        }
        Ok(None)
    }

    pub fn best_move_with_limit(
        &mut self,
        _state: &XiangqiState,
        moves: &[String],
        limit_override: Option<&str>,
    ) -> Result<Option<String>> {
        let limit = limit_override.unwrap_or(&self.spec.limit).to_string();
        if self.spec.protocol == "uci" {
            let shift = self.spec.first_rank;
            let pos = if moves.is_empty() {
                "position startpos".to_string()
            } else if shift != 0 {
                let shifted: Vec<String> = moves
                    .iter()
                    .map(|m| shift_ranks(m, shift))
                    .collect::<Result<_>>()?;
                format!("position startpos moves {}", shifted.join(" "))
            } else {
                format!("position startpos moves {}", moves.join(" "))
            };
            let mv = self.search(&pos, &limit)?;
            return match (mv, shift) {
                (Some(m), s) if s != 0 => Ok(Some(shift_ranks(&m, -s)?)),
                (m, _) => Ok(m),
            };
        }

        // UCCI protocol (ElephantEye): retry without move history when it calls its own draw.
        let pos = if moves.is_empty() {
            format!("position fen {START_FEN}")
        } else {
            format!("position fen {START_FEN} moves {}", moves.join(" "))
        };
        if let Some(mv) = self.search(&pos, &limit)? {
            return Ok(Some(mv));
        }
        let fen = board_fen(moves)?;
        self.search(&format!("position fen {fen}"), &limit)
    }
}

impl LadderPlayer for EnginePlayer {
    fn new_game(&mut self) -> Result<()> {
        if let Some(f) = &self.stderr_log {
            let _ = f.as_file().set_len(0);
        }
        if self.spec.protocol == "uci" {
            self.send("ucinewgame")?;
        } else {
            self.send("setoption newgame")?;
        }
        self.send("isready")?;
        self.read_until_prefix(&["readyok"], "isready")?;
        Ok(())
    }

    fn best_move(&mut self, state: &XiangqiState, moves: &[String]) -> Result<Option<String>> {
        self.best_move_with_limit(state, moves, None)
    }
}

impl Drop for EnginePlayer {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = writeln!(stdin, "quit");
            let _ = stdin.flush();
        }
        #[cfg(unix)]
        {
            // Kill the entire isolated process group in case the engine spawned helpers (e.g. node/python).
            let pid = self.child.id();
            unsafe {
                libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct EngineProcessKey {
    command: Vec<String>,
    protocol: String,
    options: BTreeMap<String, String>,
    first_rank: i32,
    cwd: Option<PathBuf>,
    device: EngineDevice,
    cuda_visible_devices: Option<String>,
}

impl EngineProcessKey {
    fn from_spec(spec: &EngineSpec) -> Self {
        Self {
            command: spec.command.clone(),
            protocol: spec.protocol.clone(),
            options: spec.options.clone(),
            first_rank: spec.first_rank,
            cwd: spec.cwd.clone(),
            device: spec.device,
            cuda_visible_devices: spec.cuda_visible_devices.clone(),
        }
    }
}

#[derive(Default)]
struct BucketState {
    idle: Vec<EnginePlayer>,
    in_use: usize,
    closed: bool,
}

struct EngineBucket {
    key: EngineProcessKey,
    template_spec: EngineSpec,
    max_instances: Option<usize>,
    state: Mutex<BucketState>,
    cv: Condvar,
}

impl EngineBucket {
    fn has_capacity(in_use: usize, max_instances: Option<usize>, needed: usize) -> bool {
        max_instances.is_none_or(|m| in_use + needed <= m)
    }
}

struct SlotReservation {
    bucket: Arc<EngineBucket>,
    count: usize,
}

impl SlotReservation {
    fn take_one(&mut self) {
        assert!(self.count > 0);
        self.count -= 1;
    }
}

impl Drop for SlotReservation {
    fn drop(&mut self) {
        if self.count == 0 {
            return;
        }
        let mut st = self.bucket.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_use = st.in_use.saturating_sub(self.count);
        self.bucket.cv.notify_all();
    }
}

/// Checked-out warm `EnginePlayer` lease tied to a specific search `limit`.
pub struct PooledEngineLease {
    bucket: Arc<EngineBucket>,
    limit: String,
    player: Option<EnginePlayer>,
    tainted: bool,
}

impl LadderPlayer for PooledEngineLease {
    fn new_game(&mut self) -> Result<()> {
        let Some(p) = self.player.as_mut() else {
            bail!("Pooled engine already released");
        };
        if let Err(err) = p.new_game() {
            self.tainted = true;
            return Err(err);
        }
        Ok(())
    }

    fn best_move(&mut self, state: &XiangqiState, moves: &[String]) -> Result<Option<String>> {
        let Some(p) = self.player.as_mut() else {
            bail!("Pooled engine already released");
        };
        match p.best_move_with_limit(state, moves, Some(&self.limit)) {
            Ok(mv) => Ok(mv),
            Err(err) => {
                self.tainted = true;
                Err(err)
            }
        }
    }
}

impl Drop for PooledEngineLease {
    fn drop(&mut self) {
        let mut maybe_player = self.player.take();
        let reusable = match maybe_player.as_mut() {
            Some(p) => !self.tainted && p.is_alive(),
            None => false,
        };
        if !reusable {
            drop(maybe_player.take());
        }
        let discard = {
            let mut st = self.bucket.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = maybe_player.take() {
                if !st.closed {
                    st.in_use = st.in_use.saturating_sub(1);
                    st.idle.push(p);
                    self.bucket.cv.notify_all();
                    None
                } else {
                    Some(p)
                }
            } else {
                st.in_use = st.in_use.saturating_sub(1);
                self.bucket.cv.notify_all();
                None
            }
        };
        if let Some(p) = discard {
            drop(p);
            let mut st = self.bucket.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_use = st.in_use.saturating_sub(1);
            self.bucket.cv.notify_all();
        }
    }
}

/// Thread-safe, deadlock-free warm process pool for external UCI/UCCI engines.
pub struct EnginePool {
    buckets: Vec<Arc<EngineBucket>>,
    by_id: HashMap<String, (Arc<EngineBucket>, String)>,
    abort: Arc<AtomicBool>,
}

impl EnginePool {
    pub fn try_new(specs: &HashMap<String, EngineSpec>, abort: Arc<AtomicBool>) -> Result<Self> {
        let mut by_key: BTreeMap<EngineProcessKey, Arc<EngineBucket>> = BTreeMap::new();
        let mut bucket_specs: HashMap<EngineProcessKey, (EngineSpec, Option<usize>)> =
            HashMap::new();

        for spec in specs.values() {
            if let Some(m) = spec.max_instances {
                ensure!(m >= 1, "EngineSpec max_instances must be >= 1 (got {m})");
            }
            let key = EngineProcessKey::from_spec(spec);
            let entry = bucket_specs
                .entry(key)
                .or_insert_with(|| (spec.clone(), spec.max_instances));
            entry.1 = match (entry.1, spec.max_instances) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }

        for (key, (template_spec, explicit_max)) in bucket_specs {
            let max_instances = explicit_max.or(match key.device {
                EngineDevice::Gpu => Some(2),
                EngineDevice::Cpu => None,
            });
            let bucket = Arc::new(EngineBucket {
                key: key.clone(),
                template_spec,
                max_instances,
                state: Mutex::new(BucketState::default()),
                cv: Condvar::new(),
            });
            by_key.insert(key, bucket);
        }

        let mut by_id = HashMap::with_capacity(specs.len());
        let buckets: Vec<Arc<EngineBucket>> = by_key.values().cloned().collect();
        for (id, spec) in specs {
            let key = EngineProcessKey::from_spec(spec);
            let bucket = Arc::clone(by_key.get(&key).expect("bucket exists"));
            by_id.insert(id.clone(), (bucket, spec.limit.clone()));
        }

        Ok(Self {
            buckets,
            by_id,
            abort,
        })
    }

    pub fn contains(&self, player_id: &str) -> bool {
        self.by_id.contains_key(player_id)
    }

    fn reserve_slots(
        &self,
        bucket: &Arc<EngineBucket>,
        needed: usize,
    ) -> Result<(SlotReservation, Vec<EnginePlayer>)> {
        if let Some(max_inst) = bucket.max_instances {
            ensure!(
                needed <= max_inst,
                "Cannot check out {needed} concurrent instances of engine with max_instances={max_inst}"
            );
        }
        let mut st = bucket.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut stale = Vec::new();
        loop {
            if st.closed || self.abort.load(Ordering::Relaxed) {
                drop(st);
                drop(stale);
                bail!("EnginePool shut down or aborted while waiting for slot");
            }
            if EngineBucket::has_capacity(st.in_use, bucket.max_instances, needed) {
                st.in_use += needed;
                let mut popped = Vec::with_capacity(needed);
                while popped.len() < needed {
                    let Some(mut p) = st.idle.pop() else {
                        break;
                    };
                    if p.is_alive() {
                        popped.push(p);
                    } else {
                        stale.push(p);
                    }
                }
                drop(st);
                drop(stale);
                return Ok((
                    SlotReservation {
                        bucket: Arc::clone(bucket),
                        count: needed,
                    },
                    popped,
                ));
            }
            let (guard, _) = bucket
                .cv
                .wait_timeout(st, Duration::from_millis(200))
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
    }

    fn materialize_lease(
        &self,
        bucket: &Arc<EngineBucket>,
        limit: String,
        idle: &mut Vec<EnginePlayer>,
        guard: &mut SlotReservation,
    ) -> Result<PooledEngineLease> {
        let player = if let Some(p) = idle.pop() {
            p
        } else {
            EnginePlayer::spawn(bucket.template_spec.clone(), Arc::clone(&self.abort))?
        };
        guard.take_one();
        Ok(PooledEngineLease {
            bucket: Arc::clone(bucket),
            limit,
            player: Some(player),
            tainted: false,
        })
    }

    pub fn checkout(&self, player_id: &str) -> Result<PooledEngineLease> {
        let (bucket, limit) = self
            .by_id
            .get(player_id)
            .ok_or_else(|| anyhow!("Unknown pooled engine player {player_id:?}"))?;
        let (mut guard, mut idle) = self.reserve_slots(bucket, 1)?;
        self.materialize_lease(bucket, limit.clone(), &mut idle, &mut guard)
    }

    /// Check out both players of a match without lock-order cycles or same-bucket starvation.
    pub fn checkout_pair(
        &self,
        first: &str,
        second: &str,
    ) -> Result<(PooledEngineLease, PooledEngineLease)> {
        let (bucket_a, limit_a) = self
            .by_id
            .get(first)
            .ok_or_else(|| anyhow!("Unknown pooled engine player {first:?}"))?;
        let (bucket_b, limit_b) = self
            .by_id
            .get(second)
            .ok_or_else(|| anyhow!("Unknown pooled engine player {second:?}"))?;

        if Arc::ptr_eq(bucket_a, bucket_b) {
            let (mut guard, mut idle) = self.reserve_slots(bucket_a, 2)?;
            let lease_a = self.materialize_lease(bucket_a, limit_a.clone(), &mut idle, &mut guard)?;
            match self.materialize_lease(bucket_b, limit_b.clone(), &mut idle, &mut guard) {
                Ok(lease_b) => Ok((lease_a, lease_b)),
                Err(err) => {
                    // Return any leftover popped idle process before dropping guard/lease_a.
                    if !idle.is_empty() {
                        let mut st = bucket_a.state.lock().unwrap_or_else(|e| e.into_inner());
                        if !st.closed {
                            st.idle.append(&mut idle);
                        }
                    }
                    drop(lease_a);
                    Err(err)
                }
            }
        } else if bucket_a.key <= bucket_b.key {
            let lease_a = self.checkout(first)?;
            let lease_b = self.checkout(second)?;
            Ok((lease_a, lease_b))
        } else {
            let lease_b = self.checkout(second)?;
            let lease_a = self.checkout(first)?;
            Ok((lease_a, lease_b))
        }
    }

    pub fn shutdown(&self) {
        let mut drained = Vec::new();
        for bucket in &self.buckets {
            let mut st = bucket.state.lock().unwrap_or_else(|e| e.into_inner());
            st.closed = true;
            drained.append(&mut st.idle);
            bucket.cv.notify_all();
        }
        drop(drained);
    }
}

impl Drop for EnginePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Debug, Clone)]
pub struct GameOutcome {
    pub red_score: f64,
    pub end: String,
    pub moves: Vec<String>,
    pub actions: Vec<u16>,
    pub red_ms: f64,
    pub black_ms: f64,
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// Play one Xiangqi game from `opening`, refereed by `XiangqiState` with `max_moves = 0`.
pub fn play_game(
    red: &mut dyn LadderPlayer,
    black: &mut dyn LadderPlayer,
    opening: &[String],
) -> Result<GameOutcome> {
    let mut state = XiangqiState::initial();
    let mut moves = Vec::with_capacity(opening.len() + 64);
    let mut actions = Vec::with_capacity(opening.len() + 64);

    for uci in opening {
        let act = state
            .uci_to_action(uci)
            .map_err(|e| anyhow!("Invalid opening move {uci:?}: {e}"))?;
        state.step_in_place(act);
        moves.push(uci.clone());
        actions.push(act as u16);
    }

    red.new_game()?;
    black.new_game()?;

    let mut secs = [0.0f64; 2];
    let mut turns = [0u64; 2];
    let mut end = "rules";

    let value: f64 = loop {
        if let Some(v) = state.terminal_value(0) {
            break v as f64;
        }
        let side = moves.len() % 2;
        let started = Instant::now();
        let mv = if side == 0 {
            red.best_move(&state, &moves)?
        } else {
            black.best_move(&state, &moves)?
        };
        secs[side] += started.elapsed().as_secs_f64();
        turns[side] += 1;

        let Some(mv) = mv else {
            end = "resign";
            break -1.0;
        };
        match state.uci_to_action(&mv) {
            Ok(act) if state.legal_actions(0).contains(&act) => {
                state.step_in_place(act);
                moves.push(mv);
                actions.push(act as u16);
            }
            _ => {
                end = "illegal_move";
                break -1.0;
            }
        }
    };

    let mover_score = 0.5 + 0.5 * value;
    let red_score = if moves.len().is_multiple_of(2) {
        mover_score
    } else {
        1.0 - mover_score
    };
    Ok(GameOutcome {
        red_score,
        end: end.to_string(),
        moves,
        actions,
        red_ms: round1(1000.0 * secs[0] / (turns[0].max(1) as f64)),
        black_ms: round1(1000.0 * secs[1] / (turns[1].max(1) as f64)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shift_ranks_and_board_fen() {
        assert_eq!(shift_ranks("h2e2", 1).unwrap(), "h3e3");
        assert_eq!(shift_ranks("b10c8", -1).unwrap(), "b9c7");
        assert_eq!(shift_ranks("h3e3", -1).unwrap(), "h2e2");
        assert!(shift_ranks("bad", 1).is_err());

        assert_eq!(board_fen(&[]).unwrap(), START_FEN);
        let after_one = board_fen(&["h2e2".to_string()]).unwrap();
        assert_eq!(
            after_one,
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR b - - 0 1"
        );
    }

    struct ScriptedPlayer {
        moves: Vec<Option<String>>,
        idx: usize,
    }

    impl LadderPlayer for ScriptedPlayer {
        fn new_game(&mut self) -> Result<()> {
            self.idx = 0;
            Ok(())
        }
        fn best_move(&mut self, _state: &XiangqiState, _moves: &[String]) -> Result<Option<String>> {
            let out = self.moves.get(self.idx).cloned().unwrap_or(None);
            self.idx += 1;
            Ok(out)
        }
    }

    #[test]
    fn test_play_game_resign_and_illegal_forfeit() {
        let mut red = ScriptedPlayer {
            moves: vec![Some("h2e2".to_string()), None],
            idx: 0,
        };
        let mut black = ScriptedPlayer {
            moves: vec![Some("h9g7".to_string())],
            idx: 0,
        };
        let res = play_game(&mut red, &mut black, &[]).unwrap();
        assert_eq!(res.end, "resign");
        assert_eq!(res.red_score, 0.0);
        assert_eq!(res.moves, vec!["h2e2", "h9g7"]);
        assert_eq!(res.actions.len(), 2);

        let mut red2 = ScriptedPlayer {
            moves: vec![Some("a0a9".to_string())], // illegal jump over pawn/rook
            idx: 0,
        };
        let mut black2 = ScriptedPlayer {
            moves: vec![],
            idx: 0,
        };
        let res2 = play_game(&mut red2, &mut black2, &[]).unwrap();
        assert_eq!(res2.end, "illegal_move");
        assert_eq!(res2.red_score, 0.0);
    }

    #[cfg(unix)]
    #[test]
    fn test_engine_partial_line_times_out_and_respects_abort() {
        // Fake UCI engine that replies to handshake, then prints a partial line without newline and sleeps.
        let script = r#"
while IFS= read -r line; do
  case "$line" in
    uci) printf 'uciok\n' ;;
    isready) printf 'readyok\n' ;;
    go*) printf 'bestmove '; sleep 5 ;;
  esac
done
"#;
        let spec = EngineSpec {
            command: vec!["sh".into(), "-c".into(), script.into()],
            limit: "nodes 1".into(),
            protocol: "uci".into(),
            options: BTreeMap::new(),
            first_rank: 0,
            cwd: None,
            device: EngineDevice::Cpu,
            max_instances: None,
            cuda_visible_devices: None,
        };
        let abort = Arc::new(AtomicBool::new(false));
        let mut p =
            EnginePlayer::spawn_with_timeout(spec.clone(), Duration::from_millis(350), abort)
                .unwrap();
        let state = XiangqiState::initial();
        let started = Instant::now();
        let err = p.best_move(&state, &[]).unwrap_err();
        assert!(
            err.to_string().contains("timed out"),
            "expected timeout, got {err}"
        );
        assert!(started.elapsed() < Duration::from_secs(2));

        // Now verify abort flag cancels promptly without waiting for timeout.
        let abort2 = Arc::new(AtomicBool::new(false));
        let mut p2 = EnginePlayer::spawn_with_timeout(
            spec,
            Duration::from_secs(30),
            Arc::clone(&abort2),
        )
        .unwrap();
        let flag = Arc::clone(&abort2);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            flag.store(true, Ordering::Release);
        });
        let started2 = Instant::now();
        let err2 = p2.best_move(&state, &[]).unwrap_err();
        assert!(err2.to_string().contains("aborted"), "got {err2}");
        assert!(started2.elapsed() < Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[test]
    fn test_engine_pool_reuses_processes_evicts_crashed_and_avoids_deadlock() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("pids_and_limits.log");
        let script = r#"
log="$1"
echo "INIT:$$" >> "$log"
crash_next=0
while IFS= read -r line; do
  case "$line" in
    uci) printf 'uciok\n' ;;
    isready) printf 'readyok\n' ;;
    ucinewgame) ;;
    go*)
      echo "GO:$$:$line" >> "$log"
      if [ "$crash_next" = "1" ]; then
        exit 1
      fi
      case "$line" in
        *nodes\ 2*) crash_next=1 ;;
      esac
      printf 'bestmove h2e2\n'
      ;;
    quit) break ;;
  esac
done
"#;
        let script_path = dir.path().join("fake_uci.sh");
        std::fs::write(&script_path, script).unwrap();

        let make_spec = |limit: &str| EngineSpec {
            command: vec![
                "sh".into(),
                script_path.display().to_string(),
                log_path.display().to_string(),
            ],
            limit: limit.into(),
            protocol: "uci".into(),
            options: BTreeMap::new(),
            first_rank: 0,
            cwd: None,
            device: EngineDevice::Gpu,
            max_instances: Some(2),
            cuda_visible_devices: None,
        };
        let mut specs = HashMap::new();
        specs.insert("eng@n1".into(), make_spec("nodes 1"));
        specs.insert("eng@n32".into(), make_spec("nodes 32"));
        specs.insert("eng@n2".into(), make_spec("nodes 2"));

        let abort = Arc::new(AtomicBool::new(false));
        let pool = Arc::new(EnginePool::try_new(&specs, abort).unwrap());
        let state = XiangqiState::initial();

        // 1. Sequential checkouts across different tiers reuse a single warm process.
        {
            let mut l1 = pool.checkout("eng@n1").unwrap();
            l1.new_game().unwrap();
            assert_eq!(l1.best_move(&state, &[]).unwrap().as_deref(), Some("h2e2"));
        }
        {
            let mut l32 = pool.checkout("eng@n32").unwrap();
            l32.new_game().unwrap();
            assert_eq!(l32.best_move(&state, &[]).unwrap().as_deref(), Some("h2e2"));
        }
        let log_txt = std::fs::read_to_string(&log_path).unwrap();
        let init_pids: Vec<&str> = log_txt
            .lines()
            .filter_map(|l| l.strip_prefix("INIT:"))
            .collect();
        assert_eq!(init_pids.len(), 1, "expected single warm process, got {init_pids:?}");
        assert!(log_txt.contains("GO:"));
        assert!(log_txt.contains("go nodes 1"));
        assert!(log_txt.contains("go nodes 32"));

        // 2. Concurrent same-bucket pair checkouts with max_instances=2 never deadlock.
        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool_c = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let st = XiangqiState::initial();
                for _ in 0..6 {
                    let (mut a, mut b) = pool_c.checkout_pair("eng@n1", "eng@n32").unwrap();
                    a.new_game().unwrap();
                    b.new_game().unwrap();
                    assert_eq!(a.best_move(&st, &[]).unwrap().as_deref(), Some("h2e2"));
                    assert_eq!(b.best_move(&st, &[]).unwrap().as_deref(), Some("h2e2"));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let log_after_pairs = std::fs::read_to_string(&log_path).unwrap();
        let pair_init_pids: Vec<&str> = log_after_pairs
            .lines()
            .filter_map(|l| l.strip_prefix("INIT:"))
            .collect();
        assert!(
            pair_init_pids.len() <= 2,
            "expected at most max_instances=2 processes, got {pair_init_pids:?}"
        );

        // 3. Crashed/errored process is evicted and replaced cleanly on next checkout.
        {
            let mut crash = pool.checkout("eng@n2").unwrap();
            crash.new_game().unwrap();
            assert_eq!(crash.best_move(&state, &[]).unwrap().as_deref(), Some("h2e2"));
            assert!(crash.best_move(&state, &[]).is_err());
        }
        {
            let mut ok_after = pool.checkout("eng@n1").unwrap();
            ok_after.new_game().unwrap();
            assert_eq!(
                ok_after.best_move(&state, &[]).unwrap().as_deref(),
                Some("h2e2")
            );
        }
        pool.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn test_engine_pool_drops_tainted_child_before_releasing_slot_and_resets_stderr() {
        let dir = tempfile::tempdir().unwrap();
        let active_dir = dir.path().join("live");
        std::fs::create_dir_all(&active_dir).unwrap();
        let peak_file = dir.path().join("peak.txt");
        let max_seen_script = r#"
live_dir="$1"
echo "$$" > "$live_dir/$$"
cnt=0
for f in "$live_dir"/*; do
  [ -f "$f" ] || continue
  pid=$(cat "$f" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    cnt=$((cnt + 1))
  else
    rm -f "$f"
  fi
done
echo "$cnt" >> "$2"
while IFS= read -r line; do
  case "$line" in
    uci) printf 'uciok\n' ;;
    isready) printf 'readyok\n' ;;
    ucinewgame) ;;
    go*)
      printf 'line_err_0123456789\n' >&2
      printf 'bestmove h2e2\n'
      ;;
    quit)
      break
      ;;
  esac
done
"#;
        let script_path = dir.path().join("count_live.sh");
        std::fs::write(&script_path, max_seen_script).unwrap();
        let spec = EngineSpec {
            command: vec![
                "sh".into(),
                script_path.display().to_string(),
                active_dir.display().to_string(),
                peak_file.display().to_string(),
            ],
            limit: "nodes 1".into(),
            protocol: "uci".into(),
            options: BTreeMap::new(),
            first_rank: 0,
            cwd: None,
            device: EngineDevice::Gpu,
            max_instances: Some(1),
            cuda_visible_devices: None,
        };
        let mut specs = HashMap::new();
        specs.insert("px@n1".into(), spec.clone());
        let abort = Arc::new(AtomicBool::new(false));
        let pool = Arc::new(EnginePool::try_new(&specs, Arc::clone(&abort)).unwrap());

        let pool_w = Arc::clone(&pool);
        let first = pool.checkout("px@n1").unwrap();
        let waiter = std::thread::spawn(move || {
            let _second = pool_w.checkout("px@n1").unwrap();
        });
        std::thread::sleep(Duration::from_millis(50));
        // Dropping first (marked tainted via panic or inner taint by exiting) -> actually mark
        // tainted by dropping a wrapper or test direct tainted drop via private field in unit test:
        {
            let mut l = first;
            l.tainted = true;
        }
        waiter.join().unwrap();
        pool.shutdown();

        let peaks: Vec<usize> = std::fs::read_to_string(&peak_file)
            .unwrap()
            .lines()
            .map(|l| l.trim().parse::<usize>().unwrap())
            .collect();
        assert!(peaks.iter().all(|&c| c <= 1), "live count exceeded max_instances=1: {peaks:?}");

        // Verify stderr_log is truncated on new_game() and tail-bounded in stderr_snippet().
        let err_payload = format!("{}TAIL_END", "X".repeat(1200));
        let p_err_script = format!(
            r#"
while IFS= read -r line; do
  case "$line" in
    uci) printf 'uciok\n' ;;
    isready) printf 'readyok\n' ;;
    ucinewgame) ;;
    go*)
      printf '%s\n' '{err_payload}' >&2
      printf 'bestmove h2e2\n'
      ;;
    quit) break ;;
  esac
done
"#
        );
        let err_spec = EngineSpec {
            command: vec!["sh".into(), "-c".into(), p_err_script.into()],
            limit: "nodes 1".into(),
            protocol: "uci".into(),
            options: BTreeMap::new(),
            first_rank: 0,
            cwd: None,
            device: EngineDevice::Cpu,
            max_instances: None,
            cuda_visible_devices: None,
        };
        let mut ep = EnginePlayer::spawn(err_spec, abort).unwrap();
        let st = XiangqiState::initial();
        let _ = ep.best_move(&st, &[]).unwrap();
        let snip = ep.stderr_snippet();
        assert!(snip.len() <= 512, "snippet length {} > 512", snip.len());
        assert!(snip.ends_with("TAIL_END"), "expected tail, got {snip:?}");
        ep.new_game().unwrap();
        assert!(ep.stderr_snippet().is_empty(), "new_game must truncate stderr log");
    }
}
