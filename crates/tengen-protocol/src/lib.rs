use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const LEASE_TTL_SECS: u64 = 10 * 60;
pub const HEARTBEAT_SECS: u64 = 120;
pub const IDLE_MIN_SECS: u64 = 1;
pub const IDLE_MAX_SECS: u64 = 120;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerRole {
    Actor,
    Evaluator,
    Learner,
}

impl WorkerRole {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkerRole::Actor => "actor",
            WorkerRole::Evaluator => "evaluator",
            WorkerRole::Learner => "learner",
        }
    }

    pub fn from_str_lossy(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "actor" => Ok(WorkerRole::Actor),
            "evaluator" | "eval" => Ok(WorkerRole::Evaluator),
            "learner" | "train" => Ok(WorkerRole::Learner),
            other => Err(format!(
                "Unsupported role '{other}'; valid: actor, evaluator, learner"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeCapabilities {
    #[serde(default)]
    pub client_version: u32,
    pub engine_commit: Option<String>,
    pub engine_dirty: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_backend: Option<String>,
    pub torch_version: Option<String>,
    pub driver_version: Option<String>,
    pub os: String,
    pub arch: String,
    pub gpu_name: Option<String>,
    pub gpu_vram_mb: Option<u64>,
    pub cpu_cores: usize,
    pub python_available: bool,
    pub supported_games: Vec<String>,
    pub worker_version: String,
    /// External engines this node can run evaluations against: "rapfi", "pikafish", "katago".
    #[serde(default)]
    pub external_engines: Vec<String>,
    #[serde(default)]
    pub internal_eval: bool,
    #[serde(default)]
    pub eval_opponent_pairs: bool,
    #[serde(default)]
    pub budget_probe: bool,
    /// Optional LAN/Tailscale `host:port` endpoints where this worker serves verified cache blobs to same-account peers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub p2p_addrs: Vec<String>,
    /// Shard formats this node can read (`SHARD_FORMATS`); the Hub only hands a node shards of these formats.
    /// Absent means [3].
    #[serde(default)]
    pub shard_formats: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegisterNodeRequest {
    pub node_name: String,
    pub machine_fingerprint: String,
    pub roles: Vec<WorkerRole>,
    pub capabilities: NodeCapabilities,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountPeer {
    pub node_id: String,
    pub node_name: String,
    #[serde(default)]
    pub addrs: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AccountPeersResponse {
    #[serde(default)]
    pub peers: Vec<AccountPeer>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegisterNodeResponse {
    pub node_id: String,
    pub owner_user_id: String,
    pub owner_name: String,
    pub approval_status: String,
    pub can_learn: bool,
    pub can_evaluate: bool,
    pub allowed_roles: Vec<WorkerRole>,
    #[serde(default)]
    pub peers: Vec<AccountPeer>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunSummary {
    pub epoch: i64,
    pub id: String,
    pub title: String,
    pub game: String,
    pub arm: String,
    pub seed: i64,
    pub status: String,
    pub current_round: i64,
    pub target_rounds: i64,
    pub samples_per_round: i64,
    pub reuse: i64,
    pub sample_credit: i64,
    pub milestone_interval: i64,
    pub max_model_lag_rounds: i64,
    pub total_evals: i64,
    pub total_games: i64,
    pub total_rows: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactDownload {
    pub url: String,
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
    pub filename: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_base: Option<Box<ArtifactDownload>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeltaBaseHint {
    pub round: i64,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalOpponent {
    pub milestone: i64,
    pub checkpoint_download: ArtifactDownload,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyModel {
    pub round: i64,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub filename: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_base: Option<ArtifactDownload>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleOutcomes {
    pub model_round: i64,
    pub rule: String,
    pub first_wins: u64,
    pub draws: u64,
    pub second_wins: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardOutcome {
    Ingested,
    Deferred,
    Rejected,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    Corrupt,
    Stale,
    Numeric,
    Violation,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalOutcome {
    Accepted,
    Rejected,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardVerdict {
    pub max_numeric_ratio: Option<f64>,
    pub shard_id: String,
    pub outcome: ShardOutcome,
    pub reason_code: Option<RejectReason>,
    pub games_skipped: u64,
    pub reason: Option<String>,
    pub log_e: Option<f64>,
    pub evals_verified: u64,
    pub games_verified: u64,
    pub outcomes: Vec<RuleOutcomes>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckLevel {
    Normal,
    High,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardInput {
    pub producer_epoch: i64,
    pub node_id: String,
    pub target_evals: i64,
    pub model_rounds: Vec<i64>,
    pub check_level: CheckLevel,
    pub shard_id: String,
    pub url: String,
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
    pub model_round: i64,
    pub actor_id: String,
    pub evals_spent: i64,
    pub games_count: i64,
    pub rows_count: i64,
    pub signature_json: String,
    #[serde(default)]
    pub config_overrides: Value,
    /// `Some("deferred")` when the Hub leaves the neural audit of this shard to a separate evaluator: the learner
    /// still replays and root-checks it to build exact training targets, but skips the sampled leaf trees and
    /// re-searches. Absent means the learner audits inline as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<String>,
    /// `Some("exempt")` when the site's verification mode exempts this shard's producer: the learner may build the
    /// training targets from the producer's own root outputs (shard member `root_outputs`) instead of its own root
    /// forward. `"full"` or absent (an older Hub) keeps the learner's full root forward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<String>,
    /// The format the producer wrote (`meta_json.schema_version`); absent means 3. The learner rejects a file that
    /// declares another one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_format: Option<u32>,
}

impl ShardInput {
    pub const AUDIT_DEFERRED: &'static str = "deferred";
    pub const VERIFICATION_EXEMPT: &'static str = "exempt";

    pub fn audit_deferred(&self) -> bool {
        self.audit.as_deref() == Some(Self::AUDIT_DEFERRED)
    }

    pub fn verification_exempt(&self) -> bool {
        self.verification.as_deref() == Some(Self::VERIFICATION_EXEMPT)
    }
}

/// Shard formats (`meta_json.schema_version`) this client reads: 3 is the eight schema-3 members, 4 adds
/// `root_outputs`. Mirrors `SHARD_FORMATS` in minimax_flow/shard_records.py.
pub const SHARD_FORMATS: [u32; 2] = [3, 4];
/// The format of shards that do not declare one (older Hubs and clients).
pub const DEFAULT_SHARD_FORMAT: u32 = 3;

fn default_shard_format() -> u32 {
    DEFAULT_SHARD_FORMAT
}

fn is_default_shard_format(format: &u32) -> bool {
    *format == DEFAULT_SHARD_FORMAT
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskPayload {
    Import {run: RunSummary, config_overrides: Value, round:i64},
    SelfPlayBatch {
        run: RunSummary,
        model_round: i64,
        target_evals: i64,
        model_download: ArtifactDownload,
        config_overrides: Value,
        /// The shard format the Hub asks for: 3 (default) or 4, which adds the producer's root network outputs
        /// (member `root_outputs`). The actor reports the format it actually wrote in `self_play_done.shard_format`
        /// (the PyTorch actor always writes 3), and everything downstream follows the reported format.
        #[serde(default = "default_shard_format", skip_serializing_if = "is_default_shard_format")]
        shard_format: u32,
    },
    EvalMilestone {
        run: RunSummary,
        milestone: i64,
        checkpoint_download: ArtifactDownload,
        config_overrides: Value,
        #[serde(default)]
        opponents: Vec<EvalOpponent>,
    },
    VerifyEval {
        run: RunSummary,
        milestone: i64,
        checkpoint_download: ArtifactDownload,
        report_download: ArtifactDownload,
        config_overrides: Value,
        #[serde(default)]
        opponents: Vec<EvalOpponent>,
    },
    LearnRound {
        verify_models: Vec<VerifyModel>,
        run: RunSummary,
        from_round: i64,
        target_round: i64,
        shards: Vec<ShardInput>,
        resume_download: Option<ArtifactDownload>,
        #[serde(default)]
        resume_replay_chunks: Vec<ArtifactDownload>,
        #[serde(default)]
        chunked_resume: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        delta_base: Option<DeltaBaseHint>,
        upload_resume: bool,
        #[serde(default)]
        release_session: bool,
        is_milestone: bool,
        session_id: Option<String>,
        config_overrides: Value,
        /// Set on a lookahead lease: the sample credit comes from the resident session's previous round instead of
        /// `run.sample_credit`, which predates the parent round that has not been committed yet.
        #[serde(default)]
        sample_credit_from_session: bool,
    },
    /// Audit shards a learner already ingested with `audit: "deferred"`, without uploading anything.
    VerifyShards {
        run: RunSummary,
        shards: Vec<ShardInput>,
        verify_models: Vec<VerifyModel>,
        config_overrides: Value,
    },
    /// Same-model horizontal search-elasticity probe (`to_evals` vs `from_evals`) for idea-0044.
    EvalBudgetProbe {
        run: RunSummary,
        probe_id: i64,
        milestone: i64,
        from_evals: u32,
        to_evals: u32,
        pairs: u32,
        checkpoint_download: ArtifactDownload,
        config_overrides: Value,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskLease {
    pub lease_id: String,
    pub run_id: String,
    pub expires_at: String,
    pub heartbeat_interval_sec: u64,
    pub payload: TaskPayload,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveSession {
    pub run_id: String,
    pub session_id: String,
    pub round: i64,
    pub epoch: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskLeaseRequest {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_runs: Vec<String>,
    pub live_sessions: Vec<LiveSession>,
    pub node_id: String,
    pub roles: Vec<WorkerRole>,
    pub games: Vec<String>,
    pub run_id: Option<String>,
    pub driver: String,
    /// An actor lease whose self-check, upload and `/complete` still run in the background: the Hub must not
    /// reclaim it while granting the next lease.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalizing_lease_id: Option<String>,
    /// True once a learner received a first shutdown signal and is running a final handover round to save its
    /// unarchived resident session before exiting.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub departing: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskLeaseResponse {
    pub lease: Option<TaskLease>,
    pub retry_after_sec: u64,
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discard_sessions: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReleaseSessionsRequest {
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sessions: Vec<LiveSession>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskHeartbeatRequest {
    pub node_id: String,
    pub evals_done: u64,
    pub games_done: u64,
    pub sps: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskHeartbeatResponse {
    pub ok: bool,
    pub cancel: bool,
    pub expires_at: Option<String>,
}

/// What a lease may upload. The Hub names the object; the node only declares size and SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Shard,
    Report,
    ActorModel,
    Resume,
    ReplayChunk,
}

/// `POST /api/v1/tasks/{lease_id}/uploads`, sent after the file exists and before it is uploaded.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UploadRequest {
    pub node_id: String,
    pub kind: ArtifactKind,
    pub size_bytes: u64,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_base_sha256: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UploadGrant {
    pub url: String,
    /// Covered by the signature, so they must be sent exactly as given.
    pub headers: BTreeMap<String, String>,
    pub expires_in: u64,
}

/// `POST /api/v1/tasks/{lease_id}/resume`, sent after uploading a deferred resume artifact.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResumeCommitRequest {
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replay_chunks: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrefetchActorModel {
    pub round: i64,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub filename: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_base: Option<ArtifactDownload>,
}

/// `POST /api/v1/tasks/{lease_id}/prefetch`, read-only poll for next-round pending shards or latest actor model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskPrefetchRequest {
    pub node_id: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskPrefetchResponse {
    #[serde(default)]
    pub shards: Vec<ShardInput>,
    #[serde(default)]
    pub verify_models: Vec<VerifyModel>,
    #[serde(default)]
    pub actor_model: Option<PrefetchActorModel>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleGameRecord {
    pub game_id: String,
    pub opponent: String,
    pub rule: String,
    pub result: String,
    pub tengen_color: String,
    pub moves: Vec<u16>,
    pub moves_uci: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CompletionReport {
    ImportDone { round:i64, arm:String, seed:i64, samples_per_round:i64, config_overrides:Value },
    SelfPlayDone {
        epoch: i64,
        self_check_sec: f64,
        model_rounds: Vec<i64>,
        model_round: i64,
        evals_spent: i64,
        games_count: i64,
        rows_count: i64,
        wall_sec: f64,
        signature_json: String,
        /// The format of the uploaded shard (`meta_json.schema_version`), which may differ from the one the lease asked.
        #[serde(default = "default_shard_format")]
        shard_format: u32,
    },
    EvalDone {
        self_check_sec: f64,
        milestone: i64,
        wall_sec: f64,
    },
    VerifyEvalDone {
        milestone: i64,
        outcome: EvalOutcome,
        reason_code: Option<RejectReason>,
        log_e: Option<f64>,
        reason: Option<String>,
        wall_sec: f64,
    },
    LearnDone {
        session_id: String,
        from_round: i64,
        new_round: i64,
        evals_added: i64,
        games_added: i64,
        rows_added: i64,
        samples_trained: i64,
        flops_added: f64,
        loss_total: f64,
        loss_policy: f64,
        loss_value: f64,
        wall_sec: f64,
        shard_verdicts: Vec<ShardVerdict>,
        /// `deferred`: the round is committed now and its registered actor model published later (`/publish`).
        /// Absent: the model is already uploaded and is published with the round.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        actor_model: Option<ActorModelDelivery>,
    },
    VerifyShardsDone {
        epoch: i64,
        self_check_sec: f64,
        wall_sec: f64,
        shard_verdicts: Vec<ShardVerdict>,
    },
    BudgetProbeDone {
        games: u32,
        pairs: u32,
        wins: u32,
        draws: u32,
        losses: u32,
        score: f64,
        paired_se: Option<f64>,
        paired_lcb95: Option<f64>,
        wilson_lcb95: f64,
        wall_sec: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorModelDelivery {
    Deferred,
}

/// `POST /api/v1/tasks/{lease_id}/publish`, sent once the actor model of a round completed with
/// `actor_model: deferred` is uploaded. `timings` holds the background `upload`, `upload_regrant` and `background`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskPublishRequest {
    pub node_id: String,
    pub timings: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskCompleteRequest {
    pub timings: Option<Value>,
    pub next: Option<TaskLeaseRequest>,
    pub node_id: String,
    pub report: CompletionReport,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskCompleteResponse {
    pub next: Option<TaskLeaseResponse>,
    pub ok: bool,
    #[serde(default)]
    pub quarantined_shards: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskFailRequest {
    pub timings: Option<Value>,
    pub node_id: String,
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_protocol_roundtrip_snake_case() {
        let req = TaskCompleteRequest {
            timings: None,
            next: None,
            node_id: "node_1".to_string(),
            report: CompletionReport::SelfPlayDone {
                self_check_sec: 0.0,
                epoch: 0,
                model_round: 3,
                model_rounds: vec![3],
                evals_spent: 4096,
                games_count: 12,
                rows_count: 240,
                wall_sec: 1.5,
                signature_json: "{\"game\":\"go9\"}".to_string(),
                shard_format: 4,
            },
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["report"]["kind"], json!("self_play_done"));
        assert_eq!(v["report"]["model_round"], json!(3));
        assert_eq!(v["report"]["shard_format"], json!(4));
        let dec: TaskCompleteRequest = serde_json::from_value(v).unwrap();
        assert_eq!(dec.node_id, "node_1");
    }

    #[test]
    fn test_upload_request_wire_names() {
        let req = UploadRequest {
            node_id: "n".to_string(),
            kind: ArtifactKind::ActorModel,
            size_bytes: 7,
            sha256: "ab".to_string(),
            delta_base_sha256: None,
        };
        assert_eq!(
            serde_json::to_value(&req).unwrap(),
            json!({"node_id": "n", "kind": "actor_model", "size_bytes": 7, "sha256": "ab"})
        );
    }

    #[test]
    fn test_idle_min_and_resume_commit_request() {
        assert_eq!(IDLE_MIN_SECS, 1);
        assert_eq!(IDLE_MAX_SECS, 120);
        let req = ResumeCommitRequest {
            node_id: "node_42".to_string(),
            replay_chunks: vec![],
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v, json!({"node_id": "node_42"}));
        let dec: ResumeCommitRequest = serde_json::from_value(v).unwrap();
        assert_eq!(dec, req);
        let chunked = ResumeCommitRequest {
            node_id: "node_42".to_string(),
            replay_chunks: vec!["ab".repeat(32)],
        };
        assert_eq!(
            serde_json::to_value(&chunked).unwrap(),
            json!({"node_id": "node_42", "replay_chunks": ["ab".repeat(32)]})
        );
    }

    #[test]
    fn test_capabilities_external_engines_default_and_roundtrip() {
        let legacy = json!({
            "os": "linux", "arch": "x86_64", "gpu_name": null, "gpu_vram_mb": null,
            "cpu_cores": 8, "python_available": true, "supported_games": ["go9"],
            "worker_version": "0.1.0"
        });
        let mut caps: NodeCapabilities = serde_json::from_value(legacy).unwrap();
        assert!(caps.external_engines.is_empty());
        assert!(!caps.internal_eval);
        assert!(!caps.eval_opponent_pairs);

        caps.external_engines = vec!["rapfi".to_string(), "katago".to_string()];
        caps.internal_eval = true;
        caps.eval_opponent_pairs = true;
        let v = serde_json::to_value(&caps).unwrap();
        assert_eq!(v["external_engines"], json!(["rapfi", "katago"]));
        assert_eq!(v["internal_eval"], json!(true));
        assert_eq!(v["eval_opponent_pairs"], json!(true));
    }

    #[test]
    fn test_eval_opponents_default_and_roundtrip() {
        let artifact = json!({"url": "/checkpoint", "sha256": "11".repeat(32), "size_bytes": 128, "filename": "model.pt"});
        let run = json!({
            "epoch": 0, "id": "r", "title": "Run", "game": "xiangqi", "arm": "XQ_b6c512",
            "seed": 0, "status": "active", "current_round": 650, "target_rounds": 1000,
            "samples_per_round": 64000, "reuse": 1, "sample_credit": 0, "milestone_interval": 26,
            "max_model_lag_rounds": 3, "total_evals": 0, "total_games": 0, "total_rows": 0
        });
        for kind in ["eval_milestone", "verify_eval"] {
            let mut payload = json!({
                "kind": kind, "run": run, "milestone": 650,
                "checkpoint_download": artifact, "config_overrides": {}
            });
            if kind == "verify_eval" {
                payload["report_download"] = artifact.clone();
            }
            let legacy: TaskPayload = serde_json::from_value(payload.clone()).unwrap();
            assert_eq!(serde_json::to_value(legacy).unwrap()["opponents"], json!([]));
            payload["opponents"] = json!([
                {"milestone": 624, "checkpoint_download": artifact},
                {"milestone": 598, "checkpoint_download": artifact}
            ]);
            let updated: TaskPayload = serde_json::from_value(payload.clone()).unwrap();
            assert_eq!(serde_json::to_value(updated).unwrap(), payload);
            payload["opponents"][0]["pairs"] = json!(50);
            payload["opponents"][1]["pairs"] = json!(30);
            let updated: TaskPayload = serde_json::from_value(payload.clone()).unwrap();
            assert_eq!(serde_json::to_value(updated).unwrap(), payload);
        }
    }

    #[test]
    fn test_handover_fields_default_and_roundtrip() {
        let run = json!({
            "epoch": 0, "id": "r1", "title": "Run", "game": "xiangqi", "arm": "XQ_b6c512",
            "seed": 17, "status": "active", "current_round": 10, "target_rounds": 0,
            "samples_per_round": 65536, "reuse": 4, "sample_credit": 0, "milestone_interval": 16,
            "max_model_lag_rounds": 32, "total_evals": 0, "total_games": 0, "total_rows": 0
        });
        let legacy_learn = json!({
            "kind": "learn_round",
            "verify_models": [],
            "run": run,
            "from_round": 10,
            "target_round": 11,
            "shards": [],
            "resume_download": null,
            "upload_resume": true,
            "is_milestone": false,
            "session_id": "sess-1",
            "config_overrides": {}
        });
        let parsed: TaskPayload = serde_json::from_value(legacy_learn.clone()).unwrap();
        match parsed {
            TaskPayload::LearnRound { release_session, .. } => assert!(!release_session),
            _ => panic!("expected LearnRound"),
        }
        let mut with_release = legacy_learn;
        with_release["release_session"] = json!(true);
        let parsed_rel: TaskPayload = serde_json::from_value(with_release).unwrap();
        match parsed_rel {
            TaskPayload::LearnRound { release_session, .. } => assert!(release_session),
            _ => panic!("expected LearnRound"),
        }

        let legacy_resp: TaskLeaseResponse = serde_json::from_value(json!({
            "lease": null,
            "retry_after_sec": 5,
            "reason": "waiting_for_work"
        })).unwrap();
        assert!(legacy_resp.discard_sessions.is_empty());

        let handover_resp: TaskLeaseResponse = serde_json::from_value(json!({
            "lease": null,
            "retry_after_sec": 2,
            "reason": "handover_pending",
            "discard_sessions": ["r1"]
        })).unwrap();
        assert_eq!(handover_resp.discard_sessions, vec!["r1".to_string()]);

        let rel_req = ReleaseSessionsRequest {
            node_id: "node_1".to_string(),
            run_ids: vec!["r1".to_string()],
            sessions: vec![LiveSession {
                run_id: "r1".to_string(),
                session_id: "sess-1".to_string(),
                round: 10,
                epoch: 0,
            }],
        };
        assert_eq!(
            serde_json::to_value(&rel_req).unwrap(),
            json!({
                "node_id": "node_1",
                "run_ids": ["r1"],
                "sessions": [{"run_id": "r1", "session_id": "sess-1", "round": 10, "epoch": 0}]
            })
        );
    }

    fn run_json() -> Value {
        json!({
            "epoch": 17, "id": "r1", "title": "Run", "game": "xiangqi", "arm": "XQ_b6c512",
            "seed": 17, "status": "active", "current_round": 3069, "target_rounds": 0,
            "samples_per_round": 65536, "reuse": 4, "sample_credit": 0, "milestone_interval": 16,
            "max_model_lag_rounds": 32, "total_evals": 0, "total_games": 0, "total_rows": 0
        })
    }

    fn shard_json() -> Value {
        json!({
            "shard_id": "s1", "url": "/blob/s1", "sha256": "ab".repeat(32), "size_bytes": 12345,
            "model_round": 3070, "node_id": "n1", "producer_epoch": 17, "model_rounds": [3070],
            "target_evals": 270000, "check_level": "normal", "actor_id": "a1",
            "evals_spent": 270000, "games_count": 330, "rows_count": 8100,
            "signature_json": "{}", "config_overrides": {}
        })
    }

    #[test]
    fn shard_audit_defaults_to_inline_and_roundtrips_deferred() {
        let legacy: ShardInput = serde_json::from_value(shard_json()).unwrap();
        assert_eq!(legacy.audit, None);
        assert!(!legacy.audit_deferred());
        assert!(serde_json::to_value(&legacy).unwrap().get("audit").is_none());

        let mut deferred = shard_json();
        deferred["audit"] = json!("deferred");
        let parsed: ShardInput = serde_json::from_value(deferred.clone()).unwrap();
        assert!(parsed.audit_deferred());
        assert_eq!(serde_json::to_value(&parsed).unwrap(), deferred);

        let mut explicit_null = shard_json();
        explicit_null["audit"] = Value::Null;
        let parsed: ShardInput = serde_json::from_value(explicit_null).unwrap();
        assert!(!parsed.audit_deferred());

        let mut other = shard_json();
        other["audit"] = json!("inline");
        let parsed: ShardInput = serde_json::from_value(other).unwrap();
        assert!(!parsed.audit_deferred(), "only the exact contract value defers the audit");
    }

    #[test]
    fn shard_verification_is_full_unless_the_hub_says_exempt() {
        let legacy: ShardInput = serde_json::from_value(shard_json()).unwrap();
        assert_eq!(legacy.verification, None);
        assert!(!legacy.verification_exempt());
        assert!(serde_json::to_value(&legacy).unwrap().get("verification").is_none());
        for (value, exempt) in [("exempt", true), ("full", false), ("EXEMPT", false)] {
            let mut wire = shard_json();
            wire["verification"] = json!(value);
            let parsed: ShardInput = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(parsed.verification_exempt(), exempt, "{value}");
            assert_eq!(serde_json::to_value(&parsed).unwrap(), wire);
        }
    }

    #[test]
    fn shard_format_defaults_to_three_everywhere() {
        let download = json!({"url": "/m", "sha256": "cd".repeat(32), "size_bytes": 9, "filename": "m"});
        let mut lease = json!({
            "kind": "self_play_batch", "run": run_json(), "model_round": 3, "target_evals": 1000,
            "model_download": download, "config_overrides": {}
        });
        let parsed: TaskPayload = serde_json::from_value(lease.clone()).unwrap();
        assert!(matches!(parsed, TaskPayload::SelfPlayBatch { shard_format: 3, .. }));
        assert!(serde_json::to_value(&parsed).unwrap().get("shard_format").is_none());
        lease["shard_format"] = json!(4);
        let parsed: TaskPayload = serde_json::from_value(lease.clone()).unwrap();
        assert!(matches!(parsed, TaskPayload::SelfPlayBatch { shard_format: 4, .. }));
        assert_eq!(serde_json::to_value(&parsed).unwrap(), lease);

        let legacy: ShardInput = serde_json::from_value(shard_json()).unwrap();
        assert_eq!(legacy.shard_format, None);
        let mut wire = shard_json();
        wire["shard_format"] = json!(4);
        let parsed: ShardInput = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(parsed.shard_format, Some(4));
        assert_eq!(serde_json::to_value(&parsed).unwrap(), wire);

        let done: CompletionReport = serde_json::from_value(json!({
            "kind": "self_play_done", "epoch": 0, "self_check_sec": 0.0, "model_rounds": [3], "model_round": 3,
            "evals_spent": 1, "games_count": 1, "rows_count": 1, "wall_sec": 1.0, "signature_json": "{}"
        }))
        .unwrap();
        assert!(matches!(done, CompletionReport::SelfPlayDone { shard_format: 3, .. }));
    }

    #[test]
    fn readable_shard_formats_match_the_python_reader() {
        let reader = include_str!("../../../minimax_flow/shard_records.py");
        let declared = SHARD_FORMATS.map(|f| f.to_string()).join(", ");
        assert!(reader.contains(&format!("SHARD_FORMATS = ({declared})")), "update SHARD_FORMATS in both places");
    }

    #[test]
    fn learn_round_sample_credit_from_session_defaults_false() {
        let mut learn = json!({
            "kind": "learn_round", "verify_models": [], "run": run_json(), "from_round": 3070,
            "target_round": 3071, "shards": [shard_json()], "resume_download": null, "upload_resume": false,
            "is_milestone": false, "session_id": "sess", "config_overrides": {}
        });
        match serde_json::from_value::<TaskPayload>(learn.clone()).unwrap() {
            TaskPayload::LearnRound { sample_credit_from_session, .. } => assert!(!sample_credit_from_session),
            _ => panic!("expected LearnRound"),
        }
        learn["sample_credit_from_session"] = json!(true);
        let parsed: TaskPayload = serde_json::from_value(learn).unwrap();
        match &parsed {
            TaskPayload::LearnRound { sample_credit_from_session, .. } => assert!(*sample_credit_from_session),
            _ => panic!("expected LearnRound"),
        }
        assert_eq!(serde_json::to_value(&parsed).unwrap()["sample_credit_from_session"], json!(true));
    }

    #[test]
    fn verify_shards_payload_and_report_match_the_contract() {
        let model = json!({"round": 3070, "url": "/m", "sha256": "cd".repeat(32), "size_bytes": 99, "filename": "m.safetensors"});
        let payload = json!({
            "kind": "verify_shards", "run": run_json(), "shards": [shard_json()],
            "verify_models": [model], "config_overrides": {}
        });
        let parsed: TaskPayload = serde_json::from_value(payload.clone()).unwrap();
        match &parsed {
            TaskPayload::VerifyShards { shards, verify_models, .. } => {
                assert_eq!(shards.len(), 1);
                assert_eq!(verify_models[0].round, 3070);
            }
            _ => panic!("expected VerifyShards"),
        }
        assert_eq!(serde_json::to_value(&parsed).unwrap(), payload);

        let report = CompletionReport::VerifyShardsDone {
            epoch: 17,
            self_check_sec: 0.12,
            wall_sec: 3.45,
            shard_verdicts: vec![ShardVerdict {
                max_numeric_ratio: Some(0.12),
                shard_id: "s1".into(),
                outcome: ShardOutcome::Ingested,
                reason_code: None,
                games_skipped: 0,
                reason: None,
                log_e: Some(-0.683),
                evals_verified: 270000,
                games_verified: 330,
                outcomes: vec![],
            }],
        };
        let v = serde_json::to_value(&report).unwrap();
        assert_eq!(
            v,
            json!({
                "kind": "verify_shards_done", "epoch": 17, "self_check_sec": 0.12, "wall_sec": 3.45,
                "shard_verdicts": [{
                    "shard_id": "s1", "outcome": "ingested", "reason_code": null, "reason": null,
                    "games_skipped": 0, "log_e": -0.683, "evals_verified": 270000, "games_verified": 330,
                    "outcomes": [], "max_numeric_ratio": 0.12
                }]
            })
        );
        let rejected: ShardVerdict = serde_json::from_value(json!({
            "shard_id": "s2", "outcome": "rejected", "reason_code": "stale", "reason": "x",
            "games_skipped": 0, "log_e": null, "evals_verified": 0, "games_verified": 0,
            "outcomes": [], "max_numeric_ratio": null
        }))
        .unwrap();
        assert!(matches!(rejected.reason_code, Some(RejectReason::Stale)));
    }

    #[test]
    fn lease_request_finalizing_id_is_optional_on_the_wire() {
        let mut req = TaskLeaseRequest {
            exclude_runs: vec![],
            live_sessions: vec![],
            node_id: "n".into(),
            roles: vec![WorkerRole::Actor],
            games: vec!["xiangqi".into()],
            run_id: None,
            driver: "pytorch".into(),
            finalizing_lease_id: None,
            departing: false,
        };
        let v = serde_json::to_value(&req).unwrap();
        assert!(v.get("finalizing_lease_id").is_none());
        assert!(v.get("departing").is_none());
        let legacy: TaskLeaseRequest = serde_json::from_value(v).unwrap();
        assert_eq!(legacy.finalizing_lease_id, None);
        assert!(!legacy.departing);
        req.finalizing_lease_id = Some("lease_b".into());
        req.departing = true;
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["finalizing_lease_id"], json!("lease_b"));
        assert_eq!(v["departing"], json!(true));
    }

    #[test]
    fn a_deferred_learn_report_says_so_and_a_synchronous_one_is_unchanged() {
        let report = |actor_model| CompletionReport::LearnDone {
            session_id: "s".into(), from_round: 4, new_round: 5, evals_added: 0, games_added: 0, rows_added: 0,
            samples_trained: 0, flops_added: 0.0, loss_total: 0.0, loss_policy: 0.0, loss_value: 0.0, wall_sec: 0.0,
            shard_verdicts: vec![], actor_model,
        };
        let sync = serde_json::to_value(report(None)).unwrap();
        assert!(sync.get("actor_model").is_none());
        assert!(matches!(serde_json::from_value(sync).unwrap(), CompletionReport::LearnDone { actor_model: None, .. }));
        let deferred = serde_json::to_value(report(Some(ActorModelDelivery::Deferred))).unwrap();
        assert_eq!(deferred["actor_model"], json!("deferred"));
        let publish = TaskPublishRequest { node_id: "n".into(), timings: Some(json!({"upload": 8.0, "upload_regrant": 0.5, "background": 8.5})) };
        assert_eq!(serde_json::to_value(publish).unwrap(), json!({"node_id": "n", "timings": {"upload": 8.0, "upload_regrant": 0.5, "background": 8.5}}));
    }

    #[test]
    fn budget_probe_payload_and_report_roundtrip() {
        let payload = TaskPayload::EvalBudgetProbe {
            run: RunSummary {
                id: "run_xq".into(),
                title: "XQ".into(),
                game: "xiangqi".into(),
                arm: "XQ_b6c512".into(),
                seed: 17,
                status: "active".into(),
                current_round: 4032,
                target_rounds: 0,
                epoch: 0,
                samples_per_round: 65536,
                reuse: 4,
                sample_credit: 0,
                milestone_interval: 48,
                max_model_lag_rounds: 32,
                total_evals: 0,
                total_games: 0,
                total_rows: 0,
            },
            probe_id: 7,
            milestone: 4032,
            from_evals: 32,
            to_evals: 49,
            pairs: 64,
            checkpoint_download: ArtifactDownload {
                url: "/blobs/r4032.pt".into(),
                sha256: Some("abc".into()),
                size_bytes: Some(1234),
                filename: "model_r4032.pt".into(),
                delta_base: None,
            },
            config_overrides: json!({"swa_scale": 0}),
        };
        let v = serde_json::to_value(&payload).unwrap();
        assert_eq!(v["kind"], json!("eval_budget_probe"));
        assert_eq!(v["from_evals"], json!(32));
        assert_eq!(v["to_evals"], json!(49));
        let back: TaskPayload = serde_json::from_value(v).unwrap();
        assert!(matches!(back, TaskPayload::EvalBudgetProbe { probe_id: 7, from_evals: 32, to_evals: 49, pairs: 64, .. }));

        let rep = CompletionReport::BudgetProbeDone {
            games: 128,
            pairs: 64,
            wins: 82,
            draws: 6,
            losses: 40,
            score: 85.0 / 128.0,
            paired_se: Some(0.036),
            paired_lcb95: Some(0.605),
            wilson_lcb95: 0.591,
            wall_sec: 42.5,
        };
        let rv = serde_json::to_value(&rep).unwrap();
        assert_eq!(rv["kind"], json!("budget_probe_done"));
        assert_eq!(rv["games"], json!(128));
        assert_eq!(rv["pairs"], json!(64));
        let back_rep: CompletionReport = serde_json::from_value(rv).unwrap();
        assert!(matches!(back_rep, CompletionReport::BudgetProbeDone { games: 128, pairs: 64, wins: 82, .. }));
    }
}
