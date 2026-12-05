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
    /// Optional LAN/Tailscale `host:port` endpoints where this worker serves verified cache blobs to same-account peers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub p2p_addrs: Vec<String>,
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
    },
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
            },
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["report"]["kind"], json!("self_play_done"));
        assert_eq!(v["report"]["model_round"], json!(3));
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
}
