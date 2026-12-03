//! Locates the external engines (Rapfi / Pikafish / KataGo) that evaluation tasks play against.

use clap::Args;
use std::path::{Path, PathBuf};

/// Same file `scripts/hub_external_eval.py` plays from, embedded to know which KataGo networks a node needs.
const LADDER_JSON: &str = include_str!("../../../data/external_eval_ladder.json");

const ENV_RAPFI_BIN: &str = "TENGEN_RAPFI_BIN";
const ENV_PIKAFISH_BIN: &str = "TENGEN_PIKAFISH_BIN";
const ENV_KATAGO_BIN: &str = "TENGEN_KATAGO_BIN";
const ENV_KATAGO_NETS_DIR: &str = "TENGEN_KATAGO_NETS_DIR";

#[derive(Args, Clone, Debug, Default)]
pub struct EnginePaths {
    /// Rapfi executable used for Gomoku evaluations
    #[arg(long, global = true, env = ENV_RAPFI_BIN)]
    pub rapfi_bin: Option<PathBuf>,
    /// Pikafish executable used for Xiangqi evaluations (pikafish.nnue next to it)
    #[arg(long, global = true, env = ENV_PIKAFISH_BIN)]
    pub pikafish_bin: Option<PathBuf>,
    /// KataGo executable used for Go 9x9 evaluations
    #[arg(long, global = true, env = ENV_KATAGO_BIN)]
    pub katago_bin: Option<PathBuf>,
    /// Directory holding the KataGo networks listed in data/external_eval_ladder.json
    #[arg(long, global = true, env = ENV_KATAGO_NETS_DIR)]
    pub katago_nets_dir: Option<PathBuf>,
}

impl EnginePaths {
    /// Engines this machine can actually run, as reported in `NodeCapabilities::external_engines`.
    pub fn available(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.rapfi_bin.as_deref().is_some_and(is_executable) {
            out.push("rapfi".to_string());
        }
        if self.pikafish_bin.as_deref().is_some_and(is_executable) {
            out.push("pikafish".to_string());
        }
        if self.katago_bin.as_deref().is_some_and(is_executable)
            && self.katago_nets_dir.as_deref().is_some_and(has_ladder_nets)
        {
            out.push("katago".to_string());
        }
        out
    }

    /// Environment for `run_hub_task.py`. The child runs in the engine checkout, so paths are made absolute here.
    pub fn child_env(&self) -> Vec<(&'static str, PathBuf)> {
        [
            (ENV_RAPFI_BIN, &self.rapfi_bin),
            (ENV_PIKAFISH_BIN, &self.pikafish_bin),
            (ENV_KATAGO_BIN, &self.katago_bin),
            (ENV_KATAGO_NETS_DIR, &self.katago_nets_dir),
        ]
        .into_iter()
        .filter_map(|(key, path)| {
            let path = path.as_ref()?;
            Some((
                key,
                std::path::absolute(path).unwrap_or_else(|_| path.clone()),
            ))
        })
        .collect()
    }
}

fn ladder_nets() -> Vec<String> {
    let ladder: serde_json::Value =
        serde_json::from_str(LADDER_JSON).expect("data/external_eval_ladder.json is valid JSON");
    ladder["katago_nets"]
        .as_object()
        .expect("katago_nets is an object")
        .keys()
        .cloned()
        .collect()
}

fn has_ladder_nets(dir: &Path) -> bool {
    ladder_nets().iter().all(|name| dir.join(name).is_file())
}

fn is_executable(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn put(path: &Path, mode: u32) {
        std::fs::write(path, b"x").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn test_available_requires_existing_executables_and_katago_nets() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert!(EnginePaths::default().available().is_empty());

        put(&root.join("rapfi"), 0o755);
        put(&root.join("pikafish"), 0o644); // present but not executable
        put(&root.join("katago"), 0o755);
        let nets = root.join("nets");
        std::fs::create_dir(&nets).unwrap();
        let paths = EnginePaths {
            rapfi_bin: Some(root.join("rapfi")),
            pikafish_bin: Some(root.join("pikafish")),
            katago_bin: Some(root.join("katago")),
            katago_nets_dir: Some(nets.clone()),
        };
        assert_eq!(paths.available(), vec!["rapfi"]);

        let names = ladder_nets();
        assert!(!names.is_empty());
        for name in &names {
            put(&nets.join(name), 0o644);
        }
        put(&root.join("pikafish"), 0o755);
        assert_eq!(paths.available(), vec!["rapfi", "pikafish", "katago"]);

        std::fs::remove_file(nets.join(&names[0])).unwrap();
        assert_eq!(paths.available(), vec!["rapfi", "pikafish"]);
    }

    #[test]
    fn test_child_env_passes_only_configured_absolute_paths() {
        let paths = EnginePaths {
            rapfi_bin: Some(PathBuf::from("engines/rapfi")),
            ..Default::default()
        };
        let env = paths.child_env();
        assert_eq!(env.len(), 1);
        assert_eq!(env[0].0, ENV_RAPFI_BIN);
        assert!(env[0].1.is_absolute());
    }
}
