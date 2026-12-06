use std::{env, fs, path::PathBuf};

#[path = "src/release_version.rs"]
mod release_version;

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=src/release_version.rs");
    for name in [
        "TENGEN_BUILD_RELEASE",
        "TENGEN_BUILD_KEY_FILE",
        "TENGEN_BUILD_MLDSA65_KEY_FILE",
        "TENGEN_BUILD_UV",
        "TENGEN_BUILD_NOTICES",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let raw = env::var("TENGEN_BUILD_RELEASE").unwrap_or_else(|_| "0".into());
    let (release, version, cli_version) = if raw == "0" {
        (
            0u64,
            "0".to_owned(),
            env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0-dev".into()),
        )
    } else {
        let parsed = release_version::parse_version(&raw)
            .unwrap_or_else(|e| panic!("invalid TENGEN_BUILD_RELEASE={raw:?}: {e}"));
        let cli_version = if parsed.is_semver {
            parsed.version.clone()
        } else {
            format!("v{}", parsed.version)
        };
        (parsed.release, parsed.version, cli_version)
    };
    println!("cargo:rustc-env=TENGEN_BUILT_RELEASE={release}");
    println!("cargo:rustc-env=TENGEN_BUILT_VERSION={version}");
    println!("cargo:rustc-env=TENGEN_BUILT_CLI_VERSION={cli_version}");
    if release > 0 {
        let key =
            env::var("TENGEN_BUILD_KEY_FILE").unwrap_or_else(|_| "../../release/public-key".into());
        let mldsa_key = env::var("TENGEN_BUILD_MLDSA65_KEY_FILE")
            .unwrap_or_else(|_| "../../release/mldsa65-public-key".into());
        let uv = env::var("TENGEN_BUILD_UV").expect("release build requires compressed Linux uv");
        for (src, dst) in [(key, "public-key"), (uv, "uv.zst")] {
            println!("cargo:rerun-if-changed={src}");
            fs::copy(src, out.join(dst)).unwrap();
        }
        println!("cargo:rerun-if-changed={mldsa_key}");
        if PathBuf::from(&mldsa_key).exists() {
            fs::copy(&mldsa_key, out.join("mldsa65-public-key")).unwrap();
        } else {
            fs::write(out.join("mldsa65-public-key"), []).unwrap();
        }
        let notices =
            env::var("TENGEN_BUILD_NOTICES").expect("release build requires upstream notices");
        println!("cargo:rerun-if-changed={notices}");
        fs::copy(notices, out.join("notices")).unwrap();
    } else {
        let cutlass = "../tengen-infer/kernels/CUTLASS-LICENSE";
        println!("cargo:rerun-if-changed={cutlass}");
        fs::copy(cutlass, out.join("notices")).unwrap();
        for dst in ["public-key", "mldsa65-public-key", "uv.zst"] {
            fs::write(out.join(dst), []).unwrap();
        }
    }
}
