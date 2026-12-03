use std::{env, fs, path::PathBuf};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in [
        "TENGEN_BUILD_RELEASE",
        "TENGEN_BUILD_KEY_FILE",
        "TENGEN_BUILD_UV",
        "TENGEN_BUILD_NOTICES",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let release: u64 = env::var("TENGEN_BUILD_RELEASE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    println!("cargo:rustc-env=TENGEN_BUILT_RELEASE={release}");
    if release > 0 {
        let key =
            env::var("TENGEN_BUILD_KEY_FILE").unwrap_or_else(|_| "../../release/public-key".into());
        let uv = env::var("TENGEN_BUILD_UV").expect("release build requires compressed Linux uv");
        for (src, dst) in [(key, "public-key"), (uv, "uv.zst")] {
            println!("cargo:rerun-if-changed={src}");
            fs::copy(src, out.join(dst)).unwrap();
        }
        let notices =
            env::var("TENGEN_BUILD_NOTICES").expect("release build requires upstream notices");
        println!("cargo:rerun-if-changed={notices}");
        fs::copy(notices, out.join("notices")).unwrap();
    } else {
        let cutlass = "../tengen-infer/kernels/CUTLASS-LICENSE";
        println!("cargo:rerun-if-changed={cutlass}");
        fs::copy(cutlass, out.join("notices")).unwrap();
        for dst in ["public-key", "uv.zst"] {
            fs::write(out.join(dst), []).unwrap();
        }
    }
}
