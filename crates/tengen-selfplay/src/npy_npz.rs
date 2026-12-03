use anyhow::{anyhow, Result};
use std::io::Write;
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Minimal pure-Rust NumPy `.npy` v1.0 serializer for writing `.npz` shards
/// readable by `numpy.load()` without requiring Python at shard generation time.
fn npy_header(descr: &str, shape: &[usize]) -> Result<Vec<u8>> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let joined = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("({joined})")
        }
    };
    let raw_dict = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': {shape_str}, }}");
    // Total header size (10-byte preamble + dict + padding + '\n') must be a multiple of 64.
    let unpadded = 10 + raw_dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    let header_len = unpadded + pad - 10;
    if header_len > u16::MAX as usize {
        return Err(anyhow!("NPY header exceeds v1.0 limit"));
    }

    let mut out = Vec::with_capacity(10 + header_len);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(raw_dict.as_bytes());
    for _ in 0..pad {
        out.push(b' ');
    }
    out.push(b'\n');
    Ok(out)
}

pub enum NpyArray<'a> {
    Records {
        descr: &'static str,
        count: usize,
        chunks: Vec<&'a [u8]>,
    },
    U8(&'a [u8], Vec<usize>),
    I64(&'a [i64], Vec<usize>),
    F32(&'a [f32], Vec<usize>),
}

pub fn write_npz_file(path: &Path, arrays: &[(&str, NpyArray<'_>)]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("npz.tmp");
    let file = std::fs::File::create(&tmp)?;
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

    for (name, arr) in arrays {
        let entry_name = if name.ends_with(".npy") {
            name.to_string()
        } else {
            format!("{name}.npy")
        };
        zip.start_file(entry_name, opts)?;
        match arr {
            NpyArray::Records {
                descr,
                count,
                chunks,
            } => {
                zip.write_all(&npy_header(descr, &[*count])?)?;
                for chunk in chunks {
                    zip.write_all(chunk)?;
                }
            }
            NpyArray::U8(slice, shape) => {
                zip.write_all(&npy_header("'|u1'", shape)?)?;
                zip.write_all(slice)?;
            }
            NpyArray::I64(slice, shape) => {
                let mut bytes = Vec::with_capacity(slice.len() * 8);
                for &v in *slice {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                zip.write_all(&npy_header("'<i8'", shape)?)?;
                zip.write_all(&bytes)?;
            }
            NpyArray::F32(slice, shape) => {
                let mut bytes = Vec::with_capacity(slice.len() * 4);
                for &v in *slice {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                zip.write_all(&npy_header("'<f4'", shape)?)?;
                zip.write_all(&bytes)?;
            }
        }
    }
    zip.finish()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn test_write_npz_roundtrip_zip_and_npy_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shard.npz");
        let toks = vec![0u8, 1, 2, 0];
        let vals = vec![1.0f32, -0.5];
        let meta = vec![2i64];
        write_npz_file(
            &path,
            &[
                ("tokens", NpyArray::U8(&toks, vec![2, 2])),
                ("values", NpyArray::F32(&vals, vec![2])),
                ("n_rows", NpyArray::I64(&meta, vec![1])),
            ],
        )
        .unwrap();

        let f = std::fs::File::open(&path).unwrap();
        let mut ar = zip::ZipArchive::new(f).unwrap();
        assert_eq!(ar.len(), 3);
        let mut entry = ar.by_name("tokens.npy").unwrap();
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf).unwrap();
        assert_eq!(&buf[0..8], b"\x93NUMPY\x01\x00");
        let hlen = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert_eq!(&buf[10 + hlen..], toks.as_slice());
    }
}
