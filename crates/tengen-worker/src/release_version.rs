pub const SEMVER_RELEASE_BASE: u64 = 1_000_000_000;
pub const MAX_SEMVER_MAJOR: u64 = 999_999;
pub const MAX_SEMVER_PART: u64 = 999;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedRelease {
    pub version: String,
    pub release: u64,
    pub is_semver: bool,
}

fn parse_decimal_segment(segment: &str, allow_zero: bool) -> Result<u64, String> {
    if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid numeric segment: {segment:?}"));
    }
    if segment.len() > 1 && segment.starts_with('0') {
        return Err(format!("leading zero not allowed: {segment:?}"));
    }
    let value = segment
        .parse::<u64>()
        .map_err(|_| format!("numeric segment out of range: {segment:?}"))?;
    if !allow_zero && value == 0 {
        return Err("version must be positive".to_owned());
    }
    Ok(value)
}

/// Parse a canonical release version string without a leading `v`.
///
/// Accepts:
/// - Legacy positive integers `1..999_999_999` (e.g. `"16"` -> release `16`).
/// - Strict three-part SemVer `MAJOR.MINOR.PATCH` (excluding `0.0.0`, with
///   `MAJOR <= 999_999`, `MINOR <= 999`, `PATCH <= 999`), deterministically mapped to
///   `1_000_000_000 + MAJOR * 1_000_000 + MINOR * 1_000 + PATCH` so every SemVer
///   release is strictly greater than all legacy integer releases and preserves
///   SemVer ordering as a monotonic `u64`.
pub fn parse_version(raw: &str) -> Result<ParsedRelease, String> {
    if raw.contains('.') {
        let mut parts = raw.split('.');
        let major_s = parts.next().ok_or_else(|| format!("invalid SemVer: {raw:?}"))?;
        let minor_s = parts.next().ok_or_else(|| format!("invalid SemVer: {raw:?}"))?;
        let patch_s = parts.next().ok_or_else(|| format!("invalid SemVer: {raw:?}"))?;
        if parts.next().is_some() {
            return Err(format!("SemVer must have exactly 3 parts: {raw:?}"));
        }
        let major = parse_decimal_segment(major_s, true)?;
        let minor = parse_decimal_segment(minor_s, true)?;
        let patch = parse_decimal_segment(patch_s, true)?;
        if major == 0 && minor == 0 && patch == 0 {
            return Err("SemVer 0.0.0 is not allowed".to_owned());
        }
        if major > MAX_SEMVER_MAJOR || minor > MAX_SEMVER_PART || patch > MAX_SEMVER_PART {
            return Err(format!("SemVer component out of supported range: {raw:?}"));
        }
        let release = SEMVER_RELEASE_BASE + major * 1_000_000 + minor * 1_000 + patch;
        return Ok(ParsedRelease {
            version: raw.to_owned(),
            release,
            is_semver: true,
        });
    }

    let release = parse_decimal_segment(raw, false)?;
    if release >= SEMVER_RELEASE_BASE {
        return Err(format!("legacy numeric release must be < {SEMVER_RELEASE_BASE}: {raw:?}"));
    }
    Ok(ParsedRelease {
        version: raw.to_owned(),
        release,
        is_semver: false,
    })
}

#[allow(dead_code)]
pub fn format_tag(release: u64) -> String {
    if release < SEMVER_RELEASE_BASE {
        format!("v{release}")
    } else {
        let offset = release - SEMVER_RELEASE_BASE;
        let major = offset / 1_000_000;
        let minor = (offset / 1_000) % 1_000;
        let patch = offset % 1_000;
        format!("v{major}.{minor}.{patch}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_legacy_and_semver_monotonically() {
        let v15 = parse_version("15").unwrap();
        assert_eq!(v15.release, 15);
        assert!(!v15.is_semver);
        assert_eq!(format_tag(v15.release), "v15");

        let v001 = parse_version("0.0.1").unwrap();
        assert_eq!(v001.release, 1_000_000_001);
        assert!(v001.is_semver);
        assert!(v001.release > v15.release);
        assert_eq!(format_tag(v001.release), "v0.0.1");

        let v016 = parse_version("0.16.0").unwrap();
        let v016_1 = parse_version("0.16.1").unwrap();
        let v017 = parse_version("0.17.0").unwrap();
        let v100 = parse_version("1.0.0").unwrap();
        assert!(v016.release < v016_1.release);
        assert!(v016_1.release < v017.release);
        assert!(v017.release < v100.release);
        assert_eq!(format_tag(v016.release), "v0.16.0");
        assert_eq!(format_tag(v016.release + 1), "v0.16.1");
        assert_eq!(format_tag(v100.release), "v1.0.0");
        assert_eq!(format_tag(parse_version("0.16.999").unwrap().release + 1), "v0.17.0");
    }

    #[test]
    fn rejects_invalid_versions() {
        for bad in [
            "",
            "0",
            "01",
            "v16",
            "v0.16.0",
            "0.0.0",
            "0.1",
            "0.01.0",
            "1.2.3.4",
            "1.2.3-rc1",
            "1.1000.0",
            "1.0.1000",
            "1000000.0.0",
            "1000000000",
        ] {
            assert!(parse_version(bad).is_err(), "should reject {bad:?}");
        }
    }
}
