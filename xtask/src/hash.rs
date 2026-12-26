use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const SCHEMA_VERSION: u32 = 1;
pub const SUITE_NAME: &str = "scrim-determinism";

/// FNV-1a 64-bit hash constants (Fowler–Noll–Vo, public domain).
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

const CANONICAL_F32_NAN: u32 = 0x7fc0_0000;
const CANONICAL_F64_NAN: u64 = 0x7ff8_0000_0000_0000;

/// Streaming FNV-1a 64-bit hasher (Fowler–Noll–Vo, public domain).
#[derive(Debug, Clone)]
struct Fnv1a64(u64);

impl Fnv1a64 {
    const fn new() -> Self {
        Self(FNV1A_OFFSET_BASIS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV1A_PRIME);
        }
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        self.write_u32(canonical_f32_bits(v));
    }

    fn write_f64(&mut self, v: f64) {
        self.write_u64(canonical_f64_bits(v));
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

/// Canonical IEEE-754 bit encoding for `f32`:
/// - Any `NaN` payload (quiet or signaling, either sign) collapses to `0x7fc0_0000`.
/// - `-0.0` collapses to `+0.0` (`0x0000_0000`).
pub fn canonical_f32_bits(x: f32) -> u32 {
    if x.is_nan() {
        CANONICAL_F32_NAN
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// Canonical IEEE-754 bit encoding for `f64`:
/// - Any `NaN` payload (quiet or signaling, either sign) collapses to `0x7ff8_0000_0000_0000`.
/// - `-0.0` collapses to `+0.0` (`0x0000_0000_0000_0000`).
pub fn canonical_f64_bits(x: f64) -> u64 {
    if x.is_nan() {
        CANONICAL_F64_NAN
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// SplitMix64 (Vigna, public domain / CC0-1.0).
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Xoshiro256** (Blackman & Vigna, public domain / CC0-1.0).
struct Xoshiro256StarStar([u64; 4]);

impl Xoshiro256StarStar {
    fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self([sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()])
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.0[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.0[1] << 17;

        self.0[2] ^= self.0[0];
        self.0[3] ^= self.0[1];
        self.0[1] ^= self.0[2];
        self.0[0] ^= self.0[3];

        self.0[2] ^= t;
        self.0[3] = self.0[3].rotate_left(45);
        result
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashReport {
    pub schema_version: u32,
    pub suite: String,
    pub cases: BTreeMap<String, u64>,
    pub aggregate_hash: u64,
}

impl HashReport {
    pub fn from_cases(
        suite: impl Into<String>,
        cases: BTreeMap<String, u64>,
    ) -> Result<Self, String> {
        let suite = suite.into();
        if suite.is_empty() {
            return Err("E-DETERMINISM: `suite` must not be empty".to_string());
        }
        if cases.is_empty() {
            return Err("E-DETERMINISM: hash report must contain at least one case".to_string());
        }
        if cases.keys().any(|k| k.is_empty()) {
            return Err("E-DETERMINISM: case name must not be empty".to_string());
        }
        let aggregate_hash = compute_aggregate(SCHEMA_VERSION, &suite, &cases);
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            suite,
            cases,
            aggregate_hash,
        })
    }

    /// Emits architecture-independent canonical JSON (no timestamps, hostnames,
    /// or CPU arch fields) so byte-level diffs across `x86_64` and `arm64` stay exact.
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"schema_version\": {},\n", self.schema_version));
        out.push_str(&format!("  \"suite\": \"{}\",\n", escape_json(&self.suite)));
        out.push_str(&format!(
            "  \"aggregate_hash\": \"{:016x}\",\n",
            self.aggregate_hash
        ));
        out.push_str("  \"cases\": {\n");
        let len = self.cases.len();
        for (i, (name, digest)) in self.cases.iter().enumerate() {
            let comma = if i + 1 < len { "," } else { "" };
            out.push_str(&format!(
                "    \"{}\": \"{:016x}\"{comma}\n",
                escape_json(name),
                digest
            ));
        }
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Strictly parses canonical hash JSON, rejecting:
    /// - unknown or duplicate keys
    /// - invalid JSON numbers (e.g. leading zeros like `01`) or non-canonical escapes (`\/`)
    /// - empty `suite` or `cases`, unsupported `schema_version`
    /// - tampered `aggregate_hash`
    /// - any non-canonical formatting (CRLF, extra whitespace, unsorted keys)
    pub fn parse_canonical_json(input: &str) -> Result<Self, String> {
        let mut p = JsonParser::new(input);
        p.expect_char('{')?;

        let mut schema_version: Option<u32> = None;
        let mut suite: Option<String> = None;
        let mut aggregate_hash: Option<u64> = None;
        let mut cases: Option<BTreeMap<String, u64>> = None;

        p.skip_ws();
        if p.peek() == Some('}') {
            return Err("E-DETERMINISM: empty hash JSON object".to_string());
        }

        loop {
            let key = p.parse_string()?;
            p.expect_char(':')?;
            match key.as_str() {
                "schema_version" => {
                    if schema_version.is_some() {
                        return Err("E-DETERMINISM: duplicate `schema_version` field".to_string());
                    }
                    schema_version = Some(p.parse_u32()?);
                }
                "suite" => {
                    if suite.is_some() {
                        return Err("E-DETERMINISM: duplicate `suite` field".to_string());
                    }
                    suite = Some(p.parse_string()?);
                }
                "aggregate_hash" => {
                    if aggregate_hash.is_some() {
                        return Err("E-DETERMINISM: duplicate `aggregate_hash` field".to_string());
                    }
                    let hex = p.parse_string()?;
                    aggregate_hash = Some(parse_hex_u64(&hex, "aggregate_hash")?);
                }
                "cases" => {
                    if cases.is_some() {
                        return Err("E-DETERMINISM: duplicate `cases` field".to_string());
                    }
                    cases = Some(p.parse_cases_map()?);
                }
                other => {
                    return Err(format!("E-DETERMINISM: unexpected JSON key `{other}`"));
                }
            }

            p.skip_ws();
            match p.peek() {
                Some(',') => {
                    p.bump();
                }
                Some('}') => {
                    p.bump();
                    break;
                }
                _ => {
                    return Err(format!(
                        "E-DETERMINISM: expected `,` or `}}` at byte {}",
                        p.pos
                    ));
                }
            }
        }

        p.skip_ws();
        if !p.is_eof() {
            return Err(format!(
                "E-DETERMINISM: trailing characters at byte {}",
                p.pos
            ));
        }

        let schema_version =
            schema_version.ok_or_else(|| "E-DETERMINISM: missing `schema_version`".to_string())?;
        if schema_version != SCHEMA_VERSION {
            return Err(format!(
                "E-DETERMINISM: unsupported schema_version {schema_version} (expected {SCHEMA_VERSION})"
            ));
        }
        let suite = suite.ok_or_else(|| "E-DETERMINISM: missing `suite`".to_string())?;
        if suite.is_empty() {
            return Err("E-DETERMINISM: `suite` must not be empty".to_string());
        }
        let aggregate_hash =
            aggregate_hash.ok_or_else(|| "E-DETERMINISM: missing `aggregate_hash`".to_string())?;
        let cases = cases.ok_or_else(|| "E-DETERMINISM: missing `cases`".to_string())?;
        if cases.is_empty() {
            return Err("E-DETERMINISM: `cases` must not be empty".to_string());
        }

        let expected_agg = compute_aggregate(schema_version, &suite, &cases);
        if aggregate_hash != expected_agg {
            return Err(format!(
                "E-DETERMINISM: aggregate_hash mismatch (file has `{aggregate_hash:016x}`, recomputed `{expected_agg:016x}`)"
            ));
        }

        let report = Self {
            schema_version,
            suite,
            cases,
            aggregate_hash,
        };

        let canonical = report.to_canonical_json();
        if canonical != input {
            let loc = first_diff_location(&canonical, input);
            return Err(format!(
                "E-DETERMINISM: hash JSON is not in canonical format (first difference at {loc})"
            ));
        }

        Ok(report)
    }
}

fn compute_aggregate(schema_version: u32, suite: &str, cases: &BTreeMap<String, u64>) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_u32(schema_version);
    h.write_u64(suite.len() as u64);
    h.write_bytes(suite.as_bytes());
    h.write_u64(cases.len() as u64);
    for (name, &digest) in cases {
        h.write_u64(name.len() as u64);
        h.write_bytes(name.as_bytes());
        h.write_u64(digest);
    }
    h.finish()
}

fn first_diff_location(a: &str, b: &str) -> String {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, (&x, &y)) in ab.iter().zip(bb.iter()).enumerate() {
        if x != y {
            return format!("byte {idx} (line {line}, col {col})");
        }
        if x == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    let idx = ab.len().min(bb.len());
    format!(
        "byte {idx} (line {line}, col {col}, length {} vs {})",
        ab.len(),
        bb.len()
    )
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn parse_hex_u64(s: &str, field: &str) -> Result<u64, String> {
    if s.len() != 16 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!(
            "E-DETERMINISM: `{field}` must be 16 lowercase hex chars, got `{s}`"
        ));
    }
    u64::from_str_radix(s, 16).map_err(|e| format!("E-DETERMINISM: invalid hex for `{field}`: {e}"))
}

struct JsonParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn expect_char(&mut self, expected: char) -> Result<(), String> {
        self.skip_ws();
        let start = self.pos;
        match self.bump() {
            Some(c) if c == expected => Ok(()),
            Some(c) => Err(format!(
                "E-DETERMINISM: expected `{expected}`, found `{c}` at byte {start}"
            )),
            None => Err(format!(
                "E-DETERMINISM: unexpected EOF waiting for `{expected}`"
            )),
        }
    }

    fn parse_u32(&mut self) -> Result<u32, String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!(
                "E-DETERMINISM: expected unsigned integer at byte {start}"
            ));
        }
        let digits = &self.src[start..self.pos];
        if digits.len() > 1 && digits.starts_with('0') {
            return Err(format!(
                "E-DETERMINISM: leading zeros are invalid JSON at byte {start}"
            ));
        }
        digits
            .parse::<u32>()
            .map_err(|e| format!("E-DETERMINISM: invalid u32 at byte {start}: {e}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_char('"')?;
        let mut out = String::new();
        while let Some(ch) = self.peek() {
            let ch_pos = self.pos;
            self.bump();
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc_pos = self.pos;
                    let esc = self
                        .bump()
                        .ok_or_else(|| "E-DETERMINISM: unterminated string escape".to_string())?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let hex_start = self.pos;
                            let hex = self.src.get(hex_start..hex_start + 4).ok_or_else(|| {
                                format!("E-DETERMINISM: truncated \\u escape at byte {esc_pos}")
                            })?;
                            if !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                                return Err(format!(
                                    "E-DETERMINISM: non-canonical \\u escape `\\u{hex}` at byte {esc_pos}"
                                ));
                            }
                            let code = u32::from_str_radix(hex, 16).map_err(|e| {
                                format!("E-DETERMINISM: invalid \\u escape at byte {esc_pos}: {e}")
                            })?;
                            // Only canonical control chars (< 0x20, excluding \n/\r/\t) use \u00xx.
                            if code >= 0x20 || matches!(code, 0x09 | 0x0a | 0x0d) {
                                return Err(format!(
                                    "E-DETERMINISM: non-canonical \\u escape `\\u{hex}` at byte {esc_pos}"
                                ));
                            }
                            self.pos += 4;
                            let decoded = char::from_u32(code).ok_or_else(|| {
                                format!("E-DETERMINISM: invalid Unicode scalar at byte {esc_pos}")
                            })?;
                            out.push(decoded);
                        }
                        other => {
                            return Err(format!(
                                "E-DETERMINISM: unsupported escape `\\{other}` at byte {esc_pos}"
                            ));
                        }
                    }
                }
                c if (c as u32) < 0x20 => {
                    return Err(format!(
                        "E-DETERMINISM: unescaped control character at byte {ch_pos}"
                    ));
                }
                c => out.push(c),
            }
        }
        Err("E-DETERMINISM: unterminated JSON string".to_string())
    }

    fn parse_cases_map(&mut self) -> Result<BTreeMap<String, u64>, String> {
        self.expect_char('{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.bump();
            return Ok(map);
        }
        loop {
            let name = self.parse_string()?;
            if name.is_empty() {
                return Err("E-DETERMINISM: case name must not be empty".to_string());
            }
            self.expect_char(':')?;
            let hex = self.parse_string()?;
            let digest = parse_hex_u64(&hex, &name)?;
            if map.insert(name.clone(), digest).is_some() {
                return Err(format!("E-DETERMINISM: duplicate case `{name}`"));
            }
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(format!(
                        "E-DETERMINISM: expected `,` or `}}` in `cases` at byte {}",
                        self.pos
                    ));
                }
            }
        }
        Ok(map)
    }
}

/// Runs the workspace cross-architecture determinism suite.
///
/// Milestones M1+ append math, ECS, replay, and fuzz cases here so CI
/// continuously asserts `x86_64 == arm64` bit-exact parity across `dev` and `release`.
pub fn run_suite() -> Result<HashReport, String> {
    let mut cases = BTreeMap::new();
    cases.insert("m0::fnv1a_le_u64".to_string(), case_fnv1a_le_u64());
    cases.insert(
        "m0::ieee754_canonical_floats".to_string(),
        case_ieee754_canonical_floats(),
    );
    cases.insert("m0::xoshiro256ss_10k".to_string(), case_xoshiro256ss_10k());
    HashReport::from_cases(SUITE_NAME, cases)
}

fn case_fnv1a_le_u64() -> u64 {
    let mut sm = SplitMix64::new(0x5343_5249_4d5f_4d30); // "SCRIM_M0"
    let mut h = Fnv1a64::new();
    for _ in 0..1_024 {
        h.write_u64(sm.next_u64());
    }
    h.finish()
}

fn case_ieee754_canonical_floats() -> u64 {
    let mut h = Fnv1a64::new();
    let edge_f32 = [
        0.0_f32,
        -0.0_f32,
        -2.0_f32 * 0.0_f32,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0_f32,
        -1.0_f32,
        1.0_f32 / 3.0_f32,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_1234), // non-canonical qNaN
        f32::from_bits(0xffc0_9999), // negative qNaN
        f32::from_bits(0x7f80_0001), // signaling NaN
    ];
    for x in edge_f32 {
        h.write_f32(x);
    }

    let edge_f64 = [
        0.0_f64,
        -0.0_f64,
        -2.0_f64 * 0.0_f64,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0_f64 / 3.0_f64,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff8_1234_5678_9abc), // non-canonical qNaN
        f64::from_bits(0xfff8_abcd_0001_0002), // negative qNaN
        f64::from_bits(0x7ff0_0000_0000_0001), // signaling NaN
    ];
    for x in edge_f64 {
        h.write_f64(x);
    }

    // Strict non-fused IEEE-754 scalar arithmetic including non-dyadic division
    // and subnormal attenuation.
    let mut acc_f32 = 0.25_f32;
    let mut acc_f64 = 0.25_f64;
    let mut sub_f32 = f32::MIN_POSITIVE;
    for i in 1..=2_048u32 {
        let denom = (i as f32) + 0.3_f32;
        acc_f32 = (acc_f32 * 0.997_f32) + (1.0_f32 / denom) - 0.1_f32;
        sub_f32 *= 0.5_f32;
        h.write_f32(acc_f32);
        h.write_f32(sub_f32);

        let denom64 = (i as f64) + 0.3_f64;
        acc_f64 = (acc_f64 * 0.997_f64) + (1.0_f64 / denom64) - 0.1_f64;
        h.write_f64(acc_f64);
    }
    h.finish()
}

fn case_xoshiro256ss_10k() -> u64 {
    let mut rng = Xoshiro256StarStar::from_seed(0x5343_5249_4d5f_4d30);
    let mut h = Fnv1a64::new();
    for _ in 0..10_000 {
        h.write_u64(rng.next_u64());
    }
    h.finish()
}

pub fn diff_reports(left: &HashReport, right: &HashReport) -> Result<(), String> {
    if left.schema_version != right.schema_version {
        return Err(format!(
            "E-DETERMINISM: schema_version mismatch ({} vs {})",
            left.schema_version, right.schema_version
        ));
    }
    if left.suite != right.suite {
        return Err(format!(
            "E-DETERMINISM: suite mismatch (`{}` vs `{}`)",
            left.suite, right.suite
        ));
    }

    let mut diffs = Vec::new();
    for (name, &va) in &left.cases {
        match right.cases.get(name) {
            Some(&vb) if va == vb => {}
            Some(&vb) => diffs.push(format!("  {name}: left={va:016x} right={vb:016x}")),
            None => diffs.push(format!("  {name}: left={va:016x} right=<missing>")),
        }
    }
    for (name, &vb) in &right.cases {
        if !left.cases.contains_key(name) {
            diffs.push(format!("  {name}: left=<missing> right={vb:016x}"));
        }
    }

    if !diffs.is_empty() {
        return Err(format!(
            "E-DETERMINISM: hash divergence detected:\n{}",
            diffs.join("\n")
        ));
    }

    if left.aggregate_hash != right.aggregate_hash {
        return Err(format!(
            "E-DETERMINISM: aggregate_hash mismatch (left={:016x} right={:016x})",
            left.aggregate_hash, right.aggregate_hash
        ));
    }
    Ok(())
}

pub fn diff_files(path_a: &Path, path_b: &Path) -> Result<HashReport, String> {
    let raw_a = fs::read_to_string(path_a)
        .map_err(|e| format!("E-DETERMINISM: failed to read `{}`: {e}", path_a.display()))?;
    let raw_b = fs::read_to_string(path_b)
        .map_err(|e| format!("E-DETERMINISM: failed to read `{}`: {e}", path_b.display()))?;

    let rep_a = HashReport::parse_canonical_json(&raw_a)
        .map_err(|e| format!("invalid hash file `{}`: {e}", path_a.display()))?;
    let rep_b = HashReport::parse_canonical_json(&raw_b)
        .map_err(|e| format!("invalid hash file `{}`: {e}", path_b.display()))?;

    diff_reports(&rep_a, &rep_b)?;

    if raw_a != raw_b {
        let loc = first_diff_location(&raw_a, &raw_b);
        return Err(format!(
            "E-DETERMINISM: parsed hashes match, but canonical JSON bytes differed at {loc}"
        ));
    }

    Ok(rep_a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "scrim-xtask-hash-{tag}-{}-{nanos}-{seq}",
                std::process::id()
            ));
            fs::create_dir(&path).expect("create unique temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn canonical_zero_and_nan_bits_collapse() {
        assert_eq!(canonical_f32_bits(0.0_f32), 0);
        assert_eq!(canonical_f32_bits(-0.0_f32), 0);
        assert_eq!(canonical_f32_bits(-2.0_f32 * 0.0_f32), 0);
        assert_eq!(canonical_f32_bits(f32::NAN), CANONICAL_F32_NAN);
        assert_eq!(canonical_f32_bits(-f32::NAN), CANONICAL_F32_NAN);
        assert_eq!(
            canonical_f32_bits(f32::from_bits(0x7fc0_1234)),
            CANONICAL_F32_NAN
        );
        assert_eq!(
            canonical_f32_bits(f32::from_bits(0xffc0_9999)),
            CANONICAL_F32_NAN
        );
        assert_eq!(
            canonical_f32_bits(f32::from_bits(0x7f80_0001)),
            CANONICAL_F32_NAN
        );

        assert_eq!(canonical_f64_bits(0.0_f64), 0);
        assert_eq!(canonical_f64_bits(-0.0_f64), 0);
        assert_eq!(canonical_f64_bits(-2.0_f64 * 0.0_f64), 0);
        assert_eq!(canonical_f64_bits(f64::NAN), CANONICAL_F64_NAN);
        assert_eq!(canonical_f64_bits(-f64::NAN), CANONICAL_F64_NAN);
        assert_eq!(
            canonical_f64_bits(f64::from_bits(0x7ff8_abcd_0001_0002)),
            CANONICAL_F64_NAN
        );
        assert_eq!(
            canonical_f64_bits(f64::from_bits(0xfff8_abcd_0001_0002)),
            CANONICAL_F64_NAN
        );
        assert_eq!(
            canonical_f64_bits(f64::from_bits(0x7ff0_0000_0000_0001)),
            CANONICAL_F64_NAN
        );
    }

    #[test]
    fn from_cases_rejects_empty_suite_and_empty_case_names() {
        let mut cases = BTreeMap::new();
        assert!(HashReport::from_cases("ok", cases.clone()).is_err());

        cases.insert("case_a".to_string(), 1);
        assert!(HashReport::from_cases("", cases.clone()).is_err());

        cases.insert(String::new(), 2);
        assert!(HashReport::from_cases("ok", cases).is_err());
    }

    #[test]
    fn canonical_json_round_trips_escapes_and_control_chars() {
        let mut cases = BTreeMap::new();
        cases.insert(
            "quote\"slash\\nl\ncr\rtab\t".to_string(),
            0x0123_4567_89ab_cdef,
        );
        cases.insert("ctrl\x00\x08\x1b".to_string(), 0xfedc_ba98_7654_3210);
        let rep = HashReport::from_cases("suite\"\\\x08", cases).unwrap();
        let json = rep.to_canonical_json();
        let parsed = HashReport::parse_canonical_json(&json).unwrap();
        assert_eq!(parsed, rep);
        assert_eq!(parsed.to_canonical_json(), json);
    }

    #[test]
    fn suite_round_trips_and_is_repeatable() {
        let a = run_suite().unwrap();
        let b = run_suite().unwrap();
        assert_eq!(a, b);
        let json = a.to_canonical_json();
        let parsed = HashReport::parse_canonical_json(&json).unwrap();
        assert_eq!(parsed, a);
        assert_eq!(parsed.to_canonical_json(), json);
    }

    #[test]
    fn golden_m0_digests_are_stable() {
        let report = run_suite().unwrap();
        assert_eq!(
            report.cases.get("m0::fnv1a_le_u64"),
            Some(&0x0346_e222_26f7_d013)
        );
        assert_eq!(
            report.cases.get("m0::ieee754_canonical_floats"),
            Some(&0x6a68_1b3b_40d0_0558)
        );
        assert_eq!(
            report.cases.get("m0::xoshiro256ss_10k"),
            Some(&0x9b5b_4f91_a4ec_b1e6)
        );
        assert_eq!(report.aggregate_hash, 0x4f6d_b025_146d_1807);
    }

    #[test]
    fn parser_rejects_invalid_and_non_canonical_inputs() {
        assert!(HashReport::parse_canonical_json("").is_err());
        assert!(HashReport::parse_canonical_json("{}").is_err());

        let valid = run_suite().unwrap();
        let valid_json = valid.to_canonical_json();

        // Tampered aggregate_hash.
        let tampered_agg = valid_json.replacen(
            &format!("{:016x}", valid.aggregate_hash),
            "0000000000000000",
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&tampered_agg)
                .unwrap_err()
                .contains("aggregate_hash mismatch")
        );

        // Tampered suite name (must fail aggregate_hash check).
        let tampered_suite = valid_json.replacen(SUITE_NAME, "other-suite", 1);
        assert!(
            HashReport::parse_canonical_json(&tampered_suite)
                .unwrap_err()
                .contains("aggregate_hash mismatch")
        );

        // Leading zero in schema_version (`01`).
        let leading_zero = valid_json.replacen(": 1,", ": 01,", 1);
        assert!(
            HashReport::parse_canonical_json(&leading_zero)
                .unwrap_err()
                .contains("leading zeros")
        );

        // Unsupported / overflowing / negative schema_version.
        assert!(HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": 2,", 1)).is_err());
        assert!(HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": 0,", 1)).is_err());
        assert!(
            HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": 4294967296,", 1))
                .is_err()
        );
        assert!(
            HashReport::parse_canonical_json(&valid_json.replacen(": 1,", ": -1,", 1)).is_err()
        );

        // Non-canonical CRLF formatting.
        let crlf = valid_json.replace('\n', "\r\n");
        assert!(
            HashReport::parse_canonical_json(&crlf)
                .unwrap_err()
                .contains("not in canonical format")
        );

        // Non-canonical `\/` and `\uXXXX` escapes.
        let escaped_slash = valid_json.replacen("scrim-determinism", "scrim\\/determinism", 1);
        assert!(HashReport::parse_canonical_json(&escaped_slash).is_err());
        for bad_u in ["\\u0041", "\\u000A", "\\u000a", "\\u00"] {
            let injected = valid_json.replacen("scrim-determinism", bad_u, 1);
            assert!(
                HashReport::parse_canonical_json(&injected).is_err(),
                "expected `{bad_u}` to be rejected"
            );
        }

        // Uppercase hex digest rejected.
        let first_hex = format!("{:016x}", valid.cases["m0::fnv1a_le_u64"]);
        let upper_hex = first_hex.to_ascii_uppercase();
        assert_ne!(upper_hex, first_hex);
        assert!(
            HashReport::parse_canonical_json(&valid_json.replacen(&first_hex, &upper_hex, 1))
                .is_err()
        );

        // Duplicate top-level key rejected.
        let dup_top = valid_json.replacen(
            "\"schema_version\": 1,",
            "\"schema_version\": 1,\n  \"schema_version\": 1,",
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&dup_top)
                .unwrap_err()
                .contains("duplicate")
        );

        // Unknown top-level key rejected.
        let unknown_key = valid_json.replacen(
            "\"schema_version\": 1,",
            "\"schema_version\": 1,\n  \"extra\": 0,",
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&unknown_key)
                .unwrap_err()
                .contains("unexpected JSON key")
        );

        // Duplicate case key rejected.
        let dup_case = valid_json.replacen(
            &format!("\"m0::fnv1a_le_u64\": \"{first_hex}\","),
            &format!(
                "\"m0::fnv1a_le_u64\": \"{first_hex}\",\n    \"m0::fnv1a_le_u64\": \"{first_hex}\","
            ),
            1,
        );
        assert!(
            HashReport::parse_canonical_json(&dup_case)
                .unwrap_err()
                .contains("duplicate case")
        );

        // Unsorted keys rejected by canonical equality check.
        let unsorted = format!(
            "{{\n  \"suite\": \"{SUITE_NAME}\",\n  \"schema_version\": 1,\n  \"aggregate_hash\": \"{:016x}\",\n  \"cases\": {{\n    \"m0::fnv1a_le_u64\": \"{:016x}\",\n    \"m0::ieee754_canonical_floats\": \"{:016x}\",\n    \"m0::xoshiro256ss_10k\": \"{:016x}\"\n  }}\n}}\n",
            valid.aggregate_hash,
            valid.cases["m0::fnv1a_le_u64"],
            valid.cases["m0::ieee754_canonical_floats"],
            valid.cases["m0::xoshiro256ss_10k"],
        );
        assert!(
            HashReport::parse_canonical_json(&unsorted)
                .unwrap_err()
                .contains("not in canonical format")
        );

        // Trailing garbage rejected.
        assert!(HashReport::parse_canonical_json(&format!("{valid_json}extra")).is_err());
    }

    #[test]
    fn diff_files_checks_parity_suite_missing_cases_and_invalid_files() {
        let dir = TempDir::new("diff");
        let report = run_suite().unwrap();
        let a_path = dir.0.join("a.json");
        let b_path = dir.0.join("b.json");

        fs::write(&a_path, report.to_canonical_json()).unwrap();
        fs::write(&b_path, report.to_canonical_json()).unwrap();
        assert_eq!(diff_files(&a_path, &b_path).unwrap(), report);

        // Single-bit divergence in one case.
        let mut mutated_cases = report.cases.clone();
        *mutated_cases.get_mut("m0::fnv1a_le_u64").unwrap() ^= 1;
        let mutated = HashReport::from_cases(SUITE_NAME, mutated_cases).unwrap();
        fs::write(&b_path, mutated.to_canonical_json()).unwrap();
        let err = diff_files(&a_path, &b_path).unwrap_err();
        assert!(err.contains("m0::fnv1a_le_u64"));
        assert!(err.contains("divergence"));

        // Missing case on right & extra case on right.
        let mut subset = report.cases.clone();
        subset.remove("m0::xoshiro256ss_10k");
        let rep_sub = HashReport::from_cases(SUITE_NAME, subset).unwrap();
        fs::write(&b_path, rep_sub.to_canonical_json()).unwrap();
        assert!(
            diff_files(&a_path, &b_path)
                .unwrap_err()
                .contains("<missing>")
        );
        assert!(
            diff_files(&b_path, &a_path)
                .unwrap_err()
                .contains("<missing>")
        );

        // Suite mismatch.
        let other_suite = HashReport::from_cases("other-suite", report.cases.clone()).unwrap();
        fs::write(&b_path, other_suite.to_canonical_json()).unwrap();
        assert!(
            diff_files(&a_path, &b_path)
                .unwrap_err()
                .contains("suite mismatch")
        );

        // Identical non-canonical CRLF files must BOTH be rejected.
        let crlf = report.to_canonical_json().replace('\n', "\r\n");
        fs::write(&a_path, &crlf).unwrap();
        fs::write(&b_path, &crlf).unwrap();
        assert!(diff_files(&a_path, &b_path).is_err());

        // Non-UTF-8 file must fail cleanly.
        fs::write(&b_path, [0xffu8, 0xfe, 0x00]).unwrap();
        assert!(diff_files(&a_path, &b_path).is_err());
    }
}
