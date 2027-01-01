//! Fail-closed Stage 2 JSA study adapter (zero external crate dependencies).
//!
//! Activated exclusively when `WARP_STUDY_PLAN` is set. Provides:
//! - Windows QPC monotonic clock (`QueryPerformanceCounter` / `QueryPerformanceFrequency`)
//! - FIPS 180-4 SHA-256 for prompt verification, LE u32 token arrays, and state/owner digests
//! - Minimal strict JSON reader for `row.json` and canonical JSONL writer matching
//!   `paper/jsa_stage2/contract/telemetry-fields.csv`
//! - Preallocated in-memory event buffer flushed ONLY outside timed PP/TG boundaries
//! - Explicit null + `missing_reasons_json` discipline (unknown is never 0)
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

#[link(name = "kernel32")]
extern "system" {
    fn QueryPerformanceCounter(lpPerformanceCount: *mut i64) -> i32;
    fn QueryPerformanceFrequency(lpFrequency: *mut i64) -> i32;
    fn GetCurrentProcessId() -> u32;
    fn GetSystemTimeAsFileTime(lpSystemTimeAsFileTime: *mut u64);
}

#[inline]
pub(super) fn qpc_now() -> u64 {
    let mut v = 0i64;
    unsafe {
        let ok = QueryPerformanceCounter(&mut v);
        debug_assert!(ok != 0 && v >= 0);
    }
    v as u64
}

#[inline]
pub(super) fn qpc_freq() -> u64 {
    let mut f = 0i64;
    unsafe {
        let ok = QueryPerformanceFrequency(&mut f);
        assert!(ok != 0 && f > 0, "QueryPerformanceFrequency failed");
    }
    f as u64
}

#[inline]
pub(super) fn qpc_delta_ns(start: u64, end: u64, freq: u64) -> u64 {
    let dt = end.saturating_sub(start) as u128;
    ((dt * 1_000_000_000u128) / (freq as u128)) as u64
}

pub(super) fn current_pid() -> u64 {
    unsafe { GetCurrentProcessId() as u64 }
}

/// Format current Windows UTC filetime as ISO-8601 `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub(super) fn utc_now_iso() -> String {
    let mut ft = 0u64;
    unsafe {
        GetSystemTimeAsFileTime(&mut ft);
    }
    // Windows FILETIME epoch: 1601-01-01; Unix epoch: 1970-01-01 (diff = 11644473600 s).
    const EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
    let unix_100ns = ft.saturating_sub(EPOCH_DIFF_100NS);
    let secs = unix_100ns / 10_000_000;
    let millis = (unix_100ns % 10_000_000) / 10_000;
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    // Howard Hinnant civil_from_days algorithm (exact Gregorian proleptic).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{millis:03}Z")
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub(super) struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub(super) fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub(super) fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub(super) fn update_u32_le(&mut self, ids: &[u32]) {
        for &id in ids {
            self.update(&id.to_le_bytes());
        }
    }

    pub(super) fn finish_hex(mut self) -> String {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.update(&vec![0u8; pad]);
        }
        let pad = 56 - self.buf_len;
        if pad > 0 {
            self.update(&vec![0u8; pad]);
        }
        self.update(&bit_len.to_be_bytes());
        debug_assert_eq!(self.buf_len, 0);
        let mut out = String::with_capacity(64);
        for word in self.h {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

pub(super) fn sha256_bytes(data: &[u8]) -> String {
    let mut s = Sha256::new();
    s.update(data);
    s.finish_hex()
}

pub(super) fn sha256_u32_le(ids: &[u32]) -> String {
    let mut s = Sha256::new();
    s.update_u32_le(ids);
    s.finish_hex()
}

pub(super) fn write_u32_le_file(path: &Path, ids: &[u32]) -> std::io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    for &id in ids {
        f.write_all(&id.to_le_bytes())?;
    }
    f.flush()
}

/// Exact framing string matching `Vocab::single_turn(user, Effort::Off)` and `compare_llamacpp.format_qwen4_off`.
pub(super) fn format_qwen4_off_str(user: &str) -> String {
    format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
}

// ---------------------------------------------------------------------------
// Minimal strict JSON parser for `row.json` + canonical JSON encoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
    }
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn parse(&mut self) -> Result<JVal, String> {
        match self.peek().ok_or("unexpected EOF")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JVal::Str),
            b't' => self.expect_lit(b"true", JVal::Bool(true)),
            b'f' => self.expect_lit(b"false", JVal::Bool(false)),
            b'n' => self.expect_lit(b"null", JVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.i)),
        }
    }
    fn expect_lit(&mut self, lit: &[u8], val: JVal) -> Result<JVal, String> {
        self.skip_ws();
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(val)
        } else {
            Err(format!("expected literal at {}", self.i))
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.i >= self.b.len() {
                        return Err("truncated escape".into());
                    }
                    let esc = self.b[self.i];
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.i + 4 > self.b.len() {
                                return Err("truncated \\u".into());
                            }
                            let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                                .map_err(|_| "invalid utf8 in \\u")?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in \\u")?;
                            self.i += 4;
                            out.push(char::from_u32(code).ok_or("invalid unicode scalar")?);
                        }
                        other => return Err(format!("unknown escape \\{}", other as char)),
                    }
                }
                _ => {
                    // Decode UTF-8 multi-byte character cleanly
                    let start = self.i - 1;
                    let width = if c < 0x80 {
                        1
                    } else if c & 0xe0 == 0xc0 {
                        2
                    } else if c & 0xf0 == 0xe0 {
                        3
                    } else {
                        4
                    };
                    if start + width > self.b.len() {
                        return Err("truncated utf8".into());
                    }
                    let s = std::str::from_utf8(&self.b[start..start + width])
                        .map_err(|_| "invalid utf8")?;
                    out.push_str(s);
                    self.i = start + width;
                }
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad num")?;
        s.parse::<f64>()
            .map(JVal::Num)
            .map_err(|_| format!("invalid number '{s}'"))
    }
    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        self.i += 1; // '['
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JVal::Arr(arr));
        }
        loop {
            arr.push(self.parse()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JVal::Arr(arr));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.i)),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        self.i += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.parse()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
}

pub(super) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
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
    out.push('"');
    out
}

pub(super) enum JsonField {
    Null,
    Bool(bool),
    U64(u64),
    F64(f64),
    Str(String),
}

impl JsonField {
    fn write_to(&self, out: &mut String) {
        match self {
            JsonField::Null => out.push_str("null"),
            JsonField::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonField::U64(v) => out.push_str(&v.to_string()),
            JsonField::F64(v) => {
                if v.is_finite() {
                    out.push_str(&format!("{v:.9}"));
                } else {
                    out.push_str("null");
                }
            }
            JsonField::Str(s) => out.push_str(&json_escape(s)),
        }
    }
}

pub(super) fn json_map_str(pairs: &[(&str, &str)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(k));
        out.push(':');
        out.push_str(&json_escape(v));
    }
    out.push('}');
    out
}

// ---------------------------------------------------------------------------
// Study Plan & Recovery Mode
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecoveryMode {
    Default,
    Trace,
    Replay,
}

impl RecoveryMode {
    pub(super) fn from_env() -> Result<Self, String> {
        match std::env::var("WARP_STUDY_RECOVERY") {
            Err(_) => Ok(RecoveryMode::Default),
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "" | "default" | "none" => Ok(RecoveryMode::Default),
                "trace" => Ok(RecoveryMode::Trace),
                "replay" => Ok(RecoveryMode::Replay),
                other => Err(format!(
                    "invalid WARP_STUDY_RECOVERY='{other}' (expected 'trace' or 'replay')"
                )),
            },
        }
    }

    pub(super) fn as_str(&self) -> &'static str {
        match self {
            RecoveryMode::Default => "default",
            RecoveryMode::Trace => "trace",
            RecoveryMode::Replay => "replay",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoutePhase {
    Prefill,
    Decode,
    Verify,
    Replay,
}

impl RoutePhase {
    pub(super) fn as_str(&self) -> &'static str {
        match self {
            RoutePhase::Prefill => "pp",
            RoutePhase::Decode => "decode",
            RoutePhase::Verify => "verify",
            RoutePhase::Replay => "replay",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct StudyRequest {
    pub(super) request_id: String,
    pub(super) ordinal: u64,
    pub(super) input_name: String,
    pub(super) body_path: PathBuf,
    pub(super) body_sha256: String,
    pub(super) budget: usize,
}

#[derive(Debug, Clone)]
pub(super) struct StudyPlan {
    pub(super) schema_version: String,
    pub(super) study_id: String,
    pub(super) run_id: String,
    pub(super) attempt_id: String,
    pub(super) process_id: String,
    pub(super) experiment: String,
    pub(super) block_id: String,
    pub(super) arm: String,
    pub(super) cohort: String,
    pub(super) period: u64,
    pub(super) ctx_requested: usize,
    pub(super) reserve_mib: usize,
    pub(super) hot_ceiling_mib: usize,
    pub(super) fixed_target: usize,
    pub(super) elastic_expected: bool,
    pub(super) spec_expected: bool,
    pub(super) mtp_expected: usize,
    pub(super) warm_expected: usize,
    pub(super) vgraph_expected: bool,
    pub(super) recovery_expected: RecoveryMode,
    pub(super) audit_state_digest: bool,
    pub(super) output_dir: PathBuf,
    pub(super) plan_sha256: String,
    pub(super) requests: Vec<StudyRequest>,
}

impl StudyPlan {
    pub(super) fn load_from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read WARP_STUDY_PLAN '{}': {e}", path.display()))?;
        let plan_sha256 = sha256_bytes(&bytes);
        let text = String::from_utf8(bytes)
            .map_err(|_| format!("WARP_STUDY_PLAN '{}' is not valid UTF-8", path.display()))?;
        let mut parser = JParser::new(&text);
        let root = parser.parse()?;
        let JVal::Obj(obj) = root else {
            return Err("plan root must be a JSON object".into());
        };
        let get_str = |m: &BTreeMap<String, JVal>, k: &str| -> Result<String, String> {
            match m.get(k) {
                Some(JVal::Str(s)) => Ok(s.clone()),
                _ => Err(format!("missing/non-string plan key '{k}'")),
            }
        };
        let get_u64 = |m: &BTreeMap<String, JVal>, k: &str| -> Result<u64, String> {
            match m.get(k) {
                Some(JVal::Num(n)) if n.is_finite() && *n >= 0.0 => Ok(*n as u64),
                _ => Err(format!("missing/non-uint plan key '{k}'")),
            }
        };
        let get_bool = |m: &BTreeMap<String, JVal>, k: &str| -> Result<bool, String> {
            match m.get(k) {
                Some(JVal::Bool(b)) => Ok(*b),
                _ => Err(format!("missing/non-bool plan key '{k}'")),
            }
        };
        let schema_version = get_str(&obj, "schema_version")?;
        if schema_version != "jsa_s2_v1" {
            return Err(format!("unsupported plan schema_version '{schema_version}'"));
        }
        let rec_str = get_str(&obj, "recovery_mode")?;
        let recovery_expected = match rec_str.as_str() {
            "none" | "default" => RecoveryMode::Default,
            "trace" => RecoveryMode::Trace,
            "replay" => RecoveryMode::Replay,
            other => return Err(format!("invalid plan recovery_mode '{other}'")),
        };
        let Some(JVal::Arr(req_arr)) = obj.get("requests") else {
            return Err("missing 'requests' array in plan".into());
        };
        if req_arr.is_empty() {
            return Err("'requests' array in plan must be non-empty".into());
        }
        let mut requests = Vec::with_capacity(req_arr.len());
        for (idx, item) in req_arr.iter().enumerate() {
            let JVal::Obj(rm) = item else {
                return Err(format!("request[{idx}] is not an object"));
            };
            requests.push(StudyRequest {
                request_id: get_str(rm, "request_id")?,
                ordinal: get_u64(rm, "ordinal")?,
                input_name: get_str(rm, "input_name")?,
                body_path: PathBuf::from(get_str(rm, "body_path")?),
                body_sha256: get_str(rm, "body_sha256")?,
                budget: get_u64(rm, "budget")? as usize,
            });
        }
        let audit_state_digest = match obj.get("audit_state_digest") {
            Some(JVal::Bool(b)) => *b,
            _ => false,
        };
        Ok(Self {
            schema_version,
            study_id: get_str(&obj, "study_id")?,
            run_id: get_str(&obj, "run_id")?,
            attempt_id: get_str(&obj, "attempt_id")?,
            process_id: get_str(&obj, "process_id")?,
            experiment: get_str(&obj, "experiment")?,
            block_id: get_str(&obj, "block_id")?,
            arm: get_str(&obj, "arm")?,
            cohort: get_str(&obj, "cohort")?,
            period: get_u64(&obj, "period")?,
            ctx_requested: get_u64(&obj, "ctx_requested")? as usize,
            reserve_mib: get_u64(&obj, "reserve_mib")? as usize,
            hot_ceiling_mib: get_u64(&obj, "hot_ceiling_mib")? as usize,
            fixed_target: get_u64(&obj, "fixed_target")? as usize,
            elastic_expected: get_bool(&obj, "elastic_expected")?,
            spec_expected: get_bool(&obj, "spec_expected")?,
            mtp_expected: get_u64(&obj, "mtp_expected")? as usize,
            warm_expected: get_u64(&obj, "warm_expected")? as usize,
            vgraph_expected: get_bool(&obj, "vgraph_expected")?,
            recovery_expected,
            audit_state_digest,
            output_dir: PathBuf::from(get_str(&obj, "output_dir")?),
            plan_sha256,
            requests,
        })
    }
}

// ---------------------------------------------------------------------------
// Buffered JSONL Telemetry Recorder
// ---------------------------------------------------------------------------

pub(super) struct StudyContext {
    pub(super) plan: StudyPlan,
    pub(super) recovery: RecoveryMode,
    pub(super) log_path: PathBuf,
    pub(super) qpc_freq: u64,
    pub(super) event_seq: u64,
    pub(super) current_request_id: String,
    pub(super) current_phase: String,
    pub(super) buffer: Vec<String>,
    // Per-request accumulators (reset at start of each request)
    pub(super) req_graph_captures: u64,
    pub(super) req_graph_capture_ns: u64,
    pub(super) req_attempt_seq: u64,
    pub(super) req_occurrence_map: BTreeMap<(usize, &'static str, usize), u64>,
    pub(super) req_verify_ns: u64,
    pub(super) req_rewind_ns: u64,
    pub(super) req_draft_ns: u64,
    pub(super) req_copy_attempts: u64,
    pub(super) req_copy_proposed: u64,
    pub(super) req_copy_accepted: u64,
    pub(super) req_mtp_attempts: u64,
    pub(super) req_mtp_proposed: u64,
    pub(super) req_mtp_accepted: u64,
    pub(super) req_rejections: u64,
    pub(super) req_warm_calls: u64,
    pub(super) req_warm_rows: u64,
    pub(super) req_warm_ns: u64,
    pub(super) req_pp_chunk_index: u64,
    // Pending draft timing/cursor handoff from mtp_next / Copier::try_next into verify()
    pub(super) pending_source: &'static str,
    pub(super) pending_draft_ns: u64,
    pub(super) pending_draft_cursor_start: Option<u64>,
    pub(super) pending_mtp_commit: Option<(usize, usize, bool)>,
    // Guard flags for Exp C assertions
    pub(super) in_verify: bool,
    pub(super) in_replay: bool,
    // Reusable CUDA events for checkpoint / restore device timing
    pub(super) ev_ckpt_start: Option<crate::gpu::Event>,
    pub(super) ev_ckpt_end: Option<crate::gpu::Event>,
    pub(super) ev_restore_start: Option<crate::gpu::Event>,
    pub(super) ev_restore_end: Option<crate::gpu::Event>,
    pub(super) empty_event_cal_ns: Option<u64>,
}

impl StudyContext {
    pub(super) fn from_env() -> Result<Option<Self>, String> {
        let Some(plan_os) = std::env::var_os("WARP_STUDY_PLAN") else {
            return Ok(None);
        };
        let log_os = std::env::var_os("WARP_STUDY_LOG")
            .ok_or_else(|| "WARP_STUDY_PLAN requires WARP_STUDY_LOG".to_string())?;
        let plan = StudyPlan::load_from_path(Path::new(&plan_os))?;
        let recovery = RecoveryMode::from_env()?;
        if recovery != plan.recovery_expected {
            return Err(format!(
                "WARP_STUDY_RECOVERY={} disagrees with plan recovery_mode={}",
                recovery.as_str(),
                plan.recovery_expected.as_str()
            ));
        }
        let log_path = PathBuf::from(log_os);
        if let Some(parent) = log_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating log dir '{}': {e}", parent.display()))?;
        }
        std::fs::create_dir_all(&plan.output_dir).map_err(|e| {
            format!(
                "failed creating output dir '{}': {e}",
                plan.output_dir.display()
            )
        })?;
        // Truncate/create fresh log file cleanly so partial remnants never mix.
        File::create(&log_path)
            .map_err(|e| format!("failed creating WARP_STUDY_LOG '{}': {e}", log_path.display()))?;
        Ok(Some(Self {
            plan,
            recovery,
            log_path,
            qpc_freq: qpc_freq(),
            event_seq: 0,
            current_request_id: String::new(),
            current_phase: "init".to_string(),
            buffer: Vec::with_capacity(4096),
            req_graph_captures: 0,
            req_graph_capture_ns: 0,
            req_attempt_seq: 0,
            req_occurrence_map: BTreeMap::new(),
            req_verify_ns: 0,
            req_rewind_ns: 0,
            req_draft_ns: 0,
            req_copy_attempts: 0,
            req_copy_proposed: 0,
            req_copy_accepted: 0,
            req_mtp_attempts: 0,
            req_mtp_proposed: 0,
            req_mtp_accepted: 0,
            req_rejections: 0,
            req_warm_calls: 0,
            req_warm_rows: 0,
            req_warm_ns: 0,
            req_pp_chunk_index: 0,
            pending_source: "unknown",
            pending_draft_ns: 0,
            pending_draft_cursor_start: None,
            pending_mtp_commit: None,
            in_verify: false,
            in_replay: false,
            ev_ckpt_start: None,
            ev_ckpt_end: None,
            ev_restore_start: None,
            ev_restore_end: None,
            empty_event_cal_ns: None,
        }))
    }

    pub(super) fn init_cuda_events(&mut self, g: &crate::gpu::Gpu) {
        let e0 = g.event();
        let e1 = g.event();
        let r0 = g.event();
        let r1 = g.event();
        // Empty-event back-to-back calibration (10 samples, median)
        let mut samples = [0u64; 10];
        for s in &mut samples {
            g.sync();
            g.record(&e0);
            g.record(&e1);
            g.sync();
            *s = (g.elapsed_ms(&e0, &e1).max(0.0) as f64 * 1e6).round() as u64;
        }
        samples.sort_unstable();
        self.empty_event_cal_ns = Some(samples[samples.len() / 2]);
        self.ev_ckpt_start = Some(e0);
        self.ev_ckpt_end = Some(e1);
        self.ev_restore_start = Some(r0);
        self.ev_restore_end = Some(r1);
    }

    pub(super) fn begin_request(&mut self, request_id: &str) {
        self.current_request_id = request_id.to_string();
        self.current_phase = "request_setup".to_string();
        self.req_graph_captures = 0;
        self.req_graph_capture_ns = 0;
        self.req_attempt_seq = 0;
        self.req_occurrence_map.clear();
        self.req_verify_ns = 0;
        self.req_rewind_ns = 0;
        self.req_draft_ns = 0;
        self.req_copy_attempts = 0;
        self.req_copy_proposed = 0;
        self.req_copy_accepted = 0;
        self.req_mtp_attempts = 0;
        self.req_mtp_proposed = 0;
        self.req_mtp_accepted = 0;
        self.req_rejections = 0;
        self.req_warm_calls = 0;
        self.req_warm_rows = 0;
        self.req_warm_ns = 0;
        self.req_pp_chunk_index = 0;
        self.pending_source = "unknown";
        self.pending_draft_ns = 0;
        self.pending_draft_cursor_start = None;
        self.pending_mtp_commit = None;
        self.in_verify = false;
        self.in_replay = false;
    }

    pub(super) fn emit(
        &mut self,
        record: &str,
        phase: &str,
        missing_reasons: &[(&str, &str)],
        fields: &[(&str, JsonField)],
    ) {
        let qpc = qpc_now();
        self.event_seq += 1;
        let seq = self.event_seq;
        let req_id_field = if self.current_request_id.is_empty() {
            JsonField::Null
        } else {
            JsonField::Str(self.current_request_id.clone())
        };
        let mut all_reasons: Vec<(&str, &str)> = Vec::with_capacity(missing_reasons.len() + 1);
        if self.current_request_id.is_empty()
            && !missing_reasons.iter().any(|(k, _)| *k == "request_id")
        {
            all_reasons.push(("request_id", "process_level_event_before_request"));
        }
        all_reasons.extend_from_slice(missing_reasons);
        let mut line = String::with_capacity(512);
        line.push('{');
        let common: [(&str, JsonField); 11] = [
            ("record", JsonField::Str(record.to_string())),
            ("study_id", JsonField::Str(self.plan.study_id.clone())),
            ("run_id", JsonField::Str(self.plan.run_id.clone())),
            ("attempt_id", JsonField::Str(self.plan.attempt_id.clone())),
            ("process_id", JsonField::Str(self.plan.process_id.clone())),
            ("request_id", req_id_field),
            ("phase", JsonField::Str(phase.to_string())),
            (
                "missing_reasons_json",
                JsonField::Str(json_map_str(&all_reasons)),
            ),
            ("event_seq", JsonField::U64(seq)),
            ("qpc", JsonField::U64(qpc)),
            ("qpc_frequency_hz", JsonField::U64(self.qpc_freq)),
        ];
        for (i, (k, v)) in common.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&json_escape(k));
            line.push(':');
            v.write_to(&mut line);
        }
        for (k, v) in fields {
            line.push(',');
            line.push_str(&json_escape(k));
            line.push(':');
            v.write_to(&mut line);
        }
        line.push('}');
        self.buffer.push(line);
    }

    pub(super) fn emit_memory(
        &mut self,
        phase: &str,
        milestone: &str,
        allocation_class: &str,
        action: &str,
        cuda_free_bytes: u64,
        cuda_total_bytes: u64,
        alloc_request_bytes: Option<u64>,
        reserve_bytes: Option<u64>,
        graph_width: Option<u64>,
        graph_capture_ns: Option<u64>,
        sync_wait_ns: Option<u64>,
    ) {
        let mut reasons: Vec<(&str, &str)> = Vec::new();
        if alloc_request_bytes.is_none() {
            reasons.push(("alloc_request_bytes", "milestone_snapshot_only"));
        }
        reasons.push(("tracked_live_bytes", "allocator_ledger_not_tracked_per_call"));
        reasons.push(("tracked_peak_bytes", "allocator_ledger_not_tracked_per_call"));
        if reserve_bytes.is_none() {
            reasons.push(("reserve_bytes", "not_applicable_at_milestone"));
        }
        if graph_width.is_none() {
            reasons.push(("graph_width", "not_a_graph_capture_milestone"));
        }
        if graph_capture_ns.is_none() {
            reasons.push(("graph_capture_ns", "not_a_graph_capture_milestone"));
        }
        if sync_wait_ns.is_none() {
            reasons.push(("sync_wait_ns", "not_measured_at_milestone"));
        }
        self.emit(
            "memory",
            phase,
            &reasons,
            &[
                ("milestone", JsonField::Str(milestone.to_string())),
                (
                    "allocation_class",
                    JsonField::Str(allocation_class.to_string()),
                ),
                ("action", JsonField::Str(action.to_string())),
                ("cuda_free_bytes", JsonField::U64(cuda_free_bytes)),
                ("cuda_total_bytes", JsonField::U64(cuda_total_bytes)),
                (
                    "alloc_request_bytes",
                    alloc_request_bytes.map_or(JsonField::Null, JsonField::U64),
                ),
                ("tracked_live_bytes", JsonField::Null),
                ("tracked_peak_bytes", JsonField::Null),
                (
                    "reserve_bytes",
                    reserve_bytes.map_or(JsonField::Null, JsonField::U64),
                ),
                (
                    "graph_width",
                    graph_width.map_or(JsonField::Null, JsonField::U64),
                ),
                (
                    "graph_capture_ns",
                    graph_capture_ns.map_or(JsonField::Null, JsonField::U64),
                ),
                (
                    "sync_wait_ns",
                    sync_wait_ns.map_or(JsonField::Null, JsonField::U64),
                ),
            ],
        );
    }

    pub(super) fn emit_exception(&mut self, failure_code: &str, reason: &str, decision: &str) {
        self.emit(
            "exception",
            &self.current_phase.clone(),
            &[("amendment_uri", "not_amended")],
            &[
                ("failure_code", JsonField::Str(failure_code.to_string())),
                ("reason", JsonField::Str(reason.to_string())),
                ("decision", JsonField::Str(decision.to_string())),
                (
                    "affected_keys_json",
                    JsonField::Str(json_map_str(&[
                        ("process_id", &self.plan.process_id),
                        ("experiment", &self.plan.experiment),
                        ("block_id", &self.plan.block_id),
                        ("arm", &self.plan.arm),
                    ])),
                ),
                (
                    "trace_paths_json",
                    JsonField::Str(json_map_str(&[(
                        "study_log",
                        &self.log_path.to_string_lossy(),
                    )])),
                ),
                ("amendment_uri", JsonField::Null),
            ],
        );
        let _ = self.flush();
    }

    pub(super) fn flush(&mut self) -> std::io::Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)?;
        let mut w = BufWriter::new(file);
        for line in self.buffer.drain(..) {
            w.write_all(line.as_bytes())?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
        Ok(())
    }
}

impl Drop for StudyContext {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Pure resolver for `HotCache.elastic` when `WARP_Q4_HOT_MIB` is explicit vs auto/leftover.
pub(super) fn resolve_hot_elastic(
    hot_auto: bool,
    hot_leftover: bool,
    env_elastic: Option<&str>,
) -> bool {
    match env_elastic {
        Some(v) => v.trim() != "0",
        None => hot_auto || hot_leftover,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_and_u32_le() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let ids = [1u32, 248045u32, 0x12345678u32];
        let mut raw = Vec::new();
        for id in ids {
            raw.extend_from_slice(&id.to_le_bytes());
        }
        assert_eq!(sha256_u32_le(&ids), sha256_bytes(&raw));
    }

    #[test]
    fn elastic_resolution_respects_explicit_override() {
        assert!(resolve_hot_elastic(true, false, None));
        assert!(resolve_hot_elastic(false, true, None));
        assert!(!resolve_hot_elastic(false, false, None));
        assert!(resolve_hot_elastic(false, false, Some("1")));
        assert!(!resolve_hot_elastic(false, false, Some("0")));
        assert!(!resolve_hot_elastic(true, false, Some("0")));
    }

    #[test]
    fn json_parser_and_plan_roundtrip() {
        let dir = std::env::temp_dir().join("warp_study_unit_test");
        let _ = std::fs::create_dir_all(&dir);
        let plan_path = dir.join("row.json");
        let sample = r#"{
            "schema_version": "jsa_s2_v1",
            "study_id": "s2",
            "run_id": "r1",
            "attempt_id": "a1",
            "process_id": "1",
            "experiment": "C",
            "block_id": "1",
            "arm": "trace",
            "cohort": "primary",
            "period": 1,
            "ctx_requested": 80000,
            "reserve_mib": 256,
            "hot_ceiling_mib": 2542,
            "fixed_target": 1402,
            "elastic_expected": true,
            "spec_expected": true,
            "mtp_expected": 4,
            "warm_expected": 0,
            "vgraph_expected": false,
            "recovery_mode": "trace",
            "audit_state_digest": false,
            "output_dir": "C:\\temp\\out",
            "requests": [
                {
                    "request_id": "p01_r1_code",
                    "ordinal": 1,
                    "input_name": "code",
                    "body_path": "paper/data/clean_v2/prompts/code.txt",
                    "body_sha256": "deadbeef",
                    "budget": 64
                }
            ]
        }"#;
        std::fs::write(&plan_path, sample).unwrap();
        let plan = StudyPlan::load_from_path(&plan_path).unwrap();
        assert_eq!(plan.experiment, "C");
        assert_eq!(plan.fixed_target, 1402);
        assert_eq!(plan.recovery_expected, RecoveryMode::Trace);
        assert_eq!(plan.requests.len(), 1);
        assert_eq!(plan.requests[0].budget, 64);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
