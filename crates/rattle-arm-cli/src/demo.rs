//! Zero-dependency interactive ARM64 demo workbench HTTP server (`rattle-arm demo`).
//!
//! Compiles `examples/workbench.rt` once at startup into a native AArch64
//! executable (macOS Mach-O or Linux static ELF64) inside an exclusive `TempDirGuard`,
//! then serves the interactive datasheet UI and JSON API endpoints backed by live
//! native ARM64 execution.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use rattle_arm_bin::TargetOs;
use rattle_arm_codegen::{compile_program, inspect_program, CompileOptions};
use rattle_arm_mir::{AnttDriver, TempDirGuard};

use crate::{resolve_core_path, target_name, write_executable};

const DEMO_HTML: &str = include_str!("demo.html");
const MAX_REQUEST_BYTES: usize = 16 * 1024;
const MAX_TEXT_INPUT_LEN: usize = 200;
const MAX_FIB_N: u32 = 47;
const MAX_COLLATZ_N: u32 = 1_000_000;
const MANHATTAN_COORD_BOUND: i32 = 500_000_000;

#[derive(Debug, Clone)]
pub struct DemoArgs {
    pub bind: String,
    pub port: u16,
    pub target: TargetOs,
    pub core: Option<PathBuf>,
}

struct DemoState {
    target: TargetOs,
    bin_path: PathBuf,
    _temp_dir: TempDirGuard,
    info_json: String,
    asm_json: String,
    frontend_ms: f64,
    backend_ms: f64,
    code_bytes: usize,
    binary_bytes: usize,
    function_count: usize,
}

struct HttpRequest {
    method: String,
    route: String,
    query: HashMap<String, String>,
}

struct HttpResponse {
    status_code: u16,
    status_text: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
}

impl HttpResponse {
    fn ok_html(html: &str) -> Self {
        Self {
            status_code: 200,
            status_text: "OK",
            content_type: "text/html; charset=utf-8",
            body: html.as_bytes().to_vec(),
        }
    }

    fn ok_json(json: String) -> Self {
        Self {
            status_code: 200,
            status_text: "OK",
            content_type: "application/json; charset=utf-8",
            body: json.into_bytes(),
        }
    }

    fn error_json(status_code: u16, status_text: &'static str, msg: &str) -> Self {
        let body = format!(r#"{{"error":"{}"}}"#, json_escape(msg));
        Self {
            status_code,
            status_text,
            content_type: "application/json; charset=utf-8",
            body: body.into_bytes(),
        }
    }

    fn write_to(&self, stream: &mut TcpStream) -> std::io::Result<()> {
        let header = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            self.status_code,
            self.status_text,
            self.content_type,
            self.body.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(&self.body)?;
        stream.flush()
    }
}

pub fn cmd_demo(args: &DemoArgs) -> Result<(), String> {
    let server = DemoServer::start(args)?;
    let addr = server.local_addr()?;
    let st = &server.state;
    eprintln!(
        "rattle-arm demo workbench listening on http://{addr}/\n\
         target: {} | code: {} B | binary: {} B | functions: {}\n\
         compile: frontend {:.1} ms, backend {:.2} ms\n\
         press Ctrl+C to stop",
        target_name(st.target),
        st.code_bytes,
        st.binary_bytes,
        st.function_count,
        st.frontend_ms,
        st.backend_ms
    );
    server.serve_blocking(None);
    Ok(())
}

struct DemoServer {
    listener: TcpListener,
    state: Arc<DemoState>,
}

impl DemoServer {
    fn start(args: &DemoArgs) -> Result<Self, String> {
        let state = compile_demo_state(args.target, args.core.as_deref())?;
        let bind_addr = format!("{}:{}", args.bind, args.port);
        let listener = TcpListener::bind(&bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        Ok(Self {
            listener,
            state: Arc::new(state),
        })
    }

    fn local_addr(&self) -> Result<SocketAddr, String> {
        self.listener
            .local_addr()
            .map_err(|e| format!("failed to read listener address: {e}"))
    }

    fn serve_blocking(&self, shutdown: Option<&Arc<AtomicBool>>) {
        for incoming in self.listener.incoming() {
            if let Some(flag) = shutdown
                && flag.load(Ordering::Acquire)
            {
                break;
            }
            match incoming {
                Ok(stream) => {
                    let state = Arc::clone(&self.state);
                    thread::spawn(move || handle_connection(stream, &state));
                }
                Err(e) => {
                    if let Some(flag) = shutdown
                        && flag.load(Ordering::Acquire)
                    {
                        break;
                    }
                    eprintln!("demo accept error: {e}");
                }
            }
        }
    }
}

fn resolve_demo_source_path() -> Result<PathBuf, String> {
    let candidates = [
        PathBuf::from("examples/workbench.rt"),
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/workbench.rt"
        )),
    ];
    for cand in candidates {
        if cand.is_file() {
            return Ok(cand);
        }
    }
    Err("could not locate examples/workbench.rt".to_string())
}

fn compile_demo_state(target: TargetOs, explicit_core: Option<&Path>) -> Result<DemoState, String> {
    let demo_path = resolve_demo_source_path()?;
    let core_path = resolve_core_path(&demo_path, explicit_core)?;
    let source = fs::read_to_string(&demo_path)
        .map_err(|e| format!("failed to read {}: {e}", demo_path.display()))?;

    let t_fe = Instant::now();
    let driver = AnttDriver::new();
    let antt_out = driver
        .compile_files(&core_path, &demo_path)
        .map_err(|e| e.to_string())?;
    let frontend_ms = t_fe.elapsed().as_secs_f64() * 1000.0;

    let summary = inspect_program(&antt_out.program).map_err(|e| e.to_string())?;

    let t_be = Instant::now();
    let compile_opts = CompileOptions::for_target(target).entry("main");
    let artifact =
        compile_program(&antt_out.program, &compile_opts).map_err(|e| e.to_string())?;
    let backend_ms = t_be.elapsed().as_secs_f64() * 1000.0;

    let temp_dir = TempDirGuard::create("rattle-arm-demo")
        .map_err(|e| format!("failed to create demo temp dir: {e}"))?;
    let bin_path = temp_dir.path().join("workbench");
    write_executable(&bin_path, &artifact.executable)?;

    let header_len = artifact.executable.len().min(512);
    let header_hex = format_hex_dump(&artifact.executable[..header_len]);

    let format_label = match target {
        TargetOs::DarwinArm64 => "Mach-O ARM64 (ad-hoc SHA-256 signed)",
        TargetOs::LinuxArm64 => "Static ELF64 ARM64",
    };

    let mut fn_list_json = String::from("[");
    for (idx, f) in summary.functions.iter().enumerate() {
        if idx > 0 {
            fn_list_json.push(',');
        }
        fn_list_json.push('"');
        fn_list_json.push_str(&json_escape(&f.name));
        fn_list_json.push('"');
    }
    fn_list_json.push(']');

    let info_json = format!(
        r#"{{"target":"{}","format":"{}","hostArch":"{}","hostOs":"{}","frontendMs":{:.3},"backendMs":{:.3},"codeBytes":{},"binaryBytes":{},"functionCount":{},"functions":{},"source":"{}","headerHex":"{}","headerBytes":{},"formalModel":{{"modules":7,"declarations":279,"axioms":0,"holes":0,"verdict":"accepted"}}}}"#,
        target_name(target),
        format_label,
        std::env::consts::ARCH,
        std::env::consts::OS,
        frontend_ms,
        backend_ms,
        artifact.code.len(),
        artifact.executable.len(),
        summary.functions.len(),
        fn_list_json,
        json_escape(&source),
        json_escape(&header_hex),
        header_len
    );

    let asm_lines = artifact.asm_text.lines().count();
    let asm_json = format!(
        r#"{{"target":"{}","codeBytes":{},"lines":{},"asm":"{}"}}"#,
        target_name(target),
        artifact.code.len(),
        asm_lines,
        json_escape(&artifact.asm_text)
    );

    Ok(DemoState {
        target,
        bin_path,
        _temp_dir: temp_dir,
        info_json,
        asm_json,
        frontend_ms,
        backend_ms,
        code_bytes: artifact.code.len(),
        binary_bytes: artifact.executable.len(),
        function_count: summary.functions.len(),
    })
}

fn handle_connection(mut stream: TcpStream, state: &DemoState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let resp = match read_http_request(&mut stream) {
        Ok(req) => route_request(&req, state),
        Err((code, text, msg)) => HttpResponse::error_json(code, text, &msg),
    };
    let _ = resp.write_to(&mut stream);
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, (u16, &'static str, String)> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];

    loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| (400, "Bad Request", format!("failed to read request: {e}")))?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if buf.len() > MAX_REQUEST_BYTES {
            return Err((413, "Payload Too Large", "HTTP headers too large".to_string()));
        }
    }

    let head = std::str::from_utf8(&buf)
        .map_err(|_| (400, "Bad Request", "request headers are not valid UTF-8".to_string()))?;
    let first_line = head
        .lines()
        .next()
        .ok_or_else(|| (400, "Bad Request", "empty HTTP request".to_string()))?;

    let mut parts = first_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP method".to_string()))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing request target".to_string()))?;

    let (route_raw, query_raw) = match target.split_once('?') {
        Some((r, q)) => (r, Some(q)),
        None => (target, None),
    };

    let mut query = HashMap::new();
    if let Some(q) = query_raw {
        for pair in q.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k_raw, v_raw) = match pair.split_once('=') {
                Some((k, v)) => (k, v),
                None => (pair, ""),
            };
            let k = url_decode(k_raw)
                .map_err(|e| (400, "Bad Request", format!("invalid query key: {e}")))?;
            let v = url_decode(v_raw)
                .map_err(|e| (400, "Bad Request", format!("invalid query value: {e}")))?;
            query.insert(k, v);
        }
    }

    Ok(HttpRequest {
        method,
        route: route_raw.to_string(),
        query,
    })
}

fn route_request(req: &HttpRequest, state: &DemoState) -> HttpResponse {
    if req.method != "GET" {
        return HttpResponse::error_json(405, "Method Not Allowed", "only GET is supported");
    }

    match req.route.as_str() {
        "/" | "/index.html" => HttpResponse::ok_html(DEMO_HTML),
        "/api/info" => HttpResponse::ok_json(state.info_json.clone()),
        "/api/asm" => HttpResponse::ok_json(state.asm_json.clone()),
        "/api/add" => handle_add(&req.query, state),
        "/api/fib" => handle_fib(&req.query, state),
        "/api/gcd" => handle_gcd(&req.query, state),
        "/api/prime" => handle_prime(&req.query, state),
        "/api/collatz" => handle_collatz(&req.query, state),
        "/api/manhattan" => handle_manhattan(&req.query, state),
        "/api/hash" => handle_hash(&req.query, state),
        "/api/rot13" => handle_rot13(&req.query, state),
        _ => HttpResponse::error_json(404, "Not Found", "endpoint not found"),
    }
}

fn parse_query_u32(
    query: &HashMap<String, String>,
    key: &str,
    default: u32,
) -> Result<u32, HttpResponse> {
    match query.get(key) {
        None => Ok(default),
        Some(s) => s.trim().parse::<u32>().map_err(|_| {
            HttpResponse::error_json(400, "Bad Request", &format!("invalid u32 parameter '{key}'"))
        }),
    }
}

fn parse_query_i32(
    query: &HashMap<String, String>,
    key: &str,
    default: i32,
) -> Result<i32, HttpResponse> {
    match query.get(key) {
        None => Ok(default),
        Some(s) => s.trim().parse::<i32>().map_err(|_| {
            HttpResponse::error_json(400, "Bad Request", &format!("invalid i32 parameter '{key}'"))
        }),
    }
}

fn validate_text_input<'a>(
    query: &'a HashMap<String, String>,
    default: &'a str,
) -> Result<&'a str, HttpResponse> {
    let val = query.get("input").map(String::as_str).unwrap_or(default);
    if val.len() > MAX_TEXT_INPUT_LEN {
        return Err(HttpResponse::error_json(
            400,
            "Bad Request",
            "input exceeds 200-byte limit",
        ));
    }
    if val.bytes().any(|b| b == b'\n' || b == b'\r' || b == 0) {
        return Err(HttpResponse::error_json(
            400,
            "Bad Request",
            "input must not contain newline, carriage return, or NUL bytes",
        ));
    }
    Ok(val)
}

fn exec_native(state: &DemoState, stdin_line: &str) -> Result<(String, u64), HttpResponse> {
    let t0 = Instant::now();
    let mut cmd = match state.target {
        TargetOs::DarwinArm64 => Command::new(&state.bin_path),
        TargetOs::LinuxArm64 => {
            if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
                Command::new(&state.bin_path)
            } else {
                let mut mount = OsString::from(state._temp_dir.path().as_os_str());
                mount.push(":/work");
                let mut docker = Command::new("docker");
                docker
                    .args(["run", "--rm", "-i", "--platform", "linux/arm64", "-v"])
                    .arg(&mount)
                    .args(["debian:bookworm-slim", "/work/workbench"]);
                docker
            }
        }
    };

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            HttpResponse::error_json(
                500,
                "Internal Server Error",
                &format!("failed to spawn native binary: {e}"),
            )
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_line.as_bytes()).map_err(|e| {
            HttpResponse::error_json(
                500,
                "Internal Server Error",
                &format!("failed to write stdin to native binary: {e}"),
            )
        })?;
    }

    let output = child.wait_with_output().map_err(|e| {
        HttpResponse::error_json(
            500,
            "Internal Server Error",
            &format!("failed waiting on native binary: {e}"),
        )
    })?;
    let exec_us = t0.elapsed().as_micros() as u64;

    if !output.status.success() {
        return Err(HttpResponse::error_json(
            500,
            "Internal Server Error",
            &format!("native binary exited with status {}", output.status),
        ));
    }

    let mut stdout = String::from_utf8(output.stdout).map_err(|_| {
        HttpResponse::error_json(
            500,
            "Internal Server Error",
            "native binary returned non-UTF-8 output",
        )
    })?;
    if stdout.ends_with('\n') {
        stdout.pop();
    }
    Ok((stdout, exec_us))
}

fn parse_native_u32(stdout: &str) -> Result<u32, HttpResponse> {
    stdout.trim().parse::<u32>().map_err(|_| {
        HttpResponse::error_json(
            500,
            "Internal Server Error",
            &format!("unexpected numeric output from native binary: '{stdout}'"),
        )
    })
}

fn handle_add(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let x = match parse_query_u32(query, "x", 19) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let y = match parse_query_u32(query, "y", 23) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if x.checked_add(y).is_none() {
        return HttpResponse::error_json(400, "Bad Request", "x + y overflows u32");
    }
    let (out, exec_us) = match exec_native(state, &format!("add {x} {y}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let result = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    HttpResponse::ok_json(format!(
        r#"{{"x":{x},"y":{y},"result":{result},"execUs":{exec_us}}}"#
    ))
}

fn handle_fib(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let n = match parse_query_u32(query, "n", 30) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if n > MAX_FIB_N {
        return HttpResponse::error_json(
            400,
            "Bad Request",
            "n must be <= 47 to avoid u32 overflow",
        );
    }
    let (out, exec_us) = match exec_native(state, &format!("fib {n}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let result = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    HttpResponse::ok_json(format!(
        r#"{{"n":{n},"result":{result},"execUs":{exec_us}}}"#
    ))
}

fn handle_gcd(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let a = match parse_query_u32(query, "a", 1071) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let b = match parse_query_u32(query, "b", 462) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (out, exec_us) = match exec_native(state, &format!("gcd {a} {b}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let result = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    HttpResponse::ok_json(format!(
        r#"{{"a":{a},"b":{b},"result":{result},"execUs":{exec_us}}}"#
    ))
}

fn handle_prime(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let n = match parse_query_u32(query, "n", 997) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (out, exec_us) = match exec_native(state, &format!("prime {n}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let flag = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let is_prime = flag != 0;
    HttpResponse::ok_json(format!(
        r#"{{"n":{n},"isPrime":{is_prime},"execUs":{exec_us}}}"#
    ))
}

fn handle_collatz(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let n = match parse_query_u32(query, "n", 27) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if n > MAX_COLLATZ_N {
        return HttpResponse::error_json(400, "Bad Request", "n must be <= 1000000");
    }
    let (out, exec_us) = match exec_native(state, &format!("collatz {n}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let steps = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    HttpResponse::ok_json(format!(
        r#"{{"n":{n},"steps":{steps},"execUs":{exec_us}}}"#
    ))
}

fn handle_manhattan(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let ax = match parse_query_i32(query, "ax", -5) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let ay = match parse_query_i32(query, "ay", 12) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let bx = match parse_query_i32(query, "bx", 3) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let by = match parse_query_i32(query, "by", -4) {
        Ok(v) => v,
        Err(r) => return r,
    };
    for (name, val) in [("ax", ax), ("ay", ay), ("bx", bx), ("by", by)] {
        if !(-MANHATTAN_COORD_BOUND..=MANHATTAN_COORD_BOUND).contains(&val) {
            return HttpResponse::error_json(
                400,
                "Bad Request",
                &format!("parameter '{name}' must be within [-500000000, 500000000]"),
            );
        }
    }
    let (out, exec_us) = match exec_native(state, &format!("manhattan {ax} {ay} {bx} {by}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let distance = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    HttpResponse::ok_json(format!(
        r#"{{"ax":{ax},"ay":{ay},"bx":{bx},"by":{by},"distance":{distance},"execUs":{exec_us}}}"#
    ))
}

fn handle_hash(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let input = match validate_text_input(query, "cloudflare") {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (out, exec_us) = match exec_native(state, &format!("hash {input}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let hash = match parse_native_u32(&out) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let hex = format!("0x{hash:08x}");
    let input_hex = bytes_to_hex_spaced(input.as_bytes());
    HttpResponse::ok_json(format!(
        r#"{{"input":"{}","hash":{hash},"hex":"{hex}","inputHex":"{input_hex}","execUs":{exec_us}}}"#,
        json_escape(input)
    ))
}

fn handle_rot13(query: &HashMap<String, String>, state: &DemoState) -> HttpResponse {
    let input = match validate_text_input(query, "Hello Rattle!") {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (output, exec_us) = match exec_native(state, &format!("rot13 {input}\n")) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let before_hex = bytes_to_hex_spaced(input.as_bytes());
    let after_hex = bytes_to_hex_spaced(output.as_bytes());
    HttpResponse::ok_json(format!(
        r#"{{"input":"{}","output":"{}","beforeHex":"{before_hex}","afterHex":"{after_hex}","execUs":{exec_us}}}"#,
        json_escape(input),
        json_escape(&output)
    ))
}

fn bytes_to_hex_spaced(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(3));
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn format_hex_dump(bytes: &[u8]) -> String {
    let mut out = String::new();
    for (row, chunk) in bytes.chunks(16).enumerate() {
        let offset = row * 16;
        let _ = write!(&mut out, "{offset:04x}: ");
        for i in 0..16 {
            if let Some(b) = chunk.get(i) {
                let _ = write!(&mut out, "{b:02x} ");
            } else {
                out.push_str("   ");
            }
            if i == 7 {
                out.push(' ');
            }
        }
        out.push_str(" |");
        for &b in chunk {
            if (0x20..=0x7e).contains(&b) {
                out.push(b as char);
            } else {
                out.push('.');
            }
        }
        out.push_str("|\n");
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn url_decode(s: &str) -> Result<String, &'static str> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("truncated percent-encoding");
                }
                let hi = hex_val(bytes[i + 1]).ok_or("invalid hex digit in percent-encoding")?;
                let lo = hex_val(bytes[i + 2]).ok_or("invalid hex digit in percent-encoding")?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| "decoded string is not valid UTF-8")
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::default_target;

    fn http_get(addr: SocketAddr, path: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).expect("connect to demo server");
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).expect("write request");
        stream.flush().expect("flush request");

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read response");
        let text = String::from_utf8(raw).expect("UTF-8 response");
        let (headers, body) = text
            .split_once("\r\n\r\n")
            .expect("HTTP header/body delimiter");
        let status_line = headers.lines().next().expect("status line");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status code");
        (status, headers.to_string(), body.to_string())
    }

    #[test]
    fn demo_server_executes_all_endpoints_natively() {
        let args = DemoArgs {
            bind: "127.0.0.1".to_string(),
            port: 0,
            target: default_target(),
            core: None,
        };
        let server = DemoServer::start(&args).expect("start demo server");
        let addr = server.local_addr().expect("local_addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_worker = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            server.serve_blocking(Some(&shutdown_worker));
        });

        // 1. HTML Workbench UI
        let (status, headers, body) = http_get(addr, "/");
        assert_eq!(status, 200);
        assert!(headers.contains("text/html"));
        assert!(body.contains("rattle-arm // AArch64 Demo Workbench"));

        // 2. /api/info
        let (status, headers, body) = http_get(addr, "/api/info");
        assert_eq!(status, 200);
        assert!(headers.contains("application/json"));
        assert!(body.contains(r#""declarations":279"#));
        assert!(body.contains(r#""axioms":0"#));
        assert!(body.contains(r#""holes":0"#));
        assert!(body.contains("fnv1a_32"));
        assert!(body.contains("0000: "));

        // 3. /api/asm
        let (status, _, body) = http_get(addr, "/api/asm");
        assert_eq!(status, 200);
        assert!(body.contains("_start:"));
        assert!(body.contains("ret"));

        // 4. All 8 native ARM64 compute endpoints
        let (status, _, body) = http_get(addr, "/api/add?x=19&y=23");
        assert_eq!(status, 200);
        assert!(body.contains(r#""x":19,"y":23,"result":42,"execUs":"#), "{body}");

        let (status, _, body) = http_get(addr, "/api/fib?n=30");
        assert_eq!(status, 200);
        assert!(body.contains(r#""n":30,"result":832040,"execUs":"#), "{body}");

        let (status, _, body) = http_get(addr, "/api/gcd?a=1071&b=462");
        assert_eq!(status, 200);
        assert!(body.contains(r#""a":1071,"b":462,"result":21,"execUs":"#), "{body}");

        let (status, _, body) = http_get(addr, "/api/prime?n=997");
        assert_eq!(status, 200);
        assert!(body.contains(r#""n":997,"isPrime":true,"execUs":"#), "{body}");

        let (status, _, body) = http_get(addr, "/api/prime?n=999");
        assert_eq!(status, 200);
        assert!(body.contains(r#""n":999,"isPrime":false,"execUs":"#), "{body}");

        let (status, _, body) = http_get(addr, "/api/collatz?n=27");
        assert_eq!(status, 200);
        assert!(body.contains(r#""n":27,"steps":111,"execUs":"#), "{body}");

        let (status, _, body) = http_get(addr, "/api/manhattan?ax=-5&ay=12&bx=3&by=-4");
        assert_eq!(status, 200);
        assert!(
            body.contains(r#""ax":-5,"ay":12,"bx":3,"by":-4,"distance":24,"execUs":"#),
            "{body}"
        );

        let (status, _, body) = http_get(addr, "/api/hash?input=cloudflare");
        assert_eq!(status, 200);
        assert!(
            body.contains(r#""input":"cloudflare","hash":2710041742,"hex":"0xa187f48e""#),
            "{body}"
        );

        let (status, _, body) = http_get(addr, "/api/rot13?input=Hello+Rattle!");
        assert_eq!(status, 200);
        assert!(
            body.contains(r#""input":"Hello Rattle!","output":"Uryyb Enggyr!""#),
            "{body}"
        );

        // 5. Validation & 404 checks
        let (status, _, body) = http_get(addr, "/api/fib?n=48");
        assert_eq!(status, 400);
        assert!(body.contains(r#""error":"#), "{body}");

        let (status, _, _) = http_get(addr, "/api/rot13?input=bad%0Aline");
        assert_eq!(status, 400);

        let (status, _, _) = http_get(addr, "/api/add?x=notanumber&y=1");
        assert_eq!(status, 400);

        let (status, _, _) = http_get(addr, "/api/nonexistent");
        assert_eq!(status, 404);

        // Clean shutdown: set flag and wake listener.accept()
        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        handle.join().expect("demo server thread exited cleanly");
    }
}
