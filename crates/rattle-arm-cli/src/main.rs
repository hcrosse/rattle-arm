//! `rattle-arm` CLI: build, run, and inspect Rattle -> AArch64 programs for macOS ARM64 (Mach-O)
//! and Linux ARM64 (static ELF64), and check the formal AnTT `arm64-model` ISA & structured-IR
//! refinement proofs (independent of the Rust MIR backend).

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitStatus};

use rattle_arm_bin::TargetOs;
use rattle_arm_codegen::{compile_program, inspect_program, CompileOptions, CompiledArtifact};
use rattle_arm_mir::{parse_and_decode, AnttDriver, MirProgram, TempDirGuard};

mod demo;

fn main() {
    if let Err(msg) = run_cli() {
        eprintln!("error: {msg}");
        process::exit(1);
    }
}

fn print_usage() {
    eprintln!(
        "rattle-arm — Rattle -> Direct AArch64 Machine Code Compiler (macOS Mach-O & Linux ELF64)\n\
         \n\
         USAGE:\n\
           rattle-arm build <input> -o <output> [OPTIONS]\n\
           rattle-arm run <input> [OPTIONS]\n\
           rattle-arm inspect <input> [OPTIONS]\n\
           rattle-arm demo [--port 8787] [--bind 127.0.0.1] [--target darwin-arm64|linux-arm64]\n\
           rattle-arm verify [path]   Check formal AnTT arm64-model ISA & structured-IR refinement\n\
                                      proofs (independent of the Rust MIR backend)\n\
         \n\
         OPTIONS:\n\
           -o, --output <path>        Output executable path (required for build)\n\
           --core <core.rt>           Path to Rattle core crate (auto-detected if omitted)\n\
           --target <target>          Target OS: darwin-arm64 | linux-arm64\n\
           --entry <fn>               Entry function name (default: main)\n\
           --emit-asm <path>          Write generated AArch64 assembly listing to <path> (build/run)\n\
           --emit-mir <path>          Write raw AnTT MIR output to <path> (build/run)\n\
           --from-mir                 Treat <input> as pre-compiled AnTT MIR text instead of .rt\n\
           -h, --help                 Show this help message"
    );
}

pub(crate) fn default_target() -> TargetOs {
    if cfg!(target_os = "macos") {
        TargetOs::DarwinArm64
    } else {
        TargetOs::LinuxArm64
    }
}

fn parse_target(s: &str) -> Result<TargetOs, String> {
    match s {
        "darwin-arm64" | "macos-arm64" | "darwin" | "macos" => Ok(TargetOs::DarwinArm64),
        "linux-arm64" | "linux" => Ok(TargetOs::LinuxArm64),
        other => Err(format!(
            "unknown target '{other}' (expected 'darwin-arm64' or 'linux-arm64')"
        )),
    }
}

pub(crate) fn target_name(t: TargetOs) -> &'static str {
    match t {
        TargetOs::DarwinArm64 => "darwin-arm64",
        TargetOs::LinuxArm64 => "linux-arm64",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Subcommand {
    Build,
    Run,
    Inspect,
}

impl Subcommand {
    const fn name(self) -> &'static str {
        match self {
            Subcommand::Build => "build",
            Subcommand::Run => "run",
            Subcommand::Inspect => "inspect",
        }
    }
}

#[derive(Debug)]
struct CommonArgs {
    input: PathBuf,
    output: Option<PathBuf>,
    core: Option<PathBuf>,
    target: TargetOs,
    entry: String,
    emit_asm: Option<PathBuf>,
    emit_mir: Option<PathBuf>,
    from_mir: bool,
}

fn os_arg_str<'a>(arg: &'a OsStr, context: &str) -> Result<&'a str, String> {
    arg.to_str()
        .ok_or_else(|| format!("non-UTF-8 value for {context}"))
}

fn parse_common_args(cmd: Subcommand, args: &[OsString]) -> Result<CommonArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut core: Option<PathBuf> = None;
    let mut target = default_target();
    let mut entry = "main".to_string();
    let mut emit_asm: Option<PathBuf> = None;
    let mut emit_mir: Option<PathBuf> = None;
    let mut from_mir = false;

    let mut i = 0;
    while i < args.len() {
        let raw = &args[i];
        match raw.to_str() {
            Some("-h" | "--help") => {
                print_usage();
                process::exit(0);
            }
            Some(flag @ ("-o" | "--output")) => {
                if cmd != Subcommand::Build {
                    return Err(format!("option '{flag}' is not supported for '{}'", cmd.name()));
                }
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| format!("missing value for {flag}"))?;
                output = Some(PathBuf::from(val));
            }
            Some("--core") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --core".to_string())?;
                core = Some(PathBuf::from(val));
            }
            Some("--target") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --target".to_string())?;
                target = parse_target(os_arg_str(val, "--target")?)?;
            }
            Some("--entry") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --entry".to_string())?;
                entry = os_arg_str(val, "--entry")?.to_string();
            }
            Some("--emit-asm") => {
                if cmd == Subcommand::Inspect {
                    return Err("option '--emit-asm' is not supported for 'inspect'".to_string());
                }
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --emit-asm".to_string())?;
                emit_asm = Some(PathBuf::from(val));
            }
            Some("--emit-mir") => {
                if cmd == Subcommand::Inspect {
                    return Err("option '--emit-mir' is not supported for 'inspect'".to_string());
                }
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --emit-mir".to_string())?;
                emit_mir = Some(PathBuf::from(val));
            }
            Some("--from-mir") => {
                from_mir = true;
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}' for '{}'", cmd.name()));
            }
            _ => {
                if input.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument '{}'",
                        raw.to_string_lossy()
                    ));
                }
                input = Some(PathBuf::from(raw));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| format!("missing <input> path for '{}'", cmd.name()))?;
    if cmd == Subcommand::Build && output.is_none() {
        return Err("missing required -o <output> option for 'build'".to_string());
    }

    Ok(CommonArgs {
        input,
        output,
        core,
        target,
        entry,
        emit_asm,
        emit_mir,
        from_mir,
    })
}

fn parse_verify_args(args: &[OsString]) -> Result<Option<PathBuf>, String> {
    let mut path: Option<PathBuf> = None;
    for raw in args {
        match raw.to_str() {
            Some("-h" | "--help") => {
                print_usage();
                process::exit(0);
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}' for 'verify'"));
            }
            _ => {
                if path.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument '{}' for 'verify'",
                        raw.to_string_lossy()
                    ));
                }
                path = Some(PathBuf::from(raw));
            }
        }
    }
    Ok(path)
}

fn parse_demo_args(args: &[OsString]) -> Result<demo::DemoArgs, String> {
    let mut bind = "127.0.0.1".to_string();
    let mut port: u16 = 8787;
    let mut target = default_target();
    let mut core: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let raw = &args[i];
        match raw.to_str() {
            Some("-h" | "--help") => {
                print_usage();
                process::exit(0);
            }
            Some("--port") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --port".to_string())?;
                let s = os_arg_str(val, "--port")?;
                port = s
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{s}' (expected 0..=65535)"))?;
            }
            Some("--bind") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --bind".to_string())?;
                bind = os_arg_str(val, "--bind")?.to_string();
            }
            Some("--target") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --target".to_string())?;
                target = parse_target(os_arg_str(val, "--target")?)?;
            }
            Some("--core") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --core".to_string())?;
                core = Some(PathBuf::from(val));
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}' for 'demo'"));
            }
            _ => {
                return Err(format!(
                    "unexpected positional argument '{}' for 'demo'",
                    raw.to_string_lossy()
                ));
            }
        }
        i += 1;
    }

    Ok(demo::DemoArgs {
        bind,
        port,
        target,
        core,
    })
}

fn run_cli() -> Result<(), String> {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.is_empty() || matches!(args[0].to_str(), Some("-h" | "--help")) {
        print_usage();
        return Ok(());
    }

    let subcmd = os_arg_str(&args[0], "subcommand")?;
    let rest = &args[1..];

    match subcmd {
        "build" => {
            let opts = parse_common_args(Subcommand::Build, rest)?;
            cmd_build(&opts)
        }
        "run" => {
            let opts = parse_common_args(Subcommand::Run, rest)?;
            cmd_run(&opts)
        }
        "inspect" => {
            let opts = parse_common_args(Subcommand::Inspect, rest)?;
            cmd_inspect(&opts)
        }
        "demo" => {
            let opts = parse_demo_args(rest)?;
            demo::cmd_demo(&opts)
        }
        "verify" => {
            let path = parse_verify_args(rest)?;
            cmd_verify(path.as_deref())
        }
        other => Err(format!(
            "unknown subcommand '{other}' (expected build, run, inspect, demo, or verify)"
        )),
    }
}

pub(crate) fn resolve_core_path(input: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("core file not found: {}", p.display()));
    }

    let mut candidates = Vec::new();
    if let Some(parent) = input.parent() {
        candidates.push(parent.join("core.rt"));
    }
    candidates.push(PathBuf::from("examples/core.rt"));
    candidates.push(PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/core.rt"
    )));

    for cand in candidates {
        if cand.is_file() {
            return Ok(cand);
        }
    }

    Err("could not locate core.rt automatically; please pass --core <path/to/core.rt>".to_string())
}

fn load_program(opts: &CommonArgs) -> Result<(MirProgram, String), String> {
    if opts.from_mir {
        let raw_mir = fs::read_to_string(&opts.input)
            .map_err(|e| format!("failed to read {}: {e}", opts.input.display()))?;
        let program = parse_and_decode(&raw_mir).map_err(|e| e.to_string())?;
        Ok((program, raw_mir))
    } else {
        let core_path = resolve_core_path(&opts.input, opts.core.as_deref())?;
        let driver = AnttDriver::new();
        let output = driver
            .compile_files(&core_path, &opts.input)
            .map_err(|e| e.to_string())?;
        Ok((output.program, output.raw_mir))
    }
}

fn format_exit_status(status: ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("exit status {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return format!("signal {sig}");
        }
    }
    "unknown termination status".to_string()
}

pub(crate) fn write_executable(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    fs::write(path, bytes).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("failed to chmod {}: {e}", path.display()))?;
    }
    Ok(())
}

fn compile_from_opts(opts: &CommonArgs) -> Result<CompiledArtifact, String> {
    let (program, raw_mir) = load_program(opts)?;
    if let Some(mir_path) = &opts.emit_mir {
        fs::write(mir_path, &raw_mir)
            .map_err(|e| format!("failed to write MIR to {}: {e}", mir_path.display()))?;
    }
    let compile_opts = CompileOptions::for_target(opts.target).entry(&opts.entry);
    let artifact = compile_program(&program, &compile_opts).map_err(|e| e.to_string())?;
    if let Some(asm_path) = &opts.emit_asm {
        fs::write(asm_path, &artifact.asm_text)
            .map_err(|e| format!("failed to write asm to {}: {e}", asm_path.display()))?;
    }
    Ok(artifact)
}

fn cmd_build(opts: &CommonArgs) -> Result<(), String> {
    let artifact = compile_from_opts(opts)?;
    let out_path = opts.output.as_ref().expect("checked in parser");
    write_executable(out_path, &artifact.executable)?;
    eprintln!(
        "built {} ({}, {} bytes code, {} bytes total)",
        out_path.display(),
        target_name(opts.target),
        artifact.code.len(),
        artifact.executable.len()
    );
    Ok(())
}

fn cmd_run(opts: &CommonArgs) -> Result<(), String> {
    let artifact = compile_from_opts(opts)?;
    let temp_dir = TempDirGuard::create("rattle-arm-run")
        .map_err(|e| format!("failed to create temp dir: {e}"))?;

    let bin_name = "rattle_out";
    let bin_path = temp_dir.path().join(bin_name);
    write_executable(&bin_path, &artifact.executable)?;

    let status = match opts.target {
        TargetOs::DarwinArm64 => Command::new(&bin_path).status(),
        TargetOs::LinuxArm64 => {
            if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
                Command::new(&bin_path).status()
            } else {
                let mut mount = OsString::from(temp_dir.path().as_os_str());
                mount.push(":/work");
                Command::new("docker")
                    .args(["run", "--rm", "--platform", "linux/arm64", "-v"])
                    .arg(&mount)
                    .args(["debian:bookworm-slim", &format!("/work/{bin_name}")])
                    .status()
            }
        }
    }
    .map_err(|e| format!("failed to execute binary: {e}"))?;

    drop(temp_dir);

    if !status.success() {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(sig) = status.signal() {
                eprintln!("process terminated by signal {sig}");
                process::exit(128 + sig);
            }
        }
        process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn cmd_inspect(opts: &CommonArgs) -> Result<(), String> {
    let (program, _) = load_program(opts)?;
    let summary = inspect_program(&program).map_err(|e| e.to_string())?;

    println!("MIR Program Summary ({})", opts.input.display());
    println!(
        "  Types: {}, Functions: {}, Statics: {}, Impls: {}",
        summary.types.len(),
        summary.functions.len(),
        summary.statics_count,
        summary.impls_count
    );

    if !summary.types.is_empty() {
        println!("\nTypes:");
        for t in &summary.types {
            let layout_str = match (t.size, t.align) {
                (Some(s), Some(a)) => format!("size={s}, align={a}"),
                _ => "generic".to_string(),
            };
            println!(
                "  [id={}] {} ({} variant(s), {layout_str})",
                t.id, t.name, t.variants
            );
        }
    }

    if !summary.functions.is_empty() {
        println!("\nFunctions:");
        for f in &summary.functions {
            println!(
                "  [id={}] {} (params={}, locals={}, generics={}, stmts={})",
                f.id, f.name, f.param_count, f.local_count, f.generic_params, f.stmt_count
            );
        }
    }

    // If the requested entry function exists and takes 0 params, also show an assembly preview.
    if let Some(entry_fn) = program.function_by_name(&opts.entry)
        && entry_fn.generics.parameter_count == 0
        && entry_fn.params.is_empty()
    {
        let compile_opts = CompileOptions::for_target(opts.target).entry(&opts.entry);
        match compile_program(&program, &compile_opts) {
            Ok(artifact) => {
                println!(
                    "\nAArch64 Disassembly Preview ({}, {} bytes code):",
                    target_name(opts.target),
                    artifact.code.len()
                );
                for line in artifact.asm_text.lines().take(60) {
                    println!("  {line}");
                }
                let total_lines = artifact.asm_text.lines().count();
                if total_lines > 60 {
                    println!("  ... ({} more lines)", total_lines - 60);
                }
            }
            Err(e) => {
                println!("\nDisassembly preview skipped: {e}");
            }
        }
    }

    Ok(())
}

fn cmd_verify(path: Option<&Path>) -> Result<(), String> {
    let model_dir = if let Some(p) = path {
        p.to_path_buf()
    } else {
        let local = PathBuf::from("arm64-model");
        if local.is_dir() {
            local
        } else {
            PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../arm64-model"))
        }
    };

    if !model_dir.is_dir() {
        return Err(format!(
            "AnTT model directory not found: {}",
            model_dir.display()
        ));
    }

    let driver = AnttDriver::new();
    let antt = &driver.antt_bin;
    if !antt.is_file() {
        return Err(format!("antt binary not found at {}", antt.display()));
    }

    eprintln!("verifying AnTT model in {} ...", model_dir.display());

    let check = Command::new(antt)
        .current_dir(&model_dir)
        .args(["check", "."])
        .status()
        .map_err(|e| format!("failed to run `antt check`: {e}"))?;
    if !check.success() {
        return Err(format!(
            "`antt check` failed ({})",
            format_exit_status(check)
        ));
    }

    let report = Command::new(antt)
        .current_dir(&model_dir)
        .args(["report", "."])
        .status()
        .map_err(|e| format!("failed to run `antt report`: {e}"))?;
    if !report.success() {
        return Err(format!(
            "`antt report` failed ({})",
            format_exit_status(report)
        ));
    }

    Ok(())
}
