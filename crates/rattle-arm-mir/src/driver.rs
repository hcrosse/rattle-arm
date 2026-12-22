//! Driver that invokes Anthropic's `antt` to compile `.rt` crates into `MirProgram`.

use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::ast::MirProgram;
use crate::decode::{parse_and_decode, MirError};

const DEFAULT_STEP_LIMIT: u64 = 400_000_000_000;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A Rattle crate passed to `AnttDriver`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateInput {
    pub name: String,
    /// Names of dependency crates besides `core` (which is always implicit for non-core crates).
    pub dependencies: Vec<String>,
    /// Module files as `(module_path_segments, source)`. The crate root has an empty path `vec![]`.
    pub files: Vec<(Vec<String>, String)>,
}

impl CrateInput {
    /// Create a single-file crate with no extra dependencies.
    pub fn single(name: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            dependencies: Vec::new(),
            files: vec![(Vec::new(), source.into())],
        }
    }

    /// Create a single-file crate by reading `path` from disk.
    pub fn from_file(name: impl Into<String>, path: &Path) -> Result<Self, std::io::Error> {
        let source = fs::read_to_string(path)?;
        Ok(Self::single(name, source))
    }
}

/// Output of a successful `AnttDriver` compilation.
#[derive(Debug, Clone)]
pub struct CompileOutput {
    pub program: MirProgram,
    pub raw_mir: String,
    pub antt_duration: Duration,
    pub decode_duration: Duration,
}

/// Errors returned by `AnttDriver`.
#[derive(Debug)]
pub enum DriverError {
    Io(std::io::Error),
    AnttFailed {
        status: Option<i32>,
        stderr: String,
        stdout: String,
    },
    Mir(MirError),
}

impl From<std::io::Error> for DriverError {
    fn from(err: std::io::Error) -> Self {
        DriverError::Io(err)
    }
}

impl From<MirError> for DriverError {
    fn from(err: MirError) -> Self {
        DriverError::Mir(err)
    }
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DriverError::Io(e) => write!(f, "I/O error: {e}"),
            DriverError::AnttFailed {
                status,
                stderr,
                stdout,
            } => {
                write!(f, "antt exited with status {status:?}")?;
                if !stderr.trim().is_empty() {
                    write!(f, "\nstderr:\n{}", stderr.trim())?;
                }
                if !stdout.trim().is_empty() {
                    write!(f, "\nstdout:\n{}", stdout.trim())?;
                }
                Ok(())
            }
            DriverError::Mir(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DriverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DriverError::Io(e) => Some(e),
            DriverError::Mir(e) => Some(e),
            DriverError::AnttFailed { .. } => None,
        }
    }
}

/// Driver for invoking `antt nf --whole` against `RattleReference`.
#[derive(Debug, Clone)]
pub struct AnttDriver {
    pub rattle_repo: PathBuf,
    pub antt_bin: PathBuf,
    pub step_limit: u64,
    pub max_type_depth: u64,
    pub search_depth: u64,
    pub max_macro_depth: u64,
    pub work_dir: Option<PathBuf>,
}

impl Default for AnttDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl AnttDriver {
    /// Construct a driver using `RATTLE_REPO` / `ANTT_BIN` environment variables or sibling `../rattle`.
    pub fn new() -> Self {
        let rattle_repo = default_rattle_repo();
        let antt_bin = std::env::var_os("ANTT_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|| rattle_repo.join("antt/target/release/antt"));
        Self::with_paths(rattle_repo, antt_bin)
    }

    /// Construct a driver with explicit repository and `antt` binary paths.
    pub fn with_paths(rattle_repo: PathBuf, antt_bin: PathBuf) -> Self {
        Self {
            rattle_repo,
            antt_bin,
            step_limit: DEFAULT_STEP_LIMIT,
            max_type_depth: 64,
            search_depth: 64,
            max_macro_depth: 64,
            work_dir: None,
        }
    }

    /// Override the `--step-limit` passed to `antt nf`.
    pub fn step_limit(mut self, limit: u64) -> Self {
        self.step_limit = limit;
        self
    }

    /// Use a specific working directory instead of a fresh temporary directory.
    pub fn work_dir(mut self, dir: PathBuf) -> Self {
        self.work_dir = Some(dir);
        self
    }

    /// Compile `core.rt` + `app.rt` source strings into a `MirProgram`.
    pub fn compile_core_and_app(
        &self,
        core_src: &str,
        app_src: &str,
    ) -> Result<CompileOutput, DriverError> {
        let crates = [
            CrateInput::single("core", core_src),
            CrateInput::single("app", app_src),
        ];
        self.compile_crates(&crates)
    }

    /// Compile `core` and `app` `.rt` files from disk into a `MirProgram`.
    pub fn compile_files(
        &self,
        core_path: &Path,
        app_path: &Path,
    ) -> Result<CompileOutput, DriverError> {
        let crates = [
            CrateInput::from_file("core", core_path)?,
            CrateInput::from_file("app", app_path)?,
        ];
        self.compile_crates(&crates)
    }

    /// Compile an ordered list of crates (with `core` first) into a `MirProgram`.
    pub fn compile_crates(&self, crates: &[CrateInput]) -> Result<CompileOutput, DriverError> {
        let _temp_guard;
        let dir: &Path = match &self.work_dir {
            Some(d) => d.as_path(),
            None => {
                _temp_guard = TempDirGuard::create("rattle-arm-mir")?;
                _temp_guard.path()
            }
        };
        self.run_in_dir(dir, crates)
    }

    fn run_in_dir(&self, dir: &Path, crates: &[CrateInput]) -> Result<CompileOutput, DriverError> {
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir)?;

        let project_json = self.render_project_json();
        fs::write(dir.join("antt-project.json"), project_json)?;
        fs::write(src_dir.join("Lib.antt"), "pub mod Compile\n")?;
        fs::write(
            src_dir.join("Compile.antt"),
            self.render_compile_antt(crates),
        )?;

        let antt_start = Instant::now();
        let output = Command::new(&self.antt_bin)
            .current_dir(dir)
            .args([
                "nf",
                "--whole",
                "--step-limit",
                &self.step_limit.to_string(),
                "src/Compile.antt",
                "result",
            ])
            .output()?;
        let antt_duration = antt_start.elapsed();

        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

        if !output.status.success() {
            return Err(DriverError::AnttFailed {
                status: output.status.code(),
                stderr,
                stdout,
            });
        }

        let decode_start = Instant::now();
        let program = parse_and_decode(&stdout)?;
        let decode_duration = decode_start.elapsed();

        Ok(CompileOutput {
            program,
            raw_mir: stdout,
            antt_duration,
            decode_duration,
        })
    }

    /// Resolve the `rattle/` subdirectory inside `rattle_repo`.
    fn rattle_root(&self) -> PathBuf {
        let nested = self.rattle_repo.join("rattle");
        if nested.join("reference").is_dir() {
            nested
        } else {
            self.rattle_repo.clone()
        }
    }

    /// Generate `antt-project.json` mounting `RattleReference`, `RattleLanguage`, and stdlibs.
    fn render_project_json(&self) -> String {
        let root = self.rattle_root();
        let mounts: &[(&str, PathBuf)] = &[
            ("RattleReference", root.join("reference")),
            ("Rattle.base.specs", root.join("reference/mounts/base")),
            ("Rattle.body.specs", root.join("reference/mounts/body")),
            ("Rattle.limits.specs", root.join("reference/mounts/limits")),
            ("Rattle.syntax.specs", root.join("reference/mounts/syntax")),
            (
                "Rattle.syntax.types",
                root.join("reference/mounts/syntax_types"),
            ),
            ("RattleLemmas", root.join("reference/mounts/lemmas")),
            ("RattleDenotation", root.join("logic/semantics/denotation")),
            ("RattleIeee", root.join("logic/semantics/ieee")),
            ("RattleIntegers", root.join("logic/semantics/integers")),
            ("RattleLanguage", root.join("logic/semantics/language")),
            ("RattleTypeCheck", root.join("logic/guarantees/typecheck")),
            ("RattleMachine", root.join("logic/semantics/machine")),
            ("RattleMemory", root.join("logic/semantics/memory")),
            ("RattleTrees", root.join("logic/semantics/trees")),
            ("std", root.join("antt/lib")),
            ("native", root.join("antt/lib/native")),
            ("text", root.join("antt/lib/native-text")),
        ];

        let mut out = String::from("{\n  \"name\": \"RattleArmCompile\",\n  \"mounts\": {\n");
        for (i, (key, path)) in mounts.iter().enumerate() {
            let comma = if i + 1 < mounts.len() { "," } else { "" };
            let escaped = escape_quoted_string(&path.to_string_lossy(), true);
            let _ = writeln!(out, "    \"{key}\": \"{escaped}\"{comma}");
        }
        out.push_str("  },\n  \"native-extensions\": [\"nat\", \"char\", \"string\"]\n}\n");
        out
    }

    /// Generate `src/Compile.antt` for the given crate inputs.
    fn render_compile_antt(&self, crates: &[CrateInput]) -> String {
        let mut out = String::new();
        out.push_str(
            r#"from RattleLanguage.Limits use CompilationConfig
from RattleReference.Encoding.BuiltIn use Definition
from RattleReference.Names.Crates use Crate
from RattleReference.Names.Items use EffortConfig, Id, Item, since
from RattleReference.Prelude use List, Outcome, Text, [], map, text, ◌∷◌
from RattleReference.Prelude.Failures use Failure
from RattleReference.Program.Crates use compile_crate
from RattleReference.Program.Linking use Compiled, no_crates

pub record Exported : Type 0 where
  pub failures : List Failure
  pub names : List (Id × Text)
  pub definitions : List Definition

"#,
        );

        let _ = write!(
            out,
            r#"abbrev limits : CompilationConfig
limits = record {{ max_type_depth = {max_type_depth} }}

abbrev effort : EffortConfig
effort = record {{ search_depth = {search_depth}; max_macro_depth = {max_macro_depth} }}

"#,
            max_type_depth = self.max_type_depth,
            search_depth = self.search_depth,
            max_macro_depth = self.max_macro_depth,
        );

        out.push_str(
            r#"abbrev compile_all : Compiled → List Crate → Exported
compile_all acc [] = record {
  failures = [];
  names = map (λ (it : Item). (it.id, it.name)) (since 0 acc.items);
  definitions = acc.definitions;
}
compile_all acc (first ∷ rest) = elim (compile_crate acc first tt) [
  | Outcome.accepted (next, _) ↦ compile_all next rest
  | Outcome.refused f ↦ record { failures = [ f ]; names = []; definitions = [] }
]

abbrev crates : List Crate
crates =
"#,
        );

        for c in crates {
            out.push_str("  record {\n");
            let _ = writeln!(
                out,
                "    name = text \"{}\";",
                escape_quoted_string(&c.name, false)
            );

            // Dependencies
            out.push_str("    dependencies = ");
            for dep in &c.dependencies {
                let _ = write!(out, "text \"{}\" ∷ ", escape_quoted_string(dep, false));
            }
            out.push_str("[];\n");

            // Files
            out.push_str("    files = ");
            for (path_segs, src) in &c.files {
                out.push('(');
                for seg in path_segs {
                    let _ = write!(out, "text \"{}\" ∷ ", escape_quoted_string(seg, false));
                }
                let _ = write!(out, "[], text \"{}\") ∷ ", escape_quoted_string(src, false));
            }
            out.push_str("[];\n");
            out.push_str("  } ∷\n");
        }
        out.push_str("  []\n\n");

        out.push_str(
            "abbrev result : Exported\n\
             result = compile_all (no_crates limits effort) crates\n",
        );

        out
    }
}

fn default_rattle_repo() -> PathBuf {
    if let Some(p) = std::env::var_os("RATTLE_REPO") {
        return PathBuf::from(p);
    }
    let workspace_sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../rattle");
    if workspace_sibling.is_dir() {
        return workspace_sibling
            .canonicalize()
            .unwrap_or(workspace_sibling);
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cwd_sibling = cwd.join("../rattle");
        if cwd_sibling.is_dir() {
            return cwd_sibling.canonicalize().unwrap_or(cwd_sibling);
        }
    }
    workspace_sibling
}

/// Exclusive temporary directory guard (`0o700` on Unix) that removes its directory on drop.
pub struct TempDirGuard(PathBuf);

impl TempDirGuard {
    /// Create a new exclusive temporary directory under `std::env::temp_dir()` with `prefix`.
    pub fn create(prefix: &str) -> Result<Self, std::io::Error> {
        let pid = std::process::id();
        let base = std::env::temp_dir();
        for _ in 0..1024 {
            let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("{prefix}-{pid}-{id}"));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary directory",
        ))
    }

    /// Path to the created temporary directory.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn escape_quoted_string(s: &str, escape_json_ctrl: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if escape_json_ctrl && (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_project_and_compile_module_with_valid_antt_indentation() {
        let driver = AnttDriver::with_paths(
            PathBuf::from("/tmp/rattle"),
            PathBuf::from("/tmp/rattle/antt/target/release/antt"),
        );
        let json = driver.render_project_json();
        assert!(json.contains("\"RattleReference\""));
        assert!(json.contains("\"RattleLanguage\""));
        assert!(json.contains("\"native-extensions\": [\"nat\", \"char\", \"string\"]"));

        let antt = driver.render_compile_antt(&[
            CrateInput::single(
                "core",
                "#[lang = \"drop\"]\npub trait Drop { fn drop(&mut self); }",
            ),
            CrateInput::single("app", "pub fn add(x: u32, y: u32) -> u32 { x + y }"),
        ]);
        // Must NOT import `tt` from RattleReference.Prelude.
        assert!(
            antt.contains(
                "from RattleReference.Prelude use List, Outcome, Text, [], map, text, ◌∷◌\n"
            ),
            "unexpected Prelude import in:\n{antt}"
        );
        assert!(!antt.contains("text, tt,"));
        // Must preserve 2-space indentation inside Exported record and compile_all.
        assert!(antt.contains("pub record Exported : Type 0 where\n  pub failures : List Failure\n  pub names : List (Id × Text)\n  pub definitions : List Definition\n"));
        assert!(antt.contains("compile_all acc [] = record {\n  failures = [];\n"));
        assert!(antt.contains("  | Outcome.accepted (next, _) ↦ compile_all next rest\n"));
        assert!(antt.contains("abbrev result : Exported"));
        assert!(antt.contains(r#"#[lang = \"drop\"]\npub trait Drop"#));
    }

    #[test]
    fn compiles_real_example_via_antt_driver_when_available() {
        let driver = AnttDriver::new();
        if !driver.antt_bin.is_file() {
            return;
        }
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let core_path = manifest_dir.join("../../examples/core.rt");
        let app_path = manifest_dir.join("../../examples/showcase.rt");
        let out = driver
            .compile_files(&core_path, &app_path)
            .expect("AnttDriver::compile_files should compile showcase.rt cleanly");
        assert!(out.program.function_by_name("main").is_some());
        assert!(!out.raw_mir.is_empty());
    }
}
