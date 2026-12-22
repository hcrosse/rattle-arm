# rattle-arm

Compiles [Rattle](https://github.com/anthropics/rattle) (`.rt`) programs to native ARM64 executables (macOS Mach-O with built-in ad-hoc SHA-256 signing, and static Linux ELF64) with zero external Rust dependencies, plus a standalone AnTT-checked AArch64 ISA/compiler proof (`arm64-model/`).

**Live demo:** [rattle-arm.crosse.dev](https://rattle-arm.crosse.dev) — runs the compiled static `linux-arm64` ELF64 workbench binary natively on AWS Lambda Graviton2.

Uses Anthropic's `antt` + `RattleReference` frontend from [anthropics/rattle](https://github.com/anthropics/rattle), and adapts the `antt nf` → Rattle MIR extraction pattern and interactive workbench endpoints from [southpolesteve/rattle-workers](https://github.com/southpolesteve/rattle-workers).

## Prerequisites

- Rust (`cargo` / `rustc`, edition 2024)
- Sibling checkout of [anthropics/rattle](https://github.com/anthropics/rattle) at `../rattle` (or `RATTLE_REPO=/path/to/rattle`) with `antt` built:
  ```sh
  git clone --depth 1 https://github.com/anthropics/rattle.git ../rattle
  (cd ../rattle/antt && cargo build --release -p antt --config profile.release.lto=false --config profile.release.codegen-units=16)
  ```
- Optional: Docker (`--platform linux/arm64`) to run `linux-arm64` binaries on macOS.

## Usage

```sh
# Launch the interactive local workbench (http://127.0.0.1:8787/)
cargo run -p rattle-arm-cli -- demo

# Compile and run an example natively (darwin-arm64 or linux-arm64)
cargo run -p rattle-arm-cli -- run examples/showcase.rt --target darwin-arm64

# Build a standalone executable and emit ARM64 assembly
cargo run -p rattle-arm-cli -- build examples/showcase.rt -o /tmp/showcase --target darwin-arm64 --emit-asm /tmp/showcase.s

# Check the formal AnTT AArch64 model (0 axioms, 0 holes)
cargo run -p rattle-arm-cli -- verify arm64-model

# Run the full Rust test suite
cargo test --workspace
```

## Layout

- `crates/` — zero-dependency Rust workspace (`rattle-arm-isa`, `rattle-arm-bin`, `rattle-arm-mir`, `rattle-arm-codegen`, `rattle-arm-cli`).
- `examples/` — Rattle programs (`core.rt`, `showcase.rt`, `workbench.rt`).
- `arm64-model/` — standalone AnTT formal AArch64 ISA, small-step machine, and structured-IR compiler proof.

## Scope

- **Rust compiler (`crates/`):** Unverified MIR → AArch64 codegen validated via byte-for-byte `/usr/bin/as -arch arm64` instruction oracles, `codesign -v --strict`, and native macOS/Linux ARM64 execution.
- **Formal model (`arm64-model/`):** Independent AnTT-checked proof (`0` axioms, `0` holes) proving `decode (encode i) ≡ some i`, 32-bit word encodability, and end-to-end refinement (`IsCompiledFrom`) for its modeled structured IR against a small-step AArch64 + Linux `svc #0` machine; it does not verify the separate Rust backend.

## License

Apache-2.0
