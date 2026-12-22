//! Comprehensive end-to-end codegen and native execution tests for `rattle-arm-codegen`.

use std::collections::HashMap;
use std::process::Command;

use rattle_arm_bin::TargetOs;
use rattle_arm_codegen::{compile_mir_str, compile_program, CompileOptions};
use rattle_arm_mir::*;

const SHOWCASE_MIR_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/showcase.mir.txt"
);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run_darwin_binary(exe: &[u8], tag: &str) -> (i32, String) {
    let dir = TempDirGuard::create(&format!("rattle-e2e-darwin-{tag}")).expect("create temp dir");
    let path = dir.path().join("bin");
    std::fs::write(&path, exe).expect("write mach-o");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod +x");
    }
    let out = Command::new(&path).output().expect("execute mach-o");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

fn docker_arm64_available() -> bool {
    Command::new("docker")
        .args(["info", "--format", "{{.Architecture}}"])
        .output()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "aarch64")
}

fn run_linux_docker_binary(exe: &[u8], tag: &str) -> (i32, String) {
    let dir = TempDirGuard::create(&format!("rattle-e2e-linux-{tag}")).expect("create temp dir");
    let path = dir.path().join("bin");
    std::fs::write(&path, exe).expect("write elf");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod +x");
    }
    let mount = format!("{}:/work", dir.path().display());
    let out = Command::new("docker")
        .args([
            "run",
            "--rm",
            "--platform",
            "linux/arm64",
            "-v",
            &mount,
            "debian:bookworm-slim",
            "/work/bin",
        ])
        .output()
        .expect("execute linux elf in docker");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

fn make_fn(
    id: u64,
    name: &str,
    params: Vec<Ty>,
    result: Ty,
    locals: Vec<Ty>,
    body: Vec<Stmt>,
) -> MirFunction {
    MirFunction {
        id,
        name: name.to_string(),
        generics: Generics::default(),
        params,
        result,
        locals,
        body,
    }
}

#[test]
fn showcase_runs_identically_on_darwin_and_linux_arm64() {
    let mir = std::fs::read_to_string(SHOWCASE_MIR_PATH).expect("read showcase.mir.txt");

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let darwin = compile_mir_str(&mir, &CompileOptions::for_target(TargetOs::DarwinArm64))
            .expect("compile darwin");
        let (code, stdout) = run_darwin_binary(&darwin.executable, "showcase");
        assert_eq!(code, 0);
        assert_eq!(stdout, "3628800\n12089\n");
    }

    if docker_arm64_available() {
        let linux = compile_mir_str(&mir, &CompileOptions::for_target(TargetOs::LinuxArm64))
            .expect("compile linux");
        let (code, stdout) = run_linux_docker_binary(&linux.executable, "showcase");
        assert_eq!(code, 0);
        assert_eq!(stdout, "3628800\n12089\n");
    }
}

#[test]
fn statics_rodata_and_mutable_data_relocations() {
    // static MSG: [u8; 6] = b"hello\n" (rodata)
    // static mut COUNTER: u64 = 40 (data)
    // main(): write(1, &MSG, 6); *COUNTER += 2; return *COUNTER as i32 (42)
    let msg_bytes = b"hello\n";
    let msg_fields: Vec<Constant> = msg_bytes
        .iter()
        .map(|&b| Constant::Scalar {
            ty: Ty::Int(IntTy::U8),
            bits: b as u128,
        })
        .collect();

    let statics = vec![
        MirStatic {
            id: 100,
            name: Some("MSG".into()),
            terms: Vec::new(),
            ty: Ty::Array(Box::new(Ty::Int(IntTy::U8)), 6),
            initial: Constant::Aggregate {
                ty: Ty::Array(Box::new(Ty::Int(IntTy::U8)), 6),
                variant: 0,
                fields: msg_fields,
            },
            writable: false,
        },
        MirStatic {
            id: 101,
            name: Some("COUNTER".into()),
            terms: Vec::new(),
            ty: Ty::Int(IntTy::U64),
            initial: Constant::Scalar {
                ty: Ty::Int(IntTy::U64),
                bits: 40,
            },
            writable: true,
        },
    ];

    let main_fn = make_fn(
        1,
        "main",
        vec![],
        Ty::Int(IntTy::I32),
        vec![
            Ty::RawPointer,      // 0: &MSG
            Ty::Isize,           // 1: sys_write res
            Ty::RawPointer,      // 2: &COUNTER
            Ty::Int(IntTy::U64), // 3: old counter
            Ty::Int(IntTy::U64), // 4: new counter
            Ty::Int(IntTy::U64), // 5: reloaded counter
            Ty::Int(IntTy::I32), // 6: exit code
        ],
        vec![
            Stmt::Assign {
                local: 0,
                rvalue: Rvalue::StaticPointer(100),
            },
            Stmt::Assign {
                local: 1,
                rvalue: Rvalue::Intrinsic {
                    intrinsic: Intrinsic::SystemCall("write".into()),
                    args: vec![
                        Operand::Constant {
                            ty: Ty::Int(IntTy::U32),
                            bits: 1,
                        },
                        Operand::Copy(0),
                        Operand::Constant {
                            ty: Ty::Usize,
                            bits: 6,
                        },
                    ],
                },
            },
            Stmt::Assign {
                local: 2,
                rvalue: Rvalue::StaticPointer(101),
            },
            Stmt::Assign {
                local: 3,
                rvalue: Rvalue::Load(Place::Deref {
                    pointer: Operand::Copy(2),
                    ty: Ty::Int(IntTy::U64),
                }),
            },
            Stmt::Assign {
                local: 4,
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Add(Mode::Strict),
                    ty: Ty::Int(IntTy::U64),
                    left: Operand::Copy(3),
                    right: Operand::Constant {
                        ty: Ty::Int(IntTy::U64),
                        bits: 2,
                    },
                },
            },
            Stmt::Store {
                place: Place::Deref {
                    pointer: Operand::Copy(2),
                    ty: Ty::Int(IntTy::U64),
                },
                value: Operand::Copy(4),
            },
            Stmt::Assign {
                local: 5,
                rvalue: Rvalue::Load(Place::Deref {
                    pointer: Operand::Copy(2),
                    ty: Ty::Int(IntTy::U64),
                }),
            },
            Stmt::Assign {
                local: 6,
                rvalue: Rvalue::TruncatingCast {
                    from: Ty::Int(IntTy::U64),
                    to: Ty::Int(IntTy::I32),
                    operand: Operand::Copy(5),
                },
            },
            Stmt::Return(Operand::Copy(6)),
        ],
    );

    let program = MirProgram {
        types: HashMap::new(),
        functions: vec![main_fn],
        statics,
        impls: Vec::new(),
        thread_locals: Vec::new(),
        names: HashMap::new(),
    };

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let art = compile_program(&program, &CompileOptions::for_target(TargetOs::DarwinArm64))
            .expect("compile darwin statics");
        assert_eq!(art.rodata, b"hello\n");
        assert_eq!(art.data, 40u64.to_le_bytes());
        let (code, stdout) = run_darwin_binary(&art.executable, "statics");
        assert_eq!(stdout, "hello\n");
        assert_eq!(code, 42);
    }

    if docker_arm64_available() {
        let art = compile_program(&program, &CompileOptions::for_target(TargetOs::LinuxArm64))
            .expect("compile linux statics");
        let (code, stdout) = run_linux_docker_binary(&art.executable, "statics");
        assert_eq!(stdout, "hello\n");
        assert_eq!(code, 42);
    }
}

#[test]
fn unary_bitops_floats_nan_bulk_indirect_call_and_large_frame() {
    // Helper function taking 10 u64 params (tests >8 GP args spilling to stack)
    // sum10(a0..a9) -> a0 + ... + a9
    let mut sum_stmts = Vec::new();
    // local 10 = acc
    sum_stmts.push(Stmt::Assign {
        local: 10,
        rvalue: Rvalue::Operand(Operand::Copy(0)),
    });
    for i in 1..10u64 {
        sum_stmts.push(Stmt::Assign {
            local: 10,
            rvalue: Rvalue::Binary {
                op: BinaryOp::Add(Mode::Wrapping),
                ty: Ty::Int(IntTy::U64),
                left: Operand::Copy(10),
                right: Operand::Copy(i),
            },
        });
    }
    sum_stmts.push(Stmt::Return(Operand::Copy(10)));
    let sum10_fn = make_fn(
        2,
        "sum10",
        vec![Ty::Int(IntTy::U64); 10],
        Ty::Int(IntTy::U64),
        vec![Ty::Int(IntTy::U64)],
        sum_stmts,
    );

    // main exercises:
    // - large frame (> 4096 bytes via [u8; 5000] local!)
    // - clz(0x0010_0000u32) == 11
    // - ctz(0x0010_0000u32) == 20
    // - popcount(0xF0F0_0F0Fu32) == 16
    // - swap_bytes(0x1234_5678u32) == 0x7856_3412
    // - NaN < 1.0 == false, NaN != NaN == true, is_nan(NaN) == true
    // - indirect call to sum10(1..=10) == 55
    // - bulk FillBytes + CopyBytes + CompareBytes
    // returns 0 on all pass, or nonzero code on failure
    let nan_bits = f64::NAN.to_bits() as u128;
    let one_bits = 1.0f64.to_bits() as u128;

    let mut body = Vec::new();
    // Helper closure to assert local_bool == true or return err_code
    let check_eq =
        |body: &mut Vec<Stmt>, lhs: Operand, rhs: Operand, ty: Ty, tmp_bool: u64, err: u128| {
            body.push(Stmt::Assign {
                local: tmp_bool,
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Eq,
                    ty,
                    left: lhs,
                    right: rhs,
                },
            });
            body.push(Stmt::Cond {
                cond: Operand::Copy(tmp_bool),
                then_body: vec![],
                else_body: vec![Stmt::Return(Operand::Constant {
                    ty: Ty::Int(IntTy::I32),
                    bits: err,
                })],
            });
        };

    // 1. clz(0x0010_0000u32) == 11
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::Unary {
            op: UnaryOp::LeadingZeros,
            ty: Ty::Int(IntTy::U32),
            operand: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 0x0010_0000,
            },
        },
    });
    check_eq(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: 11,
        },
        Ty::Int(IntTy::U32),
        2,
        1,
    );

    // 2. ctz(0x0010_0000u32) == 20
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::Unary {
            op: UnaryOp::TrailingZeros,
            ty: Ty::Int(IntTy::U32),
            operand: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 0x0010_0000,
            },
        },
    });
    check_eq(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: 20,
        },
        Ty::Int(IntTy::U32),
        2,
        2,
    );

    // 3. popcount(0xF0F0_0F0Fu32) == 16
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::Unary {
            op: UnaryOp::CountOnes,
            ty: Ty::Int(IntTy::U32),
            operand: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 0xF0F0_0F0F,
            },
        },
    });
    check_eq(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: 16,
        },
        Ty::Int(IntTy::U32),
        2,
        3,
    );

    // 4. swap_bytes(0x1234_5678u32) == 0x7856_3412
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::Unary {
            op: UnaryOp::SwapBytes,
            ty: Ty::Int(IntTy::U32),
            operand: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 0x1234_5678,
            },
        },
    });
    check_eq(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: 0x7856_3412,
        },
        Ty::Int(IntTy::U32),
        2,
        4,
    );

    // 5. NaN < 1.0 == false
    body.push(Stmt::Assign {
        local: 2,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Lt,
            ty: Ty::Float(FloatFormat::F64),
            left: Operand::Constant {
                ty: Ty::Float(FloatFormat::F64),
                bits: nan_bits,
            },
            right: Operand::Constant {
                ty: Ty::Float(FloatFormat::F64),
                bits: one_bits,
            },
        },
    });
    check_eq(
        &mut body,
        Operand::Copy(2),
        Operand::Constant {
            ty: Ty::Bool,
            bits: 0,
        },
        Ty::Bool,
        3,
        5,
    );

    // 6. is_nan(NaN) == true
    body.push(Stmt::Assign {
        local: 2,
        rvalue: Rvalue::Unary {
            op: UnaryOp::IsNan,
            ty: Ty::Float(FloatFormat::F64),
            operand: Operand::Constant {
                ty: Ty::Float(FloatFormat::F64),
                bits: nan_bits,
            },
        },
    });
    check_eq(
        &mut body,
        Operand::Copy(2),
        Operand::Constant {
            ty: Ty::Bool,
            bits: 1,
        },
        Ty::Bool,
        3,
        6,
    );

    // 7. Indirect call to sum10(1..=10) == 55
    body.push(Stmt::Assign {
        local: 4,
        rvalue: Rvalue::FunctionPointer(FunctionRef::Function {
            id: 2,
            args: vec![],
        }),
    });
    let sum_args: Vec<Operand> = (1..=10u128)
        .map(|n| Operand::Constant {
            ty: Ty::Int(IntTy::U64),
            bits: n,
        })
        .collect();
    body.push(Stmt::Call {
        dst: 5,
        func: FunctionRef::Indirect(Operand::Copy(4)),
        args: sum_args,
    });
    check_eq(
        &mut body,
        Operand::Copy(5),
        Operand::Constant {
            ty: Ty::Int(IntTy::U64),
            bits: 55,
        },
        Ty::Int(IntTy::U64),
        2,
        7,
    );

    // 8. Bulk fill + copy + compare using WithStorage
    body.push(Stmt::WithStorage {
        local: 6,
        ty: Ty::Array(Box::new(Ty::Int(IntTy::U8)), 16),
        body: vec![Stmt::WithStorage {
            local: 7,
            ty: Ty::Array(Box::new(Ty::Int(IntTy::U8)), 16),
            body: vec![
                Stmt::Bulk {
                    dst: 8,
                    op: BulkOp::FillBytes,
                    args: vec![
                        Operand::Copy(6),
                        Operand::Constant {
                            ty: Ty::Int(IntTy::U8),
                            bits: 0xAB,
                        },
                        Operand::Constant {
                            ty: Ty::Usize,
                            bits: 16,
                        },
                    ],
                },
                Stmt::Bulk {
                    dst: 8,
                    op: BulkOp::CopyBytes,
                    args: vec![
                        Operand::Copy(7),
                        Operand::Copy(6),
                        Operand::Constant {
                            ty: Ty::Usize,
                            bits: 16,
                        },
                    ],
                },
                Stmt::Bulk {
                    dst: 9,
                    op: BulkOp::CompareBytes,
                    args: vec![
                        Operand::Copy(6),
                        Operand::Copy(7),
                        Operand::Constant {
                            ty: Ty::Usize,
                            bits: 16,
                        },
                    ],
                },
            ],
        }],
    });
    check_eq(
        &mut body,
        Operand::Copy(9),
        Operand::Constant {
            ty: Ty::Int(IntTy::I8),
            bits: 0,
        },
        Ty::Int(IntTy::I8),
        2,
        8,
    );

    body.push(Stmt::Return(Operand::Constant {
        ty: Ty::Int(IntTy::I32),
        bits: 0,
    }));

    let main_fn = make_fn(
        1,
        "main",
        vec![],
        Ty::Int(IntTy::I32),
        vec![
            Ty::Array(Box::new(Ty::Int(IntTy::U8)), 5000), // 0: forces frame > 4096 bytes!
            Ty::Int(IntTy::U32),                           // 1
            Ty::Bool,                                      // 2
            Ty::Bool,                                      // 3
            Ty::RawPointer,                                // 4: fn ptr
            Ty::Int(IntTy::U64),                           // 5: sum10 result
            Ty::NonNull,                                   // 6: buf A
            Ty::NonNull,                                   // 7: buf B
            Ty::Unit,                                      // 8
            Ty::Int(IntTy::I8),                            // 9: memcmp result
        ],
        body,
    );

    let program = MirProgram {
        types: HashMap::new(),
        functions: vec![main_fn, sum10_fn],
        statics: Vec::new(),
        impls: Vec::new(),
        thread_locals: Vec::new(),
        names: HashMap::new(),
    };

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let art = compile_program(&program, &CompileOptions::for_target(TargetOs::DarwinArm64))
            .expect("compile darwin stress test");
        let (code, _) = run_darwin_binary(&art.executable, "stress");
        assert_eq!(code, 0);
    }

    if docker_arm64_available() {
        let art = compile_program(&program, &CompileOptions::for_target(TargetOs::LinuxArm64))
            .expect("compile linux stress test");
        let (code, _) = run_linux_docker_binary(&art.executable, "stress");
        assert_eq!(code, 0);
    }
}

fn run_on_available_targets(program: &MirProgram, tag: &str, expected_exit: i32) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let art = compile_program(program, &CompileOptions::for_target(TargetOs::DarwinArm64))
            .unwrap_or_else(|e| panic!("compile darwin {tag}: {e}"));
        let (code, stdout) = run_darwin_binary(&art.executable, tag);
        assert_eq!(
            code, expected_exit,
            "darwin {tag} failed (stdout={stdout:?})"
        );
    }

    if docker_arm64_available() {
        let art = compile_program(program, &CompileOptions::for_target(TargetOs::LinuxArm64))
            .unwrap_or_else(|e| panic!("compile linux {tag}: {e}"));
        let (code, stdout) = run_linux_docker_binary(&art.executable, tag);
        assert_eq!(
            code, expected_exit,
            "linux {tag} failed (stdout={stdout:?})"
        );
    }
}

fn assert_eq_or_return(
    body: &mut Vec<Stmt>,
    lhs: Operand,
    rhs: Operand,
    ty: Ty,
    tmp_bool: u64,
    err_code: u128,
) {
    body.push(Stmt::Assign {
        local: tmp_bool,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Eq,
            ty,
            left: lhs,
            right: rhs,
        },
    });
    body.push(Stmt::Cond {
        cond: Operand::Copy(tmp_bool),
        then_body: vec![],
        else_body: vec![Stmt::Return(Operand::Constant {
            ty: Ty::Int(IntTy::I32),
            bits: err_code,
        })],
    });
}

#[test]
fn regression_bitcount_dst_size_saturating_wide_fmod_and_fp_stack_args() {
    // Types:
    // 1: (i64, bool) for signed 64-bit OverflowingAdd / OverflowingSub
    // 2: (u64, u64) for 4-arg WideningMul
    let mut types = HashMap::new();
    types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("PairI64Bool".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Int(IntTy::I64), Ty::Bool]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );
    types.insert(
        2,
        TypeDef {
            id: 2,
            name: Some("PairU64U64".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Int(IntTy::U64), Ty::Int(IntTy::U64)]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );

    // Helper function taking 10 f64 parameters (spills params 8, 9 to stack; must NOT clobber v8!)
    let mut fp_sum_body = vec![Stmt::Assign {
        local: 10,
        rvalue: Rvalue::Operand(Operand::Copy(0)),
    }];
    for i in 1..10u64 {
        fp_sum_body.push(Stmt::Assign {
            local: 10,
            rvalue: Rvalue::Binary {
                op: BinaryOp::Add(Mode::Strict),
                ty: Ty::Float(FloatFormat::F64),
                left: Operand::Copy(10),
                right: Operand::Copy(i),
            },
        });
    }
    fp_sum_body.push(Stmt::Return(Operand::Copy(10)));
    let sum10_f64 = make_fn(
        2,
        "sum10_f64",
        vec![Ty::Float(FloatFormat::F64); 10],
        Ty::Float(FloatFormat::F64),
        vec![Ty::Float(FloatFormat::F64)],
        fp_sum_body,
    );

    // Locals in main:
    // 0: u32 (bitcount result; pre-poisoned with 0xDEAD_BEEF to catch 1-byte/2-byte partial stores!)
    // 1: u32 (canary immediately adjacent to local 0 with 0 padding to catch 8-byte overflow!)
    // 2: bool (temp)
    // 3: u32 (saturating u32 result)
    // 4: i32 (saturating i32 result)
    // 5: i8 (saturating i8 result)
    // 6: Named(1) ((i64, bool))
    // 7: i64
    // 8: bool
    // 9: Named(2) ((u64, u64))
    // 10: u64
    // 11: u64
    // 12: f64
    // 13: f32
    let mut body = Vec::new();

    // Set canary local 1 = 0x1122_3344 (immediately adjacent to local 0 with no padding!)
    let canary: u128 = 0x1122_3344;
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::Operand(Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: canary,
        }),
    });

    // 1. LeadingZeros / TrailingZeros / CountOnes for u8, u16, u64 into u32 dst
    for (err_base, (op, src_ty, src_bits, want)) in [
        (UnaryOp::LeadingZeros, Ty::Int(IntTy::U8), 0x0Fu128, 4u128),
        (UnaryOp::TrailingZeros, Ty::Int(IntTy::U8), 0x40u128, 6u128),
        (UnaryOp::CountOnes, Ty::Int(IntTy::U8), 0xABu128, 5u128),
        (
            UnaryOp::LeadingZeros,
            Ty::Int(IntTy::U16),
            0x0080u128,
            8u128,
        ),
        (
            UnaryOp::TrailingZeros,
            Ty::Int(IntTy::U16),
            0x0800u128,
            11u128,
        ),
        (UnaryOp::CountOnes, Ty::Int(IntTy::U16), 0xF00Fu128, 8u128),
        (
            UnaryOp::LeadingZeros,
            Ty::Int(IntTy::U64),
            0x0001_0000_0000_0000u128,
            15u128,
        ),
        (
            UnaryOp::TrailingZeros,
            Ty::Int(IntTy::U64),
            0x0001_0000_0000_0000u128,
            48u128,
        ),
        (
            UnaryOp::CountOnes,
            Ty::Int(IntTy::U64),
            0xFFFF_0000_FFFF_0000u128,
            32u128,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        // Pre-poison u32 dst with 0xDEAD_BEEF so a partial 1/2-byte store leaves garbage!
        body.push(Stmt::Assign {
            local: 0,
            rvalue: Rvalue::Operand(Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 0xDEAD_BEEF,
            }),
        });
        body.push(Stmt::Assign {
            local: 0,
            rvalue: Rvalue::Unary {
                op,
                ty: src_ty.clone(),
                operand: Operand::Constant {
                    ty: src_ty,
                    bits: src_bits,
                },
            },
        });
        assert_eq_or_return(
            &mut body,
            Operand::Copy(0),
            Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: want,
            },
            Ty::Int(IntTy::U32),
            2,
            (10 + err_base) as u128,
        );
    }
    // Verify canary was NOT corrupted by u64 bitcount stores!
    assert_eq_or_return(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: canary,
        },
        Ty::Int(IntTy::U32),
        2,
        29,
    );

    // 2. Saturating u32::MAX * u32::MAX == u32::MAX, u32::MAX + 1 == u32::MAX, 0u32 - 1 == 0
    body.push(Stmt::Assign {
        local: 3,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Mul(Mode::Saturating),
            ty: Ty::Int(IntTy::U32),
            left: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: u32::MAX as u128,
            },
            right: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: u32::MAX as u128,
            },
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(3),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: u32::MAX as u128,
        },
        Ty::Int(IntTy::U32),
        2,
        30,
    );

    body.push(Stmt::Assign {
        local: 3,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Sub(Mode::Saturating),
            ty: Ty::Int(IntTy::U32),
            left: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 5,
            },
            right: Operand::Constant {
                ty: Ty::Int(IntTy::U32),
                bits: 100,
            },
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(3),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: 0,
        },
        Ty::Int(IntTy::U32),
        2,
        31,
    );

    // Signed saturating i32::MIN / -1 == i32::MAX
    body.push(Stmt::Assign {
        local: 4,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Div(Mode::Saturating),
            ty: Ty::Int(IntTy::I32),
            left: Operand::Constant {
                ty: Ty::Int(IntTy::I32),
                bits: (i32::MIN as u32) as u128,
            },
            right: Operand::Constant {
                ty: Ty::Int(IntTy::I32),
                bits: (-1i32 as u32) as u128,
            },
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(4),
        Operand::Constant {
            ty: Ty::Int(IntTy::I32),
            bits: i32::MAX as u128,
        },
        Ty::Int(IntTy::I32),
        2,
        32,
    );

    // Signed saturating i8::MIN / -1 == i8::MAX
    body.push(Stmt::Assign {
        local: 5,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Div(Mode::Saturating),
            ty: Ty::Int(IntTy::I8),
            left: Operand::Constant {
                ty: Ty::Int(IntTy::I8),
                bits: (i8::MIN as u8) as u128,
            },
            right: Operand::Constant {
                ty: Ty::Int(IntTy::I8),
                bits: (-1i8 as u8) as u128,
            },
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(5),
        Operand::Constant {
            ty: Ty::Int(IntTy::I8),
            bits: i8::MAX as u128,
        },
        Ty::Int(IntTy::I8),
        2,
        33,
    );

    // 3. 64-bit signed OverflowingAdd cancelling overflow: i64::MIN + (-1) + 1 -> (i64::MIN, false)
    body.push(Stmt::Assign {
        local: 6,
        rvalue: Rvalue::Intrinsic {
            intrinsic: Intrinsic::Wide {
                op: WideOp::OverflowingAdd,
                pair: Ty::Named(1),
            },
            args: vec![
                Operand::Constant {
                    ty: Ty::Int(IntTy::I64),
                    bits: (i64::MIN as u64) as u128,
                },
                Operand::Constant {
                    ty: Ty::Int(IntTy::I64),
                    bits: (-1i64 as u64) as u128,
                },
                Operand::Constant {
                    ty: Ty::Bool,
                    bits: 1,
                },
            ],
        },
    });
    body.push(Stmt::Assign {
        local: 7,
        rvalue: Rvalue::Extract {
            operand: Operand::Copy(6),
            variant: 0,
            index: 0,
        },
    });
    body.push(Stmt::Assign {
        local: 8,
        rvalue: Rvalue::Extract {
            operand: Operand::Copy(6),
            variant: 0,
            index: 1,
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(7),
        Operand::Constant {
            ty: Ty::Int(IntTy::I64),
            bits: (i64::MIN as u64) as u128,
        },
        Ty::Int(IntTy::I64),
        2,
        40,
    );
    assert_eq_or_return(
        &mut body,
        Operand::Copy(8),
        Operand::Constant {
            ty: Ty::Bool,
            bits: 0,
        },
        Ty::Bool,
        2,
        41,
    );

    // 64-bit signed OverflowingSub cancelling overflow: i64::MAX - (-1) - 1 -> (i64::MAX, false)
    body.push(Stmt::Assign {
        local: 6,
        rvalue: Rvalue::Intrinsic {
            intrinsic: Intrinsic::Wide {
                op: WideOp::OverflowingSub,
                pair: Ty::Named(1),
            },
            args: vec![
                Operand::Constant {
                    ty: Ty::Int(IntTy::I64),
                    bits: i64::MAX as u128,
                },
                Operand::Constant {
                    ty: Ty::Int(IntTy::I64),
                    bits: (-1i64 as u64) as u128,
                },
                Operand::Constant {
                    ty: Ty::Bool,
                    bits: 1,
                },
            ],
        },
    });
    body.push(Stmt::Assign {
        local: 7,
        rvalue: Rvalue::Extract {
            operand: Operand::Copy(6),
            variant: 0,
            index: 0,
        },
    });
    body.push(Stmt::Assign {
        local: 8,
        rvalue: Rvalue::Extract {
            operand: Operand::Copy(6),
            variant: 0,
            index: 1,
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(7),
        Operand::Constant {
            ty: Ty::Int(IntTy::I64),
            bits: i64::MAX as u128,
        },
        Ty::Int(IntTy::I64),
        2,
        42,
    );
    assert_eq_or_return(
        &mut body,
        Operand::Copy(8),
        Operand::Constant {
            ty: Ty::Bool,
            bits: 0,
        },
        Ty::Bool,
        2,
        43,
    );

    // 4-arg WideningMul: u64::MAX * u64::MAX + u64::MAX + u64::MAX == (u64::MAX, u64::MAX)
    body.push(Stmt::Assign {
        local: 9,
        rvalue: Rvalue::Intrinsic {
            intrinsic: Intrinsic::Wide {
                op: WideOp::WideningMul,
                pair: Ty::Named(2),
            },
            args: vec![
                Operand::Constant {
                    ty: Ty::Int(IntTy::U64),
                    bits: u64::MAX as u128,
                },
                Operand::Constant {
                    ty: Ty::Int(IntTy::U64),
                    bits: u64::MAX as u128,
                },
                Operand::Constant {
                    ty: Ty::Int(IntTy::U64),
                    bits: u64::MAX as u128,
                },
                Operand::Constant {
                    ty: Ty::Int(IntTy::U64),
                    bits: u64::MAX as u128,
                },
            ],
        },
    });
    body.push(Stmt::Assign {
        local: 10,
        rvalue: Rvalue::Extract {
            operand: Operand::Copy(9),
            variant: 0,
            index: 0,
        },
    });
    body.push(Stmt::Assign {
        local: 11,
        rvalue: Rvalue::Extract {
            operand: Operand::Copy(9),
            variant: 0,
            index: 1,
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(10),
        Operand::Constant {
            ty: Ty::Int(IntTy::U64),
            bits: u64::MAX as u128,
        },
        Ty::Int(IntTy::U64),
        2,
        44,
    );
    assert_eq_or_return(
        &mut body,
        Operand::Copy(11),
        Operand::Constant {
            ty: Ty::Int(IntTy::U64),
            bits: u64::MAX as u128,
        },
        Ty::Int(IntTy::U64),
        2,
        45,
    );

    // 4. Exact f64 Rem: 1.0 % +Inf == 1.0, 1e20 % 3.0 == 1.0, -1e20 % 3.0 == -1.0, 1.0 % 0.0 is NaN
    for (err, (a, b, want)) in [
        (1.0f64, f64::INFINITY, 1.0f64),
        (1e20f64, 3.0f64, 1.0f64),
        (-1e20f64, 3.0f64, -1.0f64),
        (f64::from_bits(5), f64::from_bits(3), f64::from_bits(2)),
    ]
    .into_iter()
    .enumerate()
    {
        body.push(Stmt::Assign {
            local: 12,
            rvalue: Rvalue::Binary {
                op: BinaryOp::Rem(Mode::Strict),
                ty: Ty::Float(FloatFormat::F64),
                left: Operand::Constant {
                    ty: Ty::Float(FloatFormat::F64),
                    bits: a.to_bits() as u128,
                },
                right: Operand::Constant {
                    ty: Ty::Float(FloatFormat::F64),
                    bits: b.to_bits() as u128,
                },
            },
        });
        assert_eq_or_return(
            &mut body,
            Operand::Copy(12),
            Operand::Constant {
                ty: Ty::Float(FloatFormat::F64),
                bits: want.to_bits() as u128,
            },
            Ty::Float(FloatFormat::F64),
            2,
            (50 + err) as u128,
        );
    }
    // 1.0 % 0.0 -> NaN
    body.push(Stmt::Assign {
        local: 12,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Rem(Mode::Strict),
            ty: Ty::Float(FloatFormat::F64),
            left: Operand::Constant {
                ty: Ty::Float(FloatFormat::F64),
                bits: 1.0f64.to_bits() as u128,
            },
            right: Operand::Constant {
                ty: Ty::Float(FloatFormat::F64),
                bits: 0.0f64.to_bits() as u128,
            },
        },
    });
    body.push(Stmt::Assign {
        local: 8,
        rvalue: Rvalue::Unary {
            op: UnaryOp::IsNan,
            ty: Ty::Float(FloatFormat::F64),
            operand: Operand::Copy(12),
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(8),
        Operand::Constant {
            ty: Ty::Bool,
            bits: 1,
        },
        Ty::Bool,
        2,
        55,
    );
    // f32 Rem: 1.0f32 % +Inf == 1.0f32
    body.push(Stmt::Assign {
        local: 13,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Rem(Mode::Strict),
            ty: Ty::Float(FloatFormat::F32),
            left: Operand::Constant {
                ty: Ty::Float(FloatFormat::F32),
                bits: 1.0f32.to_bits() as u128,
            },
            right: Operand::Constant {
                ty: Ty::Float(FloatFormat::F32),
                bits: f32::INFINITY.to_bits() as u128,
            },
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(13),
        Operand::Constant {
            ty: Ty::Float(FloatFormat::F32),
            bits: 1.0f32.to_bits() as u128,
        },
        Ty::Float(FloatFormat::F32),
        2,
        56,
    );

    // 5. >8 FP args: sum10_f64(1.0..=10.0) == 55.0
    let fp_args: Vec<Operand> = (1..=10)
        .map(|n| Operand::Constant {
            ty: Ty::Float(FloatFormat::F64),
            bits: (n as f64).to_bits() as u128,
        })
        .collect();
    body.push(Stmt::Call {
        dst: 12,
        func: FunctionRef::Function {
            id: 2,
            args: vec![],
        },
        args: fp_args,
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(12),
        Operand::Constant {
            ty: Ty::Float(FloatFormat::F64),
            bits: 55.0f64.to_bits() as u128,
        },
        Ty::Float(FloatFormat::F64),
        2,
        60,
    );

    body.push(Stmt::Return(Operand::Constant {
        ty: Ty::Int(IntTy::I32),
        bits: 0,
    }));

    let main_fn = make_fn(
        1,
        "main",
        vec![],
        Ty::Int(IntTy::I32),
        vec![
            Ty::Int(IntTy::U32),         // 0
            Ty::Int(IntTy::U32),         // 1 (adjacent canary, 0 padding)
            Ty::Bool,                    // 2
            Ty::Int(IntTy::U32),         // 3
            Ty::Int(IntTy::I32),         // 4
            Ty::Int(IntTy::I8),          // 5
            Ty::Named(1),                // 6
            Ty::Int(IntTy::I64),         // 7
            Ty::Bool,                    // 8
            Ty::Named(2),                // 9
            Ty::Int(IntTy::U64),         // 10
            Ty::Int(IntTy::U64),         // 11
            Ty::Float(FloatFormat::F64), // 12
            Ty::Float(FloatFormat::F32), // 13
        ],
        body,
    );

    let program = MirProgram {
        types,
        functions: vec![main_fn, sum10_f64],
        statics: Vec::new(),
        impls: Vec::new(),
        thread_locals: Vec::new(),
        names: HashMap::new(),
    };

    // Verify emitted assembly NEVER touches callee-saved v8 (d8/s8).
    let art = compile_program(&program, &CompileOptions::for_target(TargetOs::DarwinArm64))
        .expect("compile regressions");
    assert!(
        !art.asm_text.contains("d8") && !art.asm_text.contains("s8"),
        "emitted asm touched callee-saved v8:\n{}",
        art.asm_text
    );
    assert!(
        art.asm_text.contains("d16"),
        "expected caller-saved d16 for FP stack arg spill"
    );

    run_on_available_targets(&program, "regressions", 0);
}

#[test]
fn regression_indirect_entry_return_and_variant_dst_size() {
    // Type 1: struct Pair { a: u64, b: u64 } (Indirect return from main!)
    // Type 2: enum E { A, B } with VariantOf stored into a u8 local (1-byte dst_size)
    let mut types = HashMap::new();
    types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("Pair".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Int(IntTy::U64), Ty::Int(IntTy::U64)]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );
    types.insert(
        2,
        TypeDef {
            id: 2,
            name: Some("E".into()),
            generics: Generics::default(),
            variants: vec![vec![], vec![]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );

    let main_fn = make_fn(
        1,
        "main",
        vec![],
        Ty::Named(1),
        vec![
            Ty::Named(2),       // 0: enum E (1 byte)
            Ty::Int(IntTy::U8), // 1: 1-byte variant tag dst
            Ty::Int(IntTy::U8), // 2: adjacent 1-byte canary (0 padding!)
            Ty::Bool,           // 3: check temp
            Ty::Named(1),       // 4: return value
        ],
        vec![
            Stmt::Assign {
                local: 2,
                rvalue: Rvalue::Operand(Operand::Constant {
                    ty: Ty::Int(IntTy::U8),
                    bits: 0xAB,
                }),
            },
            Stmt::Assign {
                local: 0,
                rvalue: Rvalue::Construct {
                    ty: Ty::Named(2),
                    variant: 1,
                    fields: vec![],
                },
            },
            Stmt::Assign {
                local: 1,
                rvalue: Rvalue::VariantOf(Operand::Copy(0)),
            },
            // Fail explicitly (Abort) if variant != 1 or adjacent canary != 0xAB.
            Stmt::Assign {
                local: 3,
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Ne,
                    ty: Ty::Int(IntTy::U8),
                    left: Operand::Copy(1),
                    right: Operand::Constant {
                        ty: Ty::Int(IntTy::U8),
                        bits: 1,
                    },
                },
            },
            Stmt::Cond {
                cond: Operand::Copy(3),
                then_body: vec![Stmt::Abort(AbortKind::UserAbort)],
                else_body: vec![],
            },
            Stmt::Assign {
                local: 3,
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Ne,
                    ty: Ty::Int(IntTy::U8),
                    left: Operand::Copy(2),
                    right: Operand::Constant {
                        ty: Ty::Int(IntTy::U8),
                        bits: 0xAB,
                    },
                },
            },
            Stmt::Cond {
                cond: Operand::Copy(3),
                then_body: vec![Stmt::Abort(AbortKind::UserAbort)],
                else_body: vec![],
            },
            Stmt::Assign {
                local: 4,
                rvalue: Rvalue::Construct {
                    ty: Ty::Named(1),
                    variant: 0,
                    fields: vec![
                        Operand::Constant {
                            ty: Ty::Int(IntTy::U64),
                            bits: 123,
                        },
                        Operand::Constant {
                            ty: Ty::Int(IntTy::U64),
                            bits: 456,
                        },
                    ],
                },
            },
            Stmt::Return(Operand::Copy(4)),
        ],
    );

    let program = MirProgram {
        types,
        functions: vec![main_fn],
        statics: Vec::new(),
        impls: Vec::new(),
        thread_locals: Vec::new(),
        names: HashMap::new(),
    };

    run_on_available_targets(&program, "indirect_entry", 0);
}

#[test]
fn regression_rejects_i128_overaligned_nonempty_witness_and_unresolved_method() {
    // 1. i128 binary op returns CodegenError::Unsupported instead of panicking.
    let i128_prog = MirProgram {
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Int(IntTy::I32),
            vec![Ty::Int(IntTy::I128)],
            vec![
                Stmt::Assign {
                    local: 0,
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Add(Mode::Wrapping),
                        ty: Ty::Int(IntTy::I128),
                        left: Operand::Constant {
                            ty: Ty::Int(IntTy::I128),
                            bits: 1,
                        },
                        right: Operand::Constant {
                            ty: Ty::Int(IntTy::I128),
                            bits: 2,
                        },
                    },
                },
                Stmt::Return(Operand::Constant {
                    ty: Ty::Int(IntTy::I32),
                    bits: 0,
                }),
            ],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&i128_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 2. Over-aligned (>16) stack local returns CodegenError::Unsupported.
    let mut overalign_types = HashMap::new();
    overalign_types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("Aligned32".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Int(IntTy::U64)]],
            repr: Repr {
                align: 32,
                ..Repr::default()
            },
            hides_niche: false,
        },
    );
    let overalign_prog = MirProgram {
        types: overalign_types,
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![Ty::Named(1)],
            vec![Stmt::Return(Operand::Constant {
                ty: Ty::Unit,
                bits: 0,
            })],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&overalign_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 3. Unresolved Method call returning Unit with arbitrary impl_id must NOT silently no-op.
    let mut unresolved_fn = make_fn(
        1,
        "main",
        vec![],
        Ty::Unit,
        vec![Ty::Unit],
        vec![
            Stmt::Call {
                dst: 0,
                func: FunctionRef::Method {
                    witness: GenericArg::Known(0),
                    trait_id: 99,
                    index: 0,
                    args: vec![],
                },
                args: vec![],
            },
            Stmt::Return(Operand::Copy(0)),
        ],
    );
    unresolved_fn.generics.terms.push(MirTerm::ImplTerm {
        impl_id: 0xDEAD_BEEF,
        arguments: vec![],
    });
    let unresolved_prog = MirProgram {
        functions: vec![unresolved_fn],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&unresolved_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 4. Non-empty WithWitness returns CodegenError::Unsupported.
    let witness_prog = MirProgram {
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![],
            vec![
                Stmt::WithWitness {
                    table: Operand::Constant {
                        ty: Ty::RawPointer,
                        bits: 0,
                    },
                    trait_id: 1,
                    terms: vec![MirTerm::ConstTerm(1)],
                    variables: vec![],
                    body: vec![],
                },
                Stmt::Return(Operand::Constant {
                    ty: Ty::Unit,
                    bits: 0,
                }),
            ],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&witness_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));
}

#[test]
fn regression_transmute_mismatch_and_malformed_mir_return_err() {
    // 1. Transmute with mismatched sizes returns CodegenError::Unsupported.
    let transmute_prog = MirProgram {
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Int(IntTy::I32),
            vec![Ty::Int(IntTy::U64)],
            vec![
                Stmt::Assign {
                    local: 0,
                    rvalue: Rvalue::Intrinsic {
                        intrinsic: Intrinsic::Transmute {
                            from: Ty::Int(IntTy::U32),
                            to: Ty::Int(IntTy::U64),
                        },
                        args: vec![Operand::Constant {
                            ty: Ty::Int(IntTy::U32),
                            bits: 42,
                        }],
                    },
                },
                Stmt::Return(Operand::Constant {
                    ty: Ty::Int(IntTy::I32),
                    bits: 0,
                }),
            ],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&transmute_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 2. Malformed Constant::Repeat (count exceeds static array size) returns Err instead of panicking.
    let repeat_prog = MirProgram {
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![],
            vec![Stmt::Return(Operand::Constant {
                ty: Ty::Unit,
                bits: 0,
            })],
        )],
        statics: vec![MirStatic {
            id: 1,
            name: Some("BAD_REPEAT".into()),
            terms: vec![],
            ty: Ty::Array(Box::new(Ty::Int(IntTy::U32)), 2),
            initial: Constant::Repeat {
                ty: Ty::Array(Box::new(Ty::Int(IntTy::U32)), 2),
                count: 10,
                element: Box::new(Constant::Scalar {
                    ty: Ty::Int(IntTy::U32),
                    bits: 7,
                }),
            },
            writable: false,
        }],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&repeat_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 3. OverflowingAdd on Bool returns Err instead of panicking in emit_check_overflow_sub64.
    let mut bool_wide_types = HashMap::new();
    bool_wide_types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("BoolPair".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Bool, Ty::Bool]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );
    let bool_wide_prog = MirProgram {
        types: bool_wide_types,
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![Ty::Named(1)],
            vec![
                Stmt::Assign {
                    local: 0,
                    rvalue: Rvalue::Intrinsic {
                        intrinsic: Intrinsic::Wide {
                            op: WideOp::OverflowingAdd,
                            pair: Ty::Named(1),
                        },
                        args: vec![
                            Operand::Constant {
                                ty: Ty::Bool,
                                bits: 1,
                            },
                            Operand::Constant {
                                ty: Ty::Bool,
                                bits: 1,
                            },
                        ],
                    },
                },
                Stmt::Return(Operand::Constant {
                    ty: Ty::Unit,
                    bits: 0,
                }),
            ],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&bool_wide_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 4. WideningMul with 3 arguments is rejected (only 2 or 4 allowed).
    let mut wide_types = HashMap::new();
    wide_types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("U64Pair".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Int(IntTy::U64), Ty::Int(IntTy::U64)]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );
    let widen3_prog = MirProgram {
        types: wide_types,
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![Ty::Named(1)],
            vec![
                Stmt::Assign {
                    local: 0,
                    rvalue: Rvalue::Intrinsic {
                        intrinsic: Intrinsic::Wide {
                            op: WideOp::WideningMul,
                            pair: Ty::Named(1),
                        },
                        args: vec![
                            Operand::Constant {
                                ty: Ty::Int(IntTy::U64),
                                bits: 2,
                            },
                            Operand::Constant {
                                ty: Ty::Int(IntTy::U64),
                                bits: 3,
                            },
                            Operand::Constant {
                                ty: Ty::Int(IntTy::U64),
                                bits: 4,
                            },
                        ],
                    },
                },
                Stmt::Return(Operand::Constant {
                    ty: Ty::Unit,
                    bits: 0,
                }),
            ],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&widen3_prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));
}

#[test]
fn regression_wide_mul_into_u8_local_returns_err() {
    // u64 WideningMul assigned to a u8 local must be rejected before emitting stores
    // so it cannot corrupt adjacent stack slots.
    let mut types = HashMap::new();
    types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("U64Pair".into()),
            generics: Generics::default(),
            variants: vec![vec![Ty::Int(IntTy::U64), Ty::Int(IntTy::U64)]],
            repr: Repr::default(),
            hides_niche: false,
        },
    );
    let prog = MirProgram {
        types,
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![Ty::Int(IntTy::U8)],
            vec![
                Stmt::Assign {
                    local: 0,
                    rvalue: Rvalue::Intrinsic {
                        intrinsic: Intrinsic::Wide {
                            op: WideOp::WideningMul,
                            pair: Ty::Named(1),
                        },
                        args: vec![
                            Operand::Constant {
                                ty: Ty::Int(IntTy::U64),
                                bits: 2,
                            },
                            Operand::Constant {
                                ty: Ty::Int(IntTy::U64),
                                bits: 3,
                            },
                        ],
                    },
                },
                Stmt::Return(Operand::Constant {
                    ty: Ty::Unit,
                    bits: 0,
                }),
            ],
        )],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));
}

#[test]
fn regression_wide_exact_rattle_typing_rejects_mismatches() {
    let make_wide_prog = |f0: Ty, f1: Ty, op: WideOp, args: Vec<Operand>| {
        let mut types = HashMap::new();
        types.insert(
            1,
            TypeDef {
                id: 1,
                name: Some("WidePair".into()),
                generics: Generics::default(),
                variants: vec![vec![f0, f1]],
                repr: Repr::default(),
                hides_niche: false,
            },
        );
        MirProgram {
            types,
            functions: vec![make_fn(
                1,
                "main",
                vec![],
                Ty::Unit,
                vec![Ty::Named(1)],
                vec![
                    Stmt::Assign {
                        local: 0,
                        rvalue: Rvalue::Intrinsic {
                            intrinsic: Intrinsic::Wide {
                                op,
                                pair: Ty::Named(1),
                            },
                            args,
                        },
                    },
                    Stmt::Return(Operand::Constant {
                        ty: Ty::Unit,
                        bits: 0,
                    }),
                ],
            )],
            ..MirProgram::default()
        }
    };

    // 1. Mixed signedness operands (i64 + u64) rejected.
    let mixed_args = make_wide_prog(
        Ty::Int(IntTy::I64),
        Ty::Bool,
        WideOp::OverflowingAdd,
        vec![
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 1,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::U64),
                bits: 2,
            },
        ],
    );
    assert!(matches!(
        compile_program(&mixed_args, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 2. Non-Bool carry (u8) in 3-arg OverflowingAdd rejected.
    let non_bool_carry = make_wide_prog(
        Ty::Int(IntTy::U64),
        Ty::Bool,
        WideOp::OverflowingAdd,
        vec![
            Operand::Constant {
                ty: Ty::Int(IntTy::U64),
                bits: 1,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::U64),
                bits: 2,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::U8),
                bits: 1,
            },
        ],
    );
    assert!(matches!(
        compile_program(&non_bool_carry, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 3. WideningMul on i64 with signed low half (i64, i64) instead of (u64, i64) rejected.
    let wrong_low_half = make_wide_prog(
        Ty::Int(IntTy::I64),
        Ty::Int(IntTy::I64),
        WideOp::WideningMul,
        vec![
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 3,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 4,
            },
        ],
    );
    assert!(matches!(
        compile_program(&wrong_low_half, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 4. 4-arg WideningMul with mismatched extra operand signedness rejected.
    let mixed_widen_extra = make_wide_prog(
        Ty::Int(IntTy::U64),
        Ty::Int(IntTy::I64),
        WideOp::WideningMul,
        vec![
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 3,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 4,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::U64),
                bits: 1,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 2,
            },
        ],
    );
    assert!(matches!(
        compile_program(&mixed_widen_extra, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));

    // 5. OverflowingAdd on i64 with u64 field 0 rejected.
    let wrong_f0 = make_wide_prog(
        Ty::Int(IntTy::U64),
        Ty::Bool,
        WideOp::OverflowingAdd,
        vec![
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 1,
            },
            Operand::Constant {
                ty: Ty::Int(IntTy::I64),
                bits: 2,
            },
        ],
    );
    assert!(matches!(
        compile_program(&wrong_f0, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));
}

#[test]
fn regression_oversized_static_returns_err_without_panicking() {
    // [u8; 9223372036854775808] with matching repeat initializer must return Err
    // instead of panicking with capacity overflow.
    let huge_len: u64 = 9_223_372_036_854_775_808;
    let arr_ty = Ty::Array(Box::new(Ty::Int(IntTy::U8)), huge_len);
    let prog = MirProgram {
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![],
            vec![Stmt::Return(Operand::Constant {
                ty: Ty::Unit,
                bits: 0,
            })],
        )],
        statics: vec![MirStatic {
            id: 1,
            name: Some("HUGE".into()),
            terms: vec![],
            ty: arr_ty.clone(),
            initial: Constant::Repeat {
                ty: arr_ty,
                count: huge_len,
                element: Box::new(Constant::Scalar {
                    ty: Ty::Int(IntTy::U8),
                    bits: 0,
                }),
            },
            writable: false,
        }],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));
}

#[test]
fn regression_scalar_static_width_mismatch_returns_err() {
    // u64 scalar constant initializer for a u8 static must be rejected instead of
    // silently truncating.
    let prog = MirProgram {
        functions: vec![make_fn(
            1,
            "main",
            vec![],
            Ty::Unit,
            vec![],
            vec![Stmt::Return(Operand::Constant {
                ty: Ty::Unit,
                bits: 0,
            })],
        )],
        statics: vec![MirStatic {
            id: 1,
            name: Some("MISMATCH".into()),
            terms: vec![],
            ty: Ty::Int(IntTy::U8),
            initial: Constant::Scalar {
                ty: Ty::Int(IntTy::U64),
                bits: 0x1234_5678_9abc_def0,
            },
            writable: false,
        }],
        ..MirProgram::default()
    };
    assert!(matches!(
        compile_program(&prog, &CompileOptions::default()),
        Err(rattle_arm_codegen::CodegenError::Unsupported(_))
    ));
}

#[test]
fn regression_partial_discriminants_and_fp_minmax_raw_bits() {
    // Enum with 2 variants and partial repr.discriminants = [5]:
    // variant 0 has discriminant 5, variant 1 defaults to discriminant 1.
    let mut types = HashMap::new();
    types.insert(
        1,
        TypeDef {
            id: 1,
            name: Some("PartialEnum".into()),
            generics: Generics::default(),
            variants: vec![vec![], vec![]],
            repr: Repr {
                discriminants: vec![5],
                ..Repr::default()
            },
            hides_niche: false,
        },
    );

    // Locals:
    // 0: Named(1) (enum)
    // 1: u64 (variant index)
    // 2: bool (cmp temp)
    // 3: f64 (fp result)
    // 4: u64 (raw f64 bits)
    // 5: f32 (fp result)
    // 6: u32 (raw f32 bits)
    let mut body = Vec::new();

    // Check variant 0 (discriminant 5) -> VariantOf == 0
    body.push(Stmt::Assign {
        local: 0,
        rvalue: Rvalue::Construct {
            ty: Ty::Named(1),
            variant: 0,
            fields: vec![],
        },
    });
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::VariantOf(Operand::Copy(0)),
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U64),
            bits: 0,
        },
        Ty::Int(IntTy::U64),
        2,
        10,
    );

    // Check variant 1 (default discriminant 1) -> VariantOf == 1
    body.push(Stmt::Assign {
        local: 0,
        rvalue: Rvalue::Construct {
            ty: Ty::Named(1),
            variant: 1,
            fields: vec![],
        },
    });
    body.push(Stmt::Assign {
        local: 1,
        rvalue: Rvalue::VariantOf(Operand::Copy(0)),
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(1),
        Operand::Constant {
            ty: Ty::Int(IntTy::U64),
            bits: 1,
        },
        Ty::Int(IntTy::U64),
        2,
        11,
    );

    // Check f64 BinaryOp::{Min, Max} raw bits on +0.0/-0.0 ties and single NaN.
    let f64_cases: [(BinaryOp, f64, f64, u64, u128); 8] = [
        (
            BinaryOp::Min(Mode::AnyNan),
            0.0,
            -0.0,
            (0.0f64).to_bits(),
            20,
        ),
        (
            BinaryOp::Min(Mode::AnyNan),
            -0.0,
            0.0,
            (-0.0f64).to_bits(),
            21,
        ),
        (
            BinaryOp::Max(Mode::AnyNan),
            0.0,
            -0.0,
            (0.0f64).to_bits(),
            22,
        ),
        (
            BinaryOp::Max(Mode::AnyNan),
            -0.0,
            0.0,
            (-0.0f64).to_bits(),
            23,
        ),
        (
            BinaryOp::Min(Mode::AnyNan),
            f64::NAN,
            3.5,
            (3.5f64).to_bits(),
            24,
        ),
        (
            BinaryOp::Min(Mode::AnyNan),
            3.5,
            f64::NAN,
            (3.5f64).to_bits(),
            25,
        ),
        (
            BinaryOp::Max(Mode::AnyNan),
            f64::NAN,
            -2.5,
            (-2.5f64).to_bits(),
            26,
        ),
        (
            BinaryOp::Max(Mode::AnyNan),
            -2.5,
            f64::NAN,
            (-2.5f64).to_bits(),
            27,
        ),
    ];
    for (op, a, b, want_bits, err_code) in f64_cases {
        body.push(Stmt::Assign {
            local: 3,
            rvalue: Rvalue::Binary {
                op,
                ty: Ty::Float(FloatFormat::F64),
                left: Operand::Constant {
                    ty: Ty::Float(FloatFormat::F64),
                    bits: a.to_bits() as u128,
                },
                right: Operand::Constant {
                    ty: Ty::Float(FloatFormat::F64),
                    bits: b.to_bits() as u128,
                },
            },
        });
        body.push(Stmt::Assign {
            local: 4,
            rvalue: Rvalue::BitCast {
                from: Ty::Float(FloatFormat::F64),
                to: Ty::Int(IntTy::U64),
                operand: Operand::Copy(3),
            },
        });
        assert_eq_or_return(
            &mut body,
            Operand::Copy(4),
            Operand::Constant {
                ty: Ty::Int(IntTy::U64),
                bits: want_bits as u128,
            },
            Ty::Int(IntTy::U64),
            2,
            err_code,
        );
    }

    // Check f32 min(+0.0, -0.0) preserves +0.0 bits.
    body.push(Stmt::Assign {
        local: 5,
        rvalue: Rvalue::Binary {
            op: BinaryOp::Min(Mode::AnyNan),
            ty: Ty::Float(FloatFormat::F32),
            left: Operand::Constant {
                ty: Ty::Float(FloatFormat::F32),
                bits: (0.0f32).to_bits() as u128,
            },
            right: Operand::Constant {
                ty: Ty::Float(FloatFormat::F32),
                bits: (-0.0f32).to_bits() as u128,
            },
        },
    });
    body.push(Stmt::Assign {
        local: 6,
        rvalue: Rvalue::BitCast {
            from: Ty::Float(FloatFormat::F32),
            to: Ty::Int(IntTy::U32),
            operand: Operand::Copy(5),
        },
    });
    assert_eq_or_return(
        &mut body,
        Operand::Copy(6),
        Operand::Constant {
            ty: Ty::Int(IntTy::U32),
            bits: (0.0f32).to_bits() as u128,
        },
        Ty::Int(IntTy::U32),
        2,
        28,
    );

    body.push(Stmt::Return(Operand::Constant {
        ty: Ty::Int(IntTy::I32),
        bits: 0,
    }));

    let main_fn = make_fn(
        1,
        "main",
        vec![],
        Ty::Int(IntTy::I32),
        vec![
            Ty::Named(1),
            Ty::Int(IntTy::U64),
            Ty::Bool,
            Ty::Float(FloatFormat::F64),
            Ty::Int(IntTy::U64),
            Ty::Float(FloatFormat::F32),
            Ty::Int(IntTy::U32),
        ],
        body,
    );

    let program = MirProgram {
        types,
        functions: vec![main_fn],
        ..MirProgram::default()
    };

    run_on_available_targets(&program, "partial_disc_fp_minmax", 0);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run_darwin_binary_with_stdin(exe: &[u8], tag: &str, stdin_data: &str) -> (i32, String) {
    use std::io::Write;
    use std::process::Stdio;
    let dir = TempDirGuard::create(&format!("rattle-e2e-darwin-{tag}")).expect("create temp dir");
    let path = dir.path().join("bin");
    std::fs::write(&path, exe).expect("write mach-o");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod +x");
    }
    let mut child = Command::new(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mach-o");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(stdin_data.as_bytes())
            .expect("write stdin to mach-o");
    }
    let out = child.wait_with_output().expect("wait on mach-o");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

fn run_linux_docker_binary_with_stdin(exe: &[u8], tag: &str, stdin_data: &str) -> (i32, String) {
    use std::io::Write;
    use std::process::Stdio;
    let dir = TempDirGuard::create(&format!("rattle-e2e-linux-{tag}")).expect("create temp dir");
    let path = dir.path().join("bin");
    std::fs::write(&path, exe).expect("write elf");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod +x");
    }
    let mount = format!("{}:/work", dir.path().display());
    let mut child = Command::new("docker")
        .args([
            "run",
            "--rm",
            "-i",
            "--platform",
            "linux/arm64",
            "-v",
            &mount,
            "debian:bookworm-slim",
            "/work/bin",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn linux elf in docker");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(stdin_data.as_bytes())
            .expect("write stdin to docker");
    }
    let out = child.wait_with_output().expect("wait on docker");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn workbench_compiles_via_antt_driver_and_runs_natively() {
    let driver = AnttDriver::new();
    if !driver.antt_bin.is_file() {
        return;
    }
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let core_path = manifest_dir.join("../../examples/core.rt");
    let app_path = manifest_dir.join("../../examples/workbench.rt");
    let compiled_mir = driver
        .compile_files(&core_path, &app_path)
        .expect("compile workbench.rt via AnttDriver");

    let cases = [
        ("fib 30\n", "832040\n"),
        ("rot13 Hello Rattle!\n", "Uryyb Enggyr!\n"),
    ];

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let art = compile_program(
            &compiled_mir.program,
            &CompileOptions::for_target(TargetOs::DarwinArm64),
        )
        .expect("compile darwin workbench");
        for (input, expected) in cases {
            let (code, stdout) = run_darwin_binary_with_stdin(&art.executable, "workbench", input);
            assert_eq!(code, 0);
            assert_eq!(stdout, expected);
        }
    }

    if docker_arm64_available() {
        let art = compile_program(
            &compiled_mir.program,
            &CompileOptions::for_target(TargetOs::LinuxArm64),
        )
        .expect("compile linux workbench");
        for (input, expected) in cases {
            let (code, stdout) =
                run_linux_docker_binary_with_stdin(&art.executable, "workbench", input);
            assert_eq!(code, 0);
            assert_eq!(stdout, expected);
        }
    }
}
