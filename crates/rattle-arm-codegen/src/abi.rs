//! Rattle internal AArch64 ABI, concrete type resolution, and stack frame layout.
//!
//! # Internal Rattle AArch64 Calling Convention
//! - **Stack alignment**: `sp` is always 16-byte aligned. Every function allocates a fixed-size,
//!   16-byte-aligned stack frame in its prologue (`stp x29, x30, [sp, #-16]!; mov x29, sp; sub sp, sp, #frame_size`)
//!   and restores it in its epilogue (`mov sp, x29; ldp x29, x30, [sp], #16; ret`).
//! - **Value classification (`AbiClass`)**:
//!   - `ZeroSized`: 0-byte types (`()`, empty structs, `[T; 0]`). Consume no register or stack slot.
//!   - `IntScalar { size, signed }`: 1/2/4/8-byte integers, `bool`, `usize`, `isize`, pointers.
//!     Passed in `x0..x7` (overflowing to 8-byte outgoing stack slots), returned in `x0`.
//!   - `FloatScalar(F32 | F64)`: `f32`/`f64` and `MaybeNan`. Passed in `v0..v7` (`s0..s7`/`d0..d7`,
//!     overflowing to 8-byte outgoing stack slots), returned in `v0` (`s0`/`d0`).
//!   - `Indirect { size, align }`: aggregates (`Named` structs/enums, `Array`, `Simd`, `MaybeUninit`,
//!     `i128`/`u128`). Passed by pointer in the next GP argument register (`x0..x7` or stack slot);
//!     the callee copies the value into its own local frame slot in the prologue, guaranteeing
//!     by-value semantics and aliasing safety even when `dst` aliases an argument. Returned via
//!     hidden `sret` pointer in `x8` (AAPCS64 indirect result register).
//! - **Frame layout (`[sp .. fp]`)**:
//!   - `[sp + 0 .. sp + outgoing_arg_bytes]`: outgoing stack arguments for calls with >8 GP/FP args.
//!   - `[sp + sret_slot]`: saved `x8` indirect-result pointer (when return value is `Indirect`).
//!   - `[sp + local_offsets[i]]`: dedicated aligned slot for each parameter and local variable.
//!   - `[sp + storage_slots[k].offset]`: dedicated aligned slot for each `Stmt::WithStorage`.
//! - **Scratch register discipline**:
//!   - `x9..x15`: expression/statement lowering scratch registers.
//!   - `x16..x17`: reserved strictly for lowest-level `runtime.rs` frame/memory helpers.
//!   - `v0..v7`: FP argument, return, and scratch registers.

use std::collections::HashMap;

use rattle_arm_isa::{FpWidth, Reg, VReg};
use rattle_arm_mir::{
    align_up, FloatFormat, Generics, IntTy, LayoutEngine, MirFunction, MirProgram, MirTerm, Stmt,
    Ty, TypeDef,
};

use crate::CodegenError;

/// Resolved generic term entry inside a function or type's `Generics` environment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConcreteTerm {
    Type(Ty),
    Const(u64),
    Impl {
        impl_id: u128,
        args: Vec<ConcreteTerm>,
    },
    Other,
}

/// Build the concrete term environment `env` for a `Generics` table given concrete arguments.
pub fn build_env(
    generics: &Generics,
    type_args: &[ConcreteTerm],
) -> Result<Vec<ConcreteTerm>, CodegenError> {
    if type_args.len() != generics.parameter_count as usize {
        return Err(CodegenError::Unsupported(format!(
            "generic arity mismatch: expected {}, got {}",
            generics.parameter_count,
            type_args.len()
        )));
    }
    let mut env = Vec::with_capacity(type_args.len() + generics.terms.len());
    env.extend_from_slice(type_args);

    for term in &generics.terms {
        let resolved = match term {
            MirTerm::TypeTerm(ty) => ConcreteTerm::Type(resolve_ty(ty, &env)?),
            MirTerm::NamedTerm { type_id, arguments } => {
                if !arguments.is_empty() {
                    return Err(CodegenError::Unsupported(format!(
                        "generic named type instantiation (type_id={type_id}, {} args)",
                        arguments.len()
                    )));
                }
                let id = u64::try_from(*type_id).map_err(|_| {
                    CodegenError::Unsupported(format!("type_id {type_id} exceeds u64"))
                })?;
                ConcreteTerm::Type(Ty::Named(id))
            }
            MirTerm::ConstTerm(n) => ConcreteTerm::Const(*n),
            MirTerm::ArrayTerm { element, length } => {
                let elem = match env.get(*element as usize) {
                    Some(ConcreteTerm::Type(t)) => t.clone(),
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "invalid array element term index {element}"
                        )));
                    }
                };
                let len = match env.get(*length as usize) {
                    Some(ConcreteTerm::Const(n)) => *n,
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "invalid array length term index {length}"
                        )));
                    }
                };
                ConcreteTerm::Type(Ty::Array(Box::new(elem), len))
            }
            MirTerm::SimdTerm { lane, count } => {
                let lane_ty = match env.get(*lane as usize) {
                    Some(ConcreteTerm::Type(t)) => t.clone(),
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "invalid simd lane term index {lane}"
                        )));
                    }
                };
                let cnt = match env.get(*count as usize) {
                    Some(ConcreteTerm::Const(n)) => *n,
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "invalid simd count term index {count}"
                        )));
                    }
                };
                ConcreteTerm::Type(Ty::Simd(Box::new(lane_ty), cnt))
            }
            MirTerm::ImplTerm { impl_id, arguments } => {
                let mut resolved_args = Vec::with_capacity(arguments.len());
                for &idx in arguments {
                    let arg = env
                        .get(idx as usize)
                        .cloned()
                        .unwrap_or(ConcreteTerm::Other);
                    resolved_args.push(arg);
                }
                ConcreteTerm::Impl {
                    impl_id: *impl_id,
                    args: resolved_args,
                }
            }
            MirTerm::PartTerm { .. } | MirTerm::ApplyTerm { .. } => ConcreteTerm::Other,
        };
        env.push(resolved);
    }

    Ok(env)
}

/// Resolve any `Ty::Generic(idx)` occurrences using `env`.
pub fn resolve_ty(ty: &Ty, env: &[ConcreteTerm]) -> Result<Ty, CodegenError> {
    match ty {
        Ty::Generic(idx) => match env.get(*idx as usize) {
            Some(ConcreteTerm::Type(resolved)) => Ok(resolved.clone()),
            _ => Err(CodegenError::Unsupported(format!(
                "unresolved generic type index {idx}"
            ))),
        },
        Ty::Array(elem, len) => Ok(Ty::Array(Box::new(resolve_ty(elem, env)?), *len)),
        Ty::Simd(lane, count) => Ok(Ty::Simd(Box::new(resolve_ty(lane, env)?), *count)),
        Ty::MaybeUninit(inner) => Ok(Ty::MaybeUninit(Box::new(resolve_ty(inner, env)?))),
        other => Ok(other.clone()),
    }
}

/// Built-in `!` (never) type ID (`nested 0 0 = 1 << 32`) from `RattleReference.Encoding.Numbering`.
pub const BUILTIN_NEVER_TYPE_ID: u64 = 1u64 << 32;

/// Produce a map of concrete `TypeDef`s where `Ty::Generic` fields in non-generic types
/// have been substituted via each type's own `generics.terms`.
pub fn resolve_program_types(program: &MirProgram) -> Result<HashMap<u64, TypeDef>, CodegenError> {
    let mut out = HashMap::with_capacity(program.types.len() + 1);
    out.insert(
        BUILTIN_NEVER_TYPE_ID,
        TypeDef {
            id: BUILTIN_NEVER_TYPE_ID,
            name: Some("!".to_string()),
            generics: Generics::default(),
            variants: Vec::new(),
            repr: rattle_arm_mir::Repr::default(),
            hides_niche: false,
        },
    );
    for (&id, td) in &program.types {
        if td.generics.parameter_count != 0 {
            continue;
        }
        let env = build_env(&td.generics, &[])?;
        let mut variants = Vec::with_capacity(td.variants.len());
        for fields in &td.variants {
            let mut resolved_fields = Vec::with_capacity(fields.len());
            for f in fields {
                resolved_fields.push(resolve_ty(f, &env)?);
            }
            variants.push(resolved_fields);
        }
        out.insert(
            id,
            TypeDef {
                id: td.id,
                name: td.name.clone(),
                generics: td.generics.clone(),
                variants,
                repr: td.repr.clone(),
                hides_niche: td.hides_niche,
            },
        );
    }
    Ok(out)
}

/// ABI passing/returning classification for a concrete MIR type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiClass {
    ZeroSized,
    IntScalar { size: u64, signed: bool },
    FloatScalar(FpWidth),
    Indirect { size: u64, align: u64 },
}

impl AbiClass {
    pub const fn is_indirect(self) -> bool {
        matches!(self, AbiClass::Indirect { .. })
    }
}

/// Classify a concrete `Ty` under the internal Rattle AArch64 ABI.
pub fn classify_ty(ty: &Ty, layouts: &mut LayoutEngine<'_>) -> Result<AbiClass, CodegenError> {
    let layout = layouts.layout_of(ty)?;
    if layout.size == 0 {
        return Ok(AbiClass::ZeroSized);
    }
    match ty {
        Ty::Unit => Ok(AbiClass::ZeroSized),
        Ty::Bool => Ok(AbiClass::IntScalar {
            size: 1,
            signed: false,
        }),
        Ty::Usize | Ty::RawPointer | Ty::NonNull => Ok(AbiClass::IntScalar {
            size: 8,
            signed: false,
        }),
        Ty::Isize => Ok(AbiClass::IntScalar {
            size: 8,
            signed: true,
        }),
        Ty::Int(int_ty) => match int_ty {
            IntTy::U128 | IntTy::I128 => Ok(AbiClass::Indirect {
                size: 16,
                align: 16,
            }),
            _ => Ok(AbiClass::IntScalar {
                size: int_ty.byte_size(),
                signed: int_ty.is_signed(),
            }),
        },
        Ty::Float(fmt) | Ty::MaybeNan(fmt) => Ok(AbiClass::FloatScalar(match fmt {
            FloatFormat::F32 => FpWidth::F32,
            FloatFormat::F64 => FpWidth::F64,
        })),
        Ty::Named(_) | Ty::Array(_, _) | Ty::Simd(_, _) | Ty::MaybeUninit(_) => {
            Ok(AbiClass::Indirect {
                size: layout.size,
                align: layout.align,
            })
        }
        Ty::Generic(idx) => Err(CodegenError::Unsupported(format!(
            "cannot classify unresolved generic type {idx}"
        ))),
    }
}

/// Location where a single parameter is passed at a call boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgLocation {
    /// Zero-sized parameter; not passed.
    None,
    /// Passed in general-purpose register `x0..x7` (scalar value or pointer for `Indirect`).
    GpReg(Reg),
    /// Passed in floating-point register `v0..v7`.
    FpReg(VReg),
    /// Passed in an 8-byte stack slot at offset `off` from caller's `sp` (and `fp + 16 + off` in callee).
    Stack(u64),
}

/// Combined ABI classification and call-boundary location for one parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamAbi {
    pub class: AbiClass,
    pub loc: ArgLocation,
}

/// Computed ABI signature for a function or call site.
#[derive(Debug, Clone)]
pub struct CallSignature {
    pub params: Vec<ParamAbi>,
    pub result_class: AbiClass,
}

const GP_ARG_REGS: [Reg; 8] = [
    Reg::X0,
    Reg::X1,
    Reg::X2,
    Reg::X3,
    Reg::X4,
    Reg::X5,
    Reg::X6,
    Reg::X7,
];

const FP_ARG_REGS: [VReg; 8] = [
    VReg::V0,
    VReg::V1,
    VReg::V2,
    VReg::V3,
    VReg::V4,
    VReg::V5,
    VReg::V6,
    VReg::V7,
];

/// Compute argument and return locations for concrete parameter and return types.
pub fn compute_signature(
    param_tys: &[Ty],
    result_ty: &Ty,
    layouts: &mut LayoutEngine<'_>,
) -> Result<CallSignature, CodegenError> {
    let mut params = Vec::with_capacity(param_tys.len());
    let mut next_gp = 0usize;
    let mut next_fp = 0usize;
    let mut stack_off = 0u64;

    for ty in param_tys {
        let class = classify_ty(ty, layouts)?;
        let loc = match class {
            AbiClass::ZeroSized => ArgLocation::None,
            AbiClass::IntScalar { .. } | AbiClass::Indirect { .. } => {
                if next_gp < GP_ARG_REGS.len() {
                    let r = GP_ARG_REGS[next_gp];
                    next_gp += 1;
                    ArgLocation::GpReg(r)
                } else {
                    let off = stack_off;
                    stack_off += 8;
                    ArgLocation::Stack(off)
                }
            }
            AbiClass::FloatScalar(_) => {
                if next_fp < FP_ARG_REGS.len() {
                    let v = FP_ARG_REGS[next_fp];
                    next_fp += 1;
                    ArgLocation::FpReg(v)
                } else {
                    let off = stack_off;
                    stack_off += 8;
                    ArgLocation::Stack(off)
                }
            }
        };
        params.push(ParamAbi { class, loc });
    }

    let result_class = classify_ty(result_ty, layouts)?;

    Ok(CallSignature {
        params,
        result_class,
    })
}

/// Complete fixed-size stack frame layout for a single MIR function.
///
/// All offsets are positive byte offsets from `sp` (which stays constant after the prologue).
#[derive(Debug, Clone)]
pub struct FrameLayout {
    pub sret_slot: Option<u64>,
    pub local_offsets: Vec<u64>,
    pub local_types: Vec<Ty>,
    pub storage_offsets: Vec<u64>,
    pub frame_size: u64,
    pub sig: CallSignature,
}

impl FrameLayout {
    /// Compute the stack frame layout for `func` with resolved `env`.
    pub fn build(
        func: &MirFunction,
        env: &[ConcreteTerm],
        layouts: &mut LayoutEngine<'_>,
    ) -> Result<Self, CodegenError> {
        let mut local_types = Vec::with_capacity(func.params.len() + func.locals.len());
        let mut param_tys = Vec::with_capacity(func.params.len());
        for p in &func.params {
            let resolved = resolve_ty(p, env)?;
            param_tys.push(resolved.clone());
            local_types.push(resolved);
        }
        for l in &func.locals {
            local_types.push(resolve_ty(l, env)?);
        }
        let result_ty = resolve_ty(&func.result, env)?;
        let sig = compute_signature(&param_tys, &result_ty, layouts)?;

        // Scan body for max outgoing stack arguments and all `WithStorage` allocations.
        let mut max_outgoing_args = 0u64;
        let mut storage_tys = Vec::new();
        scan_stmts(&func.body, env, &mut max_outgoing_args, &mut storage_tys)?;

        // Outgoing stack arg area starts at `[sp + 0]`.
        let mut cursor = align_up(max_outgoing_args, 16)?;

        // Hidden indirect-return pointer slot (x8) if return value is Indirect.
        let sret_slot = if sig.result_class.is_indirect() {
            cursor = align_up(cursor, 8)?;
            let off = cursor;
            cursor = cursor.checked_add(8).ok_or(CodegenError::FrameOverflow)?;
            Some(off)
        } else {
            None
        };

        // Dedicated aligned slot for every parameter and local variable.
        let mut local_offsets = Vec::with_capacity(local_types.len());
        for ty in &local_types {
            let layout = layouts.layout_of(ty)?;
            if layout.align > 16 {
                return Err(CodegenError::Unsupported(format!(
                    "local stack alignment {} exceeds 16-byte AArch64 stack alignment",
                    layout.align
                )));
            }
            cursor = align_up(cursor, layout.align.max(1))?;
            local_offsets.push(cursor);
            cursor = cursor
                .checked_add(layout.size)
                .ok_or(CodegenError::FrameOverflow)?;
        }

        // Dedicated aligned slot for every `Stmt::WithStorage`.
        let mut storage_offsets = Vec::with_capacity(storage_tys.len());
        for ty in storage_tys {
            let layout = layouts.layout_of(&ty)?;
            if layout.align > 16 {
                return Err(CodegenError::Unsupported(format!(
                    "WithStorage alignment {} exceeds 16-byte AArch64 stack alignment",
                    layout.align
                )));
            }
            cursor = align_up(cursor, layout.align.max(1))?;
            storage_offsets.push(cursor);
            // Reserve at least 1 byte for ZST storage so its pointer is valid and distinct.
            let alloc_size = layout.size.max(1);
            cursor = cursor
                .checked_add(alloc_size)
                .ok_or(CodegenError::FrameOverflow)?;
        }

        let frame_size = align_up(cursor, 16)?;

        Ok(FrameLayout {
            sret_slot,
            local_offsets,
            local_types,
            storage_offsets,
            frame_size,
            sig,
        })
    }
}

fn scan_stmts(
    stmts: &[Stmt],
    env: &[ConcreteTerm],
    max_outgoing_bytes: &mut u64,
    storage_tys: &mut Vec<Ty>,
) -> Result<(), CodegenError> {
    for stmt in stmts {
        match stmt {
            Stmt::Call { args, .. } => {
                // Conservative upper bound: at most `args.len() * 8` bytes if all spilled to stack.
                if args.len() > 8 {
                    let needed = ((args.len() - 8) as u64) * 8;
                    if needed > *max_outgoing_bytes {
                        *max_outgoing_bytes = needed;
                    }
                }
            }
            Stmt::WithStorage { ty, body, .. } => {
                storage_tys.push(resolve_ty(ty, env)?);
                scan_stmts(body, env, max_outgoing_bytes, storage_tys)?;
            }
            Stmt::WithWitness { body, .. } => {
                scan_stmts(body, env, max_outgoing_bytes, storage_tys)?;
            }
            Stmt::Cond {
                then_body,
                else_body,
                ..
            } => {
                scan_stmts(then_body, env, max_outgoing_bytes, storage_tys)?;
                scan_stmts(else_body, env, max_outgoing_bytes, storage_tys)?;
            }
            Stmt::Switch {
                arms, otherwise, ..
            } => {
                for arm in arms {
                    scan_stmts(&arm.body, env, max_outgoing_bytes, storage_tys)?;
                }
                scan_stmts(otherwise, env, max_outgoing_bytes, storage_tys)?;
            }
            Stmt::Block(body) | Stmt::Loop(body) => {
                scan_stmts(body, env, max_outgoing_bytes, storage_tys)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Helper: integer bit width in bits for scalar integer/bool/pointer types.
pub fn int_bit_width(ty: &Ty) -> Option<u32> {
    match ty {
        Ty::Bool => Some(1),
        Ty::Int(int_ty) => Some((int_ty.byte_size() * 8) as u32),
        Ty::Usize | Ty::Isize | Ty::RawPointer | Ty::NonNull => Some(64),
        _ => None,
    }
}

/// Helper: whether a scalar integer type is signed.
pub fn is_signed_int(ty: &Ty) -> bool {
    match ty {
        Ty::Isize => true,
        Ty::Int(int_ty) => int_ty.is_signed(),
        _ => false,
    }
}

/// Helper: extract floating-point width if `ty` is `Float` or `MaybeNan`.
pub fn float_width(ty: &Ty) -> Option<FpWidth> {
    match ty {
        Ty::Float(FloatFormat::F32) | Ty::MaybeNan(FloatFormat::F32) => Some(FpWidth::F32),
        Ty::Float(FloatFormat::F64) | Ty::MaybeNan(FloatFormat::F64) => Some(FpWidth::F64),
        _ => None,
    }
}
