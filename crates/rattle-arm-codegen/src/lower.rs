//! Full MIR -> direct AArch64 machine code lowering.

use std::collections::{HashMap, VecDeque};

use rattle_arm_bin::TargetOs;
use rattle_arm_isa::{
    AssembledCode, Assembler, BarrierKind, Cond, FpWidth, Label, PairMode, Reg, VReg, Width,
};
use rattle_arm_mir::{
    align_up, BinaryOp, BulkOp, Constant, FloatFormat, FunctionRef, GenericArg, IntTy, Intrinsic,
    LayoutEngine, MirFunction, MirProgram, MirStatic, Mode, Operand, Place, Rounding, Rvalue, Stmt,
    Ty, TypeDef, UnaryOp, WideOp,
};

use crate::abi::{
    build_env, classify_ty, compute_signature, float_width, int_bit_width, is_signed_int,
    resolve_program_types, resolve_ty, AbiClass, ArgLocation, ConcreteTerm, FrameLayout,
};
use crate::runtime::{
    emit_add_imm_any, emit_fmod64, emit_load_fp_mem, emit_load_fp_slot, emit_load_int_mem,
    emit_load_int_slot, emit_memcmp_dynamic, emit_memcpy_fixed, emit_memmove_dynamic,
    emit_memset_dynamic, emit_popcount64, emit_slot_addr, emit_store_fp_mem, emit_store_fp_slot,
    emit_store_int_mem, emit_store_int_slot, emit_sub_imm_any,
};
use crate::syscall::{emit_exit_imm, emit_exit_with_x0, emit_syscall_trap};
use crate::{CodegenError, CompileOptions};

/// Built-in `tuple_drop 0` (`impl Drop for ()`) ID synthesized by `RattleReference.Encoding.BuiltIn`.
const BUILTIN_UNIT_DROP_IMPL_ID: u128 = 0x1_0000_0004_0000_0001_0000_0001;

/// Upper bound on a single static initializer allocation (64 MiB) to avoid OOM/capacity-overflow panics.
const MAX_STATIC_BYTES: u64 = 64 * 1024 * 1024;

/// Output of module-level MIR lowering before binary-container relocation patching.
pub struct LoweredModule {
    pub assembled: AssembledCode,
    pub rodata: Vec<u8>,
    pub data: Vec<u8>,
    pub bss_size: usize,
    pub rodata_syms: HashMap<String, u64>,
    pub data_syms: HashMap<String, u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FuncInstanceKey {
    fn_id: u64,
    type_args: Vec<ConcreteTerm>,
}

/// Lower an entire `MirProgram` into AArch64 machine code + static data sections.
pub fn lower_program(
    program: &MirProgram,
    options: &CompileOptions,
) -> Result<LoweredModule, CodegenError> {
    let resolved_types = resolve_program_types(program)?;
    let mut layouts = LayoutEngine::new(&resolved_types);
    let mut asm = Assembler::new();

    // Index functions and impls by ID.
    let mut fn_by_id: HashMap<u64, &MirFunction> = HashMap::new();
    for f in &program.functions {
        fn_by_id.insert(f.id, f);
    }

    // Resolve entry function.
    let entry_fn = program
        .function_by_name(&options.entry)
        .ok_or_else(|| CodegenError::EntryNotFound(options.entry.clone()))?;
    if entry_fn.generics.parameter_count != 0 {
        return Err(CodegenError::Unsupported(format!(
            "entry function '{}' cannot be generic",
            entry_fn.name
        )));
    }
    if !entry_fn.params.is_empty() {
        return Err(CodegenError::Unsupported(format!(
            "entry function '{}' must take 0 parameters (found {})",
            entry_fn.name,
            entry_fn.params.len()
        )));
    }

    // Emit statics into `rodata` and `data`.
    let mut rodata = Vec::new();
    let mut data = Vec::new();
    let mut rodata_syms = HashMap::new();
    let mut data_syms = HashMap::new();
    for st in &program.statics {
        emit_static(
            st,
            &resolved_types,
            &mut layouts,
            &mut rodata,
            &mut data,
            &mut rodata_syms,
            &mut data_syms,
        )?;
    }

    // Queue of function instantiations to emit.
    let mut sym_names: HashMap<FuncInstanceKey, String> = HashMap::new();
    let mut queue: VecDeque<FuncInstanceKey> = VecDeque::new();
    let mut next_inst_id = 0usize;

    let mut ctx = FuncLowerCtx {
        program,
        resolved_types: &resolved_types,
        fn_by_id: &fn_by_id,
        target: options.target,
        layouts: &mut layouts,
        asm: &mut asm,
        sym_names: &mut sym_names,
        queue: &mut queue,
        next_inst_id: &mut next_inst_id,
    };

    // Enqueue entry function first, and all other non-generic functions so inspect/asm includes them.
    let entry_sym = ctx.enqueue_func(entry_fn.id, Vec::new())?;
    for f in &program.functions {
        if f.generics.parameter_count == 0 {
            let _ = ctx.enqueue_func(f.id, Vec::new())?;
        }
    }

    // Emit `_start` at offset 0.
    let start_lbl = ctx.asm.new_named_label("_start");
    ctx.asm.bind(start_lbl);
    let entry_env = build_env(&entry_fn.generics, &[])?;
    let entry_ret_ty = resolve_ty(&entry_fn.result, &entry_env)?;
    let entry_ret_cls = classify_ty(&entry_ret_ty, ctx.layouts)?;
    let sret_stack = match entry_ret_cls {
        AbiClass::Indirect { size, align } => {
            if align > 16 {
                return Err(CodegenError::Unsupported(format!(
                    "entry function '{}' return alignment {align} exceeds 16-byte stack alignment",
                    entry_fn.name
                )));
            }
            let buf_size = align_up(size.max(16), 16)?;
            emit_sub_imm_any(ctx.asm, Reg::SP, Reg::SP, buf_size);
            ctx.asm.mov(Width::W64, Reg::X8, Reg::SP);
            Some(buf_size)
        }
        _ => None,
    };
    ctx.asm.bl_sym(&entry_sym);
    if let Some(buf_size) = sret_stack {
        emit_add_imm_any(ctx.asm, Reg::SP, Reg::SP, buf_size);
    }
    match entry_ret_cls {
        AbiClass::IntScalar { .. } => {
            // Return code already in x0.
        }
        AbiClass::ZeroSized | AbiClass::FloatScalar(_) | AbiClass::Indirect { .. } => {
            ctx.asm.movz(Width::W64, Reg::X0, 0, 0);
        }
    }
    emit_exit_with_x0(ctx.asm, options.target);

    // Lower all queued functions.
    while let Some(key) = ctx.queue.pop_front() {
        let sym = ctx.sym_names[&key].clone();
        let func = ctx.fn_by_id[&key.fn_id];
        ctx.lower_function(func, &key.type_args, &sym)?;
    }

    let assembled = asm.finish()?;

    Ok(LoweredModule {
        assembled,
        rodata,
        data,
        bss_size: 0,
        rodata_syms,
        data_syms,
    })
}

fn static_sym_name(id: u64) -> String {
    format!("static_{id}")
}

fn emit_static(
    st: &MirStatic,
    resolved_types: &HashMap<u64, TypeDef>,
    layouts: &mut LayoutEngine<'_>,
    rodata: &mut Vec<u8>,
    data: &mut Vec<u8>,
    rodata_syms: &mut HashMap<String, u64>,
    data_syms: &mut HashMap<String, u64>,
) -> Result<(), CodegenError> {
    let generics = rattle_arm_mir::Generics {
        parameter_count: 0,
        terms: st.terms.clone(),
    };
    let env = build_env(&generics, &[])?;
    let ty = resolve_ty(&st.ty, &env)?;
    let layout = layouts.layout_of(&ty)?;
    if layout.align > 16 {
        return Err(CodegenError::Unsupported(format!(
            "static {} alignment {} exceeds 16-byte section alignment",
            st.id, layout.align
        )));
    }
    if layout.size > MAX_STATIC_BYTES {
        return Err(CodegenError::Unsupported(format!(
            "static {} size {} exceeds maximum supported static size ({MAX_STATIC_BYTES} bytes)",
            st.id, layout.size
        )));
    }
    let byte_len = usize::try_from(layout.size).map_err(|_| {
        CodegenError::Unsupported(format!(
            "static {} size {} overflows usize",
            st.id, layout.size
        ))
    })?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_len).map_err(|_| {
        CodegenError::Unsupported(format!(
            "static {} allocation of {byte_len} bytes failed",
            st.id
        ))
    })?;
    bytes.resize(byte_len, 0);
    serialize_constant(&st.initial, &env, resolved_types, layouts, &mut bytes)?;

    let (buf, syms) = if st.writable {
        (data, data_syms)
    } else {
        (rodata, rodata_syms)
    };
    let aligned = align_up(buf.len() as u64, layout.align.max(1))? as usize;
    if aligned > buf.len() {
        buf.resize(aligned, 0);
    }
    let offset = buf.len() as u64;
    buf.extend_from_slice(&bytes);
    syms.insert(static_sym_name(st.id), offset);
    Ok(())
}

fn serialize_constant(
    constant: &Constant,
    env: &[ConcreteTerm],
    resolved_types: &HashMap<u64, TypeDef>,
    layouts: &mut LayoutEngine<'_>,
    dst: &mut [u8],
) -> Result<(), CodegenError> {
    match constant {
        Constant::Scalar { ty, bits } => {
            let rty = resolve_ty(ty, env)?;
            let layout = layouts.layout_of(&rty)?;
            let scalar_size = usize::try_from(layout.size).map_err(|_| {
                CodegenError::Unsupported(format!(
                    "scalar constant size {} overflows usize",
                    layout.size
                ))
            })?;
            if scalar_size != dst.len() {
                return Err(CodegenError::Unsupported(format!(
                    "scalar constant type {rty:?} size ({scalar_size}) does not match destination size ({})",
                    dst.len()
                )));
            }
            let le = bits.to_le_bytes();
            if scalar_size > le.len() {
                return Err(CodegenError::Unsupported(format!(
                    "scalar constant size ({scalar_size}) exceeds 16 bytes"
                )));
            }
            dst.copy_from_slice(&le[..scalar_size]);
            Ok(())
        }
        Constant::Aggregate {
            ty,
            variant,
            fields,
        } => {
            let rty = resolve_ty(ty, env)?;
            if let Ty::Named(type_id) = &rty {
                let td = resolved_types.get(type_id).ok_or(CodegenError::Layout(
                    rattle_arm_mir::LayoutError::UnknownType(*type_id),
                ))?;
                if td.has_tag() {
                    let el = layouts.enum_layout(*type_id)?;
                    let tag_val = td.discriminant_value(*variant);
                    let le = tag_val.to_le_bytes();
                    let to = usize::try_from(el.tag_offset)
                        .map_err(|_| CodegenError::Unsupported("tag offset overflow".into()))?;
                    let ts = usize::try_from(el.tag_size)
                        .map_err(|_| CodegenError::Unsupported("tag size overflow".into()))?;
                    let tag_end = to
                        .checked_add(ts)
                        .ok_or_else(|| CodegenError::Unsupported("tag slice overflow".into()))?;
                    if ts > le.len() || tag_end > dst.len() {
                        return Err(CodegenError::Unsupported(format!(
                            "enum tag slice {to}..{tag_end} exceeds destination size {}",
                            dst.len()
                        )));
                    }
                    dst[to..tag_end].copy_from_slice(&le[..ts]);
                }
            }
            for (i, field) in fields.iter().enumerate() {
                let (foff, fsize) = match &rty {
                    Ty::Array(elem, _) | Ty::Simd(elem, _) => {
                        let el = layouts.layout_of(elem)?;
                        let off = (i as u64)
                            .checked_mul(el.size)
                            .ok_or(CodegenError::Layout(rattle_arm_mir::LayoutError::Overflow))?;
                        (off, el.size)
                    }
                    Ty::Named(type_id) => {
                        let off = layouts.field_offset(&rty, *variant, i as u64)?;
                        let td = resolved_types.get(type_id).ok_or(CodegenError::Layout(
                            rattle_arm_mir::LayoutError::UnknownType(*type_id),
                        ))?;
                        let v_idx = usize::try_from(*variant).map_err(|_| {
                            CodegenError::Layout(rattle_arm_mir::LayoutError::InvalidVariant {
                                type_id: *type_id,
                                variant: *variant,
                            })
                        })?;
                        let fty = td
                            .variants
                            .get(v_idx)
                            .ok_or(CodegenError::Layout(
                                rattle_arm_mir::LayoutError::InvalidVariant {
                                    type_id: *type_id,
                                    variant: *variant,
                                },
                            ))?
                            .get(i)
                            .ok_or(CodegenError::Layout(
                                rattle_arm_mir::LayoutError::InvalidField {
                                    type_id: *type_id,
                                    variant: *variant,
                                    field: i as u64,
                                },
                            ))?;
                        let fl = layouts.layout_of(fty)?;
                        (off, fl.size)
                    }
                    _ => (0, 0),
                };
                if fsize > 0 {
                    let start = usize::try_from(foff)
                        .map_err(|_| CodegenError::Unsupported("field offset overflow".into()))?;
                    let len = usize::try_from(fsize)
                        .map_err(|_| CodegenError::Unsupported("field size overflow".into()))?;
                    let end = start
                        .checked_add(len)
                        .ok_or_else(|| CodegenError::Unsupported("field slice overflow".into()))?;
                    if end > dst.len() {
                        return Err(CodegenError::Unsupported(format!(
                            "constant field slice {start}..{end} exceeds destination size {}",
                            dst.len()
                        )));
                    }
                    serialize_constant(field, env, resolved_types, layouts, &mut dst[start..end])?;
                }
            }
            Ok(())
        }
        Constant::Repeat { ty, count, element } => {
            let rty = resolve_ty(ty, env)?;
            let elem_ty = match &rty {
                Ty::Array(e, _) | Ty::Simd(e, _) => e.as_ref(),
                _ => {
                    return Err(CodegenError::Unsupported(format!(
                        "Constant::Repeat on non-array type {rty:?}"
                    )));
                }
            };
            let el = layouts.layout_of(elem_ty)?;
            if el.size > 0 && *count > 0 {
                let total_bytes = el.size.checked_mul(*count).ok_or_else(|| {
                    CodegenError::Unsupported("Constant::Repeat byte size overflow".into())
                })?;
                if total_bytes > dst.len() as u64 {
                    return Err(CodegenError::Unsupported(format!(
                        "Constant::Repeat total size ({total_bytes}) exceeds destination size ({})",
                        dst.len()
                    )));
                }
                let sz = usize::try_from(el.size)
                    .map_err(|_| CodegenError::Unsupported("element size overflow".into()))?;
                let count_usize = usize::try_from(*count)
                    .map_err(|_| CodegenError::Unsupported("repeat count overflow".into()))?;
                let mut one = vec![0u8; sz];
                serialize_constant(element, env, resolved_types, layouts, &mut one)?;
                for i in 0..count_usize {
                    let start = i * sz;
                    dst[start..start + sz].copy_from_slice(&one);
                }
            }
            Ok(())
        }
        Constant::Function { .. } | Constant::Table { .. } | Constant::Static { .. } => {
            Err(CodegenError::Unsupported(
                "pointer relocations inside static initializers are not yet supported".to_string(),
            ))
        }
    }
}

struct FuncLowerCtx<'a, 'b> {
    program: &'a MirProgram,
    resolved_types: &'a HashMap<u64, TypeDef>,
    fn_by_id: &'a HashMap<u64, &'a MirFunction>,
    target: TargetOs,
    layouts: &'b mut LayoutEngine<'a>,
    asm: &'b mut Assembler,
    sym_names: &'b mut HashMap<FuncInstanceKey, String>,
    queue: &'b mut VecDeque<FuncInstanceKey>,
    next_inst_id: &'b mut usize,
}

impl<'a, 'b> FuncLowerCtx<'a, 'b> {
    fn enqueue_func(
        &mut self,
        fn_id: u64,
        type_args: Vec<ConcreteTerm>,
    ) -> Result<String, CodegenError> {
        let key = FuncInstanceKey { fn_id, type_args };
        if let Some(existing) = self.sym_names.get(&key) {
            return Ok(existing.clone());
        }
        let func = self
            .fn_by_id
            .get(&fn_id)
            .ok_or(CodegenError::UnknownFunction(fn_id))?;
        let sym = if key.type_args.is_empty() {
            format!("fn_{}_{}", func.name, func.id)
        } else {
            let idx = *self.next_inst_id;
            *self.next_inst_id += 1;
            format!("fn_{}_{}_inst{idx}", func.name, func.id)
        };
        self.sym_names.insert(key.clone(), sym.clone());
        self.queue.push_back(key);
        Ok(sym)
    }

    fn lower_function(
        &mut self,
        func: &MirFunction,
        type_args: &[ConcreteTerm],
        sym_name: &str,
    ) -> Result<(), CodegenError> {
        let env = build_env(&func.generics, type_args)?;
        let frame = FrameLayout::build(func, &env, self.layouts)?;

        let fn_lbl = self.asm.new_named_label(sym_name);
        self.asm.bind(fn_lbl);

        // --- Prologue ---
        self.asm.stp(
            Width::W64,
            PairMode::PreIndex,
            Reg::FP,
            Reg::LR,
            Reg::SP,
            -16,
        );
        self.asm.mov(Width::W64, Reg::FP, Reg::SP);
        if frame.frame_size > 0 {
            emit_sub_imm_any(self.asm, Reg::SP, Reg::SP, frame.frame_size);
        }

        // Save hidden sret pointer (x8) if return value is Indirect.
        if let Some(sret_off) = frame.sret_slot {
            emit_store_int_slot(self.asm, Reg::X8, sret_off, 8);
        }

        // Spill incoming parameters into their dedicated local frame slots.
        // Note: emit_memcpy_fixed uses only x14..x17, preserving x0..x7 and v0..v7.
        for (i, param) in frame.sig.params.iter().enumerate() {
            let local_off = frame.local_offsets[i];
            match (param.class, param.loc) {
                (AbiClass::ZeroSized, _) | (_, ArgLocation::None) => {}
                (AbiClass::IntScalar { size, .. }, ArgLocation::GpReg(r)) => {
                    emit_store_int_slot(self.asm, r, local_off, size);
                }
                (AbiClass::IntScalar { size, signed }, ArgLocation::Stack(off)) => {
                    emit_load_int_mem(self.asm, Reg::X9, Reg::FP, 16 + off, size, signed);
                    emit_store_int_slot(self.asm, Reg::X9, local_off, size);
                }
                (AbiClass::FloatScalar(w), ArgLocation::FpReg(v)) => {
                    emit_store_fp_slot(self.asm, v, local_off, w);
                }
                (AbiClass::FloatScalar(w), ArgLocation::Stack(off)) => {
                    // Use caller-saved V16 (not callee-saved V8..V15).
                    emit_load_fp_mem(self.asm, VReg::V16, Reg::FP, 16 + off, w);
                    emit_store_fp_slot(self.asm, VReg::V16, local_off, w);
                }
                (AbiClass::Indirect { size, .. }, ArgLocation::GpReg(r)) => {
                    emit_slot_addr(self.asm, Reg::X9, local_off);
                    self.asm.mov(Width::W64, Reg::X10, r);
                    emit_memcpy_fixed(self.asm, Reg::X9, Reg::X10, size);
                }
                (AbiClass::Indirect { size, .. }, ArgLocation::Stack(off)) => {
                    emit_load_int_mem(self.asm, Reg::X10, Reg::FP, 16 + off, 8, false);
                    emit_slot_addr(self.asm, Reg::X9, local_off);
                    emit_memcpy_fixed(self.asm, Reg::X9, Reg::X10, size);
                }
                _ => {
                    return Err(CodegenError::Unsupported(format!(
                        "mismatched ABI class {:?} and location {:?}",
                        param.class, param.loc
                    )));
                }
            }
        }

        let epilogue_lbl = self.asm.new_label();
        let mut body_ctx = BodyLowerCtx {
            parent: self,
            env: &env,
            frame: &frame,
            epilogue_lbl,
            exit_labels: Vec::new(),
            storage_cursor: 0,
        };

        body_ctx.lower_stmts(&func.body)?;

        // --- Epilogue ---
        self.asm.bind(epilogue_lbl);
        self.asm.mov(Width::W64, Reg::SP, Reg::FP);
        self.asm.ldp(
            Width::W64,
            PairMode::PostIndex,
            Reg::FP,
            Reg::LR,
            Reg::SP,
            16,
        );
        self.asm.ret(None);

        Ok(())
    }
}

struct BodyLowerCtx<'f, 'a, 'b> {
    parent: &'f mut FuncLowerCtx<'a, 'b>,
    env: &'f [ConcreteTerm],
    frame: &'f FrameLayout,
    epilogue_lbl: Label,
    exit_labels: Vec<Label>,
    storage_cursor: usize,
}

impl<'f, 'a, 'b> BodyLowerCtx<'f, 'a, 'b> {
    fn resolve(&self, ty: &Ty) -> Result<Ty, CodegenError> {
        resolve_ty(ty, self.env)
    }

    fn local_ty(&self, local: u64) -> Result<&Ty, CodegenError> {
        self.frame
            .local_types
            .get(local as usize)
            .ok_or(CodegenError::InvalidLocal(local))
    }

    fn local_offset(&self, local: u64) -> Result<u64, CodegenError> {
        self.frame
            .local_offsets
            .get(local as usize)
            .copied()
            .ok_or(CodegenError::InvalidLocal(local))
    }

    fn operand_ty(&self, op: &Operand) -> Result<Ty, CodegenError> {
        match op {
            Operand::Copy(local) => Ok(self.local_ty(*local)?.clone()),
            Operand::Constant { ty, .. } => self.resolve(ty),
        }
    }

    /// Load a scalar integer/bool/pointer operand into `dst` (64-bit register).
    /// Sign-extends if `signed`, zero-extends otherwise.
    fn load_int_operand(
        &mut self,
        op: &Operand,
        dst: Reg,
        signed: bool,
    ) -> Result<(), CodegenError> {
        match op {
            Operand::Copy(local) => {
                let off = self.local_offset(*local)?;
                let ty = self.local_ty(*local)?.clone();
                let layout = self.parent.layouts.layout_of(&ty)?;
                if layout.size == 0 {
                    self.parent.asm.movz(Width::W64, dst, 0, 0);
                } else {
                    let size = require_scalar_int_size(layout.size, "load integer local")?;
                    emit_load_int_slot(self.parent.asm, dst, off, size, signed);
                }
                Ok(())
            }
            Operand::Constant { ty, bits } => {
                let rty = self.resolve(ty)?;
                let layout = self.parent.layouts.layout_of(&rty)?;
                let val = match (layout.size, signed) {
                    (0, _) => 0u64,
                    (1, true) => (*bits as u8 as i8 as i64) as u64,
                    (1, false) => (*bits as u8) as u64,
                    (2, true) => (*bits as u16 as i16 as i64) as u64,
                    (2, false) => (*bits as u16) as u64,
                    (4, true) => (*bits as u32 as i32 as i64) as u64,
                    (4, false) => (*bits as u32) as u64,
                    (8, _) => *bits as u64,
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "integer constant of size {}",
                            layout.size
                        )));
                    }
                };
                self.parent.asm.emit_imm64(dst, val);
                Ok(())
            }
        }
    }

    /// Load a scalar floating-point operand into `dst` (`VReg`).
    fn load_fp_operand(
        &mut self,
        op: &Operand,
        dst: VReg,
        w: FpWidth,
        tmp_gp: Reg,
    ) -> Result<(), CodegenError> {
        match op {
            Operand::Copy(local) => {
                let off = self.local_offset(*local)?;
                emit_load_fp_slot(self.parent.asm, dst, off, w);
                Ok(())
            }
            Operand::Constant { bits, .. } => {
                match w {
                    FpWidth::F32 => {
                        self.parent.asm.emit_imm32(tmp_gp, *bits as u32);
                        self.parent.asm.fmov_gp_to_fp(FpWidth::F32, dst, tmp_gp);
                    }
                    FpWidth::F64 => {
                        self.parent.asm.emit_imm64(tmp_gp, *bits as u64);
                        self.parent.asm.fmov_gp_to_fp(FpWidth::F64, dst, tmp_gp);
                    }
                }
                Ok(())
            }
        }
    }

    /// Copy any operand (scalar, float, or aggregate) into memory at `[dst_base + dst_offset]`.
    /// Clobbers `x9..x11`, `x14..x17`. `dst_base` must not be `x9..x11`, `x14..x17`.
    fn store_operand_to_mem(
        &mut self,
        op: &Operand,
        dst_base: Reg,
        dst_offset: u64,
    ) -> Result<(), CodegenError> {
        let ty = self.operand_ty(op)?;
        let cls = classify_ty(&ty, self.parent.layouts)?;
        match cls {
            AbiClass::ZeroSized => Ok(()),
            AbiClass::IntScalar { size, signed } => {
                self.load_int_operand(op, Reg::X9, signed)?;
                emit_store_int_mem(self.parent.asm, Reg::X9, dst_base, dst_offset, size);
                Ok(())
            }
            AbiClass::FloatScalar(w) => {
                self.load_fp_operand(op, VReg::V0, w, Reg::X9)?;
                emit_store_fp_mem(self.parent.asm, VReg::V0, dst_base, dst_offset, w);
                Ok(())
            }
            AbiClass::Indirect { size, .. } => match op {
                Operand::Copy(src_local) => {
                    let src_off = self.local_offset(*src_local)?;
                    emit_add_imm_any(self.parent.asm, Reg::X9, dst_base, dst_offset);
                    emit_slot_addr(self.parent.asm, Reg::X10, src_off);
                    emit_memcpy_fixed(self.parent.asm, Reg::X9, Reg::X10, size);
                    Ok(())
                }
                Operand::Constant { ty: cty, bits } => {
                    let rty = self.resolve(cty)?;
                    if matches!(rty, Ty::MaybeUninit(_)) {
                        // Zero-initialize `MaybeUninit` constant (bits == 0).
                        emit_add_imm_any(self.parent.asm, Reg::X9, dst_base, dst_offset);
                        self.parent.asm.movz(Width::W64, Reg::X10, 0, 0);
                        self.parent.asm.emit_imm64(Reg::X11, size);
                        emit_memset_dynamic(self.parent.asm, Reg::X9, Reg::X10, Reg::X11);
                        Ok(())
                    } else if matches!(rty, Ty::Int(IntTy::U128 | IntTy::I128)) {
                        let lo = *bits as u64;
                        let hi = (*bits >> 64) as u64;
                        self.parent.asm.emit_imm64(Reg::X9, lo);
                        emit_store_int_mem(self.parent.asm, Reg::X9, dst_base, dst_offset, 8);
                        self.parent.asm.emit_imm64(Reg::X9, hi);
                        emit_store_int_mem(self.parent.asm, Reg::X9, dst_base, dst_offset + 8, 8);
                        Ok(())
                    } else {
                        Err(CodegenError::Unsupported(format!(
                            "aggregate constant operand of type {rty:?}"
                        )))
                    }
                }
            },
        }
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), CodegenError> {
        for stmt in stmts {
            self.lower_stmt(stmt)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), CodegenError> {
        match stmt {
            Stmt::Label(_) => Ok(()),
            Stmt::Unreachable => {
                self.parent.asm.brk(0xDEAD);
                Ok(())
            }
            Stmt::Abort(_) => {
                emit_exit_imm(self.parent.asm, self.parent.target, 134);
                Ok(())
            }
            Stmt::Assign { local, rvalue } => self.lower_assign(*local, rvalue),
            Stmt::Store { place, value } => {
                let (addr_reg, _ty) = self.eval_place(place, Reg::X12)?;
                self.store_operand_to_mem(value, addr_reg, 0)
            }
            Stmt::Bulk { dst, op, args } => self.lower_bulk(*dst, *op, args),
            Stmt::Call { dst, func, args } => self.lower_call(*dst, func, args),
            Stmt::WithStorage { local, body, .. } => {
                let slot_idx = self.storage_cursor;
                self.storage_cursor += 1;
                let storage_off = self.frame.storage_offsets[slot_idx];
                let local_off = self.local_offset(*local)?;
                emit_slot_addr(self.parent.asm, Reg::X9, storage_off);
                emit_store_int_slot(self.parent.asm, Reg::X9, local_off, 8);
                self.lower_stmts(body)
            }
            Stmt::WithWitness {
                terms,
                variables,
                body,
                ..
            } => {
                if !terms.is_empty() || !variables.is_empty() {
                    return Err(CodegenError::Unsupported(
                        "Stmt::WithWitness with non-empty terms or variables is not yet supported"
                            .into(),
                    ));
                }
                self.lower_stmts(body)
            }
            Stmt::Cond {
                cond,
                then_body,
                else_body,
            } => {
                let else_lbl = self.parent.asm.new_label();
                let end_lbl = self.parent.asm.new_label();
                self.load_int_operand(cond, Reg::X9, false)?;
                self.parent.asm.cbz(Width::W32, Reg::X9, else_lbl);
                self.lower_stmts(then_body)?;
                self.parent.asm.b(end_lbl);
                self.parent.asm.bind(else_lbl);
                self.lower_stmts(else_body)?;
                self.parent.asm.bind(end_lbl);
                Ok(())
            }
            Stmt::Switch {
                scrutinee,
                arms,
                otherwise,
            } => {
                self.load_int_operand(scrutinee, Reg::X9, false)?;
                let mut arm_labels = Vec::with_capacity(arms.len());
                for _ in arms {
                    arm_labels.push(self.parent.asm.new_label());
                }
                let otherwise_lbl = self.parent.asm.new_label();
                let end_lbl = self.parent.asm.new_label();

                for (arm, &lbl) in arms.iter().zip(&arm_labels) {
                    for &key in &arm.keys {
                        let key64 = u64::try_from(key).map_err(|_| {
                            CodegenError::Unsupported(format!(
                                "switch arm key {key} exceeds 64 bits"
                            ))
                        })?;
                        self.parent.asm.emit_imm64(Reg::X10, key64);
                        self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X10);
                        self.parent.asm.b_cond(Cond::Eq, lbl);
                    }
                }
                self.parent.asm.b(otherwise_lbl);

                for (arm, &lbl) in arms.iter().zip(&arm_labels) {
                    self.parent.asm.bind(lbl);
                    self.lower_stmts(&arm.body)?;
                    self.parent.asm.b(end_lbl);
                }

                self.parent.asm.bind(otherwise_lbl);
                self.lower_stmts(otherwise)?;
                self.parent.asm.bind(end_lbl);
                Ok(())
            }
            Stmt::Block(body) => {
                let after_lbl = self.parent.asm.new_label();
                self.exit_labels.push(after_lbl);
                self.lower_stmts(body)?;
                self.exit_labels.pop();
                self.parent.asm.bind(after_lbl);
                Ok(())
            }
            Stmt::Loop(body) => {
                // Per RattleLanguage Denotation.antt:
                // - falling off the end of Loop iterates again (`inl`)
                // - `Exit(0)` inside Loop also iterates again (continue)
                // - `Exit(k+1)` exits Loop and targets the k-th enclosing construct (e.g. Block)
                let header_lbl = self.parent.asm.new_label();
                self.parent.asm.bind(header_lbl);
                self.exit_labels.push(header_lbl);
                self.lower_stmts(body)?;
                self.exit_labels.pop();
                self.parent.asm.b(header_lbl);
                Ok(())
            }
            Stmt::Exit(depth) => {
                let d = *depth as usize;
                if d >= self.exit_labels.len() {
                    return Err(CodegenError::Unsupported(format!(
                        "exit depth {d} exceeds nesting depth {}",
                        self.exit_labels.len()
                    )));
                }
                let target = self.exit_labels[self.exit_labels.len() - 1 - d];
                self.parent.asm.b(target);
                Ok(())
            }
            Stmt::Return(op) => {
                match self.frame.sig.result_class {
                    AbiClass::ZeroSized => {}
                    AbiClass::IntScalar { signed, .. } => {
                        self.load_int_operand(op, Reg::X0, signed)?;
                    }
                    AbiClass::FloatScalar(w) => {
                        self.load_fp_operand(op, VReg::V0, w, Reg::X9)?;
                    }
                    AbiClass::Indirect { .. } => {
                        let sret_off = self.frame.sret_slot.ok_or_else(|| {
                            CodegenError::Unsupported(
                                "missing sret slot for indirect return".into(),
                            )
                        })?;
                        emit_load_int_slot(self.parent.asm, Reg::X12, sret_off, 8, false);
                        self.store_operand_to_mem(op, Reg::X12, 0)?;
                    }
                }
                self.parent.asm.b(self.epilogue_lbl);
                Ok(())
            }
            Stmt::ReadConstant { .. } => Err(CodegenError::Unsupported(
                "Stmt::ReadConstant (trait associated constants) not yet supported".into(),
            )),
            Stmt::Vector { .. } => Err(CodegenError::Unsupported(
                "Stmt::Vector (SIMD statements) not yet supported".into(),
            )),
        }
    }

    fn lower_bulk(&mut self, dst: u64, op: BulkOp, args: &[Operand]) -> Result<(), CodegenError> {
        if args.len() != 3 {
            return Err(CodegenError::Unsupported(format!(
                "BulkOp {op:?} expects 3 args, got {}",
                args.len()
            )));
        }
        match op {
            BulkOp::CopyBytes | BulkOp::CopyNonoverlapping => {
                self.load_int_operand(&args[0], Reg::X9, false)?;
                self.load_int_operand(&args[1], Reg::X10, false)?;
                self.load_int_operand(&args[2], Reg::X11, false)?;
                emit_memmove_dynamic(self.parent.asm, Reg::X9, Reg::X10, Reg::X11);
                Ok(())
            }
            BulkOp::FillBytes => {
                self.load_int_operand(&args[0], Reg::X9, false)?;
                self.load_int_operand(&args[1], Reg::X10, false)?;
                self.load_int_operand(&args[2], Reg::X11, false)?;
                emit_memset_dynamic(self.parent.asm, Reg::X9, Reg::X10, Reg::X11);
                Ok(())
            }
            BulkOp::CompareBytes => {
                self.load_int_operand(&args[0], Reg::X10, false)?;
                self.load_int_operand(&args[1], Reg::X11, false)?;
                self.load_int_operand(&args[2], Reg::X12, false)?;
                emit_memcmp_dynamic(self.parent.asm, Reg::X9, Reg::X10, Reg::X11, Reg::X12);
                let dst_off = self.local_offset(dst)?;
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
                Ok(())
            }
        }
    }

    fn resolve_direct_callee(
        &mut self,
        fn_id: u64,
        concrete_gargs: Vec<ConcreteTerm>,
    ) -> Result<(String, Vec<Ty>, Ty), CodegenError> {
        let callee = self
            .parent
            .fn_by_id
            .get(&fn_id)
            .ok_or(CodegenError::UnknownFunction(fn_id))?;
        let callee_env = build_env(&callee.generics, &concrete_gargs)?;
        let mut ptys = Vec::with_capacity(callee.params.len());
        for p in &callee.params {
            ptys.push(resolve_ty(p, &callee_env)?);
        }
        let rty = resolve_ty(&callee.result, &callee_env)?;
        let sym = self.parent.enqueue_func(fn_id, concrete_gargs)?;
        Ok((sym, ptys, rty))
    }

    fn lower_call(
        &mut self,
        dst: u64,
        func_ref: &FunctionRef,
        args: &[Operand],
    ) -> Result<(), CodegenError> {
        enum CalleeTarget {
            Direct(String),
            Indirect(Operand),
        }

        let (target, param_tys, result_ty) = match func_ref {
            FunctionRef::Function { id, args: gargs } => {
                let mut concrete_gargs = Vec::with_capacity(gargs.len());
                for ga in gargs {
                    concrete_gargs.push(self.resolve_generic_arg(ga)?);
                }
                let (sym, ptys, rty) = self.resolve_direct_callee(*id, concrete_gargs)?;
                (CalleeTarget::Direct(sym), ptys, rty)
            }
            FunctionRef::Method {
                witness,
                trait_id,
                index,
                args: more_gargs,
            } => {
                let resolved_witness = self.resolve_generic_arg(witness)?;
                match resolved_witness {
                    ConcreteTerm::Impl {
                        impl_id,
                        args: impl_args,
                    } => {
                        if let Some(imp) =
                            self.parent.program.impls.iter().find(|i| i.id == impl_id)
                        {
                            let (method_fn_id_128, own_indices) =
                                imp.methods.get(*index as usize).ok_or_else(|| {
                                    CodegenError::Unsupported(format!(
                                        "method index {index} out of bounds for impl {impl_id}"
                                    ))
                                })?;
                            let method_fn_id = u64::try_from(*method_fn_id_128).map_err(|_| {
                                CodegenError::Unsupported(format!(
                                    "method fn_id {method_fn_id_128} exceeds u64"
                                ))
                            })?;
                            let imp_env = build_env(&imp.generics, &impl_args)?;
                            let mut full_gargs = Vec::new();
                            for &idx in own_indices {
                                full_gargs.push(
                                    imp_env
                                        .get(idx as usize)
                                        .cloned()
                                        .unwrap_or(ConcreteTerm::Other),
                                );
                            }
                            for ga in more_gargs {
                                full_gargs.push(self.resolve_generic_arg(ga)?);
                            }
                            let (sym, ptys, rty) =
                                self.resolve_direct_callee(method_fn_id, full_gargs)?;
                            (CalleeTarget::Direct(sym), ptys, rty)
                        } else if impl_id == BUILTIN_UNIT_DROP_IMPL_ID
                            && *index == 0
                            && impl_args.is_empty()
                        {
                            // Verified built-in trivial `tuple_drop 0` (`impl Drop for ()`).
                            return Ok(());
                        } else {
                            return Err(CodegenError::Unsupported(format!(
                                "unresolved method call on impl {impl_id:#x} trait {trait_id} index {index}"
                            )));
                        }
                    }
                    other => {
                        return Err(CodegenError::Unsupported(format!(
                            "unsupported method witness {other:?}"
                        )));
                    }
                }
            }
            FunctionRef::Indirect(op) | FunctionRef::IndirectC(op) => {
                let mut ptys = Vec::with_capacity(args.len());
                for a in args {
                    ptys.push(self.operand_ty(a)?);
                }
                let rty = self.local_ty(dst)?.clone();
                (CalleeTarget::Indirect(op.clone()), ptys, rty)
            }
        };

        if args.len() != param_tys.len() {
            return Err(CodegenError::Unsupported(format!(
                "call arity mismatch: callee expects {} argument(s), got {}",
                param_tys.len(),
                args.len()
            )));
        }

        let sig = compute_signature(&param_tys, &result_ty, self.parent.layouts)?;
        let dst_off = self.local_offset(dst)?;

        // 1. Place stack arguments first (spilled >8 GP or >8 FP args).
        for (arg, param) in args.iter().zip(&sig.params) {
            if let ArgLocation::Stack(off) = param.loc {
                match param.class {
                    AbiClass::ZeroSized => {}
                    AbiClass::IntScalar { signed, .. } => {
                        self.load_int_operand(arg, Reg::X9, signed)?;
                        emit_store_int_slot(self.parent.asm, Reg::X9, off, 8);
                    }
                    AbiClass::FloatScalar(w) => {
                        self.load_fp_operand(arg, VReg::V0, w, Reg::X9)?;
                        emit_store_fp_slot(self.parent.asm, VReg::V0, off, w);
                    }
                    AbiClass::Indirect { .. } => {
                        self.load_indirect_arg_addr(arg, Reg::X9)?;
                        emit_store_int_slot(self.parent.asm, Reg::X9, off, 8);
                    }
                }
            }
        }

        // 2. If indirect return, pass `&dst_slot` in `x8`.
        if sig.result_class.is_indirect() {
            emit_slot_addr(self.parent.asm, Reg::X8, dst_off);
        }

        // 3. Load FP register arguments (`v0..v7`).
        for (arg, param) in args.iter().zip(&sig.params) {
            if let (AbiClass::FloatScalar(w), ArgLocation::FpReg(v)) = (param.class, param.loc) {
                self.load_fp_operand(arg, v, w, Reg::X9)?;
            }
        }

        // 4. Load GP register arguments (`x0..x7`).
        //    Loading from stack slots only touches x16/x17, so x0..x7 never clobber one another.
        for (arg, param) in args.iter().zip(&sig.params) {
            if let ArgLocation::GpReg(r) = param.loc {
                match param.class {
                    AbiClass::IntScalar { signed, .. } => {
                        self.load_int_operand(arg, r, signed)?;
                    }
                    AbiClass::Indirect { .. } => {
                        self.load_indirect_arg_addr(arg, r)?;
                    }
                    _ => {}
                }
            }
        }

        // 5. Emit call instruction.
        match target {
            CalleeTarget::Direct(sym) => {
                self.parent.asm.bl_sym(sym);
            }
            CalleeTarget::Indirect(fn_ptr_op) => {
                self.load_int_operand(&fn_ptr_op, Reg::X15, false)?;
                self.parent.asm.blr(Reg::X15);
            }
        }

        // 6. Store scalar return value into `dst` slot.
        match sig.result_class {
            AbiClass::ZeroSized | AbiClass::Indirect { .. } => {}
            AbiClass::IntScalar { size, .. } => {
                emit_store_int_slot(self.parent.asm, Reg::X0, dst_off, size);
            }
            AbiClass::FloatScalar(w) => {
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
        }

        Ok(())
    }

    fn load_indirect_arg_addr(&mut self, arg: &Operand, dst: Reg) -> Result<(), CodegenError> {
        match arg {
            Operand::Copy(local) => {
                let off = self.local_offset(*local)?;
                emit_slot_addr(self.parent.asm, dst, off);
                Ok(())
            }
            Operand::Constant { ty, .. } => Err(CodegenError::Unsupported(format!(
                "passing non-local aggregate constant {ty:?} by indirect ABI"
            ))),
        }
    }

    fn resolve_generic_arg(&self, ga: &GenericArg) -> Result<ConcreteTerm, CodegenError> {
        match ga {
            GenericArg::Known(idx) => self.env.get(*idx as usize).cloned().ok_or_else(|| {
                CodegenError::Unsupported(format!("generic arg index {idx} out of range"))
            }),
            GenericArg::FromTable(_) | GenericArg::TablePart { .. } => {
                Err(CodegenError::Unsupported(
                    "dynamic trait table generic args not yet supported".into(),
                ))
            }
        }
    }

    /// Evaluate a `Place` into its runtime memory address in `dst_reg` and return its concrete `Ty`.
    /// Clobbers `x11` and `x13` internally if `ElementOf`/`Further` are present; preserves `dst_reg`.
    fn eval_place(&mut self, place: &Place, dst_reg: Reg) -> Result<(Reg, Ty), CodegenError> {
        match place {
            Place::Deref { pointer, ty } => {
                let resolved_ty = self.resolve(ty)?;
                self.load_int_operand(pointer, dst_reg, false)?;
                Ok((dst_reg, resolved_ty))
            }
            Place::FieldOf {
                place: inner,
                variant,
                index,
            } => {
                let (addr, base_ty) = self.eval_place(inner, dst_reg)?;
                let (off, field_ty) =
                    match &base_ty {
                        Ty::Named(type_id) => {
                            let off = self
                                .parent
                                .layouts
                                .field_offset(&base_ty, *variant, *index)?;
                            let td = self.parent.resolved_types.get(type_id).ok_or(
                                CodegenError::Layout(rattle_arm_mir::LayoutError::UnknownType(
                                    *type_id,
                                )),
                            )?;
                            let fty = td
                                .variants
                                .get(*variant as usize)
                                .and_then(|v| v.get(*index as usize))
                                .ok_or(CodegenError::Layout(
                                    rattle_arm_mir::LayoutError::InvalidField {
                                        type_id: *type_id,
                                        variant: *variant,
                                        field: *index,
                                    },
                                ))?
                                .clone();
                            (off, fty)
                        }
                        Ty::Array(elem, _) | Ty::Simd(elem, _) => {
                            let el = self.parent.layouts.layout_of(elem)?;
                            ((*index) * el.size, (**elem).clone())
                        }
                        other => {
                            return Err(CodegenError::Unsupported(format!(
                                "FieldOf on non-aggregate type {other:?}"
                            )));
                        }
                    };
                emit_add_imm_any(self.parent.asm, addr, addr, off);
                Ok((addr, field_ty))
            }
            Place::ElementOf {
                place: inner,
                index,
            } => {
                let (addr, base_ty) = self.eval_place(inner, dst_reg)?;
                let elem_ty = match &base_ty {
                    Ty::Array(e, _) | Ty::Simd(e, _) => (**e).clone(),
                    other => {
                        return Err(CodegenError::Unsupported(format!(
                            "ElementOf on non-array type {other:?}"
                        )));
                    }
                };
                let elem_size = self.parent.layouts.layout_of(&elem_ty)?.size;
                self.load_int_operand(index, Reg::X11, false)?;
                if elem_size != 1 {
                    self.parent.asm.emit_imm64(Reg::X13, elem_size);
                    self.parent
                        .asm
                        .mul(Width::W64, Reg::X11, Reg::X11, Reg::X13);
                }
                self.parent.asm.add_reg(Width::W64, addr, addr, Reg::X11);
                Ok((addr, elem_ty))
            }
            Place::Further {
                place: inner,
                count,
            } => {
                let (addr, base_ty) = self.eval_place(inner, dst_reg)?;
                let elem_size = self.parent.layouts.layout_of(&base_ty)?.size;
                let count_ty = self.operand_ty(count)?;
                self.load_int_operand(count, Reg::X11, is_signed_int(&count_ty))?;
                if elem_size != 1 {
                    self.parent.asm.emit_imm64(Reg::X13, elem_size);
                    self.parent
                        .asm
                        .mul(Width::W64, Reg::X11, Reg::X11, Reg::X13);
                }
                self.parent.asm.add_reg(Width::W64, addr, addr, Reg::X11);
                Ok((addr, base_ty))
            }
            Place::Unaligned(inner) => self.eval_place(inner, dst_reg),
        }
    }

    fn lower_assign(&mut self, dst: u64, rvalue: &Rvalue) -> Result<(), CodegenError> {
        let dst_off = self.local_offset(dst)?;
        let dst_ty = self.local_ty(dst)?.clone();

        match rvalue {
            Rvalue::Operand(op) => self.store_operand_to_mem(op, Reg::SP, dst_off),

            Rvalue::Unary { op, ty, operand } => {
                let rty = self.resolve(ty)?;
                let dst_size = self.parent.layouts.layout_of(&dst_ty)?.size;
                self.lower_unary(dst_off, dst_size, *op, &rty, operand)
            }

            Rvalue::Binary {
                op,
                ty,
                left,
                right,
            } => {
                let rty = self.resolve(ty)?;
                self.lower_binary(dst_off, *op, &rty, left, right)
            }

            Rvalue::MulAdd { ty, a, b, c, .. } => {
                let rty = self.resolve(ty)?;
                let w = float_width(&rty).ok_or_else(|| {
                    CodegenError::Unsupported(format!("MulAdd on non-float type {rty:?}"))
                })?;
                self.load_fp_operand(a, VReg::V0, w, Reg::X9)?;
                self.load_fp_operand(b, VReg::V1, w, Reg::X9)?;
                self.load_fp_operand(c, VReg::V2, w, Reg::X9)?;
                self.parent
                    .asm
                    .fmadd(w, VReg::V0, VReg::V0, VReg::V1, VReg::V2);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
                Ok(())
            }

            Rvalue::Cast { from, to, operand } => {
                let rfrom = self.resolve(from)?;
                let rto = self.resolve(to)?;
                self.lower_cast(dst_off, &rfrom, &rto, operand, CastKind::Exact)
            }
            Rvalue::TruncatingCast { from, to, operand } => {
                let rfrom = self.resolve(from)?;
                let rto = self.resolve(to)?;
                self.lower_cast(dst_off, &rfrom, &rto, operand, CastKind::Truncating)
            }
            Rvalue::SaturatingCast { from, to, operand } => {
                let rfrom = self.resolve(from)?;
                let rto = self.resolve(to)?;
                self.lower_cast(dst_off, &rfrom, &rto, operand, CastKind::Saturating)
            }
            Rvalue::RoundingCast {
                from, to, operand, ..
            } => {
                let rfrom = self.resolve(from)?;
                let rto = self.resolve(to)?;
                self.lower_cast(dst_off, &rfrom, &rto, operand, CastKind::Rounding)
            }
            Rvalue::BitCast { from, to, operand } => {
                let rfrom = self.resolve(from)?;
                let rto = self.resolve(to)?;
                self.lower_cast(dst_off, &rfrom, &rto, operand, CastKind::BitCast)
            }
            Rvalue::ChooseBits { format, operand } => {
                let w = match format {
                    FloatFormat::F32 => FpWidth::F32,
                    FloatFormat::F64 => FpWidth::F64,
                };
                self.load_fp_operand(operand, VReg::V0, w, Reg::X9)?;
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
                Ok(())
            }

            Rvalue::Construct {
                ty,
                variant,
                fields,
            } => {
                let rty = self.resolve(ty)?;
                // Write enum discriminant tag if multi-variant or explicit tag.
                if let Ty::Named(type_id) = &rty {
                    let td =
                        self.parent
                            .resolved_types
                            .get(type_id)
                            .ok_or(CodegenError::Layout(
                                rattle_arm_mir::LayoutError::UnknownType(*type_id),
                            ))?;
                    if td.has_tag() {
                        let el = self.parent.layouts.enum_layout(*type_id)?;
                        let tag_size = require_scalar_int_size(el.tag_size, "Construct enum tag")?;
                        let tag_val = td.discriminant_value(*variant) as u64;
                        self.parent.asm.emit_imm64(Reg::X9, tag_val);
                        emit_store_int_slot(
                            self.parent.asm,
                            Reg::X9,
                            dst_off + el.tag_offset,
                            tag_size,
                        );
                    }
                }
                for (i, field_op) in fields.iter().enumerate() {
                    let field_off = match &rty {
                        Ty::Named(_) => {
                            self.parent.layouts.field_offset(&rty, *variant, i as u64)?
                        }
                        Ty::Array(elem, _) | Ty::Simd(elem, _) => {
                            let el = self.parent.layouts.layout_of(elem)?;
                            (i as u64) * el.size
                        }
                        _ => 0,
                    };
                    self.store_operand_to_mem(field_op, Reg::SP, dst_off + field_off)?;
                }
                Ok(())
            }

            Rvalue::Extract {
                operand,
                variant,
                index,
            } => {
                let Operand::Copy(src_local) = operand else {
                    return Err(CodegenError::Unsupported(
                        "Extract from non-local operand".into(),
                    ));
                };
                let src_ty = self.local_ty(*src_local)?.clone();
                let src_off = self.local_offset(*src_local)?;
                let field_off = match &src_ty {
                    Ty::Named(_) => self
                        .parent
                        .layouts
                        .field_offset(&src_ty, *variant, *index)?,
                    Ty::Array(elem, _) | Ty::Simd(elem, _) => {
                        let el = self.parent.layouts.layout_of(elem)?;
                        (*index) * el.size
                    }
                    other => {
                        return Err(CodegenError::Unsupported(format!(
                            "Extract from non-aggregate type {other:?}"
                        )));
                    }
                };
                let dst_layout = self.parent.layouts.layout_of(&dst_ty)?;
                if dst_layout.size > 0 {
                    emit_slot_addr(self.parent.asm, Reg::X9, dst_off);
                    emit_slot_addr(self.parent.asm, Reg::X10, src_off + field_off);
                    emit_memcpy_fixed(self.parent.asm, Reg::X9, Reg::X10, dst_layout.size);
                }
                Ok(())
            }

            Rvalue::VariantOf(operand) => {
                let Operand::Copy(src_local) = operand else {
                    return Err(CodegenError::Unsupported(
                        "VariantOf on non-local operand".into(),
                    ));
                };
                let src_ty = self.local_ty(*src_local)?.clone();
                let src_off = self.local_offset(*src_local)?;
                let dst_size = self.parent.layouts.layout_of(&dst_ty)?.size;
                emit_slot_addr(self.parent.asm, Reg::X12, src_off);
                self.emit_read_variant(Reg::X12, &src_ty, dst_off, dst_size)
            }

            Rvalue::VariantAt(place) => {
                let (addr_reg, place_ty) = self.eval_place(place, Reg::X12)?;
                let dst_size = self.parent.layouts.layout_of(&dst_ty)?.size;
                self.emit_read_variant(addr_reg, &place_ty, dst_off, dst_size)
            }

            Rvalue::Load(place) => {
                let (addr_reg, place_ty) = self.eval_place(place, Reg::X12)?;
                let cls = classify_ty(&place_ty, self.parent.layouts)?;
                match cls {
                    AbiClass::ZeroSized => Ok(()),
                    AbiClass::IntScalar { size, signed } => {
                        emit_load_int_mem(self.parent.asm, Reg::X9, addr_reg, 0, size, signed);
                        emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
                        Ok(())
                    }
                    AbiClass::FloatScalar(w) => {
                        emit_load_fp_mem(self.parent.asm, VReg::V0, addr_reg, 0, w);
                        emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
                        Ok(())
                    }
                    AbiClass::Indirect { size, .. } => {
                        emit_slot_addr(self.parent.asm, Reg::X9, dst_off);
                        emit_memcpy_fixed(self.parent.asm, Reg::X9, addr_reg, size);
                        Ok(())
                    }
                }
            }

            Rvalue::AddressOf(place) => {
                let (addr_reg, _) = self.eval_place(place, Reg::X9)?;
                emit_store_int_slot(self.parent.asm, addr_reg, dst_off, 8);
                Ok(())
            }

            Rvalue::SizeOf(ty) => {
                let rty = self.resolve(ty)?;
                let size = self.parent.layouts.layout_of(&rty)?.size;
                self.parent.asm.emit_imm64(Reg::X9, size);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::AlignOf(ty) => {
                let rty = self.resolve(ty)?;
                let align = self.parent.layouts.layout_of(&rty)?.align;
                self.parent.asm.emit_imm64(Reg::X9, align);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::SizeFrom(ga) => {
                let ConcreteTerm::Type(rty) = self.resolve_generic_arg(ga)? else {
                    return Err(CodegenError::Unsupported(
                        "SizeFrom on non-type generic arg".into(),
                    ));
                };
                let size = self.parent.layouts.layout_of(&rty)?.size;
                self.parent.asm.emit_imm64(Reg::X9, size);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::AlignFrom(ga) => {
                let ConcreteTerm::Type(rty) = self.resolve_generic_arg(ga)? else {
                    return Err(CodegenError::Unsupported(
                        "AlignFrom on non-type generic arg".into(),
                    ));
                };
                let align = self.parent.layouts.layout_of(&rty)?.align;
                self.parent.asm.emit_imm64(Reg::X9, align);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::ConstValue(idx) => {
                let val = match self.env.get(*idx as usize) {
                    Some(ConcreteTerm::Const(n)) => *n,
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "unresolved ConstValue index {idx}"
                        )));
                    }
                };
                self.parent.asm.emit_imm64(Reg::X9, val);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::IsSame(a, b) => {
                let ra = self.resolve_generic_arg(a)?;
                let rb = self.resolve_generic_arg(b)?;
                self.parent
                    .asm
                    .movz(Width::W32, Reg::X9, u16::from(ra == rb), 0);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
                Ok(())
            }

            Rvalue::FunctionPointer(func_ref) => match func_ref {
                FunctionRef::Function { id, args } => {
                    let mut concrete = Vec::with_capacity(args.len());
                    for ga in args {
                        concrete.push(self.resolve_generic_arg(ga)?);
                    }
                    let sym = self.parent.enqueue_func(*id, concrete)?;
                    self.parent.asm.adrp_sym(Reg::X9, &sym);
                    self.parent.asm.add_sym_lo12(Reg::X9, Reg::X9, &sym);
                    emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                    Ok(())
                }
                FunctionRef::Indirect(op) => {
                    self.load_int_operand(op, Reg::X9, false)?;
                    emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                    Ok(())
                }
                _ => Err(CodegenError::Unsupported(format!(
                    "FunctionPointer for {func_ref:?}"
                ))),
            },

            Rvalue::CFunctionPointer(id) => {
                let sym = self.parent.enqueue_func(*id, Vec::new())?;
                self.parent.asm.adrp_sym(Reg::X9, &sym);
                self.parent.asm.add_sym_lo12(Reg::X9, Reg::X9, &sym);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::StaticPointer(id) => {
                let sym = static_sym_name(*id);
                self.parent.asm.adrp_sym(Reg::X9, &sym);
                self.parent.asm.add_sym_lo12(Reg::X9, Reg::X9, &sym);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Rvalue::Intrinsic { intrinsic, args } => {
                self.lower_intrinsic(dst_off, &dst_ty, intrinsic, args)
            }

            Rvalue::TablePointer(_) | Rvalue::ThreadLocalPointer(_) => Err(
                CodegenError::Unsupported(format!("rvalue {rvalue:?} not yet supported")),
            ),
        }
    }

    fn emit_read_variant(
        &mut self,
        base_reg: Reg,
        ty: &Ty,
        dst_off: u64,
        dst_size: u64,
    ) -> Result<(), CodegenError> {
        if dst_size == 0 {
            return Ok(());
        }
        let dst_size = require_scalar_int_size(dst_size, "VariantOf/VariantAt dst")?;
        let Ty::Named(type_id) = ty else {
            // Single-variant aggregate (e.g. array) -> variant 0
            self.parent.asm.movz(Width::W64, Reg::X9, 0, 0);
            emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, dst_size);
            return Ok(());
        };
        let td = self
            .parent
            .resolved_types
            .get(type_id)
            .ok_or(CodegenError::Layout(
                rattle_arm_mir::LayoutError::UnknownType(*type_id),
            ))?;
        let Some(tag_ty) = td.effective_tag_ty() else {
            self.parent.asm.movz(Width::W64, Reg::X9, 0, 0);
            emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, dst_size);
            return Ok(());
        };
        let el = self.parent.layouts.enum_layout(*type_id)?;
        let tag_size = require_scalar_int_size(el.tag_size, "enum tag")?;
        let tag_signed = tag_ty.is_signed();
        emit_load_int_mem(
            self.parent.asm,
            Reg::X9,
            base_reg,
            el.tag_offset,
            tag_size,
            tag_signed,
        );
        if td.repr.discriminants.is_empty() {
            emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, dst_size);
        } else {
            let done = self.parent.asm.new_label();
            self.parent.asm.movz(Width::W64, Reg::X11, 0, 0);
            for v_idx in 0..td.variants.len() {
                let disc = td.discriminant_value(v_idx as u64);
                let disc_bits = if tag_signed {
                    i64::try_from(disc as i128).map(|v| v as u64).map_err(|_| {
                        CodegenError::Unsupported(format!(
                            "enum discriminant {} exceeds i64",
                            disc as i128
                        ))
                    })?
                } else {
                    u64::try_from(disc).map_err(|_| {
                        CodegenError::Unsupported(format!("enum discriminant {disc} exceeds u64"))
                    })?
                };
                self.parent.asm.emit_imm64(Reg::X10, disc_bits);
                self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X10);
                let next = self.parent.asm.new_label();
                self.parent.asm.b_cond(Cond::Ne, next);
                self.parent.asm.emit_imm64(Reg::X11, v_idx as u64);
                self.parent.asm.b(done);
                self.parent.asm.bind(next);
            }
            self.parent.asm.bind(done);
            emit_store_int_slot(self.parent.asm, Reg::X11, dst_off, dst_size);
        }
        Ok(())
    }

    fn lower_unary(
        &mut self,
        dst_off: u64,
        dst_size: u64,
        op: UnaryOp,
        ty: &Ty,
        operand: &Operand,
    ) -> Result<(), CodegenError> {
        // Floating-point unary ops
        if let Some(fp_w) = float_width(ty) {
            self.load_fp_operand(operand, VReg::V0, fp_w, Reg::X9)?;
            match op {
                UnaryOp::Neg => {
                    self.parent.asm.fneg(fp_w, VReg::V0, VReg::V0);
                    emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, fp_w);
                }
                UnaryOp::Abs(_) => {
                    self.parent.asm.fabs(fp_w, VReg::V0, VReg::V0);
                    emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, fp_w);
                }
                UnaryOp::Sqrt(_) => {
                    self.parent.asm.fsqrt(fp_w, VReg::V0, VReg::V0);
                    emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, fp_w);
                }
                UnaryOp::ToWhole(_, rounding) => {
                    match rounding {
                        Rounding::TowardZero => self.parent.asm.frintz(fp_w, VReg::V0, VReg::V0),
                        Rounding::TowardNegative => {
                            self.parent.asm.frintm(fp_w, VReg::V0, VReg::V0)
                        }
                        Rounding::TowardPositive => {
                            self.parent.asm.frintp(fp_w, VReg::V0, VReg::V0)
                        }
                        Rounding::TiesAway => self.parent.asm.frinta(fp_w, VReg::V0, VReg::V0),
                        Rounding::TiesEven => self.parent.asm.frintn(fp_w, VReg::V0, VReg::V0),
                    }
                    emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, fp_w);
                }
                UnaryOp::IsNan => {
                    self.parent.asm.fcmp(fp_w, VReg::V0, VReg::V0);
                    self.parent.asm.cset(Width::W32, Reg::X9, Cond::Vs);
                    emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
                }
                UnaryOp::Canonical => {
                    self.parent.asm.fcmp(fp_w, VReg::V0, VReg::V0);
                    match fp_w {
                        FpWidth::F32 => {
                            self.parent.asm.emit_imm32(Reg::X9, 0x7FC0_0000);
                            self.parent
                                .asm
                                .fmov_gp_to_fp(FpWidth::F32, VReg::V1, Reg::X9);
                        }
                        FpWidth::F64 => {
                            self.parent.asm.emit_imm64(Reg::X9, 0x7FF8_0000_0000_0000);
                            self.parent
                                .asm
                                .fmov_gp_to_fp(FpWidth::F64, VReg::V1, Reg::X9);
                        }
                    }
                    self.parent
                        .asm
                        .fcsel(fp_w, VReg::V0, VReg::V1, VReg::V0, Cond::Vs);
                    emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, fp_w);
                }
                _ => {
                    return Err(CodegenError::Unsupported(format!(
                        "float unary op {op:?} on {ty:?}"
                    )));
                }
            }
            return Ok(());
        }

        // Bool unary op
        if matches!(ty, Ty::Bool) {
            self.load_int_operand(operand, Reg::X9, false)?;
            match op {
                UnaryOp::Not => {
                    self.parent.asm.movz(Width::W32, Reg::X10, 1, 0);
                    self.parent.asm.eor(Width::W32, Reg::X9, Reg::X9, Reg::X10);
                    emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
                    return Ok(());
                }
                _ => {
                    return Err(CodegenError::Unsupported(format!("bool unary op {op:?}")));
                }
            }
        }

        // Integer unary ops
        let layout = self.parent.layouts.layout_of(ty)?;
        let size = require_scalar_int_size(layout.size, "integer unary op")?;
        let store_size = require_scalar_int_size(dst_size, "integer unary op dst")?;
        let bits = (size * 8) as u32;
        let signed = is_signed_int(ty);
        let w = if size <= 4 { Width::W32 } else { Width::W64 };

        match op {
            UnaryOp::Neg => {
                self.load_int_operand(operand, Reg::X9, signed)?;
                self.parent.asm.neg(w, Reg::X9, Reg::X9);
            }
            UnaryOp::Not => {
                self.load_int_operand(operand, Reg::X9, false)?;
                self.parent.asm.mvn(w, Reg::X9, Reg::X9);
            }
            UnaryOp::Abs(mode) => {
                self.load_int_operand(operand, Reg::X9, true)?;
                if mode == Mode::Saturating {
                    let (min_val, max_val) = signed_bounds(size);
                    self.parent.asm.emit_imm64(Reg::X10, min_val);
                    self.parent.asm.emit_imm64(Reg::X11, max_val);
                    self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X10);
                    let not_min = self.parent.asm.new_label();
                    let done = self.parent.asm.new_label();
                    self.parent.asm.b_cond(Cond::Ne, not_min);
                    self.parent.asm.mov(Width::W64, Reg::X9, Reg::X11);
                    self.parent.asm.b(done);
                    self.parent.asm.bind(not_min);
                    self.parent.asm.cmp_imm(Width::W64, Reg::X9, 0, false);
                    self.parent
                        .asm
                        .csneg(Width::W64, Reg::X9, Reg::X9, Reg::X9, Cond::Ge);
                    self.parent.asm.bind(done);
                } else {
                    self.parent.asm.cmp_imm(w, Reg::X9, 0, false);
                    self.parent
                        .asm
                        .csneg(w, Reg::X9, Reg::X9, Reg::X9, Cond::Ge);
                }
            }
            UnaryOp::LeadingZeros => {
                self.load_int_operand(operand, Reg::X9, false)?;
                self.parent.asm.clz(w, Reg::X9, Reg::X9);
                if bits < 32 {
                    self.parent.asm.sub_imm(
                        Width::W32,
                        Reg::X9,
                        Reg::X9,
                        (32 - bits) as u16,
                        false,
                    );
                }
            }
            UnaryOp::TrailingZeros => {
                self.load_int_operand(operand, Reg::X9, false)?;
                if bits < 32 {
                    self.parent.asm.emit_imm32(Reg::X10, 1u32 << bits);
                    self.parent.asm.orr(Width::W32, Reg::X9, Reg::X9, Reg::X10);
                }
                self.parent.asm.rbit(w, Reg::X9, Reg::X9);
                self.parent.asm.clz(w, Reg::X9, Reg::X9);
            }
            UnaryOp::CountOnes => {
                self.load_int_operand(operand, Reg::X9, false)?;
                emit_popcount64(self.parent.asm, Reg::X9, Reg::X9, Reg::X10, Reg::X11);
            }
            UnaryOp::SwapBytes => {
                self.load_int_operand(operand, Reg::X9, false)?;
                match size {
                    1 => {}
                    2 => {
                        self.parent.asm.rev16(Width::W32, Reg::X9, Reg::X9);
                        self.parent.asm.uxth(Reg::X9, Reg::X9);
                    }
                    4 => self.parent.asm.rev(Width::W32, Reg::X9, Reg::X9),
                    8 => self.parent.asm.rev(Width::W64, Reg::X9, Reg::X9),
                    _ => unreachable!(),
                }
            }
            UnaryOp::ReverseBits => {
                self.load_int_operand(operand, Reg::X9, false)?;
                self.parent.asm.rbit(w, Reg::X9, Reg::X9);
                if bits < 32 {
                    self.parent
                        .asm
                        .lsr_imm(Width::W32, Reg::X9, Reg::X9, (32 - bits) as u8);
                }
            }
            _ => {
                return Err(CodegenError::Unsupported(format!(
                    "integer unary op {op:?} on {ty:?}"
                )));
            }
        }

        emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, store_size);
        Ok(())
    }

    fn lower_binary(
        &mut self,
        dst_off: u64,
        op: BinaryOp,
        ty: &Ty,
        left: &Operand,
        right: &Operand,
    ) -> Result<(), CodegenError> {
        // Floating-point binary ops
        if let Some(fp_w) = float_width(ty) {
            return self.lower_float_binary(dst_off, op, fp_w, left, right);
        }

        // Bool binary ops
        if matches!(ty, Ty::Bool) {
            self.load_int_operand(left, Reg::X9, false)?;
            self.load_int_operand(right, Reg::X10, false)?;
            match op {
                BinaryOp::BitAnd => self.parent.asm.and(Width::W32, Reg::X9, Reg::X9, Reg::X10),
                BinaryOp::BitOr => self.parent.asm.orr(Width::W32, Reg::X9, Reg::X9, Reg::X10),
                BinaryOp::BitXor => self.parent.asm.eor(Width::W32, Reg::X9, Reg::X9, Reg::X10),
                BinaryOp::BitNand => {
                    self.parent.asm.and(Width::W32, Reg::X9, Reg::X9, Reg::X10);
                    self.parent.asm.movz(Width::W32, Reg::X11, 1, 0);
                    self.parent.asm.eor(Width::W32, Reg::X9, Reg::X9, Reg::X11);
                }
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => {
                    self.parent.asm.cmp_reg(Width::W32, Reg::X9, Reg::X10);
                    let cond = int_cmp_cond(op, false);
                    self.parent.asm.cset(Width::W32, Reg::X9, cond);
                }
                _ => {
                    return Err(CodegenError::Unsupported(format!("bool binary op {op:?}")));
                }
            }
            emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
            return Ok(());
        }

        // Integer & pointer binary ops
        let layout = self.parent.layouts.layout_of(ty)?;
        let size = require_scalar_int_size(layout.size, "integer binary op")?;
        let bits = (size * 8) as u32;
        let signed = is_signed_int(ty);
        let w = if size <= 4 { Width::W32 } else { Width::W64 };

        // Shifts/rotates allow a different integer type on the RHS.
        let is_shift_like = matches!(
            op,
            BinaryOp::Shl(_) | BinaryOp::Shr(_) | BinaryOp::RotateLeft | BinaryOp::RotateRight
        );
        self.load_int_operand(left, Reg::X9, signed)?;
        if is_shift_like {
            let rty = self.operand_ty(right)?;
            self.load_int_operand(right, Reg::X10, is_signed_int(&rty))?;
        } else {
            self.load_int_operand(right, Reg::X10, signed)?;
        }

        match op {
            BinaryOp::Add(Mode::Saturating)
            | BinaryOp::Sub(Mode::Saturating)
            | BinaryOp::Mul(Mode::Saturating) => {
                self.emit_sat_add_sub_mul(op, size, signed);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Add(_) => {
                self.parent.asm.add_reg(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Sub(_) => {
                self.parent.asm.sub_reg(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Mul(_) => {
                self.parent.asm.mul(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Div(mode) => {
                if signed {
                    if mode == Mode::Saturating {
                        // Signed saturating MIN / -1 -> MAX (hardware sdiv wraps to MIN / +128).
                        self.parent.asm.sdiv(w, Reg::X11, Reg::X9, Reg::X10);
                        let (min_v, max_v) = signed_bounds(size);
                        let done = self.parent.asm.new_label();
                        self.parent.asm.emit_imm64(Reg::X12, min_v);
                        self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X12);
                        self.parent.asm.b_cond(Cond::Ne, done);
                        self.parent.asm.cmn_imm(Width::W64, Reg::X10, 1, false);
                        self.parent.asm.b_cond(Cond::Ne, done);
                        self.parent.asm.emit_imm64(Reg::X11, max_v);
                        self.parent.asm.bind(done);
                        self.parent.asm.mov(Width::W64, Reg::X9, Reg::X11);
                    } else {
                        self.parent.asm.sdiv(w, Reg::X9, Reg::X9, Reg::X10);
                    }
                } else {
                    self.parent.asm.udiv(w, Reg::X9, Reg::X9, Reg::X10);
                }
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Rem(_) => {
                if signed {
                    self.parent.asm.sdiv(w, Reg::X11, Reg::X9, Reg::X10);
                } else {
                    self.parent.asm.udiv(w, Reg::X11, Reg::X9, Reg::X10);
                }
                self.parent
                    .asm
                    .msub(w, Reg::X9, Reg::X11, Reg::X10, Reg::X9);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Min(_) | BinaryOp::Minimum(_) => {
                self.parent.asm.cmp_reg(w, Reg::X9, Reg::X10);
                let cond = if signed { Cond::Lt } else { Cond::Lo };
                self.parent.asm.csel(w, Reg::X9, Reg::X9, Reg::X10, cond);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Max(_) | BinaryOp::Maximum(_) => {
                self.parent.asm.cmp_reg(w, Reg::X9, Reg::X10);
                let cond = if signed { Cond::Gt } else { Cond::Hi };
                self.parent.asm.csel(w, Reg::X9, Reg::X9, Reg::X10, cond);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::BitAnd => {
                self.parent.asm.and(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::BitOr => {
                self.parent.asm.orr(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::BitXor => {
                self.parent.asm.eor(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::BitNand => {
                self.parent.asm.and(w, Reg::X9, Reg::X9, Reg::X10);
                self.parent.asm.mvn(w, Reg::X9, Reg::X9);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Shl(_) => {
                if bits < 32 {
                    self.parent.asm.emit_imm32(Reg::X11, bits - 1);
                    self.parent
                        .asm
                        .and(Width::W32, Reg::X10, Reg::X10, Reg::X11);
                }
                self.parent.asm.lslv(w, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Shr(_) => {
                if bits < 32 {
                    self.parent.asm.emit_imm32(Reg::X11, bits - 1);
                    self.parent
                        .asm
                        .and(Width::W32, Reg::X10, Reg::X10, Reg::X11);
                }
                if signed {
                    self.parent.asm.asrv(w, Reg::X9, Reg::X9, Reg::X10);
                } else {
                    self.parent.asm.lsrv(w, Reg::X9, Reg::X9, Reg::X10);
                }
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::RotateRight => {
                if bits >= 32 {
                    self.parent.asm.rorv(w, Reg::X9, Reg::X9, Reg::X10);
                } else {
                    self.emit_sub32_rotate(bits, false);
                }
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::RotateLeft => {
                if bits >= 32 {
                    self.parent.asm.neg(w, Reg::X10, Reg::X10);
                    self.parent.asm.rorv(w, Reg::X9, Reg::X9, Reg::X10);
                } else {
                    self.emit_sub32_rotate(bits, true);
                }
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                self.parent.asm.cmp_reg(w, Reg::X9, Reg::X10);
                let cond = int_cmp_cond(op, signed);
                self.parent.asm.cset(Width::W32, Reg::X9, cond);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
            }
            BinaryOp::ThreeWay => {
                self.parent.asm.cmp_reg(w, Reg::X9, Reg::X10);
                let (gt_c, lt_c) = if signed {
                    (Cond::Gt, Cond::Lt)
                } else {
                    (Cond::Hi, Cond::Lo)
                };
                self.parent.asm.cset(Width::W32, Reg::X11, gt_c);
                self.parent.asm.cset(Width::W32, Reg::X12, lt_c);
                self.parent
                    .asm
                    .sub_reg(Width::W32, Reg::X9, Reg::X11, Reg::X12);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
            }
            _ => {
                return Err(CodegenError::Unsupported(format!(
                    "integer binary op {op:?} on {ty:?}"
                )));
            }
        }
        Ok(())
    }

    fn emit_sub32_rotate(&mut self, bits: u32, left: bool) {
        // Zero-extend x9 to `bits`.
        let mask = (1u32 << bits) - 1;
        self.parent.asm.emit_imm32(Reg::X11, mask);
        self.parent.asm.and(Width::W32, Reg::X9, Reg::X9, Reg::X11);
        // s = amount & (bits - 1)
        self.parent.asm.emit_imm32(Reg::X11, bits - 1);
        self.parent
            .asm
            .and(Width::W32, Reg::X10, Reg::X10, Reg::X11);
        // inv = (bits - s) & (bits - 1)  (Wait: if s == 0, shift by `bits` would be 0 if we guard)
        let done = self.parent.asm.new_label();
        self.parent.asm.cbz(Width::W32, Reg::X10, done);
        self.parent.asm.emit_imm32(Reg::X12, bits);
        self.parent
            .asm
            .sub_reg(Width::W32, Reg::X12, Reg::X12, Reg::X10);
        if left {
            self.parent
                .asm
                .lslv(Width::W32, Reg::X11, Reg::X9, Reg::X10);
            self.parent
                .asm
                .lsrv(Width::W32, Reg::X13, Reg::X9, Reg::X12);
        } else {
            self.parent
                .asm
                .lsrv(Width::W32, Reg::X11, Reg::X9, Reg::X10);
            self.parent
                .asm
                .lslv(Width::W32, Reg::X13, Reg::X9, Reg::X12);
        }
        self.parent.asm.orr(Width::W32, Reg::X9, Reg::X11, Reg::X13);
        self.parent.asm.bind(done);
    }

    /// Clamp signed 64-bit value in `x9` to `[min_v, max_v]`. Clobbers `x10`, `x11`.
    fn emit_clamp_signed(&mut self, min_v: u64, max_v: u64) {
        self.parent.asm.emit_imm64(Reg::X10, min_v);
        self.parent.asm.emit_imm64(Reg::X11, max_v);
        self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X10);
        self.parent
            .asm
            .csel(Width::W64, Reg::X9, Reg::X10, Reg::X9, Cond::Lt);
        self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X11);
        self.parent
            .asm
            .csel(Width::W64, Reg::X9, Reg::X11, Reg::X9, Cond::Gt);
    }

    /// Clamp unsigned 64-bit value in `x9` to `<= max_v`. Clobbers `x10`.
    fn emit_clamp_unsigned_max(&mut self, max_v: u64) {
        self.parent.asm.emit_imm64(Reg::X10, max_v);
        self.parent.asm.cmp_reg(Width::W64, Reg::X9, Reg::X10);
        self.parent
            .asm
            .csel(Width::W64, Reg::X9, Reg::X10, Reg::X9, Cond::Hi);
    }

    fn emit_sat_add_sub_mul(&mut self, op: BinaryOp, size: u64, signed: bool) {
        // Unsigned subtraction works identically for all widths 1, 2, 4, 8 since x9/x10 are zero-extended.
        if !signed && matches!(op, BinaryOp::Sub(_)) {
            self.parent
                .asm
                .subs_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10);
            self.parent
                .asm
                .csel(Width::W64, Reg::X9, Reg::XZR, Reg::X9, Cond::Lo);
            return;
        }

        if size <= 4 {
            // Compute in 64-bit without overflow and clamp with signedness-appropriate comparisons.
            match op {
                BinaryOp::Add(_) => self
                    .parent
                    .asm
                    .add_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10),
                BinaryOp::Sub(_) => self
                    .parent
                    .asm
                    .sub_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10),
                BinaryOp::Mul(_) => self.parent.asm.mul(Width::W64, Reg::X9, Reg::X9, Reg::X10),
                _ => unreachable!(),
            }
            if signed {
                let (min_v, max_v) = signed_bounds(size);
                self.emit_clamp_signed(min_v, max_v);
            } else {
                // Unsigned Add/Mul of <=32-bit operands fits in u64 without wrap; clamp upper bound with Cond::Hi.
                self.emit_clamp_unsigned_max(unsigned_max(size));
            }
            return;
        }

        // 64-bit saturating add/sub/mul
        match (op, signed) {
            (BinaryOp::Add(_), false) => {
                self.parent
                    .asm
                    .adds_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10);
                self.parent.asm.movn(Width::W64, Reg::X11, 0, 0);
                self.parent
                    .asm
                    .csel(Width::W64, Reg::X9, Reg::X11, Reg::X9, Cond::Hs);
            }
            (BinaryOp::Add(_), true) | (BinaryOp::Sub(_), true) => {
                if matches!(op, BinaryOp::Add(_)) {
                    self.parent
                        .asm
                        .adds_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10);
                } else {
                    self.parent
                        .asm
                        .subs_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10);
                }
                let ok = self.parent.asm.new_label();
                self.parent.asm.b_cond(Cond::Vc, ok);
                // If wrapped result is negative (top bit 1), overflowed positive -> i64::MAX; else i64::MIN.
                self.parent.asm.emit_imm64(Reg::X11, i64::MAX as u64);
                self.parent.asm.emit_imm64(Reg::X12, i64::MIN as u64);
                self.parent.asm.cmp_imm(Width::W64, Reg::X9, 0, false);
                self.parent
                    .asm
                    .csel(Width::W64, Reg::X9, Reg::X11, Reg::X12, Cond::Lt);
                self.parent.asm.bind(ok);
            }
            (BinaryOp::Mul(_), false) => {
                self.parent.asm.mul(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                self.parent.asm.umulh(Reg::X12, Reg::X9, Reg::X10);
                self.parent.asm.cmp_imm(Width::W64, Reg::X12, 0, false);
                self.parent.asm.movn(Width::W64, Reg::X13, 0, 0);
                self.parent
                    .asm
                    .csel(Width::W64, Reg::X9, Reg::X13, Reg::X11, Cond::Ne);
            }
            (BinaryOp::Mul(_), true) => {
                self.parent.asm.mul(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                self.parent.asm.smulh(Reg::X12, Reg::X9, Reg::X10);
                self.parent.asm.asr_imm(Width::W64, Reg::X13, Reg::X11, 63);
                self.parent.asm.cmp_reg(Width::W64, Reg::X12, Reg::X13);
                let ok = self.parent.asm.new_label();
                let done = self.parent.asm.new_label();
                self.parent.asm.b_cond(Cond::Eq, ok);
                self.parent.asm.eor(Width::W64, Reg::X12, Reg::X9, Reg::X10);
                self.parent.asm.emit_imm64(Reg::X13, i64::MIN as u64);
                self.parent.asm.emit_imm64(Reg::X14, i64::MAX as u64);
                self.parent.asm.cmp_imm(Width::W64, Reg::X12, 0, false);
                self.parent
                    .asm
                    .csel(Width::W64, Reg::X9, Reg::X13, Reg::X14, Cond::Lt);
                self.parent.asm.b(done);
                self.parent.asm.bind(ok);
                self.parent.asm.mov(Width::W64, Reg::X9, Reg::X11);
                self.parent.asm.bind(done);
            }
            _ => unreachable!(),
        }
    }

    fn lower_float_binary(
        &mut self,
        dst_off: u64,
        op: BinaryOp,
        w: FpWidth,
        left: &Operand,
        right: &Operand,
    ) -> Result<(), CodegenError> {
        self.load_fp_operand(left, VReg::V0, w, Reg::X9)?;
        self.load_fp_operand(right, VReg::V1, w, Reg::X9)?;

        match op {
            BinaryOp::Add(_) => {
                self.parent.asm.fadd(w, VReg::V0, VReg::V0, VReg::V1);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Sub(_) => {
                self.parent.asm.fsub(w, VReg::V0, VReg::V0, VReg::V1);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Mul(_) => {
                self.parent.asm.fmul(w, VReg::V0, VReg::V0, VReg::V1);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Div(_) => {
                self.parent.asm.fdiv(w, VReg::V0, VReg::V0, VReg::V1);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Rem(_) => {
                // Exact IEEE 754 fmod via bit-level binary long division (f32 widens losslessly to f64).
                match w {
                    FpWidth::F64 => {
                        emit_fmod64(self.parent.asm);
                    }
                    FpWidth::F32 => {
                        self.parent
                            .asm
                            .fcvt(FpWidth::F64, FpWidth::F32, VReg::V0, VReg::V0);
                        self.parent
                            .asm
                            .fcvt(FpWidth::F64, FpWidth::F32, VReg::V1, VReg::V1);
                        emit_fmod64(self.parent.asm);
                        self.parent
                            .asm
                            .fcvt(FpWidth::F32, FpWidth::F64, VReg::V0, VReg::V0);
                    }
                }
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Min(_) => {
                // Preserve first operand on equal zeros (+0.0 vs -0.0) and return the non-NaN
                // operand when one input is NaN.
                self.parent.asm.fcmp(w, VReg::V0, VReg::V1);
                self.parent
                    .asm
                    .fcsel(w, VReg::V2, VReg::V0, VReg::V1, Cond::Ls);
                self.parent.asm.fcmp(w, VReg::V1, VReg::V1);
                self.parent
                    .asm
                    .fcsel(w, VReg::V0, VReg::V0, VReg::V2, Cond::Vs);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Max(_) => {
                // Preserve first operand on equal zeros (+0.0 vs -0.0) and return the non-NaN
                // operand when one input is NaN.
                self.parent.asm.fcmp(w, VReg::V0, VReg::V1);
                self.parent
                    .asm
                    .fcsel(w, VReg::V2, VReg::V0, VReg::V1, Cond::Ge);
                self.parent.asm.fcmp(w, VReg::V1, VReg::V1);
                self.parent
                    .asm
                    .fcsel(w, VReg::V0, VReg::V0, VReg::V2, Cond::Vs);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Minimum(_) => {
                self.parent.asm.fmin(w, VReg::V0, VReg::V0, VReg::V1);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Maximum(_) => {
                self.parent.asm.fmax(w, VReg::V0, VReg::V0, VReg::V1);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::CopySign => {
                let gp_w = match w {
                    FpWidth::F32 => Width::W32,
                    FpWidth::F64 => Width::W64,
                };
                self.parent.asm.fmov_fp_to_gp(w, Reg::X9, VReg::V0);
                self.parent.asm.fmov_fp_to_gp(w, Reg::X10, VReg::V1);
                match w {
                    FpWidth::F32 => {
                        self.parent.asm.emit_imm32(Reg::X11, 0x8000_0000);
                    }
                    FpWidth::F64 => {
                        self.parent.asm.emit_imm64(Reg::X11, 0x8000_0000_0000_0000);
                    }
                }
                self.parent.asm.bic(gp_w, Reg::X9, Reg::X9, Reg::X11);
                self.parent.asm.and(gp_w, Reg::X10, Reg::X10, Reg::X11);
                self.parent.asm.orr(gp_w, Reg::X9, Reg::X9, Reg::X10);
                self.parent.asm.fmov_gp_to_fp(w, VReg::V0, Reg::X9);
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, w);
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                self.parent.asm.fcmp(w, VReg::V0, VReg::V1);
                // NaN-safe AArch64 FP comparison condition codes (NZCV = 0011 on NaN):
                let cond = match op {
                    BinaryOp::Eq => Cond::Eq, // Z == 1
                    BinaryOp::Ne => Cond::Ne, // Z == 0
                    BinaryOp::Lt => Cond::Mi, // N == 1 (false on NaN!)
                    BinaryOp::Le => Cond::Ls, // C == 0 || Z == 1 (false on NaN!)
                    BinaryOp::Gt => Cond::Gt, // Z == 0 && N == V (false on NaN!)
                    BinaryOp::Ge => Cond::Ge, // N == V (false on NaN!)
                    _ => unreachable!(),
                };
                self.parent.asm.cset(Width::W32, Reg::X9, cond);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 1);
            }
            _ => {
                return Err(CodegenError::Unsupported(format!("float binary op {op:?}")));
            }
        }
        Ok(())
    }

    fn lower_cast(
        &mut self,
        dst_off: u64,
        from: &Ty,
        to: &Ty,
        operand: &Operand,
        kind: CastKind,
    ) -> Result<(), CodegenError> {
        let from_fp = float_width(from);
        let to_fp = float_width(to);

        // BitCast: raw bit reinterpretation
        if kind == CastKind::BitCast {
            let from_layout = self.parent.layouts.layout_of(from)?;
            let to_layout = self.parent.layouts.layout_of(to)?;
            if from_layout.size != to_layout.size {
                return Err(CodegenError::Unsupported(format!(
                    "BitCast size mismatch: {from:?} ({}) -> {to:?} ({})",
                    from_layout.size, to_layout.size
                )));
            }
            return self.store_operand_to_mem(operand, Reg::SP, dst_off);
        }

        match (from_fp, to_fp) {
            // Float -> Float
            (Some(fw), Some(tw)) => {
                self.load_fp_operand(operand, VReg::V0, fw, Reg::X9)?;
                if fw != tw {
                    self.parent.asm.fcvt(tw, fw, VReg::V0, VReg::V0);
                }
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, tw);
                Ok(())
            }
            // Int -> Float
            (None, Some(tw)) => {
                let from_signed = is_signed_int(from);
                let from_size = require_scalar_int_size(
                    self.parent.layouts.layout_of(from)?.size,
                    "Int->Float cast",
                )?;
                self.load_int_operand(operand, Reg::X9, from_signed)?;
                let int_w = if from_size <= 4 {
                    Width::W32
                } else {
                    Width::W64
                };
                if from_signed {
                    self.parent.asm.scvtf(tw, int_w, VReg::V0, Reg::X9);
                } else {
                    self.parent.asm.ucvtf(tw, int_w, VReg::V0, Reg::X9);
                }
                emit_store_fp_slot(self.parent.asm, VReg::V0, dst_off, tw);
                Ok(())
            }
            // Float -> Int
            (Some(fw), None) => {
                let to_signed = is_signed_int(to);
                let to_size = require_scalar_int_size(
                    self.parent.layouts.layout_of(to)?.size,
                    "Float->Int cast",
                )?;
                self.load_fp_operand(operand, VReg::V0, fw, Reg::X9)?;
                let int_w = if to_size <= 4 { Width::W32 } else { Width::W64 };
                if to_signed {
                    self.parent.asm.fcvtzs(int_w, fw, Reg::X9, VReg::V0);
                } else {
                    self.parent.asm.fcvtzu(int_w, fw, Reg::X9, VReg::V0);
                }
                if kind == CastKind::Saturating && to_size < 4 {
                    if to_signed {
                        self.parent.asm.sxtw(Reg::X9, Reg::X9);
                        let (min_v, max_v) = signed_bounds(to_size);
                        self.emit_clamp_signed(min_v, max_v);
                    } else {
                        self.emit_clamp_unsigned_max(unsigned_max(to_size));
                    }
                }
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, to_size);
                Ok(())
            }
            // Int/Bool/Ptr -> Int/Bool/Ptr
            (None, None) => {
                let from_signed = is_signed_int(from);
                let to_signed = is_signed_int(to);
                let from_size = self.parent.layouts.layout_of(from)?.size;
                if from_size > 0 {
                    require_scalar_int_size(from_size, "Int->Int cast source")?;
                }
                let to_size = self.parent.layouts.layout_of(to)?.size;
                if to_size > 0 {
                    require_scalar_int_size(to_size, "Int->Int cast target")?;
                }
                self.load_int_operand(operand, Reg::X9, from_signed)?;
                if kind == CastKind::Saturating && to_size > 0 {
                    self.saturate_int_cast(from_signed, to_size, to_signed);
                }
                if matches!(to, Ty::Bool) {
                    self.parent.asm.cmp_imm(Width::W64, Reg::X9, 0, false);
                    self.parent.asm.cset(Width::W32, Reg::X9, Cond::Ne);
                }
                if to_size > 0 {
                    emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, to_size);
                }
                Ok(())
            }
        }
    }

    fn saturate_int_cast(&mut self, from_signed: bool, to_size: u64, to_signed: bool) {
        match (from_signed, to_signed) {
            (true, false) => {
                // Signed -> Unsigned: negative becomes 0; if > max_u, clamp to max_u.
                self.parent.asm.cmp_imm(Width::W64, Reg::X9, 0, false);
                self.parent
                    .asm
                    .csel(Width::W64, Reg::X9, Reg::XZR, Reg::X9, Cond::Lt);
                if to_size < 8 {
                    self.emit_clamp_unsigned_max(unsigned_max(to_size));
                }
            }
            (false, true) => {
                let (_, max_v) = signed_bounds(to_size);
                self.emit_clamp_unsigned_max(max_v);
            }
            (true, true) if to_size < 8 => {
                let (min_v, max_v) = signed_bounds(to_size);
                self.emit_clamp_signed(min_v, max_v);
            }
            (false, false) if to_size < 8 => {
                self.emit_clamp_unsigned_max(unsigned_max(to_size));
            }
            _ => {}
        }
    }

    fn lower_intrinsic(
        &mut self,
        dst_off: u64,
        dst_ty: &Ty,
        intrinsic: &Intrinsic,
        args: &[Operand],
    ) -> Result<(), CodegenError> {
        match intrinsic {
            Intrinsic::SystemCall(name) => {
                const SYSCALL_REGS: [Reg; 6] =
                    [Reg::X0, Reg::X1, Reg::X2, Reg::X3, Reg::X4, Reg::X5];
                if args.len() > SYSCALL_REGS.len() {
                    return Err(CodegenError::Unsupported(format!(
                        "syscall '{name}' with {} args (> 6)",
                        args.len()
                    )));
                }
                for (arg, &reg) in args.iter().zip(&SYSCALL_REGS) {
                    let arg_ty = self.operand_ty(arg)?;
                    self.load_int_operand(arg, reg, is_signed_int(&arg_ty))?;
                }
                emit_syscall_trap(self.parent.asm, self.parent.target, name)?;
                let dst_layout = self.parent.layouts.layout_of(dst_ty)?;
                if dst_layout.size > 0 {
                    let sz = require_scalar_int_size(dst_layout.size, "syscall return")?;
                    emit_store_int_slot(self.parent.asm, Reg::X0, dst_off, sz);
                }
                Ok(())
            }

            Intrinsic::Addr | Intrinsic::ExposeProvenance | Intrinsic::WithExposedProvenance => {
                require_arg_count("pointer provenance intrinsic", args, 1)?;
                self.load_int_operand(&args[0], Reg::X9, false)?;
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Intrinsic::WithAddr => {
                // args = [ptr, addr] -> returns pointer with address `addr`.
                require_arg_count("WithAddr", args, 2)?;
                self.load_int_operand(&args[1], Reg::X9, false)?;
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Intrinsic::Offset => {
                // args = [ptr, byte_offset_isize]
                require_arg_count("Offset", args, 2)?;
                self.load_int_operand(&args[0], Reg::X9, false)?;
                self.load_int_operand(&args[1], Reg::X10, true)?;
                self.parent
                    .asm
                    .add_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Intrinsic::Distance => {
                // args = [to_ptr, from_ptr]
                require_arg_count("Distance", args, 2)?;
                self.load_int_operand(&args[0], Reg::X9, false)?;
                self.load_int_operand(&args[1], Reg::X10, false)?;
                self.parent
                    .asm
                    .sub_reg(Width::W64, Reg::X9, Reg::X9, Reg::X10);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, 8);
                Ok(())
            }

            Intrinsic::BlackBox(_) => {
                require_arg_count("BlackBox", args, 1)?;
                self.store_operand_to_mem(&args[0], Reg::SP, dst_off)
            }

            Intrinsic::Transmute { from, to } => {
                require_arg_count("Transmute", args, 1)?;
                let rfrom = self.resolve(from)?;
                let rto = self.resolve(to)?;
                let op_ty = self.operand_ty(&args[0])?;
                let from_size = self.parent.layouts.layout_of(&rfrom)?.size;
                let to_size = self.parent.layouts.layout_of(&rto)?.size;
                let op_size = self.parent.layouts.layout_of(&op_ty)?.size;
                let dst_size = self.parent.layouts.layout_of(dst_ty)?.size;
                if from_size != to_size || from_size != op_size || to_size != dst_size {
                    return Err(CodegenError::Unsupported(format!(
                        "Transmute size mismatch: from={from_size}, to={to_size}, operand={op_size}, dst={dst_size}"
                    )));
                }
                self.store_operand_to_mem(&args[0], Reg::SP, dst_off)
            }

            Intrinsic::Select(_) => {
                require_arg_count("Select", args, 3)?;
                let else_lbl = self.parent.asm.new_label();
                let end_lbl = self.parent.asm.new_label();
                self.load_int_operand(&args[0], Reg::X9, false)?;
                self.parent.asm.cbz(Width::W32, Reg::X9, else_lbl);
                self.store_operand_to_mem(&args[1], Reg::SP, dst_off)?;
                self.parent.asm.b(end_lbl);
                self.parent.asm.bind(else_lbl);
                self.store_operand_to_mem(&args[2], Reg::SP, dst_off)?;
                self.parent.asm.bind(end_lbl);
                Ok(())
            }

            Intrinsic::Repeat(ty) => {
                require_arg_count("Repeat", args, 1)?;
                let rty = self.resolve(ty)?;
                let (elem_ty, count) = match &rty {
                    Ty::Array(e, n) => (e.as_ref(), *n),
                    _ => {
                        return Err(CodegenError::Unsupported(format!(
                            "Intrinsic::Repeat on non-array {rty:?}"
                        )));
                    }
                };
                let elem_size = self.parent.layouts.layout_of(elem_ty)?.size;
                if elem_size > 0 && count > 0 {
                    // Store element 0, then copy into remaining elements in a loop.
                    self.store_operand_to_mem(&args[0], Reg::SP, dst_off)?;
                    if count > 1 {
                        emit_slot_addr(self.parent.asm, Reg::X12, dst_off);
                        emit_slot_addr(self.parent.asm, Reg::X13, dst_off + elem_size);
                        self.parent.asm.emit_imm64(Reg::X11, count - 1);
                        let loop_lbl = self.parent.asm.new_label();
                        self.parent.asm.bind(loop_lbl);
                        emit_memcpy_fixed(self.parent.asm, Reg::X13, Reg::X12, elem_size);
                        emit_add_imm_any(self.parent.asm, Reg::X13, Reg::X13, elem_size);
                        self.parent
                            .asm
                            .subs_imm(Width::W64, Reg::X11, Reg::X11, 1, false);
                        self.parent.asm.b_cond(Cond::Ne, loop_lbl);
                    }
                }
                Ok(())
            }

            Intrinsic::Wide { op, pair } => {
                let rpair = self.resolve(pair)?;
                self.lower_wide(dst_off, dst_ty, *op, &rpair, args)
            }

            Intrinsic::Prefetch | Intrinsic::SpinLoop => {
                self.parent.asm.nop();
                Ok(())
            }

            Intrinsic::Fence => {
                self.parent.asm.dmb(BarrierKind::Ish);
                Ok(())
            }

            Intrinsic::AtomicLoad { ty, .. } => {
                require_arg_count("AtomicLoad", args, 1)?;
                let rty = self.resolve(ty)?;
                let size = require_scalar_int_size(
                    self.parent.layouts.layout_of(&rty)?.size,
                    "AtomicLoad",
                )?;
                self.load_int_operand(&args[0], Reg::X10, false)?;
                self.parent.asm.dmb(BarrierKind::Ish);
                emit_load_int_mem(self.parent.asm, Reg::X9, Reg::X10, 0, size, false);
                self.parent.asm.dmb(BarrierKind::Ish);
                emit_store_int_slot(self.parent.asm, Reg::X9, dst_off, size);
                Ok(())
            }

            Intrinsic::AtomicStore { ty, .. } => {
                require_arg_count("AtomicStore", args, 2)?;
                let rty = self.resolve(ty)?;
                let size = require_scalar_int_size(
                    self.parent.layouts.layout_of(&rty)?.size,
                    "AtomicStore",
                )?;
                self.load_int_operand(&args[0], Reg::X10, false)?;
                self.load_int_operand(&args[1], Reg::X9, false)?;
                self.parent.asm.dmb(BarrierKind::Ish);
                emit_store_int_mem(self.parent.asm, Reg::X9, Reg::X10, 0, size);
                self.parent.asm.dmb(BarrierKind::Ish);
                Ok(())
            }

            other => Err(CodegenError::Unsupported(format!(
                "intrinsic {other:?} not yet supported"
            ))),
        }
    }

    /// Set `x13 = 1` iff 64-bit exact value in `x11` overflows `bits`-bit (`8|16|32`) signed/unsigned int.
    fn emit_check_overflow_sub64(&mut self, bits: u32, signed: bool) {
        match (bits, signed) {
            (8, false) => self.parent.asm.uxtb(Reg::X12, Reg::X11),
            (8, true) => self.parent.asm.sxtb(Width::W64, Reg::X12, Reg::X11),
            (16, false) => self.parent.asm.uxth(Reg::X12, Reg::X11),
            (16, true) => self.parent.asm.sxth(Width::W64, Reg::X12, Reg::X11),
            (32, false) => self.parent.asm.mov(Width::W32, Reg::X12, Reg::X11),
            (32, true) => self.parent.asm.sxtw(Reg::X12, Reg::X11),
            _ => unreachable!(),
        }
        self.parent.asm.cmp_reg(Width::W64, Reg::X11, Reg::X12);
        self.parent.asm.cset(Width::W32, Reg::X13, Cond::Ne);
    }

    fn lower_wide(
        &mut self,
        dst_off: u64,
        dst_ty: &Ty,
        op: WideOp,
        pair_ty: &Ty,
        args: &[Operand],
    ) -> Result<(), CodegenError> {
        let valid_arity = match op {
            WideOp::OverflowingAdd | WideOp::OverflowingSub => matches!(args.len(), 2 | 3),
            WideOp::OverflowingMul => args.len() == 2,
            WideOp::WideningMul => matches!(args.len(), 2 | 4),
            WideOp::WideningCarrylessMul => false,
        };
        if !valid_arity {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} with {} argument(s)",
                args.len()
            )));
        }

        let arg_ty = self.operand_ty(&args[0])?;
        if !matches!(arg_ty, Ty::Int(_) | Ty::Usize | Ty::Isize) {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} requires integer operand, got {arg_ty:?}"
            )));
        }
        let layout = self.parent.layouts.layout_of(&arg_ty)?;
        let size = require_scalar_int_size(layout.size, "WideOp")?;
        let bits = int_bit_width(&arg_ty).ok_or_else(|| {
            CodegenError::Unsupported(format!("WideOp {op:?} on unsupported type {arg_ty:?}"))
        })?;
        let signed = is_signed_int(&arg_ty);

        // Validate remaining operands against exact Rattle typing (`Operators.antt:203-234`).
        let arg1_ty = self.operand_ty(&args[1])?;
        if arg1_ty != arg_ty {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} second operand type {arg1_ty:?} does not match first operand {arg_ty:?}"
            )));
        }
        match op {
            WideOp::OverflowingAdd | WideOp::OverflowingSub if args.len() == 3 => {
                let carry_ty = self.operand_ty(&args[2])?;
                if carry_ty != Ty::Bool {
                    return Err(CodegenError::Unsupported(format!(
                        "WideOp {op:?} carry operand must be Bool, got {carry_ty:?}"
                    )));
                }
            }
            WideOp::WideningMul if args.len() == 4 => {
                for extra in &args[2..] {
                    let extra_ty = self.operand_ty(extra)?;
                    if extra_ty != arg_ty {
                        return Err(CodegenError::Unsupported(format!(
                            "WideOp {op:?} extra operand type {extra_ty:?} does not match operand {arg_ty:?}"
                        )));
                    }
                }
            }
            _ => {}
        }

        // Validate destination local type and layout before emitting any stores.
        if dst_ty != pair_ty {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} destination type {dst_ty:?} does not match pair type {pair_ty:?}"
            )));
        }
        let dst_type_id = match dst_ty {
            Ty::Named(id) => *id,
            _ => {
                return Err(CodegenError::Unsupported(format!(
                    "WideOp {op:?} requires named 2-field destination type, got {dst_ty:?}"
                )));
            }
        };
        let td = self
            .parent
            .resolved_types
            .get(&dst_type_id)
            .ok_or(CodegenError::Layout(
                rattle_arm_mir::LayoutError::UnknownType(dst_type_id),
            ))?;
        if td.variants.len() != 1 || td.variants[0].len() != 2 {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} destination type {dst_type_id} must be a single-variant 2-field struct/tuple"
            )));
        }
        let f0_ty = &td.variants[0][0];
        let f1_ty = &td.variants[0][1];
        let f0_size = self.parent.layouts.layout_of(f0_ty)?.size;
        let f1_size = self.parent.layouts.layout_of(f1_ty)?.size;
        let expected_f1_size = match op {
            WideOp::OverflowingAdd | WideOp::OverflowingSub | WideOp::OverflowingMul => {
                if *f0_ty != arg_ty || f0_size != size {
                    return Err(CodegenError::Unsupported(format!(
                        "WideOp {op:?} field 0 must be {arg_ty:?} ({size} bytes), got {f0_ty:?} ({f0_size} bytes)"
                    )));
                }
                if *f1_ty != Ty::Bool || f1_size != 1 {
                    return Err(CodegenError::Unsupported(format!(
                        "WideOp {op:?} field 1 must be Bool (1 byte), got {f1_ty:?} ({f1_size} bytes)"
                    )));
                }
                1
            }
            WideOp::WideningMul => {
                let expected_low_ty = unsigned_int_ty(&arg_ty).ok_or_else(|| {
                    CodegenError::Unsupported(format!(
                        "WideOp {op:?} on unsupported type {arg_ty:?}"
                    ))
                })?;
                if *f0_ty != expected_low_ty || f0_size != size {
                    return Err(CodegenError::Unsupported(format!(
                        "WideOp {op:?} field 0 (low half) must be {expected_low_ty:?} ({size} bytes), got {f0_ty:?} ({f0_size} bytes)"
                    )));
                }
                if *f1_ty != arg_ty || f1_size != size {
                    return Err(CodegenError::Unsupported(format!(
                        "WideOp {op:?} field 1 (high half) must be {arg_ty:?} ({size} bytes), got {f1_ty:?} ({f1_size} bytes)"
                    )));
                }
                size
            }
            WideOp::WideningCarrylessMul => unreachable!(),
        };
        let dst_layout = self.parent.layouts.struct_layout(dst_type_id)?;
        if dst_layout.field_offsets.len() != 2 {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} destination layout must have 2 fields, got {}",
                dst_layout.field_offsets.len()
            )));
        }
        let f0_off = dst_layout.field_offsets[0];
        let f1_off = dst_layout.field_offsets[1];
        let f0_end = f0_off
            .checked_add(size)
            .ok_or_else(|| CodegenError::Unsupported("WideOp field 0 offset overflow".into()))?;
        let f1_end = f1_off
            .checked_add(expected_f1_size)
            .ok_or_else(|| CodegenError::Unsupported("WideOp field 1 offset overflow".into()))?;
        if f0_end > dst_layout.size || f1_end > dst_layout.size {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} field slices ({f0_off}..{f0_end}, {f1_off}..{f1_end}) exceed destination size {}",
                dst_layout.size
            )));
        }
        if f0_off < f1_end && f1_off < f0_end {
            return Err(CodegenError::Unsupported(format!(
                "WideOp {op:?} field slices ({f0_off}..{f0_end}, {f1_off}..{f1_end}) overlap"
            )));
        }

        self.load_int_operand(&args[0], Reg::X9, signed)?;
        self.load_int_operand(&args[1], Reg::X10, signed)?;

        match op {
            WideOp::OverflowingAdd | WideOp::OverflowingSub => {
                let is_add = op == WideOp::OverflowingAdd;
                let has_carry = args.len() == 3;
                if size < 8 {
                    // Exact computation in 64-bit, check range against [min, max].
                    if is_add {
                        self.parent
                            .asm
                            .add_reg(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                        if has_carry {
                            self.load_int_operand(&args[2], Reg::X12, false)?;
                            self.parent
                                .asm
                                .add_reg(Width::W64, Reg::X11, Reg::X11, Reg::X12);
                        }
                    } else {
                        self.parent
                            .asm
                            .sub_reg(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                        if has_carry {
                            self.load_int_operand(&args[2], Reg::X12, false)?;
                            self.parent
                                .asm
                                .sub_reg(Width::W64, Reg::X11, Reg::X11, Reg::X12);
                        }
                    }
                    self.emit_check_overflow_sub64(bits, signed);
                    emit_store_int_slot(self.parent.asm, Reg::X11, dst_off + f0_off, size);
                    emit_store_int_slot(self.parent.asm, Reg::X13, dst_off + f1_off, 1);
                } else {
                    // 64-bit overflowing add/sub.
                    // For signed add/sub with 0/1 carry/borrow, opposite-direction overflows cancel,
                    // so signed V flags combine with EOR (XOR); unsigned carry/borrow combines with ORR.
                    let ov_cond = match (is_add, signed) {
                        (_, true) => Cond::Vs,
                        (true, false) => Cond::Hs,
                        (false, false) => Cond::Lo,
                    };
                    if is_add {
                        self.parent
                            .asm
                            .adds_reg(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                    } else {
                        self.parent
                            .asm
                            .subs_reg(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                    }
                    self.parent.asm.cset(Width::W32, Reg::X13, ov_cond);
                    if has_carry {
                        self.load_int_operand(&args[2], Reg::X12, false)?;
                        if is_add {
                            self.parent
                                .asm
                                .adds_reg(Width::W64, Reg::X11, Reg::X11, Reg::X12);
                        } else {
                            self.parent
                                .asm
                                .subs_reg(Width::W64, Reg::X11, Reg::X11, Reg::X12);
                        }
                        self.parent.asm.cset(Width::W32, Reg::X14, ov_cond);
                        if signed {
                            self.parent
                                .asm
                                .eor(Width::W32, Reg::X13, Reg::X13, Reg::X14);
                        } else {
                            self.parent
                                .asm
                                .orr(Width::W32, Reg::X13, Reg::X13, Reg::X14);
                        }
                    }
                    emit_store_int_slot(self.parent.asm, Reg::X11, dst_off + f0_off, 8);
                    emit_store_int_slot(self.parent.asm, Reg::X13, dst_off + f1_off, 1);
                }
                Ok(())
            }

            WideOp::OverflowingMul => {
                if size < 8 {
                    self.parent.asm.mul(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                    self.emit_check_overflow_sub64(bits, signed);
                    emit_store_int_slot(self.parent.asm, Reg::X11, dst_off + f0_off, size);
                    emit_store_int_slot(self.parent.asm, Reg::X13, dst_off + f1_off, 1);
                } else {
                    self.parent.asm.mul(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                    if signed {
                        self.parent.asm.smulh(Reg::X12, Reg::X9, Reg::X10);
                        self.parent.asm.asr_imm(Width::W64, Reg::X13, Reg::X11, 63);
                        self.parent.asm.cmp_reg(Width::W64, Reg::X12, Reg::X13);
                    } else {
                        self.parent.asm.umulh(Reg::X12, Reg::X9, Reg::X10);
                        self.parent.asm.cmp_imm(Width::W64, Reg::X12, 0, false);
                    }
                    self.parent.asm.cset(Width::W32, Reg::X13, Cond::Ne);
                    emit_store_int_slot(self.parent.asm, Reg::X11, dst_off + f0_off, 8);
                    emit_store_int_slot(self.parent.asm, Reg::X13, dst_off + f1_off, 1);
                }
                Ok(())
            }

            WideOp::WideningMul => {
                if size < 8 {
                    self.parent.asm.mul(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                    for extra in &args[2..] {
                        let extra_ty = self.operand_ty(extra)?;
                        self.load_int_operand(extra, Reg::X12, is_signed_int(&extra_ty))?;
                        self.parent
                            .asm
                            .add_reg(Width::W64, Reg::X11, Reg::X11, Reg::X12);
                    }
                    if signed {
                        self.parent
                            .asm
                            .asr_imm(Width::W64, Reg::X12, Reg::X11, bits as u8);
                    } else {
                        self.parent
                            .asm
                            .lsr_imm(Width::W64, Reg::X12, Reg::X11, bits as u8);
                    }
                    emit_store_int_slot(self.parent.asm, Reg::X11, dst_off + f0_off, size);
                    emit_store_int_slot(self.parent.asm, Reg::X12, dst_off + f1_off, size);
                } else {
                    self.parent.asm.mul(Width::W64, Reg::X11, Reg::X9, Reg::X10);
                    if signed {
                        self.parent.asm.smulh(Reg::X12, Reg::X9, Reg::X10);
                    } else {
                        self.parent.asm.umulh(Reg::X12, Reg::X9, Reg::X10);
                    }
                    for extra in &args[2..] {
                        let extra_ty = self.operand_ty(extra)?;
                        let extra_signed = is_signed_int(&extra_ty);
                        self.load_int_operand(extra, Reg::X13, extra_signed)?;
                        if extra_signed {
                            self.parent.asm.asr_imm(Width::W64, Reg::X14, Reg::X13, 63);
                        } else {
                            self.parent.asm.movz(Width::W64, Reg::X14, 0, 0);
                        }
                        self.parent
                            .asm
                            .adds_reg(Width::W64, Reg::X11, Reg::X11, Reg::X13);
                        self.parent
                            .asm
                            .csinc(Width::W64, Reg::X14, Reg::X14, Reg::X14, Cond::CC);
                        self.parent
                            .asm
                            .add_reg(Width::W64, Reg::X12, Reg::X12, Reg::X14);
                    }
                    emit_store_int_slot(self.parent.asm, Reg::X11, dst_off + f0_off, 8);
                    emit_store_int_slot(self.parent.asm, Reg::X12, dst_off + f1_off, 8);
                }
                Ok(())
            }

            WideOp::WideningCarrylessMul => Err(CodegenError::Unsupported(
                "WideningCarrylessMul not yet supported".into(),
            )),
        }
    }
}

fn require_scalar_int_size(size: u64, ctx: &str) -> Result<u64, CodegenError> {
    match size {
        1 | 2 | 4 | 8 => Ok(size),
        _ => Err(CodegenError::Unsupported(format!(
            "{ctx} on integer/scalar of unsupported byte size {size}"
        ))),
    }
}

fn unsigned_int_ty(ty: &Ty) -> Option<Ty> {
    match ty {
        Ty::Int(IntTy::I8 | IntTy::U8) => Some(Ty::Int(IntTy::U8)),
        Ty::Int(IntTy::I16 | IntTy::U16) => Some(Ty::Int(IntTy::U16)),
        Ty::Int(IntTy::I32 | IntTy::U32) => Some(Ty::Int(IntTy::U32)),
        Ty::Int(IntTy::I64 | IntTy::U64) => Some(Ty::Int(IntTy::U64)),
        Ty::Int(IntTy::I128 | IntTy::U128) => Some(Ty::Int(IntTy::U128)),
        Ty::Isize | Ty::Usize => Some(Ty::Usize),
        _ => None,
    }
}

fn require_arg_count(ctx: &str, args: &[Operand], expected: usize) -> Result<(), CodegenError> {
    if args.len() != expected {
        return Err(CodegenError::Unsupported(format!(
            "{ctx} expects {expected} argument(s), got {}",
            args.len()
        )));
    }
    Ok(())
}

const fn signed_bounds(size: u64) -> (u64, u64) {
    match size {
        1 => (i8::MIN as i64 as u64, i8::MAX as u64),
        2 => (i16::MIN as i64 as u64, i16::MAX as u64),
        4 => (i32::MIN as i64 as u64, i32::MAX as u64),
        8 => (i64::MIN as u64, i64::MAX as u64),
        _ => unreachable!(),
    }
}

const fn unsigned_max(size: u64) -> u64 {
    match size {
        1 => u8::MAX as u64,
        2 => u16::MAX as u64,
        4 => u32::MAX as u64,
        8 => u64::MAX,
        _ => unreachable!(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CastKind {
    Exact,
    Truncating,
    Saturating,
    Rounding,
    BitCast,
}

fn int_cmp_cond(op: BinaryOp, signed: bool) -> Cond {
    match (op, signed) {
        (BinaryOp::Eq, _) => Cond::Eq,
        (BinaryOp::Ne, _) => Cond::Ne,
        (BinaryOp::Lt, true) => Cond::Lt,
        (BinaryOp::Lt, false) => Cond::Lo,
        (BinaryOp::Le, true) => Cond::Le,
        (BinaryOp::Le, false) => Cond::Ls,
        (BinaryOp::Gt, true) => Cond::Gt,
        (BinaryOp::Gt, false) => Cond::Hi,
        (BinaryOp::Ge, true) => Cond::Ge,
        (BinaryOp::Ge, false) => Cond::Hs,
        _ => unreachable!("not a comparison op: {op:?}"),
    }
}
