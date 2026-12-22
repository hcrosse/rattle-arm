//! Decoder from parsed AnTT normal-form `Term`s into strongly-typed `MirProgram`.

use std::collections::HashMap;
use std::fmt;

use crate::ast::*;
use crate::term::{parse_term, ParseError, Term};

/// Errors produced when decoding an AnTT normal-form term into MIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirError {
    Parse(ParseError),
    UnexpectedTerm {
        context: &'static str,
        expected: &'static str,
        found: String,
    },
    MissingField {
        context: &'static str,
        field: &'static str,
    },
    UnknownConstructor {
        context: &'static str,
        name: String,
    },
    WrongArity {
        context: &'static str,
        name: String,
        expected: usize,
        found: usize,
    },
    FrontendFailures(Vec<Failure>),
}

impl From<ParseError> for MirError {
    fn from(err: ParseError) -> Self {
        MirError::Parse(err)
    }
}

impl fmt::Display for MirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MirError::Parse(e) => write!(f, "{e}"),
            MirError::UnexpectedTerm {
                context,
                expected,
                found,
            } => write!(f, "in {context}: expected {expected}, found {found}"),
            MirError::MissingField { context, field } => {
                write!(f, "in {context}: missing record field `{field}`")
            }
            MirError::UnknownConstructor { context, name } => {
                write!(f, "in {context}: unknown constructor `{name}`")
            }
            MirError::WrongArity {
                context,
                name,
                expected,
                found,
            } => write!(
                f,
                "in {context}: constructor `{name}` expects {expected} argument(s), found {found}"
            ),
            MirError::FrontendFailures(failures) => {
                write!(
                    f,
                    "Rattle frontend failed with {} error(s): ",
                    failures.len()
                )?;
                for (i, fail) in failures.iter().enumerate() {
                    if i > 0 {
                        write!(f, "; ")?;
                    }
                    write!(f, "{fail}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for MirError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MirError::Parse(e) => Some(e),
            _ => None,
        }
    }
}

/// Parse an AnTT `nf --whole` string and decode it into a `MirProgram`.
pub fn parse_and_decode(input: &str) -> Result<MirProgram, MirError> {
    let term = parse_term(input)?;
    decode_program(&term)
}

/// Inspect `Exported.failures` without decoding the rest of the program.
pub fn decode_exported_failures(term: &Term) -> Result<Vec<Failure>, MirError> {
    let failures_term = require_field(term, "Exported", "failures")?;
    decode_list(failures_term, "Exported.failures", decode_failure)
}

/// Decode an `Exported` record (`{ failures, names, definitions }`) or a bare `List Definition`
/// into a `MirProgram`.
pub fn decode_program(term: &Term) -> Result<MirProgram, MirError> {
    if term.as_record().is_some() {
        let failures = decode_exported_failures(term)?;
        if !failures.is_empty() {
            return Err(MirError::FrontendFailures(failures));
        }

        let mut names = HashMap::new();
        if let Some(names_term) = term.record_field("names") {
            let entries = require_list(names_term, "Exported.names")?;
            for entry in entries {
                let pair = require_tuple(entry, "Exported.names entry", 2)?;
                let id = require_u64(&pair[0], "Exported.names id")?;
                let name = require_string(&pair[1], "Exported.names text")?;
                names.insert(id, name);
            }
        }

        let defs_term = require_field(term, "Exported", "definitions")?;
        let def_terms = require_list(defs_term, "Exported.definitions")?;
        decode_definitions(def_terms, names)
    } else if let Some(def_terms) = term.as_list() {
        decode_definitions(def_terms, HashMap::new())
    } else {
        Err(unexpected(
            "MirProgram",
            "Exported record or List Definition",
            term,
        ))
    }
}

fn decode_definitions(
    def_terms: &[Term],
    names: HashMap<u64, String>,
) -> Result<MirProgram, MirError> {
    let mut program = MirProgram {
        names,
        ..MirProgram::default()
    };

    for def_term in def_terms {
        let (tag, args) = require_tag(def_term, "Definition")?;
        match tag {
            "of_type" => {
                check_arity("Definition", tag, 2, args)?;
                let id = require_u64(&args[0], "of_type id")?;
                let name = program.names.get(&id).cloned();
                let td = decode_type_def(id, name, &args[1])?;
                program.types.insert(id, td);
            }
            "of_code" => {
                check_arity("Definition", tag, 2, args)?;
                let id = require_u64(&args[0], "of_code id")?;
                let name = program
                    .names
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| format!("fn_{id}"));
                let func = decode_function(id, name, &args[1])?;
                program.functions.push(func);
            }
            "of_static" => {
                check_arity("Definition", tag, 1, args)?;
                let st = decode_static(&args[0], &program.names)?;
                program.statics.push(st);
            }
            "of_impl" => {
                check_arity("Definition", tag, 2, args)?;
                let id = require_u128(&args[0], "of_impl id")?;
                let imp = decode_impl(id, &args[1])?;
                program.impls.push(imp);
            }
            "of_thread_local" => {
                check_arity("Definition", tag, 2, args)?;
                let id = require_u64(&args[0], "of_thread_local id")?;
                let name = program.names.get(&id).cloned();
                let tl = decode_thread_local(id, name, &args[1])?;
                program.thread_locals.push(tl);
            }
            other => {
                return Err(MirError::UnknownConstructor {
                    context: "Definition",
                    name: other.to_string(),
                });
            }
        }
    }

    Ok(program)
}

/// Decode a `RattleReference.Prelude.Failures.Failure`.
fn decode_failure(term: &Term) -> Result<Failure, MirError> {
    let (tag, args) = require_tag(term, "Failure")?;
    match tag {
        "invalid" => {
            check_arity("Failure", tag, 1, args)?;
            Ok(Failure::Invalid(require_string(
                &args[0],
                "Failure.invalid",
            )?))
        }
        "undecided" => {
            check_arity("Failure", tag, 1, args)?;
            Ok(Failure::Undecided(require_string(
                &args[0],
                "Failure.undecided",
            )?))
        }
        "no_fuel" => {
            check_arity("Failure", tag, 0, args)?;
            Ok(Failure::NoFuel)
        }
        "internal_error" => {
            check_arity("Failure", tag, 1, args)?;
            Ok(Failure::InternalError(require_string(
                &args[0],
                "Failure.internal_error",
            )?))
        }
        other => Err(MirError::UnknownConstructor {
            context: "Failure",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.TypeDefinition` record.
fn decode_type_def(id: u64, name: Option<String>, term: &Term) -> Result<TypeDef, MirError> {
    let generics = decode_generics(require_field(term, "TypeDefinition", "generics")?)?;
    let variants = decode_list(
        require_field(term, "TypeDefinition", "variants")?,
        "TypeDefinition.variants",
        |v| decode_list(v, "TypeDefinition variant fields", decode_ty),
    )?;
    let repr = decode_repr(require_field(term, "TypeDefinition", "repr")?)?;
    let hides_niche = require_bool(
        require_field(term, "TypeDefinition", "hides_niche")?,
        "TypeDefinition.hides_niche",
    )?;
    Ok(TypeDef {
        id,
        name,
        generics,
        variants,
        repr,
        hides_niche,
    })
}

/// Decode a `RattleLanguage.Syntax.Repr` record.
fn decode_repr(term: &Term) -> Result<Repr, MirError> {
    let orders = decode_list(require_field(term, "Repr", "orders")?, "Repr.orders", |o| {
        decode_list(o, "Repr.orders entry", |idx| {
            require_u64(idx, "Repr.orders index")
        })
    })?;

    let discriminants = decode_list(
        require_field(term, "Repr", "discriminants")?,
        "Repr.discriminants",
        |d| require_i128(d, "Repr.discriminants entry"),
    )?;

    let tag = decode_option(
        require_field(term, "Repr", "tag")?,
        "Repr.tag",
        decode_int_ty,
    )?;
    let align = require_u64(require_field(term, "Repr", "align")?, "Repr.align")?;
    let valid = decode_option(
        require_field(term, "Repr", "valid")?,
        "Repr.valid",
        |pair_term| {
            let pair = require_tuple(pair_term, "Repr.valid pair", 2)?;
            let lo = require_u128(&pair[0], "Repr.valid lo")?;
            let hi = require_u128(&pair[1], "Repr.valid hi")?;
            Ok((lo, hi))
        },
    )?;

    Ok(Repr {
        orders,
        discriminants,
        tag,
        align,
        valid,
    })
}

/// Decode a `RattleLanguage.Syntax.Function` record.
fn decode_function(id: u64, name: String, term: &Term) -> Result<MirFunction, MirError> {
    let generics = decode_generics(require_field(term, "Function", "generics")?)?;
    let params = decode_list(
        require_field(term, "Function", "parameters")?,
        "Function.parameters",
        decode_ty,
    )?;
    let result = decode_ty(require_field(term, "Function", "result")?)?;
    let locals = decode_list(
        require_field(term, "Function", "variables")?,
        "Function.variables",
        decode_ty,
    )?;
    let body = decode_body(require_field(term, "Function", "body")?)?;

    Ok(MirFunction {
        id,
        name,
        generics,
        params,
        result,
        locals,
        body,
    })
}

/// Decode a `RattleLanguage.Syntax.Static` record.
fn decode_static(term: &Term, names: &HashMap<u64, String>) -> Result<MirStatic, MirError> {
    let id = require_u64(require_field(term, "Static", "id")?, "Static.id")?;
    let terms = decode_list(
        require_field(term, "Static", "terms")?,
        "Static.terms",
        decode_mir_term,
    )?;
    let ty = decode_ty(require_field(term, "Static", "type")?)?;
    let initial = decode_constant(require_field(term, "Static", "initial")?)?;
    let writable = require_bool(
        require_field(term, "Static", "writable")?,
        "Static.writable",
    )?;
    Ok(MirStatic {
        id,
        name: names.get(&id).cloned(),
        terms,
        ty,
        initial,
        writable,
    })
}

/// Decode a `RattleLanguage.Syntax.ThreadLocal` record.
fn decode_thread_local(
    id: u64,
    name: Option<String>,
    term: &Term,
) -> Result<MirThreadLocal, MirError> {
    let terms = decode_list(
        require_field(term, "ThreadLocal", "terms")?,
        "ThreadLocal.terms",
        decode_mir_term,
    )?;
    let ty = decode_ty(require_field(term, "ThreadLocal", "type")?)?;
    Ok(MirThreadLocal {
        id,
        name,
        terms,
        ty,
    })
}

/// Decode a `RattleLanguage.Syntax.Impl` record.
fn decode_impl(id: u128, term: &Term) -> Result<MirImpl, MirError> {
    let trait_id = require_u128(require_field(term, "Impl", "trait")?, "Impl.trait")?;
    let generics = decode_generics(require_field(term, "Impl", "generics")?)?;
    let parts = decode_list(require_field(term, "Impl", "parts")?, "Impl.parts", |t| {
        require_u64(t, "Impl.parts entry")
    })?;
    let constants = decode_list(
        require_field(term, "Impl", "constants")?,
        "Impl.constants",
        decode_impl_constant,
    )?;
    let methods = decode_list(
        require_field(term, "Impl", "methods")?,
        "Impl.methods",
        |entry| {
            let pair = require_tuple(entry, "Impl.methods entry", 2)?;
            let fn_id = require_u128(&pair[0], "Impl.methods fn_id")?;
            let term_args = decode_list(&pair[1], "Impl.methods args", |a| {
                require_u64(a, "Impl.methods arg")
            })?;
            Ok((fn_id, term_args))
        },
    )?;
    Ok(MirImpl {
        id,
        trait_id,
        generics,
        parts,
        constants,
        methods,
    })
}

fn decode_impl_constant(term: &Term) -> Result<ImplConstant, MirError> {
    let (tag, args) = require_tag(term, "ImplConstant")?;
    match tag {
        "in_static" => {
            check_arity("ImplConstant", tag, 1, args)?;
            Ok(ImplConstant::InStatic(require_u64(
                &args[0],
                "in_static id",
            )?))
        }
        "forwarded" => {
            check_arity("ImplConstant", tag, 3, args)?;
            Ok(ImplConstant::Forwarded {
                parameter: require_u64(&args[0], "forwarded parameter")?,
                trait_id: require_u64(&args[1], "forwarded trait_id")?,
                index: require_u64(&args[2], "forwarded index")?,
            })
        }
        "const_parameter" => {
            check_arity("ImplConstant", tag, 1, args)?;
            Ok(ImplConstant::ConstParameter(require_u64(
                &args[0],
                "const_parameter index",
            )?))
        }
        other => Err(MirError::UnknownConstructor {
            context: "ImplConstant",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Generics` record.
fn decode_generics(term: &Term) -> Result<Generics, MirError> {
    let parameter_count = require_u64(
        require_field(term, "Generics", "parameter_count")?,
        "Generics.parameter_count",
    )?;
    let terms = decode_list(
        require_field(term, "Generics", "terms")?,
        "Generics.terms",
        decode_mir_term,
    )?;
    Ok(Generics {
        parameter_count,
        terms,
    })
}

/// Decode a `RattleLanguage.Syntax.Term`.
fn decode_mir_term(term: &Term) -> Result<MirTerm, MirError> {
    let (tag, args) = require_tag(term, "Term")?;
    match tag {
        "type_term" => {
            check_arity("Term", tag, 1, args)?;
            Ok(MirTerm::TypeTerm(decode_ty(&args[0])?))
        }
        "named_term" => {
            check_arity("Term", tag, 2, args)?;
            let type_id = require_u128(&args[0], "named_term type_id")?;
            let arguments = decode_list(&args[1], "named_term arguments", |a| {
                require_u64(a, "named_term arg")
            })?;
            Ok(MirTerm::NamedTerm { type_id, arguments })
        }
        "const_term" => {
            check_arity("Term", tag, 1, args)?;
            Ok(MirTerm::ConstTerm(require_u64(&args[0], "const_term")?))
        }
        "array_term" => {
            check_arity("Term", tag, 2, args)?;
            Ok(MirTerm::ArrayTerm {
                element: require_u64(&args[0], "array_term element")?,
                length: require_u64(&args[1], "array_term length")?,
            })
        }
        "simd_term" => {
            check_arity("Term", tag, 2, args)?;
            Ok(MirTerm::SimdTerm {
                lane: require_u64(&args[0], "simd_term lane")?,
                count: require_u64(&args[1], "simd_term count")?,
            })
        }
        "impl_term" => {
            check_arity("Term", tag, 2, args)?;
            let impl_id = require_u128(&args[0], "impl_term impl_id")?;
            let arguments = decode_list(&args[1], "impl_term arguments", |a| {
                require_u64(a, "impl_term arg")
            })?;
            Ok(MirTerm::ImplTerm { impl_id, arguments })
        }
        "part_term" => {
            check_arity("Term", tag, 2, args)?;
            Ok(MirTerm::PartTerm {
                witness: require_u64(&args[0], "part_term witness")?,
                index: require_u64(&args[1], "part_term index")?,
            })
        }
        "apply_term" => {
            check_arity("Term", tag, 2, args)?;
            let witness = require_u64(&args[0], "apply_term witness")?;
            let arguments = decode_list(&args[1], "apply_term arguments", |a| {
                require_u64(a, "apply_term arg")
            })?;
            Ok(MirTerm::ApplyTerm { witness, arguments })
        }
        other => Err(MirError::UnknownConstructor {
            context: "Term",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.IntTy`.
fn decode_int_ty(term: &Term) -> Result<IntTy, MirError> {
    let (tag, args) = require_tag(term, "IntTy")?;
    check_arity("IntTy", tag, 0, args)?;
    match tag {
        "u8" => Ok(IntTy::U8),
        "u16" => Ok(IntTy::U16),
        "u32" => Ok(IntTy::U32),
        "u64" => Ok(IntTy::U64),
        "u128" => Ok(IntTy::U128),
        "i8" => Ok(IntTy::I8),
        "i16" => Ok(IntTy::I16),
        "i32" => Ok(IntTy::I32),
        "i64" => Ok(IntTy::I64),
        "i128" => Ok(IntTy::I128),
        other => Err(MirError::UnknownConstructor {
            context: "IntTy",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleIeee.Float.Format`.
fn decode_float_format(term: &Term) -> Result<FloatFormat, MirError> {
    let (tag, args) = require_tag(term, "FloatFormat")?;
    check_arity("FloatFormat", tag, 0, args)?;
    match tag {
        "binary32" | "f32" => Ok(FloatFormat::F32),
        "binary64" | "f64" => Ok(FloatFormat::F64),
        other => Err(MirError::UnknownConstructor {
            context: "FloatFormat",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleIeee.Arithmetic.Rounding`.
fn decode_rounding(term: &Term) -> Result<Rounding, MirError> {
    let (tag, args) = require_tag(term, "Rounding")?;
    check_arity("Rounding", tag, 0, args)?;
    match tag {
        "toward_zero" => Ok(Rounding::TowardZero),
        "toward_negative" => Ok(Rounding::TowardNegative),
        "toward_positive" => Ok(Rounding::TowardPositive),
        "ties_away" => Ok(Rounding::TiesAway),
        "ties_even" => Ok(Rounding::TiesEven),
        other => Err(MirError::UnknownConstructor {
            context: "Rounding",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Ty`.
fn decode_ty(term: &Term) -> Result<Ty, MirError> {
    let (tag, args) = require_tag(term, "Ty")?;
    match tag {
        "unit" => {
            check_arity("Ty", tag, 0, args)?;
            Ok(Ty::Unit)
        }
        "bool" => {
            check_arity("Ty", tag, 0, args)?;
            Ok(Ty::Bool)
        }
        "usize" => {
            check_arity("Ty", tag, 0, args)?;
            Ok(Ty::Usize)
        }
        "isize" => {
            check_arity("Ty", tag, 0, args)?;
            Ok(Ty::Isize)
        }
        "raw_pointer" => {
            check_arity("Ty", tag, 0, args)?;
            Ok(Ty::RawPointer)
        }
        "non_null" => {
            check_arity("Ty", tag, 0, args)?;
            Ok(Ty::NonNull)
        }
        "int" => {
            check_arity("Ty", tag, 1, args)?;
            Ok(Ty::Int(decode_int_ty(&args[0])?))
        }
        "float" => {
            check_arity("Ty", tag, 1, args)?;
            Ok(Ty::Float(decode_float_format(&args[0])?))
        }
        "maybe_nan" => {
            check_arity("Ty", tag, 1, args)?;
            Ok(Ty::MaybeNan(decode_float_format(&args[0])?))
        }
        "array" => {
            check_arity("Ty", tag, 2, args)?;
            let elem = decode_ty(&args[0])?;
            let len = require_u64(&args[1], "Ty.array length")?;
            Ok(Ty::Array(Box::new(elem), len))
        }
        "simd" => {
            check_arity("Ty", tag, 2, args)?;
            let lane = decode_ty(&args[0])?;
            let count = require_u64(&args[1], "Ty.simd count")?;
            Ok(Ty::Simd(Box::new(lane), count))
        }
        "named" => {
            check_arity("Ty", tag, 1, args)?;
            Ok(Ty::Named(require_u64(&args[0], "Ty.named id")?))
        }
        "maybe_uninit" => {
            check_arity("Ty", tag, 1, args)?;
            Ok(Ty::MaybeUninit(Box::new(decode_ty(&args[0])?)))
        }
        "generic" => {
            check_arity("Ty", tag, 1, args)?;
            Ok(Ty::Generic(require_u64(&args[0], "Ty.generic index")?))
        }
        other => Err(MirError::UnknownConstructor {
            context: "Ty",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Operand`.
fn decode_operand(term: &Term) -> Result<Operand, MirError> {
    let (tag, args) = require_tag(term, "Operand")?;
    match tag {
        "copy" => {
            check_arity("Operand", tag, 1, args)?;
            Ok(Operand::Copy(require_u64(&args[0], "Operand.copy local")?))
        }
        "constant" => {
            check_arity("Operand", tag, 2, args)?;
            let ty = decode_ty(&args[0])?;
            let bits = require_u128(&args[1], "Operand.constant bits")?;
            Ok(Operand::Constant { ty, bits })
        }
        other => Err(MirError::UnknownConstructor {
            context: "Operand",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Place`.
fn decode_place(term: &Term) -> Result<Place, MirError> {
    let (tag, args) = require_tag(term, "Place")?;
    match tag {
        "deref" => {
            check_arity("Place", tag, 2, args)?;
            Ok(Place::Deref {
                pointer: decode_operand(&args[0])?,
                ty: decode_ty(&args[1])?,
            })
        }
        "field_of" => {
            check_arity("Place", tag, 3, args)?;
            Ok(Place::FieldOf {
                place: Box::new(decode_place(&args[0])?),
                variant: require_u64(&args[1], "field_of variant")?,
                index: require_u64(&args[2], "field_of index")?,
            })
        }
        "element_of" => {
            check_arity("Place", tag, 2, args)?;
            Ok(Place::ElementOf {
                place: Box::new(decode_place(&args[0])?),
                index: decode_operand(&args[1])?,
            })
        }
        "further" => {
            check_arity("Place", tag, 2, args)?;
            Ok(Place::Further {
                place: Box::new(decode_place(&args[0])?),
                count: decode_operand(&args[1])?,
            })
        }
        "unaligned" => {
            check_arity("Place", tag, 1, args)?;
            Ok(Place::Unaligned(Box::new(decode_place(&args[0])?)))
        }
        other => Err(MirError::UnknownConstructor {
            context: "Place",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.GenericArg`.
fn decode_generic_arg(term: &Term) -> Result<GenericArg, MirError> {
    let (tag, args) = require_tag(term, "GenericArg")?;
    match tag {
        "known" => {
            check_arity("GenericArg", tag, 1, args)?;
            Ok(GenericArg::Known(require_u64(
                &args[0],
                "GenericArg.known",
            )?))
        }
        "from_table" => {
            check_arity("GenericArg", tag, 1, args)?;
            Ok(GenericArg::FromTable(decode_operand(&args[0])?))
        }
        "table_part" => {
            check_arity("GenericArg", tag, 2, args)?;
            Ok(GenericArg::TablePart {
                pointer: decode_operand(&args[0])?,
                index: require_u64(&args[1], "table_part index")?,
            })
        }
        other => Err(MirError::UnknownConstructor {
            context: "GenericArg",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.FunctionRef`.
fn decode_function_ref(term: &Term) -> Result<FunctionRef, MirError> {
    let (tag, args) = require_tag(term, "FunctionRef")?;
    match tag {
        "function" => {
            check_arity("FunctionRef", tag, 2, args)?;
            let id = require_u64(&args[0], "FunctionRef.function id")?;
            let gargs = decode_list(&args[1], "FunctionRef.function args", decode_generic_arg)?;
            Ok(FunctionRef::Function { id, args: gargs })
        }
        "method" => {
            check_arity("FunctionRef", tag, 4, args)?;
            let witness = decode_generic_arg(&args[0])?;
            let trait_id = require_u64(&args[1], "FunctionRef.method trait_id")?;
            let index = require_u64(&args[2], "FunctionRef.method index")?;
            let gargs = decode_list(&args[3], "FunctionRef.method args", decode_generic_arg)?;
            Ok(FunctionRef::Method {
                witness,
                trait_id,
                index,
                args: gargs,
            })
        }
        "indirect" => {
            check_arity("FunctionRef", tag, 1, args)?;
            Ok(FunctionRef::Indirect(decode_operand(&args[0])?))
        }
        "indirect_c" => {
            check_arity("FunctionRef", tag, 1, args)?;
            Ok(FunctionRef::IndirectC(decode_operand(&args[0])?))
        }
        other => Err(MirError::UnknownConstructor {
            context: "FunctionRef",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Mode`.
fn decode_mode(term: &Term) -> Result<Mode, MirError> {
    let (tag, args) = require_tag(term, "Mode")?;
    check_arity("Mode", tag, 0, args)?;
    match tag {
        "strict" => Ok(Mode::Strict),
        "wrapping" => Ok(Mode::Wrapping),
        "saturating" => Ok(Mode::Saturating),
        "any_nan" => Ok(Mode::AnyNan),
        other => Err(MirError::UnknownConstructor {
            context: "Mode",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.UnaryOp`.
fn decode_unary_op(term: &Term) -> Result<UnaryOp, MirError> {
    let (tag, args) = require_tag(term, "UnaryOp")?;
    match tag {
        "neg" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::Neg)
        }
        "not" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::Not)
        }
        "abs" => {
            check_arity("UnaryOp", tag, 1, args)?;
            Ok(UnaryOp::Abs(decode_mode(&args[0])?))
        }
        "leading_zeros" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::LeadingZeros)
        }
        "trailing_zeros" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::TrailingZeros)
        }
        "count_ones" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::CountOnes)
        }
        "swap_bytes" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::SwapBytes)
        }
        "reverse_bits" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::ReverseBits)
        }
        "is_nan" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::IsNan)
        }
        "canonical" => {
            check_arity("UnaryOp", tag, 0, args)?;
            Ok(UnaryOp::Canonical)
        }
        "sqrt" => {
            check_arity("UnaryOp", tag, 1, args)?;
            Ok(UnaryOp::Sqrt(decode_mode(&args[0])?))
        }
        "to_whole" => {
            check_arity("UnaryOp", tag, 2, args)?;
            Ok(UnaryOp::ToWhole(
                decode_mode(&args[0])?,
                decode_rounding(&args[1])?,
            ))
        }
        other => Err(MirError::UnknownConstructor {
            context: "UnaryOp",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.BinaryOp`.
fn decode_binary_op(term: &Term) -> Result<BinaryOp, MirError> {
    let (tag, args) = require_tag(term, "BinaryOp")?;
    match tag {
        "add" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Add(decode_mode(&args[0])?))
        }
        "sub" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Sub(decode_mode(&args[0])?))
        }
        "mul" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Mul(decode_mode(&args[0])?))
        }
        "div" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Div(decode_mode(&args[0])?))
        }
        "rem" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Rem(decode_mode(&args[0])?))
        }
        "min" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Min(decode_mode(&args[0])?))
        }
        "max" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Max(decode_mode(&args[0])?))
        }
        "minimum" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Minimum(decode_mode(&args[0])?))
        }
        "maximum" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Maximum(decode_mode(&args[0])?))
        }
        "copy_sign" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::CopySign)
        }
        "bit_and" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::BitAnd)
        }
        "bit_or" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::BitOr)
        }
        "bit_xor" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::BitXor)
        }
        "bit_nand" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::BitNand)
        }
        "shl" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Shl(decode_mode(&args[0])?))
        }
        "shr" => {
            check_arity("BinaryOp", tag, 1, args)?;
            Ok(BinaryOp::Shr(decode_mode(&args[0])?))
        }
        "rotate_left" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::RotateLeft)
        }
        "rotate_right" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::RotateRight)
        }
        "bit_deposit" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::BitDeposit)
        }
        "bit_extract" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::BitExtract)
        }
        "carryless_mul" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::CarrylessMul)
        }
        "eq" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::Eq)
        }
        "ne" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::Ne)
        }
        "lt" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::Lt)
        }
        "le" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::Le)
        }
        "gt" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::Gt)
        }
        "ge" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::Ge)
        }
        "three_way" => {
            check_arity("BinaryOp", tag, 0, args)?;
            Ok(BinaryOp::ThreeWay)
        }
        other => Err(MirError::UnknownConstructor {
            context: "BinaryOp",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.WideOp`.
fn decode_wide_op(term: &Term) -> Result<WideOp, MirError> {
    let (tag, args) = require_tag(term, "WideOp")?;
    check_arity("WideOp", tag, 0, args)?;
    match tag {
        "overflowing_add" => Ok(WideOp::OverflowingAdd),
        "overflowing_sub" => Ok(WideOp::OverflowingSub),
        "overflowing_mul" => Ok(WideOp::OverflowingMul),
        "widening_mul" => Ok(WideOp::WideningMul),
        "widening_carryless_mul" => Ok(WideOp::WideningCarrylessMul),
        other => Err(MirError::UnknownConstructor {
            context: "WideOp",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.BulkOp`.
fn decode_bulk_op(term: &Term) -> Result<BulkOp, MirError> {
    let (tag, args) = require_tag(term, "BulkOp")?;
    check_arity("BulkOp", tag, 0, args)?;
    match tag {
        "copy_bytes" => Ok(BulkOp::CopyBytes),
        "copy_nonoverlapping" => Ok(BulkOp::CopyNonoverlapping),
        "fill_bytes" => Ok(BulkOp::FillBytes),
        "compare_bytes" => Ok(BulkOp::CompareBytes),
        other => Err(MirError::UnknownConstructor {
            context: "BulkOp",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Ordering`.
fn decode_ordering(term: &Term) -> Result<Ordering, MirError> {
    let (tag, args) = require_tag(term, "Ordering")?;
    check_arity("Ordering", tag, 0, args)?;
    match tag {
        "acquire_release" => Ok(Ordering::AcquireRelease),
        "seq_cst" => Ok(Ordering::SeqCst),
        other => Err(MirError::UnknownConstructor {
            context: "Ordering",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Intrinsic`.
fn decode_intrinsic(term: &Term) -> Result<Intrinsic, MirError> {
    let (tag, args) = require_tag(term, "Intrinsic")?;
    match tag {
        "wide" => {
            check_arity("Intrinsic", tag, 2, args)?;
            Ok(Intrinsic::Wide {
                op: decode_wide_op(&args[0])?,
                pair: decode_ty(&args[1])?,
            })
        }
        "funnel_shl" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::FunnelShl)
        }
        "funnel_shr" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::FunnelShr)
        }
        "select" => {
            check_arity("Intrinsic", tag, 1, args)?;
            Ok(Intrinsic::Select(decode_ty(&args[0])?))
        }
        "repeat" => {
            check_arity("Intrinsic", tag, 1, args)?;
            Ok(Intrinsic::Repeat(decode_ty(&args[0])?))
        }
        "black_box" => {
            check_arity("Intrinsic", tag, 1, args)?;
            Ok(Intrinsic::BlackBox(decode_ty(&args[0])?))
        }
        "transmute" => {
            check_arity("Intrinsic", tag, 2, args)?;
            Ok(Intrinsic::Transmute {
                from: decode_ty(&args[0])?,
                to: decode_ty(&args[1])?,
            })
        }
        "prefetch" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Prefetch)
        }
        "spin_loop" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::SpinLoop)
        }
        "offset" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Offset)
        }
        "distance" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Distance)
        }
        "addr" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Addr)
        }
        "with_addr" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::WithAddr)
        }
        "expose_provenance" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::ExposeProvenance)
        }
        "with_exposed_provenance" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::WithExposedProvenance)
        }
        "map_pages" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::MapPages)
        }
        "unmap_pages" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::UnmapPages)
        }
        "remap_pages" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::RemapPages)
        }
        "atomic_load" => {
            check_arity("Intrinsic", tag, 2, args)?;
            Ok(Intrinsic::AtomicLoad {
                ordering: decode_ordering(&args[0])?,
                ty: decode_ty(&args[1])?,
            })
        }
        "atomic_store" => {
            check_arity("Intrinsic", tag, 2, args)?;
            Ok(Intrinsic::AtomicStore {
                ordering: decode_ordering(&args[0])?,
                ty: decode_ty(&args[1])?,
            })
        }
        "swap" => {
            check_arity("Intrinsic", tag, 2, args)?;
            Ok(Intrinsic::Swap {
                ordering: decode_ordering(&args[0])?,
                ty: decode_ty(&args[1])?,
            })
        }
        "compare_exchange" => {
            check_arity("Intrinsic", tag, 2, args)?;
            Ok(Intrinsic::CompareExchange {
                ordering: decode_ordering(&args[0])?,
                ty: decode_ty(&args[1])?,
            })
        }
        "fetch" => {
            check_arity("Intrinsic", tag, 3, args)?;
            Ok(Intrinsic::Fetch {
                op: decode_binary_op(&args[0])?,
                ordering: decode_ordering(&args[1])?,
                ty: decode_ty(&args[2])?,
            })
        }
        "fence" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Fence)
        }
        "spawn" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Spawn)
        }
        "wait" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Wait)
        }
        "wake" => {
            check_arity("Intrinsic", tag, 0, args)?;
            Ok(Intrinsic::Wake)
        }
        "system_call" => {
            check_arity("Intrinsic", tag, 1, args)?;
            Ok(Intrinsic::SystemCall(require_string(
                &args[0],
                "Intrinsic.system_call name",
            )?))
        }
        other => Err(MirError::UnknownConstructor {
            context: "Intrinsic",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Rvalue`.
fn decode_rvalue(term: &Term) -> Result<Rvalue, MirError> {
    let (tag, args) = require_tag(term, "Rvalue")?;
    match tag {
        "operand" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::Operand(decode_operand(&args[0])?))
        }
        "unary" => {
            check_arity("Rvalue", tag, 3, args)?;
            Ok(Rvalue::Unary {
                op: decode_unary_op(&args[0])?,
                ty: decode_ty(&args[1])?,
                operand: decode_operand(&args[2])?,
            })
        }
        "binary" => {
            check_arity("Rvalue", tag, 4, args)?;
            Ok(Rvalue::Binary {
                op: decode_binary_op(&args[0])?,
                ty: decode_ty(&args[1])?,
                left: decode_operand(&args[2])?,
                right: decode_operand(&args[3])?,
            })
        }
        "mul_add" => {
            check_arity("Rvalue", tag, 5, args)?;
            Ok(Rvalue::MulAdd {
                mode: decode_mode(&args[0])?,
                ty: decode_ty(&args[1])?,
                a: decode_operand(&args[2])?,
                b: decode_operand(&args[3])?,
                c: decode_operand(&args[4])?,
            })
        }
        "cast" => {
            check_arity("Rvalue", tag, 3, args)?;
            Ok(Rvalue::Cast {
                from: decode_ty(&args[0])?,
                to: decode_ty(&args[1])?,
                operand: decode_operand(&args[2])?,
            })
        }
        "truncating_cast" => {
            check_arity("Rvalue", tag, 3, args)?;
            Ok(Rvalue::TruncatingCast {
                from: decode_ty(&args[0])?,
                to: decode_ty(&args[1])?,
                operand: decode_operand(&args[2])?,
            })
        }
        "saturating_cast" => {
            check_arity("Rvalue", tag, 3, args)?;
            Ok(Rvalue::SaturatingCast {
                from: decode_ty(&args[0])?,
                to: decode_ty(&args[1])?,
                operand: decode_operand(&args[2])?,
            })
        }
        "bit_cast" => {
            check_arity("Rvalue", tag, 3, args)?;
            Ok(Rvalue::BitCast {
                from: decode_ty(&args[0])?,
                to: decode_ty(&args[1])?,
                operand: decode_operand(&args[2])?,
            })
        }
        "rounding_cast" => {
            check_arity("Rvalue", tag, 4, args)?;
            Ok(Rvalue::RoundingCast {
                mode: decode_mode(&args[0])?,
                from: decode_ty(&args[1])?,
                to: decode_ty(&args[2])?,
                operand: decode_operand(&args[3])?,
            })
        }
        "choose_bits" => {
            check_arity("Rvalue", tag, 2, args)?;
            Ok(Rvalue::ChooseBits {
                format: decode_float_format(&args[0])?,
                operand: decode_operand(&args[1])?,
            })
        }
        "construct" => {
            check_arity("Rvalue", tag, 3, args)?;
            let ty = decode_ty(&args[0])?;
            let variant = require_u64(&args[1], "construct variant")?;
            let fields = decode_list(&args[2], "construct fields", decode_operand)?;
            Ok(Rvalue::Construct {
                ty,
                variant,
                fields,
            })
        }
        "extract" => {
            check_arity("Rvalue", tag, 3, args)?;
            Ok(Rvalue::Extract {
                operand: decode_operand(&args[0])?,
                variant: require_u64(&args[1], "extract variant")?,
                index: require_u64(&args[2], "extract index")?,
            })
        }
        "variant_of" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::VariantOf(decode_operand(&args[0])?))
        }
        "load" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::Load(decode_place(&args[0])?))
        }
        "address_of" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::AddressOf(decode_place(&args[0])?))
        }
        "variant_at" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::VariantAt(decode_place(&args[0])?))
        }
        "size_of" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::SizeOf(decode_ty(&args[0])?))
        }
        "align_of" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::AlignOf(decode_ty(&args[0])?))
        }
        "size_from" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::SizeFrom(decode_generic_arg(&args[0])?))
        }
        "align_from" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::AlignFrom(decode_generic_arg(&args[0])?))
        }
        "const_value" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::ConstValue(require_u64(
                &args[0],
                "const_value index",
            )?))
        }
        "is_same" => {
            check_arity("Rvalue", tag, 2, args)?;
            Ok(Rvalue::IsSame(
                decode_generic_arg(&args[0])?,
                decode_generic_arg(&args[1])?,
            ))
        }
        "function_pointer" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::FunctionPointer(decode_function_ref(&args[0])?))
        }
        "c_function_pointer" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::CFunctionPointer(require_u64(
                &args[0],
                "c_function_pointer id",
            )?))
        }
        "table_pointer" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::TablePointer(require_u64(
                &args[0],
                "table_pointer witness",
            )?))
        }
        "static_pointer" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::StaticPointer(require_u64(
                &args[0],
                "static_pointer id",
            )?))
        }
        "thread_local_pointer" => {
            check_arity("Rvalue", tag, 1, args)?;
            Ok(Rvalue::ThreadLocalPointer(require_u64(
                &args[0],
                "thread_local_pointer id",
            )?))
        }
        "intrinsic" => {
            check_arity("Rvalue", tag, 2, args)?;
            let intrinsic = decode_intrinsic(&args[0])?;
            let operands = decode_list(&args[1], "intrinsic args", decode_operand)?;
            Ok(Rvalue::Intrinsic {
                intrinsic,
                args: operands,
            })
        }
        other => Err(MirError::UnknownConstructor {
            context: "Rvalue",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Mask`.
fn decode_mask(term: &Term) -> Result<Mask, MirError> {
    let (tag, args) = require_tag(term, "Mask")?;
    check_arity("Mask", tag, 1, args)?;
    let op = decode_operand(&args[0])?;
    match tag {
        "true_lanes" => Ok(Mask::TrueLanes(op)),
        "top_bits" => Ok(Mask::TopBits(op)),
        "set_bits" => Ok(Mask::SetBits(op)),
        "first_lanes" => Ok(Mask::FirstLanes(op)),
        other => Err(MirError::UnknownConstructor {
            context: "Mask",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.VectorOp`.
fn decode_vector_op(term: &Term) -> Result<VectorOp, MirError> {
    let (tag, args) = require_tag(term, "VectorOp")?;
    match tag {
        "each_lane" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::EachLane(Box::new(decode_rvalue(&args[0])?)))
        }
        "all_ones_if" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::AllOnesIf(Box::new(decode_rvalue(&args[0])?)))
        }
        "lane_indices" => {
            check_arity("VectorOp", tag, 0, args)?;
            Ok(VectorOp::LaneIndices)
        }
        "select" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::Select {
                mask: decode_mask(&args[0])?,
                on_true: decode_operand(&args[1])?,
                on_false: decode_operand(&args[2])?,
            })
        }
        "fold" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::Fold {
                op: decode_binary_op(&args[0])?,
                start: decode_operand(&args[1])?,
                lanes: decode_operand(&args[2])?,
            })
        }
        "get_lane" => {
            check_arity("VectorOp", tag, 2, args)?;
            Ok(VectorOp::GetLane {
                lanes: decode_operand(&args[0])?,
                index: decode_operand(&args[1])?,
            })
        }
        "set_lane" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::SetLane {
                lanes: decode_operand(&args[0])?,
                index: decode_operand(&args[1])?,
                value: decode_operand(&args[2])?,
            })
        }
        "shuffle" => {
            check_arity("VectorOp", tag, 3, args)?;
            let indices = decode_list(&args[2], "shuffle indices", |t| {
                require_u64(t, "shuffle index")
            })?;
            Ok(VectorOp::Shuffle {
                first: decode_operand(&args[0])?,
                second: decode_operand(&args[1])?,
                indices,
            })
        }
        "shuffle_by" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::ShuffleBy {
                first: decode_operand(&args[0])?,
                second: decode_operand(&args[1])?,
                indices: decode_operand(&args[2])?,
            })
        }
        "swizzle" => {
            check_arity("VectorOp", tag, 3, args)?;
            let block = decode_option(&args[0], "swizzle block", |t| {
                require_u64(t, "swizzle block value")
            })?;
            Ok(VectorOp::Swizzle {
                block,
                table: decode_operand(&args[1])?,
                indices: decode_operand(&args[2])?,
            })
        }
        "to_bools" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::ToBools(decode_mask(&args[0])?))
        }
        "to_bitmask" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::ToBitmask(decode_operand(&args[0])?))
        }
        "from_array" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::FromArray(decode_operand(&args[0])?))
        }
        "to_array" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::ToArray(decode_operand(&args[0])?))
        }
        "reinterpret" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::Reinterpret(decode_operand(&args[0])?))
        }
        "masked_load" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::MaskedLoad {
                mask: decode_mask(&args[0])?,
                pointer: decode_operand(&args[1])?,
                fallback: decode_operand(&args[2])?,
            })
        }
        "gather" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::Gather {
                mask: decode_mask(&args[0])?,
                pointer: decode_operand(&args[1])?,
                fallback: decode_operand(&args[2])?,
            })
        }
        "masked_store" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::MaskedStore {
                mask: decode_mask(&args[0])?,
                pointer: decode_operand(&args[1])?,
                source: decode_operand(&args[2])?,
            })
        }
        "scatter" => {
            check_arity("VectorOp", tag, 3, args)?;
            Ok(VectorOp::Scatter {
                mask: decode_mask(&args[0])?,
                pointer: decode_operand(&args[1])?,
                source: decode_operand(&args[2])?,
            })
        }
        "sha256_rounds" => {
            check_arity("VectorOp", tag, 2, args)?;
            Ok(VectorOp::Sha256Rounds {
                state: decode_operand(&args[0])?,
                words: decode_operand(&args[1])?,
            })
        }
        "sha256_schedule" => {
            check_arity("VectorOp", tag, 1, args)?;
            Ok(VectorOp::Sha256Schedule {
                words: decode_operand(&args[0])?,
            })
        }
        other => Err(MirError::UnknownConstructor {
            context: "VectorOp",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.AbortKind`.
fn decode_abort_kind(term: &Term) -> Result<AbortKind, MirError> {
    let (tag, args) = require_tag(term, "AbortKind")?;
    check_arity("AbortKind", tag, 0, args)?;
    match tag {
        "user_abort" => Ok(AbortKind::UserAbort),
        "stack_overflow" => Ok(AbortKind::StackOverflow),
        "heap_overflow" => Ok(AbortKind::HeapOverflow),
        "type_overflow" => Ok(AbortKind::TypeOverflow),
        "table_overflow" => Ok(AbortKind::TableOverflow),
        other => Err(MirError::UnknownConstructor {
            context: "AbortKind",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Body` (`skip` / `seq stmt rest`) iteratively.
fn decode_body(mut term: &Term) -> Result<Vec<Stmt>, MirError> {
    let mut stmts = Vec::new();
    loop {
        let (tag, args) = require_tag(term, "Body")?;
        match tag {
            "skip" => {
                check_arity("Body", tag, 0, args)?;
                return Ok(stmts);
            }
            "seq" => {
                check_arity("Body", tag, 2, args)?;
                stmts.push(decode_stmt(&args[0])?);
                term = &args[1];
            }
            other => {
                return Err(MirError::UnknownConstructor {
                    context: "Body",
                    name: other.to_string(),
                });
            }
        }
    }
}

fn decode_arms(mut term: &Term) -> Result<(Vec<SwitchArm>, Vec<Stmt>), MirError> {
    let mut arms = Vec::new();
    loop {
        let (tag, args) = require_tag(term, "Arms")?;
        match tag {
            "arm" => {
                check_arity("Arms", tag, 3, args)?;
                let keys = decode_list(&args[0], "Arms.arm keys", |k| {
                    require_u128(k, "Arms.arm key")
                })?;
                let body = decode_body(&args[1])?;
                arms.push(SwitchArm { keys, body });
                term = &args[2];
            }
            "otherwise" => {
                check_arity("Arms", tag, 1, args)?;
                let otherwise = decode_body(&args[0])?;
                return Ok((arms, otherwise));
            }
            other => {
                return Err(MirError::UnknownConstructor {
                    context: "Arms",
                    name: other.to_string(),
                });
            }
        }
    }
}

/// Decode a `RattleLanguage.Syntax.Statement`.
fn decode_stmt(term: &Term) -> Result<Stmt, MirError> {
    let (tag, args) = require_tag(term, "Statement")?;
    match tag {
        "assign" => {
            check_arity("Statement", tag, 2, args)?;
            Ok(Stmt::Assign {
                local: require_u64(&args[0], "assign local")?,
                rvalue: decode_rvalue(&args[1])?,
            })
        }
        "store" => {
            check_arity("Statement", tag, 2, args)?;
            Ok(Stmt::Store {
                place: decode_place(&args[0])?,
                value: decode_operand(&args[1])?,
            })
        }
        "vector" => {
            check_arity("Statement", tag, 2, args)?;
            Ok(Stmt::Vector {
                dst: require_u64(&args[0], "vector dst")?,
                op: decode_vector_op(&args[1])?,
            })
        }
        "bulk" => {
            check_arity("Statement", tag, 3, args)?;
            let dst = require_u64(&args[0], "bulk dst")?;
            let op = decode_bulk_op(&args[1])?;
            let operands = decode_list(&args[2], "bulk args", decode_operand)?;
            Ok(Stmt::Bulk {
                dst,
                op,
                args: operands,
            })
        }
        "call" => {
            check_arity("Statement", tag, 3, args)?;
            let dst = require_u64(&args[0], "call dst")?;
            let func = decode_function_ref(&args[1])?;
            let operands = decode_list(&args[2], "call args", decode_operand)?;
            Ok(Stmt::Call {
                dst,
                func,
                args: operands,
            })
        }
        "read_constant" => {
            check_arity("Statement", tag, 4, args)?;
            Ok(Stmt::ReadConstant {
                dst: require_u64(&args[0], "read_constant dst")?,
                witness: decode_generic_arg(&args[1])?,
                trait_id: require_u64(&args[2], "read_constant trait_id")?,
                index: require_u64(&args[3], "read_constant index")?,
            })
        }
        "with_storage" => {
            check_arity("Statement", tag, 3, args)?;
            Ok(Stmt::WithStorage {
                local: require_u64(&args[0], "with_storage local")?,
                ty: decode_ty(&args[1])?,
                body: decode_body(&args[2])?,
            })
        }
        "with_witness" => {
            check_arity("Statement", tag, 5, args)?;
            let table = decode_operand(&args[0])?;
            let trait_id = require_u64(&args[1], "with_witness trait_id")?;
            let terms = decode_list(&args[2], "with_witness terms", decode_mir_term)?;
            let variables = decode_list(&args[3], "with_witness variables", decode_ty)?;
            let body = decode_body(&args[4])?;
            Ok(Stmt::WithWitness {
                table,
                trait_id,
                terms,
                variables,
                body,
            })
        }
        "cond" => {
            check_arity("Statement", tag, 3, args)?;
            Ok(Stmt::Cond {
                cond: decode_operand(&args[0])?,
                then_body: decode_body(&args[1])?,
                else_body: decode_body(&args[2])?,
            })
        }
        "switch" => {
            check_arity("Statement", tag, 2, args)?;
            let scrutinee = decode_operand(&args[0])?;
            let (arms, otherwise) = decode_arms(&args[1])?;
            Ok(Stmt::Switch {
                scrutinee,
                arms,
                otherwise,
            })
        }
        "block" => {
            check_arity("Statement", tag, 1, args)?;
            Ok(Stmt::Block(decode_body(&args[0])?))
        }
        "loop" => {
            check_arity("Statement", tag, 1, args)?;
            Ok(Stmt::Loop(decode_body(&args[0])?))
        }
        "exit" => {
            check_arity("Statement", tag, 1, args)?;
            Ok(Stmt::Exit(require_u64(&args[0], "exit depth")?))
        }
        "return" => {
            check_arity("Statement", tag, 1, args)?;
            Ok(Stmt::Return(decode_operand(&args[0])?))
        }
        "label" => {
            check_arity("Statement", tag, 1, args)?;
            Ok(Stmt::Label(require_u64(&args[0], "label id")?))
        }
        "abort" => {
            check_arity("Statement", tag, 1, args)?;
            Ok(Stmt::Abort(decode_abort_kind(&args[0])?))
        }
        "unreachable" => {
            check_arity("Statement", tag, 0, args)?;
            Ok(Stmt::Unreachable)
        }
        other => Err(MirError::UnknownConstructor {
            context: "Statement",
            name: other.to_string(),
        }),
    }
}

/// Decode a `RattleLanguage.Syntax.Constant`.
fn decode_constant(term: &Term) -> Result<Constant, MirError> {
    let (tag, args) = require_tag(term, "Constant")?;
    match tag {
        "scalar_constant" => {
            check_arity("Constant", tag, 2, args)?;
            Ok(Constant::Scalar {
                ty: decode_ty(&args[0])?,
                bits: require_u128(&args[1], "scalar_constant bits")?,
            })
        }
        "aggregate_constant" => {
            check_arity("Constant", tag, 3, args)?;
            let ty = decode_ty(&args[0])?;
            let variant = require_u64(&args[1], "aggregate_constant variant")?;
            let fields = decode_constants(&args[2])?;
            Ok(Constant::Aggregate {
                ty,
                variant,
                fields,
            })
        }
        "repeat_constant" => {
            check_arity("Constant", tag, 3, args)?;
            Ok(Constant::Repeat {
                ty: decode_ty(&args[0])?,
                count: require_u64(&args[1], "repeat_constant count")?,
                element: Box::new(decode_constant(&args[2])?),
            })
        }
        "function_constant" => {
            check_arity("Constant", tag, 2, args)?;
            let id = require_u64(&args[0], "function_constant id")?;
            let gargs = decode_list(&args[1], "function_constant args", |a| {
                require_u64(a, "function_constant arg")
            })?;
            Ok(Constant::Function { id, args: gargs })
        }
        "table_constant" => {
            check_arity("Constant", tag, 1, args)?;
            Ok(Constant::Table {
                witness: require_u64(&args[0], "table_constant witness")?,
            })
        }
        "static_constant" => {
            check_arity("Constant", tag, 2, args)?;
            Ok(Constant::Static {
                id: require_u64(&args[0], "static_constant id")?,
                offset: require_u64(&args[1], "static_constant offset")?,
            })
        }
        other => Err(MirError::UnknownConstructor {
            context: "Constant",
            name: other.to_string(),
        }),
    }
}

fn decode_constants(mut term: &Term) -> Result<Vec<Constant>, MirError> {
    let mut out = Vec::new();
    loop {
        let (tag, args) = require_tag(term, "Constants")?;
        match tag {
            "no_constants" => {
                check_arity("Constants", tag, 0, args)?;
                return Ok(out);
            }
            "next_constant" => {
                check_arity("Constants", tag, 2, args)?;
                out.push(decode_constant(&args[0])?);
                term = &args[1];
            }
            other => {
                return Err(MirError::UnknownConstructor {
                    context: "Constants",
                    name: other.to_string(),
                });
            }
        }
    }
}

fn decode_option<T, F>(term: &Term, context: &'static str, f: F) -> Result<Option<T>, MirError>
where
    F: FnOnce(&Term) -> Result<T, MirError>,
{
    let (tag, args) = require_tag(term, context)?;
    match tag {
        "none" => {
            check_arity(context, tag, 0, args)?;
            Ok(None)
        }
        "some" => {
            check_arity(context, tag, 1, args)?;
            Ok(Some(f(&args[0])?))
        }
        other => Err(MirError::UnknownConstructor {
            context,
            name: other.to_string(),
        }),
    }
}

fn unexpected(context: &'static str, expected: &'static str, term: &Term) -> MirError {
    MirError::UnexpectedTerm {
        context,
        expected,
        found: term.short_display(),
    }
}

fn require_tag<'a>(
    term: &'a Term,
    context: &'static str,
) -> Result<(&'a str, &'a [Term]), MirError> {
    term.tag_and_args()
        .ok_or_else(|| unexpected(context, "constructor application or identifier", term))
}

fn check_arity(
    context: &'static str,
    name: &str,
    expected: usize,
    args: &[Term],
) -> Result<(), MirError> {
    if args.len() != expected {
        return Err(MirError::WrongArity {
            context,
            name: name.to_string(),
            expected,
            found: args.len(),
        });
    }
    Ok(())
}

fn require_field<'a>(
    term: &'a Term,
    context: &'static str,
    field: &'static str,
) -> Result<&'a Term, MirError> {
    if term.as_record().is_none() {
        return Err(unexpected(context, "record", term));
    }
    term.record_field(field)
        .ok_or(MirError::MissingField { context, field })
}

fn require_list<'a>(term: &'a Term, context: &'static str) -> Result<&'a [Term], MirError> {
    term.as_list()
        .ok_or_else(|| unexpected(context, "list", term))
}

fn decode_list<T, F>(term: &Term, context: &'static str, f: F) -> Result<Vec<T>, MirError>
where
    F: FnMut(&Term) -> Result<T, MirError>,
{
    require_list(term, context)?.iter().map(f).collect()
}

fn require_tuple<'a>(
    term: &'a Term,
    context: &'static str,
    len: usize,
) -> Result<&'a [Term], MirError> {
    let items = term
        .as_tuple()
        .ok_or_else(|| unexpected(context, "tuple", term))?;
    if items.len() != len {
        return Err(MirError::WrongArity {
            context,
            name: "tuple".to_string(),
            expected: len,
            found: items.len(),
        });
    }
    Ok(items)
}

fn require_u64(term: &Term, context: &'static str) -> Result<u64, MirError> {
    term.as_u64()
        .ok_or_else(|| unexpected(context, "u64 natural literal", term))
}

fn require_u128(term: &Term, context: &'static str) -> Result<u128, MirError> {
    term.as_u128()
        .ok_or_else(|| unexpected(context, "u128 natural literal", term))
}

fn require_i128(term: &Term, context: &'static str) -> Result<i128, MirError> {
    term.as_i128()
        .ok_or_else(|| unexpected(context, "signed integer (ℤ)", term))
}

fn require_bool(term: &Term, context: &'static str) -> Result<bool, MirError> {
    term.as_bool()
        .ok_or_else(|| unexpected(context, "Bool", term))
}

fn require_string(term: &Term, context: &'static str) -> Result<String, MirError> {
    term.as_string()
        .ok_or_else(|| unexpected(context, "String or Text byte list", term))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_control_flow_operators_constants_and_syscalls() {
        let src = r#"
        record {
          failures = [];
          names = (10, 109 ∷ 97 ∷ 105 ∷ 110 ∷ []) ∷ (20, 83 ∷ 84 ∷ []) ∷ [];
          definitions =
            RattleReference.Encoding.BuiltIn.of_code 10 record {
              generics = record { parameter_count = 0; terms = [] };
              parameters = RattleLanguage.Syntax.int RattleLanguage.Syntax.i64 ∷ [];
              result = RattleLanguage.Syntax.int RattleLanguage.Syntax.u8;
              variables = RattleLanguage.Syntax.int RattleLanguage.Syntax.i64 ∷ RattleLanguage.Syntax.int RattleLanguage.Syntax.u8 ∷ [];
              body =
                RattleLanguage.Syntax.seq
                  (RattleLanguage.Syntax.assign 1
                    (RattleLanguage.Syntax.intrinsic
                      (RattleLanguage.Syntax.system_call "write")
                      (RattleLanguage.Syntax.copy 0 ∷ [])))
                (RattleLanguage.Syntax.seq
                  (RattleLanguage.Syntax.switch
                    (RattleLanguage.Syntax.copy 1)
                    (RattleLanguage.Syntax.arm
                      (0 ∷ 1 ∷ [])
                      (RattleLanguage.Syntax.seq
                        (RattleLanguage.Syntax.assign 2
                          (RattleLanguage.Syntax.unary
                            (RattleLanguage.Syntax.to_whole RattleLanguage.Syntax.strict RattleIeee.Arithmetic.ties_even)
                            (RattleLanguage.Syntax.float RattleIeee.Float.binary64)
                            (RattleLanguage.Syntax.constant (RattleLanguage.Syntax.float RattleIeee.Float.binary64) 4607182418800017408)))
                        RattleLanguage.Syntax.skip)
                      (RattleLanguage.Syntax.otherwise
                        (RattleLanguage.Syntax.seq
                          (RattleLanguage.Syntax.abort RattleLanguage.Syntax.user_abort)
                          RattleLanguage.Syntax.skip))))
                (RattleLanguage.Syntax.seq
                  (RattleLanguage.Syntax.return (RattleLanguage.Syntax.copy 2))
                  RattleLanguage.Syntax.skip))
            }
            ∷ RattleReference.Encoding.BuiltIn.of_static record {
                id = 20;
                terms = [];
                type = RattleLanguage.Syntax.array (RattleLanguage.Syntax.int RattleLanguage.Syntax.u8) 4;
                initial = RattleLanguage.Syntax.repeat_constant
                  (RattleLanguage.Syntax.array (RattleLanguage.Syntax.int RattleLanguage.Syntax.u8) 4)
                  4
                  (RattleLanguage.Syntax.scalar_constant (RattleLanguage.Syntax.int RattleLanguage.Syntax.u8) 65);
                writable = std.Bool.false
              }
            ∷ []
        }
        "#;

        let prog = parse_and_decode(src).unwrap();
        assert_eq!(prog.functions.len(), 1);
        let f = prog.function_by_name("main").unwrap();
        assert_eq!(f.id, 10);
        assert_eq!(f.local_ty(0), Some(&Ty::Int(IntTy::I64)));
        assert_eq!(f.local_ty(2), Some(&Ty::Int(IntTy::U8)));
        assert_eq!(f.body.len(), 3);
        assert!(matches!(
            &f.body[0],
            Stmt::Assign {
                local: 1,
                rvalue: Rvalue::Intrinsic {
                    intrinsic: Intrinsic::SystemCall(name),
                    ..
                }
            } if name == "write"
        ));
        assert!(
            matches!(&f.body[1], Stmt::Switch { arms, otherwise, .. } if arms.len() == 1 && otherwise.len() == 1)
        );

        assert_eq!(prog.statics.len(), 1);
        assert_eq!(prog.statics[0].name.as_deref(), Some("ST"));
        assert!(!prog.statics[0].writable);
    }

    #[test]
    fn surfaces_frontend_failures_cleanly() {
        let src = r#"
        record {
          failures = RattleReference.Prelude.Failures.invalid "type mismatch" ∷ RattleReference.Prelude.Failures.no_fuel ∷ [];
          names = [];
          definitions = []
        }
        "#;
        let err = parse_and_decode(src).unwrap_err();
        assert_eq!(
            err,
            MirError::FrontendFailures(vec![
                Failure::Invalid("type mismatch".into()),
                Failure::NoFuel,
            ])
        );
    }

    #[test]
    fn reports_unknown_constructor_with_context() {
        let term = parse_term("RattleLanguage.Syntax.not_a_type").unwrap();
        let err = decode_ty(&term).unwrap_err();
        assert_eq!(
            err,
            MirError::UnknownConstructor {
                context: "Ty",
                name: "not_a_type".into(),
            }
        );
    }

    #[test]
    fn decodes_real_showcase_mir() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/showcase.mir.txt");
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let prog = parse_and_decode(&raw).expect("showcase.mir.txt should decode cleanly");

        let shape = prog.type_by_name("Shape").expect("Shape enum missing");
        assert_eq!(shape.variants.len(), 2);
        assert_eq!(shape.variants[0], vec![Ty::Int(IntTy::I64)]);
        assert_eq!(
            shape.variants[1],
            vec![Ty::Int(IntTy::I64), Ty::Int(IntTy::I64)]
        );

        let buf32 = prog.type_by_name("Buf32").expect("Buf32 struct missing");
        assert_eq!(buf32.variants.len(), 1);
        assert_eq!(buf32.variants[0], vec![Ty::Int(IntTy::U64); 4]);

        let mut layout_engine = crate::layout::LayoutEngine::for_program(&prog);
        let buf32_layout = layout_engine.struct_layout(buf32.id).unwrap();
        assert_eq!(buf32_layout.size, 32);
        assert_eq!(buf32_layout.align, 8);
        assert_eq!(buf32_layout.field_offsets, vec![0, 8, 16, 24]);

        let expected_fns = ["area_x100", "factorial", "dot_f64", "write_u64_dec", "main"];
        assert_eq!(prog.functions.len(), expected_fns.len());
        for name in expected_fns {
            let f = prog
                .function_by_name(name)
                .unwrap_or_else(|| panic!("expected function `{name}`"));
            assert!(!f.body.is_empty(), "function `{name}` has empty body");
        }
    }
}
