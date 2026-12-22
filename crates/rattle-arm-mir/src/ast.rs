//! Strongly-typed Rust MIR AST matching `RattleLanguage.Syntax` (`Syntax.antt`).

use std::collections::HashMap;

/// A complete decoded Rattle MIR program.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MirProgram {
    pub types: HashMap<u64, TypeDef>,
    pub functions: Vec<MirFunction>,
    pub statics: Vec<MirStatic>,
    pub impls: Vec<MirImpl>,
    pub thread_locals: Vec<MirThreadLocal>,
    pub names: HashMap<u64, String>,
}

impl MirProgram {
    /// Look up a function by its item name.
    pub fn function_by_name(&self, name: &str) -> Option<&MirFunction> {
        self.functions.iter().find(|f| f.name == name)
    }

    /// Look up a type definition by its item name.
    pub fn type_by_name(&self, name: &str) -> Option<&TypeDef> {
        self.types
            .values()
            .find(|t| t.name.as_deref() == Some(name))
    }
}

/// A MIR function definition (`RattleLanguage.Syntax.Function`).
///
/// Local indices `0..params.len()` refer to `params`; indices `params.len()..` refer to `locals`
/// (matching `Syntax.antt`'s `local_types f = f.parameters ++ f.variables`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirFunction {
    pub id: u64,
    pub name: String,
    pub generics: Generics,
    pub params: Vec<Ty>,
    pub result: Ty,
    pub locals: Vec<Ty>,
    pub body: Vec<Stmt>,
}

impl MirFunction {
    /// Look up the type of a local by its 0-based index across `params ++ locals`.
    pub fn local_ty(&self, local: u64) -> Option<&Ty> {
        let idx = usize::try_from(local).ok()?;
        if idx < self.params.len() {
            self.params.get(idx)
        } else {
            self.locals.get(idx - self.params.len())
        }
    }
}

/// A MIR static definition (`RattleLanguage.Syntax.Static`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirStatic {
    pub id: u64,
    pub name: Option<String>,
    pub terms: Vec<MirTerm>,
    pub ty: Ty,
    pub initial: Constant,
    pub writable: bool,
}

/// A MIR thread-local definition (`RattleLanguage.Syntax.ThreadLocal`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirThreadLocal {
    pub id: u64,
    pub name: Option<String>,
    pub terms: Vec<MirTerm>,
    pub ty: Ty,
}

/// A MIR trait implementation (`RattleLanguage.Syntax.Impl`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirImpl {
    pub id: u128,
    pub trait_id: u128,
    pub generics: Generics,
    pub parts: Vec<u64>,
    pub constants: Vec<ImplConstant>,
    pub methods: Vec<(u128, Vec<u64>)>,
}

/// A constant item in a trait implementation (`RattleLanguage.Syntax.ImplConstant`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImplConstant {
    InStatic(u64),
    Forwarded {
        parameter: u64,
        trait_id: u64,
        index: u64,
    },
    ConstParameter(u64),
}

/// A MIR type definition (`RattleLanguage.Syntax.TypeDefinition`).
///
/// A struct is represented as a single-variant enum (`variants.len() == 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeDef {
    pub id: u64,
    pub name: Option<String>,
    pub generics: Generics,
    pub variants: Vec<Vec<Ty>>,
    pub repr: Repr,
    pub hides_niche: bool,
}

impl TypeDef {
    /// Whether values of this type store an explicit discriminant tag in memory.
    pub fn has_tag(&self) -> bool {
        self.variants.len() > 1 || (self.variants.len() == 1 && self.repr.tag.is_some())
    }

    /// Discriminant value encoded for `variant` (uses `repr.discriminants[variant]` when
    /// present, otherwise defaults to `variant`).
    pub fn discriminant_value(&self, variant: u64) -> u128 {
        usize::try_from(variant)
            .ok()
            .and_then(|idx| self.repr.discriminants.get(idx).copied())
            .map(|d| d as u128)
            .unwrap_or(variant as u128)
    }

    /// Effective integer tag type for this `TypeDef`, or `None` if it carries no tag.
    ///
    /// When `repr.tag` is not specified, chooses the smallest integer type that accommodates
    /// every variant discriminant (derived from both `variants.len()` and `repr.discriminants`).
    pub fn effective_tag_ty(&self) -> Option<IntTy> {
        if !self.has_tag() {
            return None;
        }
        if let Some(tag_ty) = self.repr.tag {
            return Some(tag_ty);
        }
        let mut min_d: i128 = 0;
        let mut max_d: i128 = (self.variants.len().saturating_sub(1)) as i128;
        if !self.repr.discriminants.is_empty() {
            min_d = i128::MAX;
            max_d = i128::MIN;
            for v in 0..self.variants.len() {
                let d = self.repr.discriminants.get(v).copied().unwrap_or(v as i128);
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            }
        }
        let ty = if min_d < 0 {
            if min_d >= i8::MIN as i128 && max_d <= i8::MAX as i128 {
                IntTy::I8
            } else if min_d >= i16::MIN as i128 && max_d <= i16::MAX as i128 {
                IntTy::I16
            } else if min_d >= i32::MIN as i128 && max_d <= i32::MAX as i128 {
                IntTy::I32
            } else if min_d >= i64::MIN as i128 && max_d <= i64::MAX as i128 {
                IntTy::I64
            } else {
                IntTy::I128
            }
        } else if max_d <= u8::MAX as i128 {
            IntTy::U8
        } else if max_d <= u16::MAX as i128 {
            IntTy::U16
        } else if max_d <= u32::MAX as i128 {
            IntTy::U32
        } else if max_d <= u64::MAX as i128 {
            IntTy::U64
        } else {
            IntTy::U128
        };
        Some(ty)
    }
}

/// Representation constraints for a `TypeDef` (`RattleLanguage.Syntax.Repr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repr {
    pub orders: Vec<Vec<u64>>,
    pub discriminants: Vec<i128>,
    pub tag: Option<IntTy>,
    pub align: u64,
    pub valid: Option<(u128, u128)>,
}

impl Default for Repr {
    fn default() -> Self {
        Self {
            orders: Vec::new(),
            discriminants: Vec::new(),
            tag: None,
            align: 1,
            valid: None,
        }
    }
}

/// Generic parameter count and term table (`RattleLanguage.Syntax.Generics`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Generics {
    pub parameter_count: u64,
    pub terms: Vec<MirTerm>,
}

/// A type, const argument, or trait witness term (`RattleLanguage.Syntax.Term`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTerm {
    TypeTerm(Ty),
    NamedTerm { type_id: u128, arguments: Vec<u64> },
    ConstTerm(u64),
    ArrayTerm { element: u64, length: u64 },
    SimdTerm { lane: u64, count: u64 },
    ImplTerm { impl_id: u128, arguments: Vec<u64> },
    PartTerm { witness: u64, index: u64 },
    ApplyTerm { witness: u64, arguments: Vec<u64> },
}

/// Fixed-width integer types (`RattleLanguage.Syntax.IntTy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntTy {
    U8,
    U16,
    U32,
    U64,
    U128,
    I8,
    I16,
    I32,
    I64,
    I128,
}

impl IntTy {
    /// Width in bytes.
    pub const fn byte_size(self) -> u64 {
        match self {
            IntTy::U8 | IntTy::I8 => 1,
            IntTy::U16 | IntTy::I16 => 2,
            IntTy::U32 | IntTy::I32 => 4,
            IntTy::U64 | IntTy::I64 => 8,
            IntTy::U128 | IntTy::I128 => 16,
        }
    }

    /// Whether this integer type is signed.
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            IntTy::I8 | IntTy::I16 | IntTy::I32 | IntTy::I64 | IntTy::I128
        )
    }
}

/// IEEE 754 binary floating-point format (`RattleIeee.Float.Format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatFormat {
    F32,
    F64,
}

impl FloatFormat {
    /// Width in bytes.
    pub const fn byte_size(self) -> u64 {
        match self {
            FloatFormat::F32 => 4,
            FloatFormat::F64 => 8,
        }
    }
}

/// IEEE 754 rounding mode (`RattleIeee.Arithmetic.Rounding`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    TowardZero,
    TowardNegative,
    TowardPositive,
    TiesAway,
    TiesEven,
}

/// MIR type (`RattleLanguage.Syntax.Ty`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Ty {
    Unit,
    Bool,
    Usize,
    Isize,
    RawPointer,
    NonNull,
    Int(IntTy),
    Float(FloatFormat),
    MaybeNan(FloatFormat),
    Array(Box<Ty>, u64),
    Simd(Box<Ty>, u64),
    Named(u64),
    MaybeUninit(Box<Ty>),
    Generic(u64),
}

/// MIR operand (`RattleLanguage.Syntax.Operand`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    Copy(u64),
    Constant { ty: Ty, bits: u128 },
}

/// Memory location (`RattleLanguage.Syntax.Place`).
///
/// In `Syntax.antt`, locals have no address; every `Place` is rooted at a `Deref` of a pointer
/// operand (e.g., a pointer introduced by `Stmt::WithStorage`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    Deref {
        pointer: Operand,
        ty: Ty,
    },
    FieldOf {
        place: Box<Place>,
        variant: u64,
        index: u64,
    },
    ElementOf {
        place: Box<Place>,
        index: Operand,
    },
    Further {
        place: Box<Place>,
        count: Operand,
    },
    Unaligned(Box<Place>),
}

/// Generic argument (`RattleLanguage.Syntax.GenericArg`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenericArg {
    Known(u64),
    FromTable(Operand),
    TablePart { pointer: Operand, index: u64 },
}

/// Callee reference (`RattleLanguage.Syntax.FunctionRef`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FunctionRef {
    Function {
        id: u64,
        args: Vec<GenericArg>,
    },
    Method {
        witness: GenericArg,
        trait_id: u64,
        index: u64,
        args: Vec<GenericArg>,
    },
    Indirect(Operand),
    IndirectC(Operand),
}

/// Overflow / NaN handling mode (`RattleLanguage.Syntax.Mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    Strict,
    Wrapping,
    Saturating,
    AnyNan,
}

/// Unary operator (`RattleLanguage.Syntax.UnaryOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
    Abs(Mode),
    LeadingZeros,
    TrailingZeros,
    CountOnes,
    SwapBytes,
    ReverseBits,
    IsNan,
    Canonical,
    Sqrt(Mode),
    ToWhole(Mode, Rounding),
}

/// Binary operator (`RattleLanguage.Syntax.BinaryOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add(Mode),
    Sub(Mode),
    Mul(Mode),
    Div(Mode),
    Rem(Mode),
    Min(Mode),
    Max(Mode),
    Minimum(Mode),
    Maximum(Mode),
    CopySign,
    BitAnd,
    BitOr,
    BitXor,
    BitNand,
    Shl(Mode),
    Shr(Mode),
    RotateLeft,
    RotateRight,
    BitDeposit,
    BitExtract,
    CarrylessMul,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    ThreeWay,
}

/// Two-result integer arithmetic operator (`RattleLanguage.Syntax.WideOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WideOp {
    OverflowingAdd,
    OverflowingSub,
    OverflowingMul,
    WideningMul,
    WideningCarrylessMul,
}

/// Bulk memory operation (`RattleLanguage.Syntax.BulkOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkOp {
    CopyBytes,
    CopyNonoverlapping,
    FillBytes,
    CompareBytes,
}

/// Atomic memory ordering (`RattleLanguage.Syntax.Ordering`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ordering {
    AcquireRelease,
    SeqCst,
}

/// Compiler intrinsic (`RattleLanguage.Syntax.Intrinsic`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Intrinsic {
    Wide {
        op: WideOp,
        pair: Ty,
    },
    FunnelShl,
    FunnelShr,
    Select(Ty),
    Repeat(Ty),
    BlackBox(Ty),
    Transmute {
        from: Ty,
        to: Ty,
    },
    Prefetch,
    SpinLoop,
    Offset,
    Distance,
    Addr,
    WithAddr,
    ExposeProvenance,
    WithExposedProvenance,
    MapPages,
    UnmapPages,
    RemapPages,
    AtomicLoad {
        ordering: Ordering,
        ty: Ty,
    },
    AtomicStore {
        ordering: Ordering,
        ty: Ty,
    },
    Swap {
        ordering: Ordering,
        ty: Ty,
    },
    CompareExchange {
        ordering: Ordering,
        ty: Ty,
    },
    Fetch {
        op: BinaryOp,
        ordering: Ordering,
        ty: Ty,
    },
    Fence,
    Spawn,
    Wait,
    Wake,
    SystemCall(String),
}

/// Right-hand side expression (`RattleLanguage.Syntax.Rvalue`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rvalue {
    Operand(Operand),
    Unary {
        op: UnaryOp,
        ty: Ty,
        operand: Operand,
    },
    Binary {
        op: BinaryOp,
        ty: Ty,
        left: Operand,
        right: Operand,
    },
    MulAdd {
        mode: Mode,
        ty: Ty,
        a: Operand,
        b: Operand,
        c: Operand,
    },
    Cast {
        from: Ty,
        to: Ty,
        operand: Operand,
    },
    TruncatingCast {
        from: Ty,
        to: Ty,
        operand: Operand,
    },
    SaturatingCast {
        from: Ty,
        to: Ty,
        operand: Operand,
    },
    BitCast {
        from: Ty,
        to: Ty,
        operand: Operand,
    },
    RoundingCast {
        mode: Mode,
        from: Ty,
        to: Ty,
        operand: Operand,
    },
    ChooseBits {
        format: FloatFormat,
        operand: Operand,
    },
    Construct {
        ty: Ty,
        variant: u64,
        fields: Vec<Operand>,
    },
    Extract {
        operand: Operand,
        variant: u64,
        index: u64,
    },
    VariantOf(Operand),
    Load(Place),
    AddressOf(Place),
    VariantAt(Place),
    SizeOf(Ty),
    AlignOf(Ty),
    SizeFrom(GenericArg),
    AlignFrom(GenericArg),
    ConstValue(u64),
    IsSame(GenericArg, GenericArg),
    FunctionPointer(FunctionRef),
    CFunctionPointer(u64),
    TablePointer(u64),
    StaticPointer(u64),
    ThreadLocalPointer(u64),
    Intrinsic {
        intrinsic: Intrinsic,
        args: Vec<Operand>,
    },
}

/// SIMD lane mask (`RattleLanguage.Syntax.Mask`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mask {
    TrueLanes(Operand),
    TopBits(Operand),
    SetBits(Operand),
    FirstLanes(Operand),
}

/// SIMD vector operation (`RattleLanguage.Syntax.VectorOp`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorOp {
    EachLane(Box<Rvalue>),
    AllOnesIf(Box<Rvalue>),
    LaneIndices,
    Select {
        mask: Mask,
        on_true: Operand,
        on_false: Operand,
    },
    Fold {
        op: BinaryOp,
        start: Operand,
        lanes: Operand,
    },
    GetLane {
        lanes: Operand,
        index: Operand,
    },
    SetLane {
        lanes: Operand,
        index: Operand,
        value: Operand,
    },
    Shuffle {
        first: Operand,
        second: Operand,
        indices: Vec<u64>,
    },
    ShuffleBy {
        first: Operand,
        second: Operand,
        indices: Operand,
    },
    Swizzle {
        block: Option<u64>,
        table: Operand,
        indices: Operand,
    },
    ToBools(Mask),
    ToBitmask(Operand),
    FromArray(Operand),
    ToArray(Operand),
    Reinterpret(Operand),
    MaskedLoad {
        mask: Mask,
        pointer: Operand,
        fallback: Operand,
    },
    Gather {
        mask: Mask,
        pointer: Operand,
        fallback: Operand,
    },
    MaskedStore {
        mask: Mask,
        pointer: Operand,
        source: Operand,
    },
    Scatter {
        mask: Mask,
        pointer: Operand,
        source: Operand,
    },
    Sha256Rounds {
        state: Operand,
        words: Operand,
    },
    Sha256Schedule {
        words: Operand,
    },
}

/// Abort reason (`RattleLanguage.Syntax.AbortKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbortKind {
    UserAbort,
    StackOverflow,
    HeapOverflow,
    TypeOverflow,
    TableOverflow,
}

/// A single arm of a `Stmt::Switch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchArm {
    pub keys: Vec<u128>,
    pub body: Vec<Stmt>,
}

/// Structured MIR statement (`RattleLanguage.Syntax.Statement`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stmt {
    Assign {
        local: u64,
        rvalue: Rvalue,
    },
    Store {
        place: Place,
        value: Operand,
    },
    Vector {
        dst: u64,
        op: VectorOp,
    },
    Bulk {
        dst: u64,
        op: BulkOp,
        args: Vec<Operand>,
    },
    Call {
        dst: u64,
        func: FunctionRef,
        args: Vec<Operand>,
    },
    ReadConstant {
        dst: u64,
        witness: GenericArg,
        trait_id: u64,
        index: u64,
    },
    WithStorage {
        local: u64,
        ty: Ty,
        body: Vec<Stmt>,
    },
    WithWitness {
        table: Operand,
        trait_id: u64,
        terms: Vec<MirTerm>,
        variables: Vec<Ty>,
        body: Vec<Stmt>,
    },
    Cond {
        cond: Operand,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Switch {
        scrutinee: Operand,
        arms: Vec<SwitchArm>,
        otherwise: Vec<Stmt>,
    },
    Block(Vec<Stmt>),
    Loop(Vec<Stmt>),
    Exit(u64),
    Return(Operand),
    Label(u64),
    Abort(AbortKind),
    Unreachable,
}

/// Precomputed constant value (`RattleLanguage.Syntax.Constant`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constant {
    Scalar {
        ty: Ty,
        bits: u128,
    },
    Aggregate {
        ty: Ty,
        variant: u64,
        fields: Vec<Constant>,
    },
    Repeat {
        ty: Ty,
        count: u64,
        element: Box<Constant>,
    },
    Function {
        id: u64,
        args: Vec<u64>,
    },
    Table {
        witness: u64,
    },
    Static {
        id: u64,
        offset: u64,
    },
}

/// Rattle reference frontend failure (`RattleReference.Prelude.Failures.Failure`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Invalid(String),
    Undecided(String),
    NoFuel,
    InternalError(String),
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::Invalid(msg) => write!(f, "invalid: {msg}"),
            Failure::Undecided(msg) => write!(f, "undecided: {msg}"),
            Failure::NoFuel => write!(f, "out of fuel"),
            Failure::InternalError(msg) => write!(f, "internal error: {msg}"),
        }
    }
}
