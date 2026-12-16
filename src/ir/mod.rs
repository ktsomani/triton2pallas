pub mod display;

use crate::diagnostics::Span;
use std::collections::BTreeMap;
use std::fmt;

/// Scalar element types supported in `TileIR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    FP8,
    I32,
    I64,
    I8,
    Bool,
}

impl DType {
    pub fn byte_width(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I64 => 8,
            DType::FP8 | DType::I8 | DType::Bool => 1,
        }
    }

    pub fn jnp_dtype(self) -> &'static str {
        match self {
            DType::F32 => "jnp.float32",
            DType::F16 => "jnp.float16",
            DType::BF16 => "jnp.bfloat16",
            DType::FP8 => "jnp.float8_e4m3fn",
            DType::I32 => "jnp.int32",
            DType::I64 => "jnp.int64",
            DType::I8 => "jnp.int8",
            DType::Bool => "jnp.bool_",
        }
    }
}

/// Symbolic or static tile dimension (`BLOCK_SIZE` or `128`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DimExpr {
    Const(usize),
    Param(String),
}

impl fmt::Display for DimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DimExpr::Const(v) => write!(f, "{v}"),
            DimExpr::Param(name) => write!(f, "{name}"),
        }
    }
}

/// SSA value type in `TileIR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrType {
    Scalar(DType),
    Tile { elem: DType, shape: Vec<DimExpr> },
    Ptr { elem: DType },
    BlockPtr { elem: DType, shape: Vec<DimExpr> },
    Tuple(Vec<IrType>),
    Void,
}

impl IrType {
    pub fn dtype(&self) -> Option<DType> {
        match self {
            IrType::Scalar(d)
            | IrType::Tile { elem: d, .. }
            | IrType::Ptr { elem: d }
            | IrType::BlockPtr { elem: d, .. } => Some(*d),
            IrType::Tuple(_) | IrType::Void => None,
        }
    }

    pub fn tile_shape(&self) -> Option<&[DimExpr]> {
        match self {
            IrType::Tile { shape, .. } | IrType::BlockPtr { shape, .. } => Some(shape),
            _ => None,
        }
    }
}

/// Unique SSA value identifier (`v0`, `v1`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Basis atom in a normalized affine index expression.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AffineAtom {
    ProgramId(u8),
    /// Index range along tile dimension `dim`, counted from the last. Two equally sized ranges on different dimensions
    /// (or one shared range reused for both) must stay distinct terms.
    Arange {
        start: i64,
        end: String,
        dim: usize,
    },
    /// Iteration number (0, 1, 2, ...) of the named loop, not its induction variable.
    LoopIv(String),
    Symbol(String),
}

/// Coefficient multiplying an `AffineAtom` (integer constant or product of symbolic stride names).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AffineCoeff {
    Const(i64),
    Symbolic(Vec<String>),
}

/// Normalized affine expression: `sum(coeff_i * atom_i) + const_offset`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineExpr {
    pub terms: BTreeMap<AffineAtom, AffineCoeff>,
    pub const_offset: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    pub fn py_sym(self) -> &'static str {
        match self {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicKind {
    Add,
    Max,
    Min,
    Xchg,
    And,
    Or,
}

impl AtomicKind {
    pub fn as_str(self) -> &'static str {
        match self {
            AtomicKind::Add => "add",
            AtomicKind::Max => "max",
            AtomicKind::Min => "min",
            AtomicKind::Xchg => "xchg",
            AtomicKind::And => "and",
            AtomicKind::Or => "or",
        }
    }
}

/// Loop-carried SSA variable binding across structured `For` / `While` regions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarryBinding {
    pub name: String,
    pub init: ValueId,
    pub block_arg: ValueId,
}

/// Compilation tier assigned to a kernel after affine/SCEV and hardware analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoweringTier {
    /// Static VMEM DMA `BlockSpec`s + native MXU/VPU ops.
    Tier1NativeMosaic,
    /// Dynamic HBM refs (`pltpu.MemorySpace.HBM`) or structured `lax.cond`/`lax.while_loop`.
    Tier2DynamicPallas,
    /// Serialized `arbitrary` grid updates / XLA fallback for GPU-only atomics.
    Tier3XlaFallback,
}

impl LoweringTier {
    pub fn label(self) -> &'static str {
        match self {
            LoweringTier::Tier1NativeMosaic => "Tier 1 (Native TPU Mosaic)",
            LoweringTier::Tier2DynamicPallas => "Tier 2 (Emulated Dynamic Pallas)",
            LoweringTier::Tier3XlaFallback => "Tier 3 (XLA Fallback)",
        }
    }
}

/// Typed SSA operation in `TileIR`.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Param(String),
    ConstInt(i64),
    ConstFloat(f64),
    ConstBool(bool),

    // Grid & index intrinsics
    ProgramId {
        axis: u8,
    },
    Arange {
        start: i64,
        end: DimExpr,
    },
    Affine(AffineExpr),

    // Structured block pointers (Triton 2.1+)
    MakeBlockPtr {
        base: ValueId,
        shape: Vec<ValueId>,
        strides: Vec<ValueId>,
        offsets: Vec<ValueId>,
        block_shape: Vec<DimExpr>,
    },
    Advance {
        ptr: ValueId,
        offsets: Vec<ValueId>,
    },

    // Memory operations
    Load {
        ptr: ValueId,
        mask: Option<ValueId>,
        other: Option<ValueId>,
    },
    Store {
        ptr: ValueId,
        value: ValueId,
        mask: Option<ValueId>,
    },
    Atomic {
        kind: AtomicKind,
        ptr: ValueId,
        value: ValueId,
        mask: Option<ValueId>,
    },

    // Shape & layout manipulation
    ExpandDims {
        value: ValueId,
        axis: usize,
    },
    BroadcastTo {
        value: ValueId,
        shape: Vec<DimExpr>,
    },
    Reshape {
        value: ValueId,
        shape: Vec<DimExpr>,
    },
    Trans {
        value: ValueId,
    },
    Permute {
        value: ValueId,
        dims: Vec<usize>,
    },
    Join {
        lhs: ValueId,
        rhs: ValueId,
    },
    Split {
        value: ValueId,
    },
    ExtractTuple {
        source: ValueId,
        index: usize,
    },
    Interleave {
        lhs: ValueId,
        rhs: ValueId,
    },

    // Arithmetic & bitwise
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Div(ValueId, ValueId),
    FloorDiv(ValueId, ValueId),
    Mod(ValueId, ValueId),
    BitAnd(ValueId, ValueId),
    BitOr(ValueId, ValueId),
    Maximum(ValueId, ValueId),
    Minimum(ValueId, ValueId),
    Neg(ValueId),
    Not(ValueId),
    Cmp {
        op: CmpOp,
        lhs: ValueId,
        rhs: ValueId,
    },

    // Unary math & casts
    Abs(ValueId),
    Exp(ValueId),
    Exp2(ValueId),
    Log(ValueId),
    Log2(ValueId),
    Rsqrt(ValueId),
    Sqrt(ValueId),
    Sigmoid(ValueId),
    Tanh(ValueId),
    Cos(ValueId),
    Sin(ValueId),
    Floor(ValueId),
    Ceil(ValueId),
    Cast {
        value: ValueId,
        to: DType,
    },
    Where {
        cond: ValueId,
        x: ValueId,
        y: ValueId,
    },

    // Reductions & scans
    Sum {
        value: ValueId,
        axis: Option<usize>,
        keep_dims: bool,
    },
    Max {
        value: ValueId,
        axis: Option<usize>,
        keep_dims: bool,
    },
    Min {
        value: ValueId,
        axis: Option<usize>,
        keep_dims: bool,
    },
    ArgMax {
        value: ValueId,
        axis: usize,
    },
    ArgMin {
        value: ValueId,
        axis: usize,
    },
    CumSum {
        value: ValueId,
        axis: usize,
    },

    // Matrix multiply & tensor constructors
    Dot {
        lhs: ValueId,
        rhs: ValueId,
        acc: Option<ValueId>,
    },
    Zeros {
        shape: Vec<DimExpr>,
        dtype: DType,
    },
    Full {
        shape: Vec<DimExpr>,
        value: ValueId,
        dtype: DType,
    },

    // Structured control flow (MLIR SCF-style regions with explicit SSA carries)
    For {
        iv: ValueId,
        iv_name: String,
        start: ValueId,
        end: ValueId,
        step: ValueId,
        carries: Vec<CarryBinding>,
        body: Vec<Inst>,
        yielded: Vec<ValueId>,
    },
    If {
        cond: ValueId,
        carry_names: Vec<String>,
        then_body: Vec<Inst>,
        then_yield: Vec<ValueId>,
        else_body: Vec<Inst>,
        else_yield: Vec<ValueId>,
    },
    While {
        carries: Vec<CarryBinding>,
        cond_body: Vec<Inst>,
        cond_val: ValueId,
        body: Vec<Inst>,
        yielded: Vec<ValueId>,
    },
    ExtractCarry {
        source: ValueId,
        index: usize,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inst {
    pub id: ValueId,
    pub ty: IrType,
    pub op: Op,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamKind {
    Pointer { elem_hint: DType },
    Scalar { dtype: DType },
    Constexpr { default: Option<i64> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelParam {
    pub name: String,
    pub kind: ParamKind,
    pub span: Span,
}

/// An indirect gather computed by JAX before the kernel runs: `name = table[index]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gather {
    /// Synthetic kernel input holding the gathered values.
    pub name: String,
    pub table: String,
    /// JAX expression over whole index arrays.
    pub index: String,
    /// Inputs read as indices.
    pub sources: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<KernelParam>,
    /// Filled in by `passes::gather_hoist`; frontends leave it empty.
    pub gathers: Vec<Gather>,
    pub body: Vec<Inst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}
