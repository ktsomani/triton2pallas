pub mod display;

use crate::diagnostics::Span;
use std::collections::BTreeMap;

/// Unique SSA value identifier (`%0`, `%1`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

/// Classification of how cleanly a Triton kernel maps to TPU Mosaic hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoweringTier {
    /// Tier 1: Native Pallas TPU Mosaic (static BlockSpecs, VMEM DMA, MXU/VPU).
    Tier1NativeMosaic,
    /// Tier 2: Emulated Dynamic Pallas (`lax.fori_loop`, `lax.cond`, `lax.while_loop`, HBM dynamic slices).
    Tier2DynamicPallas,
    /// Tier 3: XLA / JAX fallback (GPU-only atomics lowered via scatter/serialization).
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

/// Scalar element data types supported by TileIR and JAX/Pallas lowering.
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

    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::FP8 => "fp8",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::I8 => "i8",
            DType::Bool => "bool",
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

/// Symbolic or static tile dimension expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DimExpr {
    Const(usize),
    Param(String),
}

/// Static type of an SSA value in TileIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrType {
    Scalar(DType),
    Ptr { elem: DType },
    BlockPtr { elem: DType, shape: Vec<DimExpr> },
    Tile { elem: DType, shape: Vec<DimExpr> },
    Void,
}

impl IrType {
    pub fn dtype(&self) -> Option<DType> {
        match self {
            IrType::Scalar(dt)
            | IrType::Ptr { elem: dt }
            | IrType::BlockPtr { elem: dt, .. }
            | IrType::Tile { elem: dt, .. } => Some(*dt),
            IrType::Void => None,
        }
    }

    pub fn tile_shape(&self) -> Option<&[DimExpr]> {
        match self {
            IrType::Tile { shape, .. } | IrType::BlockPtr { shape, .. } => Some(shape),
            _ => None,
        }
    }
}

/// Classification of a `@triton.jit` kernel parameter.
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

/// Symbolic affine index atom used during pointer-to-`BlockSpec` and SCEV recovery.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AffineAtom {
    ProgramId(u8),
    Arange { start: i64, end: String },
    Symbol(String),
    LoopIv(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineExpr {
    pub terms: BTreeMap<AffineAtom, AffineCoeff>,
    pub const_offset: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AffineCoeff {
    Const(i64),
    Symbolic(Vec<String>),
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
    pub fn as_str(self) -> &'static str {
        match self {
            CmpOp::Lt => "lt",
            CmpOp::Le => "le",
            CmpOp::Gt => "gt",
            CmpOp::Ge => "ge",
            CmpOp::Eq => "eq",
            CmpOp::Ne => "ne",
        }
    }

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

/// Explicit SSA carry binding for structured loops (`For` / `While`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarryBinding {
    pub name: String,
    pub init: ValueId,
    pub block_arg: ValueId,
}

/// Core SSA operations in `TileIR` v0.3.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Param(String),
    ConstInt(i64),
    ConstFloat(f64),
    ConstBool(bool),

    ProgramId {
        axis: u8,
    },
    Arange {
        start: i64,
        end: DimExpr,
    },
    Affine(AffineExpr),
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
    Cmp {
        op: CmpOp,
        lhs: ValueId,
        rhs: ValueId,
    },

    Neg(ValueId),
    Not(ValueId),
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
    Sum {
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

    /// Structured counted loop with explicit SSA loop-carried state (Phi / yield).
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
    /// Structured runtime conditional with explicit SSA yielded values (Tier 2 `lax.cond`).
    If {
        cond: ValueId,
        carry_names: Vec<String>,
        then_body: Vec<Inst>,
        then_yield: Vec<ValueId>,
        else_body: Vec<Inst>,
        else_yield: Vec<ValueId>,
    },
    /// Structured data-dependent while loop with explicit SSA carries (Tier 2 `lax.while_loop`).
    While {
        carries: Vec<CarryBinding>,
        cond_body: Vec<Inst>,
        cond_val: ValueId,
        body: Vec<Inst>,
        yielded: Vec<ValueId>,
    },
    /// Extracts the `index`-th yielded SSA value produced by a `For`, `If`, or `While` region.
    ExtractCarry {
        source: ValueId,
        index: usize,
    },
}

/// A single typed SSA instruction with source span.
#[derive(Debug, Clone, PartialEq)]
pub struct Inst {
    pub id: ValueId,
    pub ty: IrType,
    pub op: Op,
    pub span: Span,
}

/// A lowered `@triton.jit` kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<KernelParam>,
    pub body: Vec<Inst>,
    pub span: Span,
}

/// Top-level compilation unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}
