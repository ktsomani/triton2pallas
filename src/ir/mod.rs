pub mod display;

use crate::diagnostics::Span;
use std::collections::BTreeMap;

/// Unique SSA value identifier (`%0`, `%1`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

/// Scalar element data types supported by TPU Mosaic lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    I32,
    I64,
    Bool,
}

impl DType {
    /// Storage width in bytes (used by Phase 2 VMEM estimator).
    pub fn byte_width(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I64 => 8,
            DType::Bool => 1,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::Bool => "bool",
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
    Tile { elem: DType, shape: Vec<DimExpr> },
    Void,
}

impl IrType {
    pub fn dtype(&self) -> Option<DType> {
        match self {
            IrType::Scalar(dt) | IrType::Ptr { elem: dt } | IrType::Tile { elem: dt, .. } => {
                Some(*dt)
            }
            IrType::Void => None,
        }
    }

    pub fn tile_shape(&self) -> Option<&[DimExpr]> {
        match self {
            IrType::Tile { shape, .. } => Some(shape),
            _ => None,
        }
    }
}

/// Classification of a `@triton.jit` kernel parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamKind {
    /// Device buffer pointer (`x_ptr`, `out_ptr`, ...) -> lowered to Pallas `Ref`.
    Pointer { elem_hint: DType },
    /// Runtime scalar argument (`n_elements`, `stride_am`, `eps`, ...).
    Scalar { dtype: DType },
    /// Compile-time constant (`BLOCK_SIZE: tl.constexpr`).
    Constexpr { default: Option<i64> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelParam {
    pub name: String,
    pub kind: ParamKind,
    pub span: Span,
}

/// Symbolic affine index expression:
/// `const_offset + sum_i (coeff_i * atom_i)`
/// Used in Phase 2 (`affine_recovery.rs`) to synthesize Pallas `BlockSpec`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AffineAtom {
    ProgramId(u8),
    Arange { start: i64, end: String },
    Symbol(String),
    LoopIv(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineExpr {
    /// Linear terms keyed by `AffineAtom` with symbolic or integer stride multipliers.
    pub terms: BTreeMap<AffineAtom, AffineCoeff>,
    pub const_offset: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AffineCoeff {
    Const(i64),
    /// Symbolic stride product, e.g., `BLOCK_SIZE` or `stride_am`.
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
}

/// Core SSA operations in `TileIR`.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    // Parameters & literals
    Param(String),
    ConstInt(i64),
    ConstFloat(f64),
    ConstBool(bool),

    // Grid & tile indexing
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

    // Memory ops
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

    // Elementwise binary ops
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Div(ValueId, ValueId),
    FloorDiv(ValueId, ValueId),
    Mod(ValueId, ValueId),
    BitAnd(ValueId, ValueId),
    BitOr(ValueId, ValueId),
    Cmp {
        op: CmpOp,
        lhs: ValueId,
        rhs: ValueId,
    },

    // Elementwise unary & math ops
    Neg(ValueId),
    Exp(ValueId),
    Rsqrt(ValueId),
    Sqrt(ValueId),
    Sigmoid(ValueId),
    Cos(ValueId),
    Sin(ValueId),
    Cast {
        value: ValueId,
        to: DType,
    },
    Where {
        cond: ValueId,
        x: ValueId,
        y: ValueId,
    },

    // Reductions, initializers, and matmul
    Max {
        value: ValueId,
        axis: Option<usize>,
        keep_dims: bool,
    },
    Sum {
        value: ValueId,
        axis: Option<usize>,
        keep_dims: bool,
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

    // Structured loops (e.g., K-dimension reduction loop in blocked matmul)
    For {
        iv: ValueId,
        iv_name: String,
        start: ValueId,
        end: ValueId,
        step: ValueId,
        body: Vec<Inst>,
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