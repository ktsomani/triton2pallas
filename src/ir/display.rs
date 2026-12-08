use crate::ir::{DimExpr, Inst, IrType, Kernel, Module, Op, ParamKind, ValueId};
use std::fmt;

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

impl fmt::Display for DimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DimExpr::Const(n) => write!(f, "{n}"),
            DimExpr::Param(name) => write!(f, "{name}"),
        }
    }
}

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrType::Scalar(dt) => write!(f, "{}", dt.as_str()),
            IrType::Ptr { elem } => write!(f, "ptr<{}>", elem.as_str()),
            IrType::Tile { elem, shape } => {
                write!(f, "tile<")?;
                for (i, dim) in shape.iter().enumerate() {
                    if i > 0 {
                        write!(f, "x")?;
                    }
                    write!(f, "{dim}")?;
                }
                write!(f, "x{}>", elem.as_str())
            }
            IrType::Void => write!(f, "void"),
        }
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (idx, kernel) in self.kernels.iter().enumerate() {
            if idx > 0 {
                writeln!(f)?;
            }
            write!(f, "{kernel}")?;
        }
        Ok(())
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tile.kernel @{}(", self.name)?;
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            match &p.kind {
                ParamKind::Pointer { elem_hint } => {
                    write!(f, "%{}: ptr<{}>", p.name, elem_hint.as_str())?
                }
                ParamKind::Scalar { dtype } => write!(f, "%{}: {}", p.name, dtype.as_str())?,
                ParamKind::Constexpr { default: Some(v) } => {
                    write!(f, "%{}: constexpr = {v}", p.name)?
                }
                ParamKind::Constexpr { default: None } => write!(f, "%{}: constexpr", p.name)?,
            }
        }
        writeln!(f, ") {{")?;
        for inst in &self.body {
            fmt_inst(f, inst, 2)?;
        }
        writeln!(f, "}}")
    }
}

fn fmt_inst(f: &mut fmt::Formatter<'_>, inst: &Inst, indent: usize) -> fmt::Result {
    let pad = " ".repeat(indent);
    if matches!(inst.ty, IrType::Void) {
        write!(f, "{pad}")?;
    } else {
        write!(f, "{pad}{} = ", inst.id)?;
    }

    match &inst.op {
        Op::Param(name) => writeln!(f, "param @{name} : {}", inst.ty),
        Op::ConstInt(v) => writeln!(f, "const.i64 {v} : {}", inst.ty),
        Op::ConstFloat(v) => writeln!(f, "const.f32 {v:?} : {}", inst.ty),
        Op::ConstBool(v) => writeln!(f, "const.bool {v} : {}", inst.ty),
        Op::ProgramId { axis } => writeln!(f, "program_id({axis}) : {}", inst.ty),
        Op::Arange { start, end } => writeln!(f, "arange({start}, {end}) : {}", inst.ty),
        Op::Affine(expr) => writeln!(f, "affine({expr:?}) : {}", inst.ty),
        Op::ExpandDims { value, axis } => {
            writeln!(f, "expand_dims({value}, axis={axis}) : {}", inst.ty)
        }
        Op::Load { ptr, mask, other } => {
            write!(f, "load({ptr}")?;
            if let Some(m) = mask {
                write!(f, ", mask={m}")?;
            }
            if let Some(o) = other {
                write!(f, ", other={o}")?;
            }
            writeln!(f, ") : {}", inst.ty)
        }
        Op::Store { ptr, value, mask } => {
            write!(f, "store({ptr}, {value}")?;
            if let Some(m) = mask {
                write!(f, ", mask={m}")?;
            }
            writeln!(f, ")")
        }
        Op::Add(a, b) => writeln!(f, "add({a}, {b}) : {}", inst.ty),
        Op::Sub(a, b) => writeln!(f, "sub({a}, {b}) : {}", inst.ty),
        Op::Mul(a, b) => writeln!(f, "mul({a}, {b}) : {}", inst.ty),
        Op::Div(a, b) => writeln!(f, "div({a}, {b}) : {}", inst.ty),
        Op::FloorDiv(a, b) => writeln!(f, "floordiv({a}, {b}) : {}", inst.ty),
        Op::Mod(a, b) => writeln!(f, "mod({a}, {b}) : {}", inst.ty),
        Op::BitAnd(a, b) => writeln!(f, "and({a}, {b}) : {}", inst.ty),
        Op::BitOr(a, b) => writeln!(f, "or({a}, {b}) : {}", inst.ty),
        Op::Cmp { op, lhs, rhs } => writeln!(f, "cmp.{}({lhs}, {rhs}) : {}", op.as_str(), inst.ty),
        Op::Neg(v) => writeln!(f, "neg({v}) : {}", inst.ty),
        Op::Exp(v) => writeln!(f, "exp({v}) : {}", inst.ty),
        Op::Rsqrt(v) => writeln!(f, "rsqrt({v}) : {}", inst.ty),
        Op::Sqrt(v) => writeln!(f, "sqrt({v}) : {}", inst.ty),
        Op::Sigmoid(v) => writeln!(f, "sigmoid({v}) : {}", inst.ty),
        Op::Cos(v) => writeln!(f, "cos({v}) : {}", inst.ty),
        Op::Sin(v) => writeln!(f, "sin({v}) : {}", inst.ty),
        Op::Cast { value, to } => writeln!(f, "cast({value} -> {}) : {}", to.as_str(), inst.ty),
        Op::Where { cond, x, y } => writeln!(f, "where({cond}, {x}, {y}) : {}", inst.ty),
        Op::Max {
            value,
            axis,
            keep_dims,
        } => writeln!(
            f,
            "reduce.max({value}, axis={axis:?}, keep_dims={keep_dims}) : {}",
            inst.ty
        ),
        Op::Sum {
            value,
            axis,
            keep_dims,
        } => writeln!(
            f,
            "reduce.sum({value}, axis={axis:?}, keep_dims={keep_dims}) : {}",
            inst.ty
        ),
        Op::Dot { lhs, rhs, acc } => {
            write!(f, "dot({lhs}, {rhs}")?;
            if let Some(a) = acc {
                write!(f, ", acc={a}")?;
            }
            writeln!(f, ") : {}", inst.ty)
        }
        Op::Zeros { shape, dtype } => {
            write!(f, "zeros([")?;
            for (i, d) in shape.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{d}")?;
            }
            writeln!(f, "], {}) : {}", dtype.as_str(), inst.ty)
        }
        Op::For {
            iv,
            iv_name,
            start,
            end,
            step,
            body,
        } => {
            writeln!(f, "for {iv} /* {iv_name} */ = {start} to {end} step {step} {{")?;
            for inner in body {
                fmt_inst(f, inner, indent + 2)?;
            }
            writeln!(f, "{pad}}}")
        }
    }
}