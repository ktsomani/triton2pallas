use crate::ir::{
    AffineAtom, AffineCoeff, AffineExpr, DType, DimExpr, Inst, IrType, Kernel, Module, Op,
    ParamKind,
};
use std::fmt;

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::FP8 => "fp8",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::I8 => "i8",
            DType::Bool => "i1",
        };
        write!(f, "{s}")
    }
}

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrType::Scalar(d) => write!(f, "{d}"),
            IrType::Tile { elem, shape } => {
                write!(f, "tile<")?;
                for (i, d) in shape.iter().enumerate() {
                    if i > 0 {
                        write!(f, "x")?;
                    }
                    write!(f, "{d}")?;
                }
                write!(f, "x{elem}>")
            }
            IrType::Ptr { elem } => write!(f, "ptr<{elem}>"),
            IrType::BlockPtr { elem, shape } => {
                write!(f, "block_ptr<")?;
                for (i, d) in shape.iter().enumerate() {
                    if i > 0 {
                        write!(f, "x")?;
                    }
                    write!(f, "{d}")?;
                }
                write!(f, "x{elem}>")
            }
            IrType::Tuple(elems) => {
                write!(f, "(")?;
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{e}")?;
                }
                write!(f, ")")
            }
            IrType::Void => write!(f, "void"),
        }
    }
}

impl fmt::Display for AffineExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (atom, coeff) in &self.terms {
            if !first {
                write!(f, " + ")?;
            }
            first = false;
            match coeff {
                AffineCoeff::Const(1) => {}
                AffineCoeff::Const(c) => write!(f, "{c}*")?,
                AffineCoeff::Symbolic(syms) => write!(f, "{}*", syms.join("*"))?,
            }
            match atom {
                AffineAtom::ProgramId(ax) => write!(f, "pid({ax})")?,
                AffineAtom::Arange { start, end, .. } => write!(f, "arange({start}, {end})")?,
                AffineAtom::LoopIv(iv) => write!(f, "iv({iv})")?,
                AffineAtom::Symbol(sym) => write!(f, "{sym}")?,
            }
        }
        if self.const_offset != 0 || first {
            if !first {
                write!(f, " + ")?;
            }
            write!(f, "{}", self.const_offset)?;
        }
        Ok(())
    }
}

fn fmt_dims(dims: &[DimExpr]) -> String {
    dims.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_inst(inst: &Inst, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
    let pad = " ".repeat(indent);
    if inst.ty == IrType::Void {
        write!(f, "{pad}")?;
    } else {
        write!(f, "{pad}{} : {} = ", inst.id, inst.ty)?;
    }
    match &inst.op {
        Op::Param(name) => writeln!(f, "param %{name}"),
        Op::ConstInt(v) => writeln!(f, "const.i32 {v}"),
        Op::ConstFloat(v) => writeln!(f, "const.f32 {v:?}"),
        Op::ConstBool(b) => writeln!(f, "const.i1 {b}"),
        Op::ProgramId { axis } => writeln!(f, "tl.program_id({axis})"),
        Op::Arange { start, end } => writeln!(f, "tl.arange({start}, {end})"),
        Op::Affine(expr) => writeln!(f, "affine [{expr}]"),
        Op::MakeBlockPtr {
            base, block_shape, ..
        } => writeln!(
            f,
            "tl.make_block_ptr({base}, block_shape=[{}])",
            fmt_dims(block_shape)
        ),
        Op::Advance { ptr, offsets } => {
            let offs: Vec<String> = offsets.iter().map(ToString::to_string).collect();
            writeln!(f, "tl.advance({ptr}, ({}))", offs.join(", "))
        }
        Op::Load { ptr, mask, other } => {
            write!(f, "tl.load({ptr}")?;
            if let Some(m) = mask {
                write!(f, ", mask={m}")?;
            }
            if let Some(o) = other {
                write!(f, ", other={o}")?;
            }
            writeln!(f, ")")
        }
        Op::Store { ptr, value, mask } => {
            write!(f, "tl.store({ptr}, {value}")?;
            if let Some(m) = mask {
                write!(f, ", mask={m}")?;
            }
            writeln!(f, ")")
        }
        Op::Atomic {
            kind,
            ptr,
            value,
            mask,
        } => {
            write!(f, "tl.atomic_{}({ptr}, {value}", kind.as_str())?;
            if let Some(m) = mask {
                write!(f, ", mask={m}")?;
            }
            writeln!(f, ")")
        }
        Op::ExpandDims { value, axis } => writeln!(f, "expand_dims({value}, axis={axis})"),
        Op::BroadcastTo { value, shape } => {
            writeln!(f, "tl.broadcast_to({value}, [{}])", fmt_dims(shape))
        }
        Op::Reshape { value, shape } => {
            writeln!(f, "tl.reshape({value}, [{}])", fmt_dims(shape))
        }
        Op::Trans { value } => writeln!(f, "tl.trans({value})"),
        Op::Permute { value, dims } => writeln!(f, "tl.permute({value}, {dims:?})"),
        Op::Join { lhs, rhs } => writeln!(f, "tl.join({lhs}, {rhs})"),
        Op::Split { value } => writeln!(f, "tl.split({value})"),
        Op::ExtractTuple { source, index } => writeln!(f, "tuple.extract {source}[{index}]"),
        Op::Interleave { lhs, rhs } => writeln!(f, "tl.interleave({lhs}, {rhs})"),
        Op::Add(a, b) => writeln!(f, "add {a}, {b}"),
        Op::Sub(a, b) => writeln!(f, "sub {a}, {b}"),
        Op::Mul(a, b) => writeln!(f, "mul {a}, {b}"),
        Op::Div(a, b) => writeln!(f, "div {a}, {b}"),
        Op::FloorDiv(a, b) => writeln!(f, "floordiv {a}, {b}"),
        Op::Mod(a, b) => writeln!(f, "mod {a}, {b}"),
        Op::BitAnd(a, b) => writeln!(f, "and {a}, {b}"),
        Op::BitOr(a, b) => writeln!(f, "or {a}, {b}"),
        Op::Maximum(a, b) => writeln!(f, "tl.maximum({a}, {b})"),
        Op::Minimum(a, b) => writeln!(f, "tl.minimum({a}, {b})"),
        Op::Neg(v) => writeln!(f, "neg {v}"),
        Op::Not(v) => writeln!(f, "not {v}"),
        Op::Cmp { op, lhs, rhs } => writeln!(f, "cmp {:?} {lhs}, {rhs}", op),
        Op::Abs(v) => writeln!(f, "tl.abs({v})"),
        Op::Exp(v) => writeln!(f, "tl.exp({v})"),
        Op::Exp2(v) => writeln!(f, "tl.exp2({v})"),
        Op::Log(v) => writeln!(f, "tl.log({v})"),
        Op::Log2(v) => writeln!(f, "tl.log2({v})"),
        Op::Rsqrt(v) => writeln!(f, "tl.rsqrt({v})"),
        Op::Sqrt(v) => writeln!(f, "tl.sqrt({v})"),
        Op::Sigmoid(v) => writeln!(f, "tl.sigmoid({v})"),
        Op::Tanh(v) => writeln!(f, "tl.tanh({v})"),
        Op::Cos(v) => writeln!(f, "tl.cos({v})"),
        Op::Sin(v) => writeln!(f, "tl.sin({v})"),
        Op::Floor(v) => writeln!(f, "tl.floor({v})"),
        Op::Ceil(v) => writeln!(f, "tl.ceil({v})"),
        Op::Cast { value, to } => writeln!(f, "tl.cast({value}, {to})"),
        Op::Where { cond, x, y } => writeln!(f, "tl.where({cond}, {x}, {y})"),
        Op::Sum {
            value,
            axis,
            keep_dims,
        } => writeln!(f, "tl.sum({value}, axis={axis:?}, keep_dims={keep_dims})"),
        Op::Max {
            value,
            axis,
            keep_dims,
        } => writeln!(f, "tl.max({value}, axis={axis:?}, keep_dims={keep_dims})"),
        Op::Min {
            value,
            axis,
            keep_dims,
        } => writeln!(f, "tl.min({value}, axis={axis:?}, keep_dims={keep_dims})"),
        Op::ArgMax { value, axis } => writeln!(f, "tl.argmax({value}, axis={axis})"),
        Op::ArgMin { value, axis } => writeln!(f, "tl.argmin({value}, axis={axis})"),
        Op::CumSum { value, axis } => writeln!(f, "tl.cumsum({value}, axis={axis})"),
        Op::Dot { lhs, rhs, acc } => writeln!(f, "tl.dot({lhs}, {rhs}, acc={acc:?})"),
        Op::Zeros { shape, dtype } => {
            writeln!(f, "tl.zeros([{}], {dtype})", fmt_dims(shape))
        }
        Op::Full {
            shape,
            value,
            dtype,
        } => {
            writeln!(f, "tl.full([{}], {value}, {dtype})", fmt_dims(shape))
        }
        Op::For {
            iv,
            iv_name,
            start,
            end,
            step,
            carries,
            body,
            yielded,
        } => {
            let carry_sig: Vec<String> = carries
                .iter()
                .map(|c| format!("{}={} ({})", c.block_arg, c.init, c.name))
                .collect();
            writeln!(
                f,
                "{} = scf.for {iv} ({iv_name}) = {start} to {end} step {step} iter_args({}) {{",
                inst.id,
                carry_sig.join(", ")
            )?;
            for inner in body {
                fmt_inst(inner, f, indent + 2)?;
            }
            let y_str: Vec<String> = yielded.iter().map(ToString::to_string).collect();
            writeln!(f, "{pad}  scf.yield ({})", y_str.join(", "))?;
            writeln!(f, "{pad}}}")
        }
        Op::If {
            cond,
            then_body,
            then_yield,
            else_body,
            else_yield,
            ..
        } => {
            writeln!(f, "{} = scf.if {cond} {{", inst.id)?;
            for inner in then_body {
                fmt_inst(inner, f, indent + 2)?;
            }
            let ty_str: Vec<String> = then_yield.iter().map(ToString::to_string).collect();
            writeln!(f, "{pad}  scf.yield ({})", ty_str.join(", "))?;
            writeln!(f, "{pad}}} else {{")?;
            for inner in else_body {
                fmt_inst(inner, f, indent + 2)?;
            }
            let ey_str: Vec<String> = else_yield.iter().map(ToString::to_string).collect();
            writeln!(f, "{pad}  scf.yield ({})", ey_str.join(", "))?;
            writeln!(f, "{pad}}}")
        }
        Op::While {
            carries,
            cond_body,
            cond_val,
            body,
            yielded,
        } => {
            let carry_sig: Vec<String> = carries
                .iter()
                .map(|c| format!("{}={}", c.block_arg, c.init))
                .collect();
            writeln!(f, "{} = scf.while ({}) {{", inst.id, carry_sig.join(", "))?;
            for inner in cond_body {
                fmt_inst(inner, f, indent + 2)?;
            }
            writeln!(f, "{pad}  scf.condition({cond_val})")?;
            writeln!(f, "{pad}}} do {{")?;
            for inner in body {
                fmt_inst(inner, f, indent + 2)?;
            }
            let y_str: Vec<String> = yielded.iter().map(ToString::to_string).collect();
            writeln!(f, "{pad}  scf.yield ({})", y_str.join(", "))?;
            writeln!(f, "{pad}}}")
        }
        Op::ExtractCarry { source, index } => writeln!(f, "scf.extract {source}[{index}]"),
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tile.kernel @{}(", self.name)?;
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            match p.kind {
                ParamKind::Pointer { elem_hint } => write!(f, "%{}: ptr<{elem_hint}>", p.name)?,
                ParamKind::Scalar { dtype } => write!(f, "%{}: {dtype}", p.name)?,
                ParamKind::Constexpr { default } => {
                    write!(f, "%{}: constexpr={default:?}", p.name)?;
                }
            }
        }
        writeln!(f, ") {{")?;
        for inst in &self.body {
            fmt_inst(inst, f, 2)?;
        }
        writeln!(f, "}}")
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, k) in self.kernels.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{k}")?;
        }
        Ok(())
    }
}
