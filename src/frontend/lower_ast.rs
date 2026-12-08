use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{
    CmpOp, DType, DimExpr, Inst, IrType, Kernel, KernelParam, Module, Op, ParamKind, ValueId,
};
use rustpython_parser::ast::{self, Ranged};
use rustpython_parser::{parse, Mode};
use std::collections::{HashMap, HashSet};

fn span_of<T: Ranged>(node: &T) -> Span {
    let r = node.range();
    Span::new(usize::from(r.start()), usize::from(r.end()))
}

pub fn lower_source(source: &str, filename: &str) -> Result<Module, Diagnostic> {
    let parsed = parse(source, Mode::Module, filename).map_err(|err| {
        let offset = usize::from(err.offset);
        Diagnostic::ParseError {
            message: err.error.to_string(),
            span: Span::new(offset, (offset + 1).min(source.len())),
        }
    })?;

    let stmts = match parsed {
        ast::Mod::Module(m) => m.body,
        _ => {
            return Err(Diagnostic::ParseError {
                message: "Expected a Python module".to_string(),
                span: Span::default(),
            })
        }
    };

    let mut kernels = Vec::new();
    for stmt in &stmts {
        if let ast::Stmt::FunctionDef(func) = stmt {
            if has_triton_jit_decorator(&func.decorator_list) {
                kernels.push(lower_kernel(func)?);
            }
        }
    }

    if kernels.is_empty() {
        return Err(Diagnostic::NoTritonKernel {
            span: Span::new(0, source.len().min(1)),
        });
    }

    Ok(Module { kernels })
}

fn has_triton_jit_decorator(decorators: &[ast::Expr]) -> bool {
    decorators.iter().any(|dec| match dec {
        ast::Expr::Attribute(attr) => attr.attr.as_str() == "jit",
        ast::Expr::Name(name) => name.id.as_str() == "jit",
        ast::Expr::Call(call) => has_triton_jit_decorator(&[*call.func.clone()]),
        _ => false,
    })
}

fn is_constexpr_annotation(ann: &ast::Expr) -> bool {
    match ann {
        ast::Expr::Attribute(attr) => attr.attr.as_str() == "constexpr",
        ast::Expr::Name(name) => name.id.as_str() == "constexpr",
        _ => false,
    }
}

struct Lowerer {
    next_id: u32,
    insts: Vec<Inst>,
    env: HashMap<String, ValueId>,
    types: HashMap<ValueId, IrType>,
    /// Tracks which parameter names are used as base pointers in memory ops.
    ptr_params: HashSet<String>,
    constexpr_params: HashSet<String>,
}

impl Lowerer {
    fn new() -> Self {
        Self {
            next_id: 0,
            insts: Vec::new(),
            env: HashMap::new(),
            types: HashMap::new(),
            ptr_params: HashSet::new(),
            constexpr_params: HashSet::new(),
        }
    }

    fn emit(&mut self, ty: IrType, op: Op, span: Span) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        self.types.insert(id, ty.clone());
        self.insts.push(Inst { id, ty, op, span });
        id
    }

    fn ty_of(&self, id: ValueId) -> IrType {
        self.types
            .get(&id)
            .cloned()
            .unwrap_or(IrType::Scalar(DType::F32))
    }

    fn lower_stmt(&mut self, stmt: &ast::Stmt) -> Result<(), Diagnostic> {
        match stmt {
            ast::Stmt::Assign(assign) => {
                if assign.targets.len() != 1 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "chained assignment".into(),
                        reason: "Only single-target assignments are supported in Triton kernels"
                            .into(),
                        span: span_of(assign),
                    });
                }
                let val = self.lower_expr(&assign.value)?;
                match &assign.targets[0] {
                    ast::Expr::Name(name) => {
                        self.env.insert(name.id.to_string(), val);
                        Ok(())
                    }
                    other => Err(Diagnostic::UnsupportedConstruct {
                        construct: "non-identifier assignment target".into(),
                        reason: "Assignment target must be a local variable name".into(),
                        span: span_of(other),
                    }),
                }
            }
            ast::Stmt::AugAssign(aug) => {
                let target_name = match aug.target.as_ref() {
                    ast::Expr::Name(n) => n.id.to_string(),
                    other => {
                        return Err(Diagnostic::UnsupportedConstruct {
                            construct: "augmented assignment target".into(),
                            reason: "Augmented assignment target must be a variable".into(),
                            span: span_of(other),
                        })
                    }
                };
                let lhs = *self.env.get(&target_name).ok_or_else(|| {
                    Diagnostic::UndefinedVariable {
                        name: target_name.clone(),
                        span: span_of(aug),
                    }
                })?;
                let rhs = self.lower_expr(&aug.value)?;
                let res = self.lower_binop_values(lhs, &aug.op, rhs, span_of(aug))?;
                self.env.insert(target_name, res);
                Ok(())
            }
            ast::Stmt::Expr(expr_stmt) => {
                let _ = self.lower_expr(&expr_stmt.value)?;
                Ok(())
            }
            ast::Stmt::For(for_stmt) => self.lower_for(for_stmt),
            ast::Stmt::While(w) => Err(Diagnostic::UnsupportedConstruct {
                construct: "while loop".into(),
                reason: "TPU Mosaic requires statically bounded structured loops; data-dependent `while` loops cannot be lowered".into(),
                span: span_of(w),
            }),
            ast::Stmt::If(if_stmt) => Err(Diagnostic::UnsupportedConstruct {
                construct: "if branch".into(),
                reason: "Data-dependent control flow (`if`) is not supported on TPU Mosaic; use predicated `tl.where` instead".into(),
                span: span_of(if_stmt),
            }),
            ast::Stmt::Pass(_) => Ok(()),
            other => Err(Diagnostic::UnsupportedConstruct {
                construct: format!("{other:?}")
                    .split('(')
                    .next()
                    .unwrap_or("stmt")
                    .into(),
                reason: "Statement kind is not supported in Triton-to-Pallas lowering".into(),
                span: span_of(other),
            }),
        }
    }

    fn lower_for(&mut self, for_stmt: &ast::StmtFor) -> Result<(), Diagnostic> {
        let iv_name = match for_stmt.target.as_ref() {
            ast::Expr::Name(n) => n.id.to_string(),
            other => {
                return Err(Diagnostic::UnsupportedConstruct {
                    construct: "for-loop target".into(),
                    reason: "Loop induction variable must be a simple identifier".into(),
                    span: span_of(other),
                })
            }
        };

        let (start, end, step) = match for_stmt.iter.as_ref() {
            ast::Expr::Call(call) if is_name(&call.func, "range") => {
                let span = span_of(call);
                match call.args.as_slice() {
                    [e] => (
                        self.emit(IrType::Scalar(DType::I32), Op::ConstInt(0), span),
                        self.lower_expr(e)?,
                        self.emit(IrType::Scalar(DType::I32), Op::ConstInt(1), span),
                    ),
                    [s, e] => (
                        self.lower_expr(s)?,
                        self.lower_expr(e)?,
                        self.emit(IrType::Scalar(DType::I32), Op::ConstInt(1), span),
                    ),
                    [s, e, st] => (
                        self.lower_expr(s)?,
                        self.lower_expr(e)?,
                        self.lower_expr(st)?,
                    ),
                    _ => {
                        return Err(Diagnostic::UnsupportedConstruct {
                            construct: "range(...)".into(),
                            reason: "range() expects 1, 2, or 3 arguments".into(),
                            span,
                        })
                    }
                }
            }
            other => {
                return Err(Diagnostic::UnsupportedConstruct {
                    construct: "for-loop iterator".into(),
                    reason: "Only structured `for i in range(...)` loops can be lowered to Pallas"
                        .into(),
                    span: span_of(other),
                })
            }
        };

        let iv = ValueId(self.next_id);
        self.next_id += 1;
        self.types.insert(iv, IrType::Scalar(DType::I32));
        let prev_iv = self.env.insert(iv_name.clone(), iv);

        let outer_insts = std::mem::take(&mut self.insts);
        for s in &for_stmt.body {
            self.lower_stmt(s)?;
        }
        let body = std::mem::replace(&mut self.insts, outer_insts);

        if let Some(old) = prev_iv {
            self.env.insert(iv_name.clone(), old);
        } else {
            self.env.remove(&iv_name);
        }

        self.emit(
            IrType::Void,
            Op::For {
                iv,
                iv_name,
                start,
                end,
                step,
                body,
            },
            span_of(for_stmt),
        );
        Ok(())
    }

    fn lower_expr(&mut self, expr: &ast::Expr) -> Result<ValueId, Diagnostic> {
        let span = span_of(expr);
        match expr {
            ast::Expr::Name(name) => {
                let id_str = name.id.as_str();
                self.env
                    .get(id_str)
                    .copied()
                    .ok_or_else(|| Diagnostic::UndefinedVariable {
                        name: id_str.to_string(),
                        span,
                    })
            }
            ast::Expr::Constant(c) => match &c.value {
                ast::Constant::Int(n) => {
                    let v = n.to_string().parse::<i64>().map_err(|_| {
                        Diagnostic::UnsupportedConstruct {
                            construct: "bigint literal".into(),
                            reason: "Integer literal overflows i64".into(),
                            span,
                        }
                    })?;
                    Ok(self.emit(IrType::Scalar(DType::I32), Op::ConstInt(v), span))
                }
                ast::Constant::Float(f) => {
                    Ok(self.emit(IrType::Scalar(DType::F32), Op::ConstFloat(*f), span))
                }
                ast::Constant::Bool(b) => {
                    Ok(self.emit(IrType::Scalar(DType::Bool), Op::ConstBool(*b), span))
                }
                _ => Err(Diagnostic::UnsupportedConstruct {
                    construct: "constant literal".into(),
                    reason: "Only numeric and boolean literals are supported in TileIR".into(),
                    span,
                }),
            },
            ast::Expr::UnaryOp(u) => {
                let operand = self.lower_expr(&u.operand)?;
                match u.op {
                    ast::UnaryOp::USub => {
                        let ty = self.ty_of(operand);
                        Ok(self.emit(ty, Op::Neg(operand), span))
                    }
                    _ => Err(Diagnostic::UnsupportedConstruct {
                        construct: "unary operator".into(),
                        reason: "Only unary negation (`-x`) is supported".into(),
                        span,
                    }),
                }
            }
            ast::Expr::BinOp(bin) => {
                let lhs = self.lower_expr(&bin.left)?;
                let rhs = self.lower_expr(&bin.right)?;
                self.lower_binop_values(lhs, &bin.op, rhs, span)
            }
            ast::Expr::Compare(cmp) => {
                if cmp.ops.len() != 1 || cmp.comparators.len() != 1 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "chained comparison".into(),
                        reason: "Chained comparisons are not supported; split with `&`".into(),
                        span,
                    });
                }
                let lhs = self.lower_expr(&cmp.left)?;
                let rhs = self.lower_expr(&cmp.comparators[0])?;
                let op = match cmp.ops[0] {
                    ast::CmpOp::Lt => CmpOp::Lt,
                    ast::CmpOp::LtE => CmpOp::Le,
                    ast::CmpOp::Gt => CmpOp::Gt,
                    ast::CmpOp::GtE => CmpOp::Ge,
                    ast::CmpOp::Eq => CmpOp::Eq,
                    ast::CmpOp::NotEq => CmpOp::Ne,
                    _ => {
                        return Err(Diagnostic::UnsupportedConstruct {
                            construct: "comparison operator".into(),
                            reason: "Only numeric comparisons (<, <=, >, >=, ==, !=) are supported"
                                .into(),
                            span,
                        })
                    }
                };
                let ty = broadcast_type(&self.ty_of(lhs), &self.ty_of(rhs), Some(DType::Bool));
                Ok(self.emit(ty, Op::Cmp { op, lhs, rhs }, span))
            }
            ast::Expr::Subscript(sub) => {
                let value = self.lower_expr(&sub.value)?;
                let axis = match sub.slice.as_ref() {
                    ast::Expr::Tuple(t) if t.elts.len() == 2 => {
                        let is_none = |e: &ast::Expr| {
                            matches!(e, ast::Expr::Constant(c) if matches!(c.value, ast::Constant::None))
                        };
                        if is_none(&t.elts[0]) {
                            0
                        } else if is_none(&t.elts[1]) {
                            1
                        } else {
                            return Err(Diagnostic::UnsupportedConstruct {
                                construct: "subscript".into(),
                                reason: "Only `[:, None]` and `[None, :]` broadcasting slices are supported".into(),
                                span,
                            });
                        }
                    }
                    _ => {
                        return Err(Diagnostic::UnsupportedConstruct {
                            construct: "subscript".into(),
                            reason: "Only 2D `[:, None]` / `[None, :]` broadcasting slices are supported".into(),
                            span,
                        });
                    }
                };
                let ty = self.ty_of(value);
                Ok(self.emit(ty, Op::ExpandDims { value, axis }, span))
            }
            ast::Expr::Call(call) => self.lower_call(call),
            other => Err(Diagnostic::UnsupportedConstruct {
                construct: format!("{other:?}")
                    .split('(')
                    .next()
                    .unwrap_or("expr")
                    .into(),
                reason: "Expression is not supported in TileIR frontend".into(),
                span,
            }),
        }
    }

    fn lower_binop_values(
        &mut self,
        lhs: ValueId,
        op: &ast::Operator,
        rhs: ValueId,
        span: Span,
    ) -> Result<ValueId, Diagnostic> {
        let lhs_ty = self.ty_of(lhs);
        let rhs_ty = self.ty_of(rhs);
        let result_ty = broadcast_type(&lhs_ty, &rhs_ty, None);

        let ir_op = match op {
            ast::Operator::Add => Op::Add(lhs, rhs),
            ast::Operator::Sub => Op::Sub(lhs, rhs),
            ast::Operator::Mult => Op::Mul(lhs, rhs),
            ast::Operator::Div => Op::Div(lhs, rhs),
            ast::Operator::FloorDiv => Op::FloorDiv(lhs, rhs),
            ast::Operator::Mod => Op::Mod(lhs, rhs),
            ast::Operator::BitAnd => Op::BitAnd(lhs, rhs),
            ast::Operator::BitOr => Op::BitOr(lhs, rhs),
            _ => {
                return Err(Diagnostic::UnsupportedConstruct {
                    construct: format!("{op:?}"),
                    reason: "Binary operator is not supported in TileIR".into(),
                    span,
                })
            }
        };

        Ok(self.emit(result_ty, ir_op, span))
    }

    fn lower_call(&mut self, call: &ast::ExprCall) -> Result<ValueId, Diagnostic> {
        let span = span_of(call);
        let tl_fn = match call.func.as_ref() {
            ast::Expr::Attribute(attr) => attr.attr.as_str(),
            ast::Expr::Name(n) => n.id.as_str(),
            _ => {
                return Err(Diagnostic::UnsupportedConstruct {
                    construct: "indirect call".into(),
                    reason: "Only direct `tl.*` calls are supported".into(),
                    span,
                })
            }
        };

        // Explicit zero-silent-fallback rejection for GPU-only warp/atomic ops.
        if tl_fn.starts_with("atomic_") {
            return Err(Diagnostic::UnsupportedConstruct {
                construct: format!("tl.{tl_fn}"),
                reason: "TPU Mosaic does not support GPU-style HBM atomic read-modify-write operations inside Pallas kernels".into(),
                span,
            });
        }

        match tl_fn {
            "program_id" => {
                let axis = extract_int_arg(call, 0, "axis", span)? as u8;
                Ok(self.emit(IrType::Scalar(DType::I32), Op::ProgramId { axis }, span))
            }
            "arange" => {
                let start = extract_int_arg(call, 0, "start", span)?;
                let end_expr = call.args.get(1).ok_or_else(|| {
                    Diagnostic::UnsupportedConstruct {
                        construct: "tl.arange".into(),
                        reason: "tl.arange requires (start, end) arguments".into(),
                        span,
                    }
                })?;
                let end_dim = match end_expr {
                    ast::Expr::Constant(c) => match &c.value {
                        ast::Constant::Int(n) => {
                            DimExpr::Const(n.to_string().parse::<usize>().unwrap_or(0))
                        }
                        _ => {
                            return Err(Diagnostic::UnsupportedConstruct {
                                construct: "tl.arange end".into(),
                                reason: "tl.arange end must be an integer or tl.constexpr".into(),
                                span,
                            })
                        }
                    },
                    ast::Expr::Name(n) => DimExpr::Param(n.id.to_string()),
                    _ => {
                        return Err(Diagnostic::UnsupportedConstruct {
                            construct: "tl.arange end".into(),
                            reason: "tl.arange end must be an integer or tl.constexpr".into(),
                            span,
                        })
                    }
                };
                let ty = IrType::Tile {
                    elem: DType::I32,
                    shape: vec![end_dim.clone()],
                };
                Ok(self.emit(
                    ty,
                    Op::Arange {
                        start,
                        end: end_dim,
                    },
                    span,
                ))
            }
            "load" => {
                let ptr_expr = call.args.first().ok_or_else(|| {
                    Diagnostic::UnsupportedConstruct {
                        construct: "tl.load".into(),
                        reason: "tl.load requires a pointer expression".into(),
                        span,
                    }
                })?;
                self.mark_base_pointer_param(ptr_expr);
                let ptr = self.lower_expr(ptr_expr)?;
                let mask = find_kwarg(call, "mask")
                    .map(|e| self.lower_expr(e))
                    .transpose()?;
                let other = find_kwarg(call, "other")
                    .map(|e| self.lower_expr(e))
                    .transpose()?;

                let ty = match self.ty_of(ptr) {
                    IrType::Tile { shape, .. } => IrType::Tile {
                        elem: DType::F32,
                        shape,
                    },
                    _ => IrType::Scalar(DType::F32),
                };
                Ok(self.emit(ty, Op::Load { ptr, mask, other }, span))
            }
            "store" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.store".into(),
                        reason: "tl.store requires (pointer, value) arguments".into(),
                        span,
                    });
                }
                self.mark_base_pointer_param(&call.args[0]);
                let ptr = self.lower_expr(&call.args[0])?;
                let value = self.lower_expr(&call.args[1])?;
                let mask = find_kwarg(call, "mask")
                    .map(|e| self.lower_expr(e))
                    .transpose()?;
                Ok(self.emit(IrType::Void, Op::Store { ptr, value, mask }, span))
            }
            "exp" | "rsqrt" | "sqrt" | "sigmoid" | "cos" | "sin" => {
                let arg = call.args.first().ok_or_else(|| {
                    Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Unary math op requires 1 argument".into(),
                        span,
                    }
                })?;
                let val = self.lower_expr(arg)?;
                let ty = self.ty_of(val);
                let op = match tl_fn {
                    "exp" => Op::Exp(val),
                    "rsqrt" => Op::Rsqrt(val),
                    "sqrt" => Op::Sqrt(val),
                    "sigmoid" => Op::Sigmoid(val),
                    "cos" => Op::Cos(val),
                    "sin" => Op::Sin(val),
                    _ => unreachable!(),
                };
                Ok(self.emit(ty, op, span))
            }
            "sum" | "max" => {
                let arg = call.args.first().ok_or_else(|| {
                    Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Reduction requires an input tensor".into(),
                        span,
                    }
                })?;
                let value = self.lower_expr(arg)?;
                let axis = find_kwarg(call, "axis")
                    .or_else(|| call.args.get(1))
                    .and_then(|e| match e {
                        ast::Expr::Constant(c) => match &c.value {
                            ast::Constant::Int(n) => n.to_string().parse::<usize>().ok(),
                            _ => None,
                        },
                        _ => None,
                    });
                let keep_dims = find_kwarg(call, "keep_dims").is_some_and(|e| {
                    matches!(e, ast::Expr::Constant(c) if matches!(c.value, ast::Constant::Bool(true)))
                });
                let elem = self.ty_of(value).dtype().unwrap_or(DType::F32);
                let out_ty = if keep_dims {
                    self.ty_of(value)
                } else {
                    IrType::Scalar(elem)
                };
                let op = if tl_fn == "sum" {
                    Op::Sum {
                        value,
                        axis,
                        keep_dims,
                    }
                } else {
                    Op::Max {
                        value,
                        axis,
                        keep_dims,
                    }
                };
                Ok(self.emit(out_ty, op, span))
            }
            "dot" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.dot".into(),
                        reason: "tl.dot requires (lhs, rhs) arguments".into(),
                        span,
                    });
                }
                let lhs = self.lower_expr(&call.args[0])?;
                let rhs = self.lower_expr(&call.args[1])?;
                let acc = find_kwarg(call, "acc")
                    .map(|e| self.lower_expr(e))
                    .transpose()?;
                let ty = self.ty_of(lhs);
                Ok(self.emit(ty, Op::Dot { lhs, rhs, acc }, span))
            }
            "zeros" => {
                let shape_expr = call.args.first().ok_or_else(|| {
                    Diagnostic::UnsupportedConstruct {
                        construct: "tl.zeros".into(),
                        reason: "tl.zeros requires a shape tuple".into(),
                        span,
                    }
                })?;
                let mut shape = Vec::new();
                if let ast::Expr::Tuple(t) = shape_expr {
                    for elt in &t.elts {
                        match elt {
                            ast::Expr::Constant(c) => {
                                if let ast::Constant::Int(n) = &c.value {
                                    shape.push(DimExpr::Const(
                                        n.to_string().parse::<usize>().unwrap_or(1),
                                    ));
                                }
                            }
                            ast::Expr::Name(n) => shape.push(DimExpr::Param(n.id.to_string())),
                            _ => {}
                        }
                    }
                }
                let ty = IrType::Tile {
                    elem: DType::F32,
                    shape: shape.clone(),
                };
                Ok(self.emit(
                    ty,
                    Op::Zeros {
                        shape,
                        dtype: DType::F32,
                    },
                    span,
                ))
            }
            "where" => {
                if call.args.len() < 3 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.where".into(),
                        reason: "tl.where requires (condition, x, y)".into(),
                        span,
                    });
                }
                let cond = self.lower_expr(&call.args[0])?;
                let x = self.lower_expr(&call.args[1])?;
                let y = self.lower_expr(&call.args[2])?;
                let ty = self.ty_of(x);
                Ok(self.emit(ty, Op::Where { cond, x, y }, span))
            }
            other => Err(Diagnostic::UnsupportedConstruct {
                construct: format!("tl.{other}"),
                reason: "Triton builtin is not supported or not yet lowered".into(),
                span,
            }),
        }
    }

    /// Recursively walks a pointer arithmetic AST (e.g. `x_ptr + offsets`) to identify
    /// which kernel parameter acts as the base device pointer.
    fn mark_base_pointer_param(&mut self, expr: &ast::Expr) {
        match expr {
            ast::Expr::Name(n) => {
                let name = n.id.as_str();
                if !self.constexpr_params.contains(name) && name.ends_with("_ptr") {
                    self.ptr_params.insert(name.to_string());
                } else if let Some(&vid) = self.env.get(name) {
                    if let Some(inst) = self.insts.iter().find(|i| i.id == vid) {
                        if let Op::Param(p) = &inst.op {
                            if !self.constexpr_params.contains(p) {
                                self.ptr_params.insert(p.clone());
                            }
                        }
                    }
                }
            }
            ast::Expr::BinOp(b) => {
                self.mark_base_pointer_param(&b.left);
                self.mark_base_pointer_param(&b.right);
            }
            _ => {}
        }
    }
}

fn lower_kernel(func: &ast::StmtFunctionDef) -> Result<Kernel, Diagnostic> {
    let mut lowerer = Lowerer::new();
    let mut params = Vec::new();

    for arg_with_default in &func.args.args {
        let name = arg_with_default.def.arg.to_string();
        let span = span_of(&arg_with_default.def);
        let is_constexpr = arg_with_default
            .def
            .annotation
            .as_deref()
            .is_some_and(is_constexpr_annotation);

        let default_int = arg_with_default.default.as_deref().and_then(|e| match e {
            ast::Expr::Constant(c) => match &c.value {
                ast::Constant::Int(n) => n.to_string().parse::<i64>().ok(),
                _ => None,
            },
            _ => None,
        });

        let (kind, init_ty) = if is_constexpr {
            lowerer.constexpr_params.insert(name.clone());
            (
                ParamKind::Constexpr {
                    default: default_int,
                },
                IrType::Scalar(DType::I32),
            )
        } else if name.ends_with("_ptr") {
            lowerer.ptr_params.insert(name.clone());
            (
                ParamKind::Pointer {
                    elem_hint: DType::F32,
                },
                IrType::Ptr { elem: DType::F32 },
            )
        } else {
            (
                ParamKind::Scalar { dtype: DType::I32 },
                IrType::Scalar(DType::I32),
            )
        };

        let vid = lowerer.emit(init_ty, Op::Param(name.clone()), span);
        lowerer.env.insert(name.clone(), vid);
        params.push(KernelParam { name, kind, span });
    }

    for stmt in &func.body {
        lowerer.lower_stmt(stmt)?;
    }

    // Refine pointer params discovered during body lowering (for non-`*_ptr` names).
    for p in &mut params {
        if lowerer.ptr_params.contains(&p.name) {
            p.kind = ParamKind::Pointer {
                elem_hint: DType::F32,
            };
        }
    }

    Ok(Kernel {
        name: func.name.to_string(),
        params,
        body: lowerer.insts,
        span: span_of(func),
    })
}

fn is_name(expr: &ast::Expr, expected: &str) -> bool {
    matches!(expr, ast::Expr::Name(n) if n.id.as_str() == expected)
}

fn find_kwarg<'a>(call: &'a ast::ExprCall, name: &str) -> Option<&'a ast::Expr> {
    call.keywords.iter().find_map(|kw| {
        kw.arg
            .as_ref()
            .filter(|id| id.as_str() == name)
            .map(|_| &kw.value)
    })
}

fn extract_int_arg(
    call: &ast::ExprCall,
    pos: usize,
    kw_name: &str,
    span: Span,
) -> Result<i64, Diagnostic> {
    let expr = call
        .args
        .get(pos)
        .or_else(|| find_kwarg(call, kw_name))
        .ok_or_else(|| Diagnostic::UnsupportedConstruct {
            construct: kw_name.into(),
            reason: format!("Missing required integer argument `{kw_name}`"),
            span,
        })?;
    match expr {
        ast::Expr::Constant(c) => match &c.value {
            ast::Constant::Int(n) => {
                n.to_string()
                    .parse::<i64>()
                    .map_err(|_| Diagnostic::UnsupportedConstruct {
                        construct: kw_name.into(),
                        reason: "Integer argument out of range".into(),
                        span,
                    })
            }
            _ => Err(Diagnostic::UnsupportedConstruct {
                construct: kw_name.into(),
                reason: "Expected an integer literal".into(),
                span,
            }),
        },
        _ => Err(Diagnostic::UnsupportedConstruct {
            construct: kw_name.into(),
            reason: "Expected a compile-time integer constant".into(),
            span,
        }),
    }
}

fn broadcast_type(lhs: &IrType, rhs: &IrType, force_elem: Option<DType>) -> IrType {
    let elem = force_elem.unwrap_or_else(|| {
        let l = lhs.dtype().unwrap_or(DType::F32);
        let r = rhs.dtype().unwrap_or(DType::F32);
        if l == DType::F32 || r == DType::F32 {
            DType::F32
        } else {
            l
        }
    });

    match (lhs.tile_shape(), rhs.tile_shape()) {
        (Some(s), _) | (_, Some(s)) => IrType::Tile {
            elem,
            shape: s.to_vec(),
        },
        (None, None) => IrType::Scalar(elem),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTOR_ADD_SRC: &str = r#"
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
"#;

    #[test]
    fn lowers_vector_add_to_typed_tile_ir() {
        let module = lower_source(VECTOR_ADD_SRC, "vector_add.py").expect("should parse and lower");
        assert_eq!(module.kernels.len(), 1);

        let k = &module.kernels[0];
        assert_eq!(k.name, "vector_add_kernel");
        assert_eq!(k.params.len(), 5);
        assert!(matches!(k.params[0].kind, ParamKind::Pointer { .. }));
        assert!(matches!(k.params[1].kind, ParamKind::Pointer { .. }));
        assert!(matches!(k.params[2].kind, ParamKind::Pointer { .. }));
        assert!(matches!(k.params[3].kind, ParamKind::Scalar { .. }));
        assert!(matches!(k.params[4].kind, ParamKind::Constexpr { .. }));

        assert!(k
            .body
            .iter()
            .any(|i| matches!(i.op, Op::ProgramId { axis: 0 })));
        assert!(k.body.iter().any(|i| matches!(
            &i.op,
            Op::Arange { start: 0, end: DimExpr::Param(p) } if p == "BLOCK_SIZE"
        )));
        assert_eq!(
            k.body
                .iter()
                .filter(|i| matches!(i.op, Op::Load { .. }))
                .count(),
            2
        );
        assert_eq!(
            k.body
                .iter()
                .filter(|i| matches!(i.op, Op::Store { .. }))
                .count(),
            1
        );

        let dump = module.to_string();
        assert!(dump.contains("tile.kernel @vector_add_kernel("));
        assert!(dump.contains("program_id(0)"));
        assert!(dump.contains("arange(0, BLOCK_SIZE) : tile<BLOCK_SIZExi32>"));
        assert!(dump.contains("store("));
    }

    #[test]
    fn rejects_atomic_add_with_structured_diagnostic() {
        let src = r#"
@triton.jit
def bad_atomic(x_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    tl.atomic_add(x_ptr + offs, 1.0)
"#;
        let err = lower_source(src, "bad_atomic.py").expect_err("atomic_add must fail");
        match err {
            Diagnostic::UnsupportedConstruct {
                construct,
                reason,
                span,
            } => {
                assert_eq!(construct, "tl.atomic_add");
                assert!(reason.contains("TPU Mosaic"));
                assert!(span.end > span.start);
            }
            other => panic!("Expected UnsupportedConstruct, got {other:?}"),
        }
    }

    #[test]
    fn rejects_while_loop_with_structured_diagnostic() {
        let src = r#"
@triton.jit
def bad_while(x_ptr, n):
    i = 0
    while i < n:
        i += 1
"#;
        let err = lower_source(src, "bad_while.py").expect_err("while loop must fail");
        assert!(matches!(
            err,
            Diagnostic::UnsupportedConstruct { construct, .. } if construct == "while loop"
        ));
    }
}