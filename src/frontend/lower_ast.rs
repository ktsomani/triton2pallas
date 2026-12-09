use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{
    AtomicKind, CarryBinding, CmpOp, DType, DimExpr, Inst, IrType, Kernel, KernelParam, Module, Op,
    ParamKind, ValueId,
};
use rustpython_parser::ast::{self, Ranged};
use rustpython_parser::{parse, Mode};
use std::collections::{BTreeSet, HashMap, HashSet};

fn span_of<T: Ranged>(node: &T) -> Span {
    let r = node.range();
    Span::new(usize::from(r.start()), usize::from(r.end()))
}

pub fn lower_source(
    source: &str,
    filename: &str,
    constexpr_overrides: &HashMap<String, i64>,
) -> Result<Module, Diagnostic> {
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
                kernels.push(lower_kernel(func, constexpr_overrides)?);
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
        ast::Expr::Attribute(attr) => {
            attr.attr.as_str() == "jit" || attr.attr.as_str() == "autotune"
        }
        ast::Expr::Name(name) => name.id.as_str() == "jit" || name.id.as_str() == "autotune",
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
    ptr_params: HashSet<String>,
    constexpr_params: HashSet<String>,
    /// Known compile-time integer/boolean values for `tl.constexpr` partial evaluation.
    constexpr_vals: HashMap<String, i64>,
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
            constexpr_vals: HashMap::new(),
        }
    }

    fn fresh_id(&mut self, ty: IrType) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        self.types.insert(id, ty);
        id
    }

    fn emit(&mut self, ty: IrType, op: Op, span: Span) -> ValueId {
        let id = self.fresh_id(ty.clone());
        self.insts.push(Inst { id, ty, op, span });
        id
    }

    fn ty_of(&self, id: ValueId) -> IrType {
        self.types
            .get(&id)
            .cloned()
            .unwrap_or(IrType::Scalar(DType::F32))
    }

    /// Partial-evaluation helper for `tl.constexpr` integer expressions.
    fn eval_constexpr_int(&self, expr: &ast::Expr) -> Option<i64> {
        match expr {
            ast::Expr::Constant(c) => match &c.value {
                ast::Constant::Int(n) => n.to_string().parse::<i64>().ok(),
                ast::Constant::Bool(b) => Some(if *b { 1 } else { 0 }),
                _ => None,
            },
            ast::Expr::Name(n) => self.constexpr_vals.get(n.id.as_str()).copied(),
            ast::Expr::UnaryOp(u) => {
                let v = self.eval_constexpr_int(&u.operand)?;
                match u.op {
                    ast::UnaryOp::USub => Some(-v),
                    ast::UnaryOp::UAdd => Some(v),
                    ast::UnaryOp::Not => Some(if v == 0 { 1 } else { 0 }),
                    _ => None,
                }
            }
            ast::Expr::BinOp(b) => {
                let l = self.eval_constexpr_int(&b.left)?;
                let r = self.eval_constexpr_int(&b.right)?;
                match b.op {
                    ast::Operator::Add => Some(l + r),
                    ast::Operator::Sub => Some(l - r),
                    ast::Operator::Mult => Some(l * r),
                    ast::Operator::FloorDiv if r != 0 => Some(l.div_euclid(r)),
                    ast::Operator::Mod if r != 0 => Some(l.rem_euclid(r)),
                    _ => None,
                }
            }
            ast::Expr::Call(call) => {
                let name = match call.func.as_ref() {
                    ast::Expr::Attribute(a) => a.attr.as_str(),
                    ast::Expr::Name(n) => n.id.as_str(),
                    _ => return None,
                };
                if name == "cdiv" && call.args.len() == 2 {
                    let a = self.eval_constexpr_int(&call.args[0])?;
                    let b = self.eval_constexpr_int(&call.args[1])?;
                    if b > 0 {
                        return Some((a + b - 1) / b);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Partial-evaluation helper for `if CONSTEXPR:` dead-branch pruning.
    fn eval_constexpr_bool(&self, expr: &ast::Expr) -> Option<bool> {
        match expr {
            ast::Expr::Constant(c) => match &c.value {
                ast::Constant::Bool(b) => Some(*b),
                ast::Constant::Int(n) => Some(n.to_string().parse::<i64>().ok()? != 0),
                _ => None,
            },
            ast::Expr::Name(n) => self.constexpr_vals.get(n.id.as_str()).map(|&v| v != 0),
            ast::Expr::UnaryOp(u) if matches!(u.op, ast::UnaryOp::Not) => {
                self.eval_constexpr_bool(&u.operand).map(|b| !b)
            }
            ast::Expr::BoolOp(b) => {
                let mut acc = matches!(b.op, ast::BoolOp::And);
                for v in &b.values {
                    let bv = self.eval_constexpr_bool(v)?;
                    acc = match b.op {
                        ast::BoolOp::And => acc && bv,
                        ast::BoolOp::Or => acc || bv,
                    };
                }
                Some(acc)
            }
            ast::Expr::Compare(cmp) if cmp.ops.len() == 1 && cmp.comparators.len() == 1 => {
                let l = self.eval_constexpr_int(&cmp.left)?;
                let r = self.eval_constexpr_int(&cmp.comparators[0])?;
                Some(match cmp.ops[0] {
                    ast::CmpOp::Lt => l < r,
                    ast::CmpOp::LtE => l <= r,
                    ast::CmpOp::Gt => l > r,
                    ast::CmpOp::GtE => l >= r,
                    ast::CmpOp::Eq => l == r,
                    ast::CmpOp::NotEq => l != r,
                    _ => return None,
                })
            }
            _ => None,
        }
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
                        let var = name.id.to_string();
                        if let Some(cval) = self.eval_constexpr_int(&assign.value) {
                            self.constexpr_vals.insert(var.clone(), cval);
                        } else {
                            self.constexpr_vals.remove(&var);
                        }
                        self.env.insert(var, val);
                        Ok(())
                    }
                    other => Err(Diagnostic::UnsupportedConstruct {
                        construct: "non-identifier assignment target".into(),
                        reason: "Assignment target must be a local variable name".into(),
                        span: span_of(other),
                    }),
                }
            }
            ast::Stmt::AnnAssign(ann) => {
                if let Some(value) = &ann.value {
                    let val = self.lower_expr(value)?;
                    if let ast::Expr::Name(name) = ann.target.as_ref() {
                        self.env.insert(name.id.to_string(), val);
                    }
                }
                Ok(())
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
                let lhs =
                    *self
                        .env
                        .get(&target_name)
                        .ok_or_else(|| Diagnostic::UndefinedVariable {
                            name: target_name.clone(),
                            span: span_of(aug),
                        })?;
                let rhs = self.lower_expr(&aug.value)?;
                let res = self.lower_binop_values(lhs, &aug.op, rhs, span_of(aug))?;
                self.constexpr_vals.remove(&target_name);
                self.env.insert(target_name, res);
                Ok(())
            }
            ast::Stmt::Expr(expr_stmt) => {
                let _ = self.lower_expr(&expr_stmt.value)?;
                Ok(())
            }
            ast::Stmt::For(for_stmt) => self.lower_for(for_stmt),
            ast::Stmt::If(if_stmt) => self.lower_if(if_stmt),
            ast::Stmt::While(while_stmt) => self.lower_while(while_stmt),
            ast::Stmt::Pass(_) | ast::Stmt::Return(_) => Ok(()),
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
        let span = span_of(for_stmt);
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
                let cspan = span_of(call);
                match call.args.as_slice() {
                    [e] => (
                        self.emit(IrType::Scalar(DType::I32), Op::ConstInt(0), cspan),
                        self.lower_expr(e)?,
                        self.emit(IrType::Scalar(DType::I32), Op::ConstInt(1), cspan),
                    ),
                    [s, e] => (
                        self.lower_expr(s)?,
                        self.lower_expr(e)?,
                        self.emit(IrType::Scalar(DType::I32), Op::ConstInt(1), cspan),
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
                            span: cspan,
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

        // Identify outer SSA variables mutated inside the loop body -> loop-carried Phi args.
        let mut mutated = BTreeSet::new();
        collect_assigned_vars(&for_stmt.body, &mut mutated);
        mutated.remove(&iv_name);

        let mut carries = Vec::new();
        for var in mutated {
            if let Some(&init) = self.env.get(&var) {
                let ty = self.ty_of(init);
                let block_arg = self.fresh_id(ty);
                carries.push(CarryBinding {
                    name: var,
                    init,
                    block_arg,
                });
            }
        }

        let iv = self.fresh_id(IrType::Scalar(DType::I32));
        let saved_env = self.env.clone();
        let saved_consts = self.constexpr_vals.clone();

        self.env.insert(iv_name.clone(), iv);
        self.constexpr_vals.remove(&iv_name);
        for c in &carries {
            self.env.insert(c.name.clone(), c.block_arg);
            self.constexpr_vals.remove(&c.name);
        }

        let outer_insts = std::mem::take(&mut self.insts);
        for s in &for_stmt.body {
            self.lower_stmt(s)?;
        }
        let body = std::mem::replace(&mut self.insts, outer_insts);

        let yielded: Vec<ValueId> = carries
            .iter()
            .map(|c| *self.env.get(&c.name).unwrap_or(&c.block_arg))
            .collect();

        // Restore outer env, then rebind each carried variable to an ExtractCarry SSA result.
        self.env = saved_env;
        self.constexpr_vals = saved_consts;

        let for_id = self.emit(
            IrType::Void,
            Op::For {
                iv,
                iv_name,
                start,
                end,
                step,
                carries: carries.clone(),
                body,
                yielded,
            },
            span,
        );

        for (index, c) in carries.iter().enumerate() {
            let ty = self.ty_of(c.init);
            let res = self.emit(
                ty,
                Op::ExtractCarry {
                    source: for_id,
                    index,
                },
                span,
            );
            self.env.insert(c.name.clone(), res);
            self.constexpr_vals.remove(&c.name);
        }

        Ok(())
    }

    fn lower_if(&mut self, if_stmt: &ast::StmtIf) -> Result<(), Diagnostic> {
        // Pillar 1: Compile-time `tl.constexpr` partial evaluation prunes dead branches cleanly.
        if let Some(cond_const) = self.eval_constexpr_bool(&if_stmt.test) {
            let chosen = if cond_const {
                &if_stmt.body
            } else {
                &if_stmt.orelse
            };
            for s in chosen {
                self.lower_stmt(s)?;
            }
            return Ok(());
        }

        // Runtime branch -> structured SSA `Op::If` (Tier 2 `jax.lax.cond` lowering).
        let span = span_of(if_stmt);
        let cond = self.lower_expr(&if_stmt.test)?;

        let mut mutated = BTreeSet::new();
        collect_assigned_vars(&if_stmt.body, &mut mutated);
        collect_assigned_vars(&if_stmt.orelse, &mut mutated);

        let carry_names: Vec<String> = mutated
            .into_iter()
            .filter(|v| self.env.contains_key(v))
            .collect();

        let saved_env = self.env.clone();
        let saved_consts = self.constexpr_vals.clone();

        // Lower `then` branch.
        let outer_insts = std::mem::take(&mut self.insts);
        for s in &if_stmt.body {
            self.lower_stmt(s)?;
        }
        let then_body = std::mem::replace(&mut self.insts, outer_insts);
        let then_yield: Vec<ValueId> = carry_names.iter().map(|n| self.env[n]).collect();

        // Lower `else` branch from pre-branch environment.
        self.env = saved_env.clone();
        self.constexpr_vals = saved_consts.clone();
        let outer_insts = std::mem::take(&mut self.insts);
        for s in &if_stmt.orelse {
            self.lower_stmt(s)?;
        }
        let else_body = std::mem::replace(&mut self.insts, outer_insts);
        let else_yield: Vec<ValueId> = carry_names.iter().map(|n| self.env[n]).collect();

        self.env = saved_env;
        self.constexpr_vals = saved_consts;

        let if_id = self.emit(
            IrType::Void,
            Op::If {
                cond,
                carry_names: carry_names.clone(),
                then_body,
                then_yield,
                else_body,
                else_yield,
            },
            span,
        );

        for (index, name) in carry_names.iter().enumerate() {
            let ty = self.ty_of(self.env[name]);
            let res = self.emit(
                ty,
                Op::ExtractCarry {
                    source: if_id,
                    index,
                },
                span,
            );
            self.env.insert(name.clone(), res);
            self.constexpr_vals.remove(name);
        }

        Ok(())
    }

    fn lower_while(&mut self, while_stmt: &ast::StmtWhile) -> Result<(), Diagnostic> {
        let span = span_of(while_stmt);
        let mut mutated = BTreeSet::new();
        collect_assigned_vars(&while_stmt.body, &mut mutated);

        let mut carries = Vec::new();
        for var in mutated {
            if let Some(&init) = self.env.get(&var) {
                let ty = self.ty_of(init);
                let block_arg = self.fresh_id(ty);
                carries.push(CarryBinding {
                    name: var,
                    init,
                    block_arg,
                });
            }
        }

        let saved_env = self.env.clone();
        let saved_consts = self.constexpr_vals.clone();

        for c in &carries {
            self.env.insert(c.name.clone(), c.block_arg);
            self.constexpr_vals.remove(&c.name);
        }

        // Lower condition region.
        let outer_insts = std::mem::take(&mut self.insts);
        let cond_val = self.lower_expr(&while_stmt.test)?;
        let cond_body = std::mem::replace(&mut self.insts, outer_insts);

        // Lower loop body region.
        let outer_insts = std::mem::take(&mut self.insts);
        for s in &while_stmt.body {
            self.lower_stmt(s)?;
        }
        let body = std::mem::replace(&mut self.insts, outer_insts);

        let yielded: Vec<ValueId> = carries
            .iter()
            .map(|c| *self.env.get(&c.name).unwrap_or(&c.block_arg))
            .collect();

        self.env = saved_env;
        self.constexpr_vals = saved_consts;

        let while_id = self.emit(
            IrType::Void,
            Op::While {
                carries: carries.clone(),
                cond_body,
                cond_val,
                body,
                yielded,
            },
            span,
        );

        for (index, c) in carries.iter().enumerate() {
            let ty = self.ty_of(c.init);
            let res = self.emit(
                ty,
                Op::ExtractCarry {
                    source: while_id,
                    index,
                },
                span,
            );
            self.env.insert(c.name.clone(), res);
            self.constexpr_vals.remove(&c.name);
        }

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
                let ty = self.ty_of(operand);
                match u.op {
                    ast::UnaryOp::USub => Ok(self.emit(ty, Op::Neg(operand), span)),
                    ast::UnaryOp::UAdd => Ok(operand),
                    ast::UnaryOp::Not | ast::UnaryOp::Invert => {
                        let bool_ty = replace_dtype(&ty, DType::Bool);
                        Ok(self.emit(bool_ty, Op::Not(operand), span))
                    }
                }
            }
            ast::Expr::BinOp(bin) => {
                let lhs = self.lower_expr(&bin.left)?;
                let rhs = self.lower_expr(&bin.right)?;
                self.lower_binop_values(lhs, &bin.op, rhs, span)
            }
            ast::Expr::BoolOp(b) => {
                let mut acc = self.lower_expr(&b.values[0])?;
                for val_expr in &b.values[1..] {
                    let rhs = self.lower_expr(val_expr)?;
                    let ty = broadcast_type(&self.ty_of(acc), &self.ty_of(rhs), Some(DType::Bool));
                    let op = match b.op {
                        ast::BoolOp::And => Op::BitAnd(acc, rhs),
                        ast::BoolOp::Or => Op::BitOr(acc, rhs),
                    };
                    acc = self.emit(ty, op, span);
                }
                Ok(acc)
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
                        let is_none = |e: &ast::Expr| matches!(e, ast::Expr::Constant(c) if matches!(c.value, ast::Constant::None));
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
                let ty = expand_dims_type(&self.ty_of(value), axis);
                Ok(self.emit(ty, Op::ExpandDims { value, axis }, span))
            }
            ast::Expr::Call(call) => self.lower_call(call),
            ast::Expr::IfExp(if_exp) => {
                // Inline ternary `a if cond else b` -> constexpr fold or `tl.where`.
                if let Some(c) = self.eval_constexpr_bool(&if_exp.test) {
                    return if c {
                        self.lower_expr(&if_exp.body)
                    } else {
                        self.lower_expr(&if_exp.orelse)
                    };
                }
                let cond = self.lower_expr(&if_exp.test)?;
                let x = self.lower_expr(&if_exp.body)?;
                let y = self.lower_expr(&if_exp.orelse)?;
                let ty = broadcast_type(&self.ty_of(x), &self.ty_of(y), None);
                Ok(self.emit(ty, Op::Where { cond, x, y }, span))
            }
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

        // Handle tensor method calls like `x.to(tl.float32)`.
        if let ast::Expr::Attribute(attr) = call.func.as_ref() {
            if attr.attr.as_str() == "to" && !is_name(&attr.value, "tl") {
                let value = self.lower_expr(&attr.value)?;
                let dtype_expr =
                    call.args
                        .first()
                        .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                            construct: ".to(...)".into(),
                            reason: ".to() requires a target dtype argument (e.g. tl.float32)"
                                .into(),
                            span,
                        })?;
                let to = parse_dtype_expr(dtype_expr).unwrap_or(DType::F32);
                let ty = replace_dtype(&self.ty_of(value), to);
                return Ok(self.emit(ty, Op::Cast { value, to }, span));
            }
        }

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

        // True hardware impossibility: raw NVIDIA PTX inline assembly.
        if tl_fn == "inline_asm_elementwise" {
            return Err(Diagnostic::UnsupportedConstruct {
                construct: "tl.inline_asm_elementwise".into(),
                reason: "Raw NVIDIA PTX inline assembly cannot be lowered to TPU Mosaic or JAX/XLA"
                    .into(),
                span,
            });
        }

        // Tier 3 atomic lowering instead of hard rejection.
        if let Some(kind) = match tl_fn {
            "atomic_add" => Some(AtomicKind::Add),
            "atomic_max" => Some(AtomicKind::Max),
            "atomic_min" => Some(AtomicKind::Min),
            "atomic_xchg" => Some(AtomicKind::Xchg),
            "atomic_and" => Some(AtomicKind::And),
            "atomic_or" => Some(AtomicKind::Or),
            _ => None,
        } {
            if call.args.len() < 2 {
                return Err(Diagnostic::UnsupportedConstruct {
                    construct: format!("tl.{tl_fn}"),
                    reason: "Atomic operation requires (pointer, value) arguments".into(),
                    span,
                });
            }
            self.mark_base_pointer_param(&call.args[0]);
            let ptr = self.lower_expr(&call.args[0])?;
            let value = self.lower_expr(&call.args[1])?;
            let mask = find_kwarg(call, "mask")
                .map(|e| self.lower_expr(e))
                .transpose()?;
            let ty = self.ty_of(value);
            return Ok(self.emit(
                ty,
                Op::Atomic {
                    kind,
                    ptr,
                    value,
                    mask,
                },
                span,
            ));
        }

        match tl_fn {
            "program_id" => {
                let axis = extract_int_arg(call, 0, "axis", span)? as u8;
                Ok(self.emit(IrType::Scalar(DType::I32), Op::ProgramId { axis }, span))
            }
            "cdiv" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.cdiv".into(),
                        reason: "tl.cdiv requires (x, div) arguments".into(),
                        span,
                    });
                }
                let x = self.lower_expr(&call.args[0])?;
                let d = self.lower_expr(&call.args[1])?;
                let one = self.emit(IrType::Scalar(DType::I32), Op::ConstInt(1), span);
                let num1 = self.emit(IrType::Scalar(DType::I32), Op::Add(x, d), span);
                let num = self.emit(IrType::Scalar(DType::I32), Op::Sub(num1, one), span);
                Ok(self.emit(IrType::Scalar(DType::I32), Op::FloorDiv(num, d), span))
            }
            "arange" => {
                let start = extract_int_arg(call, 0, "start", span)?;
                let end_expr =
                    call.args
                        .get(1)
                        .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                            construct: "tl.arange".into(),
                            reason: "tl.arange requires (start, end) arguments".into(),
                            span,
                        })?;
                let end_dim = parse_dim_expr(end_expr, span)?;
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
            "make_block_ptr" => {
                let base_expr = find_kwarg(call, "base")
                    .or_else(|| call.args.first())
                    .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                        construct: "tl.make_block_ptr".into(),
                        reason: "tl.make_block_ptr requires `base`".into(),
                        span,
                    })?;
                self.mark_base_pointer_param(base_expr);
                let base = self.lower_expr(base_expr)?;
                let shape = lower_tuple_values(
                    self,
                    find_kwarg(call, "shape").or_else(|| call.args.get(1)),
                )?;
                let strides = lower_tuple_values(
                    self,
                    find_kwarg(call, "strides").or_else(|| call.args.get(2)),
                )?;
                let offsets = lower_tuple_values(
                    self,
                    find_kwarg(call, "offsets").or_else(|| call.args.get(3)),
                )?;
                let block_shape = parse_dim_tuple(
                    find_kwarg(call, "block_shape").or_else(|| call.args.get(4)),
                    span,
                )?;
                let ty = IrType::BlockPtr {
                    elem: DType::F32,
                    shape: block_shape.clone(),
                };
                Ok(self.emit(
                    ty,
                    Op::MakeBlockPtr {
                        base,
                        shape,
                        strides,
                        offsets,
                        block_shape,
                    },
                    span,
                ))
            }
            "advance" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.advance".into(),
                        reason: "tl.advance requires (base, offsets)".into(),
                        span,
                    });
                }
                let ptr = self.lower_expr(&call.args[0])?;
                let offsets = lower_tuple_values(self, Some(&call.args[1]))?;
                let ty = self.ty_of(ptr);
                Ok(self.emit(ty, Op::Advance { ptr, offsets }, span))
            }
            "load" => {
                let ptr_expr =
                    call.args
                        .first()
                        .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                            construct: "tl.load".into(),
                            reason: "tl.load requires a pointer expression".into(),
                            span,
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
                    IrType::Tile { shape, .. } | IrType::BlockPtr { shape, .. } => IrType::Tile {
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
            "abs" | "exp" | "exp2" | "log" | "log2" | "rsqrt" | "sqrt" | "sigmoid" | "tanh"
            | "cos" | "sin" | "floor" | "ceil" => {
                let arg = call
                    .args
                    .first()
                    .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Unary math op requires 1 argument".into(),
                        span,
                    })?;
                let val = self.lower_expr(arg)?;
                let ty = self.ty_of(val);
                let op = match tl_fn {
                    "abs" => Op::Abs(val),
                    "exp" => Op::Exp(val),
                    "exp2" => Op::Exp2(val),
                    "log" => Op::Log(val),
                    "log2" => Op::Log2(val),
                    "rsqrt" => Op::Rsqrt(val),
                    "sqrt" => Op::Sqrt(val),
                    "sigmoid" => Op::Sigmoid(val),
                    "tanh" => Op::Tanh(val),
                    "cos" => Op::Cos(val),
                    "sin" => Op::Sin(val),
                    "floor" => Op::Floor(val),
                    "ceil" => Op::Ceil(val),
                    _ => unreachable!(),
                };
                Ok(self.emit(ty, op, span))
            }
            "maximum" | "minimum" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Binary elementwise op requires 2 arguments".into(),
                        span,
                    });
                }
                let lhs = self.lower_expr(&call.args[0])?;
                let rhs = self.lower_expr(&call.args[1])?;
                let ty = broadcast_type(&self.ty_of(lhs), &self.ty_of(rhs), None);
                let op = if tl_fn == "maximum" {
                    Op::Maximum(lhs, rhs)
                } else {
                    Op::Minimum(lhs, rhs)
                };
                Ok(self.emit(ty, op, span))
            }
            "cast" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.cast".into(),
                        reason: "tl.cast requires (input, dtype)".into(),
                        span,
                    });
                }
                let value = self.lower_expr(&call.args[0])?;
                let to = parse_dtype_expr(&call.args[1]).unwrap_or(DType::F32);
                let ty = replace_dtype(&self.ty_of(value), to);
                Ok(self.emit(ty, Op::Cast { value, to }, span))
            }
            "trans" => {
                let arg = call
                    .args
                    .first()
                    .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                        construct: "tl.trans".into(),
                        reason: "tl.trans requires 1 tensor argument".into(),
                        span,
                    })?;
                let value = self.lower_expr(arg)?;
                let ty = match self.ty_of(value) {
                    IrType::Tile { elem, mut shape } => {
                        shape.reverse();
                        IrType::Tile { elem, shape }
                    }
                    other => other,
                };
                Ok(self.emit(ty, Op::Trans { value }, span))
            }
            "broadcast_to" | "reshape" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Requires (input, shape) arguments".into(),
                        span,
                    });
                }
                let value = self.lower_expr(&call.args[0])?;
                let shape = parse_dim_tuple(Some(&call.args[1]), span)?;
                let elem = self.ty_of(value).dtype().unwrap_or(DType::F32);
                let ty = IrType::Tile {
                    elem,
                    shape: shape.clone(),
                };
                let op = if tl_fn == "broadcast_to" {
                    Op::BroadcastTo { value, shape }
                } else {
                    Op::Reshape { value, shape }
                };
                Ok(self.emit(ty, op, span))
            }
            "sum" | "max" | "min" => {
                let arg = call
                    .args
                    .first()
                    .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Reduction requires an input tensor".into(),
                        span,
                    })?;
                let value = self.lower_expr(arg)?;
                let axis = find_kwarg(call, "axis")
                    .or_else(|| call.args.get(1))
                    .and_then(|e| self.eval_constexpr_int(e))
                    .map(|v| v as usize);
                let keep_dims = find_kwarg(call, "keep_dims")
                    .and_then(|e| self.eval_constexpr_bool(e))
                    .unwrap_or(false);
                let out_ty = reduced_type(&self.ty_of(value), axis, keep_dims);
                let op = match tl_fn {
                    "sum" => Op::Sum {
                        value,
                        axis,
                        keep_dims,
                    },
                    "max" => Op::Max {
                        value,
                        axis,
                        keep_dims,
                    },
                    _ => Op::Min {
                        value,
                        axis,
                        keep_dims,
                    },
                };
                Ok(self.emit(out_ty, op, span))
            }
            "argmax" | "argmin" | "cumsum" => {
                let arg = call
                    .args
                    .first()
                    .ok_or_else(|| Diagnostic::UnsupportedConstruct {
                        construct: format!("tl.{tl_fn}"),
                        reason: "Requires an input tensor".into(),
                        span,
                    })?;
                let value = self.lower_expr(arg)?;
                let axis = find_kwarg(call, "axis")
                    .or_else(|| call.args.get(1))
                    .and_then(|e| self.eval_constexpr_int(e))
                    .unwrap_or(0) as usize;
                let out_ty = match tl_fn {
                    "cumsum" => self.ty_of(value),
                    _ => replace_dtype(
                        &reduced_type(&self.ty_of(value), Some(axis), false),
                        DType::I32,
                    ),
                };
                let op = match tl_fn {
                    "argmax" => Op::ArgMax { value, axis },
                    "argmin" => Op::ArgMin { value, axis },
                    _ => Op::CumSum { value, axis },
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
                let out_ty = match (self.ty_of(lhs).tile_shape(), self.ty_of(rhs).tile_shape()) {
                    (Some(ls), Some(rs)) if ls.len() == 2 && rs.len() == 2 => IrType::Tile {
                        elem: DType::F32,
                        shape: vec![ls[0].clone(), rs[1].clone()],
                    },
                    _ => self.ty_of(lhs),
                };
                Ok(self.emit(out_ty, Op::Dot { lhs, rhs, acc }, span))
            }
            "zeros" => {
                let shape = parse_dim_tuple(call.args.first(), span)?;
                let dtype = find_kwarg(call, "dtype")
                    .or_else(|| call.args.get(1))
                    .and_then(parse_dtype_expr)
                    .unwrap_or(DType::F32);
                let ty = IrType::Tile {
                    elem: dtype,
                    shape: shape.clone(),
                };
                Ok(self.emit(ty, Op::Zeros { shape, dtype }, span))
            }
            "full" => {
                if call.args.len() < 2 {
                    return Err(Diagnostic::UnsupportedConstruct {
                        construct: "tl.full".into(),
                        reason: "tl.full requires (shape, value, dtype)".into(),
                        span,
                    });
                }
                let shape = parse_dim_tuple(call.args.first(), span)?;
                let value = self.lower_expr(&call.args[1])?;
                let dtype = find_kwarg(call, "dtype")
                    .or_else(|| call.args.get(2))
                    .and_then(parse_dtype_expr)
                    .unwrap_or(DType::F32);
                let ty = IrType::Tile {
                    elem: dtype,
                    shape: shape.clone(),
                };
                Ok(self.emit(
                    ty,
                    Op::Full {
                        shape,
                        value,
                        dtype,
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
                let ty = broadcast_type(&self.ty_of(x), &self.ty_of(y), None);
                Ok(self.emit(ty, Op::Where { cond, x, y }, span))
            }
            other => Err(Diagnostic::UnsupportedConstruct {
                construct: format!("tl.{other}"),
                reason: "Triton builtin is not yet lowered in TileIR frontend".into(),
                span,
            }),
        }
    }

    fn mark_base_pointer_param(&mut self, expr: &ast::Expr) {
        match expr {
            ast::Expr::Name(n) => {
                let name = n.id.as_str();
                if self.constexpr_params.contains(name) {
                    return;
                }
                if name.ends_with("_ptr") {
                    self.ptr_params.insert(name.to_string());
                } else if let Some(&vid) = self.env.get(name) {
                    if let Some(inst) = self.insts.iter().find(|i| i.id == vid) {
                        if let Op::Param(p) = &inst.op {
                            self.ptr_params.insert(p.clone());
                        }
                    }
                }
            }
            ast::Expr::BinOp(b) if matches!(b.op, ast::Operator::Add | ast::Operator::Sub) => {
                // Never recurse into multiplicative stride terms like `row * x_stride` or `offs * N`.
                if expr_has_ptr_suffix(&b.right) {
                    self.mark_base_pointer_param(&b.right);
                } else {
                    self.mark_base_pointer_param(&b.left);
                }
            }
            _ => {}
        }
    }
}

fn expr_has_ptr_suffix(expr: &ast::Expr) -> bool {
    match expr {
        ast::Expr::Name(n) => n.id.as_str().ends_with("_ptr"),
        ast::Expr::BinOp(b) if matches!(b.op, ast::Operator::Add | ast::Operator::Sub) => {
            expr_has_ptr_suffix(&b.left) || expr_has_ptr_suffix(&b.right)
        }
        _ => false,
    }
}

fn lower_kernel(
    func: &ast::StmtFunctionDef,
    constexpr_overrides: &HashMap<String, i64>,
) -> Result<Kernel, Diagnostic> {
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

        let default_int = constexpr_overrides.get(&name).copied().or_else(|| {
            arg_with_default.default.as_deref().and_then(|e| match e {
                ast::Expr::Constant(c) => match &c.value {
                    ast::Constant::Int(n) => n.to_string().parse::<i64>().ok(),
                    ast::Constant::Bool(b) => Some(if *b { 1 } else { 0 }),
                    _ => None,
                },
                _ => None,
            })
        });

        let (kind, init_ty) = if is_constexpr {
            lowerer.constexpr_params.insert(name.clone());
            if let Some(v) = default_int {
                lowerer.constexpr_vals.insert(name.clone(), v);
            }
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

fn collect_assigned_vars(stmts: &[ast::Stmt], out: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            ast::Stmt::Assign(a) => {
                for t in &a.targets {
                    if let ast::Expr::Name(n) = t {
                        out.insert(n.id.to_string());
                    }
                }
            }
            ast::Stmt::AugAssign(a) => {
                if let ast::Expr::Name(n) = a.target.as_ref() {
                    out.insert(n.id.to_string());
                }
            }
            ast::Stmt::AnnAssign(a) => {
                if let ast::Expr::Name(n) = a.target.as_ref() {
                    out.insert(n.id.to_string());
                }
            }
            ast::Stmt::For(f) => collect_assigned_vars(&f.body, out),
            ast::Stmt::If(i) => {
                collect_assigned_vars(&i.body, out);
                collect_assigned_vars(&i.orelse, out);
            }
            ast::Stmt::While(w) => collect_assigned_vars(&w.body, out),
            _ => {}
        }
    }
}

fn lower_tuple_values(
    lowerer: &mut Lowerer,
    expr: Option<&ast::Expr>,
) -> Result<Vec<ValueId>, Diagnostic> {
    let Some(e) = expr else {
        return Ok(Vec::new());
    };
    match e {
        ast::Expr::Tuple(t) => t.elts.iter().map(|el| lowerer.lower_expr(el)).collect(),
        ast::Expr::List(l) => l.elts.iter().map(|el| lowerer.lower_expr(el)).collect(),
        single => Ok(vec![lowerer.lower_expr(single)?]),
    }
}

fn parse_dim_expr(expr: &ast::Expr, span: Span) -> Result<DimExpr, Diagnostic> {
    match expr {
        ast::Expr::Constant(c) => match &c.value {
            ast::Constant::Int(n) => {
                Ok(DimExpr::Const(n.to_string().parse::<usize>().unwrap_or(1)))
            }
            _ => Err(Diagnostic::UnsupportedConstruct {
                construct: "dimension expression".into(),
                reason: "Tile dimension must be an integer or tl.constexpr name".into(),
                span,
            }),
        },
        ast::Expr::Name(n) => Ok(DimExpr::Param(n.id.to_string())),
        _ => Err(Diagnostic::UnsupportedConstruct {
            construct: "dimension expression".into(),
            reason: "Tile dimension must be an integer or tl.constexpr name".into(),
            span,
        }),
    }
}

fn parse_dim_tuple(expr: Option<&ast::Expr>, span: Span) -> Result<Vec<DimExpr>, Diagnostic> {
    let Some(e) = expr else {
        return Ok(Vec::new());
    };
    match e {
        ast::Expr::Tuple(t) => t.elts.iter().map(|el| parse_dim_expr(el, span)).collect(),
        ast::Expr::List(l) => l.elts.iter().map(|el| parse_dim_expr(el, span)).collect(),
        single => Ok(vec![parse_dim_expr(single, span)?]),
    }
}

fn parse_dtype_expr(expr: &ast::Expr) -> Option<DType> {
    let name = match expr {
        ast::Expr::Attribute(a) => a.attr.as_str(),
        ast::Expr::Name(n) => n.id.as_str(),
        _ => return None,
    };
    match name {
        "float32" | "f32" => Some(DType::F32),
        "float16" | "f16" => Some(DType::F16),
        "bfloat16" | "bf16" => Some(DType::BF16),
        "float8e4nv" | "float8e5" | "fp8" => Some(DType::FP8),
        "int32" | "i32" => Some(DType::I32),
        "int64" | "i64" => Some(DType::I64),
        "int8" | "i8" => Some(DType::I8),
        "int1" | "bool" => Some(DType::Bool),
        _ => None,
    }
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

fn replace_dtype(ty: &IrType, new_dt: DType) -> IrType {
    match ty {
        IrType::Tile { shape, .. } => IrType::Tile {
            elem: new_dt,
            shape: shape.clone(),
        },
        IrType::Scalar(_) => IrType::Scalar(new_dt),
        IrType::Ptr { .. } => IrType::Ptr { elem: new_dt },
        IrType::BlockPtr { shape, .. } => IrType::BlockPtr {
            elem: new_dt,
            shape: shape.clone(),
        },
        IrType::Void => IrType::Void,
    }
}

fn expand_dims_type(ty: &IrType, axis: usize) -> IrType {
    match ty {
        IrType::Tile { elem, shape } => {
            let mut next = shape.clone();
            let pos = axis.min(next.len());
            next.insert(pos, DimExpr::Const(1));
            IrType::Tile {
                elem: *elem,
                shape: next,
            }
        }
        other => other.clone(),
    }
}

fn reduced_type(ty: &IrType, axis: Option<usize>, keep_dims: bool) -> IrType {
    let elem = ty.dtype().unwrap_or(DType::F32);
    match ty {
        IrType::Tile { shape, .. } => {
            if keep_dims {
                let mut next = shape.clone();
                if let Some(ax) = axis {
                    if ax < next.len() {
                        next[ax] = DimExpr::Const(1);
                    }
                } else {
                    next.fill(DimExpr::Const(1));
                }
                IrType::Tile { elem, shape: next }
            } else if let Some(ax) = axis {
                let mut next = shape.clone();
                if ax < next.len() {
                    next.remove(ax);
                }
                if next.is_empty() {
                    IrType::Scalar(elem)
                } else {
                    IrType::Tile { elem, shape: next }
                }
            } else {
                IrType::Scalar(elem)
            }
        }
        _ => IrType::Scalar(elem),
    }
}
fn broadcast_type(lhs: &IrType, rhs: &IrType, force_elem: Option<DType>) -> IrType {
    let elem = force_elem.unwrap_or_else(|| {
        let l = lhs.dtype().unwrap_or(DType::F32);
        let r = rhs.dtype().unwrap_or(DType::F32);
        if l == DType::F32 || r == DType::F32 {
            DType::F32
        } else if l == DType::BF16 || r == DType::BF16 {
            DType::BF16
        } else if l == DType::F16 || r == DType::F16 {
            DType::F16
        } else {
            l
        }
    });

    match (lhs.tile_shape(), rhs.tile_shape()) {
        (Some(ls), Some(rs)) => {
            let rank = ls.len().max(rs.len());
            let mut out = Vec::with_capacity(rank);
            for i in 0..rank {
                let ld = if i + ls.len() >= rank {
                    Some(&ls[i + ls.len() - rank])
                } else {
                    None
                };
                let rd = if i + rs.len() >= rank {
                    Some(&rs[i + rs.len() - rank])
                } else {
                    None
                };
                let dim = match (ld, rd) {
                    (Some(DimExpr::Const(1)), Some(r)) => r.clone(),
                    (Some(l), Some(DimExpr::Const(1))) => l.clone(),
                    (Some(l), _) => l.clone(),
                    (None, Some(r)) => r.clone(),
                    (None, None) => DimExpr::Const(1),
                };
                out.push(dim);
            }
            IrType::Tile { elem, shape: out }
        }
        (Some(s), None) | (None, Some(s)) => IrType::Tile {
            elem,
            shape: s.to_vec(),
        },
        (None, None) => IrType::Scalar(elem),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_constexpr_if_branches_at_compile_time() {
        let src = r#"
@triton.jit
def causal_test(x_ptr, out_ptr, IS_CAUSAL: tl.constexpr = 1, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    if IS_CAUSAL:
        y = tl.exp(x)
    else:
        y = tl.sin(x)
    tl.store(out_ptr + offs, y)
"#;
        let module = lower_source(src, "causal.py", &HashMap::new()).unwrap();
        let body = &module.kernels[0].body;
        assert!(body.iter().any(|i| matches!(i.op, Op::Exp(_))));
        assert!(!body.iter().any(|i| matches!(i.op, Op::Sin(_))));
        assert!(!body.iter().any(|i| matches!(i.op, Op::If { .. })));
    }

    #[test]
    fn builds_structured_ssa_carries_for_pointer_advancing_loop() {
        let src = r#"
@triton.jit
def scev_matmul(a_ptr, b_ptr, c_ptr, K, N, BLOCK_M: tl.constexpr = 128, BLOCK_K: tl.constexpr = 128, BLOCK_N: tl.constexpr = 128):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)
"#;
        let module = lower_source(src, "scev_matmul.py", &HashMap::new()).unwrap();
        let for_inst = module.kernels[0]
            .body
            .iter()
            .find(|i| matches!(i.op, Op::For { .. }))
            .expect("expected Op::For");
        if let Op::For { carries, .. } = &for_inst.op {
            let names: Vec<&str> = carries.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(names, vec!["a_ptrs", "acc", "b_ptrs"]);
        }
    }

    #[test]
    fn rejects_inline_ptx_assembly() {
        let src = r#"
@triton.jit
def ptx_kernel(x_ptr):
    tl.inline_asm_elementwise("add.f32 $0, $1, $2;", "=f,f,f", [x_ptr], dtype=tl.float32, is_pure=True, pack=1)
"#;
        let err = lower_source(src, "ptx.py", &HashMap::new()).expect_err("PTX must be rejected");
        assert!(matches!(
            err,
            Diagnostic::UnsupportedConstruct { construct, .. } if construct == "tl.inline_asm_elementwise"
        ));
    }
}
