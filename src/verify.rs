use crate::codegen::pallas::{py_cast, py_float, signature_inputs};
use crate::ir::{DimExpr, Inst, Kernel, Op, ParamKind, ValueId};
use crate::passes::affine_recovery::{AffineRecoveryResult, BlockSpec, MemorySpace, RefRole};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Append a standalone, IR-driven CPU verification harness (`interpret=True`).
pub fn emit_verify_harness(kernel: &Kernel, recovery: &AffineRecoveryResult) -> String {
    let mut out = String::new();
    let in_specs: Vec<&BlockSpec> = recovery
        .specs
        .iter()
        .filter(|s| matches!(s.role, RefRole::Input | RefRole::InOut))
        .collect();
    let out_specs: Vec<&BlockSpec> = recovery
        .specs
        .iter()
        .filter(|s| matches!(s.role, RefRole::Output | RefRole::InOut))
        .collect();
    let in_names: Vec<&str> = in_specs.iter().map(|s| s.param_name.as_str()).collect();
    let has_dot = contains_dot(&kernel.body);
    let has_exp = contains_exp(&kernel.body);
    let has_hbm = recovery
        .specs
        .iter()
        .any(|s| s.memory_space == MemorySpace::Hbm);

    writeln!(out).unwrap();
    writeln!(
        out,
        "# --- Auto-generated IR-Driven CPU Verification Harness (interpret=True) ---"
    )
    .unwrap();
    writeln!(out, "if __name__ == \"__main__\":").unwrap();
    if !kernel.gathers.is_empty() {
        writeln!(out, "    import numpy as np").unwrap();
    }
    writeln!(out, "    key = jax.random.PRNGKey(0)").unwrap();

    let is_index = |name: &str| {
        kernel
            .gathers
            .iter()
            .any(|g| g.sources.iter().any(|s| s == name))
    };
    for (idx, spec) in in_specs.iter().enumerate() {
        if kernel.gathers.iter().any(|g| g.name == spec.param_name) {
            continue; // looked up below, once its table exists
        }
        let shape = if spec.block_shape.len() == 2 && recovery.retiled_rows.is_some() {
            "(60, 128)"
        } else if spec.block_shape.len() == 2 && matches!(spec.block_shape[0], DimExpr::Const(1)) {
            "(8, 128)"
        } else if spec.block_shape.len() == 2 && has_hbm {
            "(512, 128)"
        } else if spec.block_shape.len() == 2 {
            "(256, 256)"
        } else if spec.grid_axes.is_empty() {
            "(128,)"
        } else {
            "(1024,)"
        };
        let sample = if is_index(&spec.param_name) {
            format!("jax.random.randint(jax.random.fold_in(key, {idx}), {shape}, 0, 1024)")
        } else {
            format!("jax.random.normal(jax.random.fold_in(key, {idx}), {shape}, dtype=jnp.float32)")
        };
        writeln!(out, "    {} = {sample}", spec.param_name).unwrap();
    }
    let signature = signature_inputs(kernel, recovery);
    for (idx, name) in signature.iter().enumerate() {
        if in_specs.iter().any(|s| s.param_name == *name) {
            continue;
        }
        // Tables only read through a gather. One whose result is itself an index holds integers.
        let key = format!("jax.random.fold_in(key, {})", 100 + idx);
        let holds_indices = kernel
            .gathers
            .iter()
            .any(|g| g.table == *name && is_index(&g.name));
        let sample = if holds_indices {
            format!("jax.random.randint({key}, (1024,), 0, 1024)")
        } else {
            format!("jax.random.normal({key}, (1024,), dtype=jnp.float32)")
        };
        writeln!(out, "    {name} = {sample}").unwrap();
    }

    writeln!(
        out,
        "    pallas_out = {}({}, interpret=True)",
        kernel.name,
        signature.join(", ")
    )
    .unwrap();

    if has_dot && has_exp && in_names.len() >= 3 {
        let q = in_names[0];
        let k = in_names[1];
        let v = in_names[2];
        writeln!(
            out,
            "    _scores = jnp.matmul({q}, jnp.swapaxes({k}, -1, -2))"
        )
        .unwrap();
        writeln!(
            out,
            "    _scores = _scores - jnp.max(_scores, axis=-1, keepdims=True)"
        )
        .unwrap();
        writeln!(
            out,
            "    _probs = jnp.exp(_scores) / jnp.sum(jnp.exp(_scores), axis=-1, keepdims=True)"
        )
        .unwrap();
        writeln!(out, "    ref_out = jnp.matmul(_probs, {v})").unwrap();
    } else if has_dot {
        let a = in_names.first().copied().unwrap_or("a_ptr");
        let b = in_names.get(1).copied().unwrap_or("b_ptr");
        writeln!(out, "    ref_out = jnp.matmul({a}, {b})").unwrap();
    } else {
        let complete = emit_ir_reference(&mut out, kernel, &in_specs, &out_specs);
        if !complete {
            // Never report PASS for a kernel that was not compared against anything.
            writeln!(
                out,
                "    raise SystemExit(\"[{}] UNVERIFIED | it ran, but the harness cannot derive an independent reference for it\")",
                kernel.name
            )
            .unwrap();
            return out;
        }
    }

    if out_specs.len() > 1 {
        writeln!(
            out,
            "    max_abs_err = max(float(jnp.max(jnp.abs(p - r))) for p, r in zip(pallas_out, ref_out))"
        )
            .unwrap();
    } else {
        writeln!(
            out,
            "    max_abs_err = float(jnp.max(jnp.abs(pallas_out - ref_out)))"
        )
        .unwrap();
    }

    let tol = if has_dot { "1e-4" } else { "1e-5" };
    writeln!(
        out,
        "    status = \"PASS\" if max_abs_err < {tol} else \"FAIL\""
    )
    .unwrap();
    writeln!(
        out,
        "    print(f\"[{}] {{status}} | max_abs_err={{max_abs_err:.3e}}\")",
        kernel.name
    )
    .unwrap();
    writeln!(
        out,
        "    assert max_abs_err < {tol}, f\"Numerical mismatch: {{max_abs_err}}\""
    )
    .unwrap();

    out
}

fn contains_dot(insts: &[Inst]) -> bool {
    insts.iter().any(|i| match &i.op {
        Op::Dot { .. } => true,
        Op::For { body, .. } | Op::While { body, .. } => contains_dot(body),
        Op::If {
            then_body,
            else_body,
            ..
        } => contains_dot(then_body) || contains_dot(else_body),
        _ => false,
    })
}

fn contains_exp(insts: &[Inst]) -> bool {
    insts.iter().any(|i| match &i.op {
        Op::Exp(_) | Op::Exp2(_) => true,
        Op::For { body, .. } | Op::While { body, .. } => contains_exp(body),
        Op::If {
            then_body,
            else_body,
            ..
        } => contains_exp(then_body) || contains_exp(else_body),
        _ => false,
    })
}

/// Emit `ref_out`. Returns false (emitting no `ref_out`) if any output has no reference.
fn emit_ir_reference(
    out: &mut String,
    kernel: &Kernel,
    in_specs: &[&BlockSpec],
    out_specs: &[&BlockSpec],
) -> bool {
    let ptr_params: HashSet<&str> = kernel
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Pointer { .. }))
        .map(|p| p.name.as_str())
        .collect();

    let mut origins: HashMap<ValueId, String> = HashMap::new();
    for inst in &kernel.body {
        match &inst.op {
            Op::Param(name) if ptr_params.contains(name.as_str()) => {
                origins.insert(inst.id, name.clone());
            }
            Op::MakeBlockPtr { base, .. } => {
                if let Some(b) = origins.get(base).cloned() {
                    origins.insert(inst.id, b);
                }
            }
            Op::Advance { ptr, .. } => {
                if let Some(b) = origins.get(ptr).cloned() {
                    origins.insert(inst.id, b);
                }
            }
            Op::Add(a, b) | Op::Sub(a, b) => {
                if let Some(base) = origins.get(a).or_else(|| origins.get(b)).cloned() {
                    origins.insert(inst.id, base);
                }
            }
            _ => {}
        }
    }

    for p in &kernel.params {
        match p.kind {
            ParamKind::Scalar { .. } => {
                let is_len = matches!(
                    p.name.to_ascii_lowercase().as_str(),
                    "n_elements"
                        | "num_elements"
                        | "n_cols"
                        | "n_rows"
                        | "n_ctx"
                        | "seq_len"
                        | "seqlen"
                        | "size"
                        | "len"
                );
                let val = if p.name == "eps" {
                    "1e-5"
                } else if is_len {
                    "1024"
                } else {
                    "0"
                };
                writeln!(out, "    _ref_{} = {val}", p.name).unwrap();
            }
            ParamKind::Constexpr { default } => {
                writeln!(out, "    _ref_{} = {}", p.name, default.unwrap_or(128)).unwrap();
            }
            ParamKind::Pointer { .. } => {}
        }
    }

    // Plain NumPy-style indexing, so that the reference does not reuse the generated lookup.
    for g in &kernel.gathers {
        let uses_scalar = kernel.params.iter().any(|p| {
            !matches!(p.kind, ParamKind::Pointer { .. })
                && g.index
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .any(|w| w == p.name)
        });
        if uses_scalar {
            return false; // `_ref_` values may differ from the wrapper's runtime defaults
        }
        writeln!(
            out,
            "    _idx = np.clip(np.asarray({}).astype(int), 0, {}.size - 1)",
            g.index, g.table
        )
        .unwrap();
        writeln!(
            out,
            "    {} = jnp.asarray(np.asarray({}).reshape(-1)[_idx])",
            g.name, g.table
        )
        .unwrap();
    }

    let blk = in_specs
        .first()
        .and_then(|s| s.block_shape.last())
        .map(|d| match d {
            DimExpr::Const(n) => n.to_string(),
            DimExpr::Param(name) => format!("_ref_{name}"),
        })
        .unwrap_or_else(|| "128".into());

    let mut stored: HashMap<String, ValueId> = HashMap::new();
    let mut defined: HashSet<ValueId> = HashSet::new();

    for inst in &kernel.body {
        match &inst.op {
            Op::Param(name) if !ptr_params.contains(name.as_str()) => {
                writeln!(out, "    _r{} = _ref_{name}", inst.id.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Load { ptr, .. } => {
                let base = origins.get(ptr).map(String::as_str).unwrap_or("x_ptr");
                let keep_shape = in_specs
                    .iter()
                    .find(|s| s.param_name == base)
                    .is_some_and(|s| s.block_shape.len() == 2 || s.grid_axes.is_empty());
                if keep_shape {
                    writeln!(out, "    _r{} = {base}", inst.id.0).unwrap();
                } else {
                    writeln!(out, "    _r{} = {base}.reshape(-1, {blk})", inst.id.0).unwrap();
                }
                defined.insert(inst.id);
            }
            Op::Store { ptr, value, .. } => {
                let base = origins.get(ptr).map(String::as_str).unwrap_or("out_ptr");
                stored.insert(base.to_string(), *value);
            }
            Op::ConstInt(v) => {
                writeln!(out, "    _r{} = {v}", inst.id.0).unwrap();
                defined.insert(inst.id);
            }
            Op::ConstFloat(v) => {
                writeln!(out, "    _r{} = {}", inst.id.0, py_float(*v)).unwrap();
                defined.insert(inst.id);
            }
            Op::ConstBool(b) => {
                let py = if *b { "True" } else { "False" };
                writeln!(out, "    _r{} = {py}", inst.id.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Add(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} + _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Sub(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} - _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Mul(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} * _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Div(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} / _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::FloorDiv(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} // _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Mod(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} % _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::BitAnd(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} & _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::BitOr(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(out, "    _r{} = _r{} | _r{}", inst.id.0, a.0, b.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Cmp { op, lhs, rhs } if defined.contains(lhs) && defined.contains(rhs) => {
                writeln!(
                    out,
                    "    _r{} = _r{} {} _r{}",
                    inst.id.0,
                    lhs.0,
                    op.py_sym(),
                    rhs.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Maximum(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(
                    out,
                    "    _r{} = jnp.maximum(_r{}, _r{})",
                    inst.id.0, a.0, b.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Minimum(a, b) if defined.contains(a) && defined.contains(b) => {
                writeln!(
                    out,
                    "    _r{} = jnp.minimum(_r{}, _r{})",
                    inst.id.0, a.0, b.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Neg(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = -_r{}", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Not(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.logical_not(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Abs(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.abs(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Exp(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.exp(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Exp2(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.exp2(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Log(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.log(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Log2(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.log2(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Rsqrt(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jax.lax.rsqrt(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Sqrt(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.sqrt(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Sigmoid(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jax.nn.sigmoid(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Tanh(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.tanh(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Cos(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.cos(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Sin(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.sin(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Floor(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.floor(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Ceil(v) if defined.contains(v) => {
                writeln!(out, "    _r{} = jnp.ceil(_r{})", inst.id.0, v.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Cast { value, to } if defined.contains(value) => {
                let rhs = py_cast(&format!("_r{}", value.0), &inst.ty, *to);
                writeln!(out, "    _r{} = {rhs}", inst.id.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Where { cond, x, y }
                if defined.contains(cond) && defined.contains(x) && defined.contains(y) =>
            {
                writeln!(
                    out,
                    "    _r{} = jnp.where(_r{}, _r{}, _r{})",
                    inst.id.0, cond.0, x.0, y.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Sum { value, .. } if defined.contains(value) => {
                writeln!(
                    out,
                    "    _r{} = jnp.sum(_r{}, axis=-1, keepdims=True)",
                    inst.id.0, value.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Max { value, .. } if defined.contains(value) => {
                writeln!(
                    out,
                    "    _r{} = jnp.max(_r{}, axis=-1, keepdims=True)",
                    inst.id.0, value.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Min { value, .. } if defined.contains(value) => {
                writeln!(
                    out,
                    "    _r{} = jnp.min(_r{}, axis=-1, keepdims=True)",
                    inst.id.0, value.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::CumSum { value, .. } if defined.contains(value) => {
                writeln!(
                    out,
                    "    _r{} = jnp.cumsum(_r{}, axis=-1)",
                    inst.id.0, value.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Trans { value } if defined.contains(value) => {
                writeln!(
                    out,
                    "    _r{} = jnp.swapaxes(_r{}, -1, -2)",
                    inst.id.0, value.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Permute { value, dims } if defined.contains(value) => {
                let d_str: Vec<String> = dims.iter().map(ToString::to_string).collect();
                writeln!(
                    out,
                    "    _r{} = jnp.transpose(_r{}, ({},))",
                    inst.id.0,
                    value.0,
                    d_str.join(", ")
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Join { lhs, rhs } if defined.contains(lhs) && defined.contains(rhs) => {
                writeln!(
                    out,
                    "    _r{} = jnp.stack([_r{}, _r{}], axis=-1)",
                    inst.id.0, lhs.0, rhs.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::Split { value } if defined.contains(value) => {
                writeln!(
                    out,
                    "    _r{} = (_r{}[..., 0], _r{}[..., 1])",
                    inst.id.0, value.0, value.0
                )
                .unwrap();
                defined.insert(inst.id);
            }
            Op::ExtractTuple { source, index } if defined.contains(source) => {
                writeln!(out, "    _r{} = _r{}[{index}]", inst.id.0, source.0).unwrap();
                defined.insert(inst.id);
            }
            Op::Interleave { lhs, rhs } if defined.contains(lhs) && defined.contains(rhs) => {
                writeln!(
                    out,
                    "    _r{} = jnp.reshape(jnp.stack([_r{}, _r{}], axis=-1), _r{}.shape[:-1] + (_r{}.shape[-1] * 2,))",
                    inst.id.0, lhs.0, rhs.0, lhs.0, lhs.0
                )
                    .unwrap();
                defined.insert(inst.id);
            }
            _ => {}
        }
    }

    let ref_exprs: Option<Vec<String>> = out_specs
        .iter()
        .map(|spec| match stored.get(&spec.param_name) {
            Some(vid) if defined.contains(vid) => {
                if spec.block_shape.len() == 1 {
                    Some(format!("_r{}.reshape(-1)", vid.0))
                } else {
                    Some(format!("_r{}", vid.0))
                }
            }
            _ => None,
        })
        .collect();
    let Some(ref_exprs) = ref_exprs else {
        return false;
    };

    if ref_exprs.len() == 1 {
        writeln!(out, "    ref_out = {}", ref_exprs[0]).unwrap();
    } else {
        writeln!(out, "    ref_out = [{}]", ref_exprs.join(", ")).unwrap();
    }
    true
}
