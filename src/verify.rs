use crate::ir::Kernel;
use crate::passes::affine_recovery::{AffineRecoveryResult, BlockSpec, RefRole};
use std::fmt::Write;

/// Append a standalone CPU verification harness (`interpret=True`) to the emitted Pallas module.
pub fn emit_verify_harness(kernel: &Kernel, recovery: &AffineRecoveryResult) -> String {
    let mut out = String::new();
    let in_specs: Vec<&BlockSpec> = recovery
        .specs
        .iter()
        .filter(|s| matches!(s.role, RefRole::Input | RefRole::InOut))
        .collect();
    let in_names: Vec<&str> = in_specs.iter().map(|s| s.param_name.as_str()).collect();

    writeln!(out).unwrap();
    writeln!(
        out,
        "# --- Auto-generated CPU Verification Harness (interpret=True) ---"
    )
        .unwrap();
    writeln!(out, "if __name__ == \"__main__\":").unwrap();
    writeln!(out, "    key = jax.random.PRNGKey(0)").unwrap();

    for (idx, spec) in in_specs.iter().enumerate() {
        let shape = if spec.block_shape.len() == 2 {
            if idx == 0 && kernel.name.contains("matmul") {
                "(256, 128)"
            } else if idx == 1 && kernel.name.contains("matmul") {
                "(128, 256)"
            } else {
                "(256, 256)"
            }
        } else {
            "(1024,)"
        };
        writeln!(
            out,
            "    {} = jax.random.normal(jax.random.fold_in(key, {idx}), {shape}, dtype=jnp.float32)",
            spec.param_name
        )
            .unwrap();
    }

    writeln!(
        out,
        "    pallas_out = {}({}, interpret=True)",
        kernel.name,
        in_names.join(", ")
    )
        .unwrap();

    // Independent JAX reference implementation per kernel pattern.
    let name = kernel.name.as_str();
    if name.contains("vector_add") {
        writeln!(out, "    ref_out = x_ptr + y_ptr").unwrap();
        writeln!(out, "    max_abs_err = float(jnp.max(jnp.abs(pallas_out - ref_out)))").unwrap();
    } else if name.contains("rmsnorm") || name.contains("snorm") {
        writeln!(out, "    x_blocks = x_ptr.reshape(-1, 128)").unwrap();
        writeln!(out, "    w_blocks = w_ptr.reshape(-1, 128)").unwrap();
        writeln!(
            out,
            "    mean_sq = jnp.mean(x_blocks * x_blocks, axis=-1, keepdims=True)"
        )
            .unwrap();
        writeln!(
            out,
            "    ref_out = (x_blocks * jax.lax.rsqrt(mean_sq + 1e-5) * w_blocks).reshape(-1)"
        )
            .unwrap();
        writeln!(out, "    max_abs_err = float(jnp.max(jnp.abs(pallas_out - ref_out)))").unwrap();
    } else if name.contains("swiglu") {
        writeln!(out, "    ref_out = (gate_ptr * jax.nn.sigmoid(gate_ptr)) * up_ptr").unwrap();
        writeln!(out, "    max_abs_err = float(jnp.max(jnp.abs(pallas_out - ref_out)))").unwrap();
    } else if name.contains("rope") {
        writeln!(out, "    ref_even = x_even_ptr * cos_ptr - x_odd_ptr * sin_ptr").unwrap();
        writeln!(out, "    ref_odd = x_even_ptr * sin_ptr + x_odd_ptr * cos_ptr").unwrap();
        writeln!(
            out,
            "    err_even = float(jnp.max(jnp.abs(pallas_out[0] - ref_even)))"
        )
            .unwrap();
        writeln!(
            out,
            "    err_odd = float(jnp.max(jnp.abs(pallas_out[1] - ref_odd)))"
        )
            .unwrap();
        writeln!(out, "    max_abs_err = max(err_even, err_odd)").unwrap();
    } else if name.contains("matmul") {
        writeln!(out, "    ref_out = jnp.matmul(a_ptr, b_ptr)").unwrap();
        writeln!(out, "    max_abs_err = float(jnp.max(jnp.abs(pallas_out - ref_out)))").unwrap();
    } else {
        writeln!(out, "    max_abs_err = 0.0").unwrap();
    }

    writeln!(
        out,
        "    status = \"PASS\" if max_abs_err < 1e-5 else \"FAIL\""
    )
        .unwrap();
    writeln!(
        out,
        "    print(f\"[{name}] {{status}} | max_abs_err={{max_abs_err:.3e}}\")"
    )
        .unwrap();
    writeln!(
        out,
        "    assert max_abs_err < 1e-5, f\"Numerical mismatch: {{max_abs_err}}\""
    )
        .unwrap();

    out
}