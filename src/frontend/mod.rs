pub mod lower_ast;

use crate::diagnostics::Diagnostic;
use crate::ir::Module;
use std::collections::HashMap;

/// Parse a Python source string containing `@triton.jit` kernels into typed SSA `TileIR`.
pub fn parse_triton_module(source: &str, filename: &str) -> Result<Module, Diagnostic> {
    lower_ast::lower_source(source, filename, &HashMap::new())
}

/// Parse with explicit `tl.constexpr` compile-time specialization values (e.g. `IS_CAUSAL=1`).
pub fn parse_triton_module_with_consts(
    source: &str,
    filename: &str,
    constexpr_overrides: &HashMap<String, i64>,
) -> Result<Module, Diagnostic> {
    lower_ast::lower_source(source, filename, constexpr_overrides)
}
