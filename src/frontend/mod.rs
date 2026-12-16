pub mod lower_ast;
pub mod lower_ttir;
pub mod ttir_parser;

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

/// Parse textual Triton IR (TTIR). `arg_names`, if non-empty, renames the kernel arguments in
/// order, for dumps that print them as `%arg0, %arg1, ...`.
pub fn parse_ttir_module(source: &str, arg_names: &[String]) -> Result<Module, Diagnostic> {
    lower_ttir::lower_ttir_source(source, arg_names)
}

/// Whether `source` is a TTIR dump rather than Python (which would need `@triton.jit`).
pub fn is_ttir(source: &str) -> bool {
    source
        .lines()
        .any(|l| l.trim_start().starts_with("tt.func"))
}
