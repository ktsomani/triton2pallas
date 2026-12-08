pub mod lower_ast;

use crate::diagnostics::Diagnostic;
use crate::ir::Module;

/// Parse a Python source string containing one or more `@triton.jit` kernels
/// and lower them into typed SSA `TileIR`.
pub fn parse_triton_module(source: &str, filename: &str) -> Result<Module, Diagnostic> {
    lower_ast::lower_source(source, filename)
}