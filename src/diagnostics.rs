use ariadne::{Color, Label, Report, ReportKind, Source};
use thiserror::Error;

/// Byte-offset span in the input Triton Python or TTIR source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            end: end.max(start),
        }
    }
}

#[derive(Debug, Clone, Error, PartialEq)]
pub enum Diagnostic {
    #[error("Syntax error: {message}")]
    ParseError { message: String, span: Span },

    #[error("No @triton.jit kernel found in module")]
    NoTritonKernel { span: Span },

    #[error("Unsupported Triton construct `{construct}`: {reason}")]
    UnsupportedConstruct {
        construct: String,
        reason: String,
        span: Span,
    },

    #[error("Undefined variable `{name}` in kernel body")]
    UndefinedVariable { name: String, span: Span },

    #[error("Non-affine memory access on `{ptr_expr}`: {reason}")]
    NonAffineAccess {
        ptr_expr: String,
        reason: String,
        span: Span,
    },

    #[error("Lowering tier downgrade to {tier} due to `{construct}`: {reason}")]
    TierDowngradeWarning {
        tier: String,
        construct: String,
        reason: String,
        span: Span,
    },

    #[error("Static VMEM budget exceeded on {target}: {used_bytes} B > {limit_bytes} B")]
    VmemExceeded {
        used_bytes: usize,
        limit_bytes: usize,
        target: String,
        span: Span,
    },

    #[error("TPU 8x128 alignment warning on `{dim_name}` (size {dim_size}): {waste_pct:.1}% padding waste")]
    AlignmentWarning {
        dim_name: String,
        dim_size: usize,
        waste_pct: f64,
        span: Span,
    },
}

impl Diagnostic {
    pub fn span(&self) -> Span {
        match self {
            Diagnostic::ParseError { span, .. }
            | Diagnostic::NoTritonKernel { span }
            | Diagnostic::UnsupportedConstruct { span, .. }
            | Diagnostic::UndefinedVariable { span, .. }
            | Diagnostic::NonAffineAccess { span, .. }
            | Diagnostic::TierDowngradeWarning { span, .. }
            | Diagnostic::VmemExceeded { span, .. }
            | Diagnostic::AlignmentWarning { span, .. } => *span,
        }
    }

    pub fn is_warning(&self) -> bool {
        matches!(
            self,
            Diagnostic::AlignmentWarning { .. } | Diagnostic::TierDowngradeWarning { .. }
        )
    }

    pub fn code(&self) -> &'static str {
        match self {
            Diagnostic::ParseError { .. } => "E001",
            Diagnostic::NoTritonKernel { .. } => "E002",
            Diagnostic::UnsupportedConstruct { .. } => "E003",
            Diagnostic::UndefinedVariable { .. } => "E004",
            Diagnostic::NonAffineAccess { .. } => "E101",
            Diagnostic::TierDowngradeWarning { .. } => "W102",
            Diagnostic::VmemExceeded { .. } => "E201",
            Diagnostic::AlignmentWarning { .. } => "W202",
        }
    }

    /// Render a span-highlighted compiler diagnostic to stderr.
    pub fn eprint(&self, filename: &str, source: &str) {
        let span = self.span();
        let len = source.len();
        let start = span.start.min(len);
        let end = span.end.clamp(start, len);

        let kind = if self.is_warning() {
            ReportKind::Warning
        } else {
            ReportKind::Error
        };
        let color = if self.is_warning() {
            Color::Yellow
        } else {
            Color::Red
        };

        let _ = Report::build(kind, filename, start)
            .with_code(self.code())
            .with_message(self.to_string())
            .with_label(
                Label::new((filename, start..end))
                    .with_message(self.to_string())
                    .with_color(color),
            )
            .finish()
            .eprint((filename, Source::from(source)));
    }
}
