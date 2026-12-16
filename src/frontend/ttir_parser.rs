//! Scannerless parser for the textual Triton IR (TTIR) subset printed by Triton's compiler.
//!
//! It produces a small untyped-op AST that `lower_ttir` turns into `TileIR`. Both the older
//! `%arg0` spelling and the newer name-preserving one (`%x_ptr ... loc(#loc3)`) are accepted.

use crate::diagnostics::{Diagnostic, Span};
use crate::ir::DType;
use std::collections::HashMap;

/// A TTIR value type: scalar (`shape` empty), tensor, or (tensor of) `!tt.ptr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ty {
    pub shape: Vec<usize>,
    pub elem: DType,
    pub is_ptr: bool,
}

#[derive(Debug, Clone)]
pub struct BlockArg {
    pub name: String,
    /// Original Python name recovered from a `loc("x_ptr"(...))` suffix, when printed.
    pub source_name: Option<String>,
    pub ty: Ty,
}

#[derive(Debug, Clone, Default)]
pub struct Region {
    pub args: Vec<BlockArg>,
    pub ops: Vec<RawOp>,
}

#[derive(Debug, Clone)]
pub struct RawOp {
    pub name: String,
    /// Names each result is referenced by (`15#0`, `15#1` for `%15:2`, plain `x` otherwise).
    pub results: Vec<String>,
    pub operands: Vec<String>,
    /// Bare tokens before the type signature: predicates, axes, literals (`slt`, `x`, `dense<0>`).
    pub words: Vec<String>,
    pub attrs: HashMap<String, String>,
    pub operand_types: Vec<Ty>,
    pub result_types: Vec<Ty>,
    pub regions: Vec<Region>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct RawFunc {
    pub name: String,
    pub args: Vec<BlockArg>,
    pub body: Vec<RawOp>,
    pub span: Span,
}

type PResult<T> = Result<T, Diagnostic>;

struct Parser<'a> {
    src: &'a str,
    pos: usize,
}

pub fn parse_ttir(src: &str) -> PResult<Vec<RawFunc>> {
    let mut p = Parser { src, pos: 0 };
    let mut funcs = Vec::new();
    loop {
        p.ws();
        if p.rest().is_empty() || p.rest().starts_with("{-#") {
            return Ok(funcs);
        }
        if p.eat("}") {
            continue;
        }
        if p.peek() == Some(b'#') || p.peek() == Some(b'!') {
            // Attribute/location alias definition; locations do not affect lowering.
            p.skip_line();
            continue;
        }
        if p.eat_word("loc") {
            p.skip_balanced()?;
            continue;
        }
        if p.eat_word("module") {
            p.ws();
            if p.eat("@") {
                p.symbol_name()?;
            }
            if p.eat_word("attributes") {
                p.ws();
                p.skip_balanced()?;
            }
            p.expect("{")?;
            continue;
        }
        if p.eat_word("tt.func") {
            if let Some(f) = p.func()? {
                funcs.push(f);
            }
            continue;
        }
        return Err(p.err("expected `module` or `tt.func`"));
    }
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn err(&self, message: impl Into<String>) -> Diagnostic {
        let end = self.rest().chars().next().map_or(0, char::len_utf8);
        Diagnostic::ParseError {
            message: format!("TTIR: {}", message.into()),
            span: Span::new(self.pos, self.pos + end),
        }
    }

    fn unsupported(&self, start: usize, construct: &str, reason: &str) -> Diagnostic {
        Diagnostic::UnsupportedConstruct {
            construct: construct.into(),
            reason: reason.into(),
            span: Span::new(start, self.pos),
        }
    }

    /// Skip whitespace and `//` comments. Returns true if a newline was crossed.
    fn ws(&mut self) -> bool {
        let mut newline = false;
        loop {
            match self.peek() {
                Some(b) if b.is_ascii_whitespace() => {
                    newline |= b == b'\n';
                    self.pos += 1;
                }
                Some(b'/') if self.rest().starts_with("//") => self.skip_line(),
                _ => return newline,
            }
        }
    }

    fn skip_line(&mut self) {
        self.pos += self.rest().find('\n').unwrap_or(self.rest().len());
    }

    fn eat(&mut self, tok: &str) -> bool {
        self.ws();
        let hit = self.rest().starts_with(tok);
        if hit {
            self.pos += tok.len();
        }
        hit
    }

    fn eat_word(&mut self, word: &str) -> bool {
        self.ws();
        let hit = self.rest().starts_with(word)
            && !self
                .rest()
                .as_bytes()
                .get(word.len())
                .is_some_and(|&b| is_ident(b));
        if hit {
            self.pos += word.len();
        }
        hit
    }

    fn expect(&mut self, tok: &str) -> PResult<()> {
        if self.eat(tok) {
            Ok(())
        } else {
            Err(self.err(format!("expected `{tok}`")))
        }
    }

    fn ident(&mut self) -> PResult<&'a str> {
        self.ws();
        let len = self.rest().bytes().take_while(|&b| is_ident(b)).count();
        if len == 0 {
            return Err(self.err("expected an identifier"));
        }
        let s = &self.rest()[..len];
        self.pos += len;
        Ok(s)
    }

    fn string(&mut self) -> PResult<&'a str> {
        self.expect("\"")?;
        let start = self.pos;
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'\\' => self.pos += 1,
                b'"' => return Ok(&self.src[start..self.pos - 1]),
                _ => {}
            }
        }
        self.pos = start;
        Err(self.err("unterminated string"))
    }

    fn symbol_name(&mut self) -> PResult<String> {
        if self.peek() == Some(b'"') {
            Ok(self.string()?.to_string())
        } else {
            Ok(self.ident()?.to_string())
        }
    }

    /// Consume a bracketed group starting at the current `(`, `{`, `[` or `<`.
    fn skip_balanced(&mut self) -> PResult<&'a str> {
        let start = self.pos;
        let mut depth = 0usize;
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.string()?;
                    continue;
                }
                b'(' | b'{' | b'[' | b'<' => depth += 1,
                b'-' if self.rest().starts_with("->") => self.pos += 1,
                b')' | b'}' | b']' | b'>' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        self.pos += 1;
                        return Ok(&self.src[start..self.pos]);
                    }
                }
                _ if depth == 0 => break,
                _ => {}
            }
            self.pos += 1;
        }
        self.pos = start;
        Err(self.err("unbalanced or missing bracketed group"))
    }

    /// Skip an optional trailing `loc(...)`, returning a `loc("name"(...))` name if present.
    fn opt_loc(&mut self) -> PResult<Option<String>> {
        if !self.eat_word("loc") {
            return Ok(None);
        }
        self.ws();
        let text = self.skip_balanced()?;
        let name = text
            .strip_prefix("(\"")
            .and_then(|t| t.split_once('"'))
            .filter(|(_, after)| !after.starts_with(':'))
            .map(|(name, _)| name.to_string());
        Ok(name)
    }

    /// `%name` or `%name#2`, without the sigil.
    fn value(&mut self) -> PResult<String> {
        self.expect("%")?;
        let len = self
            .rest()
            .bytes()
            .take_while(|&b| is_ident(b) || b == b'-' || b == b'#')
            .count();
        if len == 0 {
            return Err(self.err("expected a value name"));
        }
        let s = self.rest()[..len].to_string();
        self.pos += len;
        Ok(s)
    }

    fn dtype(&mut self) -> PResult<DType> {
        let start = self.pos;
        let name = self.ident()?;
        Ok(match name {
            "f32" => DType::F32,
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            "f8E4M3FN" => DType::FP8,
            "i32" | "index" => DType::I32,
            "i64" => DType::I64,
            "i8" => DType::I8,
            "i1" => DType::Bool,
            _ => {
                return Err(self.unsupported(
                    start,
                    name,
                    "TTIR element type has no TileIR equivalent",
                ))
            }
        })
    }

    fn ty(&mut self) -> PResult<Ty> {
        self.ws();
        let start = self.pos;
        if self.eat("!tt.ptr<") {
            let elem = self.dtype().map_err(|_| {
                self.unsupported(start, "!tt.ptr", "Only pointers to scalar elements lower")
            })?;
            if self.eat(",") {
                self.ident()?; // address space
            }
            self.expect(">")?;
            return Ok(Ty {
                shape: Vec::new(),
                elem,
                is_ptr: true,
            });
        }
        if !self.eat("tensor<") {
            return Ok(Ty {
                shape: Vec::new(),
                elem: self.dtype()?,
                is_ptr: false,
            });
        }
        let mut shape = Vec::new();
        loop {
            self.ws();
            let digits = self.rest().bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 || self.rest().as_bytes().get(digits) != Some(&b'x') {
                break;
            }
            let dim = self.rest()[..digits]
                .parse()
                .map_err(|_| self.err("tensor dimension out of range"))?;
            shape.push(dim);
            self.pos += digits + 1;
        }
        let inner = self.ty()?;
        if self.eat(",") {
            return Err(self.unsupported(
                start,
                "tensor encoding",
                "This is TTGIR (tensors carry a GPU layout). Dump TTIR, the stage before `convert-triton-to-tritongpu`",
            ));
        }
        self.expect(">")?;
        Ok(Ty { shape, ..inner })
    }

    /// `t`, `t, t`, `t * t`, or a parenthesized list (possibly empty).
    fn ty_list(&mut self) -> PResult<Vec<Ty>> {
        let mut out = Vec::new();
        if self.eat("(") {
            if self.eat(")") {
                return Ok(out);
            }
            loop {
                out.push(self.ty()?);
                if !self.eat(",") {
                    break;
                }
            }
            self.expect(")")?;
            return Ok(out);
        }
        loop {
            out.push(self.ty()?);
            if !(self.eat(",") || self.eat("*")) {
                return Ok(out);
            }
        }
    }

    /// Parse `operand types [-> | to result types]` into `op`.
    fn signature(&mut self, op: &mut RawOp) -> PResult<()> {
        op.operand_types = self.ty_list()?;
        if self.eat("->") || self.eat_word("to") {
            op.result_types = self.ty_list()?;
        }
        Ok(())
    }

    fn attr_dict(&mut self, attrs: &mut HashMap<String, String>) -> PResult<()> {
        self.expect("{")?;
        while !self.eat("}") {
            self.ws();
            let key = self.symbol_name()?;
            let mut value = String::new();
            if self.eat("=") {
                self.ws();
                let start = self.pos;
                loop {
                    match self.peek() {
                        Some(b',' | b'}') => break,
                        Some(b'"') => {
                            self.string()?;
                        }
                        Some(b'(' | b'{' | b'[' | b'<') => {
                            self.skip_balanced()?;
                        }
                        Some(_) => self.pos += 1,
                        None => return Err(self.err("unterminated attribute dictionary")),
                    }
                }
                value = self.src[start..self.pos].trim().to_string();
            }
            attrs.insert(key, value);
            self.eat(",");
        }
        Ok(())
    }

    /// `(%a: t {attrs} loc(...), ...)`
    fn block_args(&mut self) -> PResult<Vec<BlockArg>> {
        self.expect("(")?;
        let mut out = Vec::new();
        while !self.eat(")") {
            let name = self.value()?;
            self.expect(":")?;
            let ty = self.ty()?;
            self.ws();
            if self.peek() == Some(b'{') {
                self.attr_dict(&mut HashMap::new())?;
            }
            let source_name = self.opt_loc()?;
            out.push(BlockArg {
                name,
                source_name,
                ty,
            });
            self.eat(",");
        }
        Ok(out)
    }

    fn func(&mut self) -> PResult<Option<RawFunc>> {
        let start = self.pos - "tt.func".len();
        let private = self.eat_word("private");
        if !private {
            self.eat_word("public");
        }
        self.expect("@")?;
        let name = self.symbol_name()?;
        self.ws();
        let args = self.block_args()?;
        let span = Span::new(start, self.pos);
        if self.eat("->") {
            self.ty_list()?;
        }
        if self.eat_word("attributes") {
            self.ws();
            self.skip_balanced()?;
        }
        if !self.eat("{") {
            return Ok(None); // external declaration
        }
        if private {
            // Device helpers only matter when called, and `tt.call` is rejected at its call site.
            self.pos -= 1;
            self.skip_balanced()?;
            self.opt_loc()?;
            return Ok(None);
        }
        let body = self.region_after_brace()?;
        self.opt_loc()?;
        Ok(Some(RawFunc {
            name,
            args,
            body: body.ops,
            span,
        }))
    }

    /// Parse a single-block region whose `{` was already consumed.
    fn region_after_brace(&mut self) -> PResult<Region> {
        let mut region = Region::default();
        loop {
            self.ws();
            if self.eat("}") {
                return Ok(region);
            }
            if self.peek() == Some(b'^') {
                let start = self.pos;
                self.pos += 1;
                self.ident()?;
                if !region.ops.is_empty() || !region.args.is_empty() {
                    return Err(self.unsupported(
                        start,
                        "multi-block region",
                        "Unstructured control flow (`cf.br`, early `return`) cannot lower to Pallas",
                    ));
                }
                self.ws();
                if self.peek() == Some(b'(') {
                    region.args = self.block_args()?;
                }
                self.expect(":")?;
                continue;
            }
            if self.rest().is_empty() {
                return Err(self.err("unexpected end of file inside a region"));
            }
            region.ops.push(self.op()?);
        }
    }

    fn op(&mut self) -> PResult<RawOp> {
        let start = self.pos;
        let mut results = Vec::new();
        if self.peek() == Some(b'%') {
            loop {
                let name = self.value()?;
                if self.eat(":") {
                    let n: usize = self
                        .ident()?
                        .parse()
                        .map_err(|_| self.err("expected a result count"))?;
                    results.extend((0..n).map(|i| format!("{name}#{i}")));
                } else {
                    results.push(name);
                }
                if !self.eat(",") {
                    break;
                }
            }
            self.expect("=")?;
        }
        self.ws();
        let quoted = self.peek() == Some(b'"');
        let name = self.symbol_name()?;
        let mut op = RawOp {
            name,
            results,
            operands: Vec::new(),
            words: Vec::new(),
            attrs: HashMap::new(),
            operand_types: Vec::new(),
            result_types: Vec::new(),
            regions: Vec::new(),
            span: Span::new(start, self.pos),
        };
        match op.name.as_str() {
            _ if quoted => self.generic_op(&mut op)?,
            "scf.for" => self.scf_for(&mut op)?,
            "scf.if" => self.scf_if(&mut op)?,
            "scf.while" => self.scf_while(&mut op)?,
            _ => self.plain_op(&mut op)?,
        }
        if op.regions.is_empty() {
            op.span = Span::new(start, self.pos);
        }
        self.opt_loc()?;
        Ok(op)
    }

    /// `"op"(%a, %b) <{props}> ({region}) {attrs} : (types) -> types`
    fn generic_op(&mut self, op: &mut RawOp) -> PResult<()> {
        self.expect("(")?;
        while !self.eat(")") {
            op.operands.push(self.value()?);
            self.eat(",");
        }
        if self.eat("<{") {
            self.pos -= 1;
            self.attr_dict(&mut op.attrs)?;
            self.expect(">")?;
        }
        if self.eat("(") {
            while !self.eat(")") {
                self.expect("{")?;
                op.regions.push(self.region_after_brace()?);
                self.eat(",");
            }
        }
        self.ws();
        if self.peek() == Some(b'{') {
            self.attr_dict(&mut op.attrs)?;
        }
        self.expect(":")?;
        self.signature(op)
    }

    /// Any region-free op in custom form. MLIR prints these on one line, so a newline that does
    /// not follow a separator ends an op that has no type signature.
    fn plain_op(&mut self, op: &mut RawOp) -> PResult<()> {
        let mut continued = false;
        loop {
            let before = self.pos;
            let newline = self.ws();
            let next = self.peek();
            if next == Some(b':') {
                self.pos += 1;
                return self.signature(op);
            }
            if (newline && !continued) || matches!(next, None | Some(b'}')) {
                self.pos = before;
                return Ok(());
            }
            continued = false;
            match next.unwrap_or(0) {
                b',' | b'=' => {
                    self.pos += 1;
                    continued = true;
                }
                b'%' => op.operands.push(self.value()?),
                b'{' => self.attr_dict(&mut op.attrs)?,
                b'"' => op.words.push(self.string()?.to_string()),
                b'^' => return Err(self.unsupported(
                    op.span.start,
                    "multi-block region",
                    "Unstructured control flow (`cf.br`, early `return`) cannot lower to Pallas",
                )),
                b'(' | b'[' | b'<' => {
                    let group = self.skip_balanced()?;
                    // `dense<0.0>` / `fastmath<fast>`: keep the payload attached to its keyword.
                    if let Some(w) = op.words.last_mut() {
                        w.push_str(group);
                    }
                }
                _ => {
                    if self.rest().starts_with("loc(") {
                        return Ok(());
                    }
                    let len = self
                        .rest()
                        .bytes()
                        .take_while(|&b| is_ident(b) || matches!(b, b'-' | b'+' | b'@' | b'#'))
                        .count();
                    if len == 0 {
                        return Err(self.err(format!("unexpected token in `{}`", op.name)));
                    }
                    op.words.push(self.rest()[..len].to_string());
                    self.pos += len;
                }
            }
        }
    }

    /// `(%a = %init, ...)`: returns block-arg names and pushes the inits as operands.
    fn iter_args(&mut self, op: &mut RawOp) -> PResult<Vec<String>> {
        self.expect("(")?;
        let mut names = Vec::new();
        while !self.eat(")") {
            names.push(self.value()?);
            self.expect("=")?;
            op.operands.push(self.value()?);
            self.eat(",");
        }
        Ok(names)
    }

    fn check_arity(&self, names: &[String], types: &[Ty]) -> PResult<()> {
        if names.len() == types.len() {
            Ok(())
        } else {
            Err(self.err(format!(
                "{} region arguments but {} types",
                names.len(),
                types.len()
            )))
        }
    }

    /// Operands: `[lower, upper, step, inits...]`; region args: `[iv, carries...]`.
    fn scf_for(&mut self, op: &mut RawOp) -> PResult<()> {
        if self.eat_word("unsigned") {
            return Err(self.unsupported(
                op.span.start,
                "scf.for unsigned",
                "Only signed loop bounds are supported",
            ));
        }
        let iv = self.value()?;
        self.expect("=")?;
        op.operands.push(self.value()?);
        if !self.eat_word("to") {
            return Err(self.err("expected `to`"));
        }
        op.operands.push(self.value()?);
        if !self.eat_word("step") {
            return Err(self.err("expected `step`"));
        }
        op.operands.push(self.value()?);
        let mut names = Vec::new();
        if self.eat_word("iter_args") {
            names = self.iter_args(op)?;
            self.expect("->")?;
            op.result_types = self.ty_list()?;
        }
        self.check_arity(&names, &op.result_types)?;
        let mut args = vec![BlockArg {
            name: iv,
            source_name: None,
            ty: Ty {
                shape: Vec::new(),
                elem: DType::I32,
                is_ptr: false,
            },
        }];
        if self.eat(":") {
            args[0].ty = self.ty()?;
        }
        args.extend(
            names
                .into_iter()
                .zip(op.result_types.iter().cloned())
                .map(|(name, ty)| BlockArg {
                    name,
                    source_name: None,
                    ty,
                }),
        );
        op.span = Span::new(op.span.start, self.pos);
        self.expect("{")?;
        let mut body = self.region_after_brace()?;
        body.args = args;
        op.regions.push(body);
        self.trailing_attrs(op)
    }

    fn trailing_attrs(&mut self, op: &mut RawOp) -> PResult<()> {
        let before = self.pos;
        let newline = self.ws();
        if !newline && self.peek() == Some(b'{') {
            return self.attr_dict(&mut op.attrs);
        }
        self.pos = before;
        Ok(())
    }

    fn scf_if(&mut self, op: &mut RawOp) -> PResult<()> {
        op.operands.push(self.value()?);
        if self.eat("->") {
            op.result_types = self.ty_list()?;
        }
        op.span = Span::new(op.span.start, self.pos);
        self.expect("{")?;
        op.regions.push(self.region_after_brace()?);
        if self.eat_word("else") {
            self.expect("{")?;
            op.regions.push(self.region_after_brace()?);
        } else {
            op.regions.push(Region::default());
        }
        self.trailing_attrs(op)
    }

    /// Regions: `[before(condition), after(body)]`; operands are the carried inits.
    fn scf_while(&mut self, op: &mut RawOp) -> PResult<()> {
        self.ws();
        let names = if self.peek() == Some(b'(') {
            self.iter_args(op)?
        } else {
            Vec::new()
        };
        self.expect(":")?;
        self.signature(op)?;
        self.check_arity(&names, &op.operand_types)?;
        op.span = Span::new(op.span.start, self.pos);
        self.expect("{")?;
        let mut before = self.region_after_brace()?;
        before.args = names
            .into_iter()
            .zip(op.operand_types.iter().cloned())
            .map(|(name, ty)| BlockArg {
                name,
                source_name: None,
                ty,
            })
            .collect();
        op.regions.push(before);
        if !self.eat_word("do") {
            return Err(self.err("expected `do`"));
        }
        self.expect("{")?;
        op.regions.push(self.region_after_brace()?);
        self.eat_word("attributes");
        self.trailing_attrs(op)
    }
}

/// True for printer-generated names (`0`, `arg3`) that carry no source-level meaning.
pub fn is_anonymous(name: &str) -> bool {
    let digits = name.strip_prefix("arg").unwrap_or(name);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}
