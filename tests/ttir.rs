use std::collections::HashMap;
use triton2pallas::codegen::pallas::emit_pallas_module;
use triton2pallas::diagnostics::Diagnostic;
use triton2pallas::frontend::{is_ttir, parse_triton_module, parse_ttir_module};
use triton2pallas::ir::{DimExpr, Kernel, Op, ParamKind};
use triton2pallas::passes::affine_recovery::{recover_block_specs, AffineRecoveryResult};
use triton2pallas::passes::gather_hoist::hoist_gathers;
use triton2pallas::passes::tiling::{tile_for_tpu, Tiling};
use triton2pallas::passes::tpu_audit::audit_tpu_constraints;
use triton2pallas::TpuTarget;

macro_rules! twin {
    ($stem:literal) => {
        (
            include_str!(concat!("../examples/ttir/", $stem, ".ttir")),
            include_str!(concat!("../examples/", $stem, ".py")),
            "",
        )
    };
}

/// (TTIR, the Python kernel it came from, argument names if the dump has none)
const TWINS: &[(&str, &str, &str)] = &[
    twin!("01_vector_add"),
    twin!("02_fused_rmsnorm"),
    twin!("03_fused_swiglu"),
    twin!("04_rope"),
    twin!("05_blocked_matmul"),
    twin!("06_fused_softmax"),
    twin!("07_gelu_tanh"),
    twin!("08_layernorm_mixed_precision"),
    twin!("09_scev_pointer_matmul"),
    twin!("11_liger_rmsnorm_constexpr"),
    twin!("12_flash_attention"),
    twin!("14_masked_gather"),
    (
        include_str!("fixtures/older_syntax_matmul.ttir"),
        include_str!("../examples/09_scev_pointer_matmul.py"),
        "a_ptr,b_ptr,c_ptr,K,N",
    ),
];

fn kernel(body: &str) -> Result<Kernel, Diagnostic> {
    let src = format!(
        "module {{\n  tt.func public @k(%x_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n: i32) {{\n{body}\n    tt.return\n  }}\n}}\n"
    );
    parse_ttir_module(&src, &[]).map(|mut m| m.kernels.remove(0))
}

fn rejected(body: &str) -> String {
    match kernel(body) {
        Err(Diagnostic::UnsupportedConstruct { construct, .. }) => construct,
        other => panic!("expected UnsupportedConstruct, got {other:?}"),
    }
}

/// Per-parameter specs with `tl.constexpr` dimensions resolved to their defaults.
fn resolved_specs(k: &Kernel, rec: &AffineRecoveryResult) -> Vec<String> {
    let consts: HashMap<&str, i64> = k
        .params
        .iter()
        .filter_map(|p| match p.kind {
            ParamKind::Constexpr { default } => Some((p.name.as_str(), default.unwrap())),
            _ => None,
        })
        .collect();
    rec.specs
        .iter()
        .map(|s| {
            let shape: Vec<i64> = s
                .block_shape
                .iter()
                .map(|d| match d {
                    DimExpr::Const(n) => *n as i64,
                    DimExpr::Param(p) => consts[p.as_str()],
                })
                .collect();
            format!(
                "{} {:?} {:?} {shape:?} {:?} {:?}",
                s.param_name, s.role, s.memory_space, s.index_map_exprs, s.dynamic_loop_axes
            )
        })
        .collect()
}

#[test]
fn recovers_the_same_block_specs_as_the_python_frontend() {
    for (ttir, py, names) in TWINS {
        assert!(is_ttir(ttir) && !is_ttir(py));
        let names: Vec<String> = names
            .split(',')
            .filter(|n| !n.is_empty())
            .map(String::from)
            .collect();
        let from_ttir = &hoist_gathers(&parse_ttir_module(ttir, &names).unwrap().kernels[0]);
        let from_py = &hoist_gathers(&parse_triton_module(py, "twin.py").unwrap().kernels[0]);
        assert_eq!(from_ttir.name, from_py.name);

        let a = recover_block_specs(from_ttir).unwrap();
        let b = recover_block_specs(from_py).unwrap();
        assert_eq!(resolved_specs(from_ttir, &a), resolved_specs(from_py, &b));
        assert_eq!(
            (a.grid_rank, a.reduction_axis),
            (b.grid_rank, b.reduction_axis)
        );
        let tier = |k, r| {
            audit_tpu_constraints(k, r, TpuTarget::V6e, &HashMap::new())
                .unwrap()
                .tier
        };
        assert_eq!(tier(from_ttir, &a), tier(from_py, &b));
    }
}

#[test]
fn recovers_argument_names_from_locations() {
    let src = r#"
#loc = loc("k.py":6:0)
tt.func public @k(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("src_ptr"(#loc)), %arg1: i32 loc("k.py":7:2)) {
  tt.return loc(#loc)
} loc(#loc)
"#;
    let k = &parse_ttir_module(src, &[]).unwrap().kernels[0];
    let names: Vec<&str> = k.params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["src_ptr", "arg1"]);

    let err = parse_ttir_module(src, &["only_one".into()]).unwrap_err();
    assert!(err.to_string().contains("takes 2 arguments"), "{err}");
}

#[test]
fn emits_valid_python_for_non_finite_constants() {
    let k = kernel(
        r#"
    %cst = arith.constant dense<0xFF800000> : tensor<128xf32>
    %r = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %p = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %q = tt.addptr %p, %r : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %x = tt.load %q : tensor<128x!tt.ptr<f32>>
    %y = arith.maximumf %x, %cst : tensor<128xf32>
    %o = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %s = tt.addptr %o, %r : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %s, %y : tensor<128x!tt.ptr<f32>>"#,
    )
    .unwrap();
    let rec = recover_block_specs(&k).unwrap();
    let audit = audit_tpu_constraints(&k, &rec, TpuTarget::V6e, &HashMap::new()).unwrap();
    let py = emit_pallas_module(&k, &rec, &audit);
    assert!(py.contains("float(\"-inf\")"), "{py}");
}

#[test]
fn all_true_masks_are_dropped() {
    let k = kernel(
        r#"
    %true = arith.constant true
    %other = arith.constant 0.000000e+00 : f32
    %x = tt.load %x_ptr, %true, %other : !tt.ptr<f32>
    tt.store %out_ptr, %x : !tt.ptr<f32>"#,
    )
    .unwrap();
    assert!(k.body.iter().any(|i| matches!(
        i.op,
        Op::Load {
            mask: None,
            other: None,
            ..
        }
    )));
}

/// `tile[i, j] = mem[j, i]`: emitting an untransposed BlockSpec would silently be wrong.
#[test]
fn rejects_transposed_tile_access() {
    let k = kernel(
        r#"
    %c = arith.constant dense<128> : tensor<1x128xi32>
    %r = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %col = tt.reshape %r : tensor<128xi32> -> tensor<128x1xi32>
    %row = tt.reshape %r : tensor<128xi32> -> tensor<1x128xi32>
    %big = arith.muli %row, %c : tensor<1x128xi32>
    %a = tt.broadcast %col : tensor<128x1xi32> -> tensor<128x128xi32>
    %b = tt.broadcast %big : tensor<1x128xi32> -> tensor<128x128xi32>
    %off = arith.addi %a, %b : tensor<128x128xi32>
    %p = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>>
    %q = tt.addptr %p, %off : tensor<128x128x!tt.ptr<f32>>, tensor<128x128xi32>
    %x = tt.load %q : tensor<128x128x!tt.ptr<f32>>"#,
    )
    .unwrap();
    let err = recover_block_specs(&k).unwrap_err();
    assert!(
        err.to_string().contains("transposed access on `x_ptr`"),
        "{err}"
    );
}

/// Reduced from Triton's `test/Triton/vecadd.mlir`: the pointer advances by a runtime stride that
/// is not a tile dimension, so a static BlockSpec would re-read the same tile every iteration.
#[test]
fn rejects_offsets_that_no_block_spec_can_express() {
    let load_at = |extra: &str| {
        let src = format!(
            "@triton.jit\ndef k(x_ptr, n, s, B: tl.constexpr = 128):\n    p = x_ptr + tl.program_id(0) * B + tl.arange(0, B)\n{extra}"
        );
        let m = parse_triton_module(&src, "k.py").unwrap();
        recover_block_specs(&m.kernels[0]).map_err(|e| e.to_string())
    };
    assert!(load_at("    x = tl.load(p)\n").is_ok());
    let strided = "    for i in range(0, n, 32):\n        x = tl.load(p)\n        p += s\n";
    for (extra, term) in [
        (strided, "`s` per iteration of loop `i`"),
        ("    x = tl.load(p + s)\n", "`s`"),
        ("    x = tl.load(p + 5)\n", "`5`"),
    ] {
        let err = load_at(extra).unwrap_err();
        assert!(err.contains(term), "{err}");
    }
}

#[test]
fn rejects_constructs_it_cannot_lower_faithfully() {
    assert_eq!(
        rejected(
            r#"    %0 = tt.elementwise_inline_asm "add.f32 $0, $1, $2;" {constraints = "=f,f", pure = true} %n : i32 -> i32"#
        ),
        "tt.elementwise_inline_asm"
    );
    assert_eq!(rejected("    tt.call @helper(%n) : (i32) -> ()"), "tt.call");
    assert_eq!(
        rejected("    %0 = arith.cmpi ult, %n, %n : i32"),
        "arith.cmpi ult"
    );
    assert_eq!(
        rejected("    %0 = arith.constant dense<[1, 2]> : tensor<2xi32>"),
        "arith.constant"
    );
    assert_eq!(
        rejected(
            r#"    %0 = tt.extern_elementwise %n {libname = "", libpath = "", pure = true, symbol = "__nv_erff"} : (i32) -> i32"#
        ),
        "tt.extern_elementwise __nv_erff"
    );
    // TTGIR, not TTIR
    assert_eq!(
        rejected("    %0 = tt.splat %n : i32 -> tensor<8xi32, #blocked>"),
        "tensor encoding"
    );
    // Early return
    assert_eq!(
        rejected("    cf.br ^bb1\n  ^bb1:  // pred: ^bb0"),
        "multi-block region"
    );
    // A combiner that is not a plain sum/max/min
    assert_eq!(
        rejected(
            r#"    %v = tt.splat %n : i32 -> tensor<8xi32>
    %0 = "tt.reduce"(%v) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.muli %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<8xi32>) -> i32"#
        ),
        "tt.reduce"
    );
}

#[test]
fn malformed_input_is_an_error_and_never_a_panic() {
    let src = TWINS[10].0;
    for end in (0..src.len()).step_by(97) {
        let _ = parse_ttir_module(&src[..end], &[]);
    }
    for (i, _) in src.match_indices(['%', '<', ':', '(', '}']).step_by(5) {
        let cut = format!("{}{}", &src[..i], &src[i + 1..]);
        let _ = parse_ttir_module(&cut, &[]);
    }
}

fn tiling_of(src: &str) -> Result<Option<Tiling>, String> {
    let k = &parse_triton_module(src, "k.py").unwrap().kernels[0];
    let mut rec = recover_block_specs(k).map_err(|e| e.to_string())?;
    tile_for_tpu(k, &mut rec).map_err(|e| e.to_string())?;
    Ok(rec.tiling)
}

/// Pallas rejects one-row tiles on TPU, so widening them is automatic and must preserve meaning.
#[test]
fn widens_row_kernels_only_when_their_meaning_is_preserved() {
    let tile = |body: &str| {
        tiling_of(&format!(
            "@triton.jit\ndef k(x_ptr, s, y_ptr, t, B: tl.constexpr = 128):\n    row = tl.program_id(0)\n    cols = tl.arange(0, B)\n    x = tl.load(x_ptr + row * s + cols)\n{body}"
        ))
    };
    let row_store = |v: &str| format!("    tl.store(y_ptr + row * t + cols, {v})\n");
    for ok in ["x - tl.max(x, axis=0)", "x * row", "tl.cumsum(x, axis=0)"] {
        let got = tile(&row_store(ok)).unwrap();
        assert!(
            matches!(got, Some(Tiling::Rows { flat: false, .. })),
            "{ok}"
        );
    }
    for (body, why) in [
        (row_store("x + tl.argmax(x, axis=0)"), "single row"),
        (
            "    tl.store(y_ptr + row, tl.sum(x, axis=0))\n".to_string(),
            "not a row tile",
        ),
    ] {
        let err = tile(&body).unwrap_err();
        assert!(err.contains(why), "{body}: {err}");
    }
}

#[test]
fn widens_flat_kernels_when_safe_and_otherwise_keeps_their_tiles() {
    let tile = |value: &str| {
        tiling_of(&format!(
            "@triton.jit\ndef k(x_ptr, y_ptr, B: tl.constexpr = 128):\n    offs = tl.program_id(0) * B + tl.arange(0, B)\n    x = tl.load(x_ptr + offs)\n    tl.store(y_ptr + offs, {value})\n"
        ))
        .unwrap()
    };
    assert!(matches!(
        tile("x / tl.sum(x, axis=0)"),
        Some(Tiling::Rows { flat: true, .. })
    ));
    assert_eq!(tile("x + tl.argmax(x, axis=0)"), None);
}

/// Lifted matmul loops are emitted as `c += a @ b`. Anything else used to be dropped silently.
#[test]
fn rejects_matmul_loops_that_do_other_work() {
    let src = include_str!("../examples/05_blocked_matmul.py");
    assert!(matches!(
        tiling_of(src).unwrap(),
        Some(Tiling::Matmul { .. })
    ));
    for (from, to) in [
        ("offs_n[None, :], acc)", "offs_n[None, :], tl.maximum(acc, 0.0))"),
        ("acc += tl.dot(a, b)", "acc += tl.dot(a * 2.0, b)"),
        ("acc += tl.dot(a, b)", "acc += tl.dot(b, a)"),
        ("acc += tl.dot(a, b)", "acc -= tl.dot(a, b)"),
        ("acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)", "acc = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)"),
        ("tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k[None, :]))", "tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k[None, :]), mask=offs_m[:, None] > offs_k[None, :], other=0.0)"),
    ] {
        let changed = src.replace(from, to);
        assert_ne!(src, changed);
        let err = tiling_of(&changed).unwrap_err();
        assert!(err.contains("matmul loop"), "{to}: {err}");
    }
}

/// Run the gather pass and affine recovery on a 1D kernel body.
fn recover_gather(body: &str, hoist: bool) -> Result<Vec<String>, String> {
    let src = format!(
        "@triton.jit\ndef k(x_ptr, i_ptr, j_ptr, out_ptr, n, B: tl.constexpr = 128):\n    offs = tl.program_id(0) * B + tl.arange(0, B)\n    mask = offs < n\n{body}"
    );
    let k = parse_triton_module(&src, "k.py").unwrap().kernels.remove(0);
    let k = if hoist { hoist_gathers(&k) } else { k };
    recover_block_specs(&k).map_err(|e| e.to_string())?;
    Ok(k.gathers
        .iter()
        .map(|g| format!("{} = {}[{}]", g.name, g.table, g.index))
        .collect())
}

#[test]
fn hoists_gathers_whose_index_is_computed_from_loaded_values() {
    let store = "    tl.store(out_ptr + offs, x)\n";
    for (load, want) in [
        (
            "    x = tl.load(x_ptr + tl.load(i_ptr + offs))\n",
            vec!["x_ptr_at_0 = x_ptr[i_ptr]"],
        ),
        (
            "    x = tl.load(x_ptr + tl.load(i_ptr + offs) * 4 + tl.load(j_ptr + offs))\n",
            // `x_ptr + a + b` is not `table + index`; see the parenthesized form below.
            vec![],
        ),
        (
            "    x = tl.load(x_ptr + (tl.load(i_ptr + offs) * 4 + tl.load(j_ptr + offs)))\n",
            vec!["x_ptr_at_0 = x_ptr[((i_ptr * 4) + j_ptr)]"],
        ),
        (
            "    x = tl.load(x_ptr + tl.load(j_ptr + tl.load(i_ptr + offs)))\n",
            vec![
                "j_ptr_at_0 = j_ptr[i_ptr]",
                "x_ptr_at_1 = x_ptr[j_ptr_at_0]",
            ],
        ),
    ] {
        let got = recover_gather(&format!("{load}{store}"), true);
        if want.is_empty() {
            assert!(got.unwrap_err().contains("Non-affine memory access"));
        } else {
            assert_eq!(got.unwrap(), want);
        }
        assert!(recover_gather(&format!("{load}{store}"), false).is_err());
    }
}

/// These used to compile to code that ignored the index and returned wrong values.
#[test]
fn rejects_data_dependent_accesses_it_cannot_hoist() {
    for body in [
        // scatter
        "    i = tl.load(i_ptr + offs)\n    tl.store(out_ptr + i, tl.load(x_ptr + offs))\n",
        // index also depends on the position
        "    i = tl.load(i_ptr + offs)\n    tl.store(out_ptr + offs, tl.load(x_ptr + (i + offs)))\n",
        // the gather would use `other` as an index where the index load is masked off
        "    i = tl.load(i_ptr + offs, mask=mask, other=0)\n    tl.store(out_ptr + offs, tl.load(x_ptr + i))\n",
        // the table changes before it is read
        "    i = tl.load(i_ptr + offs)\n    tl.store(x_ptr + offs, i)\n    tl.store(out_ptr + offs, tl.load(x_ptr + i))\n",
        // index arrays tiled differently
        "    i = tl.load(i_ptr + offs) + tl.load(j_ptr + tl.arange(0, B))\n    tl.store(out_ptr + offs, tl.load(x_ptr + i))\n",
        // not a gather, but just as unaddressable
        "    p = tl.program_id(0)\n    tl.store(out_ptr + offs, tl.load(x_ptr + p * p + tl.arange(0, B)))\n",
    ] {
        let err = recover_gather(body, true).unwrap_err();
        assert!(err.contains("Non-affine memory access"), "{body}: {err}");
    }
}

/// Every part of a pointer offset must be accounted for. These all used to compile to code that
/// read a different block than the Triton kernel does.
#[test]
fn rejects_offsets_that_do_not_land_on_whole_blocks() {
    let one_d = |body: &str| {
        format!(
            "@triton.jit\ndef k(x_ptr, out_ptr, n, B: tl.constexpr = 128):\n    pid = tl.program_id(0)\n    r = tl.arange(0, B)\n    offs = pid * B + r\n    x = tl.zeros((B,), dtype=tl.float32)\n{body}    tl.store(out_ptr + offs, x)\n"
        )
    };
    let load = |ptr: &str| one_d(&format!("    x = tl.load({ptr})\n"));
    let edited = |src: &str, from: &str, to: &str| {
        let out = src.replacen(from, to, 1);
        assert_ne!(src, out, "{from}");
        out
    };
    let matmul = include_str!("../examples/05_blocked_matmul.py");
    let block_ptr = include_str!("../examples/10_block_ptr_matmul.py");
    let offset = "offsets=(pid_m * BLOCK_M, 0)";

    for (src, why) in [
        (load("x_ptr + pid * 7 + r"), "less than one tile"),
        (load("x_ptr + offs * 2"), "skips or reverses"),
        (load("x_ptr + pid * B - r"), "skips or reverses"),
        (load("x_ptr + pid * B + tl.arange(16, 144)"), "starting at 16"),
        (
            one_d("    x = tl.load(x_ptr + offs) + tl.load(x_ptr + r)\n"),
            "two different blocks",
        ),
        (
            one_d("    p = x_ptr + offs\n    if pid > 2:\n        p = x_ptr + r\n    x = tl.load(p)\n"),
            "runtime `if`",
        ),
        (
            one_d("    p = x_ptr + offs\n    k = 0\n    while k < 3:\n        x = x + tl.load(p)\n        p = p + B\n        k = k + 1\n"),
            "`while` loop",
        ),
        (
            one_d("    d = 0\n    for i in range(0, n, B):\n        x = x + tl.load(x_ptr + (d + r))\n        d = d + 64\n"),
            "`64` per iteration",
        ),
        (
            one_d("    p = x_ptr + r\n    for i in range(0, n, B):\n        x = x + tl.load(p)\n        p = p + B\n    x = x + tl.load(p)\n"),
            "left over from a loop",
        ),
        (edited(matmul, "range(0, K", "range(128, K"), "`128`"),
        (
            edited(matmul, "K, BLOCK_K)", "K, 64)"),
            "`64` per iteration",
        ),
        (
            edited(block_ptr, offset, "offsets=(pid_m * 7, 0)"),
            "whole number",
        ),
        (
            edited(block_ptr, offset, "offsets=(pid_m * BLOCK_M + 5, 0)"),
            "whole number",
        ),
        (
            edited(block_ptr, offset, "offsets=(pid_m * pid_m, 0)"),
            "offset is non-affine",
        ),
        (
            edited(block_ptr, offset, "offsets=(M, 0)"),
            "whole number",
        ),
        (
            edited(block_ptr, "tl.advance(a_bp, (0, BLOCK_K))", "tl.advance(a_bp, (0, 7))"),
            "whole number",
        ),
        (
            edited(block_ptr, "base=a_ptr", "base=a_ptr + 5"),
            "not a plain device pointer",
        ),
        (
            edited(block_ptr, "strides=(stride_am,", "strides=(1,"),
            "not row-major",
        ),
    ] {
        let err = tiling_of(&src).unwrap_err();
        assert!(err.contains(why), "expected `{why}` in: {err}\n{src}");
    }
}

/// A loop may count blocks instead of elements: only how far the pointer moves matters.
#[test]
fn slices_by_iteration_rather_than_by_induction_variable() {
    let src = include_str!("../examples/12_flash_attention.py");
    let counted = src.replace("range(0, N_CTX, BLOCK_N)", "range(0, N_CTX // BLOCK_N)");
    assert_ne!(src, counted);
    for src in [src, &counted] {
        let k = &parse_triton_module(src, "k.py").unwrap().kernels[0];
        let rec = recover_block_specs(k).unwrap();
        let audit = audit_tpu_constraints(k, &rec, TpuTarget::V6e, &HashMap::new()).unwrap();
        let py = emit_pallas_module(k, &rec, &audit);
        assert!(py.contains(" * BLOCK_N, BLOCK_N)"), "{py}");
        assert!(py.contains("k_ptr_ref.at[pl.ds(_iter_"), "{py}");
    }
}
