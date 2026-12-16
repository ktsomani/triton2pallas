"""Compile each examples/ttir kernel and its Python twin, then compare their outputs on CPU.

Usage: python tests/ttir_parity.py path/to/triton2pallas
"""
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

MATMUL = [(256, 384), (384, 512)]

# TTIR file stem -> input shapes
CASES = {
    "01_vector_add": [(1000,)] * 2,
    "02_fused_rmsnorm": [(1024,), (128,)],
    "03_fused_swiglu": [(1024,)] * 2,
    "04_rope": [(1024,)] * 4,
    "05_blocked_matmul": MATMUL,
    "06_fused_softmax": [(1024,)],
    "07_gelu_tanh": [(1024,)],
    "08_layernorm_mixed_precision": [(1024,), (128,), (128,)],
    "09_scev_pointer_matmul": MATMUL,
    "11_liger_rmsnorm_constexpr": [(20, 128), (128,)],  # not a multiple of 8 rows
    "12_flash_attention": [(256, 128)] * 3,
    "13_tensor_descriptor_matmul": MATMUL,
    "14_masked_gather": [(300,), (1000,), (1000,)],
}
# Inputs that hold indices into another input: {position: table size}
INDEX_INPUTS = {"14_masked_gather": {1: 300}}
# Kernels the Python frontend cannot compile are compared with one that computes the same thing.
TWINS = {"13_tensor_descriptor_matmul": "09_scev_pointer_matmul"}


def load(compiler, path):
    cmd = [compiler, "compile", str(path)]
    source = subprocess.run(cmd, check=True, capture_output=True, encoding="utf-8").stdout
    module = {"__name__": path.stem}
    exec(compile(source, str(path), "exec"), module)
    return next(f for name, f in module.items() if name.endswith("_kernel"))


def make_inputs(stem, shapes):
    indices = INDEX_INPUTS.get(stem, {})
    keys = jax.random.split(jax.random.PRNGKey(7), len(shapes))
    return [
        jax.random.randint(k, s, 0, indices[i]) if i in indices else jax.random.normal(k, s)
        for i, (k, s) in enumerate(zip(keys, shapes))
    ]


def main():
    compiler = str(Path(sys.argv[1]).resolve())
    files = {p.stem for p in (EXAMPLES / "ttir").glob("*.ttir")}
    assert files == set(CASES), f"no parity case for {files ^ set(CASES)}"
    for stem, shapes in CASES.items():
        inputs = make_inputs(stem, shapes)
        from_ttir = load(compiler, EXAMPLES / "ttir" / f"{stem}.ttir")
        from_py = load(compiler, EXAMPLES / f"{TWINS.get(stem, stem)}.py")
        a = np.asarray(from_ttir(*inputs, interpret=True))
        b = np.asarray(from_py(*inputs, interpret=True))
        assert a.shape == b.shape and np.abs(b).max() > 0
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=stem)
        if stem == "14_masked_gather":
            x, idx, scale = map(np.asarray, inputs)
            np.testing.assert_allclose(a, x[idx] * scale, rtol=1e-6)
        print(f"[{stem}] parity OK | max diff {np.abs(a - b).max():.1e}")


if __name__ == "__main__":
    main()
