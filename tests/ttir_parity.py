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
    "11_liger_rmsnorm_constexpr": [(16, 128), (128,)],
    "12_flash_attention": [(256, 128)] * 3,
    "13_tensor_descriptor_matmul": MATMUL,
}
# Kernels the Python frontend cannot compile are compared with one that computes the same thing.
TWINS = {"13_tensor_descriptor_matmul": "09_scev_pointer_matmul"}


def load(compiler, path, flags):
    cmd = [compiler, "compile", str(path), *flags]
    source = subprocess.run(cmd, check=True, capture_output=True, encoding="utf-8").stdout
    module = {"__name__": path.stem}
    exec(compile(source, str(path), "exec"), module)
    return next(f for name, f in module.items() if name.endswith("_kernel"))


def main():
    compiler = str(Path(sys.argv[1]).resolve())
    files = {p.stem for p in (EXAMPLES / "ttir").glob("*.ttir")}
    assert files == set(CASES), f"no parity case for {files ^ set(CASES)}"
    for stem, shapes in CASES.items():
        keys = jax.random.split(jax.random.PRNGKey(7), len(shapes))
        inputs = [jax.random.normal(k, s) for k, s in zip(keys, shapes)]
        for flags in ([], ["--retile"]) if stem.startswith("11") else ([],):
            from_ttir = load(compiler, EXAMPLES / "ttir" / f"{stem}.ttir", flags)
            from_py = load(compiler, EXAMPLES / f"{TWINS.get(stem, stem)}.py", flags)
            a = np.asarray(from_ttir(*inputs, interpret=True))
            b = np.asarray(from_py(*inputs, interpret=True))
            assert a.shape == b.shape and np.abs(b).max() > 0
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=stem)
            print(f"[{stem}{' --retile' if flags else ''}] parity OK | max diff {np.abs(a - b).max():.1e}")


if __name__ == "__main__":
    main()
