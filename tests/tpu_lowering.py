"""Check that JAX accepts every example kernel for TPU, without needing a TPU.

CPU verification runs Pallas with interpret=True, which skips TPU-only rules such as tile alignment
and memory spaces. This lowers each kernel to Mosaic instead. It does not run the TPU's own
compiler, so passing here does not prove that a kernel compiles or is correct on hardware.

Usage: python tests/tpu_lowering.py path/to/triton2pallas
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from jax._src.pallas.mosaic import tpu_info

from ttir_parity import CASES, EXAMPLES, MATMUL, load

SHAPES = {**CASES, "10_block_ptr_matmul": MATMUL}
DEVICES = ["TPU v5 lite", "TPU v5p", "TPU v6 lite"]


def main():
    compiler = str(Path(sys.argv[1]).resolve())
    # Lowering asks for the attached chip. These are private JAX hooks, so CI pins the JAX version.
    tpu_info.get_num_device_cores = lambda: 1
    failures = 0
    paths = sorted(EXAMPLES.glob("*.py")) + sorted((EXAMPLES / "ttir").glob("*.ttir"))
    for path in paths:
        kernel = load(compiler, path)
        args = [jnp.ones(shape, jnp.float32) for shape in SHAPES[path.stem]]
        for device in DEVICES:
            tpu_info.get_device_kind = lambda device=device: device
            jax.clear_caches()
            try:
                traced = jax.jit(lambda *a: kernel(*a, interpret=False)).trace(*args)
                text = traced.lower(lowering_platforms=("tpu",)).as_text()
                assert "tpu_custom_call" in text, "no TPU kernel was emitted"
            except Exception as e:
                failures += 1
                print(f"[{path.name}] REJECTED for {device}: {type(e).__name__}: {str(e).strip()[:400]}")
                break
        else:
            print(f"[{path.name}] accepted for {len(DEVICES)} TPU generations")
    if failures:
        raise SystemExit(f"{failures} of {len(paths)} kernels rejected")


if __name__ == "__main__":
    main()
