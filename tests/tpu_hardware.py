"""Run every example kernel on a real TPU, check its results, and time it against plain JAX.

    python tests/tpu_hardware.py path/to/triton2pallas              # on a TPU machine
    python tests/tpu_hardware.py path/to/triton2pallas --interpret  # CPU dry run, no timings

References are written by hand below and evaluated in float64 NumPy, so they share no code with the
compiler. TPUs multiply float32 matrices at reduced precision by default, so results are checked at
full precision, where every kernel must be accurate. Timings use the default precision.
"""
import argparse
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from ttir_parity import CASES, EXAMPLES, MATMUL, load, make_inputs

N = 1 << 20
BIG_MATMUL = [(1024, 1024), (1024, 1024)]
# Larger inputs for timing. Every dimension is a multiple of the block size.
BENCH = {
    "01_vector_add": [(N,)] * 2,
    "02_fused_rmsnorm": [(N,), (128,)],
    "03_fused_swiglu": [(N,)] * 2,
    "04_rope": [(N,)] * 4,
    "05_blocked_matmul": BIG_MATMUL,
    "06_fused_softmax": [(N,)],
    "07_gelu_tanh": [(N,)],
    "08_layernorm_mixed_precision": [(N,), (128,), (128,)],
    "09_scev_pointer_matmul": BIG_MATMUL,
    "10_block_ptr_matmul": BIG_MATMUL,
    "11_liger_rmsnorm_constexpr": [(N // 128, 128), (128,)],
    "12_flash_attention": [(2048, 128)] * 3,
    "13_tensor_descriptor_matmul": BIG_MATMUL,
    "14_masked_gather": [(300,), (N,), (N,)],
}
EPS = 1e-5


def blocks(x):
    return x.reshape(-1, 128)


def rms_norm(xp, x, w):
    return x / xp.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def layer_norm(xp, x, w, b):
    rounded = blocks(x.astype(ml_dtypes.bfloat16).astype(x.dtype))
    diff = rounded - rounded.mean(-1, keepdims=True)
    return (diff / xp.sqrt((diff * diff).mean(-1, keepdims=True) + EPS) * w + b).reshape(-1)


def softmax(xp, x):
    e = xp.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def gelu_tanh(xp, x):
    return 0.5 * x * (1.0 + xp.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def matmul(xp, a, b):
    return a @ b


# `xp` is numpy for the float64 reference and jax.numpy for the timed baseline.
REFERENCES = {
    "01": lambda xp, x, y: x + y,
    "02": lambda xp, x, w: rms_norm(xp, blocks(x), w).reshape(-1),
    "03": lambda xp, g, u: g / (1.0 + xp.exp(-g)) * u,
    "04": lambda xp, e, o, c, s: (e * c - o * s, e * s + o * c),
    "05": matmul,
    "06": lambda xp, x: softmax(xp, blocks(x)).reshape(-1),
    "07": gelu_tanh,
    "08": layer_norm,
    "09": matmul,
    "10": matmul,
    "11": rms_norm,
    "12": lambda xp, q, k, v: softmax(xp, q @ k.T) @ v,
    "13": matmul,
    "14": lambda xp, x, idx, scale: x[idx] * scale,
}
TOLERANCE = 1e-4


def rel_error(got, want):
    """Largest absolute error, relative to the largest reference value."""
    got, want = jax.tree.leaves(got), jax.tree.leaves(want)
    assert len(got) == len(want), f"expected {len(want)} outputs, got {len(got)}"
    worst = 0.0
    for g, w in zip(got, want):
        g = np.asarray(g, np.float64)
        assert g.shape == w.shape, f"expected shape {w.shape}, got {g.shape}"
        assert np.isfinite(g).all(), "output contains NaN or infinity"
        worst = max(worst, float(np.abs(g - w).max() / np.abs(w).max()))
    return worst


def median_ms(fn, args, runs=30):
    jax.block_until_ready(fn(*args))  # compile
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def check(compiler, path, interpret):
    stem, number = path.stem, path.stem[:2]
    kernel = load(compiler, path)
    run = jax.jit(lambda *a: kernel(*a, interpret=interpret))
    plain = jax.jit(lambda *a: REFERENCES[number](jnp, *a))

    def errors(shapes):
        args = make_inputs(stem, shapes)
        exact = [np.asarray(a, np.float64 if a.dtype == jnp.float32 else None) for a in args]
        want = REFERENCES[number](np, *exact)
        with jax.default_matmul_precision("highest"):
            out, baseline = run(*args), plain(*args)
        if not interpret:
            platforms = {d.platform for leaf in jax.tree.leaves(out) for d in leaf.devices()}
            assert platforms == {"tpu"}, f"ran on {platforms}"
        ours = rel_error(out, want)
        assert ours < TOLERANCE, f"relative error {ours:.1e} exceeds {TOLERANCE:.0e} for {shapes}"
        return args, ours, rel_error(baseline, want)

    # Small shapes include lengths that need padding; large ones use several programs.
    _, ours, baseline = errors(CASES.get(stem, MATMUL))
    args, big_ours, big_baseline = errors(BENCH[stem])
    ours, baseline = max(ours, big_ours), max(baseline, big_baseline)
    if interpret:
        return f"PASS  err {ours:.1e} (plain JAX {baseline:.1e})"
    ours_ms, plain_ms = median_ms(run, args), median_ms(plain, args)
    return (
        f"PASS  err {ours:.1e} (plain JAX {baseline:.1e})  "
        f"{ours_ms:8.3f} ms vs {plain_ms:8.3f} ms  {plain_ms / ours_ms:5.2f}x plain JAX speed"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("--interpret", action="store_true", help="dry run on CPU")
    opts = parser.parse_args()

    device = jax.devices()[0]
    print(f"JAX {jax.__version__} | {device.device_kind} | {device.platform}", flush=True)
    if not opts.interpret and device.platform != "tpu":
        raise SystemExit("No TPU found. In Colab: Runtime > Change runtime type > v5e-1 TPU.")

    compiler = str(Path(opts.compiler).resolve())
    paths = sorted(EXAMPLES.glob("*.py")) + sorted((EXAMPLES / "ttir").glob("*.ttir"))
    failed = 0
    for path in paths:
        try:
            result = check(compiler, path, opts.interpret)
        except Exception as e:
            failed += 1
            result = f"FAIL  {type(e).__name__}: {' '.join(str(e).split())[:600]}"
        print(f"{path.name:36} {result}", flush=True)
    print(f"{len(paths) - failed} of {len(paths)} kernels passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
