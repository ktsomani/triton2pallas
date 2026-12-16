"""Dump the TTIR that a real Triton install generates for the kernels in examples/*.py.

Needs Linux with `pip install triton`; no GPU and no PyTorch. Usage:
    python tests/dump_ttir.py examples out_dir
"""
import importlib.util
import inspect
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend

try:
    from triton._C.libtriton import ir
except ImportError:
    from triton._C.libtriton.triton import ir


def dump(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = next(v for v in vars(module).values() if isinstance(v, triton.runtime.JITFunction))

    signature, constants = {}, {}
    for name, param in inspect.signature(fn.fn).parameters.items():
        if param.default is not inspect.Parameter.empty:
            signature[name] = "constexpr"
            constants[name] = param.default
        elif name.endswith("_ptr"):
            signature[name] = "*i32" if name == "idx_ptr" else "*fp32"
        else:
            signature[name] = "fp32" if name == "eps" else "i32"

    source = ASTSource(fn=fn, signature=signature, constexprs=constants)
    backend = make_backend(GPUTarget("cuda", 80, 32))
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    codegen_fns = backend.get_codegen_implementation(options)
    ttir = source.make_ir(backend.target, options, codegen_fns, backend.get_module_map(), context)
    # Triton's own `ttir` stage inlines helpers and canonicalizes, as in a TRITON_KERNEL_DUMP file.
    stages = {}
    backend.add_stages(stages, options, source.language)
    return stages["ttir"](ttir, {})


def main():
    examples, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    print("triton", triton.__version__)
    for path in sorted(examples.glob("*.py")):
        try:
            text = str(dump(path))
        except Exception as e:  # e.g. an API this Triton release removed
            print(f"SKIPPED {path.stem}: {str(e).strip().splitlines()[-1]}")
            continue
        (out / f"{path.stem}.ttir").write_text(text)
        print("dumped", path.stem)


if __name__ == "__main__":
    main()
