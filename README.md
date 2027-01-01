# llvm-irbridge

Inspect and rewrite generic MLIR, follow SSA and control-flow edges, and run LLVM and MLIR tools from Python or the command line. Requires Linux and Python 3.12+. Install the compiler tools used by your pipeline separately. Reading IR needs `irbridge-read`, a small program [built against your LLVM](docs/toolchains.md#the-reader).

```sh
python -m pip install llvm-irbridge
sh "$(python -c 'from llvm_irbridge.reader import BUILD; print(BUILD)')" ~/.local/bin/irbridge-read
irbridge resolve --major 22 --tool mlir-opt --tool mlir-translate --tool opt
irbridge run --major 22 -- mlir-opt --canonicalize input.mlir
```

```python
from llvm_irbridge import Toolchain, ir

tools = Toolchain.resolve(["mlir-opt"])
module = tools.read("func.func @f() { return }")
print(ir.generic(module))
```

[Pass management](docs/passes.md) · [IR operations and SSA](docs/ir.md) · [Toolchains and compatibility](docs/toolchains.md)
