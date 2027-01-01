# Pass management

Use the compiler's pass managers to check ordering, nesting, dialects and options.

```python
from llvm_irbridge import GVN, LLVM, MLIR, Pass, Toolchain, record, replay

tools = Toolchain.resolve(["mlir-opt", "opt"], major=22)
simplify = MLIR.module(MLIR.function(Pass("canonicalize", max_iterations=3), "cse"))
memory = LLVM.function(Pass("early-cse", memssa=True), GVN(scalar_pre=False))
simplify.validate(tools, "func.func @f() { return }")
memory.validate(tools)
print(memory.flag(tools.major), memory.fingerprint(tools))

with record("capture", native=True):
    result = simplify.run(tools, "func.func @f() { return }")
assert replay("capture/0").stdout == result.stdout
```

Use `MLIR.nest("func.func", *steps)` or `LLVM.nest("loop", *steps)` for explicit nesting. Strings are verbatim native steps. Keep options in declaration order. Pass translates underscores in option names to hyphens. MLIR renders booleans as true or false. LLVM uses a flag or its no- form. Use verbatim steps for other option grammars. For flat MLIR command-line passes, `MLIR.module("canonicalize", "cse").flags()` preserves implicit nesting. Validate with representative inputs before changing a production pipeline. A minimal probe checks registration and syntax only.

`irbridge inventory --major 22 --tool opt --tool mlir-opt` lists the compiler's registered passes and named pipelines by section. In Python, compare `inventory(chain, tool)` sets across installations. A fingerprint includes the toolchain manifest and the rendered pipeline. Store additional invocation arguments, inputs and environment separately.

## Recording and replay

`record(directory)` captures calls to `Toolchain.run`, `invoke(prefix, argv, data)` and `stream(prefix, stages, data)` within the current context. Each numbered directory stores input, command.json, stdout, stderr and result.json with status and wall time in nanoseconds. Choose a fresh directory. A recording materializes each pipe boundary. Normal execution streams the pipe in one shell. Enabling native reports adds timing and IR dumps to mlir-opt and opt diagnostics. Use `flags={"helper": ("--trace",)}` to opt a custom executable into tracing.

Only record self-contained stdin/stdout commands. Use a trusted directory with restricted access. Captures contain complete IR and command arguments. Replaying a trusted stage executes the saved command without extra tracing flags. The executable, environment and any files it references must still be available. `replay(path, prefix=...)` can select another invocation prefix.
