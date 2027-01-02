# Running LLVM and MLIR

Use one resolved installation for a related group of stages. Resolution checks the major version of each requested binary. A directory selects exact unversioned tools under that path. Otherwise a requested major prefers version-suffixed executables on PATH. A mapping of logical tool names to absolute paths selects individual binaries.

```python
from llvm_irbridge import GVN, LLVM, MLIR, Toolchain

chain = Toolchain.resolve(["mlir-opt", "mlir-translate", "opt"], major=22)
tidy = MLIR.module("canonicalize", "cse")
module = chain.read("func.func @f() { return }", tidy)
lower = MLIR.module("convert-func-to-llvm")
scalar = LLVM.function(GVN.scalar_only())
text = chain.stream([lower, ("mlir-translate", "--mlir-to-llvmir"), ("opt", "-S", scalar)], "func.func @f() { return }")
```

A toolchain and [pipelines](passes.md) are the whole interface. `chain.read(text, pipeline)` verifies MLIR, runs the pipeline and returns [the module](ir.md). `unregistered=True` admits operations of unknown dialects. `chain.stream(stages, text)` pipes text through stages in one shell. A stage is a pipeline, or a tool name followed by its arguments, any of which can be a pipeline. `chain.run(tool, args, text)` runs one tool and returns the completed process with `elapsed_ns`.

The reader runs the pipeline of `read` in its own process, which stays up between calls. `mlir-opt` runs it instead when the toolchain loads plugins and while calls are [recorded or substituted](passes.md#recording-and-replay), so every stage is then a process of its own. Both give the same module.

Pass a command prefix such as `("docker", "run", "--rm", "-i", "--network=none", image)` to resolve inside a container. Use an image digest for reproducible runs. No host paths are mounted implicitly. A prefix selects commands inside the image.

Below the toolchain, `execute(argv, data, timeout=120, cwd=None)` runs an individual process that is not a compiler tool. Input and output can be text or bytes. Nonzero exits raise `subprocess.CalledProcessError` with both streams. `pipeline(stages)` constructs a quoted bash command with pipefail for streaming stages. `split_input(argv, modules)` batches independent modules and returns the ordered results and total execution time in nanoseconds. `lower_c(paths, flags)` compiles one or more C files to textual LLVM IR using Clang and llvm-link.

## The reader

`irbridge-read` holds MLIR's parser. Build it once per LLVM installation with a C++17 compiler and LLVM's `llvm-N-dev` and `libmlir-N-dev` packages:

```sh
script=$(python -c 'from llvm_irbridge.reader import BUILD; print(BUILD)')
LLVM_CONFIG=llvm-config-22 sh "$script" /usr/local/bin/irbridge-read
```

It is found on PATH, or at the path in `IRBRIDGE_READ`. Each Python process starts one on first use and keeps it for later requests. `ir.parse(text, prefix=...)` runs it under a command prefix, such as a container's.

## Native clients

```sh
irbridge resolve --major 22 --tool mlir-opt --plugin /opt/dialect.so > toolchain.json
irbridge run --major 22 --plugin-env MY_DIALECT -- mlir-opt --canonicalize program.mlir
```

A plugin must expose both dialect and pass registration. Resolution checks registration with an empty module. Only use trusted binaries, plugins and manifests. The CLI forwards native streams and exit status.

The schema 1 JSON object contains the major, tools keyed by logical name, numeric version strings, invocation prefix, plugins, mlir_args and a fingerprint. Local manifests include SHA-256 file digests. Build and consume the manifest at the same installation paths. Call `Toolchain.from_manifest(record)` to detect changed local binaries or plugins without rerunning resolution. The fingerprint identifies the recorded inputs, excluding shared libraries, environment and pass choices. It does not authenticate the manifest.

Run project-specific fixture pipelines before switching a tool or plugin. A successful version or plugin check alone cannot verify the semantics of a compiler transformation.
