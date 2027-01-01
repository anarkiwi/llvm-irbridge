# Running LLVM and MLIR

Use one resolved installation for a related group of stages. Resolution checks the major version of each requested binary. A directory selects exact unversioned tools under that path. Otherwise a requested major prefers version-suffixed executables on PATH. A mapping of logical tool names to absolute paths selects individual binaries.

```python
from llvm_irbridge import Toolchain, gvn, pass_pipeline

chain = Toolchain.resolve(["mlir-opt", "opt"], major=22)
passes = pass_pipeline(["canonicalize", "cse"])
module = chain.read("func.func @f() { return }", passes=["--pass-pipeline=" + passes])
options = gvn(chain.major, scalar_pre=False, load_pre=False, memdep=False)
result = chain.run("opt", ["-S", "-passes=" + options], "define void @f() { ret void }")
print(result.elapsed_ns, result.stdout)
```

Pass a command prefix such as `("docker", "run", "--rm", "-i", "--network=none", image)` to resolve inside a container. Use an image digest for reproducible runs. No host paths are mounted implicitly. A prefix selects commands inside the image.

Use `execute(argv, data, timeout=120, cwd=None)` to run an individual process. Input and output can be text or bytes. Nonzero exits raise `subprocess.CalledProcessError` with both streams. `pipeline(stages)` constructs a quoted bash command with pipefail for streaming stages. `split_input(argv, modules)` batches independent modules and returns the ordered results and total execution time in nanoseconds. `lower_c(paths, flags)` compiles one or more C files to textual LLVM IR using Clang and llvm-link.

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
