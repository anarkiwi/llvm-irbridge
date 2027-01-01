"""Resolve a compiler installation once and keep compiler processes isolated."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

PRINT = (
    "--mlir-print-op-generic",
    "--mlir-print-debuginfo",
    "--mlir-print-local-scope",
    "--mlir-print-elementsattrs-with-hex-if-larger=-1",
)


def execute(argv, data="", *, timeout=120, cwd=None):
    """Run one stage, preserving binary input, diagnostics and elapsed time."""
    start = perf_counter_ns()
    result = subprocess.run(
        argv,
        input=data,
        text=isinstance(data, str),
        capture_output=True,
        timeout=timeout,
        cwd=cwd,
        check=False,
    )
    result.elapsed_ns = perf_counter_ns() - start
    result.check_returncode()
    return result


def pipeline(stages):
    """A streaming pipeline for a single invocation, including inside a container."""
    return ["bash", "-o", "pipefail", "-c", " | ".join(map(shlex.join, stages))]


def split_input(argv, modules, *, timeout=120):
    """Run independent MLIR modules in one process and preserve their order."""
    marker = "// -----"
    inputs = list(modules)
    if not inputs:
        return [], 0
    if any(marker in text for text in inputs):
        raise ValueError("embedded MLIR split marker")
    result = execute(
        [*argv, "--split-input-file"], f"\n{marker}\n".join(inputs) + "\n", timeout=timeout
    )
    outputs = result.stdout.split(marker)
    if len(outputs) != len(inputs):
        raise ValueError("unexpected number of MLIR modules")
    return [text.strip() for text in outputs], result.elapsed_ns


def gvn(major, *, scalar_pre=True, load_pre=True, memdep=True):
    """LLVM GVN pipeline spelling for explicit optimization choices."""
    if major not in (19, 20, 21, 22, 23):
        raise ValueError(f"unsupported GVN options for LLVM {major}")
    options = (
        ("scalar-pre" if major >= 23 else "pre", scalar_pre),
        ("load-pre", load_pre),
        ("memdep", memdep),
    )
    return "gvn<" + ";".join(name if enabled else "no-" + name for name, enabled in options) + ">"


def _executable(name, major, directory):
    if directory is not None:
        if Path(name).name != name:
            raise ValueError("choose an installation directory or an explicit path")
        name = str(Path(directory).absolute() / name)
    for candidate in ([f"{name}-{major}", name] if major and "/" not in name else [name]):
        if path := shutil.which(candidate):
            return os.path.abspath(path)
    raise FileNotFoundError(name)


def _version(argv):
    banner = execute([*argv, "--version"]).stdout.strip()
    match = re.search(r"(?:LLVM|clang|MLIR|LLD) version (\d+(?:\.\d+)*)", banner, re.I)
    if not match:
        raise ValueError(f"cannot identify {argv[-1]} from {banner!r}")
    return match[1]


def _digest(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Toolchain:
    """Resolved tool names, versions and optional MLIR dialect/pass plugins."""

    tools: dict
    versions: dict
    major: int
    prefix: tuple = ()
    plugins: tuple = ()

    @classmethod
    def resolve(cls, tools, *, major=None, directory=None, prefix=(), plugins=()):
        """Accept logical names or a mapping of logical names to explicit commands."""
        if prefix and directory is not None:
            raise ValueError("choose a prefix or an installation directory")
        commands = dict(tools) if isinstance(tools, Mapping) else {key: key for key in tools}
        if not commands:
            raise ValueError("no tools requested")
        paths, versions = {}, {}
        for key, name in commands.items():
            path = str(name) if prefix else _executable(os.fspath(name), major, directory)
            version = _version([*prefix, path])
            found = int(version.partition(".")[0])
            if major is None:
                major = found
            if found != major:
                raise ValueError(f"{path} reports LLVM {version}, expected major {major}")
            paths[key], versions[key] = path, version
        libraries = tuple(str(p) if prefix else str(Path(p).resolve(strict=True)) for p in plugins)
        result = cls(paths, versions, major, tuple(prefix), libraries)
        if libraries and "mlir-opt" not in paths:
            raise ValueError("plugins require mlir-opt")
        if libraries:
            probe = result.run("mlir-opt", (), "module {}")
            if probe.stderr:
                raise ValueError(probe.stderr.strip())
        return result

    @property
    def mlir_args(self):
        """Flags to register both dialects and passes from each supplied plugin."""
        return [f"--load-{kind}-plugin={p}" for p in self.plugins for kind in ("dialect", "pass")]

    def command(self, tool, *args):
        return [
            *self.prefix,
            self.tools[tool],
            *(self.mlir_args if tool == "mlir-opt" else ()),
            *args,
        ]

    def run(self, tool, args=(), data="", **options):
        return execute(self.command(tool, *args), data, **options)

    def read(self, text, *, passes=(), op_type=None, **options):
        """Run verification and optional passes, then read verified generic assembly."""
        from . import ir  # pylint: disable=import-outside-toplevel

        result = self.run("mlir-opt", [*passes, *PRINT], text, **options)
        return ir.parse(result.stdout, op_type=op_type or ir.Op)

    def manifest(self):
        """A JSON-compatible identifier for a resolved toolchain and its plugins."""
        record = {
            "schema": 1,
            "major": self.major,
            "tools": self.tools.copy(),
            "versions": self.versions.copy(),
            "prefix": list(self.prefix),
            "plugins": list(self.plugins),
            "mlir_args": self.mlir_args,
        }
        if not self.prefix:
            record["sha256"] = {p: _digest(p) for p in (*self.tools.values(), *self.plugins)}
        record["fingerprint"] = sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        return record

    @classmethod
    def from_manifest(cls, record):
        """Check a trusted local manifest against disk before using a saved toolchain."""
        if record.get("schema") != 1 or record.get("prefix"):
            raise ValueError("expected a local schema 1 toolchain")
        chain = cls(
            dict(record["tools"]),
            dict(record["versions"]),
            record["major"],
            plugins=tuple(record["plugins"]),
        )
        if chain.manifest() != record:
            raise ValueError("toolchain manifest mismatch")
        return chain


def pass_pipeline(steps, anchor="builtin.module"):
    """Build a nested MLIR pipeline from pass specifications."""
    if isinstance(steps, str):
        raise TypeError("expected a sequence of pass specifications")
    return f"{anchor}({','.join(steps)})"


def lower_c(paths, flags=(), *, clang="clang", linker="llvm-link", timeout=120):
    """Compile C translation units to textual LLVM IR in link order."""
    sources = [Path(p).absolute() for p in paths]
    if not sources:
        raise ValueError("no C sources")
    if len(sources) == 1:
        return execute(
            [clang, *flags, "-S", "-emit-llvm", "-o", "-", str(sources[0])], timeout=timeout
        ).stdout
    with TemporaryDirectory() as tmp:
        bitcode = []
        for i, source in enumerate(sources):
            dest = str(Path(tmp) / f"{i}.bc")
            execute([clang, *flags, "-c", "-emit-llvm", str(source), "-o", dest], timeout=timeout)
            bitcode.append(dest)
        return execute([linker, "-S", *bitcode], timeout=timeout).stdout
