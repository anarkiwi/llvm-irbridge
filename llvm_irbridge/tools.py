"""Resolve a compiler installation once and keep compiler processes isolated."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import takewhile
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .reader import READER
from .record import execute, invoke, pipeline, watched
from .record import stream as _stream

__all__ = [
    "Toolchain",
    "execute",
    "pipeline",
    "gvn",
    "PRINT",
    "split_input",
    "pass_pipeline",
    "lower_c",
]

ALLOW = "--allow-unregistered-dialect"
PRINT = (
    "--mlir-print-op-generic",
    "--mlir-print-debuginfo",
    "--mlir-print-local-scope",
    "--mlir-print-elementsattrs-with-hex-if-larger=-1",
)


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
    return (
        "gvn<"
        + ";".join(
            name if enabled else "no-" + name for name, enabled in options if enabled is not None
        )
        + ">"
    )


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
    words = banner.split()
    for name, label, version in zip(words, words[1:], words[2:]):
        if name.lower() in ("llvm", "clang", "mlir", "lld") and label.lower() == "version":
            numbers = list(takewhile(str.isdecimal, _digits(version).split(".")))
            if numbers:
                return ".".join(numbers)
    raise ValueError(f"cannot identify {argv[-1]} from {banner!r}")


def _digits(text):
    """The leading digits and points."""
    return "".join(takewhile(lambda c: c.isdecimal() or c == ".", text))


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
        cmd = self.command(tool, *args)
        return invoke(self.prefix, cmd[len(self.prefix) :], data, **options)

    def _expand(self, args):
        for arg in args:
            if isinstance(arg, (str, os.PathLike)):
                yield arg
            else:
                yield from arg.arguments(self.major)

    def stream(self, stages, data="", **options):
        """Pipe data through stages, each a pipeline or a tool name with its arguments.

        A pipeline among the arguments of a stage stands for its own arguments.
        """
        commands = []
        for stage in stages:
            tool, *args = (stage.tool, stage) if hasattr(stage, "arguments") else stage
            commands.append(self.command(tool, *self._expand(args))[len(self.prefix) :])
        return _stream(self.prefix, commands, data, **options)

    @property
    def _reading(self):
        """The prefix of the reader: none when one is named or installed here."""
        local = os.environ.get("IRBRIDGE_READ") or shutil.which(READER)
        return () if local else self.prefix

    def read(self, text, passes=(), *, unregistered=False, op_type=None, **options):
        """Verify MLIR, run an optional pipeline and read the module it leaves.

        The reader runs a pipeline itself. ``mlir-opt`` runs it when plugins are
        loaded, when calls are recorded or substituted, and for verbatim flags
        as ``passes`` or the process ``options`` of :meth:`run`.
        """
        from . import ir  # pylint: disable=import-outside-toplevel

        flags = not hasattr(passes, "arguments")
        if not flags and passes.tool != "mlir-opt":
            raise ValueError("expected an MLIR pipeline")
        kind = op_type or ir.Op
        if not (flags and passes or options or self.plugins or watched()):
            return ir.parse(
                text,
                op_type=kind,
                prefix=self._reading,
                module=True,
                unregistered=unregistered,
                pipeline=None if flags else passes.render(self.major),
            )
        args = [*self._expand(passes if flags else [passes])]
        args += [*([ALLOW] if unregistered else ()), *PRINT]
        result = self.run("mlir-opt", args, text, **options)
        return ir.parse(result.stdout, op_type=kind, prefix=self._reading)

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
