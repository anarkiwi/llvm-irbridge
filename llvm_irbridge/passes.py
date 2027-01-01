"""Structural pass pipelines. The installed pass manager validates the rendered syntax."""

from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import takewhile

from .tools import gvn


def _value(value):
    return str(value).lower() if isinstance(value, bool) else str(value)


@dataclass(frozen=True, init=False)
class Pass:
    """One pass with native options. Use a string for verbatim compiler syntax."""

    name: str
    options: tuple

    def __init__(self, name, **options):
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self, "options", tuple((k.replace("_", "-"), v) for k, v in options.items())
        )

    def render(self, tool="mlir-opt", _major=None):
        if not self.options:
            return self.name
        if tool == "mlir-opt":
            opts = " ".join(f"{k}={_value(v)}" for k, v in self.options)
            return f"{self.name}{{{opts}}}"
        opts = ";".join(
            (k if v else "no-" + k) if isinstance(v, bool) else f"{k}={v}" for k, v in self.options
        )
        return f"{self.name}<{opts}>"


@dataclass(frozen=True)
class GVN:
    scalar_pre: bool = True
    load_pre: bool = True
    memdep: bool | None = True

    @classmethod
    def scalar_only(cls):
        """Disable PRE and both sources of load forwarding."""
        return cls(scalar_pre=False, load_pre=False, memdep=None)

    def render(self, tool, major, *, options=None):
        if tool != "opt" or major is None:
            raise ValueError("GVN requires an LLVM major and opt pipeline")
        memdep = self.memdep
        if memdep is None:
            if major < 23:
                memdep = False
            else:
                # LLVM 23's textual options select mutually exclusive memory backends.
                if options is None:
                    raise ValueError("scalar GVN needs process options, use compile()")
                options.extend(("-enable-gvn-memdep=false", "-enable-gvn-memoryssa=false"))
        return gvn(major, scalar_pre=self.scalar_pre, load_pre=self.load_pre, memdep=memdep)


@dataclass(frozen=True)
class Pipeline:
    """An ordered pass manager, optionally nested at an operation or IR unit."""

    tool: str
    anchor: str
    steps: tuple

    def compile(self, major):
        """Return native pipeline text and the process options it also requires."""
        options = []
        text = self.render(major, options=options)
        return text, tuple(dict.fromkeys(options))

    def render(self, major=None, *, options=None):
        def step(item):
            if isinstance(item, str):
                return item
            if isinstance(item, Pipeline):
                if item.tool != self.tool:
                    raise ValueError("cannot nest different pass managers")
                return item.render(major, options=options)
            if isinstance(item, GVN):
                return item.render(self.tool, major, options=options)
            return item.render(self.tool, major)

        body = ",".join(map(step, self.steps))
        return f"{self.anchor}({body})" if self.anchor else body

    def flags(self):
        """Flat MLIR pass options, retaining the native implicit nesting rules."""
        if (
            self.tool != "mlir-opt"
            or self.anchor != "builtin.module"
            or not all(isinstance(s, str) for s in self.steps)
        ):
            raise ValueError("expected flat MLIR module passes")
        return tuple("--" + step for step in self.steps)

    def _flag(self, text):
        option = "--pass-pipeline=" if self.tool == "mlir-opt" else "-passes="
        return option + text

    def flag(self, major=None):
        return self._flag(self.render(major))

    def arguments(self, major):
        text, options = self.compile(major)
        return (self._flag(text), *options)

    def fingerprint(self, toolchain):
        """Identify both the actual compiler and the ordered, versioned pipeline."""
        identity = [
            toolchain.manifest()["fingerprint"],
            self.tool,
            *self.arguments(toolchain.major),
        ]
        return sha256(json.dumps(identity).encode()).hexdigest()

    def run(self, toolchain, data, *, args=(), **options):
        return toolchain.run(self.tool, [*self.arguments(toolchain.major), *args], data, **options)

    def validate(self, toolchain, sample=None):
        """Execute the pipeline on a minimal or caller-supplied witness."""
        if sample is None:
            sample = "module {}" if self.tool == "mlir-opt" else "define void @probe(){ret void}"
        return self.run(toolchain, sample, args=["-o", "/dev/null"])


@dataclass(frozen=True)
class _Manager:
    tool: str
    root: str
    func: str

    def nest(self, anchor, *steps):
        return Pipeline(self.tool, anchor, steps)

    def module(self, *steps):
        return self.nest(self.root, *steps)

    def function(self, *steps):
        return self.nest(self.func, *steps)


MLIR = _Manager("mlir-opt", "builtin.module", "func.func")
LLVM = _Manager("opt", "", "function")


def _sections(lines, indent):
    """``(title, entries)`` of the lines past each title indented by ``indent``, up to another
    or an option indented less. A description can wrap to any column."""
    title, entries = None, []
    for line in lines:
        text = line.lstrip()
        depth = len(line) - len(text)
        heading = depth == indent and text[:1].isalnum()
        if not heading and not (depth < indent and text.startswith("-")):
            entries.append(line[indent + 2 :] if depth >= indent + 2 else "")
            continue
        if title:
            yield title, entries
        title, entries = text[:-1] if heading and text.endswith(":") else None, []
    if title:
        yield title, entries


def _names(entries, prefix=""):
    """The names that start the entries not indented further."""
    found = (e.removeprefix(prefix) for e in entries if e.startswith(prefix) and e[:1].strip())
    return frozenset(
        "".join(takewhile(lambda c: c.isalnum() or c in "_.-", entry)) for entry in found
    )


def inventory(toolchain, tool):
    """Discover registered pass names by compiler section, including loaded plugins."""
    groups = {}
    if tool == "mlir-opt":
        lines = toolchain.run(tool, ["--help"]).stdout.splitlines()
        for title, entries in _sections(lines, 4):
            if title in ("Passes", "Pass Pipelines"):
                groups[title] = _names(entries, "--")
    elif tool == "opt":
        lines = toolchain.run(tool, ["--print-passes"]).stdout.splitlines()
        for title, entries in _sections(lines, 0):
            if "passes" in title:
                groups[title] = _names(entries)
    if not groups:
        raise ValueError(f"no pass inventory for {tool}")
    return groups
