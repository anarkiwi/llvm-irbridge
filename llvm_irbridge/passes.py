"""Structural pass pipelines. The installed pass manager validates the rendered syntax."""

from dataclasses import dataclass
from hashlib import sha256
import json
import re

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
    memdep: bool = True

    def render(self, tool, major):
        if tool != "opt" or major is None:
            raise ValueError("GVN requires an LLVM major and opt pipeline")
        return gvn(major, scalar_pre=self.scalar_pre, load_pre=self.load_pre, memdep=self.memdep)


@dataclass(frozen=True)
class Pipeline:
    """An ordered pass manager, optionally nested at an operation or IR unit."""

    tool: str
    anchor: str
    steps: tuple

    def render(self, major=None):
        def step(item):
            if isinstance(item, str):
                return item
            if isinstance(item, Pipeline):
                if item.tool != self.tool:
                    raise ValueError("cannot nest different pass managers")
                return item.render(major)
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

    def flag(self, major=None):
        option = "--pass-pipeline=" if self.tool == "mlir-opt" else "-passes="
        return option + self.render(major)

    def fingerprint(self, toolchain):
        """Identify both the actual compiler and the ordered, versioned pipeline."""
        identity = [toolchain.manifest()["fingerprint"], self.tool, self.flag(toolchain.major)]
        return sha256(json.dumps(identity).encode()).hexdigest()

    def run(self, toolchain, data, *, args=(), **options):
        return toolchain.run(self.tool, [self.flag(toolchain.major), *args], data, **options)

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


def inventory(toolchain, tool):
    """Discover registered pass names by compiler section, including loaded plugins."""
    groups = {}
    if tool == "mlir-opt":
        output = toolchain.run(tool, ["--help"]).stdout
        for title, entries in re.findall(
            r"^    (Passes|Pass Pipelines):\n([\s\S]*?)(?=^    [A-Za-z]|^  --|\Z)", output, re.M
        ):
            groups[title] = frozenset(re.findall(r"^      --([\w.-]+)", entries, re.M))
    elif tool == "opt":
        output = toolchain.run(tool, ["--print-passes"]).stdout
        for title, entries in re.findall(
            r"^([^\s\n][^\n]*passes[^:\n]*):\n((?:^  .*\n)+)", output, re.M
        ):
            groups[title] = frozenset(re.findall(r"^  ([\w.-]+)", entries, re.M))
    if not groups:
        raise ValueError(f"no pass inventory for {tool}")
    return groups
