"""Opt-in capture of compiler stages, including native pass reports."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import count
import json
from pathlib import Path
import subprocess
import shlex
from time import perf_counter_ns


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


_ACTIVE = ContextVar("irbridge_recording", default=None)
_SWAP = ContextVar("irbridge_substitution", default=None)
PASSES = ("--pass-pipeline=", "-passes=")
_NATIVE = {
    "mlir-opt": ("--mlir-timing", "--mlir-print-ir-after-all"),
    "opt": ("-time-passes", "-print-after-all"),
}


@dataclass
class _Recording:
    directory: Path
    stages: count
    flags: dict

    def run(self, prefix, argv, data, options):
        if options.get("cwd") is not None:
            raise ValueError("recording requires a self-contained stdin/stdout stage")
        stage = self.directory / str(next(self.stages))
        stage.mkdir()
        _write(stage / "input", data)
        name, _, major = Path(argv[0]).name.rpartition("-")
        if not major.isdecimal():
            name = Path(argv[0]).name
        extra = self.flags.get(name, ())
        command = [*prefix, *argv, *extra]
        info = {
            "prefix": list(prefix),
            "argv": list(argv),
            "extra": list(extra),
            "text": isinstance(data, str),
        }
        start = perf_counter_ns()
        try:
            result = execute(command, data, **options)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            self.save(stage, exc, perf_counter_ns() - start)
            raise
        finally:
            (stage / "command.json").write_text(json.dumps(info, default=str))
        self.save(stage, result, result.elapsed_ns)
        return result

    @staticmethod
    def save(stage, result, elapsed_ns):
        _write(stage / "stdout", result.stdout or b"")
        _write(stage / "stderr", result.stderr or b"")
        status = {"status": getattr(result, "returncode", None), "elapsed_ns": elapsed_ns}
        (stage / "result.json").write_text(json.dumps(status))


def _write(path, data):
    path.write_bytes(data.encode() if isinstance(data, str) else data)


@contextmanager
def record(directory, *, native=False, flags=None):
    """Record each invocation under a numbered directory. Never overwrite existing stages."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    extras = dict(_NATIVE) if native else {}
    extras.update(flags or {})
    token = _ACTIVE.set(_Recording(root, count(), extras))
    try:
        yield root
    finally:
        _ACTIVE.reset(token)


@dataclass
class _Substitution:
    stage: Path
    arguments: tuple
    calls: count
    observed: dict

    def apply(self, argv, data):
        """Replace the passes of the call numbered like the recorded stage."""
        if next(self.calls) != int(self.stage.name):
            return argv, False
        info = json.loads((self.stage / "command.json").read_text())
        source = (self.stage / "input").read_bytes()
        if list(argv) != info["argv"] or source != (data.encode() if info["text"] else data):
            raise ValueError("recorded stage changed, record again")
        kept = [arg for arg in argv if not str(arg).startswith(PASSES)]
        if len(kept) == len(argv):
            raise ValueError("recorded stage runs no pass pipeline")
        at = next(i for i, arg in enumerate(argv) if str(arg).startswith(PASSES))
        return [*kept[:at], *self.arguments, *kept[at:]], True


@contextmanager
def substitute(stage, passes, major=None):
    """Rerun a recorded sequence of calls with other passes at one recorded stage.

    The call numbered like ``stage`` must repeat the recorded command and input.
    The mapping yielded receives its new ``output``.
    """
    swap = _Substitution(Path(stage), tuple(passes.arguments(major)), count(), {})
    token = _SWAP.set(swap)
    try:
        yield swap.observed
    finally:
        _SWAP.reset(token)
    if "output" not in swap.observed:
        raise ValueError("the calls did not reach the recorded stage")


def watched():
    """Whether calls are being recorded or substituted, so each must be its own process."""
    return _ACTIVE.get() is not None or _SWAP.get() is not None


def invoke(prefix, argv, data="", **options):
    """Run a logical tool, preserving its prefix separately when recording."""
    swap, chosen = _SWAP.get(), False
    if swap is not None:
        argv, chosen = swap.apply(argv, data)
    capture = _ACTIVE.get()
    if capture is None:
        result = execute([*prefix, *argv], data, **options)
    else:
        result = capture.run(prefix, argv, data, options)
    if chosen:
        swap.observed["output"] = result.stdout
    return result


def stream(prefix, stages, data, **options):
    """Stream a compiler pipe or materialize its individual stages for recording."""
    if not watched():
        return execute([*prefix, *pipeline(stages)], data, **options).stdout
    for argv in stages:
        data = invoke(prefix, argv, data, **options).stdout
    return data


def replay(stage, *, prefix=None, **options):
    """Rerun a trusted recorded command with its original input, without tracing flags."""
    stage = Path(stage)
    info = json.loads((stage / "command.json").read_text())
    source = (stage / "input").read_bytes()
    if info["text"]:
        source = source.decode()
    return invoke(info["prefix"] if prefix is None else prefix, info["argv"], source, **options)
