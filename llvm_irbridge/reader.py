"""MLIR read by its own parser, in a process that stays up between requests."""

import atexit
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
from threading import Lock

READER = "irbridge-read"
BUILD = Path(__file__).resolve().parent / "native" / "build-reader.sh"


class ReadError(ValueError):
    """The diagnostics MLIR gives for text it does not accept."""


class _Reader:
    def __init__(self, command):
        try:
            # The process outlives this call and is closed at exit.
            # pylint: disable-next=consider-using-with
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=-1
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{command[0]} not found: build it with {BUILD}") from error
        self.lock = Lock()
        atexit.register(self.close)

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait(timeout=10)

    def ask(self, text, **options):
        data = text.encode()
        head = json.dumps({"size": len(data), **options}).encode() + b"\n"
        with self.lock:
            try:
                self.process.stdin.write(head + data)
                self.process.stdin.flush()
                answer = self.process.stdout.readline()
            except BrokenPipeError:
                answer = b""
            if not answer:
                _reader.cache_clear()
                raise RuntimeError(f"the MLIR reader exited with status {self.process.wait()}")
            answer = json.loads(answer)
            body = self.process.stdout.read(answer["size"])
        if not answer["ok"]:
            raise ReadError(body.decode().strip())
        return json.loads(body)


@lru_cache
def _reader(command, _pid):
    return _Reader(command)


# Each keyword is one of the reader's options.
# pylint: disable-next=too-many-arguments
def read(text, *, prefix=(), pipeline=None, module=False, unregistered=False, verify=True):
    """``(operation, strings)``: the rows of the module MLIR reads in ``text``, after the
    optional textual pass ``pipeline``, their strings by number.

    ``module`` puts operations outside a module in one, as ``mlir-opt`` does.
    ``prefix`` is the command the reader runs under. ``$IRBRIDGE_READ`` names another binary.
    """
    command = (*prefix, READER if prefix else os.environ.get("IRBRIDGE_READ", READER))
    options = {"module": module, "unregistered": unregistered, "verify": verify}
    if pipeline is not None:
        options["pipeline"] = pipeline
    return _reader(command, os.getpid()).ask(text, **options)
