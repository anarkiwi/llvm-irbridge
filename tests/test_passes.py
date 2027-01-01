"""Check structured pipelines and recorded stages with native pass managers."""

import json
import subprocess

import pytest

from llvm_irbridge import (
    GVN,
    LLVM,
    MLIR,
    Pass,
    Toolchain,
    inventory,
    invoke,
    record,
    replay,
    stream,
)
from llvm_irbridge.__main__ import main

MODULE = "func.func @f() { return }"
IR = "define i8 @id(i8 %x) { %y = add i8 %x, 0 ret i8 %y }"


def test_mlir_pipeline():
    chain = Toolchain.resolve(["mlir-opt"])
    assert (
        Pass("z-analyze", globals=True, basis=False).render()
        == "z-analyze{globals=true basis=false}"
    )
    nested = MLIR.module(MLIR.function(Pass("canonicalize", max_iterations=3), "cse"))
    nested.validate(chain, MODULE)
    assert (
        nested.flag()
        == "--pass-pipeline=builtin.module(func.func(canonicalize{max-iterations=3},cse))"
    )
    assert MLIR.module("cse", "cse").flags() == ("--cse", "--cse")
    with pytest.raises(ValueError):
        nested.flags()
    with pytest.raises(ValueError):
        MLIR.module(LLVM.function("sroa")).render()
    with pytest.raises(subprocess.CalledProcessError) as bad:
        MLIR.module("invalid-pass").validate(chain)
    assert "invalid-pass" in bad.value.stderr


def test_llvm_pipeline():
    chain = Toolchain.resolve(["opt"])
    optimize = LLVM.function(Pass("early-cse", memssa=True), GVN(scalar_pre=False), "instcombine")
    optimize.validate(chain)
    assert "ret i8 %x" in optimize.run(chain, IR, args=["-S"]).stdout
    assert "no-scalar-pre" in optimize.flag(23)
    assert "no-pre" in optimize.flag(22)
    assert optimize.fingerprint(chain) != LLVM.function("instcombine").fingerprint(chain)
    assert (
        LLVM.module(Pass("sample", count=2, enabled=False)).flag()
        == "-passes=sample<count=2;no-enabled>"
    )
    with pytest.raises(ValueError):
        optimize.render()
    with pytest.raises(subprocess.CalledProcessError):
        LLVM.function("invalid-pass").validate(chain)


def test_inventory(capsys):
    assert main(["inventory", "--tool", "mlir-opt", "--tool", "opt"]) == 0
    tools = json.loads(capsys.readouterr().out)
    assert {"canonicalize", "mem2reg", "sccp"}.issubset(tools["mlir-opt"]["Passes"])
    assert "instcombine" in tools["opt"]["Function passes with params"]
    with pytest.raises(ValueError, match="no pass inventory"):
        inventory(None, "clang")


def test_trace(tmp_path):
    commands = [
        ("mlir-opt", "--convert-func-to-llvm"),
        ("mlir-translate", "--mlir-to-llvmir"),
        ("opt", "-S", "-passes=instcombine"),
    ]
    expected = stream([], commands, MODULE)
    with record(tmp_path, native=True):
        assert stream([], commands, MODULE) == expected
    assert "IR Dump After" in (tmp_path / "0/stderr").read_text()
    assert "InstCombinePass" in (tmp_path / "2/stderr").read_text()
    assert (tmp_path / "0/stdout").read_bytes() == (tmp_path / "1/input").read_bytes()
    assert replay(tmp_path / "2").stdout == expected
    assert json.loads((tmp_path / "2/result.json").read_text())["elapsed_ns"] > 0


def test_failed_stage(tmp_path):
    chain = Toolchain.resolve(["opt"])
    with record(tmp_path):
        with pytest.raises(ValueError, match="stdin"):
            invoke([], ["opt"], cwd=tmp_path)
        with pytest.raises(subprocess.CalledProcessError):
            chain.run("opt", ["-S"], b"invalid")
    assert b"error" in (tmp_path / "0/stderr").read_bytes()
    assert json.loads((tmp_path / "0/result.json").read_text())["status"] != 0
    with pytest.raises(subprocess.CalledProcessError):
        replay(tmp_path / "0", prefix=[])


def test_scalar_gvn_preserves_loads():
    chain = Toolchain.resolve(["opt"])
    source = """define i8 @read(ptr %p) {
        store i8 42, ptr %p
        %x = load i8, ptr %p
        %y = add i8 %x, 0
        ret i8 %y
    }"""
    scalar = LLVM.module(LLVM.function(GVN.scalar_only()))
    output = scalar.run(chain, source, args=["-S"]).stdout
    assert "load i8" in output and "add i8" not in output
    assert "ret i8 42" in LLVM.function(GVN()).run(chain, source, args=["-S"]).stdout
    with pytest.raises(ValueError, match="process options"):
        scalar.flag(23)
    assert "no-memdep" in scalar.flag(22)
