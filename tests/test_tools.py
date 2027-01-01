"""Compiler integration, executable selection and manifest checks."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
import pytest

from llvm_irbridge import Toolchain, execute, gvn, lower_c, pass_pipeline, pipeline, split_input
from llvm_irbridge.__main__ import main
from llvm_irbridge.llvm import operands, split_type

MODULE = "func.func @f() { return }"


def test_round_trip():
    chain = Toolchain.resolve(["mlir-opt", "mlir-translate", "opt"])
    assert chain.read(MODULE).regions[0][0].ops[0].prop("sym_name") == "f"
    stages = [
        chain.command("mlir-opt", "--convert-func-to-llvm"),
        chain.command("mlir-translate", "--mlir-to-llvmir"),
        chain.command(
            "opt",
            "-S",
            "-passes=" + gvn(chain.major, scalar_pre=False, load_pre=False, memdep=False),
        ),
    ]
    result = execute(pipeline(stages), MODULE)
    assert "define void @f()" in result.stdout
    assert result.elapsed_ns > 0
    with pytest.raises(subprocess.CalledProcessError) as exc:
        execute(pipeline(stages), "invalid")
    assert "error:" in exc.value.stderr


def test_versions(tmp_path):
    mlir = Path(shutil.which("mlir-opt"))
    tools = Toolchain.resolve(["mlir-opt"], directory=mlir.parent)
    chain = Toolchain.resolve({"mlir-opt": mlir}, major=tools.major)
    assert chain.tools == tools.tools
    with pytest.raises(ValueError, match="expected major"):
        Toolchain.resolve({"mlir-opt": mlir}, major=100)
    with pytest.raises(ValueError, match="cannot identify"):
        Toolchain.resolve([sys.executable])
    with pytest.raises(ValueError, match="no tools"):
        Toolchain.resolve([])
    with pytest.raises(ValueError, match="prefix"):
        Toolchain.resolve(["opt"], prefix=["env"], directory=tmp_path)
    with pytest.raises(ValueError, match="explicit"):
        Toolchain.resolve([mlir], directory=tmp_path)
    with pytest.raises(FileNotFoundError):
        Toolchain.resolve(["mlir-opt"], directory=tmp_path)
    assert "no-scalar-pre" in gvn(23, scalar_pre=False)
    assert "no-pre" in gvn(22, scalar_pre=False)
    with pytest.raises(ValueError):
        gvn(100)


def test_manifest(tmp_path, capsys):
    assert main(["resolve"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert Toolchain.from_manifest(data).tools["mlir-opt"] == shutil.which("mlir-opt")
    data["major"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        Toolchain.from_manifest(data)
    remote = Toolchain.resolve(["mlir-opt"], prefix=["env"])
    assert remote.run("mlir-opt", data=MODULE.encode()).stdout.startswith(b"module")
    with pytest.raises(ValueError, match="local"):
        Toolchain.from_manifest(remote.manifest())
    plugin = tmp_path / "bad.so"
    plugin.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="require"):
        Toolchain.resolve(["opt"], plugins=[plugin])
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        Toolchain.resolve(["mlir-opt"], plugins=[plugin])


def test_cli(tmp_path, monkeypatch):
    assert main(["run", "--", "mlir-opt", "--version"]) == 0
    monkeypatch.setenv("PLUGIN", str(tmp_path / "missing.so"))
    for argv in (
        ["run"],
        ["resolve", "--plugin-env", "PLUGIN"],
        ["resolve", "--plugin-env", "ABSENT_PLUGIN"],
        ["run", "--tool", "opt", "--", "mlir-opt"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2


def test_split():
    passes = pass_pipeline([pass_pipeline(["canonicalize", "cse"], "func.func")])
    out, elapsed = split_input(["mlir-opt", "--pass-pipeline=" + passes], [MODULE, MODULE])
    assert len(out) == 2 and out[0] == out[1] and "func.func @f" in out[0]
    assert elapsed > 0
    assert split_input([], []) == ([], 0)
    with pytest.raises(ValueError, match="marker"):
        split_input(["mlir-opt"], ["// -----"])
    with pytest.raises(TypeError):
        pass_pipeline("canonicalize")


def test_link_same_stem(tmp_path):
    first = tmp_path / "same.c"
    second = tmp_path / "other" / "same.c"
    second.parent.mkdir()
    first.write_text("int a(void) {return 1;}")
    second.write_text("int b(void) {return 2;}")
    assert "@a(" in lower_c([first])
    linked = lower_c([first, second])
    assert "@a(" in linked and "@b(" in linked
    with pytest.raises(ValueError):
        lower_c([])


def test_types():
    assert split_type('%"n,1" %v') == ('%"n,1"', "%v")
    assert split_type("ptr addrspace(1) %x") == ("ptr addrspace(1)", "%x")
    assert split_type("<{i32, [2 x ptr]}> undef") == ("<{i32, [2 x ptr]}>", "undef")
    assert operands('i32 1, ptr @"a,b", ptr getelementptr (i8, ptr @x, i32 1)') == [
        "i32 1",
        'ptr @"a,b"',
        "ptr getelementptr (i8, ptr @x, i32 1)",
    ]
    with pytest.raises(ValueError):
        split_type("")
