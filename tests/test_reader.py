"""The resident reader: options, diagnostics and recovery."""

import pytest

from llvm_irbridge import ir, reader

MODULE = """func.func @f(%x: i8) -> i8 {
  %y = arith.constant 0 : i8
  %z = arith.addi %x, %y : i8
  return %z : i8
}"""


def test_pipeline_and_custom_syntax():
    plain = ir.parse(MODULE, unregistered=False)
    assert [op.name for op in plain.walk()][1:] == ["arith.constant", "arith.addi", "func.return"]
    folded = ir.parse(MODULE, pipeline="builtin.module(canonicalize)")
    assert [op.name for op in folded.walk()] == ["func.func", "func.return"]


def test_diagnostics_leave_the_reader_usable():
    with pytest.raises(reader.ReadError, match="unregistered"):
        ir.parse('"x.op"() : () -> ()', unregistered=False)
    with pytest.raises(reader.ReadError, match="nosuch"):
        ir.parse("module {}", pipeline="builtin.module(nosuch)")
    with pytest.raises(reader.ReadError, match="one top-level"):
        ir.parse("")
    invalid = '"func.func"() ({}) : () -> ()'
    with pytest.raises(reader.ReadError):
        ir.parse(invalid)
    assert ir.parse("module {}", prefix=("env",)).name == "builtin.module"


def test_missing_reader(monkeypatch):
    monkeypatch.setenv("IRBRIDGE_READ", "no-such-reader")
    with pytest.raises(FileNotFoundError, match="build-reader.sh"):
        reader.read("module {}")


def test_dead_reader_is_replaced(monkeypatch):
    monkeypatch.setenv("IRBRIDGE_READ", "true")
    with pytest.raises(RuntimeError, match="exited"):
        reader.read("module {}")
    monkeypatch.delenv("IRBRIDGE_READ")
    assert ir.parse("module {}").name == "builtin.module"


def test_implicit_module():
    top = ir.parse("func.func private @f()\nfunc.func private @g()", module=True)
    assert top.name == "builtin.module"
    assert [op.prop("sym_name") for op in top.regions[0][0].ops] == ["f", "g"]
    assert ir.parse("module @m {}", module=True).prop("sym_name") == "m"
    with pytest.raises(reader.ReadError, match="redefinition"):
        ir.parse("func.func private @f()\nfunc.func private @f()", module=True)


def test_passes_treat_dialects_as_mlir_opt_does():
    text = """func.func private @one() -> i8 { %x = arith.constant 1 : i8 return %x : i8 }
func.func @f() -> i8 { %x = func.call @one() : () -> i8 return %x : i8 }"""
    text = text.replace("{ ", "{\n").replace("8 return", "8\nreturn").replace("8 }", "8\n}")
    top = ir.parse(text, module=True, pipeline="builtin.module(inline,symbol-dce)")
    assert [op.name for op in top.walk()][1:] == ["func.func", "arith.constant", "func.return"]
    vector = "func.func private @v(vector<4xi8>, !emitc.ptr<i8>)"
    assert ir.parse(vector, unregistered=False).prop("sym_name") == "v"
