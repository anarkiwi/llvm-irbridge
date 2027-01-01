"""Generic printer syntax, transformations and SSA data flow."""

from dataclasses import dataclass

import pytest

from llvm_irbridge import ir

NESTED = """"builtin.module"() ({
  "func.func"() <{function_type = () -> (), sym_name = "decl", sym_visibility = "private"}> ({
  }) : () -> ()
  "func.func"() <{function_type = (i1, i8) -> i8, sym_name = "choose"}> ({
  ^bb0(%flag: i1 loc("arg"), %x: i8):
    %v = "scf.if"(%flag) ({
      "scf.yield"(%x) : (i8) -> ()
    }, {
      %n = "arith.constant"() <{value = -7 : i8}> : () -> i8
      "scf.yield"(%n) : (i8) -> () loc(callsite("odd) loc(," at "src":2:3))
    }) {sample.meta = {msg = "}, {", marker}} : (i1) -> i8 loc(fused["a", "b"])
    "func.return"(%v) : (i8) -> ()
  }) : () -> () loc("choose")
}) : () -> () loc("root")
"""


def test_nested_regions_and_locations():
    @dataclass(eq=False)
    class Tagged(ir.Op):
        def __post_init__(self):
            self.tag = self.where.upper()

    top = ir.parse(NESTED, op_type=Tagged)
    decl, func = top.regions[0][0].ops
    assert top.tag == '"ROOT"' and top.parent is None
    assert decl.regions == [[]]
    assert func.prop("sym_name") == "choose"
    assert func.prop("function_type") == "(i1, i8) -> i8"
    (block,) = func.regions[0]
    assert block.args == [("%arg0", "i1"), ("%arg1", "i8")]
    assert block.arg_locs["%arg0"] == '"arg"'
    cond, ret = block.ops
    assert cond.parent is block and cond.res == ret.args
    assert cond.tag == 'FUSED["A", "B"]'
    assert cond.prop("sample.meta") == '{marker, msg = "}, {"}'
    yes, no = cond.regions
    assert yes[0].ops[0].args == ["%arg1"]
    constant, end = no[0].ops
    assert constant.int_prop("value") == -7
    assert end.parent is no[0] and end.tag == 'CALLSITE("ODD) LOC(," AT "SRC":2:3)'
    emitted = ir.generic(top)
    assert '^bb0(%arg0: i1 loc("arg"), %arg1: i8 loc(' in emitted
    assert '}) {sample.meta = {marker, msg = "}, {"}} : (i1) -> i8' in emitted
    assert ir.generic(ir.parse(emitted)) == emitted


def test_header_and_lists():
    assert not ir.type_list("()")
    assert ir.type_list("((i8, i8) -> i1, tuple<i8, vector<8xi32>>)") == [
        "(i8, i8) -> i1",
        "tuple<i8, vector<8xi32>>",
    ]
    assert ir.type_list("(i32, i64) -> i8") == ["(i32, i64) -> i8"]
    op = ir.parse(r'%pair:2 = "x.pair"() <{label = "}>\",", path = [@a, @b]}> : () -> (i32, i32)')
    assert op.res == ["%0#0", "%0#1"] and op.name == "x.pair"
    assert op.prop("path") == "[@a, @b]" and op.prop("label") == r"}>\22,"
    assert op.types == ([], ["i32", "i32"])
    assert ir.generic(op).startswith('%0:2 = "x.pair"()')
    assert ir.parse('%r = "x.a"() : () -> !x.t<" loc(">').types[1] == ['!x.t<" loc(">']


def test_mutable_properties_and_elements():
    op = ir.parse(
        '"x.data"() <{a = dense<true> : tensor<3x2xi1>, b = dense<[[1, 2], [3, -1]]>'
        " : tensor<2x2xi8>, c = array<i32>, d = array<i8: 1, -2>, flag}>"
        ' {x.label = "abc,def"} : () -> ()'
    )
    assert op.ints("a") == [1] * 6
    assert op.ints("b") == [1, 2, 3, -1]
    assert op.ints("missing") == op.ints("c") == []
    assert op.ints("d") == [1, -2]
    assert op.prop("flag") == ""
    assert op.prop("x.label") == "abc,def"
    with pytest.raises(ValueError, match="integer elements"):
        op.ints("flag")
    snapshot = op.properties
    with pytest.raises(TypeError):
        snapshot["flag"] = "changed"
    op.props = 'flag = false, x.label = "abc,def"'
    assert snapshot["flag"] == "" and op.int_prop("flag") == 0
    assert '<{flag = false}> {x.label = "abc,def"}' in ir.generic(op)


BRANCHES = """"x.region"() ({
^start(%x: i8, %p: i1):
  %wide = "arith.extui"(%p) : (i1) -> i8
  "cf.switch"(%x, %wide, %x, %wide)[^again, ^end, ^again] <{case_operand_segments = array<i32: 1, 1>, case_values = dense<[-1, 2]> : vector<2xi8>, operandSegmentSizes = array<i32: 1, 1, 2>}> {x.tag = "ok"} : (i8, i8, i8, i8) -> ()
^again(%i: i8):  // 3 preds
  "cf.cond_br"(%p, %i, %i)[^again, ^end] <{operandSegmentSizes = array<i32: 1, 1, 1>}> : (i1, i8, i8) -> ()
^end(%last: i8):
  "cf.br"(%last)[^exit] : (i8) -> ()
^exit(%out: i8):
  "x.done"(%out) : (i8) -> ()
}) : () -> ()"""


def test_ssa_index():
    blocks = ir.parse(BRANCHES).regions[0]
    entry, loop, _, _ = blocks
    index = ir.Values(blocks)
    ext, switch, cond, jump, end = list(index.walk())
    assert index.defs == {"%0": ext}
    assert index.types["%1"] == "i8" and index.types["%0"] == "i8"
    assert index.arg_block["%1"] is loop
    assert index.where[id(switch)] == (entry, 1)
    assert index.users["%arg0"] == [switch, switch] and index.uses["%arg0"] == 2
    assert index.arg_src["%1"] == [(switch, 1, None), (switch, 3, 2), (cond, 1, True)]
    assert index.arg_src["%3"] == [(jump, 0, None)]
    assert index.is_flag("%arg1", set())
    assert index.is_flag("%1", set())
    assert not index.is_flag("%3", set())
    assert not index.is_flag("%arg0", set())
    assert index.defining("%0", "arith.extui") is ext
    assert index.const_of("%0") is None
    assert not end.edges()


def test_redirect_default_only():
    top = ir.parse(
        '// module\n"x.region"() ({\n^entry(%x: i32, %y: i16):\n'
        '"cf.switch"(%x, %y)[^a] <{case_operand_segments = array<i32>, '
        "operandSegmentSizes = array<i32: 1, 1, 0>}> : (i32, i16) -> ()\n"
        '^a(%z: i16):\n"x.end"() : () -> ()\n}) : () -> ()'
    )
    assert "^bb0(%arg0: i32" in ir.generic(top)
    op = top.regions[0][0].ops[0]
    assert op.edges() == [("bb1", [1], None)]
    assert op.redirect("bb1", lambda *_: "b").edges() == [("b", [], None)]


def test_redirect_repeated_destination():
    switch = ir.parse(BRANCHES).regions[0][0].ops[-1]
    sites = []

    def stub(op, args):
        assert op is switch
        sites.append(args)
        return f"stub{len(sites)}"

    assert switch.redirect("absent", stub) is switch
    changed = switch.redirect("bb1", stub)
    assert sites == [("%0",), ("%0",)]
    assert changed.args == ["%arg0", "%arg0"] and changed.types == (["i8", "i8"], [])
    assert changed.parent is switch.parent
    assert changed.ints("case_operand_segments") == [1, 0]
    assert changed.ints("operandSegmentSizes") == [1, 0, 1]
    assert changed.edges() == [("stub1", [], None), ("bb2", [1], -1), ("stub2", [], 2)]
    assert ir.generic(changed).count('x.tag = "ok"') == 1
    assert switch.ints("case_operand_segments") == [1, 1]


def test_rewrite_branch_properties():
    op = ir.parse(
        '"x.region"() ({\n^entry(%p: i1, %v: i8):\n'
        '"cf.cond_br"(%p, %v)[^a, ^b] <{operandSegmentSizes = array<i32: 1, 1, 0>}>'
        ' : (i1, i8) -> ()\n^a(%x: i8):\n"x.end"() : () -> ()\n'
        '^b:\n"x.end"() : () -> ()\n}) : () -> ()'
    )
    op = op.regions[0][0].ops[0]
    assert op.edges() == [("bb1", [1], True), ("bb2", [], False)]
    op.props = "operandSegmentSizes = array<i32: 1, 0, 1>"
    assert op.edges() == [("bb1", [], True), ("bb2", [1], False)]
    assert op.redirect("bb2", lambda *_: "c").edges() == [("bb1", [], True), ("c", [], False)]
    op.props = "operandSegmentSizes = array<i32: 1, 0, 0>"
    with pytest.raises(ValueError, match="segments"):
        op.edges()


def test_nested_region_captures_are_live():
    top = ir.parse(
        '"x.outer"() ({\n'
        '%v = "x.make"() : () -> i8\n'
        '"x.inner"() ({\n"x.consume"(%v) : (i8) -> ()\n}) : () -> ()\n'
        "}) : () -> ()"
    )
    values = ir.Values(top.regions[0])
    values.erase_unused([values.defs["%0"]])
    assert [op.name for op in top.walk()] == ["x.outer", "x.make", "x.inner", "x.consume"]


def test_erase_unused_only_discards_candidates():
    body = ir.parse(""""x.region"() ({
    %x = "arith.constant"() <{value = 22 : i32}> : () -> i32
    %a = "x.copy"(%x) : (i32) -> i32
    %b = "x.add"(%a, %a) : (i32, i32) -> i32
    %c = "x.effect"(%x) : (i32) -> i32
    "x.return"() : () -> ()
    }) : () -> ()""").regions[0]
    index = ir.Values(body)
    x, a, b, effect, ret = index.walk()
    assert index.const_of("%0") == 22
    index.erase_unused([ret])
    index.erase_unused([x])
    index.erase_unused([x, a, b])
    index.index()
    assert list(index.walk()) == [x, effect, ret]
    assert index.defs == {"%0": x, "%3": effect}
    assert index.users == {"%0": [effect]}


@pytest.mark.parametrize(
    "line",
    [
        "",
        "bad",
        '"x"() <{unit}>',
        "^bb0:",
        '"x"() ({',
        '"x"() ({\n^bad\n}) : () -> ()',
        '"x"() ({\n} broken',
        '"x"() <{a}x> : () -> ()',
        '"x"() <{a> : () -> ()',
        '"x"() <{a = "bad}> : () -> ()',
        '"x"() <{a}',
        '"x"() : ) -> ()',
        '"x"() : ()',
        '"x"(%a) : () -> ()',
        '"x"()[bad] : () -> ()',
        '"x"() : () -> () loc("a") unexpected',
        '"x"() : () -> ()\n"y"() : () -> ()',
    ],
)
def test_reject_malformed_assembly(line):
    with pytest.raises(ValueError):
        ir.parse(line)
