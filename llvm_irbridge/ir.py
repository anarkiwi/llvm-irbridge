"""A mutable operation tree of the IR MLIR's own parser reads."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import prod
from types import MappingProxyType

from .reader import read

_PAIRS = {"(": ")", "[": "]", "<": ">", "{": "}"}
_CLOSERS = frozenset(_PAIRS.values())
_NESTING = frozenset('"').union(_PAIRS, _CLOSERS)


def quoted(text, start=0):
    """The end of the quoted string starting at ``start``."""
    at = start + 1
    while (end := text.find('"', at)) >= 0:
        escape = text.find("\\", at, end)
        if escape < 0:
            return end + 1
        at = escape + 2
    raise ValueError(f"unclosed string in {text}")


def _outer(text):
    """Positions of outer commas and ends of balanced groups in printed IR."""
    ends, at = [], 0
    while at < len(text):
        token = text[at]
        if token == '"':
            at = quoted(text, at)
            continue
        if token in _PAIRS:
            ends.append(_PAIRS[token])
        elif token in _CLOSERS and not (token == ">" and text[at - 1 : at] == "-"):
            if not ends or token != ends.pop():
                raise ValueError(f"unmatched delimiter in {text}")
            if not ends:
                yield at
        elif token == "," and not ends:
            yield at
        at += 1
    if ends:
        raise ValueError(f"unclosed group in {text}")


def _group(text):
    """Contents and remainder of a leading delimited group."""
    if not text or text[0] not in _PAIRS:
        raise ValueError(f"expected delimited group in {text}")
    end = next(_outer(text))
    return text[1:end], text[end + 1 :].strip()


def type_list(text):
    """Split types or dictionary entries at outer commas, unwrapping a tuple."""
    text = text.strip()
    if text.startswith("("):
        inner, rest = _group(text)
        if not rest:
            text = inner
    return operands(text)


def operands(text):
    """Split comma-separated operands, respecting nested groups and quoted names."""
    if _NESTING.isdisjoint(text):
        result = [part.strip() for part in text.split(",")]
        if not result[-1]:
            result.pop()
        return result
    result, start = [], 0
    for i in _outer(text):
        if text[i] == ",":
            result.append(text[start:i].strip())
            start = i + 1
    if text[start:].strip():
        result.append(text[start:].strip())
    return result


def _integer(text):
    return int({"true": "1", "false": "0"}.get(text, text))


@lru_cache(maxsize=65536)
def _props(text):
    """Share read-only lookups by spelling, even when operations are rewritten."""
    properties = {}
    for item in type_list(text):
        key, _, value = item.partition(" = ")
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        properties.setdefault(key, value)
    return MappingProxyType(properties)


@dataclass(eq=False)
class Block:
    """An ordered list of operations with an optional label and typed arguments."""

    name: str = ""
    args: list[tuple[str, str]] = field(default_factory=list)
    ops: list[Op] = field(default_factory=list)
    arg_locs: dict[str, str] = field(default_factory=dict, kw_only=True)


@dataclass(eq=False)
class Op:
    """Operation with SSA names, type lists, raw property and location spellings."""

    name: str
    res: list[str]
    args: list[str]
    props: str
    regions: list[list[Block]]
    types: tuple = ((), ())
    parent: Block | None = None
    succs: list[str] = field(default_factory=list)
    where: str = ""
    attrs: str = ""

    @property
    def properties(self):
        return _props(self.props)

    def prop(self, key):
        return self.properties.get(key)

    def int_prop(self, key):
        return _integer(self.properties[key].partition(" : ")[0])

    def ints(self, key):
        """Integer arrays and dense elements, expanding scalar splats."""
        value = self.prop(key)
        if value is None:
            return []
        if value.startswith("array<"):
            body = value[6:-1].partition(":")[2]
        elif value.startswith("dense<"):
            body, _, shape = value[6:].partition("> : ")
            if body and not body.startswith("["):
                dims = shape.partition("<")[2].split("x")
                return [_integer(body)] * prod(int(n) for n in dims if n.isdecimal())
            body = body.replace("[", "").replace("]", "")
        else:
            raise ValueError(f"expected integer elements, got {value}")
        return [_integer(item.strip()) for item in body.split(",") if item.strip()]

    def walk(self):
        """Yield this operation and its descendants in printed order."""
        yield self
        for region in self.regions:
            for block in region:
                for op in block.ops:
                    yield from op.walk()

    def edges(self):
        """Return (label, operand positions, case) for each cf edge in successor order."""
        if self.name == "cf.br":
            return [(self.succs[0], list(range(len(self.args))), None)]
        if self.name not in ("cf.cond_br", "cf.switch"):
            return []
        flag, first, rest = self.ints("operandSegmentSizes")
        sizes, cases = [first, rest], [True, False]
        if self.name == "cf.switch":
            sizes = [first, *self.ints("case_operand_segments")]
            cases = [None, *self.ints("case_values")]
        if flag != 1 or sum(sizes[1:]) != rest or 1 + first + rest != len(self.args):
            raise ValueError(f"inconsistent operand segments on {self.name}")
        out, at = [], 1
        for succ, size, case in zip(self.succs, sizes, cases, strict=True):
            out.append((succ, list(range(at, at + size)), case))
            at += size
        return out

    def redirect(self, target, make):
        """Replace edges to target with argument-free branches to make(op, arguments)."""
        if target not in self.succs:
            return self
        sizes, successors = [], []
        keep = [] if self.name == "cf.br" else [0]
        for dst, indices, _ in self.edges():
            if dst == target:
                dst = make(self, tuple(self.args[i] for i in indices))
                indices = []
            successors.append(dst)
            keep.extend(indices)
            sizes.append(len(indices))
        props = self.props
        if len(keep) != len(self.args) and self.name != "cf.br":
            updates = {"operandSegmentSizes": f"array<i32: 1, {sizes[0]}, {sum(sizes[1:])}>"}
            if self.name == "cf.switch" and sizes[1:]:
                segments = ", ".join(map(str, sizes[1:]))
                updates["case_operand_segments"] = f"array<i32: {segments}>"
            props = ", ".join(
                f"{key} = {updates[key]}" if (key := item.partition(" = ")[0]) in updates else item
                for item in type_list(self.props)
            )
        return replace(
            self,
            succs=successors,
            props=props,
            args=[self.args[i] for i in keep],
            types=([self.types[0][i] for i in keep], []),
        )


def _tree(row, strings, op_type, parent):
    """The operation of a row of the reader, whose strings are numbers into ``strings``."""
    name, res, args, props, attrs, inputs, outputs, succs, where, rows = row
    text = strings.__getitem__
    own, extra = text(props), text(attrs)
    regions = []
    for blocks in rows:
        region = []
        for label, names, types, places, ops in blocks:
            names = list(map(text, names))
            block = Block(
                text(label),
                list(zip(names, map(text, types))),
                arg_locs=dict(zip(names, map(text, places))),
            )
            block.ops = [_tree(op, strings, op_type, block) for op in ops]
            region.append(block)
        regions.append(region)
    return op_type(
        text(name),
        list(map(text, res)),
        list(map(text, args)),
        f"{own}, {extra}" if own and extra else own or extra,
        regions,
        types=(list(map(text, inputs)), list(map(text, outputs))),
        parent=parent,
        succs=list(map(text, succs)),
        where=text(where),
        attrs=extra,
    )


def parse(text, *, op_type=Op, unregistered=True, **options):
    """Read the one top-level operation of ``text``, in generic or custom form.

    The options are those of :func:`llvm_irbridge.reader.read`.
    """
    return _tree(*read(text, unregistered=unregistered, **options), op_type, None)


def generic(op):
    """Print an operation and all of its regions in generic form."""
    return "\n".join(_lines(op)) + "\n"


def _lines(op):
    own = "" if op.props == op.attrs else op.props.removesuffix(", " + op.attrs)
    head = f"{op.res[0]} = " if op.res else ""
    if len(op.res) > 1 or op.res and "#" in op.res[0]:
        head = f"{op.res[0].split('#')[0]}:{len(op.res)} = "
    succs = f"[{', '.join('^' + s for s in op.succs)}]" if op.succs else ""
    props = f" <{{{own}}}>" if own else ""
    attrs = f" {{{op.attrs}}}" if op.attrs else ""
    ins, outs = op.types
    out_t = outs[0] if len(outs) == 1 else f"({', '.join(outs)})"
    tail = f"{attrs} : ({', '.join(ins)}) -> {out_t} loc({op.where or 'unknown'})"
    call = f'{head}"{op.name}"({", ".join(op.args)}){succs}{props}'
    if not op.regions:
        yield call + tail
        return
    yield call + " ({"
    for k, region in enumerate(op.regions):
        if k:
            yield "}, {"
        for b in region:
            if b.args:
                args = ", ".join(
                    f"{n}: {t}" + (f" loc({b.arg_locs[n]})" if n in b.arg_locs else "")
                    for n, t in b.args
                )
                yield f"^{b.name or 'bb0'}({args}):"
            elif b.name:
                yield f"^{b.name}:"
            for child in b.ops:
                yield from _lines(child)
    yield "})" + tail


class Values:
    """What makes, types and reads each value of a function's ``blocks``.

    ``arg_src``: ``{argument of a block: [(terminator, operand, case)]}`` that pass it one."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.index()

    def index(self):
        """Record definitions, types, uses and positions, and the edges into block arguments."""
        self.defs, self.types, self.uses, self.where = {}, {}, {}, {}
        self.users, self.arg_src, self.arg_block = {}, {}, {}
        block_of = {b.name: b for b in self.blocks}
        for blk in self.blocks:
            for n, t in blk.args:
                self.types[n], self.arg_block[n] = t, blk
            for i, o in enumerate(blk.ops):
                self.where[id(o)] = (blk, i)
                for r, t in zip(o.res, o.types[1]):
                    self.defs[r], self.types[r] = o, t
                for a in o.args:
                    self.uses[a] = self.uses.get(a, 0) + 1
                    self.users.setdefault(a, []).append(o)
                for succ, idx, case in o.edges():
                    for (a, _), i in zip(block_of[succ].args, idx):
                        self.arg_src.setdefault(a, []).append((o, i, case))

    def walk(self):
        """Every operation, in order."""
        for blk in self.blocks:
            yield from blk.ops

    def erase_unused(self, candidates):
        """Erase only single-result operations proven discardable by a late rewrite."""
        defs = {op.res[0]: op for op in candidates if len(op.res) == 1}
        if not defs:
            return
        users = Counter(arg for root in self.walk() for op in root.walk() for arg in op.args)
        pending = list(defs.keys() - users.keys())
        dead = set()
        while pending:
            op = defs[pending.pop()]
            dead.add(op)
            for arg in op.args:
                users[arg] -= 1
                if not users[arg] and arg in defs:
                    pending.append(arg)
        if dead:
            for block in self.blocks:
                block.ops = [op for op in block.ops if op not in dead]

    def defining(self, v, *kinds):
        """The defining operation of value v when its opcode is among the requested kinds."""
        op = self.defs.get(v)
        return op if op is not None and op.name in kinds else None

    def const_of(self, v):
        """The value of constant ``v``, or None."""
        d = self.defining(v, "arith.constant")
        return d.int_prop("value") if d is not None else None

    def is_flag(self, v, seen):
        """Whether value ``v`` is a truth value: an ``i1``, its zero extension, or a block
        argument every edge gives one."""
        if v in seen:
            return True
        seen.add(v)
        if self.types.get(v) == "i1":
            return True
        d = self.defs.get(v)
        if d is not None:
            return d.name == "arith.extui" and self.types.get(d.args[0]) == "i1"
        srcs = self.arg_src.get(v)
        return bool(srcs) and all(self.is_flag(o.args[i], seen) for o, i, _ in srcs)
