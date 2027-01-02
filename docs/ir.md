# Generic MLIR operations

`llvm_irbridge.ir.parse` reads one top-level operation with MLIR's own parser,
in generic or custom form, through [the reader](toolchains.md#the-reader). Text
MLIR rejects raises `reader.ReadError`, a `ValueError` holding its diagnostics.
Values and blocks get the names MLIR prints, such as `%0`, `%arg0` and `bb1`,
and attribute dictionaries its order.

`module=True` puts operations outside a module in one, as `mlir-opt` does.
All of MLIR's dialects are known. Operations of others are read unless `unregistered=False`.
`verify=False` skips the verifier. `pipeline="builtin.module(canonicalize,cse)"`
first runs any of MLIR's registered passes. Use `Toolchain.read` to run
pipelines: it also serves the passes of a plugin.

```python
from llvm_irbridge import ir

op = ir.parse('%v = "arith.constant"() <{value = 3 : i32}> : () -> i32')
assert op.int_prop("value") == 3
op.props = "value = 7 : i32"
text = ir.generic(op)
```

## Reading and editing

- `type_list(text)` splits top-level commas while respecting nested delimiters
  and quoted strings.
- `Op.regions` contains lists of blocks. Empty regions contain zero blocks.
  Each block has `(name, type)` arguments, an optional location per argument in
  `arg_locs`, and ordered `ops`. An operation's `parent` is its block.
- `Op.res` and `Op.args` contain SSA names with their percent signs. A result
  group such as `%r:2` expands to `%r#0` and `%r#1`. `Op.types` holds the input
  and output type lists. Block and successor names omit the caret.
- `Op.props` holds the printed dictionary entries with discardable attributes
  appended. `Op.attrs` holds just that suffix. Keep both strings consistent when
  editing discardable attributes. `properties` is a read-only lookup for the
  current spelling, with surrounding string quotes removed and unit values
  represented by the empty string. `prop(key)` returns `None` for a missing key.
- `Op.where` holds the text inside `loc(...)`. The printer uses `loc(unknown)`
  for absent operation locations. Pass a dataclass subclass of `Op` as
  `parse(text, op_type=MyOp)` to attach domain metadata. Its `__post_init__`
  receives a complete operation including regions and location. Keep
  `eq=False` to preserve operation identity.

## Control flow

`Op.edges()` describes each successor of `cf.br`, `cf.cond_br` and `cf.switch`
as a label, a list of zero-based operand positions, and the condition or case
value. The unconditional edge and switch default use `None`. Repeated
destinations have independent entries. `op.redirect(label, make)` calls
`make(op, args)` per matching edge and returns a branch passing no arguments to
the replacement labels. The callback receives the old argument names in order.

Build `ir.Values(blocks)` for one flat SSA region. `defs`, `types`, `uses` and
`users` index SSA names, and `where[id(op)]` gives the block and position.
`arg_block` identifies each block argument's owner and `arg_src` lists incoming
terminators, operand positions and cases. The index is local to this region.
Use `erase_unused(candidates)` only with proven discardable single-result
operations. Call `index()` after a rewrite to refresh the tables.
