"""Lexical access to operands and aggregate types in printed LLVM IR."""

from .ir import _outer, operands, quoted

__all__ = ["operands", "split_type"]

_SPACE = " addrspace("


def _simple(text):
    """The end of a leading scalar, named or pointer type, 0 for any other."""
    if text.startswith('%"'):
        end = quoted(text, 1)
    else:
        sigil = text.startswith("%")
        end = sigil + next(
            (i for i, c in enumerate(text[sigil:]) if not (c.isalnum() or c in "_.$-")),
            len(text) - sigil,
        )
        if end == sigil:
            return 0
    if text.startswith(_SPACE, end):
        number, close, _ = text[end + len(_SPACE) :].partition(")")
        if close and number.isdecimal():
            end += len(_SPACE) + len(number) + 1
    return end


def split_type(text):
    """Split off a leading scalar, named, pointer or aggregate type."""
    text = text.lstrip()
    if end := _simple(text):
        pass
    elif text and text[0] in "[{<(":
        end = next(_outer(text)) + 1
    else:
        raise ValueError(f"expected LLVM type in {text!r}")
    return text[:end], text[end:].strip()
