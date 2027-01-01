"""Lexical access to operands and aggregate types in printed LLVM IR."""

import re

from .ir import _outer, operands

__all__ = ["operands", "split_type"]

_SIMPLE = re.compile(r'(?:%"(?:[^"\\]|\\.)*"|%?[\w.$-]+)(?: addrspace\(\d+\))?')


def split_type(text):
    """Split off a leading scalar, named, pointer or aggregate type."""
    text = text.lstrip()
    if match := _SIMPLE.match(text):
        end = match.end()
    elif text and text[0] in "[{<(":
        end = next(_outer(text)) + 1
    else:
        raise ValueError(f"expected LLVM type in {text!r}")
    return text[:end], text[end:].strip()
