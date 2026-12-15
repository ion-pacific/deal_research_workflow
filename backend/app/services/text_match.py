"""Literal text matching that survives how documents are typeset.

A model writes a search phrase with straight ASCII quotes on one line; the
PDF it is looking for has curly quotes and a line break in the middle of the
phrase. A plain case-insensitive substring match misses it. On 2026-12-15 Todd
searched an LPA for `Temporary Investments" means` while the extracted text
read `“Temporary Investment” means` (plus a newline a few words later), found
nothing, and told the user the definition was not in the text.

`tolerant_pattern` turns a literal phrase into a regex that:
  * matches any double-quote style for a double quote, any apostrophe or
    single-quote style for a single quote, and any dash style for a dash;
  * matches any run of whitespace (including newlines) for a space;
  * matches every other character literally.

The same pattern string works in Python `re` and in PostgreSQL's advanced
regular expressions (`~*`, `regexp_instr`): ordinary characters are either
alphanumeric (left as-is) or escaped with a backslash, which both engines
read as "this character, literally".
"""
from __future__ import annotations

import re

# Alternatives each typed character may stand for in the document.
_DOUBLE_QUOTES = "\"“”„‟″«»"
_SINGLE_QUOTES = "'‘’‚‛′`"
_DASHES = "-‐‑‒–—―−"

_CLASSES: dict[str, str] = {}
for _chars in (_DOUBLE_QUOTES, _SINGLE_QUOTES):
    _cls = "[" + _chars + "]"
    for _c in _chars:
        _CLASSES[_c] = _cls
# A dash class must start with '-' so it is literal, not a range.
for _c in _DASHES:
    _CLASSES[_c] = "[" + _DASHES + "]"


def tolerant_pattern(text: str) -> str:
    """Regex (Python `re` and PostgreSQL ARE compatible) for `text`.

    Leading/trailing whitespace is dropped; inner whitespace runs become
    `\\s+`. Use case-insensitive matching (`re.I` / `~*` / flag 'i')."""
    out: list[str] = []
    in_space = False
    for ch in text.strip():
        if ch.isspace():
            if not in_space:
                out.append(r"\s+")
                in_space = True
            continue
        in_space = False
        if ch in _CLASSES:
            out.append(_CLASSES[ch])
        elif ch.isalnum() or ch == "_":
            out.append(ch)
        else:
            out.append("\\" + ch)
    return "".join(out)


def compile_tolerant(text: str) -> re.Pattern[str]:
    return re.compile(tolerant_pattern(text), re.IGNORECASE)
