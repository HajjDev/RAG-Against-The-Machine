"""Chunking strategies for Python code and Markdown / plain text.

All strategies share one algorithm. A file is described by a list of
boundary *levels*, from the coarsest (top-level definitions, headings) to
the finest (line starts). A span longer than ``max_size`` is cut at the
boundaries of the current level, each piece is split again with the next
level, and consecutive small pieces are merged back together while they fit.
Chunks therefore never exceed ``max_size`` characters and are cut at the
most meaningful place available.

A chunk cut out of a long section or class loses the title that tells what it
is about, so ``markdown_context`` and ``python_context`` give, for each chunk,
the enclosing section titles or class / function name, to be indexed with it.
"""

import ast
import re
from typing import List, Sequence, Tuple

Span = Tuple[int, int]

_HEADING_RE = re.compile(r"(#{1,6})\s(.*)")
_FENCE_RE = re.compile(r"\s*(```|~~~)")


def _line_starts(text: str) -> List[int]:
    """Return the character offset at which each line of ``text`` starts."""
    starts = [0]
    starts.extend(m.end() for m in re.finditer("\n", text))
    if len(starts) > 1 and starts[-1] == len(text):
        starts.pop()
    return starts


def _lines(text: str, starts: Sequence[int]) -> List[str]:
    """Return the lines of ``text`` (newline included), one per start."""
    ends = [*starts[1:], len(text)]
    return [text[s:e] for s, e in zip(starts, ends)]


def _paragraph_starts(lines: Sequence[str],
                      starts: Sequence[int]) -> List[int]:
    """Return the start offsets of lines that follow a blank line."""
    return [
        starts[i] for i in range(1, len(lines)) if not lines[i - 1].strip()
    ]


def _merge(pieces: List[Span], max_size: int) -> List[Span]:
    """Greedily merge consecutive spans while they fit in ``max_size``."""
    merged: List[Span] = []
    for start, end in pieces:
        if merged and end - merged[-1][0] <= max_size:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _split(start: int, end: int, levels: Sequence[Sequence[int]],
           max_size: int) -> List[Span]:
    """Split ``[start, end)`` into spans of at most ``max_size`` characters.

    Args:
        start: Start offset of the span to split.
        end: End offset (exclusive) of the span to split.
        levels: Boundary offsets, from the coarsest to the finest level.
        max_size: Maximum span length.

    Returns:
        Contiguous spans covering ``[start, end)``.
    """
    if end - start <= max_size:
        return [(start, end)]
    if not levels:
        return [(offset, min(offset + max_size, end))
                for offset in range(start, end, max_size)]
    cuts = [b for b in levels[0] if start < b < end]
    if not cuts:
        return _split(start, end, levels[1:], max_size)
    edges = [start, *cuts, end]
    pieces: List[Span] = []
    for left, right in zip(edges, edges[1:]):
        pieces.extend(_split(left, right, levels[1:], max_size))
    return _merge(pieces, max_size)


def _chunk(text: str, levels: Sequence[Sequence[int]],
           max_size: int) -> List[Span]:
    """Split the whole text and drop chunks that contain only whitespace."""
    if max_size < 1:
        raise ValueError("max_chunk_size must be a positive integer")
    spans = _split(0, len(text), levels, max_size)
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _statement_start(node: ast.stmt, starts: Sequence[int],
                     lines: Sequence[str]) -> int:
    """Return where a statement starts, including its decorators and the
    comment lines directly above it."""
    line = node.lineno
    for decorator in getattr(node, "decorator_list", []):
        line = min(line, decorator.lineno)
    line = min(line, len(lines))
    while line > 1 and lines[line - 2].lstrip().startswith("#"):
        line -= 1
    return starts[line - 1]


def chunk_python(text: str, max_size: int) -> List[Span]:
    """Chunk Python source code along its syntax tree.

    Boundary levels: top-level statements, statements directly inside a
    top-level class or function (methods), paragraphs, then lines. Falls back
    to plain-text chunking when the file cannot be parsed.

    Args:
        text: Python source code.
        max_size: Maximum chunk length in characters.

    Returns:
        A list of ``(start, end)`` character spans.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return chunk_text(text, max_size)
    starts = _line_starts(text)
    lines = _lines(text, starts)
    top: List[int] = []
    nested: List[int] = []
    for node in tree.body:
        top.append(_statement_start(node, starts, lines))
        if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            nested.extend(_statement_start(child, starts, lines)
                          for child in node.body)
    levels = [top, nested, _paragraph_starts(lines, starts), starts]
    return _chunk(text, levels, max_size)


def chunk_markdown(text: str, max_size: int) -> List[Span]:
    """Chunk a Markdown document along its section headings.

    Boundary levels: headings (``#`` lines inside code fences are ignored),
    paragraphs, then lines.

    Args:
        text: Markdown document.
        max_size: Maximum chunk length in characters.

    Returns:
        A list of ``(start, end)`` character spans.
    """
    starts = _line_starts(text)
    lines = _lines(text, starts)
    headings = [offset for offset, _, _ in _markdown_headings(text)]
    levels = [headings, _paragraph_starts(lines, starts), starts]
    return _chunk(text, levels, max_size)


def _markdown_headings(text: str) -> List[Tuple[int, int, str]]:
    """Return ``(offset, level, title)`` for each heading of a Markdown
    document, ignoring ``#`` lines inside code fences."""
    starts = _line_starts(text)
    headings: List[Tuple[int, int, str]] = []
    in_fence = False
    for start, line in zip(starts, _lines(text, starts)):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            headings.append((start, len(match.group(1)),
                             match.group(2).strip()))
    return headings


def markdown_context(text: str, spans: Sequence[Span]) -> List[str]:
    """Return, for each chunk, the titles of the sections it belongs to.

    A heading that starts the chunk is already in its text and is not
    repeated.

    Args:
        text: Markdown document.
        spans: Chunks of ``text``, in order.

    Returns:
        One string per chunk, e.g. ``"LoRA Adapters Dynamically serving"``.
    """
    headings = _markdown_headings(text)
    stack: List[Tuple[int, str]] = []
    contexts: List[str] = []
    index = 0
    for start, _ in spans:
        while index < len(headings) and headings[index][0] < start:
            _, level, title = headings[index]
            stack = [h for h in stack if h[0] < level] + [(level, title)]
            index += 1
        contexts.append(" ".join(title for _, title in stack))
    return contexts


def python_context(text: str, spans: Sequence[Span]) -> List[str]:
    """Return, for each chunk, the name of the top-level class or function
    it starts inside, so that a chunk of methods keeps its class name.

    Args:
        text: Python source code.
        spans: Chunks of ``text``.

    Returns:
        One string per chunk, empty when the chunk starts at top level.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return [""] * len(spans)
    starts = _line_starts(text)
    definitions: List[Tuple[int, int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            end_line = node.end_lineno or len(starts)
            end = starts[end_line] if end_line < len(starts) else len(text)
            definitions.append((starts[node.lineno - 1], end, node.name))
    return [next((name for first, last, name in definitions
                  if first < start < last), "")
            for start, _ in spans]


def chunk_text(text: str, max_size: int) -> List[Span]:
    """Chunk plain text along paragraphs, then lines.

    Args:
        text: Plain text document.
        max_size: Maximum chunk length in characters.

    Returns:
        A list of ``(start, end)`` character spans.
    """
    starts = _line_starts(text)
    lines = _lines(text, starts)
    levels = [_paragraph_starts(lines, starts), starts]
    return _chunk(text, levels, max_size)
