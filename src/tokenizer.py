"""Tokenizer shared by indexing and querying."""

import re
from typing import List

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> List[str]:
    """Split text into lowercase tokens suited to both prose and code.

    Each word is kept whole (so a quoted identifier such as ``fused_moe``
    still matches exactly) and, when it is a compound identifier, its parts
    are added too (``fused``, ``moe``; ``LoRARequest`` gives ``lo``, ``ra``,
    ``request``) so that paraphrasing questions match as well.

    Args:
        text: Text to tokenize.

    Returns:
        The list of tokens, in order, with repetitions.
    """
    tokens: List[str] = []
    for word in _WORD_RE.findall(text):
        tokens.append(word.lower())
        parts = _PART_RE.findall(word)
        if len(parts) > 1:
            tokens.extend(part.lower() for part in parts)
    return tokens
