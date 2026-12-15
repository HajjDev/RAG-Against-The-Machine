"""Tokenizer shared by indexing and querying."""

import re
from typing import List

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# Common English words that carry no meaning for retrieval: questions are
# full of them ("What is the ... used for?") and they only add noise.
_STOP_WORDS = frozenset("""
a about all also an and any are as at be been being both but by can could
did do does each few for from he her his how i if in into is it its just
many may me might more most much must my no not of on only or other our
out over own same shall she should so some such than that the their them
then there these they this those to too under up very was we were what
when where which who whom whose why will with would you your
""".split())


def tokenize(text: str) -> List[str]:
    """Split text into lowercase tokens suited to both prose and code.

    Each word is kept whole (so a quoted identifier such as ``fused_moe``
    still matches exactly) and, when it is a compound identifier, its parts
    are added too (``fused``, ``moe``; ``LoRARequest`` gives ``lo``, ``ra``,
    ``request``) so that paraphrasing questions match as well. Stop words
    are dropped.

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
    return [token for token in tokens if token not in _STOP_WORDS]
