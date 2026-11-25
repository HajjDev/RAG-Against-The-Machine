"""Corpus ingestion: read the raw files, chunk them, build the index."""

import os
from pathlib import Path
from typing import Callable, Dict, List

from tqdm import tqdm

from .bm25 import BM25Index
from .chunking import Span, chunk_markdown, chunk_python, chunk_text
from .models import MinimalSource
from .tokenizer import tokenize

CHUNKERS: Dict[str, Callable[[str, int], List[Span]]] = {
    ".py": chunk_python,
    ".md": chunk_markdown,
    ".txt": chunk_text,
}


def read_file(path: Path) -> str:
    """Read a corpus file exactly as stored.

    ``newline=""`` keeps ``\\r\\n`` line endings, so character offsets match
    the reference sources.

    Args:
        path: File to read.

    Returns:
        The file content.
    """
    with open(path, encoding="utf-8", errors="replace", newline="") as file:
        return file.read()


def build_index(raw_dir: Path, max_chunk_size: int) -> BM25Index:
    """Chunk every supported file under ``raw_dir`` and index the chunks.

    File paths are stored relative to the current directory (the project
    root), e.g. ``data/raw/vllm-0.10.1/docs/features/lora.md``. The path is
    also indexed with the chunk text, since file and folder names are strong
    hints of what a chunk is about.

    Args:
        raw_dir: Directory holding the corpus.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        The built index.

    Raises:
        FileNotFoundError: If ``raw_dir`` does not exist.
        ValueError: If no file to index is found.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {raw_dir}")
    files = sorted(p for p in raw_dir.rglob("*")
                   if p.suffix in CHUNKERS and p.is_file())
    if not files:
        raise ValueError(f"no .py, .md or .txt file found in {raw_dir}")
    chunks: List[MinimalSource] = []
    token_lists: List[List[str]] = []
    for path in tqdm(files, desc="Chunking files", unit="file"):
        text = read_file(path)
        file_path = Path(os.path.relpath(path)).as_posix()
        path_tokens = tokenize(file_path)
        for start, end in CHUNKERS[path.suffix](text, max_chunk_size):
            chunks.append(MinimalSource(file_path=file_path,
                                        first_character_index=start,
                                        last_character_index=end))
            token_lists.append(path_tokens + tokenize(text[start:end]))
    return BM25Index.build(chunks, token_lists)
