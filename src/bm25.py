"""BM25 lexical index: construction, persistence and search."""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import sparse
from tqdm import tqdm

from .models import MinimalSource
from .tokenizer import tokenize

K1 = 1.5
B = 0.75
WEIGHTS_FILE = "bm25_weights.npz"
VOCAB_FILE = "vocabulary.json"
CHUNKS_FILE = "chunks.json"


class BM25Index:
    """A BM25 index over chunks.

    The BM25 weight of every (chunk, term) pair is computed once at build
    time and stored in a sparse matrix (one row per chunk, one column per
    term). Scoring a query is then just summing the columns of its terms.
    """

    def __init__(self, weights: sparse.csc_matrix, vocabulary: Dict[str, int],
                 chunks: List[MinimalSource]) -> None:
        """Create an index from already computed parts.

        Args:
            weights: Sparse ``chunks x terms`` matrix of BM25 weights.
            vocabulary: Mapping from term to column index.
            chunks: Location of each chunk, in row order.
        """
        self.weights = weights
        self.vocabulary = vocabulary
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: List[MinimalSource],
              token_lists: List[List[str]]) -> "BM25Index":
        """Build the index from tokenized chunks.

        Args:
            chunks: Location of each chunk.
            token_lists: Tokens of each chunk, in the same order.

        Returns:
            The built index.
        """
        vocabulary: Dict[str, int] = {}
        rows: List[int] = []
        cols: List[int] = []
        counts: List[int] = []
        for row, tokens in enumerate(tqdm(token_lists, desc="Building BM25",
                                          unit="chunk")):
            for term, count in Counter(tokens).items():
                rows.append(row)
                cols.append(vocabulary.setdefault(term, len(vocabulary)))
                counts.append(count)
        n_chunks = len(token_lists)
        tf = sparse.csr_matrix(
            (np.array(counts, dtype=np.float32), (rows, cols)),
            shape=(n_chunks, len(vocabulary)),
        )
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avg_len = float(doc_len.mean()) if n_chunks else 1.0
        doc_freq = np.bincount(tf.indices, minlength=len(vocabulary))
        idf = np.log(1.0 + (n_chunks - doc_freq + 0.5) / (doc_freq + 0.5))
        row_of_entry = np.repeat(np.arange(n_chunks), np.diff(tf.indptr))
        norm = K1 * (1.0 - B + B * doc_len / max(avg_len, 1e-9))
        tf.data = (idf[tf.indices] * tf.data * (K1 + 1.0)
                   / (tf.data + norm[row_of_entry])).astype(np.float32)
        return cls(tf.tocsc(), vocabulary, chunks)

    def save(self, directory: Path) -> None:
        """Write the index to ``directory`` (created if needed).

        Args:
            directory: Destination directory.
        """
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / WEIGHTS_FILE, self.weights)
        with open(directory / VOCAB_FILE, "w", encoding="utf-8") as file:
            json.dump(self.vocabulary, file)
        with open(directory / CHUNKS_FILE, "w", encoding="utf-8") as file:
            json.dump([c.model_dump() for c in self.chunks], file)

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        """Load an index written by :meth:`save`.

        Args:
            directory: Directory holding the index files.

        Returns:
            The loaded index.

        Raises:
            FileNotFoundError: If the index has not been built.
        """
        if not (directory / WEIGHTS_FILE).is_file():
            raise FileNotFoundError(
                f"no index found in {directory}: run the 'index' command first"
            )
        weights = sparse.csc_matrix(sparse.load_npz(directory / WEIGHTS_FILE))
        with open(directory / VOCAB_FILE, encoding="utf-8") as file:
            vocabulary: Dict[str, int] = json.load(file)
        with open(directory / CHUNKS_FILE, encoding="utf-8") as file:
            chunks = [MinimalSource(**c) for c in json.load(file)]
        return cls(weights, vocabulary, chunks)

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Return the ``k`` chunks with the highest BM25 score.

        Chunks sharing no term with the query are never returned, so an
        empty or nonsensical query gives an empty list.

        Args:
            query: The question.
            k: Maximum number of results.

        Returns:
            Chunk locations, best first.
        """
        terms = {self.vocabulary[t] for t in tokenize(query)
                 if t in self.vocabulary}
        if k <= 0 or not terms:
            return []
        scores = np.asarray(
            self.weights[:, sorted(terms)].sum(axis=1)).ravel()
        k = min(k, int(np.count_nonzero(scores)))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [self.chunks[i] for i in top]
