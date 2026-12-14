"""Command-line interface: ``uv run python -m src <command> [options]``."""

import sys
import time
from pathlib import Path

import fire
from tqdm import tqdm

from .bm25 import BM25Index
from .data_io import load_json_model, save_json_model
from .evaluation import recall_at_k
from .generator import NO_CONTEXT_ANSWER, AnswerGenerator
from .indexer import build_index
from .models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                     StudentSearchResults, StudentSearchResultsAndAnswer)

RECALL_KS = (1, 3, 5, 10)


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` if it is a strictly positive int, else raise."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"--{name} must be a positive integer, got {value!r}")
    return value


def _query_text(query: object) -> str:
    """Return the query as a non-empty string, else raise."""
    text = str(query).strip()
    if not text:
        raise ValueError("the query is empty")
    return text


class RagCLI:
    """Retrieval-Augmented Generation over the vLLM codebase."""

    def index(self, max_chunk_size: int = 2000, raw_dir: str = "data/raw",
              processed_dir: str = "data/processed") -> None:
        """Chunk the corpus and save the BM25 index.

        Args:
            max_chunk_size: Maximum chunk length in characters.
            raw_dir: Directory holding the corpus.
            processed_dir: Directory where the index is saved.
        """
        size = _positive_int(max_chunk_size, "max_chunk_size")
        start = time.perf_counter()
        index = build_index(Path(str(raw_dir)), size)
        index.save(Path(str(processed_dir)))
        print(f"Indexed {len(index.chunks)} chunks in "
              f"{time.perf_counter() - start:.1f}s")
        print(f"Ingestion complete! Indices saved under {processed_dir}/")

    def search(self, query: str, k: int = 10,
               processed_dir: str = "data/processed") -> None:
        """Print the top-k sources for a single query.

        Args:
            query: The question.
            k: Number of sources to return.
            processed_dir: Directory holding the index.
        """
        text = _query_text(query)
        k = _positive_int(k, "k")
        index = BM25Index.load(Path(str(processed_dir)))
        sources = index.search(text, k)
        if not sources:
            print("No relevant source found.")
        for rank, source in enumerate(sources, start=1):
            print(f"{rank}. {source.file_path} "
                  f"[{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def search_dataset(self, dataset_path: str, k: int = 10,
                       save_directory: str = "data/output/search_results",
                       processed_dir: str = "data/processed") -> None:
        """Search every question of a dataset and save the results.

        The output file has the dataset's file name and is written in
        ``save_directory``.

        Args:
            dataset_path: JSON dataset of questions.
            save_directory: Directory where the results are saved.
            k: Number of sources per question.
            processed_dir: Directory holding the index.
        """
        k = _positive_int(k, "k")
        path = Path(str(dataset_path))
        dataset = load_json_model(path, RagDataset)
        index = BM25Index.load(Path(str(processed_dir)))
        results = [
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=index.search(question.question, k),
            )
            for question in tqdm(dataset.rag_questions, desc="Searching",
                                 unit="question")
        ]
        output = Path(str(save_directory)) / path.name
        save_json_model(StudentSearchResults(search_results=results, k=k),
                        output)
        print(f"Saved student_search_results to {output}")

    def answer(self, query: str, k: int = 10,
               processed_dir: str = "data/processed") -> None:
        """Answer a single query from its top-k retrieved sources.

        Args:
            query: The question.
            k: Number of sources to retrieve.
            processed_dir: Directory holding the index.
        """
        text = _query_text(query)
        k = _positive_int(k, "k")
        index = BM25Index.load(Path(str(processed_dir)))
        sources = index.search(text, k)
        if not sources:
            print(NO_CONTEXT_ANSWER)
            return
        print(AnswerGenerator().answer(text, sources))
        print("\nSources:")
        for rank, source in enumerate(sources, start=1):
            print(f"{rank}. {source.file_path} "
                  f"[{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def answer_dataset(
            self, student_search_results_path: str,
            save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate an answer for every question of a search results file.

        The output file has the input's file name and is written in
        ``save_directory``.

        Args:
            student_search_results_path: Output of ``search_dataset``.
            save_directory: Directory where the answers are saved.
        """
        path = Path(str(student_search_results_path))
        results = load_json_model(path, StudentSearchResults)
        total = len(results.search_results)
        print(f"Loaded {total} questions from {path}")
        answers = []
        if total:
            generator = AnswerGenerator()
            for result in tqdm(results.search_results, desc="Answering",
                               unit="question"):
                answers.append(MinimalAnswer(
                    **result.model_dump(),
                    answer=generator.answer(result.question,
                                            result.retrieved_sources),
                ))
        print(f"Processed {len(answers)} of {total} questions")
        output = Path(str(save_directory)) / path.name
        save_json_model(
            StudentSearchResultsAndAnswer(search_results=answers, k=results.k),
            output)
        print(f"Saved student_search_results_and_answer to {output}")

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Print the recall@k of search results against a ground truth.

        Args:
            student_search_results_path: Search results JSON file.
            dataset_path: Ground-truth dataset with reference sources.
        """
        results = load_json_model(Path(str(student_search_results_path)),
                                  StudentSearchResults)
        dataset = load_json_model(Path(str(dataset_path)), RagDataset)
        recalls = recall_at_k(results, dataset, RECALL_KS)
        print(" ".join(f"Recall@{k}: {value:.3f}"
                       for k, value in recalls.items()))


def main() -> None:
    """Run the CLI, reporting errors without a traceback."""
    try:
        fire.Fire(RagCLI)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
