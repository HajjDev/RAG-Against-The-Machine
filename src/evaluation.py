"""Recall@k of search results against a ground-truth dataset."""

from typing import Dict, List, Sequence

from .models import (AnsweredQuestion, MinimalSource, RagDataset,
                     StudentSearchResults)

MIN_IOU = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Return the intersection over union of two character ranges.

    Ranges in different files never overlap.

    Args:
        a: First source.
        b: Second source.

    Returns:
        A value between 0 and 1.
    """
    if a.file_path != b.file_path:
        return 0.0
    inter = (min(a.last_character_index, b.last_character_index)
             - max(a.first_character_index, b.first_character_index))
    union = (max(a.last_character_index, b.last_character_index)
             - min(a.first_character_index, b.first_character_index))
    return max(inter, 0) / union if union > 0 else 0.0


def recall_at_k(results: StudentSearchResults, dataset: RagDataset,
                ks: Sequence[int]) -> Dict[int, float]:
    """Compute the mean recall@k over the questions of ``dataset``.

    For one question, recall@k is the share of its reference sources found
    in the first k retrieved sources. A reference source is found when a
    retrieved source is in the same file with an IoU of at least 0.05.
    Questions missing from ``results`` score 0.

    Args:
        results: Search results to evaluate.
        dataset: Ground truth with reference sources.
        ks: Values of k to report.

    Returns:
        A mapping from k to the mean recall@k.

    Raises:
        ValueError: If the dataset has no question with reference sources.
    """
    questions = [q for q in dataset.rag_questions
                 if isinstance(q, AnsweredQuestion) and q.sources]
    if not questions:
        raise ValueError("the dataset has no question with reference sources")
    retrieved: Dict[str, List[MinimalSource]] = {
        r.question_id: r.retrieved_sources for r in results.search_results
    }
    recalls: Dict[int, float] = {}
    for k in ks:
        total = 0.0
        for question in questions:
            top = retrieved.get(question.question_id, [])[:k]
            found = sum(
                any(iou(source, ref) >= MIN_IOU for source in top)
                for ref in question.sources
            )
            total += found / len(question.sources)
        recalls[k] = total / len(questions)
    return recalls
